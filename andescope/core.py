"""
ANDESCOPE · núcleo compartido entre entrenamiento (train/) y producto (app/).

Todo lo que transforma datos o define el modelo vive AQUÍ, una sola vez:
  - ventanas temporales del GFS
  - climatología horaria y normalización
  - rasgos estáticos del relieve
  - arquitectura AndesUNet
  - Predictor: carga pesos + normalización guardados y devuelve mapas físicos 70x35

Convenciones (las de la competencia):
  GFS  X: (N, 17, 13, 4)  fila 0 = norte
  WRF  Y: (N, 70, 35, 4)  fila 0 = sur
  Variables: RH (%), T (K), U (m/s), V (m/s) · times 'YYYYMMDDHH' en UTC
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

VARS = ["RH", "T", "U", "V"]
UNITS = ["%", "K", "m/s", "m/s"]


# ---------------------------------------------------------------------------
# Tiempo y ventanas
# ---------------------------------------------------------------------------
def hour_of(t) -> np.ndarray:
    return np.array([int(str(k)[-2:]) for k in t])


def doy_of(t) -> np.ndarray:
    return pd.to_datetime(np.asarray(t).astype(str), format="%Y%m%d%H").dayofyear.values


def windows(X: np.ndarray, t, lags=(-2, -1, 0)) -> np.ndarray:
    """
    Ventanas temporales del GFS: (N, len(lags), 17, 13, 4).
    lag negativo = horas pasadas, positivo = horas siguientes del mismo pronóstico.
    Si una hora no existe (hueco o borde), se usa la más cercana disponible hacia t.
    """
    ts = pd.to_datetime(np.asarray(t).astype(str), format="%Y%m%d%H")
    pos = {k: i for i, k in enumerate(ts)}
    out = np.empty((len(X), len(lags)) + X.shape[1:], np.float32)
    for i, k in enumerate(ts):
        for j, lag in enumerate(lags):
            idx = None
            step = 1 if lag < 0 else -1
            l = lag
            while idx is None and l != 0:
                idx = pos.get(k + pd.Timedelta(hours=l))
                l += step
            out[i, j] = X[idx] if idx is not None else X[i]
    return out


def climatology(Y: np.ndarray, t) -> np.ndarray:
    h = hour_of(t)
    return np.stack([Y[h == k].mean(0) for k in range(24)]).astype(np.float32)  # (24,70,35,4)


def score(pred: np.ndarray, true: np.ndarray, clim_rmse: np.ndarray):
    """Métrica oficial: 1 - mean_v(RMSE_v / RMSE_clim_v). Mayor es mejor."""
    rmse = np.sqrt(((pred - true) ** 2).mean(axis=(0, 1, 2)))
    return float(1 - (rmse / clim_rmse).mean()), dict(zip(VARS, rmse.round(4).tolist()))


# ---------------------------------------------------------------------------
# Rasgos estáticos (relieve)
# ---------------------------------------------------------------------------
def _box_smooth(a: np.ndarray, k: int) -> np.ndarray:
    p = k // 2
    ap = np.pad(a, p, mode="edge")
    out = np.zeros_like(a, dtype=np.float64)
    for di in range(k):
        for dj in range(k):
            out += ap[di:di + a.shape[0], dj:dj + a.shape[1]]
    return (out / (k * k)).astype(np.float32)


def static_features(st) -> np.ndarray:
    """(C, 70, 35): DEM, pendientes, relieve local, lat, lon — todos estandarizados."""
    dem = st["dem"].astype(np.float32)
    gy, gx = np.gradient(dem)
    feats = [
        dem,
        gx, gy,
        np.hypot(gx, gy),
        dem - _box_smooth(dem, 9),      # ~valle/cresta a escala de 27 km
        dem - _box_smooth(dem, 3),      # micro-relieve
    ]
    LAT, LON = np.meshgrid(st["wrf_lats"], st["wrf_lons"], indexing="ij")
    feats += [LAT.astype(np.float32), LON.astype(np.float32)]
    F_ = np.stack(feats)
    F_ = (F_ - F_.mean(axis=(1, 2), keepdims=True)) / (F_.std(axis=(1, 2), keepdims=True) + 1e-6)
    return F_.astype(np.float32)


def sample_grid(st) -> np.ndarray:
    """Coordenadas de la grilla WRF dentro de la GFS para grid_sample: (70, 35, 2)."""
    glat, glon = st["gfs_lats"], st["gfs_lons"]
    LAT, LON = np.meshgrid(st["wrf_lats"], st["wrf_lons"], indexing="ij")
    gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
    gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
    return np.stack([gx, gy], -1).astype(np.float32)


# ---------------------------------------------------------------------------
# Normalización
# ---------------------------------------------------------------------------
class Norm:
    """Estadísticas calculadas SOLO con los datos de entrenamiento del modelo."""

    def __init__(self, mu_x, sd_x, clim, anom_sd):
        self.mu_x = np.asarray(mu_x, np.float32)
        self.sd_x = np.asarray(sd_x, np.float32)
        self.clim = np.asarray(clim, np.float32)       # (24, 70, 35, 4)
        self.anom_sd = np.asarray(anom_sd, np.float32)  # (4,)

    @classmethod
    def fit(cls, X, Y, t):
        clim = climatology(Y, t)
        anom = Y - clim[hour_of(t)]
        return cls(X.mean((0, 1, 2)), X.std((0, 1, 2)), clim, anom.std((0, 1, 2)))

    def save(self, path):
        np.savez_compressed(path, mu_x=self.mu_x, sd_x=self.sd_x, clim=self.clim, anom_sd=self.anom_sd)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(d["mu_x"], d["sd_x"], d["clim"], d["anom_sd"])


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------
class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU(),
            nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU())
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        return self.net(x) + self.skip(x)


class AndesUNet(nn.Module):
    """
    1) Codificador convolucional sobre la grilla GFS 17x13 (ventana temporal + hora + día del año).
    2) Remuestreo a la grilla de 3 km con las coordenadas reales (grid_sample).
    3) U-Net sobre 70x35 que combina esos rasgos con el relieve y un mapa estático aprendido.
    4) Salida: anomalía normalizada respecto de la climatología horaria.
    """

    def __init__(self, static_feats: np.ndarray, grid: np.ndarray, n_lags=3, enc_w=64, base=48, emb=8, use_doy=False):
        super().__init__()
        self.use_doy = use_doy
        cin = n_lags * 4 + 4
        self.enc = nn.Sequential(
            nn.Conv2d(cin, enc_w, 3, padding=1), nn.GELU(),
            ConvBlock(enc_w, enc_w), ConvBlock(enc_w, enc_w))
        self.register_buffer("S", torch.tensor(static_feats)[None], persistent=False)
        self.register_buffer("G", torch.tensor(grid)[None], persistent=False)
        self.emb = nn.Parameter(torch.zeros(1, emb, *static_feats.shape[1:]))
        c0 = enc_w + static_feats.shape[0] + emb
        self.d0 = ConvBlock(c0, base)
        self.d1 = ConvBlock(base, base * 2)
        self.d2 = ConvBlock(base * 2, base * 4)
        self.u1 = ConvBlock(base * 6, base * 2)
        self.u0 = ConvBlock(base * 3, base)
        self.out = nn.Conv2d(base, 4, 1)

    def forward(self, x, hour, doy):
        # x: (B, L, 17, 13, 4) normalizado · hour, doy: (B,) float
        B, L = x.shape[:2]
        x = x.permute(0, 1, 4, 2, 3).reshape(B, L * 4, *x.shape[2:4])
        a, d = 2 * np.pi * hour / 24, 2 * np.pi * doy / 365.25
        ds = (d.sin(), d.cos()) if self.use_doy else (torch.zeros_like(d), torch.zeros_like(d))
        tf = torch.stack([a.sin(), a.cos(), *ds], 1)[..., None, None]
        x = torch.cat([x, tf.expand(-1, -1, *x.shape[2:])], 1)
        f = F.grid_sample(self.enc(x), self.G.expand(B, -1, -1, -1), align_corners=True)
        f = torch.cat([f, self.S.expand(B, -1, -1, -1), self.emb.expand(B, -1, -1, -1)], 1)
        H, W = f.shape[2:]
        f = F.pad(f, (0, (-W) % 4, 0, (-H) % 4), mode="replicate")   # 70x35 -> 72x36
        e0 = self.d0(f)
        e1 = self.d1(F.avg_pool2d(e0, 2))
        e2 = self.d2(F.avg_pool2d(e1, 2))
        u1 = self.u1(torch.cat([F.interpolate(e2, scale_factor=2, mode="bilinear"), e1], 1))
        u0 = self.u0(torch.cat([F.interpolate(u1, scale_factor=2, mode="bilinear"), e0], 1))
        return self.out(u0)[:, :, :H, :W].permute(0, 2, 3, 1)       # (B, 70, 35, 4)


def build_model(cfg: dict, st) -> AndesUNet:
    return AndesUNet(static_features(st), sample_grid(st), n_lags=len(cfg["lags"]),
                     enc_w=cfg["enc_w"], base=cfg["base"], emb=cfg["emb"],
                     use_doy=cfg.get("use_doy", False))


# ---------------------------------------------------------------------------
# Inferencia (la usan el notebook y el producto)
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_members(models, norm: Norm, W: np.ndarray, t, device, bs=128) -> np.ndarray:
    """W: (N, L, 17, 13, 4) en unidades físicas -> Y: (N, 70, 35, 4) físico (promedio del ensamble)."""
    h = hour_of(t)
    dy = doy_of(t)
    clim = torch.tensor(norm.clim, device=device)
    asd = torch.tensor(norm.anom_sd, device=device)
    out = []
    for s in range(0, len(W), bs):
        x = torch.tensor((W[s:s + bs] - norm.mu_x) / norm.sd_x, dtype=torch.float32, device=device)
        hh = torch.tensor(h[s:s + bs], device=device)
        dd = torch.tensor(dy[s:s + bs], dtype=torch.float32, device=device)
        acc = 0
        for m in models:
            m.eval()
            acc = acc + m(x, hh.float(), dd)
        out.append((clim[hh] + acc / len(models) * asd).cpu().numpy())
    Y = np.concatenate(out)
    Y[..., 0] = np.clip(Y[..., 0], 0.0, 100.0)   # postproceso físico: humedad relativa en [0, 100] %
    return Y


class Predictor:
    """Carga el modelo final (mismos pesos que la submission de Kaggle) y predice."""

    def __init__(self, models_dir, static, device=None):
        models_dir = Path(models_dir)
        self.cfg = json.loads((models_dir / "andescope_config.json").read_text(encoding="utf-8"))
        self.norm = Norm.load(models_dir / "andescope_norm.npz")
        self.static = static
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        states = torch.load(models_dir / "andescope.pt", map_location=self.device, weights_only=True)
        self.models = []
        for sd in states["members"]:
            m = build_model(self.cfg, static).to(self.device)
            m.load_state_dict(sd)
            m.eval()
            self.models.append(m)

    @property
    def lags(self):
        return tuple(self.cfg["lags"])

    def predict(self, X: np.ndarray, t) -> np.ndarray:
        """X: (N, 17, 13, 4) GFS horario consecutivo, físico. Devuelve (N, 70, 35, 4) físico, fila 0 = sur."""
        W = windows(X, t, self.lags)
        return predict_members(self.models, self.norm, W, t, self.device)
