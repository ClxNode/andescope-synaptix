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
    """
    Estadísticas calculadas SOLO con los datos de entrenamiento del modelo.

    mode = "clim": base(t) = climatología horaria del WRF                (v1)
    mode = "hybrid": como "gfs" solo para T; climatología para RH, U, V   (v3)
    mode = "gfs" : base(t) = GFS(t) interpolado a 3 km + corrección media por hora y píxel
                   (la estación la aporta el GFS de ese día, no un promedio de otros meses)
    La red predice (Y - base) / anom_sd.
    """

    def __init__(self, mu_x, sd_x, clim, anom_sd, mode="clim"):
        self.mu_x = np.asarray(mu_x, np.float32)
        self.sd_x = np.asarray(sd_x, np.float32)
        self.clim = np.asarray(clim, np.float32)       # (24, 70, 35, 4): climatología o corrección media
        self.anom_sd = np.asarray(anom_sd, np.float32)  # (4,)
        self.mode = str(mode)

    @classmethod
    def fit(cls, X, Y, t, mode="clim", st=None, lags=None):
        h = hour_of(t)
        if mode in ("gfs", "hybrid"):
            B = gfs_to_wrf(X, st) * _gfs_mask(mode)
            clim = climatology(Y - B, t)
            anom = Y - B - clim[h]
        else:
            clim = climatology(Y, t)
            anom = Y - clim[h]
        return cls(X.mean((0, 1, 2)), X.std((0, 1, 2)), clim, anom.std((0, 1, 2)), mode)

    def base(self, W, lags, st):
        """Parte de la base que depende del GFS (None en modo clim). W: ventanas físicas."""
        if self.mode not in ("gfs", "hybrid"):
            return None
        return gfs_to_wrf(W[:, list(lags).index(0)], st) * _gfs_mask(self.mode)

    def save(self, path):
        np.savez_compressed(path, mu_x=self.mu_x, sd_x=self.sd_x, clim=self.clim, anom_sd=self.anom_sd,
                            mode=np.array(self.mode))

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(d["mu_x"], d["sd_x"], d["clim"], d["anom_sd"], str(d["mode"]) if "mode" in d.files else "clim")


def _gfs_mask(mode):
    """Variables cuya base incluye el GFS interpolado: todas en 'gfs'; solo T en 'hybrid'."""
    return np.array([1, 1, 1, 1] if mode == "gfs" else [0, 1, 0, 0], np.float32)


def gfs_to_wrf(Xt: np.ndarray, st) -> np.ndarray:
    """Interpolación bilineal (las mismas coordenadas que usa el modelo): (N,17,13,4) -> (N,70,35,4)."""
    g = torch.tensor(sample_grid(st))[None]
    out = []
    with torch.no_grad():
        for s in range(0, len(Xt), 512):
            x = torch.tensor(np.ascontiguousarray(Xt[s:s + 512]), dtype=torch.float32).permute(0, 3, 1, 2)
            y = F.grid_sample(x, g.expand(len(x), -1, -1, -1), align_corners=True)
            out.append(y.permute(0, 2, 3, 1).numpy())
    return np.concatenate(out).astype(np.float32)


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
def predict_members(models, norm: Norm, W: np.ndarray, t, device, bs=128, base=None) -> np.ndarray:
    """
    W: (N, L, 17, 13, 4) en unidades físicas -> Y: (N, 70, 35, 4) físico (promedio del ensamble).
    base: parte de la base dependiente del GFS (norm.base(W, lags, st)); obligatoria si norm.mode == "gfs".
    """
    assert norm.mode == "clim" or base is not None, "modo gfs/hybrid: falta base"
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
        b = clim[hh]
        if base is not None:
            b = b + torch.tensor(base[s:s + bs], device=device)
        out.append((b + acc / len(models) * asd).cpu().numpy())
    Y = np.concatenate(out)
    Y[..., 0] = np.clip(Y[..., 0], 0.0, 100.0)   # postproceso físico: humedad relativa en [0, 100] %
    return Y


def temporal_smooth(Y: np.ndarray, t, w=0.25, skip_hours=(23, 0, 1)) -> np.ndarray:
    """
    Postproceso temporal: el WRF es suave en el tiempo y el error del modelo por hora es en parte
    independiente, así que se promedia cada hora con sus vecinas.

    w : float  -> núcleo [w, 1-2w, w] para todas las variables (v3)
        list   -> un núcleo simétrico por variable, p. ej. [[1,2,3,4,3,2,1], [1,2,1], [1,2,3,2,1], [1,2,3,4,3,2,1]]
    No se suavizan las horas alrededor de 00 UTC ni se mezclan valores de 00 UTC, donde la data WRF
    oficial tiene una discontinuidad real que el modelo debe conservar.
    """
    if isinstance(w, (int, float)):
        if w <= 0:
            return Y
        kernels = [[w, 1 - 2 * w, w]] * Y.shape[-1]
    else:
        kernels = w
    ts = pd.to_datetime(np.asarray(t).astype(str), format="%Y%m%d%H")
    pos = {k: i for i, k in enumerate(ts)}
    out = Y.copy()
    for v, kern in enumerate(kernels):
        kern = np.asarray(kern, float)
        K = len(kern) // 2
        for i, k in enumerate(ts):
            if k.hour in skip_hours:
                continue
            acc, ws = 0.0, 0.0
            for d in range(-K, K + 1):
                j = pos.get(k + pd.Timedelta(hours=d))
                if j is None or (skip_hours and ts[j].hour == 0):
                    continue
                acc = acc + kern[d + K] * Y[j, ..., v]
                ws += kern[d + K]
            out[i, ..., v] = acc / ws
    return out


def save_members(states, d, max_mb=90):
    """
    Guarda los pesos de una familia. Si pasan de max_mb (GitHub rechaza archivos > 100 MB), se parten en
    andescope_part0.pt, andescope_part1.pt, ... con miembros completos en cada parte.
    """
    d = Path(d)
    for f in list(d.glob("andescope.pt")) + list(d.glob("andescope_part*.pt")):
        f.unlink()
    per = sum(v.numel() * v.element_size() for v in states[0].values()) / 1e6
    k = max(1, int(max_mb // per))
    if len(states) <= k:
        torch.save({"members": states}, d / "andescope.pt")
        return
    for i in range(0, len(states), k):
        torch.save({"members": states[i:i + k]}, d / f"andescope_part{i // k}.pt")


def load_members(d, device="cpu"):
    """Lista de state_dicts de una familia: andescope.pt o, si está partido, andescope_part*.pt en orden."""
    d = Path(d)
    files = [d / "andescope.pt"] if (d / "andescope.pt").exists() else \
        sorted(d.glob("andescope_part*.pt"), key=lambda f: int(f.stem.split("part")[1]))
    assert files, f"No hay pesos en {d}"
    return [sd for f in files for sd in torch.load(f, map_location=device, weights_only=True)["members"]]


class Predictor:
    """
    Carga el modelo final (mismos pesos que la submission de Kaggle) y predice.

    models_dir puede contener:
      - un modelo: andescope.pt + andescope_config.json + andescope_norm.npz, o
      - un ensamble: andescope_ensemble.json -> {"members": ["m_clim", "m_gfs", ...], "smooth": [...]}
        donde cada miembro es una subcarpeta con su propio modelo (su base, normalización y ventanas).
        Se promedian las salidas físicas de los miembros y luego se aplica el suavizado temporal.
    """

    def __init__(self, models_dir, static, device=None):
        models_dir = Path(models_dir)
        self.static = static
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ens = models_dir / "andescope_ensemble.json"
        spec = json.loads(ens.read_text(encoding="utf-8")) if ens.exists() else None
        dirs = [models_dir / m for m in spec["members"]] if spec else [models_dir]
        self.parts = []
        for d in dirs:
            cfg = json.loads((d / "andescope_config.json").read_text(encoding="utf-8"))
            norm = Norm.load(d / "andescope_norm.npz")
            nets = []
            for sd in load_members(d, self.device):
                m = build_model(cfg, static).to(self.device)
                m.load_state_dict(sd)
                m.eval()
                nets.append(m)
            self.parts.append((cfg, norm, nets))
        self.smooth = spec["smooth"] if spec else self.parts[0][0].get("smooth", 0)
        self.cfg = spec if spec else self.parts[0][0]
        if spec:
            self.cfg = {**spec, "member_configs": {m: p[0] for m, p in zip(spec["members"], self.parts)}}

    @property
    def models(self):
        return [m for _, _, nets in self.parts for m in nets]

    def predict_raw(self, X: np.ndarray, t) -> np.ndarray:
        """Promedio de los miembros, sin suavizado temporal."""
        acc = 0
        for cfg, norm, nets in self.parts:
            lags = tuple(cfg["lags"])
            W = windows(X, t, lags)
            acc = acc + predict_members(nets, norm, W, t, self.device, base=norm.base(W, lags, self.static))
        return acc / len(self.parts)

    def predict(self, X: np.ndarray, t) -> np.ndarray:
        """X: (N, 17, 13, 4) GFS horario consecutivo, físico. Devuelve (N, 70, 35, 4) físico, fila 0 = sur."""
        return temporal_smooth(self.predict_raw(X, t), t, self.smooth)
