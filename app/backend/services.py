"""
Servicios de ANDESCOPE: carga del modelo, pronóstico GFS (con caché) e inferencia.

Flujo: Open-Meteo GFS (17x13, gfs_forecast.py) -> andescope.core.Predictor (mismos pesos que
la submission de Kaggle) -> mapas 70x35 (~3 km) de RH, T, U, V.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(APP))

from andescope.core import VARS, Predictor  # noqa: E402
from gfs_forecast import LATS as GFS_LATS, LONS as GFS_LONS, get_gfs_forecast  # noqa: E402

DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
CACHE = APP / "gfs_cache.npz"
CACHE_MAX_AGE_H = 3.0
AGRI_MAX_ELEV_M = 4000.0   # límite aproximado de la agricultura altoandina (referencia, configurable)

# Lugares de referencia dentro del dominio WRF (coordenadas aproximadas de centros poblados / hitos).
LOCATIONS = [
    {"id": "huaraz", "name": "Huaraz", "lat": -9.527, "lon": -77.528, "type": "ciudad"},
    {"id": "carhuaz", "name": "Carhuaz", "lat": -9.282, "lon": -77.646, "type": "ciudad"},
    {"id": "yungay", "name": "Yungay", "lat": -9.139, "lon": -77.744, "type": "ciudad"},
    {"id": "caraz", "name": "Caraz", "lat": -9.048, "lon": -77.810, "type": "ciudad"},
    {"id": "recuay", "name": "Recuay", "lat": -9.722, "lon": -77.456, "type": "ciudad"},
    {"id": "catac", "name": "Cátac", "lat": -9.800, "lon": -77.430, "type": "agrícola"},
    {"id": "chavin", "name": "Chavín de Huántar", "lat": -9.587, "lon": -77.177, "type": "ciudad"},
    {"id": "huari", "name": "Huari", "lat": -9.347, "lon": -77.171, "type": "ciudad"},
    {"id": "pomabamba", "name": "Pomabamba", "lat": -8.820, "lon": -77.461, "type": "ciudad"},
    {"id": "chiquian", "name": "Chiquián", "lat": -10.152, "lon": -77.158, "type": "ciudad"},
    {"id": "aija", "name": "Aija", "lat": -9.780, "lon": -77.610, "type": "agrícola"},
    {"id": "pastoruri", "name": "Nevado Pastoruri", "lat": -9.920, "lon": -77.180, "type": "montaña"},
    {"id": "huascaran", "name": "Huascarán (cumbre)", "lat": -9.122, "lon": -77.604, "type": "montaña"},
]


def fix_hour00(Y: np.ndarray, times: np.ndarray):
    """
    Corrección SOLO del producto (no de la submission): la data WRF oficial tiene una discontinuidad
    sistemática a las 00 UTC (p. ej. en Huaraz la T media es 7.0 °C a 00 UTC frente a 13.3 °C a 23 UTC
    y 12.1 °C a 01 UTC en el train), que el modelo aprende. Para no generar alertas espurias a las
    19:00 de Lima, la hora 00 UTC se reemplaza por el promedio de las horas vecinas cuando existen.
    """
    from datetime import datetime as _dt
    ts = [_dt.strptime(t, "%Y%m%d%H") for t in times]
    Y = Y.copy()
    n = 0
    for k, t in enumerate(ts):
        if t.hour == 0 and 0 < k < len(ts) - 1 and (ts[k + 1] - ts[k - 1]).total_seconds() == 7200:
            Y[k] = 0.5 * (Y[k - 1] + Y[k + 1])
            n += 1
    return Y, n


def lima(t_utc: str) -> str:
    return (datetime.strptime(str(t_utc), "%Y%m%d%H") - timedelta(hours=5)).strftime("%Y-%m-%dT%H:00-05:00")


@dataclass
class Run:
    """Un pronóstico procesado: GFS original + salida del modelo."""
    source: str                     # "gfs_actual" o "gfs_historico"
    X: np.ndarray                   # (N, 17, 13, 4) GFS, fila 0 = norte
    Y: np.ndarray                   # (N, 70, 35, 4) modelo, fila 0 = sur
    times: np.ndarray               # 'YYYYMMDDHH' UTC
    fetched_at: str
    infer_seconds: float
    params: dict = field(default_factory=dict)


class AndescopeService:
    def __init__(self):
        self.lock = threading.Lock()
        self.static = None
        self.predictor: Predictor | None = None
        self.load_error: str | None = None
        self.current: Run | None = None
        self.history: dict[str, Run] = {}
        self._load()

    # ------------------------------------------------------------------ carga
    def _load(self):
        try:
            self.static = dict(np.load(DATA / "static.npz"))
        except FileNotFoundError:
            self.load_error = "Falta data/static.npz (bájalo de Kaggle, ver README)."
            return
        try:
            self.predictor = Predictor(MODELS, self.static)
        except FileNotFoundError as e:
            self.load_error = f"Faltan los pesos del modelo en models/: {e.filename}"
        except Exception as e:  # pesos incompatibles, etc.
            self.load_error = f"No se pudo cargar el modelo: {e}"

    @property
    def ready(self) -> bool:
        return self.predictor is not None

    # ------------------------------------------------------------------ grillas
    def grid_info(self):
        s = self.static
        wl, wo = s["wrf_lats"].astype(float), s["wrf_lons"].astype(float)
        return {
            "model": {"shape": [len(wl), len(wo)], "row0": "sur",
                      "lats": wl.round(5).tolist(), "lons": wo.round(5).tolist(),
                      "dlat_deg": float(np.diff(wl).mean()), "dlon_deg": float(np.diff(wo).mean()),
                      "approx_km": round(float(np.diff(wl).mean()) * 111.0, 2)},
            "gfs": {"shape": [len(GFS_LATS), len(GFS_LONS)], "row0": "norte",
                    "lats": GFS_LATS.tolist(), "lons": GFS_LONS.tolist(),
                    "dlat_deg": 0.25, "dlon_deg": 0.25, "approx_km": round(0.25 * 111.0, 1)},
            "dem": {"min_m": float(s["dem"].min()), "max_m": float(s["dem"].max())},
        }

    def nearest_cell(self, lat, lon):
        s = self.static
        i = int(np.abs(s["wrf_lats"] - lat).argmin())
        j = int(np.abs(s["wrf_lons"] - lon).argmin())
        return i, j

    def in_domain(self, lat, lon) -> bool:
        s = self.static
        h = 0.5 * abs(float(np.diff(s["wrf_lats"]).mean()))
        w = 0.5 * abs(float(np.diff(s["wrf_lons"]).mean()))
        return (s["wrf_lats"].min() - h <= lat <= s["wrf_lats"].max() + h and
                s["wrf_lons"].min() - w <= lon <= s["wrf_lons"].max() + w)

    def gfs_at(self, X, lat, lon):
        """Bilineal del GFS original en un punto: (N, 4)."""
        la = GFS_LATS[::-1]
        Xs = X[:, ::-1]
        fi = float(np.interp(lat, la, np.arange(len(la))))
        fj = float(np.interp(lon, GFS_LONS, np.arange(len(GFS_LONS))))
        i0, j0 = min(int(fi), len(la) - 2), min(int(fj), len(GFS_LONS) - 2)
        di, dj = fi - i0, fj - j0
        return ((Xs[:, i0, j0] * (1 - dj) + Xs[:, i0, j0 + 1] * dj) * (1 - di)
                + (Xs[:, i0 + 1, j0] * (1 - dj) + Xs[:, i0 + 1, j0 + 1] * dj) * di)

    # ------------------------------------------------------------------ pronóstico
    def _infer(self, X, times, source, params) -> Run:
        t0 = time.time()
        Y = self.predictor.predict(X, times)
        assert Y.shape[1:] == (70, 35, 4), Y.shape
        Y, n_fix = fix_hour00(Y, np.asarray(times).astype(str))
        params = {**params, "correccion_00utc_horas": n_fix}
        return Run(source, X, Y, np.asarray(times).astype(str),
                   datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                   round(time.time() - t0, 3), params)

    def get_current(self, force=False, hours=48) -> Run:
        """Pronóstico GFS actual (caché en disco de 3 h) pasado por el modelo."""
        with self.lock:
            fresh_cache = CACHE.exists() and (time.time() - CACHE.stat().st_mtime) / 3600 < CACHE_MAX_AGE_H
            if self.current is not None and not force and fresh_cache:
                return self.current
            X, times = get_gfs_forecast(forecast_hours=hours, past_hours=2,
                                        cache_path=str(CACHE), cache_max_age_h=0 if force else CACHE_MAX_AGE_H)
            self.current = self._infer(X, times, "gfs_actual", {"forecast_hours": hours})
            self.current.fetched_at = datetime.fromtimestamp(CACHE.stat().st_mtime, timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ")
            return self.current

    def get_historical(self, start_date: str, end_date: str) -> Run:
        key = f"{start_date}_{end_date}"
        with self.lock:
            if key not in self.history:
                X, times = get_gfs_forecast(start_date=start_date, end_date=end_date)
                self.history[key] = self._infer(X, times, "gfs_historico",
                                                {"start_date": start_date, "end_date": end_date})
            return self.history[key]

    def get_run(self, run_id: str | None) -> Run:
        if not run_id or run_id == "actual":
            return self.get_current()
        if run_id in self.history:
            return self.history[run_id]
        raise KeyError(run_id)

    # ------------------------------------------------------------------ resúmenes
    @staticmethod
    def run_id(run: Run) -> str:
        if run.source == "gfs_actual":
            return "actual"
        return f"{run.params['start_date']}_{run.params['end_date']}"

    def summary(self, run: Run):
        Tm = run.Y[..., 1] - 273.15
        Tg = run.X[..., 1] - 273.15
        agri = self.static["dem"] < AGRI_MAX_ELEV_M          # zonas habitadas/agrícolas
        hours = []
        for k, t in enumerate(run.times):
            hours.append({
                "time_utc": t, "time_lima": lima(t),
                "model_T_min": round(float(Tm[k].min()), 2), "model_T_max": round(float(Tm[k].max()), 2),
                "model_T_mean": round(float(Tm[k].mean()), 2),
                "gfs_T_min_dominio": round(float(self._gfs_domain(Tg[k]).min()), 2),
                "gfs_T_max_dominio": round(float(self._gfs_domain(Tg[k]).max()), 2),
                "model_RH_mean": round(float(run.Y[k, ..., 0].mean()), 1),
                "model_wind_max": round(float(np.hypot(run.Y[k, ..., 2], run.Y[k, ..., 3]).max()), 2),
                "frost_fraction": round(float((Tm[k] < 0).mean()), 4),
                "agri_T_min": round(float(Tm[k][agri].min()), 2),
                "agri_frost_fraction": round(float((Tm[k][agri] < 0).mean()), 4),
            })
        return {
            "run_id": self.run_id(run), "source": run.source, "params": run.params,
            "fetched_at_utc": run.fetched_at, "inference_seconds": run.infer_seconds,
            "n_hours": len(run.times), "first_utc": run.times[0], "last_utc": run.times[-1],
            "period_T_min": round(float(Tm.min()), 2), "period_T_max": round(float(Tm.max()), 2),
            "agri_max_elev_m": AGRI_MAX_ELEV_M, "agri_T_min": round(float(Tm[:, agri].min()), 2),
            "hours": hours,
        }

    def _gfs_domain(self, g2d):
        """Celdas GFS que cubren el dominio WRF (para comparar rangos con justicia)."""
        s = self.static
        rows = (GFS_LATS >= s["wrf_lats"].min() - 0.25) & (GFS_LATS <= s["wrf_lats"].max() + 0.25)
        cols = (GFS_LONS >= s["wrf_lons"].min() - 0.25) & (GFS_LONS <= s["wrf_lons"].max() + 0.25)
        return g2d[np.ix_(rows, cols)]

    def field(self, run: Run, k: int, var: str, source: str):
        v = VARS.index(var)
        conv = (lambda a: a - 273.15) if var == "T" else (lambda a: a)
        if source == "model":
            arr = conv(run.Y[k, ..., v])                 # fila 0 = sur
            lats, lons = self.static["wrf_lats"], self.static["wrf_lons"]
        else:
            arr = conv(run.X[k, ..., v])[::-1]           # GFS -> fila 0 = sur, para uniformar
            lats, lons = GFS_LATS[::-1], GFS_LONS
        return {
            "var": var, "unit": "°C" if var == "T" else ("%" if var == "RH" else "m/s"),
            "source": source, "time_utc": run.times[k], "time_lima": lima(run.times[k]),
            "shape": list(arr.shape), "row0": "sur",
            "lats": np.asarray(lats, float).round(5).tolist(), "lons": np.asarray(lons, float).round(5).tolist(),
            "min": round(float(arr.min()), 2), "max": round(float(arr.max()), 2),
            "values": np.asarray(arr, float).round(2).tolist(),
        }

    def point(self, run: Run, lat, lon):
        i, j = self.nearest_cell(lat, lon)
        g = self.gfs_at(run.X, lat, lon)
        s = self.static
        series = []
        for k, t in enumerate(run.times):
            y = run.Y[k, i, j]
            series.append({
                "time_utc": t, "time_lima": lima(t),
                "T_c": round(float(y[1] - 273.15), 2), "RH": round(float(np.clip(y[0], 0, 100)), 1),
                "U": round(float(y[2]), 2), "V": round(float(y[3]), 2),
                "wind": round(float(np.hypot(y[2], y[3])), 2),
                "gfs_T_c": round(float(g[k, 1] - 273.15), 2), "gfs_RH": round(float(g[k, 0]), 1),
            })
        return {
            "query": {"lat": lat, "lon": lon},
            "cell": {"row": i, "col": j, "lat": float(s["wrf_lats"][i]), "lon": float(s["wrf_lons"][j]),
                     "elevation_m": round(float(s["dem"][i, j]), 0)},
            "series": series,
        }

    def alerts(self, run: Run, threshold_c: float, caution_margin_c: float):
        Tm = run.Y[..., 1] - 273.15
        tmin = Tm.min(0)
        out = []
        for loc in LOCATIONS:
            i, j = self.nearest_cell(loc["lat"], loc["lon"])
            k = int(Tm[:, i, j].argmin())
            tv = float(Tm[k, i, j])
            if tv < threshold_c:
                level = "alta"
            elif tv < threshold_c + caution_margin_c:
                level = "precaución"
            else:
                level = "sin alerta"
            hours_below = int((Tm[:, i, j] < threshold_c).sum())
            out.append({**loc, "elevation_m": round(float(self.static["dem"][i, j]), 0),
                        "T_min_c": round(tv, 2), "time_utc": run.times[k], "time_lima": lima(run.times[k]),
                        "hours_below_threshold": hours_below, "level": level,
                        "recommendation": _recommend(level, loc["type"])})
        order = {"alta": 0, "precaución": 1, "sin alerta": 2}
        out.sort(key=lambda r: (order[r["level"]], r["T_min_c"]))
        below = tmin < threshold_c
        return {
            "threshold_c": threshold_c, "caution_margin_c": caution_margin_c,
            "disclaimer": ("Alertas orientativas basadas en umbrales configurables sobre la temperatura del aire a 2 m "
                           "pronosticada por el modelo. No confirman daño agrícola: la sensibilidad depende del "
                           "cultivo, su fase y las condiciones locales."),
            "area_below_threshold_pct": round(100 * float(below.mean()), 1),
            "domain_T_min_c": round(float(tmin.min()), 2),
            "tmin_map": {"values": tmin.round(2).tolist(), "row0": "sur"},
            "locations": out,
        }

    def metrics(self):
        f = REPORTS / "results.json"
        meta = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        cfg = self.predictor.cfg if self.predictor else None
        return {"model_loaded": self.ready, "config": cfg, "evaluation": meta}


def _recommend(level, kind):
    if kind == "montaña":
        return {"alta": "Zona de alta montaña: frío intenso previsto. Información de referencia para expediciones.",
                "precaución": "Temperaturas cercanas al umbral en altura.",
                "sin alerta": "Sin temperaturas bajo el umbral en el periodo."}[level]
    return {
        "alta": ("Temperatura prevista bajo el umbral. Considere medidas preventivas habituales "
                 "(riego previo, coberturas, protección de animales) y verifique con observación local."),
        "precaución": "Temperatura cercana al umbral. Esté atento a la madrugada y revise el pronóstico actualizado.",
        "sin alerta": "No se prevén temperaturas bajo el umbral en el periodo consultado.",
    }[level]
