"""
ANDESCOPE · API (FastAPI).

    uvicorn app.backend.main:app --port 8000        (desde la raíz del repositorio)
    Documentación Swagger: http://localhost:8000/docs
"""
from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Literal

import requests
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from .services import LOCATIONS, AndescopeService

app = FastAPI(
    title="ANDESCOPE API",
    version="1.0.0",
    description=("Inteligencia meteorológica de alta resolución para proteger las decisiones en los Andes. "
                 "Downscaling del pronóstico GFS (~27 km) a ~3 km con el mismo modelo enviado a Kaggle "
                 "(Hackathon IA PUCP 2026 · equipo SYNAPTIX)."),
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
svc = AndescopeService()


def _require_model():
    if not svc.ready:
        raise HTTPException(503, detail=svc.load_error or "Modelo no disponible.")


def _run(run_id: str | None):
    _require_model()
    try:
        return svc.get_run(run_id)
    except KeyError:
        raise HTTPException(404, detail=f"No existe la corrida '{run_id}'. Créala con POST /api/predict.")
    except requests.RequestException as e:
        raise HTTPException(502, detail=f"No se pudo descargar el GFS de Open-Meteo: {e}")


def _time_index(run, time_utc: str | None) -> int:
    if time_utc is None:
        return 0
    idx = [i for i, t in enumerate(run.times) if t == time_utc]
    if not idx:
        raise HTTPException(422, detail=f"time_utc {time_utc} no está en la corrida "
                                        f"({run.times[0]} a {run.times[-1]}).")
    return idx[0]


# --------------------------------------------------------------------------- endpoints
@app.get("/api/health", tags=["sistema"])
def health():
    """Disponibilidad del sistema y del modelo."""
    dev = svc.predictor.device if svc.ready else None
    return {"status": "ok" if svc.ready else "degraded", "model_loaded": svc.ready,
            "device": dev, "error": svc.load_error,
            "ensemble_members": len(svc.predictor.models) if svc.ready else 0}


@app.get("/api/forecast", tags=["pronóstico"])
def forecast(run_id: str = Query("actual", description="'actual' o el id devuelto por POST /api/predict"),
             refresh: bool = Query(False, description="Fuerza la descarga de un GFS nuevo")):
    """Pronóstico disponible: GFS actual (o una corrida histórica) procesado por el modelo, con resumen horario."""
    _require_model()
    if refresh and run_id == "actual":
        try:
            svc.get_current(force=True)
        except requests.RequestException as e:
            raise HTTPException(502, detail=f"No se pudo descargar el GFS de Open-Meteo: {e}")
    run = _run(run_id)
    return {**svc.summary(run), "grid": svc.grid_info(),
            "provenance": {"input": "GFS global 0.25° vía Open-Meteo (models=gfs_global)",
                           "model": "AndesUNet (ANDESCOPE) · mismos pesos de la submission de Kaggle",
                           "target_training": "WRF 3 km (data oficial Hackathon IA PUCP 2026)"}}


@app.get("/api/forecast/field", tags=["pronóstico"])
def forecast_field(var: Literal["T", "RH", "U", "V"] = "T",
                   source: Literal["model", "gfs"] = "model",
                   time_utc: str | None = Query(None, pattern=r"^\d{10}$"),
                   run_id: str = "actual"):
    """Mapa de una variable a una hora: salida del modelo (70x35) o GFS original (17x13)."""
    run = _run(run_id)
    return svc.field(run, _time_index(run, time_utc), var, source)


class PredictRequest(BaseModel):
    mode: Literal["actual", "historico"] = "actual"
    forecast_hours: int = Field(48, ge=6, le=168, description="Horas hacia adelante (modo actual)")
    start_date: date | None = Field(None, description="YYYY-MM-DD (modo histórico)")
    end_date: date | None = Field(None, description="YYYY-MM-DD (modo histórico)")

    @model_validator(mode="after")
    def _check(self):
        if self.mode == "historico":
            if not self.start_date:
                raise ValueError("start_date es obligatorio en modo histórico")
            end = self.end_date or self.start_date
            if end < self.start_date:
                raise ValueError("end_date debe ser >= start_date")
            if (end - self.start_date).days > 6:
                raise ValueError("máximo 7 días por consulta histórica (límites de Open-Meteo)")
            if end >= date.today():
                raise ValueError("el modo histórico es solo para fechas pasadas")
        return self


@app.post("/api/predict", tags=["pronóstico"])
def predict(req: PredictRequest):
    """Ejecuta el modelo sobre el GFS actual o sobre fechas pasadas del GFS (archivo de Open-Meteo)."""
    _require_model()
    try:
        if req.mode == "actual":
            run = svc.get_current(force=True, hours=req.forecast_hours)
        else:
            end = req.end_date or req.start_date
            run = svc.get_historical(req.start_date.isoformat(), end.isoformat())
    except requests.RequestException as e:
        raise HTTPException(502, detail=f"No se pudo descargar el GFS de Open-Meteo: {e}")
    s = svc.summary(run)
    s.pop("hours")
    return {**s, "output_shape": list(run.Y.shape), "input_shape": list(run.X.shape)}


@app.get("/api/locations", tags=["consulta"])
def locations():
    """Ubicaciones de referencia dentro del dominio de alta resolución."""
    _require_model()
    out = []
    for loc in LOCATIONS:
        i, j = svc.nearest_cell(loc["lat"], loc["lon"])
        out.append({**loc, "elevation_m": round(float(svc.static["dem"][i, j]), 0)})
    g = svc.grid_info()["model"]
    return {"locations": out, "domain": {"lat_min": min(g["lats"]), "lat_max": max(g["lats"]),
                                         "lon_min": min(g["lons"]), "lon_max": max(g["lons"])}}


@app.get("/api/point", tags=["consulta"])
def point(lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=180),
          run_id: str = "actual"):
    """Serie temporal del modelo (celda de 3 km más cercana) y del GFS original en un punto."""
    _require_model()
    if not svc.in_domain(lat, lon):
        raise HTTPException(422, detail="El punto está fuera del dominio de alta resolución (Cordillera Blanca).")
    return svc.point(_run(run_id), lat, lon)


@app.get("/api/alerts", tags=["alertas"])
def alerts(threshold_c: float = Query(0.0, ge=-15, le=10, description="Umbral de temperatura (°C)"),
           caution_margin_c: float = Query(2.0, ge=0, le=10),
           run_id: str = "actual"):
    """Alertas orientativas de temperaturas bajas por ubicación (umbral configurable)."""
    return svc.alerts(_run(run_id), threshold_c, caution_margin_c)


@app.get("/api/metrics", tags=["modelo"])
def metrics():
    """Métricas de validación, configuración del modelo y metadatos de evaluación."""
    return svc.metrics()


# --------------------------------------------------------------------------- frontend compilado (opcional)
DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = DIST / path
        if path and f.is_file() and re.match(r"^[\w\-./]+$", path) and DIST in f.resolve().parents:
            return FileResponse(f)
        return FileResponse(DIST / "index.html")
