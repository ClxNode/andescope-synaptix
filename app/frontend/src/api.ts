// Cliente de la API de ANDESCOPE (FastAPI). En desarrollo, Vite redirige /api a http://localhost:8000.
const BASE = import.meta.env.VITE_API_URL ?? ''

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  let r: Response
  try {
    r = await fetch(BASE + path, init)
  } catch {
    throw new ApiError(0, 'No se pudo conectar con el servidor de ANDESCOPE. ¿Está corriendo el backend en el puerto 8000?')
  }
  if (!r.ok) {
    let detail = r.statusText
    try {
      const j = await r.json()
      detail = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)
    } catch { /* sin cuerpo JSON */ }
    throw new ApiError(r.status, detail)
  }
  return r.json() as Promise<T>
}

export type Var = 'T' | 'RH' | 'U' | 'V'

export interface Health { status: string; model_loaded: boolean; device: string | null; error: string | null; ensemble_members: number }

export interface HourSummary {
  time_utc: string; time_lima: string
  model_T_min: number; model_T_max: number; model_T_mean: number
  gfs_T_min_dominio: number; gfs_T_max_dominio: number
  model_RH_mean: number; model_wind_max: number; frost_fraction: number
  agri_T_min: number; agri_frost_fraction: number
}

export interface GridInfo {
  model: { shape: [number, number]; lats: number[]; lons: number[]; approx_km: number; dlat_deg: number; dlon_deg: number }
  gfs: { shape: [number, number]; lats: number[]; lons: number[]; approx_km: number }
  dem: { min_m: number; max_m: number }
}

export interface Forecast {
  run_id: string; source: string; params: Record<string, unknown>
  fetched_at_utc: string; inference_seconds: number
  n_hours: number; first_utc: string; last_utc: string
  period_T_min: number; period_T_max: number
  agri_max_elev_m: number; agri_T_min: number
  hours: HourSummary[]; grid: GridInfo
  provenance: Record<string, string>
}

export interface Field {
  var: Var; unit: string; source: 'model' | 'gfs'; time_utc: string; time_lima: string
  shape: [number, number]; lats: number[]; lons: number[]; min: number; max: number
  values: number[][] // fila 0 = sur
}

export interface Location { id: string; name: string; lat: number; lon: number; type: string; elevation_m: number }

export interface PointSeries {
  query: { lat: number; lon: number }
  cell: { row: number; col: number; lat: number; lon: number; elevation_m: number }
  series: { time_utc: string; time_lima: string; T_c: number; RH: number; U: number; V: number; wind: number; gfs_T_c: number; gfs_RH: number }[]
}

export interface AlertLoc extends Location {
  T_min_c: number; time_utc: string; time_lima: string; hours_below_threshold: number
  level: 'alta' | 'precaución' | 'sin alerta'; recommendation: string
}

export interface Alerts {
  threshold_c: number; caution_margin_c: number; disclaimer: string
  area_below_threshold_pct: number; domain_T_min_c: number
  tmin_map: { values: number[][] }
  locations: AlertLoc[]
}

export interface Metrics { model_loaded: boolean; config: Record<string, unknown> | null; evaluation: Record<string, any> }

const q = (o: Record<string, string | number | undefined>) =>
  '?' + Object.entries(o).filter(([, v]) => v !== undefined).map(([k, v]) => `${k}=${encodeURIComponent(String(v))}`).join('&')

export const api = {
  health: () => req<Health>('/api/health'),
  forecast: (run_id = 'actual', refresh = false) => req<Forecast>('/api/forecast' + q({ run_id, refresh: refresh ? 'true' : undefined })),
  field: (v: Var, source: 'model' | 'gfs', time_utc?: string, run_id = 'actual') =>
    req<Field>('/api/forecast/field' + q({ var: v, source, time_utc, run_id })),
  locations: () => req<{ locations: Location[]; domain: { lat_min: number; lat_max: number; lon_min: number; lon_max: number } }>('/api/locations'),
  point: (lat: number, lon: number, run_id = 'actual') => req<PointSeries>('/api/point' + q({ lat, lon, run_id })),
  alerts: (threshold_c: number, caution_margin_c: number, run_id = 'actual') =>
    req<Alerts>('/api/alerts' + q({ threshold_c, caution_margin_c, run_id })),
  metrics: () => req<Metrics>('/api/metrics'),
  predict: (body: { mode: 'actual' | 'historico'; forecast_hours?: number; start_date?: string; end_date?: string }) =>
    req<Omit<Forecast, 'hours' | 'grid' | 'provenance'> & { output_shape: number[]; input_shape: number[] }>('/api/predict', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    }),
}
