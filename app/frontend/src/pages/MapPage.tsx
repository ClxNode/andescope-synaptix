import { useState } from 'react'
import { api, type Var } from '../api'
import { useApp } from '../App'
import { fmtLima } from '../colors'
import GridMap, { sampleField } from '../components/GridMap'
import { Card, ErrorBox, Legend, Spinner, TimeSlider, VarTabs } from '../components/ui'
import { useAsync } from '../hooks'

export default function MapPage() {
  const { runId, times, labels, locations, domain, go, forecast } = useApp()
  const [k, setK] = useState(0)
  const [v, setV] = useState<Var>('T')
  const [pick, setPick] = useState<[number, number] | null>(null)
  const [opacity, setOpacity] = useState(0.85)
  const f = useAsync(() => api.field(v, 'model', times[k], runId), [v, k, runId])
  const val = pick && f.data ? sampleField(f.data, pick[0], pick[1]) : null
  const g = forecast.grid.model

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="font-display text-2xl font-bold text-white">Mapa inteligente</h1>
          <p className="text-sm text-slate-400">Salida del modelo a {g.shape[0]}×{g.shape[1]} celdas (~{g.approx_km} km). Haz clic para seleccionar una ubicación.</p>
        </div>
        <VarTabs value={v} onChange={setV} />
      </div>
      <div className="grid gap-4 xl:grid-cols-[1fr_300px]">
        <Card>
          <div className="h-[68vh] min-h-[420px]">
            {f.error ? <ErrorBox error={f.error} onRetry={f.reload} /> :
              <GridMap field={f.data} locations={locations} domain={domain} selected={pick} onPick={(a, b) => setPick([a, b])} opacity={opacity} />}
          </div>
          <div className="mt-3"><TimeSlider times={times} labels={labels} value={k} onChange={setK} /></div>
        </Card>
        <div className="space-y-4">
          <Card title="Leyenda">
            {f.data ? <Legend v={v} min={f.data.min} max={f.data.max} unit={f.data.unit} /> : <Spinner />}
            <p className="mt-2 text-[11px] text-slate-400">Escala ajustada al rango de la hora mostrada. {v === 'T' && 'Tonos violeta/azul: bajo 0 °C.'}</p>
            <label className="mt-3 block text-[11px] text-slate-400">Opacidad de la capa
              <input type="range" min={0.2} max={1} step={0.05} value={opacity} onChange={e => setOpacity(+e.target.value)} className="w-full accent-sky-400" />
            </label>
          </Card>
          <Card title="Ubicación seleccionada">
            {pick ? (
              <div className="space-y-2 text-sm">
                <div className="font-mono text-xs text-slate-300">lat {pick[0].toFixed(4)} · lon {pick[1].toFixed(4)}</div>
                {val !== null && f.data ? <div className="font-display text-3xl font-semibold text-white">{val.toFixed(1)} <span className="text-base text-slate-400">{f.data.unit}</span></div>
                  : <div className="text-amber-200">Fuera del dominio de alta resolución.</div>}
                <div className="text-xs text-slate-400">{fmtLima(f.data?.time_lima ?? forecast.hours[k].time_lima)} (Lima)</div>
                {val !== null && <button onClick={() => go('consulta', { lat: pick[0].toFixed(4), lon: pick[1].toFixed(4) })} className="mt-2 w-full rounded-lg bg-sky-500 px-3 py-2 text-xs font-medium text-white hover:bg-sky-400">Ver pronóstico completo del punto →</button>}
              </div>
            ) : <p className="text-sm text-slate-400">Haz clic en el mapa o en un marcador.</p>}
          </Card>
          <Card title="Datos de la capa">
            <dl className="space-y-1 text-xs text-slate-300">
              <div className="flex justify-between"><dt className="text-slate-500">Resolución</dt><dd>{g.dlat_deg.toFixed(4)}° × {g.dlon_deg.toFixed(4)}°</dd></div>
              <div className="flex justify-between"><dt className="text-slate-500">Latitud</dt><dd>{Math.min(...g.lats).toFixed(2)}° a {Math.max(...g.lats).toFixed(2)}°</dd></div>
              <div className="flex justify-between"><dt className="text-slate-500">Longitud</dt><dd>{Math.min(...g.lons).toFixed(2)}° a {Math.max(...g.lons).toFixed(2)}°</dd></div>
              <div className="flex justify-between"><dt className="text-slate-500">Relieve</dt><dd>{forecast.grid.dem.min_m.toFixed(0)}–{forecast.grid.dem.max_m.toFixed(0)} m</dd></div>
            </dl>
          </Card>
        </div>
      </div>
    </div>
  )
}
