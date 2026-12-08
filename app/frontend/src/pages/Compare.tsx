import { useState } from 'react'
import { api, type Var } from '../api'
import { useApp } from '../App'
import { fmtLima } from '../colors'
import GridMap from '../components/GridMap'
import { Card, ErrorBox, Legend, TimeSlider, VarTabs } from '../components/ui'
import { useAsync } from '../hooks'

export default function Compare() {
  const { runId, times, labels, forecast, domain, locations } = useApp()
  const coldest = forecast.hours.reduce((b, h, i) => (h.model_T_min < forecast.hours[b].model_T_min ? i : b), 0)
  const [k, setK] = useState(coldest)
  const [v, setV] = useState<Var>('T')
  const [view, setView] = useState<{ c: [number, number]; z: number } | undefined>()
  const gfs = useAsync(() => api.field(v, 'gfs', times[k], runId), [v, k, runId])
  const mod = useAsync(() => api.field(v, 'model', times[k], runId), [v, k, runId])
  const G = forecast.grid
  const err = gfs.error || mod.error

  // Rango del GFS solo dentro del dominio de alta resolución, para comparar con justicia.
  let gMin = NaN, gMax = NaN
  if (gfs.data) {
    const vals: number[] = []
    gfs.data.lats.forEach((la, i) => gfs.data!.lons.forEach((lo, j) => {
      if (la >= domain[0][0] - 0.125 && la <= domain[1][0] + 0.125 && lo >= domain[0][1] - 0.125 && lo <= domain[1][1] + 0.125) vals.push(gfs.data!.values[i][j])
    }))
    gMin = Math.min(...vals); gMax = Math.max(...vals)
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="font-display text-2xl font-bold text-white">GFS vs ANDESCOPE</h1>
          <p className="text-sm text-slate-400">Misma hora, misma escala de color. Los mapas se mueven juntos: haz zoom en un valle para ver la diferencia.</p>
        </div>
        <VarTabs value={v} onChange={setV} />
      </div>

      {err && <ErrorBox error={err} />}

      <div className="grid gap-4 lg:grid-cols-2">
        <Card title={<span className="flex items-center gap-2"><span className="rounded bg-violet-500/20 px-1.5 py-0.5 text-[10px] font-bold text-violet-200">ENTRADA</span>Pronóstico GFS original</span>}
          subtitle={`Grilla ${G.gfs.shape[0]}×${G.gfs.shape[1]} · 0.25° ≈ ${G.gfs.approx_km} km por celda`}>
          <div className="h-[56vh] min-h-[380px]">
            <GridMap field={gfs.data} domain={domain} showCells view={view} onView={setView} locations={locations} />
          </div>
          <div className="mt-2 text-xs text-slate-400">Rango sobre el área recuadrada: <b className="text-slate-200">{isNaN(gMin) ? '…' : `${gMin.toFixed(1)} a ${gMax.toFixed(1)} ${gfs.data?.unit}`}</b></div>
        </Card>
        <Card title={<span className="flex items-center gap-2"><span className="rounded bg-sky-500/20 px-1.5 py-0.5 text-[10px] font-bold text-sky-200">SALIDA IA</span>ANDESCOPE (downscaling)</span>}
          subtitle={`Grilla ${G.model.shape[0]}×${G.model.shape[1]} · ${G.model.dlat_deg.toFixed(4)}° ≈ ${G.model.approx_km} km por celda`}>
          <div className="h-[56vh] min-h-[380px]">
            <GridMap field={mod.data} domain={domain} view={view} onView={setView} locations={locations} />
          </div>
          <div className="mt-2 text-xs text-slate-400">Rango en el área: <b className="text-slate-200">{mod.data ? `${mod.data.min.toFixed(1)} a ${mod.data.max.toFixed(1)} ${mod.data.unit}` : '…'}</b></div>
        </Card>
      </div>

      <Card>
        <div className="grid gap-4 md:grid-cols-2">
          <TimeSlider times={times} labels={labels} value={k} onChange={setK} />
          {mod.data && gfs.data && <Legend v={v} min={Math.min(mod.data.min, gMin)} max={Math.max(mod.data.max, gMax)} unit={mod.data.unit} />}
        </div>
      </Card>

      <div className="grid gap-4 md:grid-cols-3">
        <Card title="Resolución verificada">
          <table className="w-full text-xs">
            <thead className="text-slate-500"><tr><th className="text-left font-normal" /><th className="text-right font-normal">GFS</th><th className="text-right font-normal">ANDESCOPE</th></tr></thead>
            <tbody className="font-mono text-slate-200">
              <tr><td className="py-1 font-sans text-slate-400">Celdas</td><td className="text-right">{gfs.data?.shape.join('×') ?? '…'}</td><td className="text-right">{mod.data?.shape.join('×') ?? '…'}</td></tr>
              <tr><td className="py-1 font-sans text-slate-400">Tamaño de celda</td><td className="text-right">~{G.gfs.approx_km} km</td><td className="text-right">~{G.model.approx_km} km</td></tr>
              <tr><td className="py-1 font-sans text-slate-400">Celdas sobre el área</td><td className="text-right">~{Math.round(((domain[1][0] - domain[0][0]) / 0.25) * ((domain[1][1] - domain[0][1]) / 0.25))}</td><td className="text-right">{G.model.shape[0] * G.model.shape[1]}</td></tr>
            </tbody>
          </table>
          <p className="mt-2 text-[11px] text-slate-500">Dimensiones leídas de las respuestas reales de la API, no fijadas en la interfaz.</p>
        </Card>
        <Card title="¿Qué aporta el modelo?" className="md:col-span-2">
          <p className="text-sm leading-relaxed text-slate-300">
            En una celda de ~27 km el GFS promedia un valle a 2 500 m con nevados de más de 6 000 m. ANDESCOPE usa el relieve
            ({G.dem.min_m.toFixed(0)}–{G.dem.max_m.toFixed(0)} m) y lo aprendido de simulaciones WRF de alta resolución para redistribuir
            la temperatura, la humedad y el viento dentro de cada celda. Hora mostrada: <b>{fmtLima(forecast.hours[k].time_lima)}</b> (Lima).
          </p>
        </Card>
      </div>
    </div>
  )
}
