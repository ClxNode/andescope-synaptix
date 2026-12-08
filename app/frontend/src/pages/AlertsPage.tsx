import { useMemo, useState } from 'react'
import { api } from '../api'
import { useApp } from '../App'
import { fmtLima, fmtT } from '../colors'
import GridMap from '../components/GridMap'
import { Card, ErrorBox, Legend, Spinner, Stat } from '../components/ui'
import { useAsync } from '../hooks'
import { LevelBadge } from './Dashboard'
import { fieldFromTmin } from './PointQuery'

const PRESETS = [
  { label: 'Helada (0 °C)', v: 0 },
  { label: 'Moderado (−1 °C)', v: -1 },
  { label: 'Helada fuerte (−3 °C)', v: -3 },
  { label: 'Frío para ganado (2 °C)', v: 2 },
]

export default function AlertsPage() {
  const { runId, domain, go } = useApp()
  const [th, setTh] = useState(0)
  const [margin, setMargin] = useState(2)
  const a = useAsync(() => api.alerts(th, margin, runId), [th, margin, runId])
  const field = useMemo(() => a.data ? { var: 'T' as const, unit: '°C', source: 'model' as const, time_utc: '', time_lima: '', ...fieldFromTmin(a.data.tmin_map.values, domain) } : null, [a.data, domain])
  const colorFor = (l: { id: string }) => {
    const r = a.data?.locations.find(x => x.id === l.id)
    return r?.level === 'alta' ? '#f43f5e' : r?.level === 'precaución' ? '#f59e0b' : '#34d399'
  }
  const counts = a.data ? { alta: a.data.locations.filter(l => l.level === 'alta').length, prec: a.data.locations.filter(l => l.level === 'precaución').length } : null

  return (
    <div className="space-y-4">
      <div>
        <h1 className="font-display text-2xl font-bold text-white">Alertas agrícolas orientativas</h1>
        <p className="max-w-3xl text-sm text-slate-400">Detecta zonas donde el modelo prevé temperaturas por debajo de un umbral que tú configuras. Pensado para planificar riegos, coberturas o el resguardo de animales antes de la madrugada.</p>
      </div>

      <div className="rounded-xl border border-amber-400/30 bg-amber-950/30 p-3 text-xs leading-relaxed text-amber-100">
        <b>Aviso:</b> {a.data?.disclaimer ?? 'Alertas orientativas basadas en umbrales configurables. No confirman daño agrícola.'}
        <span className="block text-amber-200/70">Los umbrales son referencias generales: la tolerancia real depende del cultivo, la variedad y su fase. Sin validación agronómica.</span>
      </div>

      <Card title="Umbral configurado">
        <div className="grid gap-4 md:grid-cols-[1fr_1fr_auto]">
          <label className="text-xs text-slate-400">Temperatura umbral: <b className="text-white">{fmtT(th)}</b>
            <input type="range" min={-8} max={6} step={0.5} value={th} onChange={e => setTh(+e.target.value)} className="w-full accent-rose-400" />
          </label>
          <label className="text-xs text-slate-400">Margen de precaución: <b className="text-white">+{margin.toFixed(1)} °C</b>
            <input type="range" min={0} max={5} step={0.5} value={margin} onChange={e => setMargin(+e.target.value)} className="w-full accent-amber-400" />
          </label>
          <div className="flex flex-wrap items-center gap-1.5">
            {PRESETS.map(p => <button key={p.label} onClick={() => setTh(p.v)} className={`rounded-full px-2.5 py-1 text-[11px] ring-1 ${th === p.v ? 'bg-rose-500/20 text-rose-100 ring-rose-400/40' : 'text-slate-300 ring-white/10 hover:bg-white/5'}`}>{p.label}</button>)}
          </div>
        </div>
      </Card>

      {a.error && <ErrorBox error={a.error} onRetry={a.reload} />}
      {a.loading && !a.data && <Spinner />}
      {a.data && (
        <>
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <Stat label="Área bajo el umbral" value={`${a.data.area_below_threshold_pct.toFixed(1)} %`} tone="alert" hint="del área de 3 km, en algún momento" />
            <Stat label="T mínima del área" value={fmtT(a.data.domain_T_min_c)} tone="cold" />
            <Stat label="Lugares en atención alta" value={counts!.alta} tone="alert" hint={`de ${a.data.locations.length} lugares de referencia`} />
            <Stat label="Lugares en precaución" value={counts!.prec} tone="warm" />
          </div>
          <div className="grid gap-4 xl:grid-cols-[1fr_1.1fr]">
            <Card title="Temperatura mínima del periodo" subtitle="Marcadores: rojo = atención alta, ámbar = precaución, verde = sin alerta">
              <div className="h-[520px]">
                <GridMap field={field} domain={domain} locations={a.data.locations} markerColor={colorFor}
                  onPick={(lat, lon) => go('consulta', { lat: lat.toFixed(4), lon: lon.toFixed(4) })} />
              </div>
              {field && <div className="mt-3"><Legend v="T" min={field.min} max={field.max} unit="°C" /></div>}
            </Card>
            <Card title="Detalle por ubicación">
              <div className="max-h-[600px] space-y-2 overflow-auto pr-1">
                {a.data.locations.map(l => (
                  <div key={l.id} className="rounded-lg bg-navy-950/60 p-3 ring-1 ring-white/5">
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <div className="font-medium text-white">{l.name} <span className="text-[11px] font-normal text-slate-500">· {l.type}</span></div>
                        <div className="font-mono text-[11px] text-slate-400">{l.lat.toFixed(3)}, {l.lon.toFixed(3)} · {l.elevation_m.toFixed(0)} m</div>
                      </div>
                      <div className="text-right">
                        <div className="font-mono text-lg tabular-nums text-white">{fmtT(l.T_min_c)}</div>
                        <LevelBadge level={l.level} />
                      </div>
                    </div>
                    <div className="mt-2 grid grid-cols-3 gap-2 text-[11px] text-slate-400">
                      <span>Umbral: <b className="text-slate-200">{fmtT(a.data!.threshold_c)}</b></span>
                      <span>Mínima: <b className="text-slate-200">{fmtLima(l.time_lima)}</b></span>
                      <span>Horas bajo umbral: <b className="text-slate-200">{l.hours_below_threshold}</b></span>
                    </div>
                    <p className="mt-2 text-xs text-slate-300">{l.recommendation}</p>
                  </div>
                ))}
              </div>
            </Card>
          </div>
        </>
      )}
    </div>
  )
}
