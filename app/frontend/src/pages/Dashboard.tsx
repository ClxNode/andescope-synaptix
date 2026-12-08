import { useState } from 'react'
import { api } from '../api'
import { useApp } from '../App'
import { fmtLima, fmtT } from '../colors'
import GridMap from '../components/GridMap'
import LineChart from '../components/LineChart'
import { Card, ErrorBox, Legend, Spinner, Stat, TimeSlider } from '../components/ui'
import { useAsync } from '../hooks'

export default function Dashboard() {
  const { forecast: fc, runId, times, labels, locations, domain, go } = useApp()
  // Por defecto, la hora más fría del periodo: la más relevante para heladas.
  const coldest = fc.hours.reduce((b, h, i) => (h.model_T_min < fc.hours[b].model_T_min ? i : b), 0)
  const [k, setK] = useState(coldest)
  const field = useAsync(() => api.field('T', 'model', times[k], runId), [k, runId])
  const alerts = useAsync(() => api.alerts(0, 2, runId), [runId])
  const h = fc.hours[k]
  const maxWind = Math.max(...fc.hours.map(x => x.model_wind_max))
  const frostHours = fc.hours.filter(x => x.agri_frost_fraction > 0).length
  const scale = { min: Math.floor(fc.period_T_min), max: Math.ceil(fc.period_T_max) }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-2xl font-bold text-white lg:text-3xl">Panel meteorológico</h1>
        <p className="mt-1 max-w-3xl text-sm text-slate-400">
          Inteligencia meteorológica de alta resolución para proteger las decisiones en los Andes. El pronóstico global GFS (~27 km)
          se transforma con IA en mapas de ~3 km que distinguen valles, laderas y nevados.
        </p>
      </div>

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        <Stat label="T mínima del periodo" value={fmtT(fc.period_T_min)} tone="cold" hint="en el área de 3 km" />
        <Stat label="T máxima del periodo" value={fmtT(fc.period_T_max)} tone="warm" hint="en el área de 3 km" />
        <Stat label="Área bajo 0 °C" value={alerts.data ? `${alerts.data.area_below_threshold_pct.toFixed(0)} %` : '…'} tone="alert" hint="algún momento del periodo" />
        <Stat label={`Mínima bajo ${(fc.agri_max_elev_m / 1000).toFixed(0)} 000 m`} value={fmtT(fc.agri_T_min)} tone={fc.agri_T_min < 0 ? 'alert' : 'cold'} hint={`zonas agrícolas · ${frostHours} h con helada`} />
        <Stat label="Viento máx. (modelo)" value={`${maxWind.toFixed(1)} m/s`} hint="a 10 m en el dominio" />
      </div>

      <div className="grid gap-6 xl:grid-cols-3">
        <Card className="xl:col-span-2" title="Temperatura a 2 m · ANDESCOPE (~3 km)"
          subtitle={<>Hora mostrada: <b className="text-sky-200">{fmtLima(h.time_lima)}</b> (Lima) · rango en el área {fmtT(h.model_T_min)} a {fmtT(h.model_T_max)}</>}
          right={<button onClick={() => go('mapa')} className="text-xs text-sky-300 hover:underline">Abrir mapa completo →</button>}>
          <div className="h-[460px]">
            {field.error ? <ErrorBox error={field.error} onRetry={field.reload} /> :
              <GridMap field={field.data && { ...field.data, var: 'T' }} locations={locations} domain={domain}
                onPick={(lat, lon) => go('consulta', { lat: lat.toFixed(4), lon: lon.toFixed(4) })} />}
          </div>
          <div className="mt-3 grid gap-3 md:grid-cols-2">
            <TimeSlider times={times} labels={labels} value={k} onChange={setK} />
            <Legend v="T" min={scale.min} max={scale.max} unit="°C" />
          </div>
        </Card>

        <Card title="Posibles alertas" subtitle="Umbral orientativo: 0 °C · precaución hasta 2 °C"
          right={<button onClick={() => go('alertas')} className="text-xs text-sky-300 hover:underline">Ver todas →</button>}>
          {alerts.loading && <Spinner />}
          {alerts.error && <ErrorBox error={alerts.error} onRetry={alerts.reload} />}
          <ul className="space-y-2">
            {alerts.data?.locations.slice(0, 7).map(a => (
              <li key={a.id} className="flex items-center justify-between rounded-lg bg-navy-950/60 px-3 py-2 ring-1 ring-white/5">
                <div>
                  <div className="text-sm font-medium text-white">{a.name}</div>
                  <div className="text-[11px] text-slate-400">{a.elevation_m.toFixed(0)} m · mín. {fmtLima(a.time_lima)}</div>
                </div>
                <div className="text-right">
                  <div className="font-mono text-sm tabular-nums text-white">{fmtT(a.T_min_c)}</div>
                  <LevelBadge level={a.level} />
                </div>
              </li>
            ))}
          </ul>
        </Card>
      </div>

      <Card title="Evolución horaria en el área" subtitle="Temperatura mínima del dominio: el GFS original no ve el frío de las zonas altas que sí resuelve el modelo">
        <LineChart labels={labels} unit="°C" refLine={{ y: 0, label: '0 °C' }}
          series={[
            { name: 'Mínima ANDESCOPE (3 km)', color: '#38bdf8', values: fc.hours.map(x => x.model_T_min) },
            { name: 'Mínima GFS (27 km)', color: '#a78bfa', values: fc.hours.map(x => x.gfs_T_min_dominio), dashed: true },
            { name: 'Mínima ANDESCOPE < 4 000 m', color: '#34d399', values: fc.hours.map(x => x.agri_T_min) },
            { name: 'Media ANDESCOPE', color: '#fbbf24', values: fc.hours.map(x => x.model_T_mean) },
          ]} />
      </Card>

      <Card title="Procedencia de los datos">
        <dl className="grid gap-3 text-xs text-slate-300 md:grid-cols-4">
          <div><dt className="text-slate-500">Entrada</dt><dd>{fc.provenance.input}</dd></div>
          <div><dt className="text-slate-500">Modelo</dt><dd>{fc.provenance.model}</dd></div>
          <div><dt className="text-slate-500">Descarga GFS</dt><dd>{fc.fetched_at_utc.replace('T', ' ').replace('Z', ' UTC')}</dd></div>
          <div><dt className="text-slate-500">Inferencia</dt><dd>{fc.n_hours} horas en {fc.inference_seconds.toFixed(2)} s · salida {fc.grid.model.shape.join('×')} por hora</dd></div>
        </dl>
      </Card>
    </div>
  )
}

export function LevelBadge({ level }: { level: string }) {
  const c = level === 'alta' ? 'bg-rose-500/20 text-rose-200 ring-rose-400/40' : level === 'precaución' ? 'bg-amber-500/15 text-amber-200 ring-amber-400/40' : 'bg-emerald-500/10 text-emerald-200 ring-emerald-400/30'
  return <span className={`mt-0.5 inline-block rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide ring-1 ${c}`}>{level === 'alta' ? 'Atención alta' : level}</span>
}
