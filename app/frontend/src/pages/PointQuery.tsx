import { useState } from 'react'
import { api } from '../api'
import { useApp } from '../App'
import { fmtLima, fmtT } from '../colors'
import GridMap from '../components/GridMap'
import LineChart from '../components/LineChart'
import { Card, ErrorBox, Spinner, Stat } from '../components/ui'
import { useAsync } from '../hooks'

export default function PointQuery() {
  const { runId, locations, domain, params, labels, times } = useApp()
  const init: [number, number] = params.lat ? [+params.lat, +params.lon] : [locations[0].lat, locations[0].lon]
  const [pt, setPt] = useState<[number, number]>(init)
  const [latS, setLatS] = useState(init[0].toFixed(4))
  const [lonS, setLonS] = useState(init[1].toFixed(4))
  const [inputErr, setInputErr] = useState<string | null>(null)
  const p = useAsync(() => api.point(pt[0], pt[1], runId), [pt[0], pt[1], runId])
  const tmin = useAsync(() => api.alerts(0, 2, runId), [runId])

  const setBoth = (a: number, b: number) => { setPt([a, b]); setLatS(a.toFixed(4)); setLonS(b.toFixed(4)); setInputErr(null) }
  const submit = () => {
    const a = parseFloat(latS.replace(',', '.')), b = parseFloat(lonS.replace(',', '.'))
    if (!isFinite(a) || !isFinite(b)) return setInputErr('Ingresa latitud y longitud numéricas (ej. -9.53 y -77.53).')
    if (a < domain[0][0] || a > domain[1][0] || b < domain[0][1] || b > domain[1][1])
      return setInputErr(`Fuera del área de alta resolución: lat ${domain[0][0].toFixed(2)} a ${domain[1][0].toFixed(2)}, lon ${domain[0][1].toFixed(2)} a ${domain[1][1].toFixed(2)}.`)
    setBoth(a, b)
  }
  const s = p.data?.series
  const mn = s ? s.reduce((b, x, i) => (x.T_c < s[b].T_c ? i : b), 0) : 0
  const near = locations.find(l => Math.abs(l.lat - pt[0]) < 1e-3 && Math.abs(l.lon - pt[1]) < 1e-3)

  return (
    <div className="space-y-4">
      <div>
        <h1 className="font-display text-2xl font-bold text-white">Consulta localizada</h1>
        <p className="text-sm text-slate-400">Elige un lugar, escribe coordenadas o haz clic en el mapa. Se usa la celda de ~3 km más cercana.</p>
      </div>
      <div className="grid gap-4 xl:grid-cols-[360px_1fr]">
        <div className="space-y-4">
          <Card title="Ubicación">
            <label className="text-[11px] text-slate-400">Lugar de referencia</label>
            <select value={near?.id ?? ''} onChange={e => { const l = locations.find(x => x.id === e.target.value); if (l) setBoth(l.lat, l.lon) }}
              className="mt-1 w-full rounded-md border border-white/10 bg-navy-950 px-2 py-2 text-sm">
              <option value="">— Punto personalizado —</option>
              {locations.map(l => <option key={l.id} value={l.id}>{l.name} · {l.elevation_m.toFixed(0)} m</option>)}
            </select>
            <div className="mt-3 grid grid-cols-2 gap-2">
              <label className="text-[11px] text-slate-400">Latitud<input value={latS} onChange={e => setLatS(e.target.value)} className="mt-1 w-full rounded-md border border-white/10 bg-navy-950 px-2 py-1.5 font-mono text-sm" /></label>
              <label className="text-[11px] text-slate-400">Longitud<input value={lonS} onChange={e => setLonS(e.target.value)} className="mt-1 w-full rounded-md border border-white/10 bg-navy-950 px-2 py-1.5 font-mono text-sm" /></label>
            </div>
            <button onClick={submit} className="mt-3 w-full rounded-lg bg-sky-500 py-2 text-sm font-medium text-white hover:bg-sky-400">Consultar</button>
            {inputErr && <p className="mt-2 text-xs text-rose-300">{inputErr}</p>}
          </Card>
          <div className="h-[340px]">
            <GridMap field={tmin.data ? { var: 'T', unit: '°C', source: 'model', time_utc: '', time_lima: '', ...fieldFromTmin(tmin.data.tmin_map.values, domain) } : null}
              locations={locations} domain={domain} selected={pt} onPick={setBoth} />
          </div>
          <p className="text-[11px] text-slate-500">Fondo: temperatura mínima del periodo según el modelo.</p>
        </div>

        <div className="space-y-4">
          {p.loading && <Spinner label="Consultando el modelo…" />}
          {p.error && <ErrorBox error={p.error} onRetry={p.reload} />}
          {p.data && s && (
            <>
              <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
                <Stat label="Celda del modelo" value={<span className="text-base">{p.data.cell.lat.toFixed(3)}, {p.data.cell.lon.toFixed(3)}</span>} hint={`fila ${p.data.cell.row} · columna ${p.data.cell.col}`} />
                <Stat label="Altitud de la celda" value={`${p.data.cell.elevation_m.toFixed(0)} m`} hint="relieve oficial (DEM)" />
                <Stat label="T mínima" value={fmtT(s[mn].T_c)} tone="cold" hint={fmtLima(s[mn].time_lima)} />
                <Stat label="T máxima" value={fmtT(Math.max(...s.map(x => x.T_c)))} tone="warm" hint={`GFS en el punto: ${fmtT(s[mn].gfs_T_c)} a esa hora`} />
              </div>
              <Card title="Temperatura del aire a 2 m" subtitle="ANDESCOPE (celda de 3 km) frente al GFS interpolado al mismo punto">
                <LineChart labels={labels} unit="°C" refLine={{ y: 0, label: '0 °C' }} series={[
                  { name: 'ANDESCOPE', color: '#38bdf8', values: s.map(x => x.T_c) },
                  { name: 'GFS', color: '#a78bfa', values: s.map(x => x.gfs_T_c), dashed: true },
                ]} />
              </Card>
              <div className="grid gap-4 lg:grid-cols-2">
                <Card title="Humedad relativa">
                  <LineChart labels={labels} unit="%" height={180} series={[
                    { name: 'ANDESCOPE', color: '#2dd4bf', values: s.map(x => x.RH) },
                    { name: 'GFS', color: '#a78bfa', values: s.map(x => x.gfs_RH), dashed: true },
                  ]} />
                </Card>
                <Card title="Velocidad del viento a 10 m (modelo)">
                  <LineChart labels={labels} unit="m/s" height={180} series={[{ name: 'ANDESCOPE', color: '#f472b6', values: s.map(x => x.wind) }]} />
                </Card>
              </div>
              <Card title="Tabla horaria" subtitle={`${times.length} horas · hora de Lima`}>
                <div className="max-h-72 overflow-auto">
                  <table className="w-full text-xs">
                    <thead className="sticky top-0 bg-navy-900 text-slate-400"><tr>{['Hora (Lima)', 'T modelo', 'T GFS', 'HR %', 'Viento m/s'].map(h => <th key={h} className="py-1.5 text-right first:text-left">{h}</th>)}</tr></thead>
                    <tbody className="font-mono">
                      {s.map(x => (
                        <tr key={x.time_utc} className={`border-t border-white/5 ${x.T_c < 0 ? 'text-sky-200' : 'text-slate-200'}`}>
                          <td className="py-1 font-sans">{fmtLima(x.time_lima)}</td>
                          <td className="text-right">{x.T_c.toFixed(1)}</td><td className="text-right text-slate-400">{x.gfs_T_c.toFixed(1)}</td>
                          <td className="text-right">{x.RH.toFixed(0)}</td><td className="text-right">{x.wind.toFixed(1)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Card>
            </>
          )}
        </div>
      </div>
    </div>
  )
}

/** Reconstruye lats/lons de la grilla del modelo a partir del dominio (centros de celda). */
export function fieldFromTmin(values: number[][], domain: [[number, number], [number, number]]) {
  const H = values.length, W = values[0].length
  const dlat = (domain[1][0] - domain[0][0]) / H, dlon = (domain[1][1] - domain[0][1]) / W
  return {
    values, shape: [H, W] as [number, number],
    lats: Array.from({ length: H }, (_, i) => domain[0][0] + dlat * (i + 0.5)),
    lons: Array.from({ length: W }, (_, j) => domain[0][1] + dlon * (j + 0.5)),
    min: Math.min(...values.flat()), max: Math.max(...values.flat()),
  }
}
