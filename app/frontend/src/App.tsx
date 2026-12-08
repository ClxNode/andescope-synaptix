import { createContext, useContext, useEffect, useState } from 'react'
import { api, type Forecast, type Health, type Location } from './api'
import { fmtLima } from './colors'
import { useAsync } from './hooks'
import { ErrorBox, Spinner } from './components/ui'
import Dashboard from './pages/Dashboard'
import MapPage from './pages/MapPage'
import Compare from './pages/Compare'
import PointQuery from './pages/PointQuery'
import AlertsPage from './pages/AlertsPage'
import ModelPage from './pages/ModelPage'

interface Ctx {
  runId: string
  forecast: Forecast
  locations: Location[]
  domain: [[number, number], [number, number]]
  times: string[]
  labels: string[]
  go: (page: Page, params?: Record<string, string>) => void
  params: Record<string, string>
}
const AppCtx = createContext<Ctx | null>(null)
export const useApp = () => useContext(AppCtx)!

type Page = 'dashboard' | 'mapa' | 'comparar' | 'consulta' | 'alertas' | 'modelo'
const NAV: [Page, string, string][] = [
  ['dashboard', 'Panel', 'M3 13h8V3H3v10zm0 8h8v-6H3v6zm10 0h8V11h-8v10zm0-18v6h8V3h-8z'],
  ['mapa', 'Mapa inteligente', 'M9 3 3 5v16l6-2 6 2 6-2V3l-6 2-6-2zm0 2.2 6 2v11.6l-6-2V5.2z'],
  ['comparar', 'GFS vs ANDESCOPE', 'M4 4h7v16H4zM13 4h7v16h-7z'],
  ['consulta', 'Consulta localizada', 'M12 2a7 7 0 0 0-7 7c0 5 7 13 7 13s7-8 7-13a7 7 0 0 0-7-7zm0 9.5A2.5 2.5 0 1 1 12 6a2.5 2.5 0 0 1 0 5.5z'],
  ['alertas', 'Alertas agrícolas', 'M12 2 1 21h22L12 2zm1 15h-2v-2h2v2zm0-4h-2V9h2v4z'],
  ['modelo', 'Modelo y métricas', 'M4 19h16v2H4zM6 10h3v7H6zm5-4h3v11h-3zm5 7h3v4h-3z'],
]

function parseHash(): [Page, Record<string, string>] {
  const [p, qs] = window.location.hash.replace(/^#\/?/, '').split('?')
  const page = (NAV.find(n => n[0] === p)?.[0] ?? 'dashboard') as Page
  return [page, Object.fromEntries(new URLSearchParams(qs ?? ''))]
}

function Logo() {
  return (
    <svg viewBox="0 0 40 40" className="h-9 w-9">
      <defs><linearGradient id="lg" x1="0" x2="1" y1="0" y2="1"><stop offset="0" stopColor="#38bdf8" /><stop offset="1" stopColor="#1d4ed8" /></linearGradient></defs>
      <rect width="40" height="40" rx="10" fill="url(#lg)" />
      <path d="M5 30 14 15l5 7 5-10 11 18z" fill="#0b1220" opacity=".85" />
      <path d="M24 12l3.2 6.4L24 17l-2 3z" fill="#e0f2fe" />
      <circle cx="30" cy="10" r="3" fill="#fbbf24" />
    </svg>
  )
}

export default function App() {
  const [[page, params], setRoute] = useState(parseHash)
  const [runId, setRunId] = useState('actual')
  const [menu, setMenu] = useState(false)
  useEffect(() => {
    const h = () => setRoute(parseHash())
    window.addEventListener('hashchange', h)
    return () => window.removeEventListener('hashchange', h)
  }, [])
  const go = (p: Page, q?: Record<string, string>) => {
    window.location.hash = '/' + p + (q ? '?' + new URLSearchParams(q).toString() : '')
    setMenu(false)
  }

  const health = useAsync<Health>(() => api.health(), [])
  const fc = useAsync(() => api.forecast(runId), [runId])
  const locs = useAsync(() => api.locations(), [])

  const ready = fc.data && locs.data
  const ctx: Ctx | null = ready ? {
    runId, forecast: fc.data!, locations: locs.data!.locations,
    domain: [[locs.data!.domain.lat_min - 0.0135, locs.data!.domain.lon_min - 0.0137], [locs.data!.domain.lat_max + 0.0135, locs.data!.domain.lon_max + 0.0137]],
    times: fc.data!.hours.map(h => h.time_utc), labels: fc.data!.hours.map(h => fmtLima(h.time_lima)),
    go, params,
  } : null

  return (
    <div className="min-h-screen bg-navy-950 text-slate-100">
      <div className="pointer-events-none fixed inset-0 bg-[radial-gradient(ellipse_at_top_left,rgba(56,189,248,0.10),transparent_50%),radial-gradient(ellipse_at_bottom_right,rgba(29,78,216,0.12),transparent_50%)]" />
      {/* Barra lateral */}
      <aside className={`fixed inset-y-0 left-0 z-[1100] w-64 transform border-r border-white/10 bg-navy-950/95 backdrop-blur transition lg:translate-x-0 ${menu ? 'translate-x-0' : '-translate-x-full'}`}>
        <div className="flex items-center gap-3 px-5 py-5">
          <Logo />
          <div>
            <div className="font-display text-lg font-bold tracking-[0.18em] text-white">ANDESCOPE</div>
            <div className="text-[10px] uppercase tracking-widest text-sky-300/80">by SYNAPTIX</div>
          </div>
        </div>
        <nav className="mt-2 space-y-1 px-3">
          {NAV.map(([k, label, d]) => (
            <button key={k} onClick={() => go(k)}
              className={`flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-left text-sm transition ${page === k ? 'bg-sky-500/15 text-white ring-1 ring-sky-400/30' : 'text-slate-300 hover:bg-white/5 hover:text-white'}`}>
              <svg viewBox="0 0 24 24" className={`h-4 w-4 ${page === k ? 'fill-sky-300' : 'fill-slate-400'}`}><path d={d} /></svg>
              {label}
            </button>
          ))}
        </nav>
        <div className="absolute inset-x-0 bottom-0 space-y-2 border-t border-white/10 p-4 text-[11px] text-slate-400">
          <div className="flex items-center gap-2">
            <span className={`h-2 w-2 rounded-full ${health.data?.model_loaded ? 'bg-emerald-400' : health.loading ? 'bg-amber-400' : 'bg-rose-500'}`} />
            {health.data?.model_loaded ? `Modelo cargado · ${health.data.device?.toUpperCase()} · ${health.data.ensemble_members} redes` : health.loading ? 'Verificando…' : 'Modelo no disponible'}
          </div>
          <div>Hackathon IA PUCP 2026</div>
        </div>
      </aside>

      <div className="relative lg:pl-64">
        {/* Encabezado */}
        <header className="sticky top-0 z-[1050] flex flex-wrap items-center gap-3 border-b border-white/10 bg-navy-950/80 px-4 py-3 backdrop-blur lg:px-8">
          <button className="rounded-md bg-white/5 px-2 py-1 lg:hidden" onClick={() => setMenu(m => !m)} aria-label="Menú">☰</button>
          <div className="min-w-0">
            <div className="text-[11px] uppercase tracking-wider text-slate-400">Región · Cordillera Blanca y Callejón de Huaylas (Áncash, Perú)</div>
            <div className="truncate text-sm text-slate-200">
              {fc.data ? <>
                {fc.data.source === 'gfs_actual' ? 'Pronóstico GFS más reciente' : 'Pronóstico GFS histórico'} · {fmtLima(fc.data.hours[0].time_lima)} → {fmtLima(fc.data.hours[fc.data.hours.length - 1].time_lima)} <span className="text-slate-400">(hora de Lima)</span>
              </> : 'Cargando pronóstico…'}
            </div>
          </div>
          <RunPicker runId={runId} setRunId={setRunId} onRefresh={fc.reload} />
        </header>

        <main className="px-4 py-6 lg:px-8">
          {health.data && !health.data.model_loaded && <div className="mb-4"><ErrorBox error={health.data.error ?? 'El modelo no está cargado.'} /></div>}
          {fc.loading && !fc.data && <div className="py-20"><Spinner label="Descargando el GFS y ejecutando el modelo de downscaling…" /></div>}
          {fc.error && <ErrorBox error={fc.error} onRetry={fc.reload} />}
          {locs.error && !fc.error && <ErrorBox error={locs.error} onRetry={locs.reload} />}
          {ctx && (
            <AppCtx.Provider value={ctx}>
              <div className={fc.loading ? 'pointer-events-none opacity-50 transition' : 'transition'}>
                {page === 'dashboard' && <Dashboard />}
                {page === 'mapa' && <MapPage />}
                {page === 'comparar' && <Compare />}
                {page === 'consulta' && <PointQuery />}
                {page === 'alertas' && <AlertsPage />}
                {page === 'modelo' && <ModelPage />}
              </div>
            </AppCtx.Provider>
          )}
          <footer className="mt-10 border-t border-white/10 pt-4 text-[11px] leading-relaxed text-slate-500">
            Datos de entrada: GFS global 0.25° (NOAA) vía Open-Meteo. Modelo: AndesUNet entrenado con la data oficial de la Hackathon IA PUCP 2026
            (objetivo: simulaciones WRF a ~3 km). Las alertas son orientativas y no reemplazan los avisos oficiales del SENAMHI.
            <span className="ml-1 text-slate-400">SYNAPTIX — Connecting minds. Creating intelligence.</span>
          </footer>
        </main>
      </div>
    </div>
  )
}

function RunPicker({ runId, setRunId, onRefresh }: { runId: string; setRunId: (s: string) => void; onRefresh: () => void }) {
  const [mode, setMode] = useState<'actual' | 'historico'>(runId === 'actual' ? 'actual' : 'historico')
  const [d, setD] = useState('2026-07-01')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const today = new Date().toISOString().slice(0, 10)
  const run = async () => {
    setBusy(true); setErr(null)
    try {
      if (mode === 'actual') {
        await api.forecast('actual', true)
        if (runId === 'actual') onRefresh(); else setRunId('actual')
      } else {
        const r = await api.predict({ mode: 'historico', start_date: d, end_date: d })
        setRunId(r.run_id)
      }
    } catch (e) { setErr(e instanceof Error ? e.message : String(e)) } finally { setBusy(false) }
  }
  return (
    <div className="ml-auto flex flex-wrap items-center gap-2 text-xs">
      <select value={mode} onChange={e => setMode(e.target.value as 'actual' | 'historico')} className="rounded-md border border-white/10 bg-navy-900 px-2 py-1.5">
        <option value="actual">Pronóstico actual</option>
        <option value="historico">Fecha pasada</option>
      </select>
      {mode === 'historico' && <input type="date" value={d} max={today} onChange={e => setD(e.target.value)} className="rounded-md border border-white/10 bg-navy-900 px-2 py-1" />}
      <button onClick={run} disabled={busy} className="rounded-md bg-sky-500 px-3 py-1.5 font-medium text-white shadow hover:bg-sky-400 disabled:opacity-60">
        {busy ? 'Procesando…' : mode === 'actual' ? 'Actualizar GFS' : 'Ejecutar modelo'}
      </button>
      {err && <span className="max-w-xs text-rose-300">{err}</span>}
    </div>
  )
}
