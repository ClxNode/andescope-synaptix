import type { ReactNode } from 'react'
import type { Var } from '../api'
import { colorAt, rgb, stopsFor } from '../colors'

export function Card({ title, subtitle, right, children, className = '' }: { title?: ReactNode; subtitle?: ReactNode; right?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`rounded-2xl border border-white/10 bg-navy-900/70 p-4 shadow-xl shadow-black/20 backdrop-blur ${className}`}>
      {(title || right) && (
        <header className="mb-3 flex items-start justify-between gap-3">
          <div>
            {title && <h3 className="text-sm font-semibold tracking-wide text-slate-100">{title}</h3>}
            {subtitle && <p className="mt-0.5 text-xs text-slate-400">{subtitle}</p>}
          </div>
          {right}
        </header>
      )}
      {children}
    </section>
  )
}

export function Stat({ label, value, hint, tone = 'default' }: { label: string; value: ReactNode; hint?: ReactNode; tone?: 'default' | 'cold' | 'warm' | 'alert' }) {
  const c = { default: 'text-white', cold: 'text-sky-300', warm: 'text-amber-300', alert: 'text-rose-300' }[tone]
  return (
    <div className="rounded-xl border border-white/10 bg-navy-950/60 px-4 py-3">
      <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">{label}</div>
      <div className={`mt-1 font-display text-2xl font-semibold tabular-nums ${c}`}>{value}</div>
      {hint && <div className="mt-0.5 text-xs text-slate-400">{hint}</div>}
    </div>
  )
}

export function Spinner({ label = 'Cargando…' }: { label?: string }) {
  return (
    <div className="flex items-center gap-3 text-sm text-slate-300">
      <span className="h-4 w-4 animate-spin rounded-full border-2 border-sky-400 border-t-transparent" />
      {label}
    </div>
  )
}

export function ErrorBox({ error, onRetry }: { error: string; onRetry?: () => void }) {
  return (
    <div className="rounded-xl border border-rose-400/30 bg-rose-950/40 p-4 text-sm text-rose-100">
      <div className="font-semibold">No se pudo completar la operación</div>
      <div className="mt-1 text-rose-200/90">{error}</div>
      {onRetry && <button onClick={onRetry} className="mt-3 rounded-lg bg-rose-500/20 px-3 py-1.5 text-xs font-medium hover:bg-rose-500/30">Reintentar</button>}
    </div>
  )
}

export function Legend({ v, min, max, unit }: { v: Var; min: number; max: number; unit: string }) {
  const stops = stopsFor(v)
  const n = 40
  const grad = Array.from({ length: n + 1 }, (_, k) => {
    const x = min + ((max - min) * k) / n
    return `${rgb(colorAt(stops, x))} ${(100 * k) / n}%`
  }).join(',')
  const ticks = 5
  const label = { T: 'Temperatura del aire a 2 m', RH: 'Humedad relativa', U: 'Viento zonal U (+ hacia el este)', V: 'Viento meridional V (+ hacia el norte)' }[v]
  return (
    <div>
      <div className="mb-1 flex justify-between text-[11px] text-slate-400"><span>{label}</span><span>{unit}</span></div>
      <div className="h-3 rounded-full ring-1 ring-white/10" style={{ background: `linear-gradient(90deg,${grad})` }} />
      <div className="mt-1 flex justify-between font-mono text-[11px] text-slate-300">
        {Array.from({ length: ticks }, (_, k) => <span key={k}>{(min + ((max - min) * k) / (ticks - 1)).toFixed(v === 'RH' ? 0 : 1)}</span>)}
      </div>
    </div>
  )
}

export function TimeSlider({ times, labels, value, onChange }: { times: string[]; labels: string[]; value: number; onChange: (i: number) => void }) {
  return (
    <div className="flex items-center gap-3">
      <button aria-label="Hora anterior" onClick={() => onChange(Math.max(0, value - 1))} className="rounded-md bg-white/5 px-2 py-1 text-slate-200 hover:bg-white/10">‹</button>
      <input type="range" min={0} max={times.length - 1} value={value} onChange={e => onChange(+e.target.value)} className="w-full accent-sky-400" />
      <button aria-label="Hora siguiente" onClick={() => onChange(Math.min(times.length - 1, value + 1))} className="rounded-md bg-white/5 px-2 py-1 text-slate-200 hover:bg-white/10">›</button>
      <div className="min-w-[150px] text-right font-mono text-xs text-sky-200">{labels[value]}</div>
    </div>
  )
}

export function VarTabs({ value, onChange }: { value: Var; onChange: (v: Var) => void }) {
  const opts: [Var, string][] = [['T', 'Temperatura'], ['RH', 'Humedad'], ['U', 'Viento U'], ['V', 'Viento V']]
  return (
    <div className="inline-flex rounded-lg bg-navy-950/70 p-0.5 ring-1 ring-white/10">
      {opts.map(([k, l]) => (
        <button key={k} onClick={() => onChange(k)}
          className={`rounded-md px-3 py-1 text-xs font-medium transition ${value === k ? 'bg-sky-500 text-white shadow' : 'text-slate-300 hover:text-white'}`}>{l}</button>
      ))}
    </div>
  )
}
