import { useState } from 'react'

export interface Series { name: string; color: string; values: number[]; dashed?: boolean }

/** Gráfico de líneas SVG liviano, con eje y, marcas de tiempo y lectura al pasar el cursor. */
export default function LineChart({ labels, series, unit, height = 220, refLine }: { labels: string[]; series: Series[]; unit: string; height?: number; refLine?: { y: number; label: string } }) {
  const [hi, setHi] = useState<number | null>(null)
  const W = 760, H = height, L = 44, R = 12, T = 12, B = 28
  const all = series.flatMap(s => s.values).filter(Number.isFinite).concat(refLine ? [refLine.y] : [])
  if (!labels.length || series.every(s => !s.values.length)) return null
  let lo = Math.min(...all), up = Math.max(...all)
  if (up - lo < 1) { lo -= 0.5; up += 0.5 }
  const pad = (up - lo) * 0.08
  lo -= pad; up += pad
  const n = labels.length
  const x = (i: number) => L + ((W - L - R) * i) / Math.max(1, n - 1)
  const y = (v: number) => T + ((H - T - B) * (up - v)) / (up - lo)
  const ticks = Array.from({ length: 5 }, (_, k) => lo + ((up - lo) * k) / 4)
  const every = Math.max(1, Math.ceil(n / 8))

  return (
    <div className="relative">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" onMouseLeave={() => setHi(null)}
        onMouseMove={e => {
          const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect()
          const px = ((e.clientX - r.left) / r.width) * W
          setHi(Math.max(0, Math.min(n - 1, Math.round(((px - L) / (W - L - R)) * (n - 1)))))
        }}>
        {ticks.map((t, k) => (
          <g key={k}>
            <line x1={L} x2={W - R} y1={y(t)} y2={y(t)} stroke="rgba(255,255,255,0.07)" />
            <text x={L - 6} y={y(t) + 4} textAnchor="end" fontSize="10" fill="#94a3b8">{t.toFixed(1)}</text>
          </g>
        ))}
        {labels.map((l, i) => i % every === 0 && (
          <text key={i} x={x(i)} y={H - 8} textAnchor="middle" fontSize="10" fill="#94a3b8">{l}</text>
        ))}
        {refLine && (
          <g>
            <line x1={L} x2={W - R} y1={y(refLine.y)} y2={y(refLine.y)} stroke="#f43f5e" strokeDasharray="4 3" strokeWidth="1.2" />
            <text x={W - R - 2} y={y(refLine.y) - 4} textAnchor="end" fontSize="10" fill="#fda4af">{refLine.label}</text>
          </g>
        )}
        {series.map(s => (
          <polyline key={s.name} fill="none" stroke={s.color} strokeWidth="2" strokeDasharray={s.dashed ? '5 4' : undefined}
            points={s.values.map((v, i) => `${x(i)},${y(v)}`).join(' ')} />
        ))}
        {hi !== null && (
          <g>
            <line x1={x(hi)} x2={x(hi)} y1={T} y2={H - B} stroke="rgba(255,255,255,0.3)" />
            {series.map(s => <circle key={s.name} cx={x(hi)} cy={y(s.values[hi])} r="3.5" fill={s.color} />)}
          </g>
        )}
      </svg>
      <div className="mt-1 flex flex-wrap items-center gap-4 text-xs text-slate-300">
        {series.map(s => (
          <span key={s.name} className="flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-5" style={{ background: s.color, borderTop: s.dashed ? `2px dashed ${s.color}` : undefined }} />{s.name}
          </span>
        ))}
        {hi !== null && (
          <span className="ml-auto font-mono text-sky-200">
            {labels[hi]} · {series.map(s => `${s.name}: ${s.values[hi].toFixed(1)} ${unit}`).join(' · ')}
          </span>
        )}
      </div>
    </div>
  )
}
