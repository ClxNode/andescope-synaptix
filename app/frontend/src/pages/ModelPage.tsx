import { api } from '../api'
import { Card, ErrorBox, Spinner, Stat } from '../components/ui'
import { useAsync } from '../hooks'

const VARS = ['RH', 'T', 'U', 'V'] as const
const NAMES: Record<string, string> = { RH: 'Humedad relativa (%)', T: 'Temperatura (K)', U: 'Viento U (m/s)', V: 'Viento V (m/s)' }

export default function ModelPage() {
  const m = useAsync(() => api.metrics(), [])
  if (m.loading) return <Spinner />
  if (m.error) return <ErrorBox error={m.error} onRetry={m.reload} />
  const ev = m.data!.evaluation
  const val = ev.validation
  const cfg = m.data!.config as Record<string, any> | null

  return (
    <div className="space-y-4">
      <div>
        <h1 className="font-display text-2xl font-bold text-white">Modelo y métricas</h1>
        <p className="max-w-3xl text-sm text-slate-400">
          Métrica oficial de la competencia: <b className="text-slate-200">score = 1 − promedio(RMSE / RMSE de la climatología)</b> sobre RH, T, U y V.
          Mayor es mejor: 0 equivale a la climatología horaria y 1 a una predicción perfecta.
        </p>
      </div>
      {!val && <ErrorBox error="Aún no hay métricas registradas (reports/results.json)." />}
      {val && (
        <>
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <Stat label="Score validación local" value={val.score.toFixed(4)} tone="cold" hint={val.split} />
            <Stat label="Baseline starter (misma validación)" value={ev.baselines?.starter_cnn?.toFixed(4) ?? '—'} hint="CNN del notebook oficial · val. local" />
            <Stat label="Leaderboard público" value={ev.leaderboard?.public ?? 'pendiente'} hint="Kaggle · hackathon-ia-pucp-2026" />
            <Stat label="Tamaño del modelo" value={ev.n_params ? `${(ev.n_params / 1e6).toFixed(2)} M` : "—"} hint={`${ev.ensemble_members ?? 1} redes en ensamble`} />
          </div>
          <Card title="Error por variable (validación)" subtitle="RMSE del modelo frente al RMSE de la climatología horaria">
            <table className="w-full text-sm">
              <thead className="text-xs text-slate-400"><tr><th className="py-1 text-left font-normal">Variable</th><th className="text-right font-normal">RMSE ANDESCOPE</th><th className="text-right font-normal">RMSE climatología</th><th className="text-right font-normal">Mejora</th></tr></thead>
              <tbody className="font-mono">
                {VARS.map(v => {
                  const r = val.rmse[v], c = val.clim_rmse[v]
                  return (
                    <tr key={v} className="border-t border-white/5">
                      <td className="py-2 font-sans text-slate-200">{NAMES[v]}</td>
                      <td className="text-right text-white">{r.toFixed(3)}</td>
                      <td className="text-right text-slate-400">{c.toFixed(3)}</td>
                      <td className="text-right text-emerald-300">{(100 * (1 - r / c)).toFixed(1)} %</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </Card>
        </>
      )}
      {ev.submissions && (
        <Card title="Historial en Kaggle" subtitle="Leaderboard público · competencia hackathon-ia-pucp-2026">
          <div className="space-y-1.5">
            {ev.submissions.map((s: any) => {
              const max = Math.max(...ev.submissions.map((x: any) => x.public_lb))
              const min = 0.45
              return (
                <div key={s.n} className="grid grid-cols-[28px_1fr_70px] items-center gap-3 text-xs">
                  <span className="font-mono text-slate-500">v{s.n}</span>
                  <div className="relative h-6 rounded bg-navy-950/70">
                    <div className={`absolute inset-y-0 left-0 rounded ${s.public_lb === max ? 'bg-sky-500/70' : 'bg-sky-500/25'}`}
                      style={{ width: `${(100 * (s.public_lb - min)) / (0.55 - min)}%` }} />
                    <span className="relative z-10 px-2 leading-6 text-slate-200">{s.modelo}</span>
                  </div>
                  <span className={`text-right font-mono ${s.public_lb === max ? 'text-sky-300' : 'text-slate-300'}`}>{s.public_lb.toFixed(5)}</span>
                </div>
              )
            })}
          </div>
          <p className="mt-2 text-[11px] text-slate-500">La base GFS + relieve (v3 en adelante) fue el cambio clave: el test es de julio y agosto, otra estación que el entrenamiento.</p>
        </Card>
      )}
      {ev.experiments && (
        <Card title="Experimentos registrados" subtitle="reports/experiments.csv · misma validación temporal (16–30 jun 2024)">
          <div className="overflow-auto">
            <table className="w-full text-xs">
              <thead className="text-slate-400"><tr><th className="py-1 text-left font-normal">Experimento</th><th className="text-right font-normal">Score</th><th className="text-left font-normal pl-4">Descripción</th></tr></thead>
              <tbody>
                {ev.experiments.map((e: any) => (
                  <tr key={e.name} className="border-t border-white/5">
                    <td className="py-1.5 font-mono text-slate-200">{e.name}</td>
                    <td className="text-right font-mono text-white">{Number(e.score).toFixed(4)}</td>
                    <td className="pl-4 text-slate-400">{e.desc}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
      {cfg && (
        <Card title="Configuración del modelo en producción" subtitle="models/andescope_config.json · mismos pesos que la submission de Kaggle">
          <pre className="overflow-auto rounded-lg bg-navy-950 p-3 font-mono text-[11px] text-slate-300">{JSON.stringify(cfg, null, 2)}</pre>
        </Card>
      )}
    </div>
  )
}
