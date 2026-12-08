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
            <Stat label="Baseline starter (misma validación)" value={ev.baselines?.starter_cnn?.toFixed(4) ?? '—'} hint="CNN chica del notebook oficial" />
            <Stat label="Leaderboard público" value={ev.leaderboard?.public ?? 'pendiente'} hint="Kaggle · hackathon-ia-pucp-2026" />
            <Stat label="Tamaño del modelo" value={cfg ? `${(ev.n_params / 1e6).toFixed(2)} M` : '—'} hint={`${ev.ensemble_members ?? 1} redes en ensamble`} />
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
