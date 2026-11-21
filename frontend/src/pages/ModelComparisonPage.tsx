import React from 'react'
import { SlidersHorizontal } from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { ModelComparisonResponse } from '../types/api'

interface ModelComparisonPageProps {
  comparison: ModelComparisonResponse | null
}

export function ModelComparisonPage({ comparison }: ModelComparisonPageProps) {
  if (!comparison) {
    return <div className="p-8 text-slate-400">Loading XGBoost progression metrics…</div>
  }

  const chartData = comparison.stages.map((st) => ({
    name: st.label,
    Accuracy: Number((st.test_metrics.accuracy * 100).toFixed(2)),
    'Macro F1': Number((st.test_metrics.macro_f1 * 100).toFixed(2)),
    'Weighted F1': Number((st.test_metrics.weighted_f1 * 100).toFixed(2)),
    'Abnormal Recall': Number((st.test_metrics.abnormal_recall * 100).toFixed(2)),
  }))

  return (
    <div className="space-y-5">
      <div className="bg-[#111827] border border-[#24324a] rounded-xl p-5">
        <h2 className="text-base font-semibold text-white flex items-center gap-2">
          <SlidersHorizontal className="w-4 h-4 text-sky-400" />
          XGBoost Evaluation Progression — Single Primary Model Architecture
        </h2>
        <p className="text-xs text-slate-400 mt-1">
          Evaluates Baseline XGBoost → Validation-Tuned XGBoost → Final Deployed XGBoost (no competing ML
          algorithms are implemented, keeping the research contribution focused on extending XGBoost into an
          explainable early-warning and severity-assessment framework).
        </p>

        <div className="mt-4 bg-sky-500/10 border border-sky-500/30 rounded-lg p-3.5 text-xs text-sky-100 leading-relaxed">
          <strong className="text-sky-300">Selection Rationale:</strong> {comparison.selection_rationale}
        </div>
      </div>

      {/* Stage Comparison Bar Chart */}
      <div className="bg-[#111827] border border-[#24324a] rounded-xl p-5">
        <h3 className="text-sm font-semibold text-white mb-3">
          Unseen Test-Well Metrics Across XGBoost Configurations (%)
        </h3>
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="name" stroke="#cbd5e1" tick={{ fontSize: 11 }} />
              <YAxis domain={[0, 100]} stroke="#64748b" tick={{ fontSize: 10 }} />
              <Tooltip
                contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }}
              />
              <Legend wrapperStyle={{ fontSize: '12px' }} />
              <Bar dataKey="Accuracy" fill="#38bdf8" radius={[4, 4, 0, 0]} />
              <Bar dataKey="Macro F1" fill="#10b981" radius={[4, 4, 0, 0]} />
              <Bar dataKey="Weighted F1" fill="#a78bfa" radius={[4, 4, 0, 0]} />
              <Bar dataKey="Abnormal Recall" fill="#f59e0b" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Detailed Stage Comparison Table */}
      <div className="bg-[#111827] border border-[#24324a] rounded-xl p-5 overflow-x-auto">
        <h3 className="text-sm font-semibold text-white mb-3">
          Stage-by-Stage Unseen Test Metrics &amp; Hyperparameters
        </h3>
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-slate-800 text-slate-400">
              <th className="py-2 text-left">XGBoost Stage</th>
              <th className="py-2 text-right">Val Macro F1</th>
              <th className="py-2 text-right">Test Acc</th>
              <th className="py-2 text-right">Test Macro F1</th>
              <th className="py-2 text-right">Test Weighted F1</th>
              <th className="py-2 text-right">Macro PR-AUC</th>
              <th className="py-2 text-right">FPR</th>
              <th className="py-2 text-right">FNR</th>
              <th className="py-2 text-right">Train Time</th>
            </tr>
          </thead>
          <tbody>
            {comparison.stages.map((st) => (
              <tr
                key={st.key}
                className={`border-b border-slate-800/60 ${
                  st.key === 'final_xgboost' ? 'bg-emerald-500/10 font-semibold' : ''
                }`}
              >
                <td className="py-2.5 text-white">{st.label}</td>
                <td className="py-2.5 text-right font-mono text-slate-300">
                  {st.val_metrics ? `${(st.val_metrics.macro_f1 * 100).toFixed(2)}%` : 'Train+Val Refit'}
                </td>
                <td className="py-2.5 text-right font-mono text-slate-200">
                  {(st.test_metrics.accuracy * 100).toFixed(2)}%
                </td>
                <td className="py-2.5 text-right font-mono text-emerald-300">
                  {(st.test_metrics.macro_f1 * 100).toFixed(2)}%
                </td>
                <td className="py-2.5 text-right font-mono text-sky-300">
                  {(st.test_metrics.weighted_f1 * 100).toFixed(2)}%
                </td>
                <td className="py-2.5 text-right font-mono text-teal-300">
                  {st.test_metrics.macro_pr_auc !== null
                    ? `${(st.test_metrics.macro_pr_auc * 100).toFixed(2)}%`
                    : 'N/A'}
                </td>
                <td className="py-2.5 text-right font-mono text-amber-300">
                  {(st.test_metrics.false_positive_rate * 100).toFixed(2)}%
                </td>
                <td className="py-2.5 text-right font-mono text-rose-300">
                  {(st.test_metrics.false_negative_rate * 100).toFixed(2)}%
                </td>
                <td className="py-2.5 text-right font-mono text-slate-400">{st.training_seconds}s</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Validation Tuning Grid Log */}
      <div className="bg-[#111827] border border-[#24324a] rounded-xl p-5 overflow-x-auto">
        <h3 className="text-sm font-semibold text-white mb-3">
          Validation-Well Hyperparameter Search Log (XGBoost Candidates)
        </h3>
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-slate-800 text-slate-400">
              <th className="py-2 text-left">Candidate</th>
              <th className="py-2 text-right">Max Depth</th>
              <th className="py-2 text-right">LR</th>
              <th className="py-2 text-right">Best Trees</th>
              <th className="py-2 text-right">Reg (α / λ)</th>
              <th className="py-2 text-right">Val Macro F1</th>
              <th className="py-2 text-right">Val Weighted F1</th>
              <th className="py-2 text-right">Val LogLoss</th>
            </tr>
          </thead>
          <tbody>
            {comparison.tuning_candidates.map((c) => (
              <tr key={c.name} className="border-b border-slate-800/60">
                <td className="py-2 font-mono text-sky-300">{c.name}</td>
                <td className="py-2 text-right font-mono">{c.hyperparameters.max_depth}</td>
                <td className="py-2 text-right font-mono">{c.hyperparameters.learning_rate}</td>
                <td className="py-2 text-right font-mono">{c.best_iteration}</td>
                <td className="py-2 text-right font-mono">
                  {c.hyperparameters.reg_alpha} / {c.hyperparameters.reg_lambda}
                </td>
                <td className="py-2 text-right font-mono font-semibold text-emerald-300">
                  {(c.val_metrics.macro_f1 * 100).toFixed(2)}%
                </td>
                <td className="py-2 text-right font-mono text-slate-200">
                  {(c.val_metrics.weighted_f1 * 100).toFixed(2)}%
                </td>
                <td className="py-2 text-right font-mono text-slate-300">
                  {c.val_metrics.log_loss.toFixed(4)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

