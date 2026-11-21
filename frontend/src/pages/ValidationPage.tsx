import React from 'react'
import { BarChart3, CheckCircle, Database, Globe, ShieldCheck } from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { ValidationBundle } from '../types/api'
import { ConfusionMatrixTable } from '../components/ConfusionMatrixTable'
import { SplitBadge } from '../components/StatusBadge'

interface ValidationPageProps {
  validation: ValidationBundle | null
}

export function ValidationPage({ validation }: ValidationPageProps) {
  if (!validation) {
    return <div className="p-8 text-slate-400">Loading real evaluation metrics from saved artifacts…</div>
  }

  const es = validation.evaluation_summary
  const tm = es.final_test_metrics
  const cw = validation.cross_well
  const ewTest = validation.early_warning.unseen_test_split
  const ewAll = validation.early_warning.unseen_val_and_test_combined

  return (
    <div className="space-y-6">
      {/* Dataset & Well-Wise Split Summary */}
      <div className="bg-[#111827] border border-[#24324a] rounded-xl p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-white flex items-center gap-2">
              <Database className="w-4 h-4 text-sky-400" />
              Dataset &amp; Strictly Disjoint Well-Wise Splits ({es.dataset.name} v{es.dataset.version})
            </h2>
            <p className="text-xs text-slate-400">
              {es.dataset.num_unique_wells} real offshore wells · {es.dataset.inspected_recordings} recordings ·{' '}
              {es.dataset.total_observations.toLocaleString()} raw observations · {es.dataset.selected_sensors.length}{' '}
              sensors → {es.dataset.num_features} causal features
            </p>
          </div>
          <span className="text-xs text-emerald-300 bg-emerald-500/10 border border-emerald-500/30 rounded-full px-3 py-1">
            Zero Well Overlap Across Splits
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {(['train', 'val', 'test'] as const).map((sKey) => {
            const sp = es.splits[sKey]
            return (
              <div key={sKey} className="bg-[#0b1120] border border-[#1e293b] rounded-xl p-4">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                    {sKey === 'test' ? 'Unseen Test Wells' : sKey === 'val' ? 'Validation Wells' : 'Training Wells'}
                  </span>
                  <SplitBadge split={sKey} />
                </div>
                <div className="grid grid-cols-3 gap-2 text-center my-2">
                  <div>
                    <div className="text-lg font-mono font-bold text-white">{sp.num_wells}</div>
                    <div className="text-[10px] text-slate-400">Wells</div>
                  </div>
                  <div>
                    <div className="text-lg font-mono font-bold text-sky-300">{sp.num_recordings}</div>
                    <div className="text-[10px] text-slate-400">Recordings</div>
                  </div>
                  <div>
                    <div className="text-lg font-mono font-bold text-teal-300">
                      {sp.num_windows.toLocaleString()}
                    </div>
                    <div className="text-[10px] text-slate-400">Windows</div>
                  </div>
                </div>
                <div className="text-[11px] font-mono text-slate-400 mt-2 break-words">
                  {sp.wells.join(', ')}
                </div>
              </div>
            )
          })}
        </div>
      </div>

      {/* Primary Unseen-Well Classification Metrics */}
      <div className="bg-[#111827] border border-[#24324a] rounded-xl p-5">
        <h3 className="text-sm font-semibold text-white flex items-center gap-2 mb-4">
          <ShieldCheck className="w-4 h-4 text-emerald-400" />
          Unseen Test Wells — Classification Metrics (Final XGBoost, n={tm.num_samples.toLocaleString()} windows)
        </h3>
        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-3">
          {[
            ['Accuracy', `${(tm.accuracy * 100).toFixed(2)}%`, 'text-white'],
            ['Macro Precision', `${(tm.macro_precision * 100).toFixed(2)}%`, 'text-sky-300'],
            ['Macro Recall', `${(tm.macro_recall * 100).toFixed(2)}%`, 'text-sky-300'],
            ['Macro F1', `${(tm.macro_f1 * 100).toFixed(2)}%`, 'text-emerald-300'],
            ['Weighted F1', `${(tm.weighted_f1 * 100).toFixed(2)}%`, 'text-emerald-300'],
            ['Macro PR-AUC', tm.macro_pr_auc !== null ? `${(tm.macro_pr_auc * 100).toFixed(2)}%` : 'N/A', 'text-teal-300'],
            ['False-Alarm (FPR)', `${(tm.false_positive_rate * 100).toFixed(2)}%`, 'text-amber-300'],
            ['Missed-Event (FNR)', `${(tm.false_negative_rate * 100).toFixed(2)}%`, 'text-rose-300'],
          ].map(([label, val, color]) => (
            <div key={label} className="bg-[#0b1120] border border-[#1e293b] rounded-lg p-3">
              <div className="text-[10px] text-slate-400 uppercase">{label}</div>
              <div className={`text-base font-mono font-bold mt-1 ${color}`}>{val}</div>
            </div>
          ))}
        </div>

        {/* Per-Class Table */}
        <div className="mt-5 overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 text-left">Class</th>
                <th className="py-2 text-right">Support</th>
                <th className="py-2 text-right">Predicted</th>
                <th className="py-2 text-right">Precision</th>
                <th className="py-2 text-right">Recall</th>
                <th className="py-2 text-right">F1-Score</th>
                <th className="py-2 text-right">PR-AUC</th>
              </tr>
            </thead>
            <tbody>
              {tm.per_class.map((pc) => (
                <tr key={pc.encoded_idx} className="border-b border-slate-800/60 hover:bg-[#162033]">
                  <td className="py-2 text-slate-200 font-medium">
                    <span className="font-mono text-sky-400 mr-1.5">C{pc.class_id}</span>
                    {pc.class_name}
                  </td>
                  <td className="py-2 text-right font-mono text-slate-300">{pc.support}</td>
                  <td className="py-2 text-right font-mono text-slate-400">{pc.predicted_count}</td>
                  <td className="py-2 text-right font-mono text-slate-200">{(pc.precision * 100).toFixed(1)}%</td>
                  <td className="py-2 text-right font-mono text-slate-200">{(pc.recall * 100).toFixed(1)}%</td>
                  <td className="py-2 text-right font-mono font-semibold text-emerald-300">
                    {(pc.f1_score * 100).toFixed(1)}%
                  </td>
                  <td className="py-2 text-right font-mono text-sky-300">
                    {pc.pr_auc !== null ? `${(pc.pr_auc * 100).toFixed(1)}%` : 'N/A'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Confusion Matrix */}
      <div className="bg-[#111827] border border-[#24324a] rounded-xl p-5">
        <h3 className="text-sm font-semibold text-white mb-3">
          Confusion Matrix — Unseen Test Wells (Exact Counts &amp; Row Recall %)
        </h3>
        <ConfusionMatrixTable matrix={tm.confusion_matrix} labels={tm.class_labels} />
      </div>

      {/* Early-Warning & Lead-Time Validation */}
      <div className="bg-[#111827] border border-[#24324a] rounded-xl p-5 space-y-4">
        <div>
          <h3 className="text-sm font-semibold text-white flex items-center gap-2">
            <CheckCircle className="w-4 h-4 text-amber-400" />
            Early-Warning &amp; Detection Lead-Time Validation (Distinct from Window Classification)
          </h3>
          <p className="text-xs text-slate-400">
            Evaluates consecutive-window warning reliability and scientifically measurable lead times before steady-state onset
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {[
            ['Unseen Test Split Recordings', ewTest],
            ['Combined Unseen Val + Test Recordings', ewAll],
          ].map(([title, ew]: any) => (
            <div key={title} className="bg-[#0b1120] border border-[#1e293b] rounded-xl p-4 space-y-3">
              <div className="text-xs font-semibold text-sky-300 uppercase">{title}</div>
              <div className="grid grid-cols-3 gap-2 text-center">
                <div className="bg-[#111827] rounded-lg p-2.5">
                  <div className="text-lg font-mono font-bold text-emerald-400">
                    {ew.events_detected_early}
                  </div>
                  <div className="text-[10px] text-slate-400">Detected Early</div>
                </div>
                <div className="bg-[#111827] rounded-lg p-2.5">
                  <div className="text-lg font-mono font-bold text-amber-400">
                    {ew.events_detected_late + ew.events_detected_lead_time_unavailable}
                  </div>
                  <div className="text-[10px] text-slate-400">Late / No LT Label</div>
                </div>
                <div className="bg-[#111827] rounded-lg p-2.5">
                  <div className="text-lg font-mono font-bold text-rose-400">{ew.events_missed}</div>
                  <div className="text-[10px] text-slate-400">Missed Events</div>
                </div>
              </div>
              <div className="grid grid-cols-2 gap-2 text-xs">
                <div className="bg-[#111827] rounded-lg p-2.5">
                  <span className="text-slate-400 block text-[10px]">EVENT DETECTION RATE</span>
                  <span className="font-mono font-semibold text-white">
                    {(ew.event_detection_rate * 100).toFixed(1)}% ({ew.total_events_detected}/{ew.total_abnormal_event_recordings})
                  </span>
                </div>
                <div className="bg-[#111827] rounded-lg p-2.5">
                  <span className="text-slate-400 block text-[10px]">NORMAL FALSE WARNINGS</span>
                  <span className="font-mono font-semibold text-amber-300">
                    {ew.normal_false_warnings}/{ew.total_normal_recordings} ({(ew.normal_false_alarm_rate * 100).toFixed(1)}%)
                  </span>
                </div>
              </div>
              <div className="text-xs bg-[#111827] rounded-lg p-3 border border-slate-800">
                <div className="text-[10px] text-slate-400 uppercase mb-1">
                  Positive Early-Warning Lead Time (n={ew.lead_time_positive_early_stats.count} measurable early events)
                </div>
                {ew.lead_time_positive_early_stats.count > 0 ? (
                  <div className="font-mono text-emerald-300">
                    Mean: {ew.lead_time_positive_early_stats.mean_minutes} min ({ew.lead_time_positive_early_stats.mean_seconds}s) ·{' '}
                    Median: {ew.lead_time_positive_early_stats.median_minutes} min ·{' '}
                    Min/Max: {ew.lead_time_positive_early_stats.min_seconds}s / {ew.lead_time_positive_early_stats.max_seconds}s
                  </div>
                ) : (
                  <div className="text-slate-400">
                    No positive early-warning lead times measured in this subset.
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Cross-Well Generalization Section */}
      {cw && (
        <div className="bg-[#111827] border border-[#24324a] rounded-xl p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                <Globe className="w-4 h-4 text-sky-400" />
                Cross-Well Generalization ({cw.n_folds}-Fold GroupKFold Across All {cw.total_wells} Wells)
              </h3>
              <p className="text-xs text-slate-400">
                Fresh preprocessor + XGBoost trained per fold with zero well overlap between train and test folds
              </p>
            </div>
            <div className="flex gap-3 text-xs font-mono">
              <span className="bg-[#0b1120] border border-[#1e293b] px-2.5 py-1 rounded">
                OOF Macro F1:{' '}
                <strong className="text-emerald-300">
                  {(cw.overall_oof_metrics.macro_f1 * 100).toFixed(2)}%
                </strong>
              </span>
              <span className="bg-[#0b1120] border border-[#1e293b] px-2.5 py-1 rounded">
                Gen Gap (Train−Test):{' '}
                <strong className="text-amber-300">
                  {(cw.generalization_summary.gap_trainval_minus_test * 100).toFixed(2)}%
                </strong>
              </span>
            </div>
          </div>

          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={cw.per_well_results.map((w) => ({
                  well_id: w.well_id,
                  weightedF1Pct: Number((w.weighted_f1 * 100).toFixed(1)),
                  split: w.split_assignment,
                }))}
                margin={{ top: 8, right: 12, left: -12, bottom: 45 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  dataKey="well_id"
                  stroke="#94a3b8"
                  angle={-45}
                  textAnchor="end"
                  interval={0}
                  tick={{ fontSize: 9 }}
                />
                <YAxis domain={[0, 100]} stroke="#64748b" tick={{ fontSize: 10 }} />
                <Tooltip
                  formatter={(v: number) => [`${v}%`, 'Out-of-Fold Weighted F1']}
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }}
                />
                <Bar dataKey="weightedF1Pct" radius={[3, 3, 0, 0]}>
                  {cw.per_well_results.map((w) => (
                    <Cell
                      key={w.well_id}
                      fill={w.split_assignment === 'test' ? '#f59e0b' : '#38bdf8'}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Generated Evaluation Figures Gallery */}
      <div className="bg-[#111827] border border-[#24324a] rounded-xl p-5">
        <h3 className="text-sm font-semibold text-white flex items-center gap-2 mb-3">
          <BarChart3 className="w-4 h-4 text-sky-400" />
          Generated Evaluation Figures (reports/figures/)
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {es.generated_figures.map((fname) => (
            <div key={fname} className="bg-[#0b1120] border border-[#1e293b] rounded-lg p-3">
              <div className="text-xs font-mono text-slate-400 mb-2">{fname}</div>
              <img
                src={`/api/figures/${fname}`}
                alt={fname}
                className="w-full rounded border border-slate-800 bg-white"
              />
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}

