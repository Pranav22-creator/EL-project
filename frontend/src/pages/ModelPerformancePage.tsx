import React from 'react'
import { BarChart3, Clock, Database, Globe, ShieldCheck } from 'lucide-react'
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
import type { PerformanceResponse } from '../types/api'
import { ConfusionMatrix } from '../components/ConfusionMatrix'

interface ModelPerformancePageProps {
  performance: PerformanceResponse | null
}

export function ModelPerformancePage({ performance }: ModelPerformancePageProps) {
  if (!performance) {
    return (
      <div className="p-10 text-center text-slate-400">
        Loading real evaluation metrics from saved model evaluation…
      </div>
    )
  }

  const ds = performance.dataset
  const sp = performance.splits
  const tm = performance.test_metrics
  const cw = performance.cross_well
  const ew = performance.early_warning

  return (
    <div className="space-y-5">
      {/* Section 1: Dataset & Split Info */}
      <div className="bg-[#111827] border border-[#24324a] rounded-xl p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-white flex items-center gap-2">
              <Database className="w-4 h-4 text-sky-400" />
              Dataset &amp; Well-Wise Split Summary ({ds.name} v{ds.version})
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Trained using only real offshore oil-well recordings · {ds.selected_sensors.length} core sensors ×{' '}
              {ds.features_per_sensor} simple statistical features = {ds.num_features} features · Single XGBoost Classifier
            </p>
          </div>
          <span className="px-3 py-1 rounded-full text-xs font-medium bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
            Zero Well Overlap Between Train &amp; Test
          </span>
        </div>

        <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
          <div className="bg-[#0b1120] border border-[#1e293b] rounded-lg p-3.5">
            <div className="text-xs text-slate-400">Real Oil Wells Used</div>
            <div className="text-2xl font-mono font-bold text-white mt-1">{ds.num_wells}</div>
            <div className="text-[11px] text-slate-500">{ds.num_recordings} real recordings</div>
          </div>
          <div className="bg-[#0b1120] border border-[#1e293b] rounded-lg p-3.5">
            <div className="text-xs text-slate-400">Training Samples</div>
            <div className="text-2xl font-mono font-bold text-sky-300 mt-1">
              {sp.train.num_windows.toLocaleString()}
            </div>
            <div className="text-[11px] text-slate-500">{sp.train.num_wells} training wells</div>
          </div>
          <div className="bg-[#0b1120] border border-[#1e293b] rounded-lg p-3.5">
            <div className="text-xs text-slate-400">Unseen Testing Samples</div>
            <div className="text-2xl font-mono font-bold text-amber-300 mt-1">
              {sp.test.num_windows.toLocaleString()}
            </div>
            <div className="text-[11px] text-slate-500">{sp.test.num_wells} completely unseen wells</div>
          </div>
          <div className="bg-[#0b1120] border border-[#1e293b] rounded-lg p-3.5">
            <div className="text-xs text-slate-400">Raw Observations Cleaned</div>
            <div className="text-2xl font-mono font-bold text-teal-300 mt-1">
              {(ds.total_raw_observations / 1_000_000).toFixed(1)}M
            </div>
            <div className="text-[11px] text-slate-500">60s window / 10s step</div>
          </div>
        </div>
      </div>

      {/* Section 2: Unseen Test Metrics */}
      <div className="bg-[#111827] border border-[#24324a] rounded-xl p-5 space-y-4">
        <h3 className="text-sm font-semibold text-white flex items-center gap-2">
          <ShieldCheck className="w-4 h-4 text-emerald-400" />
          Unseen Test Wells Performance (XGBoost Classifier)
        </h3>
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
          {[
            ['Accuracy', `${(tm.accuracy * 100).toFixed(1)}%`, 'text-white'],
            ['Precision', `${(tm.precision * 100).toFixed(1)}%`, 'text-sky-300'],
            ['Recall', `${(tm.recall * 100).toFixed(1)}%`, 'text-sky-300'],
            ['Macro F1-Score', `${(tm.macro_f1 * 100).toFixed(1)}%`, 'text-emerald-300'],
            ['Weighted F1', `${(tm.weighted_f1 * 100).toFixed(1)}%`, 'text-teal-300'],
            ['False-Alarm Rate', `${(tm.false_alarm_rate * 100).toFixed(1)}%`, 'text-amber-300'],
          ].map(([label, val, color]) => (
            <div key={label} className="bg-[#0b1120] border border-[#1e293b] rounded-lg p-3">
              <div className="text-[11px] text-slate-400">{label}</div>
              <div className={`text-xl font-mono font-bold mt-1 ${color}`}>{val}</div>
            </div>
          ))}
        </div>

        {/* Confusion Matrix */}
        <div>
          <div className="text-xs font-semibold text-slate-300 mb-2">
            Confusion Matrix (Unseen Test Wells)
          </div>
          <ConfusionMatrix matrix={tm.confusion_matrix} labels={tm.class_labels} />
        </div>

        {/* Per-Class Summary Table */}
        <div className="pt-2 border-t border-slate-800 overflow-x-auto">
          <div className="text-xs font-semibold text-slate-300 mb-2">
            Per-Event Unseen Test Performance
          </div>
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-1.5 text-left">Event Class</th>
                <th className="py-1.5 text-right">Test Samples</th>
                <th className="py-1.5 text-right">Precision</th>
                <th className="py-1.5 text-right">Recall</th>
                <th className="py-1.5 text-right">F1-Score</th>
              </tr>
            </thead>
            <tbody>
              {tm.per_class.map((pc) => (
                <tr key={pc.class_id} className="border-b border-slate-800/50">
                  <td className="py-1.5 text-slate-200">
                    <span className="font-mono text-sky-400 mr-1.5">C{pc.class_id}</span>
                    {pc.class_name}
                  </td>
                  <td className="py-1.5 text-right font-mono text-slate-300">{pc.support}</td>
                  <td className="py-1.5 text-right font-mono text-slate-200">{(pc.precision * 100).toFixed(1)}%</td>
                  <td className="py-1.5 text-right font-mono text-slate-200">{(pc.recall * 100).toFixed(1)}%</td>
                  <td className="py-1.5 text-right font-mono font-semibold text-emerald-300">
                    {(pc.f1_score * 100).toFixed(1)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Section 3: Cross-Well Testing Results + Early-Warning Performance */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        {/* Cross-Well Testing */}
        <div className="bg-[#111827] border border-[#24324a] rounded-xl p-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              <Globe className="w-4 h-4 text-sky-400" />
              Cross-Well Testing ({cw.n_folds}-Fold Across {cw.total_wells} Wells)
            </h3>
            <div className="flex flex-wrap gap-2 text-[11px] font-mono">
              <span className="px-2 py-0.5 rounded bg-[#0b1120] border border-[#1e293b] text-emerald-300">
                Acc {(cw.overall.accuracy * 100).toFixed(1)}%
              </span>
              <span className="px-2 py-0.5 rounded bg-[#0b1120] border border-[#1e293b] text-sky-300">
                W-F1 {(cw.overall.weighted_f1 * 100).toFixed(1)}%
              </span>
              <span className="px-2 py-0.5 rounded bg-[#0b1120] border border-[#1e293b] text-teal-300">
                M-F1 {(cw.overall.macro_f1 * 100).toFixed(1)}%
              </span>
            </div>
          </div>
          <p className="text-xs text-slate-400">
            Every well is tested strictly by a model that never saw that well during training.
          </p>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={cw.per_well_results.map((w) => ({
                  well: w.well_id,
                  accPct: Number((w.accuracy * 100).toFixed(1)),
                  split: w.split,
                }))}
                margin={{ top: 8, right: 8, left: -12, bottom: 42 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  dataKey="well"
                  stroke="#94a3b8"
                  angle={-50}
                  textAnchor="end"
                  interval={0}
                  tick={{ fontSize: 8.5 }}
                />
                <YAxis domain={[0, 100]} stroke="#64748b" tick={{ fontSize: 10 }} />
                <Tooltip
                  formatter={(v: number) => [`${v}%`, 'Unseen-Well Accuracy']}
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }}
                />
                <Bar dataKey="accPct" radius={[3, 3, 0, 0]}>
                  {cw.per_well_results.map((w) => (
                    <Cell key={w.well_id} fill={w.split === 'test' ? '#f59e0b' : '#38bdf8'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="flex gap-4 text-[11px] text-slate-400">
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-sm bg-sky-400" /> Training-Split Wells (OOF Tested)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-sm bg-amber-400" /> Holdout Unseen Test Wells
            </span>
          </div>
        </div>

        {/* Early-Warning & Lead-Time Performance */}
        <div className="bg-[#111827] border border-[#24324a] rounded-xl p-5 flex flex-col justify-between space-y-4">
          <div>
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              <Clock className="w-4 h-4 text-amber-400" />
              Early-Warning &amp; Lead-Time Performance (Unseen Test Wells)
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">
              Measures persistent CRITICAL warning reliability across {ew.total_recordings} unseen recordings.
            </p>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-center">
            <div className="bg-[#0b1120] border border-[#1e293b] rounded-lg p-3">
              <div className="text-xl font-mono font-bold text-emerald-400">{ew.detected_early}</div>
              <div className="text-[11px] text-slate-400">Detected Early</div>
            </div>
            <div className="bg-[#0b1120] border border-[#1e293b] rounded-lg p-3">
              <div className="text-xl font-mono font-bold text-sky-400">
                {ew.detected_late + ew.detected_no_lead_time}
              </div>
              <div className="text-[11px] text-slate-400">Detected (No LT)</div>
            </div>
            <div className="bg-[#0b1120] border border-[#1e293b] rounded-lg p-3">
              <div className="text-xl font-mono font-bold text-rose-400">{ew.missed_events}</div>
              <div className="text-[11px] text-slate-400">Missed Events</div>
            </div>
            <div className="bg-[#0b1120] border border-[#1e293b] rounded-lg p-3">
              <div className="text-xl font-mono font-bold text-amber-300">
                {ew.false_warnings}/{ew.total_normal_recordings}
              </div>
              <div className="text-[11px] text-slate-400">False Alarms</div>
            </div>
          </div>

          <div className="bg-[#0b1120] border border-[#1e293b] rounded-xl p-4 space-y-1.5 text-xs">
            <div className="font-semibold text-slate-200 flex items-center gap-1.5">
              <BarChart3 className="w-3.5 h-3.5 text-emerald-400" />
              Measurable Detection Lead Time ({ew.lead_time_stats.count} unseen early events)
            </div>
            {ew.lead_time_stats.count > 0 ? (
              <div className="font-mono text-emerald-300">
                Mean: {ew.lead_time_stats.mean_minutes} min · Median: {ew.lead_time_stats.median_minutes} min · Range:{' '}
                {ew.lead_time_stats.min_seconds}s to {ew.lead_time_stats.max_seconds}s
              </div>
            ) : (
              <div className="text-slate-400">
                Lead time is only computed when recordings include both a pre-event baseline and a labeled steady-state onset.
              </div>
            )}
          </div>

          <div className="text-[11px] text-slate-400 bg-[#0b1120] border border-slate-800 rounded-lg p-3">
            <strong className="text-slate-200">Global Most Influential Sensors (SHAP):</strong>{' '}
            {performance.global_shap.top_sensors
              .slice(0, 3)
              .map((s) => `${s.label} (${s.share_pct}%)`)
              .join(' · ')}
          </div>
        </div>
      </div>
    </div>
  )
}
