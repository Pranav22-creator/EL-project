import { BarChart3, Clock, Database, Globe, ImageIcon, ShieldCheck } from 'lucide-react'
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
import {
  AnimatedContent,
  CountUp,
  GlareHover,
  ShinyText,
  SplitText,
  SpotlightCard,
} from '../components/reactbits'

interface ModelPerformancePageProps {
  performance: PerformanceResponse | null
  accentHex?: string
}

const FIGURES = [
  { file: 'confusion_matrix.png', title: '10×10 Confusion Matrix' },
  { file: 'cross_well_accuracy.png', title: '5-Fold Cross-Well Accuracy' },
  { file: 'global_shap.png', title: 'Global TreeSHAP Sensor Share' },
]

export function ModelPerformancePage({
  performance,
  accentHex = '#f59e0b',
}: ModelPerformancePageProps) {
  if (!performance) {
    return (
      <SpotlightCard className="p-10 text-center text-zinc-400">
        Loading real evaluation metrics from saved model evaluation…
      </SpotlightCard>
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
      <AnimatedContent>
        <SpotlightCard className="p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base sm:text-lg font-bold text-white flex items-center gap-2">
                <Database className="w-4 h-4 theme-accent-text" />
                <SplitText
                  text={`Dataset & Well-Wise Split Summary (${ds.name} v${ds.version})`}
                  delay={18}
                />
              </h2>
              <p className="text-xs text-zinc-400 mt-0.5">
                Real offshore oil-well recordings only · {ds.selected_sensors.length} core sensors ×{' '}
                {ds.features_per_sensor} causal statistical features = {ds.num_features} features ·{' '}
                {performance.model.algorithm}
              </p>
            </div>
            <span className="px-3 py-1 rounded-full text-xs font-semibold bg-emerald-500/15 border border-emerald-400/35">
              <ShinyText text="Zero Well Overlap Between Train & Test" speed={4.5} />
            </span>
          </div>

          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            {[
              {
                label: 'Real Oil Wells Used',
                val: ds.num_wells,
                sub: `${ds.num_recordings} real recordings`,
                cls: 'text-white',
                dec: 0,
                suf: '',
              },
              {
                label: 'Training Samples',
                val: sp.train.num_windows,
                sub: `${sp.train.num_wells} training wells`,
                cls: 'theme-accent-text',
                dec: 0,
                suf: '',
              },
              {
                label: 'Unseen Testing Samples',
                val: sp.test.num_windows,
                sub: `${sp.test.num_wells} completely unseen wells`,
                cls: 'text-rose-300',
                dec: 0,
                suf: '',
              },
              {
                label: 'Raw Observations Cleaned',
                val: ds.total_raw_observations / 1_000_000,
                sub: `${ds.window_size_seconds}s window / ${ds.step_size_seconds}s step`,
                cls: 'text-emerald-300',
                dec: 1,
                suf: 'M',
              },
            ].map((k) => (
              <GlareHover key={k.label} glareOpacity={0.14} className="rounded-xl">
                <div className="telemetry-grid-card rounded-xl p-3.5 h-full">
                  <div className="text-[11px] text-zinc-400">{k.label}</div>
                  <div className={`text-2xl font-mono font-bold mt-1 ${k.cls}`}>
                    <CountUp to={k.val} decimals={k.dec} suffix={k.suf} duration={0.75} />
                  </div>
                  <div className="text-[11px] text-zinc-500">{k.sub}</div>
                </div>
              </GlareHover>
            ))}
          </div>
        </SpotlightCard>
      </AnimatedContent>

      {/* Section 2: Unseen Test Metrics */}
      <AnimatedContent delay={0.08}>
        <SpotlightCard spotlightColor="rgba(16, 185, 129, 0.16)" className="p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              <ShieldCheck className="w-4 h-4 text-emerald-400" />
              Unseen Test Wells Performance ({performance.model.algorithm})
            </h3>
            <span className="text-[11px] font-mono text-zinc-400">
              n = {tm.num_samples.toLocaleString()} windows
            </span>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
            {[
              { label: 'Accuracy', val: tm.accuracy * 100, color: 'text-white' },
              { label: 'Precision', val: tm.precision * 100, color: 'theme-accent-text' },
              { label: 'Recall', val: tm.recall * 100, color: 'theme-accent-text' },
              { label: 'Macro F1-Score', val: tm.macro_f1 * 100, color: 'text-emerald-300' },
              { label: 'Weighted F1', val: tm.weighted_f1 * 100, color: 'text-emerald-300' },
              { label: 'False-Alarm Rate', val: tm.false_alarm_rate * 100, color: 'text-rose-300' },
            ].map((m) => (
              <GlareHover key={m.label} glareOpacity={0.14} className="rounded-xl">
                <div className="telemetry-grid-card rounded-xl p-3 h-full">
                  <div className="text-[11px] text-zinc-400">{m.label}</div>
                  <div className={`text-xl font-mono font-bold mt-1 ${m.color}`}>
                    <CountUp to={m.val} decimals={1} suffix="%" duration={0.75} />
                  </div>
                </div>
              </GlareHover>
            ))}
          </div>

          <div>
            <div className="text-xs font-semibold text-zinc-300 mb-2">
              Confusion Matrix (Unseen Test Wells)
            </div>
            <ConfusionMatrix matrix={tm.confusion_matrix} labels={tm.class_labels} />
          </div>

          <div className="pt-3 border-t border-white/10 overflow-x-auto">
            <div className="text-xs font-semibold text-zinc-300 mb-2">
              Per-Event Unseen Test Performance
            </div>
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-white/10 text-zinc-400">
                  <th className="py-2 text-left">Event Class</th>
                  <th className="py-2 text-right">Test Samples</th>
                  <th className="py-2 text-right">Precision</th>
                  <th className="py-2 text-right">Recall</th>
                  <th className="py-2 text-right">F1-Score</th>
                </tr>
              </thead>
              <tbody>
                {tm.per_class.map((pc) => (
                  <tr
                    key={pc.class_id}
                    className="border-b border-white/[0.06] hover:bg-white/[0.03] transition-colors"
                  >
                    <td className="py-2 text-zinc-200">
                      <span className="font-mono theme-accent-text mr-1.5">C{pc.class_id}</span>
                      {pc.class_name}
                    </td>
                    <td className="py-2 text-right font-mono text-zinc-300">
                      {pc.support.toLocaleString()}
                    </td>
                    <td className="py-2 text-right font-mono text-zinc-200">
                      {(pc.precision * 100).toFixed(1)}%
                    </td>
                    <td className="py-2 text-right font-mono text-zinc-200">
                      {(pc.recall * 100).toFixed(1)}%
                    </td>
                    <td className="py-2 text-right font-mono font-semibold text-emerald-300">
                      {(pc.f1_score * 100).toFixed(1)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SpotlightCard>
      </AnimatedContent>

      {/* Section 3: Cross-Well Testing + Early Warning */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        <AnimatedContent delay={0.14}>
          <SpotlightCard className="p-5 space-y-3 h-full">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                <Globe className="w-4 h-4 theme-accent-text" />
                Cross-Well Testing ({cw.n_folds}-Fold Across {cw.total_wells} Wells)
              </h3>
              <div className="flex flex-wrap gap-1.5 text-[11px] font-mono">
                <span className="px-2 py-0.5 rounded-lg bg-black/45 border border-emerald-400/30 text-emerald-300">
                  Acc {(cw.overall.accuracy * 100).toFixed(1)}%
                </span>
                <span className="px-2 py-0.5 rounded-lg theme-accent-pill">
                  W-F1 {(cw.overall.weighted_f1 * 100).toFixed(1)}%
                </span>
                <span className="px-2 py-0.5 rounded-lg bg-black/45 border border-white/15 text-zinc-200">
                  M-F1 {(cw.overall.macro_f1 * 100).toFixed(1)}%
                </span>
              </div>
            </div>
            <p className="text-xs text-zinc-400">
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
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                  <XAxis
                    dataKey="well"
                    stroke="#a1a1aa"
                    angle={-50}
                    textAnchor="end"
                    interval={0}
                    tick={{ fontSize: 8.5 }}
                  />
                  <YAxis domain={[0, 100]} stroke="#71717a" tick={{ fontSize: 10 }} />
                  <Tooltip
                    formatter={(v: number) => [`${v}%`, 'Unseen-Well Accuracy']}
                    contentStyle={{
                      backgroundColor: 'rgba(12, 10, 9, 0.95)',
                      borderColor: 'rgba(245, 158, 11, 0.4)',
                      borderRadius: '10px',
                      fontSize: '12px',
                    }}
                  />
                  <Bar dataKey="accPct" radius={[3, 3, 0, 0]}>
                    {cw.per_well_results.map((w) => (
                      <Cell key={w.well_id} fill={w.split === 'test' ? '#f43f5e' : accentHex} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
            <div className="flex flex-wrap gap-4 text-[11px] text-zinc-400">
              <span className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-sm" style={{ background: accentHex }} />{' '}
                Training-Split Wells (OOF Tested)
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-sm bg-rose-500" /> Holdout Unseen Test Wells
              </span>
            </div>
          </SpotlightCard>
        </AnimatedContent>

        <AnimatedContent delay={0.18}>
          <SpotlightCard spotlightColor="rgba(244, 63, 94, 0.14)" className="p-5 h-full">
            <div className="flex flex-col justify-between h-full space-y-4">
              <div>
                <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                  <Clock className="w-4 h-4 theme-accent-text" />
                  Early-Warning &amp; Lead-Time Performance (Unseen Test Wells)
                </h3>
                <p className="text-xs text-zinc-400 mt-0.5">
                  Persistent CRITICAL warning reliability across {ew.total_recordings} unseen
                  recordings.
                </p>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-center">
                <div className="telemetry-grid-card rounded-xl p-3">
                  <div className="text-xl font-mono font-bold text-emerald-400">
                    <CountUp to={ew.detected_early} duration={0.6} />
                  </div>
                  <div className="text-[11px] text-zinc-400">Detected Early</div>
                </div>
                <div className="telemetry-grid-card rounded-xl p-3">
                  <div className="text-xl font-mono font-bold theme-accent-text">
                    <CountUp to={ew.detected_late + ew.detected_no_lead_time} duration={0.6} />
                  </div>
                  <div className="text-[11px] text-zinc-400">Detected (No LT)</div>
                </div>
                <div className="telemetry-grid-card rounded-xl p-3">
                  <div className="text-xl font-mono font-bold text-rose-400">
                    <CountUp to={ew.missed_events} duration={0.6} />
                  </div>
                  <div className="text-[11px] text-zinc-400">Missed Events</div>
                </div>
                <div className="telemetry-grid-card rounded-xl p-3">
                  <div className="text-xl font-mono font-bold text-amber-300">
                    {ew.false_warnings}/{ew.total_normal_recordings}
                  </div>
                  <div className="text-[11px] text-zinc-400">False Alarms</div>
                </div>
              </div>

              <div className="telemetry-grid-card rounded-xl p-4 space-y-1.5 text-xs">
                <div className="font-semibold text-zinc-200 flex items-center gap-1.5">
                  <BarChart3 className="w-3.5 h-3.5 text-emerald-400" />
                  Measurable Detection Lead Time ({ew.lead_time_stats.count} unseen early events)
                </div>
                {ew.lead_time_stats.count > 0 ? (
                  <div className="font-mono text-emerald-300">
                    Mean: {ew.lead_time_stats.mean_minutes} min · Median:{' '}
                    {ew.lead_time_stats.median_minutes} min · Range:{' '}
                    {ew.lead_time_stats.min_seconds}s to {ew.lead_time_stats.max_seconds}s
                  </div>
                ) : (
                  <div className="text-zinc-400">
                    Lead time is only computed when recordings include both a pre-event baseline and
                    a labeled steady-state onset.
                  </div>
                )}
              </div>

              <div className="telemetry-grid-card rounded-xl p-4 space-y-2.5">
                <div className="text-xs font-semibold text-zinc-200">
                  Global Most Influential Sensors (TreeSHAP)
                </div>
                <div className="space-y-2">
                  {performance.global_shap.top_sensors.slice(0, 4).map((s) => (
                    <div key={s.sensor} className="space-y-1">
                      <div className="flex justify-between text-[11px]">
                        <span className="text-zinc-300">{s.label}</span>
                        <span className="font-mono theme-accent-text">{s.share_pct}%</span>
                      </div>
                      <div className="h-1.5 w-full rounded-full bg-white/10 overflow-hidden">
                        <div
                          className="h-full rounded-full"
                          style={{
                            width: `${Math.min(100, s.share_pct * 4)}%`,
                            background: `linear-gradient(90deg, ${accentHex}, var(--accent-secondary))`,
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
                <p className="text-[10px] text-zinc-500 pt-1">{performance.global_shap.note}</p>
              </div>
            </div>
          </SpotlightCard>
        </AnimatedContent>
      </div>

      {/* Section 4: Evaluation Figures Gallery */}
      <AnimatedContent delay={0.24}>
        <SpotlightCard className="p-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              <ImageIcon className="w-4 h-4 theme-accent-text" />
              Saved Evaluation Figures (Frozen Pipeline Outputs)
            </h3>
            <span className="text-[10px] font-mono text-amber-200/85">
              {performance.severity_disclaimer}
            </span>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {FIGURES.map((fig) => (
              <GlareHover key={fig.file} glareOpacity={0.14} className="rounded-xl">
                <div className="telemetry-grid-card rounded-xl p-3 space-y-2 h-full">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="font-semibold text-zinc-200">{fig.title}</span>
                    <span className="font-mono text-zinc-500 text-[10px]">{fig.file}</span>
                  </div>
                  <img
                    src={`/api/figures/${fig.file}`}
                    alt={fig.title}
                    loading="lazy"
                    className="w-full rounded-lg border border-white/10 bg-white"
                  />
                </div>
              </GlareHover>
            ))}
          </div>
        </SpotlightCard>
      </AnimatedContent>
    </div>
  )
}
