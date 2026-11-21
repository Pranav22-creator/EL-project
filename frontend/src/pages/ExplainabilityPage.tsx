import React from 'react'
import { BrainCircuit, Info } from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { GlobalShapResponse, LocalShapResponse, ReplayResponse } from '../types/api'
import { StatusBadge } from '../components/StatusBadge'

interface ExplainabilityPageProps {
  globalShap: GlobalShapResponse | null
  localShap: LocalShapResponse | null
  replay: ReplayResponse | null
  windowIdx: number
}

export function ExplainabilityPage({
  globalShap,
  localShap,
  replay,
  windowIdx,
}: ExplainabilityPageProps) {
  const topDriverSensor = localShap?.top_sensors?.[0]?.sensor || null
  const trendSlice =
    replay && topDriverSensor
      ? replay.sensor_series
          .slice(Math.max(0, windowIdx - 40), Math.min(replay.num_windows, windowIdx + 10))
          .map((pt) => ({
            window_idx: pt.window_idx,
            value: pt[topDriverSensor],
          }))
      : []

  return (
    <div className="space-y-5">
      {/* Scientific Note Banner */}
      <div className="bg-sky-500/10 border border-sky-500/30 rounded-xl px-4 py-3 flex items-start gap-3 text-xs text-sky-200">
        <Info className="w-4 h-4 text-sky-400 shrink-0 mt-0.5" />
        <div>
          <strong>Explainable AI (TreeSHAP on XGBoost):</strong> SHAP explanations quantify how each
          engineered feature and mapped physical sensor contributes to the XGBoost model&apos;s prediction.
          SHAP indicates <em>model contribution</em>, not proven physical causality.
        </div>
      </div>

      {/* Local SHAP Explanation for Current Replay Window */}
      <div className="bg-[#111827] border border-[#24324a] rounded-xl p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-white flex items-center gap-2">
              <BrainCircuit className="w-4 h-4 text-sky-400" />
              Local SHAP Explanation — Why Did the Model Issue This Prediction?
            </h2>
            {localShap && (
              <p className="text-xs text-slate-400 font-mono mt-0.5">
                Well {localShap.well_id} · Window #{localShap.window_idx + 1} ·{' '}
                {localShap.timestamp.replace('T', ' ').slice(0, 19)}
              </p>
            )}
          </div>
          {localShap && <StatusBadge status={localShap.warning_status} />}
        </div>

        {localShap ? (
          <>
            <div className="bg-[#0b1120] border border-[#24324a] rounded-lg p-4 text-sm text-slate-100 leading-relaxed">
              {localShap.plain_language_explanation}
            </div>

            <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
              {/* Local Sensor-Level Contributions */}
              <div className="bg-[#0b1120] border border-[#1e293b] rounded-xl p-4">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300 mb-3">
                  Sensor-Level Aggregated SHAP Contribution (Mapped from Features)
                </h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={localShap.top_sensors}
                      layout="vertical"
                      margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                      <XAxis type="number" stroke="#64748b" tick={{ fontSize: 10 }} />
                      <YAxis
                        type="category"
                        dataKey="sensor"
                        width={110}
                        stroke="#e2e8f0"
                        tick={{ fontSize: 11, fontFamily: 'monospace' }}
                      />
                      <Tooltip
                        formatter={(v: number) => [v.toFixed(4), 'Net SHAP']}
                        contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }}
                      />
                      <ReferenceLine x={0} stroke="#64748b" />
                      <Bar dataKey="net_shap" radius={[0, 4, 4, 0]} isAnimationActive={false}>
                        {localShap.top_sensors.map((s) => (
                          <Cell
                            key={s.sensor}
                            fill={s.direction === 'positive' ? '#f43f5e' : '#38bdf8'}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Local Engineered Feature Contributions */}
              <div className="bg-[#0b1120] border border-[#1e293b] rounded-xl p-4">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300 mb-3">
                  Top Contributing Engineered Features (Local TreeSHAP)
                </h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={localShap.top_features}
                      layout="vertical"
                      margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                      <XAxis type="number" stroke="#64748b" tick={{ fontSize: 10 }} />
                      <YAxis
                        type="category"
                        dataKey="feature"
                        width={165}
                        stroke="#cbd5e1"
                        tick={{ fontSize: 10, fontFamily: 'monospace' }}
                      />
                      <Tooltip
                        formatter={(v: number) => [v.toFixed(4), 'SHAP Value']}
                        contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }}
                      />
                      <ReferenceLine x={0} stroke="#64748b" />
                      <Bar dataKey="shap_value" radius={[0, 4, 4, 0]} isAnimationActive={false}>
                        {localShap.top_features.map((f) => (
                          <Cell
                            key={f.feature}
                            fill={f.direction === 'positive' ? '#fb7185' : '#38bdf8'}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>

            {/* Associated Sensor Trend for Top Contributing Sensor */}
            {topDriverSensor && trendSlice.length > 0 && (
              <div className="bg-[#0b1120] border border-[#1e293b] rounded-xl p-4">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300 mb-2">
                  Actual Sensor Trend for Primary Contributing Sensor:{' '}
                  <span className="text-sky-400 font-mono">{topDriverSensor}</span>
                </h3>
                <div className="h-44">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={trendSlice} margin={{ top: 5, right: 16, left: 0, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="window_idx" stroke="#64748b" tick={{ fontSize: 10 }} />
                      <YAxis stroke="#64748b" tick={{ fontSize: 10 }} domain={['auto', 'auto']} width={60} />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }}
                      />
                      <ReferenceLine x={windowIdx} stroke="#f43f5e" strokeWidth={2} />
                      <Line
                        type="monotone"
                        dataKey="value"
                        name={topDriverSensor}
                        stroke="#38bdf8"
                        strokeWidth={2}
                        dot={false}
                        isAnimationActive={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}
          </>
        ) : (
          <div className="text-xs text-slate-400 py-6 text-center">
            Loading local TreeSHAP explanation…
          </div>
        )}
      </div>

      {/* Global SHAP Feature & Sensor Importance */}
      {globalShap && (
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          <div className="bg-[#111827] border border-[#24324a] rounded-xl p-5">
            <h3 className="text-sm font-semibold text-white mb-1">
              Global SHAP Sensor Importance (Unseen Test Set, n={globalShap.samples_used})
            </h3>
            <p className="text-xs text-slate-400 mb-3">
              Aggregated share of total mean |SHAP| per physical sensor
            </p>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={globalShap.sensor_importance.slice(0, 10)}
                  layout="vertical"
                  margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                  <XAxis type="number" stroke="#64748b" tick={{ fontSize: 10 }} />
                  <YAxis
                    type="category"
                    dataKey="sensor"
                    width={115}
                    stroke="#e2e8f0"
                    tick={{ fontSize: 11, fontFamily: 'monospace' }}
                  />
                  <Tooltip
                    formatter={(v: number) => [`${v}%`, 'SHAP Share']}
                    contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }}
                  />
                  <Bar dataKey="relative_share_pct" fill="#14b8a6" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="bg-[#111827] border border-[#24324a] rounded-xl p-5">
            <h3 className="text-sm font-semibold text-white mb-1">
              Global SHAP Top 12 Engineered Features
            </h3>
            <p className="text-xs text-slate-400 mb-3">
              Mean |SHAP| magnitude across unseen test windows and event classes
            </p>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={globalShap.feature_importance.slice(0, 12)}
                  layout="vertical"
                  margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                  <XAxis type="number" stroke="#64748b" tick={{ fontSize: 10 }} />
                  <YAxis
                    type="category"
                    dataKey="feature"
                    width={165}
                    stroke="#cbd5e1"
                    tick={{ fontSize: 10, fontFamily: 'monospace' }}
                  />
                  <Tooltip
                    formatter={(v: number) => [v.toFixed(5), 'Mean |SHAP|']}
                    contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }}
                  />
                  <Bar dataKey="mean_abs_shap" fill="#38bdf8" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

