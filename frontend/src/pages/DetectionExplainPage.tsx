import React from 'react'
import { ArrowDownRight, ArrowUpRight, BrainCircuit, Clock, Layers } from 'lucide-react'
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
import type { ReplayResponse, ShapExplanation } from '../types/api'
import { RiskCard } from '../components/RiskCard'
import { StatusBadge } from '../components/StatusBadge'

interface DetectionExplainPageProps {
  replay: ReplayResponse | null
  windowIdx: number
  explanation: ShapExplanation | null
  shapError?: string | null
}

export function DetectionExplainPage({
  replay,
  windowIdx,
  explanation,
  shapError,
}: DetectionExplainPageProps) {
  if (!replay || replay.windows.length === 0) {
    return (
      <div className="p-10 text-center text-slate-400">
        Select an oil well and recording above to see predictions, risk breakdown, and SHAP explanations.
      </div>
    )
  }

  const safeIdx = Math.min(windowIdx, replay.windows.length - 1)
  const cur = replay.windows[safeIdx]
  if (!cur) return null
  const timing = replay.timing

  // Top 6 event probabilities for a crisp chart
  const eventProbData = cur.event_probabilities.slice(0, 6).map((ep) => ({
    name: ep.class_name,
    pct: Number((ep.probability * 100).toFixed(1)),
    classId: ep.class_id,
  }))

  // Abnormal probability over the recording timeline
  const probLineData = replay.windows.map((w) => ({
    window_idx: w.window_idx,
    time: w.timestamp.slice(11, 19),
    abnPct: Number((w.abnormal_probability * 100).toFixed(1)),
  }))

  const formatTick = (idx: number) => {
    const pt = probLineData[idx]
    return pt ? pt.time : String(idx)
  }

  return (
    <div className="space-y-5">
      {/* Row 1: Prediction Summary + Transparent Risk Score Breakdown */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="lg:col-span-2 bg-[#111827] border border-[#24324a] rounded-xl p-5 flex flex-col justify-between space-y-4">
          <div className="flex items-start justify-between gap-3">
            <div>
              <div className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                <Layers className="w-4 h-4 text-sky-400" />
                Event Detection Result
              </div>
              <h2 className="text-2xl font-bold text-white mt-1.5">{cur.predicted_event}</h2>
              <p className="text-xs text-slate-400 mt-1">
                Actual 3W Label: <span className="text-slate-200 font-medium">{cur.actual_event}</span> ·{' '}
                <span className="font-mono">{cur.timestamp.replace('T', ' ').slice(0, 19)}</span>
              </p>
            </div>
            <StatusBadge status={cur.warning_status} />
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-2 border-t border-slate-800">
            <div className="bg-[#0b1120] border border-[#1e293b] rounded-lg p-3">
              <div className="text-[11px] text-slate-400">Prediction Confidence</div>
              <div className="text-xl font-mono font-bold text-sky-300 mt-0.5">
                {(cur.confidence * 100).toFixed(1)}%
              </div>
            </div>
            <div className="bg-[#0b1120] border border-[#1e293b] rounded-lg p-3">
              <div className="text-[11px] text-slate-400">Abnormal Event Probability</div>
              <div className="text-xl font-mono font-bold text-amber-300 mt-0.5">
                {(cur.abnormal_probability * 100).toFixed(1)}%
              </div>
            </div>
            <div className="bg-[#0b1120] border border-[#1e293b] rounded-lg p-3">
              <div className="text-[11px] text-slate-400 flex items-center gap-1">
                <Clock className="w-3.5 h-3.5 text-emerald-400" />
                Detection Lead Time
              </div>
              {timing.lead_time_available && timing.lead_time_minutes !== null ? (
                <div className="text-lg font-mono font-bold text-emerald-400 mt-0.5">
                  {timing.lead_time_minutes >= 0 ? '+' : ''}
                  {timing.lead_time_minutes.toFixed(1)} min
                </div>
              ) : (
                <div className="text-xs text-slate-300 mt-1">Unavailable</div>
              )}
            </div>
          </div>

          <div className="text-xs text-slate-400 bg-[#0b1120] border border-[#1e293b] rounded-lg px-3 py-2">
            <strong className="text-slate-200">Lead-Time Note:</strong> {timing.lead_time_reason}
          </div>
        </div>

        {/* Transparent Risk Score Card with Full Breakdown */}
        <RiskCard
          score={cur.risk_score}
          category={cur.risk_category}
          breakdown={cur.risk_breakdown}
          disclaimer={cur.risk_disclaimer}
          showBreakdown={true}
        />
      </div>

      {/* Row 2: What Influenced the Prediction? (Simple SHAP) */}
      <div className="bg-[#111827] border border-[#24324a] rounded-xl p-5 space-y-4">
        <div>
          <h3 className="text-base font-semibold text-white flex items-center gap-2">
            <BrainCircuit className="w-4 h-4 text-sky-400" />
            What Influenced the Prediction? (SHAP Explanation)
          </h3>
          <p className="text-xs text-slate-400 mt-0.5">
            Shows the top 3 sensors that pushed the XGBoost model toward or away from this prediction
          </p>
        </div>

        {explanation ? (
          <>
            {/* One Short Plain-English Explanation */}
            <div className="bg-sky-500/10 border border-sky-500/30 rounded-xl p-4 text-sm text-sky-100 font-medium leading-relaxed">
              &ldquo;{explanation.plain_english_explanation}&rdquo;
            </div>

            {/* Top 3 Contributing Sensors */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              {explanation.top_sensors.map((s, idx) => {
                const inc = s.effect === 'Increased'
                return (
                  <div
                    key={s.sensor}
                    className="bg-[#0b1120] border border-[#1e293b] rounded-xl p-4 space-y-2"
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-[11px] font-mono text-slate-400">TOP SENSOR #{idx + 1}</span>
                      <span
                        className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-semibold border ${
                          inc
                            ? 'bg-rose-500/15 text-rose-300 border-rose-500/40'
                            : 'bg-sky-500/15 text-sky-300 border-sky-500/40'
                        }`}
                      >
                        {inc ? (
                          <ArrowUpRight className="w-3 h-3" />
                        ) : (
                          <ArrowDownRight className="w-3 h-3" />
                        )}
                        {s.effect} Probability
                      </span>
                    </div>
                    <div className="text-sm font-semibold text-white">{s.label}</div>
                    <div className="text-xs text-slate-400">
                      Main change: <span className="text-slate-200">{s.main_behaviour}</span>
                    </div>
                  </div>
                )
              })}
            </div>

            {/* Simple SHAP Feature-Importance Bar Chart */}
            <div className="bg-[#0b1120] border border-[#1e293b] rounded-xl p-4">
              <div className="text-xs font-semibold text-slate-300 mb-3">
                Simple SHAP Feature-Importance Bar Chart (Top 6 Sensor Measurements)
              </div>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={explanation.top_features}
                    layout="vertical"
                    margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                    <XAxis type="number" stroke="#64748b" tick={{ fontSize: 10 }} />
                    <YAxis
                      type="category"
                      dataKey="label"
                      width={215}
                      stroke="#cbd5e1"
                      tick={{ fontSize: 11 }}
                    />
                    <Tooltip
                      formatter={(v: number) => [v.toFixed(4), 'SHAP Impact']}
                      contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }}
                    />
                    <ReferenceLine x={0} stroke="#64748b" />
                    <Bar dataKey="impact" radius={[0, 4, 4, 0]} isAnimationActive={false}>
                      {explanation.top_features.map((f) => (
                        <Cell
                          key={f.feature}
                          fill={f.effect === 'Increased' ? '#f43f5e' : '#38bdf8'}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <p className="text-[11px] text-slate-500 mt-2">{explanation.note}</p>
            </div>
          </>
        ) : shapError ? (
          <div className="text-xs text-rose-300 bg-rose-500/10 border border-rose-500/30 rounded-lg p-4 text-center">
            Unable to compute SHAP explanation: {shapError}
          </div>
        ) : (
          <div className="text-xs text-slate-400 py-6 text-center">Calculating SHAP explanation…</div>
        )}
      </div>

      {/* Row 3: Probability of Each Event + Abnormal Probability Over Time */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        <div className="bg-[#111827] border border-[#24324a] rounded-xl p-4">
          <h3 className="text-sm font-semibold text-white mb-1">Probability of Each Event (%)</h3>
          <p className="text-xs text-slate-400 mb-3">
            Direct output probabilities from the XGBoost classifier for the current time window
          </p>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={eventProbData}
                layout="vertical"
                margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                <XAxis type="number" domain={[0, 100]} stroke="#64748b" tick={{ fontSize: 10 }} />
                <YAxis
                  type="category"
                  dataKey="name"
                  width={165}
                  stroke="#cbd5e1"
                  tick={{ fontSize: 11 }}
                />
                <Tooltip
                  formatter={(v: number) => [`${v}%`, 'Probability']}
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }}
                />
                <Bar dataKey="pct" radius={[0, 4, 4, 0]} isAnimationActive={false}>
                  {eventProbData.map((entry, idx) => (
                    <Cell
                      key={entry.classId}
                      fill={idx === 0 ? (entry.classId === 0 ? '#10b981' : '#f43f5e') : '#38bdf8'}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-[#111827] border border-[#24324a] rounded-xl p-4">
          <h3 className="text-sm font-semibold text-white mb-1">
            Early-Warning Probability Timeline (Full Recording)
          </h3>
          <p className="text-xs text-slate-400 mb-3">
            Cyan = current step · Amber = Warning (45%) · Red = Critical (65%) · Purple = Event Onset
          </p>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={probLineData} margin={{ top: 14, right: 14, left: -10, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  dataKey="window_idx"
                  stroke="#64748b"
                  tick={{ fontSize: 10 }}
                  tickFormatter={formatTick}
                />
                <YAxis domain={[0, 100]} stroke="#64748b" tick={{ fontSize: 10 }} />
                <Tooltip
                  labelFormatter={(idx) => `Time: ${formatTick(Number(idx))} (Step ${Number(idx) + 1})`}
                  formatter={(v: number) => [`${v}%`, 'Abnormal Probability']}
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }}
                />
                <ReferenceLine y={45} stroke="#f59e0b" strokeDasharray="4 4" />
                <ReferenceLine y={65} stroke="#f43f5e" strokeDasharray="4 4" />
                {timing.first_critical_idx !== null && (
                  <ReferenceLine
                    x={timing.first_critical_idx}
                    stroke="#f97316"
                    strokeDasharray="3 3"
                    label={{ value: '1st Critical', fill: '#fb923c', fontSize: 10, position: 'top' }}
                  />
                )}
                {timing.event_start_idx !== null && (
                  <ReferenceLine
                    x={timing.event_start_idx}
                    stroke="#a78bfa"
                    strokeDasharray="3 3"
                    label={{ value: 'Event Onset', fill: '#c4b5fd', fontSize: 10, position: 'insideTopRight' }}
                  />
                )}
                <ReferenceLine x={safeIdx} stroke="#38bdf8" strokeWidth={2} />
                <Line
                  type="monotone"
                  dataKey="abnPct"
                  stroke="#fbbf24"
                  dot={false}
                  strokeWidth={2}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  )
}
