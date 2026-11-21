import React from 'react'
import {
  Activity,
  AlertTriangle,
  Clock,
  Cpu,
  Gauge,
  ShieldAlert,
  TrendingUp,
} from 'lucide-react'
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { HealthResponse, LocalShapResponse, ReplayResponse } from '../types/api'
import { RiskGauge } from '../components/RiskGauge'
import { StatusBadge } from '../components/StatusBadge'

interface OverviewDashboardProps {
  health: HealthResponse | null
  replay: ReplayResponse | null
  windowIdx: number
  localShap: LocalShapResponse | null
  onSeek: (idx: number) => void
  onNavigate: (tab: string) => void
}

export function OverviewDashboard({
  health,
  replay,
  windowIdx,
  localShap,
  onSeek,
  onNavigate,
}: OverviewDashboardProps) {
  if (!replay) {
    return (
      <div className="p-8 text-center text-slate-400">
        Select an oil well and recording above to begin real 3W dataset replay monitoring.
      </div>
    )
  }

  const cur = replay.windows[windowIdx]
  const sensorSnap = replay.sensor_series[windowIdx] || {}
  const timing = replay.timing

  // Slice trajectory up to current replay window (strictly causal replay view)
  const historySlice = replay.windows.slice(0, windowIdx + 1).map((w) => ({
    idx: w.window_idx,
    time: w.window_end.slice(11, 19),
    abnProbPct: Number((w.abnormal_probability * 100).toFixed(1)),
    risk: w.risk_score,
    confidencePct: Number((w.confidence * 100).toFixed(1)),
  }))

  const visibleAlerts = replay.alerts.filter((a) => a.window_idx <= windowIdx).slice(-8).reverse()

  return (
    <div className="space-y-5">
      {/* Top KPI Row */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
        {/* System & Well Status */}
        <div className="bg-[#111827] border border-[#24324a] rounded-xl p-4 flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              System &amp; Well Status
            </span>
            <Cpu className="w-4 h-4 text-sky-400" />
          </div>
          <div className="my-2">
            <div className="text-xl font-bold text-white font-mono">{replay.well_id}</div>
            <div className="text-xs text-slate-400 truncate mt-0.5" title={replay.recording_id}>
              Recording: {replay.recording_id}
            </div>
          </div>
          <div className="flex items-center justify-between border-t border-slate-800 pt-2 text-xs">
            <span className="text-emerald-400 font-medium">
              ● {health?.model_loaded ? 'XGBoost Active' : 'Offline'}
            </span>
            <span className="text-slate-400 font-mono">
              {replay.selected_sensors.length} Active Sensors
            </span>
          </div>
        </div>

        {/* Current Event Prediction & Confidence */}
        <div className="bg-[#111827] border border-[#24324a] rounded-xl p-4 flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Current Event Prediction
            </span>
            <StatusBadge status={cur.warning_status} />
          </div>
          <div className="my-2">
            <div className="text-lg font-bold text-white leading-tight">{cur.predicted_event}</div>
            <div className="text-xs text-slate-400 mt-1">
              Ground Truth ({cur.is_transient_truth ? 'Transient' : cur.is_steady_event_truth ? 'Steady Event' : 'Normal'}):{' '}
              <span className="text-slate-200 font-medium">{cur.actual_class_name}</span>
            </div>
          </div>
          <div className="grid grid-cols-2 gap-2 border-t border-slate-800 pt-2 text-xs">
            <div>
              <span className="text-slate-400 block text-[10px]">MODEL CONFIDENCE</span>
              <span className="font-mono font-bold text-sky-300 text-sm">
                {(cur.confidence * 100).toFixed(1)}%
              </span>
            </div>
            <div>
              <span className="text-slate-400 block text-[10px]">ABNORMAL PROB</span>
              <span className="font-mono font-bold text-amber-300 text-sm">
                {(cur.abnormal_probability * 100).toFixed(1)}%
              </span>
            </div>
          </div>
        </div>

        {/* Model-Derived Risk Gauge */}
        <RiskGauge
          score={cur.risk_score}
          category={cur.risk_category}
          components={cur.risk_components}
          disclaimer={cur.risk_disclaimer}
        />

        {/* Detection Lead Time */}
        <div className="bg-[#111827] border border-[#24324a] rounded-xl p-4 flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Detection Lead Time
            </span>
            <Clock className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="my-2">
            {timing.lead_time_available && timing.lead_time_seconds !== null ? (
              <>
                <div
                  className={`text-2xl font-bold font-mono ${
                    timing.lead_time_seconds >= 0 ? 'text-emerald-400' : 'text-rose-400'
                  }`}
                >
                  {timing.lead_time_seconds >= 0 ? '+' : ''}
                  {timing.lead_time_minutes?.toFixed(2)} min
                </div>
                <div className="text-xs font-mono text-slate-400">
                  ({timing.lead_time_seconds.toFixed(0)} seconds) · {timing.outcome.replace(/_/g, ' ')}
                </div>
              </>
            ) : (
              <>
                <div className="text-base font-semibold text-slate-300">Unavailable</div>
                <div className="text-[11px] text-slate-400 mt-1 line-clamp-2">
                  {timing.lead_time_reason}
                </div>
              </>
            )}
          </div>
          <div className="border-t border-slate-800 pt-2 text-[11px] text-slate-400 flex justify-between">
            <span>Persist: {cur.consecutive_warning_windows} win</span>
            <button
              onClick={() => onNavigate('early-warning')}
              className="text-sky-400 hover:underline font-medium"
            >
              Timeline →
            </button>
          </div>
        </div>
      </div>

      {/* Middle Row: Real-Time Abnormal Prob & Risk Trajectory + Sensor Status */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
        {/* Trajectory Chart */}
        <div className="xl:col-span-2 bg-[#111827] border border-[#24324a] rounded-xl p-4">
          <div className="flex items-center justify-between mb-3">
            <div>
              <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                <TrendingUp className="w-4 h-4 text-sky-400" />
                Live Causal Trajectory — Abnormal Probability &amp; Risk Score
              </h3>
              <p className="text-xs text-slate-400">
                Computed strictly up to replay window #{windowIdx + 1} from real 3W sensor readings
              </p>
            </div>
            <div className="text-xs font-mono text-slate-400">
              {cur.window_end.replace('T', ' ').slice(0, 19)}
            </div>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={historySlice} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                <defs>
                  <linearGradient id="abnGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#f59e0b" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#f59e0b" stopOpacity={0.02} />
                  </linearGradient>
                  <linearGradient id="riskGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#f43f5e" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#f43f5e" stopOpacity={0.02} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="time" stroke="#64748b" tick={{ fontSize: 10 }} minTickGap={30} />
                <YAxis domain={[0, 100]} stroke="#64748b" tick={{ fontSize: 10 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    borderColor: '#334155',
                    fontSize: '12px',
                  }}
                />
                <ReferenceLine y={65} stroke="#f59e0b" strokeDasharray="4 4" />
                <Area
                  type="monotone"
                  dataKey="abnProbPct"
                  name="Abnormal Prob (%)"
                  stroke="#f59e0b"
                  fill="url(#abnGrad)"
                  strokeWidth={2}
                  isAnimationActive={false}
                />
                <Area
                  type="monotone"
                  dataKey="risk"
                  name="Risk Score (0-100)"
                  stroke="#f43f5e"
                  fill="url(#riskGrad)"
                  strokeWidth={2}
                  isAnimationActive={false}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Current Sensor Readings Grid */}
        <div className="bg-[#111827] border border-[#24324a] rounded-xl p-4 flex flex-col">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              <Gauge className="w-4 h-4 text-teal-400" />
              Current Sensor Status
            </h3>
            <button
              onClick={() => onNavigate('sensors')}
              className="text-xs text-sky-400 hover:underline"
            >
              Full Trends →
            </button>
          </div>
          <div className="grid grid-cols-2 gap-2 overflow-y-auto max-h-64 pr-1">
            {replay.selected_sensors.map((sensor) => {
              const rawVal = sensorSnap[sensor]
              const isValid = rawVal !== null && rawVal !== undefined
              return (
                <div
                  key={sensor}
                  className="bg-[#0b1120] border border-[#1e293b] rounded-lg px-3 py-2"
                >
                  <div className="text-[11px] font-mono text-slate-400 truncate" title={sensor}>
                    {sensor}
                  </div>
                  <div className="text-sm font-mono font-semibold text-slate-100 mt-0.5">
                    {isValid ? Number(rawVal).toLocaleString(undefined, { maximumFractionDigits: 3 }) : 'N/A'}
                  </div>
                </div>
              )
            })}
          </div>
        </div>
      </div>

      {/* Bottom Row: Local SHAP Explanation Preview + Recent Alerts */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        {/* Live SHAP Explanation Card */}
        <div className="bg-[#111827] border border-[#24324a] rounded-xl p-4">
          <div className="flex items-center justify-between mb-2">
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              <Activity className="w-4 h-4 text-sky-400" />
              Why Did the Model Issue This Prediction? (Live TreeSHAP)
            </h3>
            <button
              onClick={() => onNavigate('explainability')}
              className="text-xs text-sky-400 hover:underline"
            >
              Full SHAP Analysis →
            </button>
          </div>
          {localShap ? (
            <div className="space-y-3">
              <p className="text-xs text-slate-200 bg-[#0b1120] border border-[#24324a] rounded-lg p-3 leading-relaxed">
                {localShap.plain_language_explanation}
              </p>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                {localShap.top_sensors.slice(0, 6).map((s) => (
                  <div
                    key={s.sensor}
                    className="bg-[#0b1120] border border-[#1e293b] rounded-lg px-2.5 py-2"
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-mono font-semibold text-white">{s.sensor}</span>
                      <span
                        className={`text-[11px] font-mono font-semibold ${
                          s.direction === 'positive' ? 'text-rose-400' : 'text-sky-400'
                        }`}
                      >
                        {s.net_shap >= 0 ? '+' : ''}
                        {s.net_shap.toFixed(3)}
                      </span>
                    </div>
                    <div className="text-[10px] text-slate-400 truncate mt-0.5">
                      via {s.primary_metric}
                    </div>
                  </div>
                ))}
              </div>
              <p className="text-[10px] text-slate-500 italic">{localShap.scientific_note}</p>
            </div>
          ) : (
            <div className="text-xs text-slate-400 py-6 text-center">
              Computing local TreeSHAP explanation for current window…
            </div>
          )}
        </div>

        {/* Recent Alerts Feed */}
        <div className="bg-[#111827] border border-[#24324a] rounded-xl p-4">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              <ShieldAlert className="w-4 h-4 text-amber-400" />
              Recent Alerts (Up to Current Replay Time)
            </h3>
            <span className="text-xs text-slate-400 font-mono">
              {visibleAlerts.length} / {replay.alerts.length} total
            </span>
          </div>
          {visibleAlerts.length === 0 ? (
            <div className="text-xs text-slate-400 py-8 text-center bg-[#0b1120] rounded-lg border border-[#1e293b]">
              No abnormal warning transitions detected up to window #{windowIdx + 1}.
            </div>
          ) : (
            <div className="space-y-2 max-h-52 overflow-y-auto pr-1">
              {visibleAlerts.map((a, i) => (
                <button
                  key={`${a.window_idx}-${i}`}
                  onClick={() => onSeek(a.window_idx)}
                  className="w-full text-left bg-[#0b1120] hover:bg-[#162033] border border-[#1e293b] rounded-lg px-3 py-2 flex items-center justify-between transition"
                >
                  <div className="flex items-center gap-2.5 min-w-0">
                    <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
                    <div className="min-w-0">
                      <div className="text-xs font-semibold text-slate-100 truncate">
                        {a.predicted_event}
                      </div>
                      <div className="text-[11px] font-mono text-slate-400">
                        {a.timestamp.replace('T', ' ').slice(0, 19)} · Win #{a.window_idx + 1}
                      </div>
                    </div>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <span className="text-xs font-mono text-slate-300">
                      Risk {a.risk_score.toFixed(0)}
                    </span>
                    <StatusBadge status={a.status} />
                  </div>
                </button>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

