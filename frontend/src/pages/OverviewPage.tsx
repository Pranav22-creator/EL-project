import React from 'react'
import { AlertTriangle, Cpu, Gauge, ShieldAlert, TrendingUp } from 'lucide-react'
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
import type { ReplayResponse } from '../types/api'
import { RiskCard } from '../components/RiskCard'
import { StatusBadge } from '../components/StatusBadge'

interface OverviewPageProps {
  replay: ReplayResponse | null
  windowIdx: number
  onSeek: (idx: number) => void
  onNavigate: (tab: 'overview' | 'sensors' | 'detection' | 'performance') => void
}

export function OverviewPage({ replay, windowIdx, onSeek, onNavigate }: OverviewPageProps) {
  if (!replay || replay.windows.length === 0) {
    return (
      <div className="p-10 text-center text-slate-400">
        Select an oil well and recording above to start replaying real 3W sensor data.
      </div>
    )
  }

  const safeIdx = Math.min(windowIdx, replay.windows.length - 1)
  const cur = replay.windows[safeIdx]
  if (!cur) return null
  const snap = replay.sensor_series[safeIdx] || {}

  // BUG-08 FIX: Prefer P-TPT, T-TPT, QGL if installed on this well, and fall back to
  // active installed sensors so the 3 sensor cards show genuine live readings instead of "Not Installed".
  const installedSensors = replay.selected_sensors.filter((s) =>
    replay.sensor_series.some((pt) => pt[s] !== null && pt[s] !== undefined)
  )
  const preferredActive = replay.overview_key_sensors.filter((s) => installedSensors.includes(s))
  const fallbackActive = installedSensors.filter((s) => !preferredActive.includes(s))
  const keySensors = [...preferredActive, ...fallbackActive].slice(0, 3)

  // Simple abnormal probability over time up to current replay step
  const probTrend = replay.windows.slice(0, safeIdx + 1).map((w) => ({
    step: w.window_idx + 1,
    time: w.timestamp.slice(11, 19),
    abnormalPct: Number((w.abnormal_probability * 100).toFixed(1)),
  }))

  const visibleAlerts = replay.alerts.filter((a) => a.window_idx <= safeIdx).slice(-6).reverse()

  return (
    <div className="space-y-5">
      {/* Row 1: 4 Clear Summary Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
        {/* Card 1: Selected Oil Well & Current Operating Status */}
        <div className="bg-[#111827] border border-[#24324a] rounded-xl p-4 flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Selected Oil Well
            </span>
            <Cpu className="w-4 h-4 text-sky-400" />
          </div>
          <div className="my-2">
            <div className="text-2xl font-bold font-mono text-white">{replay.well_id}</div>
            <div className="text-xs text-slate-400 mt-1">
              Dataset Group:{' '}
              <span className="text-sky-300 font-medium">
                {replay.split === 'test' ? 'Unseen Test Well' : 'Training Well'}
              </span>
            </div>
          </div>
          <div className="flex items-center justify-between border-t border-slate-800 pt-2.5 text-xs">
            <span className="text-slate-400">Operating Status</span>
            <StatusBadge status={cur.warning_status} />
          </div>
        </div>

        {/* Card 2: Predicted Event & Confidence */}
        <div className="bg-[#111827] border border-[#24324a] rounded-xl p-4 flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Predicted Event
            </span>
            <span className="text-[11px] font-mono text-slate-400">XGBoost</span>
          </div>
          <div className="my-2">
            <div className="text-lg font-bold text-white leading-snug">{cur.predicted_event}</div>
            <div className="text-xs text-slate-400 mt-1">
              Actual Dataset Label: <span className="text-slate-200">{cur.actual_event}</span>
            </div>
          </div>
          <div className="flex items-center justify-between border-t border-slate-800 pt-2.5 text-xs">
            <span className="text-slate-400">Prediction Confidence</span>
            <span className="text-base font-mono font-bold text-sky-300">
              {(cur.confidence * 100).toFixed(1)}%
            </span>
          </div>
        </div>

        {/* Card 3: Early-Warning Status & Abnormal Probability */}
        <div className="bg-[#111827] border border-[#24324a] rounded-xl p-4 flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Early-Warning Status
            </span>
            <StatusBadge status={cur.warning_status} />
          </div>
          <div className="my-2">
            <div className="text-xs text-slate-400">Abnormal Event Probability</div>
            <div className="text-2xl font-mono font-bold text-amber-300 mt-0.5">
              {(cur.abnormal_probability * 100).toFixed(1)}%
            </div>
            <div className="text-xs text-slate-400 mt-1">
              Continued for{' '}
              <span className="font-mono text-white">{cur.consecutive_abnormal_windows}</span> consecutive window(s)
            </div>
          </div>
          <div className="border-t border-slate-800 pt-2.5 flex justify-between items-center text-xs">
            <span className="text-slate-400">NORMAL → WARNING → CRITICAL</span>
            <button
              onClick={() => onNavigate('detection')}
              className="text-sky-400 hover:underline font-medium"
            >
              Explain →
            </button>
          </div>
        </div>

        {/* Card 4: Risk Score (0-100) */}
        <RiskCard
          score={cur.risk_score}
          category={cur.risk_category}
          disclaimer={cur.risk_disclaimer}
        />
      </div>

      {/* Row 2: Three Important Sensor Readings */}
      <div className="bg-[#111827] border border-[#24324a] rounded-xl p-4">
        <div className="flex items-center justify-between mb-3">
          <h2 className="text-sm font-semibold text-white flex items-center gap-2">
            <Gauge className="w-4 h-4 text-teal-400" />
            Three Important Sensor Readings (Live Actual 3W Data)
          </h2>
          <button
            onClick={() => onNavigate('sensors')}
            className="text-xs text-sky-400 hover:underline font-medium"
          >
            View All Sensor Trends →
          </button>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {keySensors.map((s) => {
            const meta = replay.sensor_meta[s] || { label: s, group: 'Sensor', unit: '' }
            const val = snap[s]
            return (
              <div key={s} className="bg-[#0b1120] border border-[#1e293b] rounded-xl p-4">
                <div className="flex items-center justify-between text-xs text-slate-400">
                  <span>{meta.label}</span>
                  <span className="px-2 py-0.5 rounded bg-slate-800 text-sky-300 font-mono text-[11px]">
                    {meta.group}
                  </span>
                </div>
                <div className="text-2xl font-mono font-bold text-white mt-2">
                  {val !== null && val !== undefined
                    ? Number(val).toLocaleString(undefined, { maximumFractionDigits: 2 })
                    : 'Not Installed'}
                </div>
                <div className="text-[11px] font-mono text-slate-500 mt-1">
                  Sensor: {s} {meta.unit ? `(${meta.unit})` : ''}
                </div>
              </div>
            )
          })}
        </div>
      </div>

      {/* Row 3: Simple Probability Over Time Graph + Recent Alerts */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
        <div className="xl:col-span-2 bg-[#111827] border border-[#24324a] rounded-xl p-4">
          <div className="flex items-center justify-between mb-2">
            <div>
              <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                <TrendingUp className="w-4 h-4 text-sky-400" />
                Abnormal Behaviour Probability Over Time (%)
              </h3>
              <p className="text-xs text-slate-400">
                Warning starts at 45% · Critical starts at 65% for 3 consecutive windows
              </p>
            </div>
          </div>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={probTrend} margin={{ top: 10, right: 12, left: -10, bottom: 0 }}>
                <defs>
                  <linearGradient id="ovAbn" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#f59e0b" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#f59e0b" stopOpacity={0.03} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="time" stroke="#64748b" tick={{ fontSize: 10 }} minTickGap={25} />
                <YAxis domain={[0, 100]} stroke="#64748b" tick={{ fontSize: 10 }} />
                <Tooltip
                  formatter={(v: number) => [`${v}%`, 'Abnormal Probability']}
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }}
                />
                <ReferenceLine y={45} stroke="#f59e0b" strokeDasharray="4 4" />
                <ReferenceLine y={65} stroke="#f43f5e" strokeDasharray="4 4" />
                <Area
                  type="monotone"
                  dataKey="abnormalPct"
                  stroke="#f59e0b"
                  fill="url(#ovAbn)"
                  strokeWidth={2}
                  isAnimationActive={false}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Recent Alerts */}
        <div className="bg-[#111827] border border-[#24324a] rounded-xl p-4 flex flex-col">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              <ShieldAlert className="w-4 h-4 text-amber-400" />
              Recent Alerts
            </h3>
            <span className="text-xs text-slate-400 font-mono">{visibleAlerts.length} shown</span>
          </div>

          {visibleAlerts.length === 0 ? (
            <div className="flex-1 flex items-center justify-center text-xs text-slate-400 bg-[#0b1120] border border-[#1e293b] rounded-lg p-6 text-center">
              No WARNING or CRITICAL alerts triggered up to Step {windowIdx + 1}.
            </div>
          ) : (
            <div className="space-y-2 overflow-y-auto max-h-60 pr-1">
              {visibleAlerts.map((a, idx) => (
                <button
                  key={`${a.window_idx}-${idx}`}
                  onClick={() => onSeek(a.window_idx)}
                  className="w-full text-left bg-[#0b1120] hover:bg-[#162033] border border-[#1e293b] rounded-lg px-3 py-2.5 flex items-center justify-between transition"
                >
                  <div className="flex items-center gap-2 min-w-0">
                    <AlertTriangle
                      className={`w-4 h-4 shrink-0 ${
                        a.status === 'CRITICAL' ? 'text-rose-400' : 'text-amber-400'
                      }`}
                    />
                    <div className="min-w-0">
                      <div className="text-xs font-semibold text-white truncate">
                        {a.predicted_event}
                      </div>
                      <div className="text-[11px] font-mono text-slate-400">
                        {a.timestamp.slice(11, 19)} · Risk {a.risk_score.toFixed(0)}/100
                      </div>
                    </div>
                  </div>
                  <StatusBadge status={a.status} />
                </button>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
