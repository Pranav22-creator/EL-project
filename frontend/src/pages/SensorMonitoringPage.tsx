import React, { useMemo, useState } from 'react'
import { Activity } from 'lucide-react'
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { ReplayResponse } from '../types/api'
import { StatusBadge } from '../components/StatusBadge'

const SENSOR_COLORS = [
  '#38bdf8',
  '#34d399',
  '#fbbf24',
  '#f472b6',
  '#a78bfa',
  '#fb923c',
  '#2dd4bf',
  '#f87171',
]

interface SensorMonitoringPageProps {
  replay: ReplayResponse | null
  windowIdx: number
}

export function SensorMonitoringPage({ replay, windowIdx }: SensorMonitoringPageProps) {
  const [selectedSensors, setSelectedSensors] = useState<string[]>([])
  const [rangeMode, setRangeMode] = useState<'all' | 'recent60' | 'causal'>('all')

  const activeSensors = useMemo(() => {
    if (!replay) return []
    if (selectedSensors.length > 0) {
      return selectedSensors.filter((s) => replay.selected_sensors.includes(s))
    }
    return replay.selected_sensors.slice(0, 4)
  }, [replay, selectedSensors])

  if (!replay) {
    return <div className="p-8 text-slate-400">Load a recording to inspect real sensor time series.</div>
  }

  const toggleSensor = (s: string) => {
    const cur = activeSensors
    if (cur.includes(s)) {
      if (cur.length > 1) setSelectedSensors(cur.filter((x) => x !== s))
    } else {
      setSelectedSensors([...cur, s])
    }
  }

  let dataSlice = replay.sensor_series
  if (rangeMode === 'causal') {
    dataSlice = replay.sensor_series.slice(0, windowIdx + 1)
  } else if (rangeMode === 'recent60') {
    const start = Math.max(0, windowIdx - 60)
    dataSlice = replay.sensor_series.slice(start, windowIdx + 1)
  }

  const chartData: Record<string, string | number | null>[] = dataSlice.map((pt) => ({
    ...pt,
    timeLabel: String(pt.timestamp ?? '').slice(11, 19),
    abnProbPct: Number(((Number(pt.abnormal_probability) || 0) * 100).toFixed(1)),
  }))

  // Identify contiguous abnormal warning spans for highlighting
  const abnormalSpans: { x1: number; x2: number }[] = []
  let spanStart: number | null = null
  for (const pt of chartData) {
    const isWarn =
      pt.warning_status === 'EARLY WARNING' ||
      pt.warning_status === 'HIGH RISK' ||
      pt.warning_status === 'CRITICAL'
    const wIdx = Number(pt.window_idx)
    if (isWarn && spanStart === null) spanStart = wIdx
    if (!isWarn && spanStart !== null) {
      abnormalSpans.push({ x1: spanStart, x2: wIdx })
      spanStart = null
    }
  }
  if (spanStart !== null && chartData.length > 0) {
    abnormalSpans.push({ x1: spanStart, x2: Number(chartData[chartData.length - 1].window_idx) })
  }

  const curWin = replay.windows[windowIdx]

  return (
    <div className="space-y-5">
      {/* Controls Bar */}
      <div className="bg-[#111827] border border-[#24324a] rounded-xl p-4 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-white flex items-center gap-2">
            <Activity className="w-4 h-4 text-sky-400" />
            Real 3W Sensor Monitoring — {replay.well_id}
          </h2>
          <p className="text-xs text-slate-400">
            Synchronized raw sensor signals with XGBoost abnormal-event probability, risk score, and warning highlights
          </p>
        </div>

        <div className="flex items-center gap-2">
          <span className="text-xs text-slate-400">Time Range:</span>
          {(
            [
              ['all', 'Full Recording'],
              ['causal', 'Up to Current Replay'],
              ['recent60', 'Last 60 Windows'],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              onClick={() => setRangeMode(id)}
              className={`px-2.5 py-1 rounded-lg text-xs font-medium transition ${
                rangeMode === id
                  ? 'bg-sky-500 text-slate-950 font-semibold'
                  : 'bg-[#0b1120] text-slate-300 border border-[#24324a] hover:border-slate-500'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* Sensor Toggles */}
      <div className="bg-[#111827] border border-[#24324a] rounded-xl p-4">
        <div className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2.5">
          Select Active Sensors to Plot ({activeSensors.length}/{replay.selected_sensors.length})
        </div>
        <div className="flex flex-wrap gap-2">
          {replay.selected_sensors.map((sensor, idx) => {
            const active = activeSensors.includes(sensor)
            const color = SENSOR_COLORS[idx % SENSOR_COLORS.length]
            return (
              <button
                key={sensor}
                onClick={() => toggleSensor(sensor)}
                className={`px-3 py-1.5 rounded-lg text-xs font-mono border transition flex items-center gap-2 ${
                  active
                    ? 'bg-[#162033] text-white border-sky-400/60'
                    : 'bg-[#0b1120] text-slate-400 border-[#24324a] hover:text-slate-200'
                }`}
              >
                <span
                  className="w-2.5 h-2.5 rounded-full"
                  style={{ backgroundColor: active ? color : '#475569' }}
                />
                {sensor}
              </button>
            )
          })}
        </div>
      </div>

      {/* Synchronized Prediction & Risk Strip */}
      <div className="bg-[#111827] border border-[#24324a] rounded-xl p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h3 className="text-sm font-semibold text-white">
            Synchronized Prediction State, Abnormal Probability &amp; Risk Score
          </h3>
          <div className="flex items-center gap-3 text-xs">
            <span className="text-slate-300">
              Current: <strong className="text-white">{curWin.predicted_event}</strong>
            </span>
            <span className="font-mono text-amber-300">
              P(Abn) {(curWin.abnormal_probability * 100).toFixed(1)}%
            </span>
            <span className="font-mono text-rose-300">Risk {curWin.risk_score.toFixed(1)}/100</span>
            <StatusBadge status={curWin.warning_status} />
          </div>
        </div>
        <div className="h-44">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData} margin={{ top: 5, right: 16, left: -12, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="window_idx" stroke="#64748b" tick={{ fontSize: 10 }} />
              <YAxis domain={[0, 100]} stroke="#64748b" tick={{ fontSize: 10 }} />
              <Tooltip
                contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }}
              />
              {abnormalSpans.map((sp, i) => (
                <ReferenceArea key={i} x1={sp.x1} x2={sp.x2} fill="#f43f5e" fillOpacity={0.14} />
              ))}
              <ReferenceLine x={windowIdx} stroke="#38bdf8" strokeWidth={2} />
              <Line
                type="monotone"
                dataKey="abnProbPct"
                name="Abnormal Prob (%)"
                stroke="#f59e0b"
                dot={false}
                strokeWidth={2}
                isAnimationActive={false}
              />
              <Line
                type="monotone"
                dataKey="risk_score"
                name="Risk Score (0-100)"
                stroke="#f43f5e"
                dot={false}
                strokeWidth={2}
                isAnimationActive={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Individual Real Sensor Panels */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {activeSensors.map((sensor, idx) => {
          const color = SENSOR_COLORS[replay.selected_sensors.indexOf(sensor) % SENSOR_COLORS.length]
          const curVal = replay.sensor_series[windowIdx]?.[sensor]
          return (
            <div key={sensor} className="bg-[#111827] border border-[#24324a] rounded-xl p-4">
              <div className="flex items-center justify-between mb-2">
                <div className="flex items-center gap-2">
                  <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: color }} />
                  <span className="font-mono text-sm font-semibold text-white">{sensor}</span>
                </div>
                <span className="font-mono text-xs text-slate-300">
                  Latest:{' '}
                  {curVal !== null && curVal !== undefined
                    ? Number(curVal).toLocaleString(undefined, { maximumFractionDigits: 3 })
                    : 'N/A'}
                </span>
              </div>
              <div className="h-48">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={chartData} margin={{ top: 5, right: 12, left: 0, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="window_idx" stroke="#64748b" tick={{ fontSize: 10 }} />
                    <YAxis
                      stroke="#64748b"
                      tick={{ fontSize: 10 }}
                      domain={['auto', 'auto']}
                      width={55}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0f172a',
                        borderColor: '#334155',
                        fontSize: '12px',
                      }}
                    />
                    {abnormalSpans.map((sp, i) => (
                      <ReferenceArea key={i} x1={sp.x1} x2={sp.x2} fill="#f43f5e" fillOpacity={0.14} />
                    ))}
                    <ReferenceLine x={windowIdx} stroke="#38bdf8" strokeWidth={1.8} />
                    <Line
                      type="monotone"
                      dataKey={sensor}
                      name={sensor}
                      stroke={color}
                      dot={false}
                      strokeWidth={2}
                      connectNulls={false}
                      isAnimationActive={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}
