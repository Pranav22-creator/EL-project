import React, { useMemo, useState } from 'react'
import { Activity } from 'lucide-react'
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { ReplayResponse } from '../types/api'

const GROUP_COLORS: Record<string, string> = {
  Pressure: '#38bdf8',
  Temperature: '#fb923c',
  Flow: '#34d399',
  Valve: '#a78bfa',
}

interface SensorMonitoringPageProps {
  replay: ReplayResponse | null
  windowIdx: number
}

export function SensorMonitoringPage({ replay, windowIdx }: SensorMonitoringPageProps) {
  const [chosen, setChosen] = useState<string[]>([])

  // Determine which sensors actually have data on the selected well/recording (BUG-09 fix)
  const installedSet = useMemo(() => {
    const set = new Set<string>()
    if (!replay) return set
    for (const s of replay.selected_sensors) {
      if (replay.sensor_series.some((pt) => pt[s] !== null && pt[s] !== undefined)) {
        set.add(s)
      }
    }
    return set
  }, [replay])

  const activeSensors = useMemo(() => {
    if (!replay) return []
    if (chosen.length > 0) {
      return chosen.filter((s) => replay.selected_sensors.includes(s))
    }
    // Default to up to 4 actually installed sensors preferring Pressure, Temperature, and Flow
    const preferred = ['P-TPT', 'P-PDG', 'T-TPT', 'QGL'].filter((s) => installedSet.has(s))
    const fallback = replay.selected_sensors.filter((s) => installedSet.has(s) && !preferred.includes(s))
    const combined = [...preferred, ...fallback].slice(0, 4)
    return combined.length > 0 ? combined : replay.selected_sensors.slice(0, 4)
  }, [replay, chosen, installedSet])

  if (!replay || replay.sensor_series.length === 0) {
    return <div className="p-10 text-center text-slate-400">Select a well above to monitor sensors.</div>
  }

  const safeIdx = Math.min(windowIdx, replay.sensor_series.length - 1)

  const toggleSensor = (s: string) => {
    if (activeSensors.includes(s)) {
      if (activeSensors.length > 1) setChosen(activeSensors.filter((x) => x !== s))
    } else {
      setChosen([...activeSensors, s])
    }
  }

  const groups = ['Pressure', 'Temperature', 'Flow', 'Valve']
  const chartData = replay.sensor_series.map((pt) => ({
    ...pt,
    time: String(pt.timestamp ?? '').slice(11, 19),
  }))
  const curSnap = replay.sensor_series[safeIdx] || {}

  const formatTick = (idx: number) => {
    const pt = chartData[idx]
    return pt ? String(pt.time) : String(idx)
  }

  return (
    <div className="space-y-5">
      {/* Header & Sensor Selector */}
      <div className="bg-[#111827] border border-[#24324a] rounded-xl p-5 space-y-4">
        <div>
          <h2 className="text-base font-semibold text-white flex items-center gap-2">
            <Activity className="w-4 h-4 text-sky-400" />
            Actual Sensor Readings &amp; Trends — {replay.well_id}
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Select Pressure, Temperature, Flow, or Valve sensors to view real unmodified 3W measurements over time.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-3">
          {groups.map((grp) => {
            const sensorsInGroup = replay.selected_sensors.filter(
              (s) => (replay.sensor_meta[s]?.group || 'Other') === grp
            )
            if (sensorsInGroup.length === 0) return null
            return (
              <div key={grp} className="bg-[#0b1120] border border-[#1e293b] rounded-lg p-3">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 mb-2">
                  {grp} Sensors
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {sensorsInGroup.map((s) => {
                    const isOn = activeSensors.includes(s)
                    const hasData = installedSet.has(s)
                    const color = GROUP_COLORS[grp] || '#38bdf8'
                    return (
                      <button
                        key={s}
                        onClick={() => toggleSensor(s)}
                        className={`px-2.5 py-1 rounded text-xs font-mono border transition flex items-center gap-1.5 ${
                          isOn
                            ? 'bg-[#162033] text-white border-sky-400/60'
                            : hasData
                            ? 'bg-[#111827] text-slate-400 border-[#24324a] hover:text-slate-200'
                            : 'bg-[#111827] text-slate-600 border-[#1e293b] opacity-70'
                        }`}
                        title={`${replay.sensor_meta[s]?.label || s}${hasData ? '' : ' (Not installed on this well)'}`}
                      >
                        <span
                          className="w-2 h-2 rounded-full"
                          style={{ backgroundColor: isOn ? color : '#475569' }}
                        />
                        {s}
                        {!hasData && <span className="text-[9px] text-slate-500">N/A</span>}
                      </button>
                    )
                  })}
                </div>
              </div>
            )
          })}
        </div>
      </div>

      {/* Time-Series Sensor Graphs */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {activeSensors.map((sensor) => {
          const meta = replay.sensor_meta[sensor] || { label: sensor, group: 'Sensor', unit: '' }
          const color = GROUP_COLORS[meta.group] || '#38bdf8'
          const latestVal = curSnap[sensor]
          return (
            <div key={sensor} className="bg-[#111827] border border-[#24324a] rounded-xl p-4">
              <div className="flex items-start justify-between gap-2 mb-3">
                <div>
                  <div className="text-sm font-semibold text-white">
                    {meta.label}{' '}
                    <span className="font-mono text-xs text-sky-400">({sensor})</span>
                  </div>
                  <div className="text-[11px] text-slate-400">{meta.group} Trend</div>
                </div>
                <div className="text-right">
                  <div className="text-xs text-slate-400">Current Reading</div>
                  <div className="font-mono text-sm font-bold text-white">
                    {latestVal !== null && latestVal !== undefined
                      ? `${Number(latestVal).toLocaleString(undefined, { maximumFractionDigits: 2 })} ${meta.unit}`
                      : 'Not Installed'}
                  </div>
                </div>
              </div>

              <div className="h-52">
                {!installedSet.has(sensor) ? (
                  <div className="h-full flex items-center justify-center bg-[#0b1120] border border-[#1e293b] rounded-lg text-xs text-slate-400 text-center px-4">
                    {meta.label} ({sensor}) is not installed or has no measurements in this recording for {replay.well_id}.
                  </div>
                ) : (
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={chartData} margin={{ top: 5, right: 12, left: 4, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis
                        dataKey="window_idx"
                        stroke="#64748b"
                        tick={{ fontSize: 10 }}
                        tickFormatter={formatTick}
                      />
                      <YAxis stroke="#64748b" tick={{ fontSize: 10 }} domain={['auto', 'auto']} width={62} />
                      <Tooltip
                        labelFormatter={(idx) => `Time: ${formatTick(Number(idx))} (Step ${Number(idx) + 1})`}
                        contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }}
                      />
                      <ReferenceLine x={safeIdx} stroke="#f43f5e" strokeWidth={2} />
                      <Line
                        type="monotone"
                        dataKey={sensor}
                        name={`${meta.label} (${meta.unit})`}
                        stroke={color}
                        dot={false}
                        strokeWidth={2}
                        connectNulls={false}
                        isAnimationActive={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                )}
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}
