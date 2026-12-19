import { useMemo, useState } from 'react'
import { Activity } from 'lucide-react'
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { ReplayResponse } from '../types/api'
import {
  AnimatedContent,
  CountUp,
  GlareHover,
  Magnet,
  SplitText,
  SpotlightCard,
} from '../components/reactbits'

type StreamMode = 'live' | 'elapsed' | 'full'

const GROUP_COLORS: Record<string, string> = {
  Pressure: '#f59e0b',
  Temperature: '#f43f5e',
  Flow: '#10b981',
  Valve: '#a855f7',
}

const STREAM_MODES: { id: StreamMode; label: string }[] = [
  { id: 'live', label: 'Live 60' },
  { id: 'elapsed', label: 'Elapsed' },
  { id: 'full', label: 'Full' },
]

function formatCompactAxis(v: number): string {
  const abs = Math.abs(v)
  if (abs >= 1e6) return `${(v / 1e6).toFixed(2)}M`
  if (abs >= 1e4) return `${(v / 1e3).toFixed(1)}k`
  if (abs >= 100) return v.toFixed(0)
  if (abs >= 1) return v.toFixed(2)
  return v.toFixed(3)
}

function formatDelta(delta: number): string {
  const abs = Math.abs(delta)
  const sign = delta > 0 ? '+' : '-'
  if (abs >= 1e6) return `${sign}${(abs / 1e6).toFixed(2)}M`
  if (abs >= 1e3) return `${sign}${(abs / 1e3).toFixed(1)}k`
  if (abs >= 1) return `${sign}${abs.toFixed(2)}`
  return `${sign}${abs.toFixed(3)}`
}

interface SensorMonitoringPageProps {
  replay: ReplayResponse | null
  windowIdx: number
  isPlaying?: boolean
}

export function SensorMonitoringPage({
  replay,
  windowIdx,
  isPlaying = false,
}: SensorMonitoringPageProps) {
  const [chosen, setChosen] = useState<string[]>([])
  const [streamMode, setStreamMode] = useState<StreamMode>('live')

  // BUG-09 FIX: Track installed sensors so unavailable ones show N/A badges & friendly note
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
    const preferred = ['P-TPT', 'P-PDG', 'T-TPT', 'QGL'].filter((s) => installedSet.has(s))
    const fallback = replay.selected_sensors.filter(
      (s) => installedSet.has(s) && !preferred.includes(s)
    )
    const combined = [...preferred, ...fallback].slice(0, 4)
    return combined.length > 0 ? combined : replay.selected_sensors.slice(0, 4)
  }, [replay, chosen, installedSet])

  const fullChartData = useMemo(() => {
    if (!replay) return []
    return replay.sensor_series.map((pt, i) => ({
      ...pt,
      window_idx: typeof pt.window_idx === 'number' ? pt.window_idx : i,
      time: String(pt.timestamp ?? '').slice(11, 19),
    }))
  }, [replay])

  if (!replay || fullChartData.length === 0) {
    return (
      <SpotlightCard className="p-10 text-center text-zinc-400">
        Select an oil well above to inspect real sensor measurements and trends.
      </SpotlightCard>
    )
  }

  const safeIdx = Math.min(windowIdx, fullChartData.length - 1)
  const visibleData =
    streamMode === 'live'
      ? fullChartData.slice(Math.max(0, safeIdx - 59), safeIdx + 1)
      : streamMode === 'elapsed'
      ? fullChartData.slice(0, safeIdx + 1)
      : fullChartData

  const toggleSensor = (s: string) => {
    if (activeSensors.includes(s)) {
      if (activeSensors.length > 1) setChosen(activeSensors.filter((x) => x !== s))
    } else {
      setChosen([...activeSensors, s])
    }
  }

  const groups = ['Pressure', 'Temperature', 'Flow', 'Valve']
  const curSnap = fullChartData[safeIdx] || {}
  const prevSnap = safeIdx > 0 ? fullChartData[safeIdx - 1] || {} : {}

  const formatTick = (idx: number) => {
    const pt = fullChartData[idx]
    return pt ? String(pt.time) : String(idx)
  }

  return (
    <div className="space-y-5">
      <AnimatedContent>
        <SpotlightCard className="p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-base font-semibold text-white flex items-center gap-2">
                <Activity className="w-4 h-4 theme-accent-text" />
                <SplitText text={`Real-Time Sensor Telemetry — ${replay.well_id}`} delay={18} />
              </h2>
              <p className="text-xs text-zinc-400 mt-0.5">
                Live streaming view of unmodified 3W measurements · Toggle sensors or switch stream
                window below.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <span
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-mono font-semibold ${
                  isPlaying
                    ? 'border-emerald-400/40 bg-emerald-500/15 text-emerald-300'
                    : 'border-amber-400/35 bg-amber-500/10 text-amber-300'
                }`}
              >
                <span className="relative flex h-2 w-2">
                  {isPlaying && (
                    <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-75" />
                  )}
                  <span
                    className={`relative inline-flex h-2 w-2 rounded-full ${
                      isPlaying ? 'bg-emerald-400' : 'bg-amber-400'
                    }`}
                  />
                </span>
                {isPlaying ? 'LIVE STREAM' : 'PAUSED'}
              </span>

              <div className="flex items-center rounded-xl border border-white/10 bg-black/45 p-0.5">
                {STREAM_MODES.map((m) => {
                  const active = streamMode === m.id
                  return (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => setStreamMode(m.id)}
                      className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold transition ${
                        active
                          ? 'theme-accent-pill text-white'
                          : 'text-zinc-400 hover:text-white'
                      }`}
                    >
                      {m.label}
                    </button>
                  )
                })}
              </div>

              <span className="rounded-full theme-accent-pill px-3 py-1 text-[11px] font-mono">
                {activeSensors.length} plotted · {installedSet.size}/{replay.selected_sensors.length}{' '}
                installed
              </span>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-3">
            {groups.map((grp) => {
              const sensorsInGroup = replay.selected_sensors.filter(
                (s) => (replay.sensor_meta[s]?.group || 'Other') === grp
              )
              if (sensorsInGroup.length === 0) return null
              return (
                <div key={grp} className="telemetry-grid-card rounded-xl p-3">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-zinc-400 mb-2">
                    {grp} Sensors
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {sensorsInGroup.map((s) => {
                      const isOn = activeSensors.includes(s)
                      const hasData = installedSet.has(s)
                      const color = GROUP_COLORS[grp] || '#f59e0b'
                      return (
                        <Magnet key={s} padding={8} magnetStrength={7}>
                          <button
                            type="button"
                            onClick={() => toggleSensor(s)}
                            className={`px-2.5 py-1 rounded-lg text-xs font-mono border transition flex items-center gap-1.5 ${
                              isOn
                                ? 'bg-white/10 text-white border-white/35'
                                : hasData
                                ? 'bg-black/40 text-zinc-400 border-white/10 hover:text-white hover:border-white/25'
                                : 'bg-black/25 text-zinc-600 border-white/5 opacity-70'
                            }`}
                            title={`${replay.sensor_meta[s]?.label || s}${
                              hasData ? '' : ' (Not installed on this well)'
                            }`}
                          >
                            <span
                              className="w-2 h-2 rounded-full"
                              style={{ backgroundColor: isOn ? color : '#52525b' }}
                            />
                            {s}
                            {!hasData && <span className="text-[9px] text-zinc-500">N/A</span>}
                          </button>
                        </Magnet>
                      )
                    })}
                  </div>
                </div>
              )
            })}
          </div>
        </SpotlightCard>
      </AnimatedContent>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {activeSensors.map((sensor, idx) => {
          const meta = replay.sensor_meta[sensor] || { label: sensor, group: 'Sensor', unit: '' }
          const color = GROUP_COLORS[meta.group] || '#f59e0b'
          const latestVal = (curSnap as Record<string, unknown>)[sensor]
          const prevVal = (prevSnap as Record<string, unknown>)[sensor]
          const numVal =
            latestVal !== null && latestVal !== undefined ? Number(latestVal) : null
          const prevNum = prevVal !== null && prevVal !== undefined ? Number(prevVal) : null
          const delta = numVal !== null && prevNum !== null ? numVal - prevNum : null
          const gradId = `sensorGrad_${sensor.replace(/[^a-zA-Z0-9]/g, '_')}`

          return (
            <AnimatedContent key={sensor} delay={Math.min(idx * 0.05, 0.25)}>
              <GlareHover glareOpacity={0.12} className="rounded-2xl h-full">
                <SpotlightCard spotlightColor={`${color}2c`} className="p-4 h-full">
                  <div className="flex items-start justify-between gap-2 mb-3">
                    <div>
                      <div className="text-sm font-semibold text-white flex items-center gap-2">
                        <span>
                          {meta.label}{' '}
                          <span className="font-mono text-xs" style={{ color }}>
                            ({sensor})
                          </span>
                        </span>
                      </div>
                      <div className="text-[11px] text-zinc-400 flex items-center gap-2">
                        <span>{meta.group} Trend</span>
                        <span className="font-mono text-[10px] text-zinc-500">
                          {streamMode === 'live'
                            ? `· Window ${visibleData.length} pts`
                            : streamMode === 'elapsed'
                            ? `· Step ${safeIdx + 1}/${fullChartData.length}`
                            : '· Full Timeline'}
                        </span>
                      </div>
                    </div>
                    <div className="text-right">
                      <div className="text-[10px] uppercase tracking-wider text-zinc-500">
                        Current Reading
                      </div>
                      <div className="font-mono text-sm font-bold text-white">
                        {numVal !== null ? (
                          <>
                            <CountUp to={numVal} decimals={2} duration={0.22} />{' '}
                            <span className="text-xs font-normal text-zinc-400">{meta.unit}</span>
                          </>
                        ) : (
                          <span className="text-zinc-500">Not Installed</span>
                        )}
                      </div>
                      {delta !== null && Math.abs(delta) > 1e-6 && (
                        <div
                          className={`font-mono text-[10px] font-semibold ${
                            delta > 0 ? 'text-amber-300' : 'text-emerald-300'
                          }`}
                        >
                          {delta > 0 ? '▲' : '▼'} {formatDelta(delta)} {meta.unit}
                        </div>
                      )}
                    </div>
                  </div>

                  <div className="h-52">
                    {!installedSet.has(sensor) ? (
                      <div className="h-full flex items-center justify-center telemetry-grid-card rounded-xl text-xs text-zinc-400 text-center px-4">
                        {meta.label} ({sensor}) is not installed or has no measurements in this
                        recording for {replay.well_id}.
                      </div>
                    ) : (
                      <ResponsiveContainer width="100%" height="100%">
                        <AreaChart
                          data={visibleData}
                          margin={{ top: 8, right: 14, left: 4, bottom: 0 }}
                        >
                          <defs>
                            <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
                              <stop offset="5%" stopColor={color} stopOpacity={0.32} />
                              <stop offset="95%" stopColor={color} stopOpacity={0.01} />
                            </linearGradient>
                          </defs>
                          <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                          <XAxis
                            dataKey="window_idx"
                            stroke="#71717a"
                            tick={{ fontSize: 10 }}
                            tickFormatter={formatTick}
                            minTickGap={28}
                          />
                          <YAxis
                            stroke="#71717a"
                            tick={{ fontSize: 10 }}
                            tickFormatter={formatCompactAxis}
                            domain={['auto', 'auto']}
                            width={58}
                          />
                          <Tooltip
                            labelFormatter={(i) =>
                              `Time: ${formatTick(Number(i))} (Step ${Number(i) + 1})`
                            }
                            formatter={(v: number) => [
                              `${Number(v).toLocaleString(undefined, {
                                maximumFractionDigits: 3,
                              })} ${meta.unit}`,
                              meta.label,
                            ]}
                            contentStyle={{
                              backgroundColor: 'rgba(12, 10, 9, 0.95)',
                              borderColor: `${color}80`,
                              borderRadius: '10px',
                              fontSize: '12px',
                            }}
                          />
                          {streamMode === 'full' && (
                            <ReferenceLine x={safeIdx} stroke="#f43f5e" strokeWidth={2} />
                          )}
                          <Area
                            type="monotone"
                            dataKey={sensor}
                            name={`${meta.label} (${meta.unit})`}
                            stroke={color}
                            fill={`url(#${gradId})`}
                            dot={false}
                            strokeWidth={2.4}
                            connectNulls={false}
                            isAnimationActive={false}
                          />
                          {numVal !== null && Number.isFinite(numVal) && (
                            <ReferenceDot
                              x={safeIdx}
                              y={numVal}
                              r={8}
                              fill={color}
                              fillOpacity={0.28}
                              stroke="none"
                              isFront
                            />
                          )}
                          {numVal !== null && Number.isFinite(numVal) && (
                            <ReferenceDot
                              x={safeIdx}
                              y={numVal}
                              r={4}
                              fill={color}
                              stroke="#ffffff"
                              strokeWidth={1.6}
                              isFront
                            />
                          )}
                        </AreaChart>
                      </ResponsiveContainer>
                    )}
                  </div>
                </SpotlightCard>
              </GlareHover>
            </AnimatedContent>
          )
        })}
      </div>
    </div>
  )
}
