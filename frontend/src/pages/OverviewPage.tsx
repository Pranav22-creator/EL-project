import { useState } from 'react'
import { AlertTriangle, ArrowRight, Cpu, Gauge, ShieldAlert, TrendingUp } from 'lucide-react'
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
import { RiskCard } from '../components/RiskCard'
import { StatusBadge } from '../components/StatusBadge'
import {
  AnimatedContent,
  AnimatedList,
  BlurText,
  CountUp,
  DecryptedText,
  GlareHover,
  Magnet,
  SplitText,
  SpotlightCard,
  TiltedCard,
} from '../components/reactbits'

interface OverviewPageProps {
  replay: ReplayResponse | null
  windowIdx: number
  isPlaying?: boolean
  onSeek: (idx: number) => void
  onNavigate: (tab: 'overview' | 'sensors' | 'detection' | 'performance') => void
  accentHex?: string
}

export function OverviewPage({
  replay,
  windowIdx,
  isPlaying = false,
  onSeek,
  onNavigate,
  accentHex = '#f59e0b',
}: OverviewPageProps) {
  const [trendMode, setTrendMode] = useState<'live' | 'elapsed'>('live')
  if (!replay || replay.windows.length === 0) {
    return (
      <SpotlightCard className="p-10 text-center">
        <div className="mx-auto max-w-lg space-y-3">
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl theme-accent-pill">
            <Cpu className="w-6 h-6" />
          </div>
          <h2 className="text-lg font-bold text-white">
            <SplitText text="Ready to Monitor Real Offshore Oil Wells" />
          </h2>
          <p className="text-xs text-zinc-400 leading-relaxed">
            Select an oil well and recording above to stream real Petrobras 3W sensor data with
            live XGBoost predictions and TreeSHAP explanations.
          </p>
          <div className="pt-2">
            <button
              type="button"
              onClick={() => onNavigate('performance')}
              className="theme-accent-pill inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-semibold transition hover:brightness-110"
            >
              Open Model Performance
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </SpotlightCard>
    )
  }

  const safeIdx = Math.min(windowIdx, replay.windows.length - 1)
  const cur = replay.windows[safeIdx]
  if (!cur) return null
  const snap = replay.sensor_series[safeIdx] || {}

  // BUG-08 FIX: Prefer installed key sensors and fall back seamlessly so cards show live readings
  const installedSensors = replay.selected_sensors.filter((s) =>
    replay.sensor_series.some((pt) => pt[s] !== null && pt[s] !== undefined)
  )
  const preferredActive = replay.overview_key_sensors.filter((s) => installedSensors.includes(s))
  const fallbackActive = installedSensors.filter((s) => !preferredActive.includes(s))
  const keySensors = [...preferredActive, ...fallbackActive].slice(0, 3)

  const startTrend = trendMode === 'live' ? Math.max(0, safeIdx - 59) : 0
  const probTrend = replay.windows.slice(startTrend, safeIdx + 1).map((w) => ({
    window_idx: w.window_idx,
    time: w.timestamp.slice(11, 19),
    abnormalPct: Number((w.abnormal_probability * 100).toFixed(1)),
  }))
  const lastProbPt = probTrend[probTrend.length - 1]
  const formatTrendTick = (idx: number) => {
    const pt = replay.windows[idx]
    return pt ? pt.timestamp.slice(11, 19) : String(idx)
  }

  const visibleAlerts = replay.alerts.filter((a) => a.window_idx <= safeIdx).slice(-12).reverse()

  const statusSpotlight =
    cur.warning_status === 'CRITICAL'
      ? 'rgba(244, 63, 94, 0.24)'
      : cur.warning_status === 'WARNING'
      ? 'rgba(245, 158, 11, 0.22)'
      : 'rgba(16, 185, 129, 0.2)'

  return (
    <div className="space-y-5">
      {/* Row 1: 4 Spotlight KPI Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
        <AnimatedContent delay={0.0}>
          <SpotlightCard className="p-4 h-full">
            <div className="flex flex-col justify-between h-full">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
                  Selected Oil Well
                </span>
                <Cpu className="w-4 h-4 theme-accent-text" />
              </div>
              <div className="my-3">
                <div className="text-2xl font-bold font-mono text-white tracking-tight">
                  <DecryptedText text={replay.well_id} speed={24} />
                </div>
                <div className="text-xs text-zinc-400 mt-1">
                  Dataset Group:{' '}
                  <span className="theme-accent-text font-medium">
                    {replay.split === 'test' ? 'Unseen Test Well' : 'Training Well'}
                  </span>
                </div>
              </div>
              <div className="flex items-center justify-between border-t border-white/10 pt-2.5 text-xs">
                <span className="text-zinc-400">Operating Status</span>
                <StatusBadge status={cur.warning_status} />
              </div>
            </div>
          </SpotlightCard>
        </AnimatedContent>

        <AnimatedContent delay={0.05}>
          <SpotlightCard className="p-4 h-full">
            <div className="flex flex-col justify-between h-full">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
                  Predicted Event
                </span>
                <span className="rounded-md theme-accent-pill px-1.5 py-0.5 text-[10px] font-mono">
                  LGB+XGB
                </span>
              </div>
              <div className="my-3">
                <div className="text-lg font-bold text-white leading-snug">
                  <BlurText key={cur.predicted_event} text={cur.predicted_event} delay={30} />
                </div>
                <div className="text-xs text-zinc-400 mt-1">
                  Actual Label: <span className="text-zinc-200">{cur.actual_event}</span>
                </div>
              </div>
              <div className="flex items-center justify-between border-t border-white/10 pt-2.5 text-xs">
                <span className="text-zinc-400">Prediction Confidence</span>
                <span className="text-base font-mono font-bold theme-accent-text">
                  <CountUp to={cur.confidence * 100} decimals={1} suffix="%" duration={0.45} />
                </span>
              </div>
            </div>
          </SpotlightCard>
        </AnimatedContent>

        <AnimatedContent delay={0.1}>
          <SpotlightCard spotlightColor={statusSpotlight} className="p-4 h-full">
            <div className="flex flex-col justify-between h-full">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
                  Early-Warning Status
                </span>
                <StatusBadge status={cur.warning_status} />
              </div>
              <div className="my-3">
                <div className="text-xs text-zinc-400">Abnormal Event Probability</div>
                <div className="text-2xl font-mono font-bold text-white mt-0.5">
                  <CountUp
                    to={cur.abnormal_probability * 100}
                    decimals={1}
                    suffix="%"
                    duration={0.45}
                  />
                </div>
                <div className="text-xs text-zinc-400 mt-1">
                  Continued for{' '}
                  <span className="font-mono font-semibold text-white">
                    <CountUp to={cur.consecutive_abnormal_windows} duration={0.35} />
                  </span>{' '}
                  consecutive window(s)
                </div>
              </div>
              <div className="border-t border-white/10 pt-2.5 flex justify-between items-center text-[11px]">
                <span className="text-zinc-500 font-mono">NORMAL → WARN → CRIT</span>
                <Magnet padding={10} magnetStrength={6}>
                  <button
                    type="button"
                    onClick={() => onNavigate('detection')}
                    className="inline-flex items-center gap-1 theme-accent-text hover:brightness-125 font-semibold transition"
                  >
                    Explain <ArrowRight className="w-3 h-3" />
                  </button>
                </Magnet>
              </div>
            </div>
          </SpotlightCard>
        </AnimatedContent>

        <AnimatedContent delay={0.15} className="h-full">
          <RiskCard
            score={cur.risk_score}
            category={cur.risk_category}
            disclaimer={cur.risk_disclaimer}
          />
        </AnimatedContent>
      </div>

      {/* Row 2: Three 3D Tilted Live Sensor Cards with GlareHover */}
      <AnimatedContent delay={0.18}>
        <SpotlightCard className="p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
            <h2 className="text-sm font-semibold text-white flex items-center gap-2">
              <Gauge className="w-4 h-4 text-emerald-400" />
              <SplitText text="Three Important Sensor Readings (Live Actual 3W Data)" delay={18} />
            </h2>
            <Magnet padding={10} magnetStrength={6}>
              <button
                type="button"
                onClick={() => onNavigate('sensors')}
                className="inline-flex items-center gap-1 text-xs theme-accent-text hover:brightness-125 font-semibold transition"
              >
                View All Sensor Trends <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </Magnet>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {keySensors.map((s) => {
              const meta = replay.sensor_meta[s] || { label: s, group: 'Sensor', unit: '' }
              const val = snap[s]
              const numVal = val !== null && val !== undefined ? Number(val) : null
              return (
                <TiltedCard key={s} rotateAmplitude={6} scaleOnHover={1.02}>
                  <GlareHover glareOpacity={0.18} className="rounded-xl h-full">
                    <div className="telemetry-grid-card rounded-xl p-4 h-full transition-colors hover:border-white/30">
                      <div className="flex items-center justify-between gap-2 text-xs text-zinc-400">
                        <span className="truncate">{meta.label}</span>
                        <span className="px-2 py-0.5 rounded-md theme-accent-pill font-mono text-[10px]">
                          {meta.group}
                        </span>
                      </div>
                      <div className="text-2xl font-mono font-bold text-white mt-2.5">
                        {numVal !== null ? (
                          <CountUp to={numVal} decimals={2} duration={0.4} />
                        ) : (
                          <span className="text-zinc-500 text-base">Not Installed</span>
                        )}
                      </div>
                      <div className="text-[11px] font-mono text-zinc-500 mt-1">
                        Sensor: <span className="text-zinc-300">{s}</span>{' '}
                        {meta.unit ? `(${meta.unit})` : ''}
                      </div>
                    </div>
                  </GlareHover>
                </TiltedCard>
              )
            })}
          </div>
        </SpotlightCard>
      </AnimatedContent>

      {/* Row 3: Glowing Probability Trend + AnimatedList Alerts */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
        <AnimatedContent delay={0.22} className="xl:col-span-2">
          <SpotlightCard className="p-5 h-full">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <div>
                <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                  <TrendingUp className="w-4 h-4 theme-accent-text" />
                  Abnormal Behaviour Probability Over Time (%)
                </h3>
                <p className="text-xs text-zinc-400 mt-0.5">
                  Warning starts at 45% · Critical starts at 65% for 3 consecutive windows
                </p>
              </div>
              <div className="flex items-center gap-2">
                <span
                  className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[10px] font-mono font-semibold ${
                    isPlaying
                      ? 'border-emerald-400/40 bg-emerald-500/15 text-emerald-300'
                      : 'border-amber-400/35 bg-amber-500/10 text-amber-300'
                  }`}
                >
                  <span className="relative flex h-1.5 w-1.5">
                    {isPlaying && (
                      <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-75" />
                    )}
                    <span
                      className={`relative inline-flex h-1.5 w-1.5 rounded-full ${
                        isPlaying ? 'bg-emerald-400' : 'bg-amber-400'
                      }`}
                    />
                  </span>
                  {isPlaying ? 'LIVE' : 'PAUSED'}
                </span>
                <div className="flex items-center rounded-lg border border-white/10 bg-black/45 p-0.5">
                  {(['live', 'elapsed'] as const).map((m) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => setTrendMode(m)}
                      className={`px-2 py-0.5 rounded-md text-[10px] font-semibold transition ${
                        trendMode === m ? 'theme-accent-pill text-white' : 'text-zinc-400 hover:text-white'
                      }`}
                    >
                      {m === 'live' ? 'Live 60' : 'Elapsed'}
                    </button>
                  ))}
                </div>
                <span className="font-mono text-[11px] text-zinc-400">
                  {cur.timestamp.slice(11, 19)}
                </span>
              </div>
            </div>
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={probTrend} margin={{ top: 10, right: 14, left: -10, bottom: 0 }}>
                  <defs>
                    <linearGradient id="ovAbnTheme" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor={accentHex} stopOpacity={0.45} />
                      <stop offset="95%" stopColor={accentHex} stopOpacity={0.02} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                  <XAxis
                    dataKey="window_idx"
                    stroke="#71717a"
                    tick={{ fontSize: 10 }}
                    tickFormatter={formatTrendTick}
                    minTickGap={28}
                  />
                  <YAxis domain={[0, 100]} stroke="#71717a" tick={{ fontSize: 10 }} />
                  <Tooltip
                    labelFormatter={(i) =>
                      `Time: ${formatTrendTick(Number(i))} (Step ${Number(i) + 1})`
                    }
                    formatter={(v: number) => [`${v}%`, 'Abnormal Probability']}
                    contentStyle={{
                      backgroundColor: 'rgba(12, 10, 9, 0.95)',
                      borderColor: 'rgba(245, 158, 11, 0.4)',
                      borderRadius: '10px',
                      fontSize: '12px',
                    }}
                  />
                  <ReferenceLine y={45} stroke="#f59e0b" strokeDasharray="4 4" />
                  <ReferenceLine y={65} stroke="#f43f5e" strokeDasharray="4 4" />
                  <Area
                    type="monotone"
                    dataKey="abnormalPct"
                    stroke={accentHex}
                    fill="url(#ovAbnTheme)"
                    strokeWidth={2.4}
                    isAnimationActive={false}
                  />
                  {lastProbPt && (
                    <ReferenceDot
                      x={lastProbPt.window_idx}
                      y={lastProbPt.abnormalPct}
                      r={8}
                      fill={accentHex}
                      fillOpacity={0.28}
                      stroke="none"
                      isFront
                    />
                  )}
                  {lastProbPt && (
                    <ReferenceDot
                      x={lastProbPt.window_idx}
                      y={lastProbPt.abnormalPct}
                      r={4}
                      fill={accentHex}
                      stroke="#ffffff"
                      strokeWidth={1.6}
                      isFront
                    />
                  )}
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </SpotlightCard>
        </AnimatedContent>

        <AnimatedContent delay={0.26}>
          <SpotlightCard spotlightColor="rgba(244, 63, 94, 0.16)" className="p-5 h-full">
            <div className="flex flex-col h-full">
              <div className="flex items-center justify-between mb-3">
                <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                  <ShieldAlert className="w-4 h-4 text-rose-400" />
                  Recent Alerts
                </h3>
                <span className="text-[11px] text-zinc-400 font-mono">
                  {visibleAlerts.length} shown
                </span>
              </div>

              <AnimatedList
                items={visibleAlerts}
                keyExtractor={(a, idx) => `${a.window_idx}-${idx}`}
                maxHeightClassName="max-h-60"
                emptyState={
                  <div className="flex-1 flex items-center justify-center text-xs text-zinc-400 telemetry-grid-card rounded-xl p-6 text-center">
                    No WARNING or CRITICAL alerts triggered up to Step {safeIdx + 1}.
                  </div>
                }
                renderItem={(a) => (
                  <button
                    type="button"
                    onClick={() => onSeek(a.window_idx)}
                    className="w-full text-left telemetry-grid-card hover:border-amber-400/45 rounded-xl px-3 py-2.5 flex items-center justify-between gap-2 transition"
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
                        <div className="text-[10px] font-mono text-zinc-400">
                          {a.timestamp.slice(11, 19)} · Risk {a.risk_score.toFixed(0)}/100
                        </div>
                      </div>
                    </div>
                    <StatusBadge status={a.status} />
                  </button>
                )}
              />
            </div>
          </SpotlightCard>
        </AnimatedContent>
      </div>
    </div>
  )
}
