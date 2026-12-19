import { useState } from 'react'
import { ArrowDownRight, ArrowUpRight, BrainCircuit, Clock, Layers } from 'lucide-react'
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { ReplayResponse, ShapExplanation } from '../types/api'
import { RiskCard } from '../components/RiskCard'
import { StatusBadge } from '../components/StatusBadge'
import {
  AnimatedContent,
  BlurText,
  CountUp,
  GlareHover,
  SplitText,
  SpotlightCard,
  TiltedCard,
} from '../components/reactbits'

interface DetectionExplainPageProps {
  replay: ReplayResponse | null
  windowIdx: number
  isPlaying?: boolean
  explanation: ShapExplanation | null
  shapError?: string | null
  accentHex?: string
}

export function DetectionExplainPage({
  replay,
  windowIdx,
  isPlaying = false,
  explanation,
  shapError,
  accentHex = '#f59e0b',
}: DetectionExplainPageProps) {
  const [timelineMode, setTimelineMode] = useState<'live' | 'elapsed' | 'full'>('live')
  if (!replay || replay.windows.length === 0) {
    return (
      <SpotlightCard className="p-10 text-center text-zinc-400">
        Select an oil well and recording above to see predictions, risk breakdown, and SHAP
        explanations.
      </SpotlightCard>
    )
  }

  const safeIdx = Math.min(windowIdx, replay.windows.length - 1)
  const cur = replay.windows[safeIdx]
  if (!cur) return null
  const timing = replay.timing

  const eventProbData = cur.event_probabilities.slice(0, 6).map((ep) => ({
    name: ep.class_name,
    pct: Number((ep.probability * 100).toFixed(1)),
    classId: ep.class_id,
  }))

  const probLineData = replay.windows.map((w) => ({
    window_idx: w.window_idx,
    time: w.timestamp.slice(11, 19),
    abnPct: Number((w.abnormal_probability * 100).toFixed(1)),
  }))

  const visibleStart =
    timelineMode === 'live' ? Math.max(0, safeIdx - 59) : 0
  const visibleEnd =
    timelineMode === 'full' ? probLineData.length - 1 : safeIdx
  const visibleProbData =
    timelineMode === 'full'
      ? probLineData
      : probLineData.slice(visibleStart, safeIdx + 1)
  const curAbnPct = probLineData[safeIdx]?.abnPct ?? 0

  const showFirstCrit =
    timing.first_critical_idx !== null &&
    timing.first_critical_idx >= visibleStart &&
    timing.first_critical_idx <= visibleEnd
  const showEventOnset =
    timing.event_start_idx !== null &&
    timing.event_start_idx >= visibleStart &&
    timing.event_start_idx <= visibleEnd

  const formatTick = (idx: number) => {
    const pt = probLineData[idx]
    return pt ? pt.time : String(idx)
  }

  return (
    <div className="space-y-5">
      {/* Row 1: Prediction Summary + Risk Score Breakdown */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <AnimatedContent className="lg:col-span-2">
          <SpotlightCard className="p-5 h-full">
            <div className="flex flex-col justify-between h-full space-y-4">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400 flex items-center gap-1.5">
                    <Layers className="w-4 h-4 theme-accent-text" />
                    Event Detection Result
                  </div>
                  <h2 className="text-2xl font-bold text-white mt-1.5">
                    <BlurText key={cur.predicted_event} text={cur.predicted_event} delay={32} />
                  </h2>
                  <p className="text-xs text-zinc-400 mt-1">
                    Actual 3W Label:{' '}
                    <span className="text-zinc-200 font-medium">{cur.actual_event}</span> ·{' '}
                    <span className="font-mono">{cur.timestamp.replace('T', ' ').slice(0, 19)}</span>
                  </p>
                </div>
                <StatusBadge status={cur.warning_status} />
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-3 border-t border-white/10">
                <div className="telemetry-grid-card rounded-xl p-3">
                  <div className="text-[11px] text-zinc-400">Prediction Confidence</div>
                  <div className="text-xl font-mono font-bold theme-accent-text mt-0.5">
                    <CountUp to={cur.confidence * 100} decimals={1} suffix="%" duration={0.45} />
                  </div>
                </div>
                <div className="telemetry-grid-card rounded-xl p-3">
                  <div className="text-[11px] text-zinc-400">Abnormal Event Probability</div>
                  <div className="text-xl font-mono font-bold text-amber-300 mt-0.5">
                    <CountUp
                      to={cur.abnormal_probability * 100}
                      decimals={1}
                      suffix="%"
                      duration={0.45}
                    />
                  </div>
                </div>
                <div className="telemetry-grid-card rounded-xl p-3">
                  <div className="text-[11px] text-zinc-400 flex items-center gap-1">
                    <Clock className="w-3.5 h-3.5 text-emerald-400" />
                    Detection Lead Time
                  </div>
                  {timing.lead_time_available && timing.lead_time_minutes !== null ? (
                    <div className="text-lg font-mono font-bold text-emerald-300 mt-0.5">
                      {timing.lead_time_minutes >= 0 ? '+' : ''}
                      <CountUp
                        to={timing.lead_time_minutes}
                        decimals={1}
                        suffix=" min"
                        duration={0.45}
                      />
                    </div>
                  ) : (
                    <div className="text-xs text-zinc-300 mt-1.5 font-medium">Unavailable</div>
                  )}
                </div>
              </div>

              <div className="text-xs text-zinc-400 telemetry-grid-card rounded-xl px-3 py-2">
                <strong className="text-zinc-200">Lead-Time Note:</strong>{' '}
                {timing.lead_time_reason}
              </div>
            </div>
          </SpotlightCard>
        </AnimatedContent>

        <AnimatedContent delay={0.08} className="h-full">
          <RiskCard
            score={cur.risk_score}
            category={cur.risk_category}
            breakdown={cur.risk_breakdown}
            disclaimer={cur.risk_disclaimer}
            showBreakdown={true}
          />
        </AnimatedContent>
      </div>

      {/* Row 2: TreeSHAP Explanation with 3D TiltedCard Top Sensors */}
      <AnimatedContent delay={0.12}>
        <SpotlightCard className="p-5 space-y-4">
          <div>
            <h3 className="text-base font-semibold text-white flex items-center gap-2">
              <BrainCircuit className="w-4 h-4 theme-accent-text" />
              <SplitText text="What Influenced the Prediction? (TreeSHAP Explanation)" delay={18} />
            </h3>
            <p className="text-xs text-zinc-400 mt-0.5">
              Top 3 physical sensors pushing the model toward or away from this prediction
            </p>
          </div>

          {explanation ? (
            <>
              <div
                className="rounded-xl p-4 text-sm text-white font-medium leading-relaxed border"
                style={{
                  background: 'var(--accent-soft)',
                  borderColor: 'var(--border-card-hover)',
                }}
              >
                &ldquo;{explanation.plain_english_explanation}&rdquo;
              </div>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                {explanation.top_sensors.map((s, idx) => {
                  const inc = s.effect === 'Increased'
                  return (
                    <TiltedCard key={s.sensor} rotateAmplitude={6} scaleOnHover={1.02}>
                      <GlareHover glareOpacity={0.16} className="rounded-2xl h-full">
                        <SpotlightCard
                          spotlightColor={
                            inc ? 'rgba(244, 63, 94, 0.24)' : 'rgba(16, 185, 129, 0.22)'
                          }
                          className="p-4 h-full"
                        >
                          <div className="space-y-2">
                            <div className="flex items-center justify-between gap-2">
                              <span className="text-[10px] font-mono text-zinc-400 uppercase tracking-wider">
                                Top Sensor #{idx + 1}
                              </span>
                              <span
                                className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold border ${
                                  inc
                                    ? 'bg-rose-500/15 text-rose-200 border-rose-400/40'
                                    : 'bg-emerald-500/15 text-emerald-200 border-emerald-400/40'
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
                            <div className="text-xs text-zinc-400">
                              Main change: <span className="text-zinc-200">{s.main_behaviour}</span>
                            </div>
                          </div>
                        </SpotlightCard>
                      </GlareHover>
                    </TiltedCard>
                  )
                })}
              </div>

              <div className="telemetry-grid-card rounded-xl p-4">
                <div className="text-xs font-semibold text-zinc-300 mb-3">
                  SHAP Feature-Importance Bar Chart (Top 6 Sensor Measurements)
                </div>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={explanation.top_features}
                      layout="vertical"
                      margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
                    >
                      <CartesianGrid
                        strokeDasharray="3 3"
                        stroke="rgba(255,255,255,0.08)"
                        horizontal={false}
                      />
                      <XAxis type="number" stroke="#71717a" tick={{ fontSize: 10 }} />
                      <YAxis
                        type="category"
                        dataKey="label"
                        width={215}
                        stroke="#d4d4d8"
                        tick={{ fontSize: 11 }}
                      />
                      <Tooltip
                        formatter={(v: number) => [v.toFixed(4), 'SHAP Impact']}
                        contentStyle={{
                          backgroundColor: 'rgba(12, 10, 9, 0.95)',
                          borderColor: 'rgba(245, 158, 11, 0.4)',
                          borderRadius: '10px',
                          fontSize: '12px',
                        }}
                      />
                      <ReferenceLine x={0} stroke="#71717a" />
                      <Bar dataKey="impact" radius={[0, 5, 5, 0]} isAnimationActive={false}>
                        {explanation.top_features.map((f) => (
                          <Cell
                            key={f.feature}
                            fill={f.effect === 'Increased' ? '#f43f5e' : '#10b981'}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <p className="text-[11px] text-zinc-500 mt-2">{explanation.note}</p>
              </div>
            </>
          ) : shapError ? (
            <div className="text-xs text-rose-200 bg-rose-500/10 border border-rose-400/35 rounded-xl p-4 text-center">
              Unable to compute SHAP explanation: {shapError}
            </div>
          ) : (
            <div className="text-xs text-zinc-400 py-8 text-center">
              Calculating TreeSHAP explanation…
            </div>
          )}
        </SpotlightCard>
      </AnimatedContent>

      {/* Row 3: Event Probabilities + Early-Warning Timeline */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        <AnimatedContent delay={0.18}>
          <SpotlightCard className="p-5 h-full">
            <h3 className="text-sm font-semibold text-white mb-1">Probability of Each Event (%)</h3>
            <p className="text-xs text-zinc-400 mb-3">
              Direct output probabilities from the hierarchical ensemble for the current time window
            </p>
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={eventProbData}
                  layout="vertical"
                  margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
                >
                  <CartesianGrid
                    strokeDasharray="3 3"
                    stroke="rgba(255,255,255,0.08)"
                    horizontal={false}
                  />
                  <XAxis type="number" domain={[0, 100]} stroke="#71717a" tick={{ fontSize: 10 }} />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={165}
                    stroke="#d4d4d8"
                    tick={{ fontSize: 11 }}
                  />
                  <Tooltip
                    formatter={(v: number) => [`${v}%`, 'Probability']}
                    contentStyle={{
                      backgroundColor: 'rgba(12, 10, 9, 0.95)',
                      borderColor: 'rgba(245, 158, 11, 0.4)',
                      borderRadius: '10px',
                      fontSize: '12px',
                    }}
                  />
                  <Bar dataKey="pct" radius={[0, 5, 5, 0]} isAnimationActive={false}>
                    {eventProbData.map((entry, idx) => (
                      <Cell
                        key={entry.classId}
                        fill={idx === 0 ? (entry.classId === 0 ? '#10b981' : '#f43f5e') : accentHex}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </SpotlightCard>
        </AnimatedContent>

        <AnimatedContent delay={0.22}>
          <SpotlightCard className="p-5 h-full">
            <div className="flex flex-wrap items-start justify-between gap-2 mb-3">
              <div>
                <h3 className="text-sm font-semibold text-white mb-0.5">
                  Early-Warning Probability Timeline
                </h3>
                <p className="text-xs text-zinc-400">
                  Amber = Warning (45%) · Rose = Critical (65%) · Green = Event Onset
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
                  {(['live', 'elapsed', 'full'] as const).map((m) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => setTimelineMode(m)}
                      className={`px-2 py-0.5 rounded-md text-[10px] font-semibold transition ${
                        timelineMode === m
                          ? 'theme-accent-pill text-white'
                          : 'text-zinc-400 hover:text-white'
                      }`}
                    >
                      {m === 'live' ? 'Live 60' : m === 'elapsed' ? 'Elapsed' : 'Full'}
                    </button>
                  ))}
                </div>
              </div>
            </div>
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart
                  data={visibleProbData}
                  margin={{ top: 14, right: 14, left: -10, bottom: 0 }}
                >
                  <defs>
                    <linearGradient id="detAbnGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor={accentHex} stopOpacity={0.35} />
                      <stop offset="95%" stopColor={accentHex} stopOpacity={0.02} />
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
                  <YAxis domain={[0, 100]} stroke="#71717a" tick={{ fontSize: 10 }} />
                  <Tooltip
                    labelFormatter={(idx) =>
                      `Time: ${formatTick(Number(idx))} (Step ${Number(idx) + 1})`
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
                  {showFirstCrit && timing.first_critical_idx !== null && (
                    <ReferenceLine
                      x={timing.first_critical_idx}
                      stroke="#fb7185"
                      strokeDasharray="3 3"
                      label={{ value: '1st Critical', fill: '#fb7185', fontSize: 10, position: 'top' }}
                    />
                  )}
                  {showEventOnset && timing.event_start_idx !== null && (
                    <ReferenceLine
                      x={timing.event_start_idx}
                      stroke="#34d399"
                      strokeDasharray="3 3"
                      label={{
                        value: 'Event Onset',
                        fill: '#34d399',
                        fontSize: 10,
                        position: 'insideTopRight',
                      }}
                    />
                  )}
                  {timelineMode === 'full' && (
                    <ReferenceLine x={safeIdx} stroke="#f4f4f5" strokeWidth={2} />
                  )}
                  <Area
                    type="monotone"
                    dataKey="abnPct"
                    stroke={accentHex}
                    fill="url(#detAbnGrad)"
                    strokeWidth={2.4}
                    isAnimationActive={false}
                  />
                  <ReferenceDot
                    x={safeIdx}
                    y={curAbnPct}
                    r={8}
                    fill={accentHex}
                    fillOpacity={0.28}
                    stroke="none"
                    isFront
                  />
                  <ReferenceDot
                    x={safeIdx}
                    y={curAbnPct}
                    r={4}
                    fill={accentHex}
                    stroke="#ffffff"
                    strokeWidth={1.6}
                    isFront
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </SpotlightCard>
        </AnimatedContent>
      </div>
    </div>
  )
}
