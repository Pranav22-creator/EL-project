import React from 'react'
import { AlertCircle, ArrowRight, CheckCircle2, Clock, ShieldAlert } from 'lucide-react'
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
import { StatusBadge } from '../components/StatusBadge'

interface EarlyWarningPageProps {
  replay: ReplayResponse | null
  windowIdx: number
  onSeek: (idx: number) => void
}

export function EarlyWarningPage({ replay, windowIdx, onSeek }: EarlyWarningPageProps) {
  if (!replay) {
    return <div className="p-8 text-slate-400">Load a recording to view the early-warning timeline.</div>
  }

  const timing = replay.timing
  const cur = replay.windows[windowIdx]

  // Find milestone window indices along the real timeline
  const firstDevIdx = replay.windows.findIndex((w) => w.raw_warning_stage !== 'NORMAL')
  const firstWarnIdx = timing.first_reliable_warning_window_idx
  const firstEventIdx = replay.windows.findIndex((w) => w.is_steady_event_truth)
  const firstTransientIdx = replay.windows.findIndex((w) => w.is_transient_truth)

  const timelineData = replay.windows.map((w) => ({
    window_idx: w.window_idx,
    time: w.window_end.slice(11, 19),
    abnProb: Number((w.abnormal_probability * 100).toFixed(1)),
    riskScore: w.risk_score,
    status: w.warning_status,
  }))

  const stages = [
    {
      label: 'Normal Baseline',
      active: cur.raw_warning_stage === 'NORMAL',
      reached: true,
      detail: replay.windows[0]?.window_start.slice(11, 19) || '--',
      idx: 0,
    },
    {
      label: 'Developing Abnormality',
      active: cur.raw_warning_stage === 'DEVELOPING',
      reached: firstDevIdx >= 0 && windowIdx >= firstDevIdx,
      detail: firstDevIdx >= 0 ? replay.windows[firstDevIdx].window_end.slice(11, 19) : 'Not triggered',
      idx: firstDevIdx >= 0 ? firstDevIdx : null,
    },
    {
      label: 'First Reliable Early Warning',
      active: cur.raw_warning_stage === 'EARLY WARNING' || cur.raw_warning_stage === 'CRITICAL',
      reached: firstWarnIdx !== null && windowIdx >= firstWarnIdx,
      detail: timing.first_reliable_warning_time
        ? timing.first_reliable_warning_time.slice(11, 19)
        : 'Not triggered',
      idx: firstWarnIdx,
    },
    {
      label: 'Labeled Steady-State Event',
      active: cur.is_steady_event_truth,
      reached: firstEventIdx >= 0 && windowIdx >= firstEventIdx,
      detail: timing.event_start_time ? timing.event_start_time.slice(11, 19) : 'Unavailable',
      idx: firstEventIdx >= 0 ? firstEventIdx : null,
    },
  ]

  return (
    <div className="space-y-5">
      {/* Progression Stepper */}
      <div className="bg-[#111827] border border-[#24324a] rounded-xl p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
          <div>
            <h2 className="text-base font-semibold text-white">
              Early-Warning Progression Timeline — {replay.well_id}
            </h2>
            <p className="text-xs text-slate-400">
              Normal → Developing Abnormality → Persistent Early Warning → Labeled Steady-State Event
            </p>
          </div>
          <StatusBadge status={cur.warning_status} />
        </div>

        <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
          {stages.map((st, idx) => (
            <button
              key={st.label}
              disabled={st.idx === null}
              onClick={() => st.idx !== null && onSeek(st.idx)}
              className={`relative text-left rounded-xl p-3.5 border transition ${
                st.active
                  ? 'bg-sky-500/15 border-sky-400 shadow-lg shadow-sky-500/10'
                  : st.reached
                  ? 'bg-[#0f172a] border-emerald-500/40 hover:border-emerald-400'
                  : 'bg-[#0b1120] border-[#1e293b] opacity-70'
              } disabled:cursor-default`}
            >
              <div className="flex items-center justify-between mb-1">
                <span className="text-[11px] font-mono text-slate-400">STAGE {idx + 1}</span>
                {st.reached ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                ) : (
                  <ArrowRight className="w-4 h-4 text-slate-600" />
                )}
              </div>
              <div className="text-sm font-semibold text-white">{st.label}</div>
              <div className="text-xs font-mono text-sky-300 mt-1">{st.detail}</div>
            </button>
          ))}
        </div>
      </div>

      {/* Key Lead-Time Metrics */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="bg-[#111827] border border-[#24324a] rounded-xl p-4">
          <div className="text-xs text-slate-400 uppercase font-semibold flex items-center gap-1.5">
            <ShieldAlert className="w-4 h-4 text-amber-400" />
            First Reliable Warning Time
          </div>
          <div className="text-lg font-mono font-bold text-white mt-2">
            {timing.first_reliable_warning_time
              ? timing.first_reliable_warning_time.replace('T', ' ').slice(0, 19)
              : 'No Warning Triggered'}
          </div>
          <div className="text-xs text-slate-400 mt-1">
            {firstWarnIdx !== null ? `Triggered at window #${firstWarnIdx + 1}` : 'Persistence threshold not met'}
          </div>
        </div>

        <div className="bg-[#111827] border border-[#24324a] rounded-xl p-4">
          <div className="text-xs text-slate-400 uppercase font-semibold flex items-center gap-1.5">
            <AlertCircle className="w-4 h-4 text-rose-400" />
            Steady-State Event Start Time
          </div>
          <div className="text-lg font-mono font-bold text-white mt-2">
            {timing.event_start_time
              ? timing.event_start_time.replace('T', ' ').slice(0, 19)
              : 'Not Present in Recording'}
          </div>
          <div className="text-xs text-slate-400 mt-1">
            {timing.transient_start_time
              ? `Transient phase started: ${timing.transient_start_time.slice(11, 19)}`
              : 'No transient (100+k) label in recording'}
          </div>
        </div>

        <div className="bg-[#111827] border border-[#24324a] rounded-xl p-4">
          <div className="text-xs text-slate-400 uppercase font-semibold flex items-center gap-1.5">
            <Clock className="w-4 h-4 text-emerald-400" />
            Detection Lead Time
          </div>
          {timing.lead_time_available && timing.lead_time_seconds !== null ? (
            <>
              <div
                className={`text-2xl font-mono font-bold mt-1.5 ${
                  timing.lead_time_seconds >= 0 ? 'text-emerald-400' : 'text-rose-400'
                }`}
              >
                {timing.lead_time_seconds >= 0 ? '+' : ''}
                {timing.lead_time_seconds.toFixed(1)} s ({timing.lead_time_minutes?.toFixed(2)} min)
              </div>
              <div className="text-xs text-slate-300 mt-1">{timing.lead_time_reason}</div>
            </>
          ) : (
            <>
              <div className="text-base font-semibold text-amber-300 mt-2">
                Lead Time Scientifically Unavailable
              </div>
              <div className="text-xs text-slate-400 mt-1">{timing.lead_time_reason}</div>
            </>
          )}
        </div>
      </div>

      {/* Abnormal Probability & Risk Score over Full Recording */}
      <div className="bg-[#111827] border border-[#24324a] rounded-xl p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div>
            <h3 className="text-sm font-semibold text-white">
              Abnormal Event Probability &amp; Model-Derived Risk Score Over Time
            </h3>
            <p className="text-xs text-slate-400">
              Vertical markers: Cyan = Current Replay | Amber = First Reliable Warning | Rose = Steady-State Event Onset
            </p>
          </div>
          <span className="text-[11px] text-amber-300/90">
            Model-Derived Risk Index — Not an Operational Safety Threshold.
          </span>
        </div>

        <div className="h-80">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={timelineData} margin={{ top: 10, right: 16, left: -10, bottom: 0 }}>
              <defs>
                <linearGradient id="ewAbn" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#f59e0b" stopOpacity={0.35} />
                  <stop offset="95%" stopColor="#f59e0b" stopOpacity={0.02} />
                </linearGradient>
                <linearGradient id="ewRisk" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#f43f5e" stopOpacity={0.3} />
                  <stop offset="95%" stopColor="#f43f5e" stopOpacity={0.02} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="window_idx" stroke="#64748b" tick={{ fontSize: 10 }} />
              <YAxis domain={[0, 100]} stroke="#64748b" tick={{ fontSize: 10 }} />
              <Tooltip
                contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }}
              />
              <ReferenceLine y={65} stroke="#f59e0b" strokeDasharray="4 4" label={{ value: 'Warn 65%', fill: '#f59e0b', fontSize: 10 }} />
              {firstTransientIdx >= 0 && (
                <ReferenceLine
                  x={firstTransientIdx}
                  stroke="#a78bfa"
                  strokeDasharray="3 3"
                  label={{ value: 'Transient', fill: '#a78bfa', fontSize: 10, position: 'top' }}
                />
              )}
              {firstWarnIdx !== null && (
                <ReferenceLine
                  x={firstWarnIdx}
                  stroke="#fbbf24"
                  strokeWidth={2}
                  label={{ value: '1st Warning', fill: '#fbbf24', fontSize: 10, position: 'insideTopRight' }}
                />
              )}
              {firstEventIdx >= 0 && (
                <ReferenceLine
                  x={firstEventIdx}
                  stroke="#f43f5e"
                  strokeWidth={2}
                  label={{ value: 'Event Onset', fill: '#f43f5e', fontSize: 10, position: 'insideTopLeft' }}
                />
              )}
              <ReferenceLine x={windowIdx} stroke="#38bdf8" strokeWidth={2} />
              <Area
                type="monotone"
                dataKey="abnProb"
                name="Abnormal Probability (%)"
                stroke="#f59e0b"
                fill="url(#ewAbn)"
                strokeWidth={2}
                isAnimationActive={false}
              />
              <Area
                type="monotone"
                dataKey="riskScore"
                name="Risk Score (0-100)"
                stroke="#f43f5e"
                fill="url(#ewRisk)"
                strokeWidth={2}
                isAnimationActive={false}
              />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  )
}

