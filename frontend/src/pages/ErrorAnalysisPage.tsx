import React, { useState } from 'react'
import { AlertTriangle, CheckCircle2, HelpCircle, ShieldAlert, XCircle } from 'lucide-react'
import type { ErrorAnalysisResponse, ErrorExample } from '../types/api'

interface ErrorAnalysisPageProps {
  errorAnalysis: ErrorAnalysisResponse | null
  limitations: string[]
  onInspectRecording: (recordingId: string, wellId: string, windowIdx: number) => void
}

type CatKey =
  | 'correct_detections'
  | 'false_alarms'
  | 'missed_events'
  | 'low_confidence_predictions'

export function ErrorAnalysisPage({
  errorAnalysis,
  limitations,
  onInspectRecording,
}: ErrorAnalysisPageProps) {
  const [activeCat, setActiveCat] = useState<CatKey>('false_alarms')

  if (!errorAnalysis) {
    return <div className="p-8 text-slate-400">Loading unseen-test error analysis examples…</div>
  }

  const tabs: { key: CatKey; label: string; count: number; icon: React.ReactNode; accent: string }[] = [
    {
      key: 'correct_detections',
      label: 'Correct Detections',
      count: errorAnalysis.counts.correct_abnormal_detections,
      icon: <CheckCircle2 className="w-4 h-4 text-emerald-400" />,
      accent: 'border-emerald-500/40',
    },
    {
      key: 'false_alarms',
      label: 'False Alarms',
      count: errorAnalysis.counts.false_alarms,
      icon: <AlertTriangle className="w-4 h-4 text-amber-400" />,
      accent: 'border-amber-500/40',
    },
    {
      key: 'missed_events',
      label: 'Missed Events',
      count: errorAnalysis.counts.missed_events,
      icon: <XCircle className="w-4 h-4 text-rose-400" />,
      accent: 'border-rose-500/40',
    },
    {
      key: 'low_confidence_predictions',
      label: 'Low-Confidence (<60%)',
      count: errorAnalysis.counts.low_confidence_under_60pct,
      icon: <HelpCircle className="w-4 h-4 text-sky-400" />,
      accent: 'border-sky-500/40',
    },
  ]

  const examples: ErrorExample[] = errorAnalysis[activeCat] || []

  return (
    <div className="space-y-5">
      {/* Category Selector Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
        {tabs.map((t) => (
          <button
            key={t.key}
            onClick={() => setActiveCat(t.key)}
            className={`text-left rounded-xl p-4 border transition ${
              activeCat === t.key
                ? `bg-[#162033] ${t.accent} ring-1 ring-sky-400/40`
                : 'bg-[#111827] border-[#24324a] hover:border-slate-600'
            }`}
          >
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-300">{t.label}</span>
              {t.icon}
            </div>
            <div className="text-2xl font-mono font-bold text-white mt-2">
              {t.count.toLocaleString()}
            </div>
            <div className="text-[11px] text-slate-400">
              out of {errorAnalysis.counts.total_test_windows.toLocaleString()} unseen test windows
            </div>
          </button>
        ))}
      </div>

      {/* Real Unseen Test Examples */}
      <div className="bg-[#111827] border border-[#24324a] rounded-xl p-5 space-y-4">
        <div>
          <h2 className="text-base font-semibold text-white">
            Real Unseen-Test Examples — {tabs.find((t) => t.key === activeCat)?.label}
          </h2>
          <p className="text-xs text-slate-400">
            Click &ldquo;Inspect in Replay&rdquo; on any example to jump straight to that well, recording, and exact
            timestamp
          </p>
        </div>

        {examples.length === 0 ? (
          <div className="text-xs text-slate-400 py-8 text-center bg-[#0b1120] rounded-lg">
            No examples in this category on the unseen test split.
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {examples.map((ex, i) => (
              <div
                key={`${ex.recording_id}-${ex.window_idx}-${i}`}
                className="bg-[#0b1120] border border-[#1e293b] rounded-xl p-4 space-y-3"
              >
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="text-sm font-mono font-bold text-white">
                      {ex.well_id}{' '}
                      <span className="text-xs font-normal text-slate-400">· Win #{ex.window_idx + 1}</span>
                    </div>
                    <div className="text-[11px] font-mono text-slate-400">
                      {ex.timestamp.replace('T', ' ').slice(0, 19)} · {ex.recording_id}
                    </div>
                  </div>
                  <button
                    onClick={() => onInspectRecording(ex.recording_id, ex.well_id, ex.window_idx)}
                    className="px-2.5 py-1 rounded-lg bg-sky-500/20 hover:bg-sky-500/30 border border-sky-500/40 text-sky-300 text-xs font-medium shrink-0"
                  >
                    Inspect in Replay →
                  </button>
                </div>

                <div className="grid grid-cols-2 gap-2 text-xs">
                  <div className="bg-[#111827] rounded-lg p-2.5">
                    <span className="text-[10px] text-slate-400 block">ACTUAL CLASS</span>
                    <span className="font-semibold text-white">
                      {ex.actual_class} {ex.is_transient_truth ? '(Transient)' : ''}
                    </span>
                  </div>
                  <div className="bg-[#111827] rounded-lg p-2.5">
                    <span className="text-[10px] text-slate-400 block">PREDICTED CLASS</span>
                    <span className="font-semibold text-sky-300">{ex.predicted_class}</span>
                  </div>
                </div>

                <div className="flex items-center gap-4 text-xs font-mono">
                  <span className="text-slate-300">
                    Confidence: <strong className="text-white">{(ex.confidence * 100).toFixed(1)}%</strong>
                  </span>
                  <span className="text-slate-300">
                    Risk Score: <strong className="text-amber-300">{ex.risk_score.toFixed(1)}/100</strong>
                  </span>
                </div>

                <div className="flex flex-wrap gap-1.5">
                  {ex.contributing_sensors.map((s) => (
                    <span
                      key={s.sensor}
                      className={`px-2 py-0.5 rounded text-[11px] font-mono border ${
                        s.direction === 'positive'
                          ? 'bg-rose-500/10 border-rose-500/30 text-rose-300'
                          : 'bg-sky-500/10 border-sky-500/30 text-sky-300'
                      }`}
                    >
                      {s.sensor}: {s.net_shap >= 0 ? '+' : ''}
                      {s.net_shap.toFixed(3)}
                    </span>
                  ))}
                </div>

                <p className="text-[11px] text-slate-400 leading-relaxed">{ex.explanation}</p>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Explicit Scientific Limitations */}
      <div className="bg-[#111827] border border-amber-500/30 rounded-xl p-5">
        <h3 className="text-sm font-semibold text-amber-300 flex items-center gap-2 mb-3">
          <ShieldAlert className="w-4 h-4" />
          Scientific &amp; System Limitations (Honest Assessment)
        </h3>
        <ul className="space-y-2 text-xs text-slate-300 list-disc pl-5">
          {limitations.map((lim, i) => (
            <li key={i} className="leading-relaxed">
              {lim}
            </li>
          ))}
        </ul>
      </div>
    </div>
  )
}

