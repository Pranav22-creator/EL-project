import React from 'react'
import { RiskBadge } from './StatusBadge'

interface RiskCardProps {
  score: number
  category: string
  breakdown?: {
    abnormal_probability_points: number
    sensor_deviation_points: number
    duration_points: number
  }
  disclaimer?: string
  showBreakdown?: boolean
}

export function RiskCard({
  score,
  category,
  breakdown,
  disclaimer,
  showBreakdown = false,
}: RiskCardProps) {
  const val = Math.max(0, Math.min(100, score))
  let barColor = 'bg-emerald-500'
  let textColor = 'text-emerald-400'
  if (val > 75) {
    barColor = 'bg-rose-500'
    textColor = 'text-rose-400'
  } else if (val > 50) {
    barColor = 'bg-orange-500'
    textColor = 'text-orange-400'
  } else if (val > 25) {
    barColor = 'bg-amber-500'
    textColor = 'text-amber-400'
  }

  return (
    <div className="bg-[#111827] border border-[#24324a] rounded-xl p-4 flex flex-col justify-between space-y-3">
      <div className="flex items-center justify-between">
        <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
          Risk Score (0-100)
        </span>
        <RiskBadge category={category} />
      </div>

      <div>
        <div className="flex items-baseline gap-1.5">
          <span className={`text-3xl font-bold font-mono ${textColor}`}>{val.toFixed(1)}</span>
          <span className="text-xs text-slate-400">/ 100</span>
        </div>
        <div className="w-full h-2.5 bg-slate-800 rounded-full overflow-hidden mt-2">
          <div
            className={`h-full rounded-full transition-all duration-300 ${barColor}`}
            style={{ width: `${val}%` }}
          />
        </div>
        <div className="flex justify-between text-[10px] text-slate-500 mt-1 font-mono">
          <span>0 Low</span>
          <span>26 Mod</span>
          <span>51 High</span>
          <span>76 Crit</span>
        </div>
      </div>

      {showBreakdown && breakdown && (
        <div className="space-y-2 pt-2 border-t border-slate-800 text-xs">
          <div className="flex justify-between">
            <span className="text-slate-400">Abnormal Event Probability (max 50)</span>
            <span className="font-mono font-semibold text-sky-300">
              {breakdown.abnormal_probability_points.toFixed(1)} pts
            </span>
          </div>
          <div className="flex justify-between">
            <span className="text-slate-400">Sensor Deviation (max 25)</span>
            <span className="font-mono font-semibold text-teal-300">
              {breakdown.sensor_deviation_points.toFixed(1)} pts
            </span>
          </div>
          <div className="flex justify-between">
            <span className="text-slate-400">How Long Abnormal Behaviour Continued (max 25)</span>
            <span className="font-mono font-semibold text-amber-300">
              {breakdown.duration_points.toFixed(1)} pts
            </span>
          </div>
        </div>
      )}

      <p className="text-[10px] text-amber-300/80 bg-amber-500/10 border border-amber-500/20 rounded px-2 py-1 text-center">
        {disclaimer || 'Model-Derived Research Indicator - Not an Industrial Safety Threshold.'}
      </p>
    </div>
  )
}
