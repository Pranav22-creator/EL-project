import React from 'react'
import { RiskBadge } from './StatusBadge'

interface RiskGaugeProps {
  score: number
  category: string
  components?: {
    abnormal_probability_term: number
    sensor_deviation_term: number
    temporal_persistence_term: number
  }
  disclaimer?: string
}

export function RiskGauge({ score, category, components, disclaimer }: RiskGaugeProps) {
  const clamped = Math.max(0, Math.min(100, score))
  const radius = 58
  const circumference = Math.PI * radius
  const dashOffset = circumference * (1 - clamped / 100)

  let strokeColor = '#10b981'
  if (clamped >= 76) strokeColor = '#f43f5e'
  else if (clamped >= 51) strokeColor = '#f97316'
  else if (clamped >= 26) strokeColor = '#f59e0b'

  return (
    <div className="bg-[#111827] border border-[#24324a] rounded-xl p-4 flex flex-col justify-between">
      <div className="flex items-center justify-between mb-1">
        <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
          Model-Derived Risk Score
        </span>
        <RiskBadge category={category} />
      </div>

      <div className="flex flex-col items-center my-2">
        <svg viewBox="0 0 150 88" className="w-44 h-24 overflow-visible">
          <path
            d="M 17 75 A 58 58 0 0 1 133 75"
            fill="none"
            stroke="#1e293b"
            strokeWidth="12"
            strokeLinecap="round"
          />
          <path
            d="M 17 75 A 58 58 0 0 1 133 75"
            fill="none"
            stroke={strokeColor}
            strokeWidth="12"
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={dashOffset}
            style={{ transition: 'stroke-dashoffset 0.25s ease, stroke 0.25s ease' }}
          />
          <text x="75" y="62" textAnchor="middle" className="fill-white text-2xl font-bold font-mono">
            {clamped.toFixed(1)}
          </text>
          <text x="75" y="79" textAnchor="middle" className="fill-slate-400 text-[10px]">
            OUT OF 100
          </text>
        </svg>
      </div>

      {components && (
        <div className="grid grid-cols-3 gap-2 text-center border-t border-slate-800 pt-2.5 mt-1">
          <div>
            <div className="text-[10px] text-slate-400">Prob Term</div>
            <div className="text-xs font-mono font-semibold text-sky-300">
              {components.abnormal_probability_term.toFixed(1)}
            </div>
          </div>
          <div>
            <div className="text-[10px] text-slate-400">Dev Term</div>
            <div className="text-xs font-mono font-semibold text-teal-300">
              {components.sensor_deviation_term.toFixed(1)}
            </div>
          </div>
          <div>
            <div className="text-[10px] text-slate-400">Persist Term</div>
            <div className="text-xs font-mono font-semibold text-amber-300">
              {components.temporal_persistence_term.toFixed(1)}
            </div>
          </div>
        </div>
      )}

      <p className="mt-2.5 text-[10px] text-amber-300/80 bg-amber-500/10 border border-amber-500/20 rounded px-2 py-1 text-center">
        {disclaimer || 'Model-Derived Risk Index — Not an Operational Safety Threshold.'}
      </p>
    </div>
  )
}

