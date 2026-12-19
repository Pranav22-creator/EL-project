import { RiskBadge } from './StatusBadge'
import { CountUp, GlareHover, SpotlightCard } from './reactbits'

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

  let strokeColor = '#10b981'
  let textColor = 'text-emerald-300'
  let spotlight = 'rgba(16, 185, 129, 0.2)'
  if (val > 75) {
    strokeColor = '#f43f5e'
    textColor = 'text-rose-300'
    spotlight = 'rgba(244, 63, 94, 0.24)'
  } else if (val > 50) {
    strokeColor = '#fb923c'
    textColor = 'text-orange-300'
    spotlight = 'rgba(251, 146, 60, 0.22)'
  } else if (val > 25) {
    strokeColor = '#f59e0b'
    textColor = 'text-amber-300'
    spotlight = 'rgba(245, 158, 11, 0.2)'
  }

  const radius = 56
  const circumference = Math.PI * radius
  const dashOffset = circumference * (1 - val / 100)

  return (
    <GlareHover glareOpacity={0.14} className="rounded-2xl h-full">
      <SpotlightCard spotlightColor={spotlight} className="p-4 flex flex-col justify-between h-full">
        <div className="flex flex-col h-full justify-between space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
              Risk Score (0–100)
            </span>
            <RiskBadge category={category} />
          </div>

          <div className="flex flex-col items-center">
            <svg viewBox="0 0 144 82" className="w-40 h-[84px] overflow-visible">
              <path
                d="M 16 72 A 56 56 0 0 1 128 72"
                fill="none"
                stroke="rgba(255, 255, 255, 0.1)"
                strokeWidth="10"
                strokeLinecap="round"
              />
              <path
                d="M 16 72 A 56 56 0 0 1 128 72"
                fill="none"
                stroke={strokeColor}
                strokeWidth="10"
                strokeLinecap="round"
                strokeDasharray={circumference}
                strokeDashoffset={dashOffset}
                style={{
                  transition:
                    'stroke-dashoffset 0.45s cubic-bezier(0.16, 1, 0.3, 1), stroke 0.35s ease',
                  filter: `drop-shadow(0 0 10px ${strokeColor}99)`,
                }}
              />
              <foreignObject x="26" y="34" width="92" height="34">
                <div className={`text-center font-mono text-2xl font-bold leading-none ${textColor}`}>
                  <CountUp to={val} decimals={1} duration={0.45} />
                </div>
              </foreignObject>
              <text x="72" y="75" textAnchor="middle" className="fill-zinc-400 text-[9px] font-mono">
                OUT OF 100
              </text>
            </svg>
            <div className="flex w-full justify-between text-[10px] text-zinc-500 mt-0.5 font-mono px-1">
              <span>0 Low</span>
              <span>26 Mod</span>
              <span>51 High</span>
              <span>76 Crit</span>
            </div>
          </div>

          {showBreakdown && breakdown && (
            <div className="space-y-2 pt-2.5 border-t border-white/10 text-xs">
              {[
                {
                  label: 'Abnormal Probability (max 50)',
                  pts: breakdown.abnormal_probability_points,
                  max: 50,
                  color: 'bg-amber-400',
                  text: 'text-amber-300',
                },
                {
                  label: 'Sensor Deviation (max 25)',
                  pts: breakdown.sensor_deviation_points,
                  max: 25,
                  color: 'bg-emerald-400',
                  text: 'text-emerald-300',
                },
                {
                  label: 'Persistence Duration (max 25)',
                  pts: breakdown.duration_points,
                  max: 25,
                  color: 'bg-rose-400',
                  text: 'text-rose-300',
                },
              ].map((item) => (
                <div key={item.label} className="space-y-1">
                  <div className="flex justify-between gap-2">
                    <span className="text-zinc-400 text-[11px]">{item.label}</span>
                    <span className={`font-mono font-semibold text-[11px] ${item.text}`}>
                      {item.pts.toFixed(1)} pts
                    </span>
                  </div>
                  <div className="h-1.5 w-full rounded-full bg-white/10 overflow-hidden">
                    <div
                      className={`h-full rounded-full transition-all duration-300 ${item.color}`}
                      style={{ width: `${Math.min(100, (item.pts / item.max) * 100)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          )}

          <p className="text-[10px] text-amber-200/90 bg-amber-500/10 border border-amber-400/25 rounded-lg px-2.5 py-1.5 text-center leading-snug">
            {disclaimer || 'Model-Derived Research Indicator - Not an Industrial Safety Threshold.'}
          </p>
        </div>
      </SpotlightCard>
    </GlareHover>
  )
}
