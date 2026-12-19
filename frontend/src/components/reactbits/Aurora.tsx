import React from 'react'

interface AuroraProps {
  colorStops?: [string, string, string]
  opacity?: number
  className?: string
}

/**
 * React Bits-inspired GPU-composited Aurora ambient backdrop.
 * Smoothly shifts colors when oil-well status transitions between NORMAL, WARNING, and CRITICAL.
 */
export const Aurora: React.FC<AuroraProps> = ({
  colorStops = ['#0ea5e9', '#10b981', '#6366f1'],
  opacity = 0.24,
  className = '',
}) => {
  const [c1, c2, c3] = colorStops

  return (
    <div
      aria-hidden="true"
      className={`pointer-events-none fixed inset-0 overflow-hidden z-0 ${className}`}
    >
      <div
        className="absolute -top-36 -left-24 h-[520px] w-[72vw] rounded-full blur-[120px] animate-aurora-drift transition-[background] duration-1000"
        style={{
          opacity,
          background: `radial-gradient(ellipse at center, ${c1} 0%, transparent 70%)`,
        }}
      />
      <div
        className="absolute -top-28 right-[-12%] h-[480px] w-[62vw] rounded-full blur-[130px] animate-aurora-drift-alt transition-[background] duration-1000"
        style={{
          opacity: opacity * 0.85,
          background: `radial-gradient(ellipse at center, ${c2} 0%, transparent 70%)`,
        }}
      />
      <div
        className="absolute top-[28%] left-[20%] h-[420px] w-[55vw] rounded-full blur-[140px] animate-aurora-drift transition-[background] duration-1000"
        style={{
          opacity: opacity * 0.5,
          background: `radial-gradient(ellipse at center, ${c3} 0%, transparent 72%)`,
        }}
      />
      {/* Soft vignette matching the active theme canvas */}
      <div
        className="absolute inset-0"
        style={{
          background:
            'linear-gradient(to bottom, transparent 0%, color-mix(in srgb, var(--bg-canvas) 62%, transparent) 58%, var(--bg-canvas) 100%)',
        }}
      />
    </div>
  )
}
