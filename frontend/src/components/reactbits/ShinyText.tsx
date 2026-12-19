import React from 'react'

interface ShinyTextProps {
  text: string
  disabled?: boolean
  speed?: number
  className?: string
}

/**
 * React Bits ShinyText — glossy light-sweep shimmer effect for live badges & telemetry labels.
 */
export const ShinyText: React.FC<ShinyTextProps> = ({
  text,
  disabled = false,
  speed = 4.5,
  className = '',
}) => {
  return (
    <span
      className={`inline-block shiny-text ${
        disabled ? 'text-slate-400' : 'text-[#b5c7e0]/80 animate-shine'
      } ${className}`}
      style={
        disabled
          ? undefined
          : {
              backgroundImage:
                'linear-gradient(120deg, rgba(226, 232, 240, 0.5) 38%, rgba(255, 255, 255, 0.98) 50%, rgba(226, 232, 240, 0.5) 62%)',
              animationDuration: `${speed}s`,
            }
      }
    >
      {text}
    </span>
  )
}
