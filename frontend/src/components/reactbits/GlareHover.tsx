import React, { useState } from 'react'

interface GlareHoverProps {
  children: React.ReactNode
  glareColor?: string
  glareOpacity?: number
  glareAngle?: number
  transitionDuration?: number
  className?: string
}

/**
 * React Bits GlareHover — specular diagonal light reflection sweep on hover.
 */
export const GlareHover: React.FC<GlareHoverProps> = ({
  children,
  glareColor = 'rgba(255, 255, 255, 0.85)',
  glareOpacity = 0.2,
  glareAngle = -35,
  transitionDuration = 650,
  className = '',
}) => {
  const [hovered, setHovered] = useState(false)

  return (
    <div
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      className={`relative overflow-hidden ${className}`}
    >
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 z-20"
        style={{
          background: `linear-gradient(${glareAngle}deg, transparent 36%, ${glareColor} 50%, transparent 64%)`,
          opacity: hovered ? glareOpacity : 0,
          transform: hovered ? 'translateX(130%)' : 'translateX(-130%)',
          transition: `transform ${transitionDuration}ms cubic-bezier(0.16, 1, 0.3, 1), opacity ${Math.round(
            transitionDuration * 0.55
          )}ms ease`,
        }}
      />
      {children}
    </div>
  )
}
