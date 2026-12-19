import React from 'react'

interface GradientTextProps {
  children: React.ReactNode
  className?: string
  colors?: string[]
  animationSpeed?: number
}

/**
 * React Bits GradientText — flowing multi-stop gradient typography.
 */
export const GradientText: React.FC<GradientTextProps> = ({
  children,
  className = '',
  colors = ['#38bdf8', '#2dd4bf', '#818cf8', '#38bdf8'],
  animationSpeed = 7,
}) => {
  return (
    <span
      className={`inline-block bg-clip-text text-transparent animate-gradient ${className}`}
      style={{
        backgroundImage: `linear-gradient(90deg, ${colors.join(', ')})`,
        backgroundSize: '300% 100%',
        animationDuration: `${animationSpeed}s`,
      }}
    >
      {children}
    </span>
  )
}
