import React, { useRef, useState } from 'react'

interface MagnetProps {
  children: React.ReactNode
  padding?: number
  magnetStrength?: number
  disabled?: boolean
  className?: string
}

/**
 * React Bits Magnet — subtle magnetic pointer pull for buttons and interactive chips.
 */
export const Magnet: React.FC<MagnetProps> = ({
  children,
  padding = 24,
  magnetStrength = 4.5,
  disabled = false,
  className = '',
}) => {
  const ref = useRef<HTMLDivElement | null>(null)
  const [offset, setOffset] = useState({ x: 0, y: 0 })
  const [active, setActive] = useState(false)

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if (disabled || !ref.current) return
    const rect = ref.current.getBoundingClientRect()
    const cx = rect.left + rect.width / 2
    const cy = rect.top + rect.height / 2
    const dx = e.clientX - cx
    const dy = e.clientY - cy

    if (Math.abs(dx) < rect.width / 2 + padding && Math.abs(dy) < rect.height / 2 + padding) {
      setActive(true)
      setOffset({ x: dx / magnetStrength, y: dy / magnetStrength })
    } else {
      setActive(false)
      setOffset({ x: 0, y: 0 })
    }
  }

  const handleMouseLeave = () => {
    setActive(false)
    setOffset({ x: 0, y: 0 })
  }

  return (
    <div
      ref={ref}
      onMouseMove={handleMouseMove}
      onMouseLeave={handleMouseLeave}
      className={`inline-block ${className}`}
    >
      <div
        style={{
          transform: `translate3d(${offset.x}px, ${offset.y}px, 0)`,
          transition: active ? 'transform 0.14s ease-out' : 'transform 0.42s ease-out',
        }}
      >
        {children}
      </div>
    </div>
  )
}
