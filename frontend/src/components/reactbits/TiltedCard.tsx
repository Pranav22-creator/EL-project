import React, { useRef } from 'react'
import { motion, useMotionValue, useSpring } from 'motion/react'

interface TiltedCardProps {
  children: React.ReactNode
  rotateAmplitude?: number
  scaleOnHover?: number
  className?: string
}

/**
 * React Bits TiltedCard — tactile 3D spring perspective tilt on pointer move.
 */
export const TiltedCard: React.FC<TiltedCardProps> = ({
  children,
  rotateAmplitude = 7,
  scaleOnHover = 1.02,
  className = '',
}) => {
  const ref = useRef<HTMLDivElement | null>(null)
  const rawRotateX = useMotionValue(0)
  const rawRotateY = useMotionValue(0)
  const rawScale = useMotionValue(1)

  const rotateX = useSpring(rawRotateX, { stiffness: 260, damping: 24, mass: 0.5 })
  const rotateY = useSpring(rawRotateY, { stiffness: 260, damping: 24, mass: 0.5 })
  const scale = useSpring(rawScale, { stiffness: 280, damping: 26 })

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const el = ref.current
    if (!el) return
    const rect = el.getBoundingClientRect()
    const ox = e.clientX - rect.left - rect.width / 2
    const oy = e.clientY - rect.top - rect.height / 2
    rawRotateX.set((-oy / (rect.height / 2)) * rotateAmplitude)
    rawRotateY.set((ox / (rect.width / 2)) * rotateAmplitude)
  }

  const handleMouseEnter = () => {
    rawScale.set(scaleOnHover)
  }

  const handleMouseLeave = () => {
    rawRotateX.set(0)
    rawRotateY.set(0)
    rawScale.set(1)
  }

  return (
    <div style={{ perspective: '900px' }} className={className}>
      <motion.div
        ref={ref}
        onMouseMove={handleMouseMove}
        onMouseEnter={handleMouseEnter}
        onMouseLeave={handleMouseLeave}
        style={{
          rotateX,
          rotateY,
          scale,
          transformStyle: 'preserve-3d',
        }}
        className="h-full will-change-transform"
      >
        {children}
      </motion.div>
    </div>
  )
}
