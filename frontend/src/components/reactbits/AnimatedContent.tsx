import React from 'react'
import { motion } from 'motion/react'

interface AnimatedContentProps {
  children: React.ReactNode
  distance?: number
  direction?: 'vertical' | 'horizontal'
  delay?: number
  duration?: number
  scale?: number
  className?: string
}

/**
 * React Bits AnimatedContent — smooth entrance animation wrapper for dashboard panels & alerts.
 */
export const AnimatedContent: React.FC<AnimatedContentProps> = ({
  children,
  distance = 18,
  direction = 'vertical',
  delay = 0,
  duration = 0.45,
  scale = 0.985,
  className = '',
}) => {
  const initialOffset = direction === 'vertical' ? { y: distance, x: 0 } : { x: distance, y: 0 }

  return (
    <motion.div
      initial={{ opacity: 0, scale, ...initialOffset }}
      animate={{ opacity: 1, scale: 1, x: 0, y: 0 }}
      transition={{
        duration,
        delay,
        ease: [0.16, 1, 0.3, 1],
      }}
      className={className}
    >
      {children}
    </motion.div>
  )
}
