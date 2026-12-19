import React from 'react'
import { motion } from 'motion/react'

interface BlurTextProps {
  text: string
  delay?: number
  className?: string
  animateBy?: 'words' | 'letters'
}

/**
 * React Bits BlurText — staggered blur-to-focus reveal powered by motion/react.
 */
export const BlurText: React.FC<BlurTextProps> = ({
  text,
  delay = 45,
  className = '',
  animateBy = 'words',
}) => {
  const tokens = animateBy === 'words' ? text.split(' ') : Array.from(text)

  return (
    <span className={`inline-flex flex-wrap ${className}`}>
      {tokens.map((token, idx) => (
        <motion.span
          key={`${text}-${idx}`}
          initial={{ filter: 'blur(8px)', opacity: 0, y: 10 }}
          animate={{ filter: 'blur(0px)', opacity: 1, y: 0 }}
          transition={{
            duration: 0.42,
            delay: (idx * delay) / 1000,
            ease: [0.16, 1, 0.3, 1],
          }}
          className="inline-block will-change-[transform,filter,opacity]"
        >
          {token === ' ' ? '\u00A0' : token}
          {animateBy === 'words' && idx < tokens.length - 1 ? '\u00A0' : ''}
        </motion.span>
      ))}
    </span>
  )
}
