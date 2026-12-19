import React from 'react'
import { motion } from 'motion/react'

interface SplitTextProps {
  text: string
  delay?: number
  className?: string
  splitBy?: 'chars' | 'words'
}

/**
 * React Bits SplitText — crisp spring-staggered character or word reveal for hero headings.
 */
export const SplitText: React.FC<SplitTextProps> = ({
  text,
  delay = 22,
  className = '',
  splitBy = 'words',
}) => {
  const parts = splitBy === 'words' ? text.split(' ') : Array.from(text)

  return (
    <span className={`inline-flex flex-wrap ${className}`}>
      {parts.map((part, idx) => (
        <span key={`${text}-${idx}`} className="inline-block overflow-hidden">
          <motion.span
            initial={{ y: '105%', opacity: 0 }}
            animate={{ y: '0%', opacity: 1 }}
            transition={{
              duration: 0.45,
              delay: (idx * delay) / 1000,
              ease: [0.16, 1, 0.3, 1],
            }}
            className="inline-block will-change-transform"
          >
            {part === ' ' ? '\u00A0' : part}
            {splitBy === 'words' && idx < parts.length - 1 ? '\u00A0' : ''}
          </motion.span>
        </span>
      ))}
    </span>
  )
}
