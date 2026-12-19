import React, { useEffect, useState } from 'react'

interface DecryptedTextProps {
  text: string
  speed?: number
  characters?: string
  className?: string
}

/**
 * React Bits DecryptedText — brief telemetry scramble-decode reveal when Well IDs change.
 */
export const DecryptedText: React.FC<DecryptedTextProps> = ({
  text,
  speed = 28,
  characters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-#',
  className = '',
}) => {
  const [display, setDisplay] = useState(text)

  useEffect(() => {
    let iteration = 0
    const len = text.length
    const timer = window.setInterval(() => {
      const next = text
        .split('')
        .map((char, idx) => {
          if (char === ' ' || char === '-' || char === '_') return char
          if (idx < iteration) return char
          return characters[Math.floor(Math.random() * characters.length)]
        })
        .join('')
      setDisplay(next)
      iteration += 0.65
      if (iteration >= len) {
        setDisplay(text)
        window.clearInterval(timer)
      }
    }, speed)

    return () => window.clearInterval(timer)
  }, [text, speed, characters])

  return <span className={className}>{display}</span>
}
