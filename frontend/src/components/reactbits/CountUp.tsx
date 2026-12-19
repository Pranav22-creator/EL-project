import React, { useEffect, useRef } from 'react'
import { useMotionValue, useSpring } from 'motion/react'

interface CountUpProps {
  to: number
  from?: number
  decimals?: number
  duration?: number
  prefix?: string
  suffix?: string
  separator?: string
  className?: string
}

/**
 * React Bits CountUp — smooth spring interpolation from previous value to target value.
 * Writes strictly through the DOM ref so React re-renders never overwrite mid-spring frames.
 */
export const CountUp: React.FC<CountUpProps> = ({
  to,
  from,
  decimals = 0,
  duration = 0.7,
  prefix = '',
  suffix = '',
  separator = ',',
  className = '',
}) => {
  const ref = useRef<HTMLSpanElement | null>(null)
  const safeTo = Number.isFinite(to) ? to : 0
  const initialVal = from !== undefined && Number.isFinite(from) ? from : safeTo
  const motionVal = useMotionValue(initialVal)

  const stiffness = Math.max(40, Math.round(180 / Math.max(duration, 0.2)))
  const damping = Math.max(14, Math.round(2 * Math.sqrt(stiffness) * 0.92))
  const springVal = useSpring(motionVal, { stiffness, damping })

  const formatValue = (v: number) => {
    const safe = Number.isFinite(v) ? v : 0
    const fixed = safe.toFixed(decimals)
    if (!separator) return `${prefix}${fixed}${suffix}`
    const [intPart, decPart] = fixed.split('.')
    const withSep = intPart.replace(/\B(?=(\d{3})+(?!\d))/g, separator)
    return `${prefix}${decPart !== undefined ? `${withSep}.${decPart}` : withSep}${suffix}`
  }

  const formatRef = useRef(formatValue)
  formatRef.current = formatValue

  useEffect(() => {
    const reduced =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches

    if (reduced) {
      motionVal.jump(safeTo)
      if (ref.current) ref.current.textContent = formatRef.current(safeTo)
      return
    }
    motionVal.set(safeTo)
  }, [safeTo, motionVal])

  useEffect(() => {
    if (ref.current) {
      ref.current.textContent = formatRef.current(springVal.get())
    }
  }, [decimals, prefix, suffix, separator, springVal])

  useEffect(() => {
    const unsub = springVal.on('change', (latest) => {
      if (ref.current) {
        ref.current.textContent = formatRef.current(latest)
      }
    })
    return () => unsub()
  }, [springVal])

  return <span ref={ref} className={className} />
}
