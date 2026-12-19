import React, { useEffect, useRef } from 'react'

interface ClickSparkProps {
  sparkColor?: string
  sparkSize?: number
  sparkRadius?: number
  sparkCount?: number
  duration?: number
  children: React.ReactNode
}

interface Spark {
  x: number
  y: number
  angle: number
  startTime: number
}

/**
 * React Bits ClickSpark — crisp radial spark feedback on pointer clicks.
 * Runs requestAnimationFrame only while sparks are active and respects reduced motion.
 */
export const ClickSpark: React.FC<ClickSparkProps> = ({
  sparkColor = '#38bdf8',
  sparkSize = 10,
  sparkRadius = 22,
  sparkCount = 8,
  duration = 420,
  children,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const sparksRef = useRef<Spark[]>([])
  const rafRef = useRef<number>(0)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const reducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches

    let width = 0
    let height = 0

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2)
      width = window.innerWidth
      height = window.innerHeight
      canvas.width = Math.floor(width * dpr)
      canvas.height = Math.floor(height * dpr)
      canvas.style.width = `${width}px`
      canvas.style.height = `${height}px`
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    }
    resize()

    const render = (now: number) => {
      ctx.clearRect(0, 0, width, height)
      sparksRef.current = sparksRef.current.filter((spark) => {
        const elapsed = now - spark.startTime
        if (elapsed >= duration) return false
        const progress = elapsed / duration
        const eased = progress * (2 - progress)
        const distance = eased * sparkRadius
        const lineLength = sparkSize * (1 - eased)

        const x1 = spark.x + distance * Math.cos(spark.angle)
        const y1 = spark.y + distance * Math.sin(spark.angle)
        const x2 = spark.x + (distance + lineLength) * Math.cos(spark.angle)
        const y2 = spark.y + (distance + lineLength) * Math.sin(spark.angle)

        ctx.strokeStyle = sparkColor
        ctx.globalAlpha = 1 - eased
        ctx.lineWidth = 2
        ctx.lineCap = 'round'
        ctx.beginPath()
        ctx.moveTo(x1, y1)
        ctx.lineTo(x2, y2)
        ctx.stroke()
        ctx.globalAlpha = 1
        return true
      })

      if (sparksRef.current.length > 0) {
        rafRef.current = requestAnimationFrame(render)
      } else {
        rafRef.current = 0
      }
    }

    const handlePointerDown = (e: PointerEvent) => {
      if (reducedMotion) return
      const now = performance.now()
      const next: Spark[] = Array.from({ length: sparkCount }, (_, i) => ({
        x: e.clientX,
        y: e.clientY,
        angle: (2 * Math.PI * i) / sparkCount,
        startTime: now,
      }))
      sparksRef.current.push(...next)
      if (rafRef.current === 0) {
        rafRef.current = requestAnimationFrame(render)
      }
    }

    window.addEventListener('resize', resize)
    window.addEventListener('pointerdown', handlePointerDown)

    return () => {
      if (rafRef.current) cancelAnimationFrame(rafRef.current)
      window.removeEventListener('resize', resize)
      window.removeEventListener('pointerdown', handlePointerDown)
    }
  }, [sparkColor, sparkSize, sparkRadius, sparkCount, duration])

  return (
    <>
      <canvas
        ref={canvasRef}
        aria-hidden="true"
        className="pointer-events-none fixed inset-0 z-[60]"
      />
      {children}
    </>
  )
}
