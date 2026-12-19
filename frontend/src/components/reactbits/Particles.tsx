import React, { useEffect, useRef } from 'react'

interface ParticlesProps {
  particleCount?: number
  particleColor?: string
  speed?: number
  className?: string
}

interface Particle {
  x: number
  y: number
  vx: number
  vy: number
  r: number
  alpha: number
}

/**
 * React Bits Particles — lightweight floating ambient dust/spark canvas.
 * Pauses automatically when tab is hidden or prefers-reduced-motion is enabled.
 */
export const Particles: React.FC<ParticlesProps> = ({
  particleCount = 42,
  particleColor = '#f59e0b',
  speed = 0.25,
  className = '',
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const reducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    if (reducedMotion) return

    let width = 0
    let height = 0
    let rafId = 0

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

    const particles: Particle[] = Array.from({ length: particleCount }, () => ({
      x: Math.random() * width,
      y: Math.random() * height,
      vx: (Math.random() - 0.5) * speed * 1.4,
      vy: (Math.random() - 0.5) * speed * 1.1 - speed * 0.25,
      r: 0.9 + Math.random() * 1.9,
      alpha: 0.14 + Math.random() * 0.34,
    }))

    const draw = () => {
      if (document.hidden) {
        rafId = 0
        return
      }
      ctx.clearRect(0, 0, width, height)
      ctx.fillStyle = particleColor

      for (const p of particles) {
        p.x += p.vx
        p.y += p.vy
        if (p.x < -8) p.x = width + 8
        if (p.x > width + 8) p.x = -8
        if (p.y < -8) p.y = height + 8
        if (p.y > height + 8) p.y = -8

        ctx.globalAlpha = p.alpha
        ctx.beginPath()
        ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2)
        ctx.fill()
      }
      ctx.globalAlpha = 1
      rafId = requestAnimationFrame(draw)
    }

    const onVisibility = () => {
      if (!document.hidden && rafId === 0) {
        rafId = requestAnimationFrame(draw)
      }
    }

    rafId = requestAnimationFrame(draw)
    window.addEventListener('resize', resize)
    document.addEventListener('visibilitychange', onVisibility)

    return () => {
      if (rafId) cancelAnimationFrame(rafId)
      window.removeEventListener('resize', resize)
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }, [particleCount, particleColor, speed])

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className={`pointer-events-none fixed inset-0 z-0 opacity-75 ${className}`}
    />
  )
}
