import React, { useEffect, useRef } from 'react'

interface SquaresProps {
  direction?: 'diagonal' | 'up' | 'down' | 'left' | 'right'
  speed?: number
  borderColor?: string
  squareSize?: number
  hoverFillColor?: string
  className?: string
}

/**
 * React Bits-inspired interactive animated geometric grid background.
 * Uses HiDPI scaling, positive modulo wrapping, and pauses when tab is hidden or motion reduced.
 */
export const Squares: React.FC<SquaresProps> = ({
  direction = 'diagonal',
  speed = 0.25,
  borderColor = 'rgba(56, 189, 248, 0.08)',
  squareSize = 48,
  hoverFillColor = 'rgba(56, 189, 248, 0.09)',
  className = '',
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const gridOffset = useRef({ x: 0, y: 0 })
  const hoveredCell = useRef<{ x: number; y: number } | null>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const reducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches

    let rafId = 0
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

    const posMod = (n: number, m: number) => ((n % m) + m) % m

    const renderFrame = () => {
      ctx.clearRect(0, 0, width, height)
      const ox = posMod(gridOffset.current.x, squareSize)
      const oy = posMod(gridOffset.current.y, squareSize)

      ctx.strokeStyle = borderColor
      ctx.lineWidth = 1

      for (let x = -ox; x < width + squareSize; x += squareSize) {
        const colIdx = Math.floor((x + ox) / squareSize)
        for (let y = -oy; y < height + squareSize; y += squareSize) {
          const rowIdx = Math.floor((y + oy) / squareSize)
          if (
            hoveredCell.current &&
            hoveredCell.current.x === colIdx &&
            hoveredCell.current.y === rowIdx
          ) {
            ctx.fillStyle = hoverFillColor
            ctx.fillRect(x, y, squareSize, squareSize)
          }
          ctx.strokeRect(x + 0.5, y + 0.5, squareSize, squareSize)
        }
      }
    }

    const step = () => {
      if (document.hidden) {
        rafId = 0
        return
      }
      renderFrame()
      if (!reducedMotion) {
        const eff = Math.max(speed, 0.05)
        switch (direction) {
          case 'right':
            gridOffset.current.x = posMod(gridOffset.current.x - eff, squareSize)
            break
          case 'left':
            gridOffset.current.x = posMod(gridOffset.current.x + eff, squareSize)
            break
          case 'up':
            gridOffset.current.y = posMod(gridOffset.current.y + eff, squareSize)
            break
          case 'down':
            gridOffset.current.y = posMod(gridOffset.current.y - eff, squareSize)
            break
          case 'diagonal':
          default:
            gridOffset.current.x = posMod(gridOffset.current.x - eff, squareSize)
            gridOffset.current.y = posMod(gridOffset.current.y - eff, squareSize)
            break
        }
        rafId = requestAnimationFrame(step)
      }
    }

    const onMouseMove = (e: MouseEvent) => {
      const ox = posMod(gridOffset.current.x, squareSize)
      const oy = posMod(gridOffset.current.y, squareSize)
      hoveredCell.current = {
        x: Math.floor((e.clientX + ox) / squareSize),
        y: Math.floor((e.clientY + oy) / squareSize),
      }
      if (reducedMotion) renderFrame()
    }

    const onMouseLeave = () => {
      hoveredCell.current = null
      if (reducedMotion) renderFrame()
    }

    const onVisibilityChange = () => {
      if (!document.hidden && !reducedMotion && rafId === 0) {
        rafId = requestAnimationFrame(step)
      }
    }

    resize()
    renderFrame()
    if (!reducedMotion) {
      rafId = requestAnimationFrame(step)
    }

    window.addEventListener('resize', resize)
    window.addEventListener('mousemove', onMouseMove)
    window.addEventListener('mouseleave', onMouseLeave)
    document.addEventListener('visibilitychange', onVisibilityChange)

    return () => {
      if (rafId) cancelAnimationFrame(rafId)
      window.removeEventListener('resize', resize)
      window.removeEventListener('mousemove', onMouseMove)
      window.removeEventListener('mouseleave', onMouseLeave)
      document.removeEventListener('visibilitychange', onVisibilityChange)
    }
  }, [direction, speed, borderColor, squareSize, hoverFillColor])

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className={`pointer-events-none fixed inset-0 z-0 opacity-80 ${className}`}
    />
  )
}
