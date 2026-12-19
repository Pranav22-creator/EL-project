import React, { useRef, useState } from 'react'
import {
  AnimatePresence,
  motion,
  useMotionValue,
  useSpring,
  useTransform,
  type MotionValue,
} from 'motion/react'

export interface DockItemConfig {
  id: string
  label: string
  icon: React.ReactNode
  onClick: () => void
  active?: boolean
  accentClassName?: string
  dividerBefore?: boolean
}

interface DockProps {
  items: DockItemConfig[]
  baseItemSize?: number
  magnification?: number
  distance?: number
  className?: string
}

interface DockIconProps {
  item: DockItemConfig
  mouseX: MotionValue<number>
  baseItemSize: number
  magnification: number
  distance: number
}

const DockIcon: React.FC<DockIconProps> = ({
  item,
  mouseX,
  baseItemSize,
  magnification,
  distance,
}) => {
  const ref = useRef<HTMLButtonElement | null>(null)
  const [hovered, setHovered] = useState(false)

  const mouseDistance = useTransform(mouseX, (val: number) => {
    const bounds = ref.current?.getBoundingClientRect() ?? { x: 0, width: baseItemSize }
    return val - bounds.x - bounds.width / 2
  })

  const targetSize = useTransform(
    mouseDistance,
    [-distance, 0, distance],
    [baseItemSize, magnification, baseItemSize]
  )
  const size = useSpring(targetSize, { mass: 0.12, stiffness: 200, damping: 16 })

  return (
    <div className="relative flex items-center">
      {item.dividerBefore && (
        <div className="h-8 w-px bg-white/15 mx-1.5" aria-hidden="true" />
      )}
      <div className="relative flex flex-col items-center">
        <AnimatePresence>
          {hovered && (
            <motion.div
              initial={{ opacity: 0, y: 6, scale: 0.94 }}
              animate={{ opacity: 1, y: -10, scale: 1 }}
              exit={{ opacity: 0, y: 4, scale: 0.94 }}
              transition={{ duration: 0.14 }}
              className="pointer-events-none absolute -top-9 whitespace-nowrap rounded-lg px-2.5 py-1 text-[11px] font-medium text-white shadow-lg backdrop-blur-md"
              style={{
                background: 'var(--bg-panel-solid)',
                border: '1px solid var(--border-card-hover)',
              }}
            >
              {item.label}
            </motion.div>
          )}
        </AnimatePresence>

        <motion.button
          ref={ref}
          type="button"
          style={{
            width: size,
            height: size,
            ...(item.active
              ? {
                  background: 'var(--accent-soft)',
                  borderColor: 'var(--border-card-hover)',
                  color: 'var(--accent-bright)',
                  boxShadow: '0 0 22px var(--accent-glow)',
                }
              : {}),
          }}
          onClick={() => {
            setHovered(false)
            item.onClick()
          }}
          onMouseEnter={() => setHovered(true)}
          onMouseLeave={() => setHovered(false)}
          onFocus={() => setHovered(true)}
          onBlur={() => setHovered(false)}
          aria-label={item.label}
          className={`flex items-center justify-center rounded-2xl border transition-colors ${
            item.active
              ? ''
              : item.accentClassName
              ? item.accentClassName
              : 'border-white/10 bg-white/[0.04] text-zinc-300 hover:border-white/25 hover:text-white'
          }`}
        >
          {item.icon}
        </motion.button>

        <span
          aria-hidden="true"
          className={`mt-1 h-1 w-1 rounded-full transition-opacity duration-200 ${
            item.active ? 'opacity-100' : 'opacity-0'
          }`}
          style={{
            background: 'var(--accent-bright)',
            boxShadow: '0 0 8px var(--accent-bright)',
          }}
        />
      </div>
    </div>
  )
}

/**
 * React Bits Dock — floating macOS-style spring magnification navigation dock.
 */
export const Dock: React.FC<DockProps> = ({
  items,
  baseItemSize = 46,
  magnification = 66,
  distance = 140,
  className = '',
}) => {
  const mouseX = useMotionValue(Infinity)

  return (
    <div
      className={`fixed bottom-4 left-1/2 -translate-x-1/2 z-50 max-w-[calc(100vw-1.5rem)] ${className}`}
      onMouseMove={(e) => mouseX.set(e.clientX)}
      onMouseLeave={() => mouseX.set(Infinity)}
    >
      <div className="theme-dock-shell flex items-end gap-2 overflow-x-auto sm:overflow-visible rounded-3xl px-3 pt-2.5 pb-1.5 backdrop-blur-2xl">
        {items.map((item) => (
          <DockIcon
            key={item.id}
            item={item}
            mouseX={mouseX}
            baseItemSize={baseItemSize}
            magnification={magnification}
            distance={distance}
          />
        ))}
      </div>
    </div>
  )
}
