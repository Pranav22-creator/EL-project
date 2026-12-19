import React, { useRef, useState } from 'react'
import { motion } from 'motion/react'

interface AnimatedListProps<T> {
  items: T[]
  keyExtractor: (item: T, idx: number) => string
  renderItem: (item: T, idx: number) => React.ReactNode
  maxHeightClassName?: string
  emptyState?: React.ReactNode
  className?: string
}

/**
 * React Bits AnimatedList — staggered spring rows with smooth top/bottom scroll-edge fade masks.
 */
export function AnimatedList<T>({
  items,
  keyExtractor,
  renderItem,
  maxHeightClassName = 'max-h-60',
  emptyState,
  className = '',
}: AnimatedListProps<T>) {
  const scrollRef = useRef<HTMLDivElement | null>(null)
  const [topFade, setTopFade] = useState(0)
  const [bottomFade, setBottomFade] = useState(items.length > 3 ? 1 : 0)

  const handleScroll = () => {
    const el = scrollRef.current
    if (!el) return
    setTopFade(Math.min(1, el.scrollTop / 24))
    const remaining = el.scrollHeight - (el.scrollTop + el.clientHeight)
    setBottomFade(Math.min(1, remaining / 24))
  }

  if (items.length === 0) {
    return <>{emptyState || null}</>
  }

  return (
    <div className={`relative ${className}`}>
      <div
        ref={scrollRef}
        onScroll={handleScroll}
        className={`space-y-2 overflow-y-auto pr-1 ${maxHeightClassName}`}
      >
        {items.map((item, idx) => (
          <motion.div
            key={keyExtractor(item, idx)}
            initial={{ opacity: 0, y: 10, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            transition={{
              duration: 0.28,
              delay: Math.min(idx * 0.045, 0.25),
              ease: [0.16, 1, 0.3, 1],
            }}
          >
            {renderItem(item, idx)}
          </motion.div>
        ))}
      </div>

      {/* Edge fade masks */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute top-0 left-0 right-2 h-6 bg-gradient-to-b from-[var(--bg-panel-solid)] to-transparent transition-opacity"
        style={{ opacity: topFade }}
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute bottom-0 left-0 right-2 h-6 bg-gradient-to-t from-[var(--bg-panel-solid)] to-transparent transition-opacity"
        style={{ opacity: bottomFade }}
      />
    </div>
  )
}
