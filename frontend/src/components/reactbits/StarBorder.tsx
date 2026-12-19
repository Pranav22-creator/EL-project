import React from 'react'

type StarBorderProps<T extends React.ElementType = 'button'> = {
  as?: T
  className?: string
  innerClassName?: string
  color?: string
  speed?: string
  thickness?: number
  style?: React.CSSProperties
  children: React.ReactNode
} & Omit<React.ComponentPropsWithoutRef<T>, 'as' | 'className' | 'children' | 'style'>

/**
 * React Bits StarBorder — animated rotating starlight border for primary actions.
 */
export function StarBorder<T extends React.ElementType = 'button'>({
  as,
  className = '',
  innerClassName = '',
  color = '#38bdf8',
  speed = '4.5s',
  thickness = 1.5,
  style,
  children,
  ...rest
}: StarBorderProps<T>) {
  const Component = (as || 'button') as React.ElementType
  const defaultType = Component === 'button' && !('type' in rest) ? { type: 'button' } : {}

  return (
    <Component
      {...defaultType}
      className={`relative inline-block overflow-hidden rounded-xl ${className}`}
      style={{ padding: `${thickness}px`, ...style }}
      {...rest}
    >
      <div
        aria-hidden="true"
        className="pointer-events-none absolute w-[300%] h-[60%] opacity-80 bottom-[-14px] right-[-250%] rounded-full animate-star-movement-bottom"
        style={{
          background: `radial-gradient(circle, ${color}, transparent 14%)`,
          animationDuration: speed,
        }}
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute w-[300%] h-[60%] opacity-80 top-[-14px] left-[-250%] rounded-full animate-star-movement-top"
        style={{
          background: `radial-gradient(circle, ${color}, transparent 14%)`,
          animationDuration: speed,
        }}
      />
      <div
        className={`relative z-10 flex items-center justify-center gap-1.5 rounded-[10px] border border-white/15 px-3.5 py-1.5 text-xs font-semibold text-white transition hover:brightness-110 ${innerClassName}`}
        style={{
          background: 'linear-gradient(to bottom, var(--bg-card-top), var(--bg-panel-solid))',
        }}
      >
        {children}
      </div>
    </Component>
  )
}
