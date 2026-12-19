import React from 'react'

export function StatusBadge({ status }: { status: string }) {
  const s = (status || 'NORMAL').toUpperCase()
  let style = 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40'
  if (s === 'CRITICAL') {
    style = 'bg-rose-500/20 text-rose-300 border-rose-500/50 animate-pulse'
  } else if (s === 'WARNING') {
    style = 'bg-amber-500/20 text-amber-300 border-amber-500/50'
  }
  return (
    <span className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold border ${style}`}>
      {s}
    </span>
  )
}

export function RiskBadge({ category }: { category: string }) {
  const c = (category || 'Low Risk').toLowerCase()
  let style = 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40'
  if (c.includes('critical')) style = 'bg-rose-500/20 text-rose-300 border-rose-500/50'
  else if (c.includes('high')) style = 'bg-orange-500/20 text-orange-300 border-orange-500/50'
  else if (c.includes('moderate')) style = 'bg-amber-500/20 text-amber-300 border-amber-500/50'
  return (
    <span className={`inline-flex items-center px-2.5 py-0.5 rounded text-xs font-semibold border ${style}`}>
      {category}
    </span>
  )
}
