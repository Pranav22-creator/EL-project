import React from 'react'

export function StatusBadge({ status }: { status: string }) {
  const s = (status || 'NORMAL').toUpperCase()
  let cls = 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40'
  if (s === 'CRITICAL') {
    cls = 'bg-rose-500/20 text-rose-300 border-rose-500/50 animate-pulse'
  } else if (s === 'HIGH RISK') {
    cls = 'bg-orange-500/20 text-orange-300 border-orange-500/50'
  } else if (s === 'EARLY WARNING') {
    cls = 'bg-amber-500/20 text-amber-300 border-amber-500/50'
  } else if (s === 'DEVELOPING') {
    cls = 'bg-sky-500/20 text-sky-300 border-sky-500/50'
  }
  return (
    <span className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold border tracking-wide ${cls}`}>
      {s}
    </span>
  )
}

export function RiskBadge({ category }: { category: string }) {
  const c = (category || 'Low').toLowerCase()
  let cls = 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40'
  if (c === 'critical') cls = 'bg-rose-500/20 text-rose-300 border-rose-500/50'
  else if (c === 'high') cls = 'bg-orange-500/20 text-orange-300 border-orange-500/50'
  else if (c === 'moderate') cls = 'bg-amber-500/20 text-amber-300 border-amber-500/50'
  return (
    <span className={`inline-flex items-center px-2 py-0.5 rounded text-xs font-semibold border ${cls}`}>
      {category}
    </span>
  )
}

export function SplitBadge({ split }: { split: string }) {
  const s = (split || '').toLowerCase()
  if (s === 'test') {
    return (
      <span className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-semibold bg-amber-500/20 text-amber-300 border border-amber-500/40">
        UNSEEN TEST
      </span>
    )
  }
  if (s === 'val') {
    return (
      <span className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-semibold bg-sky-500/20 text-sky-300 border border-sky-500/40">
        VAL
      </span>
    )
  }
  return (
    <span className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-semibold bg-slate-700/60 text-slate-300 border border-slate-600">
      {s.toUpperCase() || 'OTHER'}
    </span>
  )
}

