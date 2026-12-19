export function StatusBadge({ status }: { status: string }) {
  const s = (status || 'NORMAL').toUpperCase()
  let style =
    'bg-emerald-500/15 text-emerald-300 border-emerald-400/35 shadow-[0_0_12px_rgba(16,185,129,0.18)]'
  let dot = 'bg-emerald-400'
  if (s === 'CRITICAL') {
    style =
      'bg-rose-500/20 text-rose-200 border-rose-400/50 shadow-[0_0_16px_rgba(244,63,94,0.32)]'
    dot = 'bg-rose-400 animate-ping'
  } else if (s === 'WARNING') {
    style =
      'bg-amber-500/20 text-amber-200 border-amber-400/45 shadow-[0_0_14px_rgba(245,158,11,0.22)]'
    dot = 'bg-amber-400'
  }

  return (
    <span
      className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-semibold tracking-wide border whitespace-nowrap ${style}`}
    >
      <span className="relative flex h-2 w-2">
        {s === 'CRITICAL' && (
          <span className="absolute inline-flex h-full w-full rounded-full bg-rose-400 opacity-75 animate-ping" />
        )}
        <span className={`relative inline-flex rounded-full h-2 w-2 ${dot.replace(' animate-ping', '')}`} />
      </span>
      {s}
    </span>
  )
}

export function RiskBadge({ category }: { category: string }) {
  const c = (category || 'Low Risk').toLowerCase()
  let style = 'bg-emerald-500/15 text-emerald-300 border-emerald-400/35'
  if (c.includes('critical')) style = 'bg-rose-500/20 text-rose-200 border-rose-400/50'
  else if (c.includes('high')) style = 'bg-orange-500/20 text-orange-200 border-orange-400/45'
  else if (c.includes('moderate')) style = 'bg-amber-500/20 text-amber-200 border-amber-400/45'
  return (
    <span
      className={`inline-flex items-center px-2.5 py-0.5 rounded-lg text-[11px] font-semibold border whitespace-nowrap ${style}`}
    >
      {category}
    </span>
  )
}
