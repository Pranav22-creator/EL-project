import { useState } from 'react'

interface ConfusionMatrixProps {
  matrix: number[][]
  labels: { class_id: number; class_name: string }[]
}

export function ConfusionMatrix({ matrix, labels }: ConfusionMatrixProps) {
  const [hovered, setHovered] = useState<{
    actual: string
    predicted: string
    count: number
    pct: number
    isDiag: boolean
  } | null>(null)

  return (
    <div className="space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
        <div className="text-zinc-400">
          {hovered ? (
            <span>
              Actual <strong className="text-white">{hovered.actual}</strong> → Predicted{' '}
              <strong className={hovered.isDiag ? 'text-emerald-300' : 'text-rose-300'}>
                {hovered.predicted}
              </strong>
              :{' '}
              <strong className="font-mono text-white">{hovered.count.toLocaleString()}</strong>{' '}
              <span className="font-mono text-zinc-400">({hovered.pct.toFixed(1)}% of row)</span>
            </span>
          ) : (
            <span>Hover any cell to inspect exact row percentage and misclassification count.</span>
          )}
        </div>
        <div className="flex items-center gap-3 text-[10px] text-zinc-400">
          <span className="inline-flex items-center gap-1">
            <span className="h-2.5 w-2.5 rounded-sm bg-emerald-500/65" /> Correct (Diagonal)
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2.5 w-2.5 rounded-sm bg-rose-500/65" /> Misclassified
          </span>
        </div>
      </div>

      <div className="overflow-x-auto rounded-xl border border-white/10 bg-black/40">
        <table className="w-full text-xs border-collapse">
          <thead>
            <tr>
              <th
                className="sticky left-0 z-10 p-2.5 text-left text-zinc-400 border-b border-r border-white/10 whitespace-nowrap"
                style={{ background: 'var(--bg-panel-solid)' }}
              >
                Actual \ Predicted
              </th>
              {labels.map((l) => (
                <th
                  key={l.class_id}
                  className="p-2 text-center text-zinc-300 border-b border-r last:border-r-0 border-white/10 font-medium min-w-[66px] max-w-[100px]"
                  style={{ background: 'var(--bg-panel-solid)' }}
                  title={l.class_name}
                >
                  <div className="font-mono theme-accent-text">C{l.class_id}</div>
                  <div className="text-[10px] text-zinc-400 truncate font-normal">
                    {l.class_name}
                  </div>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, r) => {
              const total = row.reduce((a, b) => a + b, 0) || 1
              const rowLbl = labels[r]
              return (
                <tr key={r} className="hover:bg-white/[0.025] transition-colors">
                  <td
                    className="sticky left-0 z-10 p-2 border-b border-r border-white/10 font-medium text-zinc-200 whitespace-nowrap"
                    style={{ background: 'var(--bg-panel-solid)' }}
                  >
                    <span className="font-mono theme-accent-text mr-1.5">C{rowLbl?.class_id}</span>
                    {rowLbl?.class_name}
                  </td>
                  {row.map((val, c) => {
                    const pct = val / total
                    const isDiag = r === c
                    const bg = isDiag
                      ? `rgba(16, 185, 129, ${Math.max(0.09, pct * 0.65)})`
                      : val > 0
                      ? `rgba(244, 63, 94, ${Math.max(0.1, pct * 0.62)})`
                      : 'transparent'
                    return (
                      <td
                        key={c}
                        onMouseEnter={() =>
                          setHovered({
                            actual: `C${rowLbl?.class_id} ${rowLbl?.class_name}`,
                            predicted: `C${labels[c]?.class_id} ${labels[c]?.class_name}`,
                            count: val,
                            pct: pct * 100,
                            isDiag,
                          })
                        }
                        onMouseLeave={() => setHovered(null)}
                        className="p-2 text-center font-mono border-b border-r last:border-r-0 border-white/[0.06] hover:ring-1 hover:ring-amber-400/70 cursor-default"
                        style={{ backgroundColor: bg }}
                      >
                        <div className={val > 0 ? 'text-white font-semibold' : 'text-zinc-700'}>
                          {val}
                        </div>
                        {val > 0 && (
                          <div className="text-[9px] text-zinc-200/80">
                            {(pct * 100).toFixed(0)}%
                          </div>
                        )}
                      </td>
                    )
                  })}
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}
