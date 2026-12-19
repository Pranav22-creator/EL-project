import React from 'react'

interface ConfusionMatrixProps {
  matrix: number[][]
  labels: { class_id: number; class_name: string }[]
}

export function ConfusionMatrix({ matrix, labels }: ConfusionMatrixProps) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-xs border-collapse">
        <thead>
          <tr>
            <th className="p-2 text-left text-slate-400 border border-[#24324a] bg-[#0b1120]">
              Actual \ Predicted
            </th>
            {labels.map((l) => (
              <th
                key={l.class_id}
                className="p-2 text-center text-slate-300 border border-[#24324a] bg-[#0b1120] font-medium max-w-[100px]"
                title={l.class_name}
              >
                <div className="font-mono">C{l.class_id}</div>
                <div className="text-[10px] text-slate-400 truncate font-normal">{l.class_name}</div>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, r) => {
            const total = row.reduce((a, b) => a + b, 0) || 1
            const rowLbl = labels[r]
            return (
              <tr key={r}>
                <td className="p-2 border border-[#24324a] bg-[#0f172a] font-medium text-slate-200 whitespace-nowrap">
                  <span className="font-mono text-sky-400 mr-1.5">C{rowLbl?.class_id}</span>
                  {rowLbl?.class_name}
                </td>
                {row.map((val, c) => {
                  const pct = val / total
                  const bg =
                    r === c
                      ? `rgba(16, 185, 129, ${Math.max(0.08, pct * 0.65)})`
                      : val > 0
                      ? `rgba(244, 63, 94, ${Math.max(0.1, pct * 0.65)})`
                      : 'transparent'
                  return (
                    <td
                      key={c}
                      className="p-2 text-center font-mono border border-[#24324a]"
                      style={{ backgroundColor: bg }}
                    >
                      <span className={val > 0 ? 'text-white font-semibold' : 'text-slate-600'}>
                        {val}
                      </span>
                    </td>
                  )
                })}
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
