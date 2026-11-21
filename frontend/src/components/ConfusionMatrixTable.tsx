import React from 'react'

interface ConfusionMatrixTableProps {
  matrix: number[][]
  labels: { encoded_idx: number; class_id: number; class_name: string }[]
}

export function ConfusionMatrixTable({ matrix, labels }: ConfusionMatrixTableProps) {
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
                key={l.encoded_idx}
                className="p-2 text-center text-slate-300 border border-[#24324a] bg-[#0b1120] font-medium max-w-[110px]"
                title={l.class_name}
              >
                <div className="truncate">C{l.class_id}</div>
                <div className="text-[10px] text-slate-400 truncate font-normal">{l.class_name}</div>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, rIdx) => {
            const rowSum = row.reduce((a, b) => a + b, 0) || 1
            const lbl = labels[rIdx]
            return (
              <tr key={rIdx}>
                <td className="p-2 border border-[#24324a] bg-[#0f172a] font-medium text-slate-200 whitespace-nowrap">
                  <span className="text-sky-400 font-mono mr-1">C{lbl?.class_id}</span>
                  {lbl?.class_name}
                </td>
                {row.map((val, cIdx) => {
                  const ratio = val / rowSum
                  const isDiag = rIdx === cIdx
                  const bg = isDiag
                    ? `rgba(16, 185, 129, ${Math.max(0.08, ratio * 0.65)})`
                    : val > 0
                    ? `rgba(244, 63, 94, ${Math.max(0.1, ratio * 0.65)})`
                    : 'transparent'
                  return (
                    <td
                      key={cIdx}
                      className="p-2 text-center font-mono border border-[#24324a]"
                      style={{ backgroundColor: bg }}
                      title={`Actual ${lbl?.class_name} → Predicted ${labels[cIdx]?.class_name}: ${val} (${(ratio * 100).toFixed(1)}%)`}
                    >
                      <div className={val > 0 ? 'text-white font-semibold' : 'text-slate-600'}>
                        {val}
                      </div>
                      {val > 0 && (
                        <div className="text-[9px] text-slate-300">{(ratio * 100).toFixed(0)}%</div>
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
  )
}

