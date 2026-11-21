import React from 'react'
import { Layers } from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { ReplayResponse } from '../types/api'
import { RiskGauge } from '../components/RiskGauge'
import { StatusBadge } from '../components/StatusBadge'

interface EventClassificationPageProps {
  replay: ReplayResponse | null
  windowIdx: number
}

export function EventClassificationPage({ replay, windowIdx }: EventClassificationPageProps) {
  if (!replay) {
    return <div className="p-8 text-slate-400">Load a recording to view real XGBoost class probabilities.</div>
  }

  const cur = replay.windows[windowIdx]
  const probData = cur.class_probabilities.map((cp) => ({
    name: `C${cp.class_id} ${cp.class_name}`,
    shortName: cp.class_name,
    classId: cp.class_id,
    pct: Number((cp.probability * 100).toFixed(2)),
  }))

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* Primary Prediction Summary */}
        <div className="lg:col-span-2 bg-[#111827] border border-[#24324a] rounded-xl p-5 flex flex-col justify-between">
          <div className="flex items-start justify-between gap-4">
            <div>
              <div className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                <Layers className="w-4 h-4 text-sky-400" />
                XGBoost Supervised Multiclass Classification
              </div>
              <h2 className="text-2xl font-bold text-white mt-2">{cur.predicted_event}</h2>
              <p className="text-xs text-slate-400 mt-1 font-mono">
                Window #{cur.window_idx + 1} · {cur.window_start.slice(11, 19)} → {cur.window_end.slice(11, 19)}
              </p>
            </div>
            <StatusBadge status={cur.warning_status} />
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mt-5 pt-4 border-t border-slate-800">
            <div className="bg-[#0b1120] border border-[#1e293b] rounded-lg p-3">
              <div className="text-[10px] text-slate-400 uppercase">Model Confidence</div>
              <div className="text-xl font-mono font-bold text-sky-300 mt-0.5">
                {(cur.confidence * 100).toFixed(1)}%
              </div>
            </div>
            <div className="bg-[#0b1120] border border-[#1e293b] rounded-lg p-3">
              <div className="text-[10px] text-slate-400 uppercase">Abnormal Prob</div>
              <div className="text-xl font-mono font-bold text-amber-300 mt-0.5">
                {(cur.abnormal_probability * 100).toFixed(1)}%
              </div>
            </div>
            <div className="bg-[#0b1120] border border-[#1e293b] rounded-lg p-3">
              <div className="text-[10px] text-slate-400 uppercase">Sensor Deviation</div>
              <div className="text-xl font-mono font-bold text-teal-300 mt-0.5">
                {(cur.sensor_deviation_score * 100).toFixed(1)}%
              </div>
            </div>
            <div className="bg-[#0b1120] border border-[#1e293b] rounded-lg p-3">
              <div className="text-[10px] text-slate-400 uppercase">Actual 3W Label</div>
              <div className="text-xs font-semibold text-white mt-1 leading-tight">
                {cur.actual_class_name}
              </div>
              <div className="text-[10px] font-mono text-slate-400">
                Raw code: {cur.actual_raw_label}
              </div>
            </div>
          </div>

          <div className="mt-4 text-xs text-slate-400 bg-[#0b1120] border border-[#1e293b] rounded-lg p-3">
            <strong className="text-slate-200">Metric Distinction:</strong>{' '}
            <em>Model Confidence</em> is the highest XGBoost class probability;{' '}
            <em>Abnormal Probability</em> is 1 − P(Normal);{' '}
            <em>Risk Score (0–100)</em> combines abnormal probability, causal sensor deviation, and temporal persistence.
          </div>
        </div>

        {/* Risk Score Card */}
        <RiskGauge
          score={cur.risk_score}
          category={cur.risk_category}
          components={cur.risk_components}
          disclaimer={cur.risk_disclaimer}
        />
      </div>

      {/* Full Class Probability Distribution */}
      <div className="bg-[#111827] border border-[#24324a] rounded-xl p-5">
        <h3 className="text-sm font-semibold text-white mb-1">
          Full XGBoost Class Probability Distribution (Live Inference Output)
        </h3>
        <p className="text-xs text-slate-400 mb-4">
          Every probability below comes directly from the saved XGBoost classifier on the current real sensor window
        </p>

        <div className="grid grid-cols-1 xl:grid-cols-2 gap-6 items-center">
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={probData}
                layout="vertical"
                margin={{ top: 5, right: 24, left: 20, bottom: 5 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                <XAxis type="number" domain={[0, 100]} stroke="#64748b" tick={{ fontSize: 10 }} />
                <YAxis
                  type="category"
                  dataKey="shortName"
                  width={150}
                  stroke="#94a3b8"
                  tick={{ fontSize: 11 }}
                />
                <Tooltip
                  formatter={(v: number) => [`${v}%`, 'Probability']}
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }}
                />
                <Bar dataKey="pct" radius={[0, 4, 4, 0]} isAnimationActive={false}>
                  {probData.map((entry, i) => (
                    <Cell
                      key={entry.classId}
                      fill={
                        i === 0
                          ? entry.classId === 0
                            ? '#10b981'
                            : '#f43f5e'
                          : '#38bdf8'
                      }
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 text-left">Class ID</th>
                  <th className="py-2 text-left">Event Class</th>
                  <th className="py-2 text-right">Probability</th>
                </tr>
              </thead>
              <tbody>
                {cur.class_probabilities.map((cp, idx) => (
                  <tr
                    key={cp.class_id}
                    className={`border-b border-slate-800/60 ${
                      idx === 0 ? 'bg-sky-500/10 text-white font-semibold' : 'text-slate-300'
                    }`}
                  >
                    <td className="py-2 font-mono">C{cp.class_id}</td>
                    <td className="py-2">{cp.class_name}</td>
                    <td className="py-2 text-right font-mono">
                      {(cp.probability * 100).toFixed(2)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  )
}

