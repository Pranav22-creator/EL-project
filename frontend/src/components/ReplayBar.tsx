import React from 'react'
import { Pause, Play, RotateCcw } from 'lucide-react'
import type { RecordingItem, ReplayResponse, WellItem } from '../types/api'

interface ReplayBarProps {
  wells: WellItem[]
  recordings: RecordingItem[]
  selectedWell: string
  selectedRecording: string
  onSelectWell: (wellId: string) => void
  onSelectRecording: (recId: string) => void
  replay: ReplayResponse | null
  loading: boolean
  windowIdx: number
  onSeek: (idx: number) => void
  isPlaying: boolean
  onPlay: () => void
  onPause: () => void
  onReset: () => void
  speed: number
  onSpeed: (s: number) => void
}

const SPEEDS = [0.5, 1, 2, 5]

export function ReplayBar({
  wells,
  recordings,
  selectedWell,
  selectedRecording,
  onSelectWell,
  onSelectRecording,
  replay,
  loading,
  windowIdx,
  onSeek,
  isPlaying,
  onPlay,
  onPause,
  onReset,
  speed,
  onSpeed,
}: ReplayBarProps) {
  const maxIdx = replay ? Math.max(0, replay.num_windows - 1) : 0
  const curWin = replay?.windows[windowIdx]

  return (
    <div className="bg-[#111827] border-b border-[#24324a] px-5 py-3 space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        {/* Well & Recording Selectors */}
        <div className="flex flex-wrap items-center gap-2.5">
          <label className="text-xs text-slate-400 font-medium">Well:</label>
          <select
            aria-label="Select Oil Well"
            value={selectedWell}
            onChange={(e) => onSelectWell(e.target.value)}
            className="bg-[#0b1120] border border-[#334155] rounded-lg px-2.5 py-1.5 text-xs text-white focus:outline-none focus:border-sky-400"
          >
            {wells.map((w) => (
              <option key={w.well_id} value={w.well_id}>
                {w.well_id} ({w.split === 'test' ? 'Unseen Test Well' : 'Training Well'} · {w.num_recordings} recs)
              </option>
            ))}
          </select>

          <label className="text-xs text-slate-400 font-medium ml-1">Recording:</label>
          <select
            aria-label="Select Recording"
            value={selectedRecording}
            onChange={(e) => onSelectRecording(e.target.value)}
            className="bg-[#0b1120] border border-[#334155] rounded-lg px-2.5 py-1.5 text-xs text-white max-w-sm truncate focus:outline-none focus:border-sky-400"
          >
            {recordings.map((r) => (
              <option key={r.recording_id} value={r.recording_id}>
                {r.recording_id} - {r.dominant_event_name}
                {r.lead_time_eligible ? ' (Lead Time Available)' : ''}
              </option>
            ))}
          </select>
        </div>

        {/* Simple Replay Controls: Play, Pause, Reset, Speed */}
        <div className="flex items-center gap-2">
          {!isPlaying ? (
            <button
              onClick={onPlay}
              disabled={!replay || loading}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 text-xs font-semibold disabled:opacity-40 transition"
            >
              <Play className="w-3.5 h-3.5" />
              Play
            </button>
          ) : (
            <button
              onClick={onPause}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-amber-500/20 border border-amber-500/50 text-amber-300 hover:bg-amber-500/30 text-xs font-semibold transition"
            >
              <Pause className="w-3.5 h-3.5" />
              Pause
            </button>
          )}

          <button
            onClick={onReset}
            disabled={!replay || loading}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#1e293b] hover:bg-[#334155] text-slate-200 text-xs font-medium disabled:opacity-40 transition"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset
          </button>

          <div className="flex items-center gap-1 ml-2 bg-[#0b1120] border border-[#24324a] rounded-lg px-2 py-1">
            <span className="text-[11px] text-slate-400 mr-1">Speed:</span>
            {SPEEDS.map((s) => (
              <button
                key={s}
                onClick={() => onSpeed(s)}
                className={`px-2 py-0.5 rounded text-xs font-mono transition ${
                  speed === s ? 'bg-sky-500 text-slate-950 font-bold' : 'text-slate-400 hover:text-white'
                }`}
              >
                {s}x
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Simple Timeline Slider */}
      {replay && (
        <div className="flex items-center gap-3 text-xs">
          <span className="font-mono text-slate-400 whitespace-nowrap">
            Step {windowIdx + 1} / {replay.num_windows}
          </span>
          <input
            type="range"
            aria-label="Replay timeline"
            min={0}
            max={maxIdx}
            value={windowIdx}
            onChange={(e) => onSeek(Number(e.target.value))}
            className="w-full accent-sky-400 cursor-pointer h-1.5 bg-slate-800 rounded-lg"
          />
          <span className="font-mono text-slate-300 whitespace-nowrap">
            {curWin ? curWin.timestamp.replace('T', ' ').slice(0, 19) : '--'}
          </span>
        </div>
      )}
    </div>
  )
}
