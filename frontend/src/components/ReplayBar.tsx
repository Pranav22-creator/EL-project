import React from 'react'
import { Play, Pause, Square, SkipBack, SkipForward, Radio } from 'lucide-react'
import type { RecordingSummary, ReplayResponse, WellSummary } from '../types/api'
import { SplitBadge } from './StatusBadge'

interface ReplayBarProps {
  wells: WellSummary[]
  recordings: RecordingSummary[]
  selectedWellId: string
  selectedRecordingId: string
  onSelectWell: (wellId: string) => void
  onSelectRecording: (recordingId: string) => void
  replay: ReplayResponse | null
  loadingReplay: boolean
  windowIdx: number
  onSeek: (idx: number) => void
  isPlaying: boolean
  onTogglePlay: () => void
  onStop: () => void
  speed: number
  onChangeSpeed: (s: number) => void
}

const SPEEDS = [0.5, 1, 2, 5, 10]

export function ReplayBar({
  wells,
  recordings,
  selectedWellId,
  selectedRecordingId,
  onSelectWell,
  onSelectRecording,
  replay,
  loadingReplay,
  windowIdx,
  onSeek,
  isPlaying,
  onTogglePlay,
  onStop,
  speed,
  onChangeSpeed,
}: ReplayBarProps) {
  const maxIdx = replay ? Math.max(0, replay.num_windows - 1) : 0
  const curWin = replay?.windows[windowIdx]

  return (
    <div className="bg-[#111827] border-b border-[#24324a] px-4 py-3 space-y-2.5">
      <div className="flex flex-wrap items-center gap-3 justify-between">
        {/* Well & Recording Selectors */}
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-sky-400">
            <Radio className={`w-4 h-4 ${isPlaying ? 'animate-pulse text-emerald-400' : ''}`} />
            <span>3W REAL DATA REPLAY</span>
          </div>

          <select
            aria-label="Select Oil Well"
            value={selectedWellId}
            onChange={(e) => onSelectWell(e.target.value)}
            className="bg-[#0b1120] border border-[#334155] rounded-lg px-2.5 py-1.5 text-xs text-slate-100 focus:outline-none focus:border-sky-400"
          >
            {wells.map((w) => (
              <option key={w.well_id} value={w.well_id}>
                {w.well_id} [{w.split.toUpperCase()}] ({w.num_recordings} recs
                {w.lead_time_eligible_recordings > 0 ? `, ${w.lead_time_eligible_recordings} lead-time` : ''})
              </option>
            ))}
          </select>

          <select
            aria-label="Select Recording"
            value={selectedRecordingId}
            onChange={(e) => onSelectRecording(e.target.value)}
            className="bg-[#0b1120] border border-[#334155] rounded-lg px-2.5 py-1.5 text-xs text-slate-100 max-w-md truncate focus:outline-none focus:border-sky-400"
          >
            {recordings.map((r) => (
              <option key={r.recording_id} value={r.recording_id}>
                {r.recording_id} — {r.dominant_event_name}
                {r.lead_time_eligible ? ' ★ Lead-Time Valid' : ''}
              </option>
            ))}
          </select>

          {replay && <SplitBadge split={replay.split} />}
        </div>

        {/* Transport Controls */}
        <div className="flex items-center gap-2">
          <button
            onClick={() => onSeek(Math.max(0, windowIdx - 1))}
            disabled={!replay || loadingReplay || windowIdx <= 0}
            className="p-1.5 rounded-lg bg-[#1e293b] hover:bg-[#334155] disabled:opacity-40 text-slate-200 transition"
            title="Previous window"
          >
            <SkipBack className="w-4 h-4" />
          </button>

          <button
            onClick={onTogglePlay}
            disabled={!replay || loadingReplay}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition ${
              isPlaying
                ? 'bg-amber-500/20 text-amber-300 border border-amber-500/40 hover:bg-amber-500/30'
                : 'bg-sky-500 hover:bg-sky-400 text-slate-950'
            } disabled:opacity-40`}
          >
            {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            <span>{isPlaying ? 'Pause' : 'Play Replay'}</span>
          </button>

          <button
            onClick={onStop}
            disabled={!replay || loadingReplay}
            className="p-1.5 rounded-lg bg-[#1e293b] hover:bg-rose-500/20 hover:text-rose-300 disabled:opacity-40 text-slate-200 transition"
            title="Stop and reset to start"
          >
            <Square className="w-4 h-4" />
          </button>

          <button
            onClick={() => onSeek(Math.min(maxIdx, windowIdx + 1))}
            disabled={!replay || loadingReplay || windowIdx >= maxIdx}
            className="p-1.5 rounded-lg bg-[#1e293b] hover:bg-[#334155] disabled:opacity-40 text-slate-200 transition"
            title="Next window"
          >
            <SkipForward className="w-4 h-4" />
          </button>

          <div className="flex items-center gap-1 ml-2 bg-[#0b1120] border border-[#24324a] rounded-lg px-2 py-1">
            <span className="text-[10px] text-slate-400 uppercase mr-1">Speed</span>
            {SPEEDS.map((s) => (
              <button
                key={s}
                onClick={() => onChangeSpeed(s)}
                className={`px-1.5 py-0.5 rounded text-[11px] font-mono transition ${
                  speed === s
                    ? 'bg-sky-500 text-slate-950 font-bold'
                    : 'text-slate-400 hover:text-slate-100'
                }`}
              >
                {s}x
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Timeline Scrubber */}
      {replay && (
        <div className="flex items-center gap-3 text-xs">
          <span className="font-mono text-slate-400 whitespace-nowrap">
            Win {windowIdx + 1}/{replay.num_windows}
          </span>
          <input
            type="range"
            aria-label="Replay timeline seek"
            min={0}
            max={maxIdx}
            value={windowIdx}
            onChange={(e) => onSeek(Number(e.target.value))}
            className="w-full accent-sky-400 cursor-pointer h-1.5 bg-slate-800 rounded-lg"
          />
          <span className="font-mono text-slate-300 whitespace-nowrap">
            {curWin ? curWin.window_end.replace('T', ' ').slice(0, 19) : '--'}
          </span>
        </div>
      )}
    </div>
  )
}

