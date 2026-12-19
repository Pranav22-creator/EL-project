import { Pause, Play, Radio, RotateCcw } from 'lucide-react'
import type { RecordingItem, ReplayResponse, WellItem } from '../types/api'
import { Magnet, ShinyText, StarBorder } from './reactbits'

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
  accentHex?: string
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
  accentHex = '#f59e0b',
}: ReplayBarProps) {
  const maxIdx = replay ? Math.max(0, replay.num_windows - 1) : 0
  const curWin = replay?.windows[windowIdx]
  const progressPct = maxIdx > 0 ? (windowIdx / maxIdx) * 100 : 0

  const critPct =
    replay && maxIdx > 0 && replay.timing.first_critical_idx !== null
      ? (replay.timing.first_critical_idx / maxIdx) * 100
      : null
  const onsetPct =
    replay && maxIdx > 0 && replay.timing.event_start_idx !== null
      ? (replay.timing.event_start_idx / maxIdx) * 100
      : null

  return (
    <div className="relative z-20 mx-auto w-full max-w-7xl px-4 sm:px-6 pt-3">
      <div className="glass-panel rounded-2xl px-4 py-3 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          {/* Well & Recording Selectors */}
          <div className="flex flex-wrap items-center gap-2.5 min-w-0">
            <div className="flex items-center gap-1.5 pr-1">
              <Radio
                className={`w-3.5 h-3.5 ${isPlaying ? 'text-emerald-400 animate-pulse' : ''}`}
                style={isPlaying ? undefined : { color: accentHex }}
              />
              <ShinyText
                text={isPlaying ? 'LIVE REPLAY' : '3W TELEMETRY'}
                speed={3.6}
                className="text-[10px] font-mono font-bold tracking-widest uppercase"
              />
            </div>

            <div className="flex items-center gap-1.5">
              <label className="text-[11px] text-zinc-400 font-medium">Well</label>
              <select
                aria-label="Select Oil Well"
                value={selectedWell}
                onChange={(e) => onSelectWell(e.target.value)}
                className="rounded-xl border border-white/15 bg-black/50 px-2.5 py-1.5 text-xs text-white focus:outline-none focus:border-amber-400 transition"
              >
                {wells.map((w) => (
                  <option key={w.well_id} value={w.well_id} className="bg-zinc-950">
                    {w.well_id} ({w.split === 'test' ? 'Unseen Test' : 'Train'} · {w.num_recordings}{' '}
                    recs)
                  </option>
                ))}
              </select>
            </div>

            <div className="flex items-center gap-1.5 min-w-0">
              <label className="text-[11px] text-zinc-400 font-medium">Recording</label>
              <select
                aria-label="Select Recording"
                value={selectedRecording}
                onChange={(e) => onSelectRecording(e.target.value)}
                className="rounded-xl border border-white/15 bg-black/50 px-2.5 py-1.5 text-xs text-white max-w-[260px] sm:max-w-sm truncate focus:outline-none focus:border-amber-400 transition"
              >
                {recordings.map((r) => (
                  <option key={r.recording_id} value={r.recording_id} className="bg-zinc-950">
                    {r.recording_id} - {r.dominant_event_name}
                    {r.lead_time_eligible ? ' (Lead Time Available)' : ''}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Replay Controls */}
          <div className="flex flex-wrap items-center gap-2">
            {!isPlaying ? (
              <StarBorder
                onClick={onPlay}
                disabled={!replay || loading}
                color={accentHex}
                speed="3.8s"
                className="disabled:opacity-40"
              >
                <Play className="w-3.5 h-3.5" style={{ color: accentHex }} />
                <span>Play</span>
              </StarBorder>
            ) : (
              <StarBorder
                onClick={onPause}
                color="#f43f5e"
                speed="2.5s"
                innerClassName="border-rose-400/40 text-rose-200"
              >
                <Pause className="w-3.5 h-3.5 text-rose-300" />
                <span>Pause</span>
              </StarBorder>
            )}

            <Magnet padding={16} magnetStrength={5} disabled={!replay || loading}>
              <button
                type="button"
                onClick={onReset}
                disabled={!replay || loading}
                className="flex items-center gap-1.5 rounded-xl border border-white/15 bg-white/[0.04] px-3 py-1.5 text-xs font-medium text-zinc-200 hover:border-white/30 hover:text-white disabled:opacity-40 transition"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Reset
              </button>
            </Magnet>

            <div className="flex items-center gap-1 rounded-xl border border-white/10 bg-black/45 px-2 py-1">
              <span className="text-[10px] font-mono text-zinc-500 mr-0.5 uppercase">Speed</span>
              {SPEEDS.map((s) => (
                <button
                  type="button"
                  key={s}
                  onClick={() => onSpeed(s)}
                  className={`px-2 py-0.5 rounded-lg text-[11px] font-mono transition ${
                    speed === s
                      ? 'theme-accent-pill font-semibold'
                      : 'text-zinc-400 hover:text-white border border-transparent'
                  }`}
                >
                  {s}x
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Glowing Timeline Scrubber */}
        {replay && (
          <div className="flex items-center gap-3 text-xs pt-0.5">
            <span className="font-mono text-[11px] text-zinc-400 whitespace-nowrap">
              Step <strong className="theme-accent-text">{windowIdx + 1}</strong> /{' '}
              {replay.num_windows}
            </span>

            <div className="relative flex-1 flex items-center h-5">
              <div className="absolute inset-x-0 h-1.5 rounded-full bg-white/10 overflow-hidden">
                <div
                  className="h-full rounded-full transition-[width] duration-150"
                  style={{
                    width: `${progressPct}%`,
                    background: `linear-gradient(90deg, ${accentHex}, var(--accent-secondary))`,
                  }}
                />
              </div>

              {critPct !== null && (
                <span
                  title="1st Critical Warning"
                  style={{ left: `${critPct}%` }}
                  className="pointer-events-none absolute top-0.5 h-4 w-0.5 -translate-x-1/2 rounded-full bg-rose-400 shadow-[0_0_6px_#fb7185]"
                />
              )}
              {onsetPct !== null && (
                <span
                  title="Steady-State Event Onset"
                  style={{ left: `${onsetPct}%` }}
                  className="pointer-events-none absolute top-0.5 h-4 w-0.5 -translate-x-1/2 rounded-full bg-emerald-400 shadow-[0_0_6px_#34d399]"
                />
              )}

              <input
                type="range"
                aria-label="Replay timeline"
                min={0}
                max={maxIdx}
                value={windowIdx}
                onChange={(e) => onSeek(Number(e.target.value))}
                className="telemetry-slider relative z-10 w-full"
              />
            </div>

            <span className="font-mono text-[11px] text-zinc-300 whitespace-nowrap">
              {curWin ? curWin.timestamp.replace('T', ' ').slice(0, 19) : '--'}
            </span>
          </div>
        )}
      </div>
    </div>
  )
}
