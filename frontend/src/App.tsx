import React, { useCallback, useEffect, useState } from 'react'
import { Activity, BarChart3, BrainCircuit, LayoutDashboard, ShieldAlert } from 'lucide-react'
import { api } from './services/api'
import type {
  HealthResponse,
  PerformanceResponse,
  RecordingItem,
  ReplayResponse,
  ShapExplanation,
  WellItem,
} from './types/api'
import { ReplayBar } from './components/ReplayBar'
import { OverviewPage } from './pages/OverviewPage'
import { SensorMonitoringPage } from './pages/SensorMonitoringPage'
import { DetectionExplainPage } from './pages/DetectionExplainPage'
import { ModelPerformancePage } from './pages/ModelPerformancePage'

type PageId = 'overview' | 'sensors' | 'detection' | 'performance'

const PAGES: { id: PageId; label: string; icon: React.ReactNode }[] = [
  { id: 'overview', label: '1. Overview Dashboard', icon: <LayoutDashboard className="w-4 h-4" /> },
  { id: 'sensors', label: '2. Sensor Monitoring', icon: <Activity className="w-4 h-4" /> },
  { id: 'detection', label: '3. Event Detection & Explanation', icon: <BrainCircuit className="w-4 h-4" /> },
  { id: 'performance', label: '4. Model Performance', icon: <BarChart3 className="w-4 h-4" /> },
]

export default function App() {
  const [page, setPage] = useState<PageId>('overview')
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [wells, setWells] = useState<WellItem[]>([])
  const [recordings, setRecordings] = useState<RecordingItem[]>([])
  const [selectedWell, setSelectedWell] = useState('')
  const [selectedRecording, setSelectedRecording] = useState('')
  const [replay, setReplay] = useState<ReplayResponse | null>(null)
  const [loadingReplay, setLoadingReplay] = useState(false)
  const [windowIdx, setWindowIdx] = useState(0)
  const [isPlaying, setIsPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [explanation, setExplanation] = useState<ShapExplanation | null>(null)
  const [shapError, setShapError] = useState<string | null>(null)
  const [performance, setPerformance] = useState<PerformanceResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  // Always clamp windowIdx safely within the active recording bounds (BUG-02 fix)
  const safeWindowIdx = replay ? Math.min(windowIdx, Math.max(0, replay.num_windows - 1)) : 0

  // Initial load: health, wells, and real model performance metrics
  useEffect(() => {
    let active = true
    Promise.all([api.health(), api.wells(), api.performance()])
      .then(([h, w, perf]) => {
        if (!active) return
        setHealth(h)
        setWells(w.wells)
        setPerformance(perf)
        if (w.wells.length > 0) setSelectedWell(w.wells[0].well_id)
      })
      .catch((err) => {
        if (active) setError(`Backend connection error: ${err instanceof Error ? err.message : String(err)}`)
      })
    return () => {
      active = false
    }
  }, [])

  // Load recordings whenever well changes
  useEffect(() => {
    if (!selectedWell) return
    let active = true
    api
      .recordings(selectedWell)
      .then((res) => {
        if (!active) return
        setRecordings(res.recordings)
        if (res.recordings.length > 0) setSelectedRecording(res.recordings[0].recording_id)
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : String(err))
      })
    return () => {
      active = false
    }
  }, [selectedWell])

  // Run real XGBoost replay whenever recording changes
  useEffect(() => {
    if (!selectedRecording) return
    let active = true
    setLoadingReplay(true)
    setIsPlaying(false)
    setWindowIdx(0)
    setExplanation(null)
    setShapError(null)
    setError(null)
    api
      .replay(selectedRecording)
      .then((data) => {
        if (!active) return
        setReplay(data)
        setWindowIdx(0)
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : String(err))
      })
      .finally(() => {
        if (active) setLoadingReplay(false)
      })
    return () => {
      active = false
    }
  }, [selectedRecording])

  // Playback timer
  useEffect(() => {
    if (!isPlaying || !replay) return
    const ms = Math.max(150, Math.round(900 / speed))
    const timer = window.setInterval(() => {
      setWindowIdx((prev) => {
        if (prev + 1 >= replay.num_windows) {
          setIsPlaying(false)
          return prev
        }
        return prev + 1
      })
    }, ms)
    return () => window.clearInterval(timer)
  }, [isPlaying, speed, replay])

  // Fetch cached Top-3 SHAP explanation for active window
  useEffect(() => {
    if (!replay || replay.num_windows === 0) return
    let active = true
    const delay = isPlaying ? 250 : 40
    const t = window.setTimeout(() => {
      api
        .explain(replay.recording_id, safeWindowIdx)
        .then((exp) => {
          if (active) {
            setExplanation(exp)
            setShapError(null)
          }
        })
        .catch((err) => {
          if (active) {
            setShapError(err instanceof Error ? err.message : 'Unable to load SHAP explanation')
          }
        })
    }, delay)
    return () => {
      active = false
      window.clearTimeout(t)
    }
  }, [replay, safeWindowIdx, isPlaying])

  const handlePlay = useCallback(() => {
    if (replay && safeWindowIdx >= replay.num_windows - 1) {
      setWindowIdx(0)
    }
    setIsPlaying(true)
  }, [replay, safeWindowIdx])

  const handleReset = useCallback(() => {
    setIsPlaying(false)
    setWindowIdx(0)
  }, [])

  return (
    <div className="min-h-screen flex flex-col bg-[#0b1120] text-slate-100">
      {/* Top Industrial Header + Clean 4-Page Navigation */}
      <header className="bg-[#0f172a] border-b border-[#24324a] px-5 py-3 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-2.5">
          <ShieldAlert className="w-6 h-6 text-sky-400" />
          <div>
            <h1 className="text-sm font-bold text-white tracking-tight">
              Oil-Well Early-Warning &amp; Risk Monitor
            </h1>
            <p className="text-[11px] text-slate-400">
              XGBoost + SHAP · Real 3W Dataset {health?.dataset_version || '2.0.0'}
            </p>
          </div>
        </div>

        <nav className="flex flex-wrap gap-1.5">
          {PAGES.map((p) => (
            <button
              key={p.id}
              onClick={() => setPage(p.id)}
              className={`flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-semibold transition ${
                page === p.id
                  ? 'bg-sky-500 text-slate-950'
                  : 'bg-[#111827] text-slate-300 border border-[#24324a] hover:border-slate-500 hover:text-white'
              }`}
            >
              {p.icon}
              <span>{p.label}</span>
            </button>
          ))}
        </nav>
      </header>

      {/* Simple Real-Data Replay Bar (visible on the 3 monitoring pages) */}
      {page !== 'performance' && (
        <ReplayBar
          wells={wells}
          recordings={recordings}
          selectedWell={selectedWell}
          selectedRecording={selectedRecording}
          onSelectWell={setSelectedWell}
          onSelectRecording={setSelectedRecording}
          replay={replay}
          loading={loadingReplay}
          windowIdx={safeWindowIdx}
          onSeek={setWindowIdx}
          isPlaying={isPlaying}
          onPlay={handlePlay}
          onPause={() => setIsPlaying(false)}
          onReset={handleReset}
          speed={speed}
          onSpeed={setSpeed}
        />
      )}

      {error && (
        <div className="mx-5 mt-4 bg-rose-500/15 border border-rose-500/40 rounded-xl px-4 py-3 text-xs text-rose-200 flex justify-between">
          <span>{error}</span>
          <button onClick={() => setError(null)} className="underline ml-4">
            Dismiss
          </button>
        </div>
      )}

      {loadingReplay && page !== 'performance' && (
        <div className="mx-5 mt-4 bg-sky-500/10 border border-sky-500/30 rounded-xl px-4 py-2 text-xs text-sky-200">
          Loading real 3W sensor readings and running XGBoost predictions for{' '}
          <span className="font-mono">{selectedRecording}</span>…
        </div>
      )}

      {/* Main Content */}
      <main className="p-5 flex-1 max-w-7xl w-full mx-auto">
        {page === 'overview' && (
          <OverviewPage
            replay={replay}
            windowIdx={safeWindowIdx}
            onSeek={setWindowIdx}
            onNavigate={setPage}
          />
        )}
        {page === 'sensors' && <SensorMonitoringPage replay={replay} windowIdx={safeWindowIdx} />}
        {page === 'detection' && (
          <DetectionExplainPage
            replay={replay}
            windowIdx={safeWindowIdx}
            explanation={explanation}
            shapError={shapError}
          />
        )}
        {page === 'performance' && <ModelPerformancePage performance={performance} />}
      </main>
    </div>
  )
}
