import React, { useCallback, useEffect, useRef, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  BarChart3,
  BrainCircuit,
  Clock,
  Layers,
  LayoutDashboard,
  ShieldAlert,
  SlidersHorizontal,
} from 'lucide-react'
import { api } from './services/api'
import type {
  ErrorAnalysisResponse,
  GlobalShapResponse,
  HealthResponse,
  LocalShapResponse,
  ModelComparisonResponse,
  RecordingSummary,
  ReplayResponse,
  ValidationBundle,
  WellSummary,
} from './types/api'
import { ReplayBar } from './components/ReplayBar'
import { OverviewDashboard } from './pages/OverviewDashboard'
import { SensorMonitoringPage } from './pages/SensorMonitoringPage'
import { EarlyWarningPage } from './pages/EarlyWarningPage'
import { EventClassificationPage } from './pages/EventClassificationPage'
import { ExplainabilityPage } from './pages/ExplainabilityPage'
import { ValidationPage } from './pages/ValidationPage'
import { ModelComparisonPage } from './pages/ModelComparisonPage'
import { ErrorAnalysisPage } from './pages/ErrorAnalysisPage'

type NavTab =
  | 'overview'
  | 'sensors'
  | 'early-warning'
  | 'classification'
  | 'explainability'
  | 'validation'
  | 'model-comparison'
  | 'error-analysis'

const NAV_ITEMS: { id: NavTab; label: string; icon: React.ReactNode }[] = [
  { id: 'overview', label: 'Monitoring Dashboard', icon: <LayoutDashboard className="w-4 h-4" /> },
  { id: 'sensors', label: 'Sensor Monitoring', icon: <Activity className="w-4 h-4" /> },
  { id: 'early-warning', label: 'Early Warning & Lead Time', icon: <Clock className="w-4 h-4" /> },
  { id: 'classification', label: 'Event Classification', icon: <Layers className="w-4 h-4" /> },
  { id: 'explainability', label: 'SHAP Explainability', icon: <BrainCircuit className="w-4 h-4" /> },
  { id: 'validation', label: 'Validation & Cross-Well', icon: <BarChart3 className="w-4 h-4" /> },
  { id: 'model-comparison', label: 'XGBoost Evaluation', icon: <SlidersHorizontal className="w-4 h-4" /> },
  { id: 'error-analysis', label: 'Error Analysis', icon: <AlertTriangle className="w-4 h-4" /> },
]

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('overview')
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [wells, setWells] = useState<WellSummary[]>([])
  const [recordings, setRecordings] = useState<RecordingSummary[]>([])
  const [selectedWellId, setSelectedWellId] = useState<string>('')
  const [selectedRecordingId, setSelectedRecordingId] = useState<string>('')
  const [replay, setReplay] = useState<ReplayResponse | null>(null)
  const [loadingReplay, setLoadingReplay] = useState<boolean>(false)
  const [windowIdx, setWindowIdx] = useState<number>(0)
  const [isPlaying, setIsPlaying] = useState<boolean>(false)
  const [speed, setSpeed] = useState<number>(1)

  const [localShap, setLocalShap] = useState<LocalShapResponse | null>(null)
  const [globalShap, setGlobalShap] = useState<GlobalShapResponse | null>(null)
  const [validation, setValidation] = useState<ValidationBundle | null>(null)
  const [comparison, setComparison] = useState<ModelComparisonResponse | null>(null)
  const [errorAnalysis, setErrorAnalysis] = useState<ErrorAnalysisResponse | null>(null)

  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const pendingSeekRef = useRef<number | null>(null)

  // 1. Initial load: health, wells, validation, global SHAP, model comparison, error analysis
  useEffect(() => {
    let cancelled = false
    async function bootstrap() {
      try {
        setErrorMsg(null)
        const [h, wResp] = await Promise.all([api.getHealth(), api.getWells()])
        if (cancelled) return
        setHealth(h)
        if (!h.model_loaded) {
          setErrorMsg(
            h.startup_error || 'Backend model is not loaded. Run `python run_pipeline.py` first.'
          )
          return
        }
        setWells(wResp.wells)
        if (wResp.wells.length > 0) {
          setSelectedWellId(wResp.wells[0].well_id)
        }

        // Load evaluation artifacts in parallel
        Promise.allSettled([
          api.getValidation(),
          api.getGlobalShap(),
          api.getModelComparison(),
          api.getErrorAnalysis(),
        ]).then(([vRes, gRes, cRes, eRes]) => {
          if (cancelled) return
          if (vRes.status === 'fulfilled') setValidation(vRes.value)
          if (gRes.status === 'fulfilled') setGlobalShap(gRes.value)
          if (cRes.status === 'fulfilled') setComparison(cRes.value)
          if (eRes.status === 'fulfilled') setErrorAnalysis(eRes.value)
        })
      } catch (err) {
        if (!cancelled) {
          setErrorMsg(
            `Unable to connect to FastAPI backend: ${err instanceof Error ? err.message : String(err)}`
          )
        }
      }
    }
    bootstrap()
    return () => {
      cancelled = true
    }
  }, [])

  // 2. When well changes, load its recordings
  useEffect(() => {
    if (!selectedWellId) return
    let cancelled = false
    api
      .getRecordings(selectedWellId)
      .then((resp) => {
        if (cancelled) return
        setRecordings(resp.recordings)
        if (resp.recordings.length > 0) {
          const exists = resp.recordings.some((r) => r.recording_id === selectedRecordingId)
          if (!exists) {
            setSelectedRecordingId(resp.recordings[0].recording_id)
          }
        }
      })
      .catch((err) => {
        if (!cancelled) setErrorMsg(err instanceof Error ? err.message : String(err))
      })
    return () => {
      cancelled = true
    }
  }, [selectedWellId])

  // 3. When recording changes, run real XGBoost replay inference
  useEffect(() => {
    if (!selectedRecordingId) return
    let cancelled = false
    setLoadingReplay(true)
    setIsPlaying(false)
    setErrorMsg(null)
    api
      .getReplay(selectedRecordingId)
      .then((data) => {
        if (cancelled) return
        setReplay(data)
        const targetIdx =
          pendingSeekRef.current !== null
            ? Math.min(pendingSeekRef.current, Math.max(0, data.num_windows - 1))
            : 0
        pendingSeekRef.current = null
        setWindowIdx(targetIdx)
      })
      .catch((err) => {
        if (!cancelled) setErrorMsg(err instanceof Error ? err.message : String(err))
      })
      .finally(() => {
        if (!cancelled) setLoadingReplay(false)
      })
    return () => {
      cancelled = true
    }
  }, [selectedRecordingId])

  // 4. Playback interval timer
  useEffect(() => {
    if (!isPlaying || !replay) return
    const intervalMs = Math.max(120, Math.round(900 / speed))
    const timer = window.setInterval(() => {
      setWindowIdx((prev) => {
        if (prev + 1 >= replay.num_windows) {
          setIsPlaying(false)
          return prev
        }
        return prev + 1
      })
    }, intervalMs)
    return () => window.clearInterval(timer)
  }, [isPlaying, speed, replay])

  // 5. Fetch cached local TreeSHAP explanation for active window (debounced cleanly during fast replay)
  useEffect(() => {
    if (!replay) return
    let cancelled = false
    const delay = isPlaying ? 250 : 40
    const handle = window.setTimeout(() => {
      api
        .getLocalShap(replay.recording_id, windowIdx)
        .then((exp) => {
          if (!cancelled) setLocalShap(exp)
        })
        .catch(() => {
          // Non-fatal; keep previous explanation visible
        })
    }, delay)
    return () => {
      cancelled = true
      window.clearTimeout(handle)
    }
  }, [replay, windowIdx, isPlaying])

  const handleStop = useCallback(() => {
    setIsPlaying(false)
    setWindowIdx(0)
  }, [])

  const handleInspectFromError = useCallback(
    (recordingId: string, wellId: string, targetWindowIdx: number) => {
      pendingSeekRef.current = targetWindowIdx
      setSelectedWellId(wellId)
      setSelectedRecordingId(recordingId)
      setActiveTab('overview')
    },
    []
  )

  return (
    <div className="min-h-screen flex bg-[#0b1120] text-slate-100">
      {/* Sidebar */}
      <aside className="w-64 shrink-0 bg-[#0f172a] border-r border-[#24324a] hidden lg:flex flex-col">
        <div className="p-4 border-b border-[#24324a]">
          <div className="flex items-center gap-2 text-sky-400 font-bold text-sm tracking-tight">
            <ShieldAlert className="w-5 h-5" />
            <span>WELLGUARD XAI</span>
          </div>
          <p className="text-[11px] text-slate-400 mt-1 leading-snug">
            Explainable Early Detection &amp; Severity Assessment — 3W Dataset 2.0.0
          </p>
        </div>

        <nav className="p-3 space-y-1 flex-1">
          {NAV_ITEMS.map((item) => {
            const active = activeTab === item.id
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`w-full flex items-center gap-2.5 px-3 py-2.5 rounded-lg text-xs font-medium transition ${
                  active
                    ? 'bg-sky-500/15 text-sky-300 border border-sky-500/30'
                    : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/60 border border-transparent'
                }`}
              >
                {item.icon}
                <span>{item.label}</span>
              </button>
            )
          })}
        </nav>

        <div className="p-3.5 border-t border-[#24324a] text-[10px] text-slate-400 space-y-1.5">
          <div className="flex items-center justify-between">
            <span>Primary Model</span>
            <span className="font-mono text-sky-300">XGBoost</span>
          </div>
          <div className="flex items-center justify-between">
            <span>Explainability</span>
            <span className="font-mono text-teal-300">TreeSHAP</span>
          </div>
          <div className="flex items-center justify-between">
            <span>Dataset</span>
            <span className="font-mono text-slate-200">3W v2.0.0</span>
          </div>
          <div className="pt-1.5 text-amber-300/80 leading-tight border-t border-slate-800">
            Model-Derived Risk Index — Not an Operational Safety Threshold.
          </div>
        </div>
      </aside>

      {/* Main Content Column */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Mobile Top Nav */}
        <div className="lg:hidden bg-[#0f172a] border-b border-[#24324a] px-3 py-2 flex gap-1.5 overflow-x-auto">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              onClick={() => setActiveTab(item.id)}
              className={`px-2.5 py-1.5 rounded text-xs whitespace-nowrap ${
                activeTab === item.id ? 'bg-sky-500 text-slate-950 font-semibold' : 'text-slate-400'
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>

        {/* Persistent Real Dataset Replay Control Bar */}
        <ReplayBar
          wells={wells}
          recordings={recordings}
          selectedWellId={selectedWellId}
          selectedRecordingId={selectedRecordingId}
          onSelectWell={(w) => setSelectedWellId(w)}
          onSelectRecording={(r) => setSelectedRecordingId(r)}
          replay={replay}
          loadingReplay={loadingReplay}
          windowIdx={windowIdx}
          onSeek={(i) => setWindowIdx(i)}
          isPlaying={isPlaying}
          onTogglePlay={() => setIsPlaying((p) => !p)}
          onStop={handleStop}
          speed={speed}
          onChangeSpeed={setSpeed}
        />

        {/* Error Banner */}
        {errorMsg && (
          <div className="mx-5 mt-4 bg-rose-500/15 border border-rose-500/40 rounded-xl px-4 py-3 text-xs text-rose-200 flex items-center justify-between">
            <span>{errorMsg}</span>
            <button onClick={() => setErrorMsg(null)} className="underline ml-4">
              Dismiss
            </button>
          </div>
        )}

        {/* Loading indicator */}
        {loadingReplay && (
          <div className="mx-5 mt-4 bg-sky-500/10 border border-sky-500/30 rounded-xl px-4 py-2.5 text-xs text-sky-200">
            Running real causal windowing, feature extraction, XGBoost inference &amp; early-warning scoring on{' '}
            <span className="font-mono">{selectedRecordingId}</span>…
          </div>
        )}

        {/* Active Page View */}
        <main className="p-5 flex-1 overflow-y-auto">
          {activeTab === 'overview' && (
            <OverviewDashboard
              health={health}
              replay={replay}
              windowIdx={windowIdx}
              localShap={localShap}
              onSeek={setWindowIdx}
              onNavigate={(t) => setActiveTab(t as NavTab)}
            />
          )}
          {activeTab === 'sensors' && (
            <SensorMonitoringPage replay={replay} windowIdx={windowIdx} />
          )}
          {activeTab === 'early-warning' && (
            <EarlyWarningPage replay={replay} windowIdx={windowIdx} onSeek={setWindowIdx} />
          )}
          {activeTab === 'classification' && (
            <EventClassificationPage replay={replay} windowIdx={windowIdx} />
          )}
          {activeTab === 'explainability' && (
            <ExplainabilityPage
              globalShap={globalShap}
              localShap={localShap}
              replay={replay}
              windowIdx={windowIdx}
            />
          )}
          {activeTab === 'validation' && <ValidationPage validation={validation} />}
          {activeTab === 'model-comparison' && <ModelComparisonPage comparison={comparison} />}
          {activeTab === 'error-analysis' && (
            <ErrorAnalysisPage
              errorAnalysis={errorAnalysis}
              limitations={validation?.evaluation_summary.limitations || []}
              onInspectRecording={handleInspectFromError}
            />
          )}
        </main>
      </div>
    </div>
  )
}

