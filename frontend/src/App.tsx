import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Activity,
  BarChart3,
  BrainCircuit,
  LayoutDashboard,
  Palette,
  Pause,
  Play,
  ShieldAlert,
} from 'lucide-react'
import { AnimatePresence, motion } from 'motion/react'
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
import { ErrorBoundary } from './components/ErrorBoundary'
import {
  Aurora,
  ClickSpark,
  Dock,
  GradientText,
  Particles,
  ShinyText,
  Squares,
  type DockItemConfig,
} from './components/reactbits'

type PageId = 'overview' | 'sensors' | 'detection' | 'performance'
type PaletteId = 'amber' | 'violet' | 'emerald'

const PALETTES: {
  id: PaletteId
  label: string
  swatch: string
  accent: string
  secondary: string
  gradient: string[]
  aurora: [string, string, string]
  gridBorder: string
  gridHover: string
}[] = [
  {
    id: 'amber',
    label: 'Carbon Amber',
    swatch: '#f59e0b',
    accent: '#f59e0b',
    secondary: '#10b981',
    gradient: ['#fef3c7', '#f59e0b', '#fb923c', '#10b981', '#fef3c7'],
    aurora: ['#f59e0b', '#ea580c', '#10b981'],
    gridBorder: 'rgba(245, 158, 11, 0.055)',
    gridHover: 'rgba(245, 158, 11, 0.085)',
  },
  {
    id: 'violet',
    label: 'Cyber Violet',
    swatch: '#a855f7',
    accent: '#a855f7',
    secondary: '#22d3ee',
    gradient: ['#fae8ff', '#a855f7', '#ec4899', '#22d3ee', '#fae8ff'],
    aurora: ['#a855f7', '#ec4899', '#22d3ee'],
    gridBorder: 'rgba(168, 85, 247, 0.06)',
    gridHover: 'rgba(232, 121, 249, 0.09)',
  },
  {
    id: 'emerald',
    label: 'Arctic Emerald',
    swatch: '#10b981',
    accent: '#10b981',
    secondary: '#84cc16',
    gradient: ['#d1fae5', '#10b981', '#34d399', '#84cc16', '#d1fae5'],
    aurora: ['#10b981', '#14b8a6', '#84cc16'],
    gridBorder: 'rgba(16, 185, 129, 0.06)',
    gridHover: 'rgba(52, 211, 153, 0.09)',
  },
]

const PAGES: { id: PageId; label: string; shortLabel: string; icon: React.ReactNode }[] = [
  {
    id: 'overview',
    label: '1. Overview',
    shortLabel: 'Overview',
    icon: <LayoutDashboard className="w-4 h-4" />,
  },
  {
    id: 'sensors',
    label: '2. Sensors',
    shortLabel: 'Sensors',
    icon: <Activity className="w-4 h-4" />,
  },
  {
    id: 'detection',
    label: '3. Detection & SHAP',
    shortLabel: 'Detection & SHAP',
    icon: <BrainCircuit className="w-4 h-4" />,
  },
  {
    id: 'performance',
    label: '4. Model Performance',
    shortLabel: 'Performance',
    icon: <BarChart3 className="w-4 h-4" />,
  },
]

function readInitialPalette(): PaletteId {
  try {
    const saved = localStorage.getItem('oilwell_palette')
    if (saved === 'amber' || saved === 'violet' || saved === 'emerald') return saved
  } catch {
    // ignore storage errors
  }
  return 'amber'
}

export default function App() {
  const [page, setPage] = useState<PageId>('overview')
  const [paletteId, setPaletteId] = useState<PaletteId>(readInitialPalette)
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

  const palette = PALETTES.find((p) => p.id === paletteId) || PALETTES[0]

  useEffect(() => {
    document.documentElement.setAttribute('data-palette', paletteId)
    try {
      localStorage.setItem('oilwell_palette', paletteId)
    } catch {
      // ignore storage errors
    }
  }, [paletteId])

  const safeWindowIdx = replay ? Math.min(windowIdx, Math.max(0, replay.num_windows - 1)) : 0
  const activeStatus = replay?.windows[safeWindowIdx]?.warning_status || 'NORMAL'

  const auroraStops = useMemo<[string, string, string]>(() => {
    if (page !== 'performance' && activeStatus === 'CRITICAL') {
      return ['#f43f5e', '#fb7185', '#f97316']
    }
    if (page !== 'performance' && activeStatus === 'WARNING') {
      return ['#f59e0b', '#fbbf24', '#fb923c']
    }
    return palette.aurora
  }, [activeStatus, page, palette])

  const sparkColor =
    page !== 'performance' && activeStatus === 'CRITICAL'
      ? '#fb7185'
      : page !== 'performance' && activeStatus === 'WARNING'
      ? '#fbbf24'
      : palette.accent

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
        if (active) {
          setError(`Backend connection error: ${err instanceof Error ? err.message : String(err)}`)
        }
      })
    return () => {
      active = false
    }
  }, [])

  useEffect(() => {
    if (!selectedWell) return
    let active = true
    api
      .recordings(selectedWell)
      .then((res) => {
        if (!active) return
        setRecordings(res.recordings)
        if (res.recordings.length > 0) {
          setSelectedRecording(res.recordings[0].recording_id)
        } else {
          setSelectedRecording('')
          setReplay(null)
          setExplanation(null)
          setShapError(null)
        }
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : String(err))
      })
    return () => {
      active = false
    }
  }, [selectedWell])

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
        const initialIdx = Math.min(15, Math.max(0, data.num_windows - 1))
        setWindowIdx(initialIdx)
        setIsPlaying(data.num_windows > 1)
      })
      .catch((err) => {
        if (active) {
          setReplay(null)
          setError(err instanceof Error ? err.message : String(err))
        }
      })
      .finally(() => {
        if (active) setLoadingReplay(false)
      })
    return () => {
      active = false
    }
  }, [selectedRecording])

  useEffect(() => {
    if (!isPlaying || !replay) return
    const ms = Math.max(90, Math.round(450 / speed))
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

  useEffect(() => {
    if (!replay || replay.num_windows === 0 || page !== 'detection') return
    let active = true
    const delay = isPlaying ? 350 : 40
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
  }, [replay, safeWindowIdx, isPlaying, page])

  const handlePlay = useCallback(() => {
    if (!replay) return
    if (safeWindowIdx >= replay.num_windows - 1) setWindowIdx(0)
    setIsPlaying(true)
  }, [replay, safeWindowIdx])

  const handlePause = useCallback(() => setIsPlaying(false), [])

  const handleReset = useCallback(() => {
    setIsPlaying(false)
    setWindowIdx(0)
  }, [])

  const dockItems: DockItemConfig[] = useMemo(
    () => [
      ...PAGES.map((p) => ({
        id: p.id,
        label: p.label,
        icon: p.icon,
        active: page === p.id,
        onClick: () => setPage(p.id),
      })),
      {
        id: 'play-toggle',
        label: isPlaying ? 'Pause Replay' : 'Play Replay',
        dividerBefore: true,
        icon: isPlaying ? (
          <Pause className="w-4 h-4 text-rose-300" />
        ) : (
          <Play className="w-4 h-4" style={{ color: palette.accent }} />
        ),
        accentClassName: !replay
          ? 'border-white/10 bg-black/40 text-zinc-600 cursor-not-allowed'
          : isPlaying
          ? 'border-rose-400/50 bg-rose-500/20 text-rose-200 hover:bg-rose-500/30'
          : 'border-white/15 bg-white/[0.06] text-white hover:border-white/30',
        onClick: () => {
          if (!replay) return
          if (isPlaying) handlePause()
          else handlePlay()
        },
      },
    ],
    [page, isPlaying, replay, handlePause, handlePlay, palette.accent]
  )

  return (
    <ClickSpark sparkColor={sparkColor} sparkSize={9} sparkRadius={24} sparkCount={8} duration={380}>
      <div className="relative min-h-screen flex flex-col text-zinc-100">
        {/* Layered React Bits Ambient Backgrounds */}
        <Squares
          direction="diagonal"
          speed={0.22}
          squareSize={54}
          borderColor={palette.gridBorder}
          hoverFillColor={palette.gridHover}
        />
        <Particles particleCount={38} particleColor={palette.accent} speed={0.22} />
        <Aurora colorStops={auroraStops} opacity={0.26} />

        {/* Frosted Control-Room Header with Live Palette Switcher */}
        <header className="theme-header sticky top-0 z-40">
          <div className="mx-auto max-w-7xl px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <div
                className="relative flex h-9 w-9 items-center justify-center rounded-xl border"
                style={{
                  background: 'var(--accent-soft)',
                  borderColor: 'var(--border-card-hover)',
                  boxShadow: '0 0 22px var(--accent-glow)',
                }}
              >
                <ShieldAlert className="w-5 h-5" style={{ color: palette.accent }} />
              </div>
              <div>
                <h1 className="text-sm sm:text-base font-bold tracking-tight leading-tight">
                  <GradientText colors={palette.gradient} animationSpeed={8}>
                    Oil-Well Early-Warning &amp; Risk Monitor
                  </GradientText>
                </h1>
                <div className="flex items-center gap-2 text-[11px] text-zinc-400">
                  <span className="inline-flex items-center gap-1.5">
                    <span
                      className={`h-1.5 w-1.5 rounded-full ${
                        health?.model_loaded
                          ? 'bg-emerald-400 shadow-[0_0_8px_#34d399]'
                          : 'bg-amber-400'
                      }`}
                    />
                    <ShinyText
                      text={`${health?.algorithm || 'Two-Stage LightGBM + XGBoost'} · TreeSHAP · 3W v${health?.dataset_version || '2.0.0'}`}
                      speed={5}
                      className="text-[11px]"
                    />
                  </span>
                </div>
              </div>
            </div>

            <div className="flex items-center gap-2.5">
              {/* Desktop Header Nav Pills */}
              <nav className="hidden lg:flex items-center gap-1 rounded-2xl border border-white/10 bg-black/40 p-1">
                {PAGES.map((p) => {
                  const isActive = page === p.id
                  return (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => setPage(p.id)}
                      className={`relative flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold transition-colors ${
                        isActive ? 'text-white' : 'text-zinc-400 hover:text-white'
                      }`}
                    >
                      {isActive && (
                        <motion.span
                          layoutId="activeHeaderTab"
                          transition={{ type: 'spring', stiffness: 380, damping: 32 }}
                          className="absolute inset-0 rounded-xl"
                          style={{
                            background: 'var(--accent-soft)',
                            border: '1px solid var(--border-card-hover)',
                            boxShadow: '0 0 18px var(--accent-glow)',
                          }}
                        />
                      )}
                      <span className="relative z-10 flex items-center gap-1.5">
                        {p.icon}
                        <span>{p.shortLabel}</span>
                      </span>
                    </button>
                  )
                })}
              </nav>

              {/* 1-Click 3-Palette Theme Switcher */}
              <div
                className="flex items-center gap-1 rounded-2xl border border-white/10 bg-black/45 px-2 py-1.5"
                role="group"
                aria-label="Color theme switcher"
              >
                <Palette className="w-3.5 h-3.5 text-zinc-400 mr-0.5 hidden sm:inline" />
                {PALETTES.map((pl) => {
                  const active = pl.id === paletteId
                  return (
                    <button
                      key={pl.id}
                      type="button"
                      onClick={() => setPaletteId(pl.id)}
                      title={`Switch to ${pl.label} theme`}
                      aria-label={`Switch to ${pl.label} theme`}
                      className={`h-4 w-4 rounded-full transition-transform ${
                        active ? 'scale-125 ring-2 ring-white/80' : 'opacity-65 hover:opacity-100'
                      }`}
                      style={{
                        background: pl.swatch,
                        boxShadow: active ? `0 0 10px ${pl.swatch}` : undefined,
                      }}
                    />
                  )
                })}
              </div>
            </div>
          </div>
        </header>

        {/* Replay Control Bar */}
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
            onPause={handlePause}
            onReset={handleReset}
            speed={speed}
            onSpeed={setSpeed}
            accentHex={palette.accent}
          />
        )}

        {/* Scoped Banners (replay errors only shown on replay pages) */}
        <div className="relative z-20 mx-auto w-full max-w-7xl px-4 sm:px-6">
          {error && page !== 'performance' && (
            <div className="mt-3 rounded-2xl border border-rose-400/35 bg-rose-500/10 backdrop-blur-md px-4 py-3 text-xs text-rose-200 flex flex-wrap items-center justify-between gap-3">
              <div className="space-y-0.5 min-w-0">
                <div className="font-semibold text-rose-100">Unable to load live replay</div>
                <div className="text-rose-200/90 break-words">{error}</div>
              </div>
              <div className="flex items-center gap-2 shrink-0">
                {performance && (
                  <button
                    type="button"
                    onClick={() => setPage('performance')}
                    className="theme-accent-pill rounded-lg px-3 py-1.5 text-xs font-semibold transition hover:brightness-110"
                  >
                    View Model Performance
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setError(null)}
                  className="text-xs underline text-rose-200/80 hover:text-white"
                >
                  Dismiss
                </button>
              </div>
            </div>
          )}

          {loadingReplay && page !== 'performance' && (
            <div className="mt-3 rounded-2xl border border-white/15 bg-black/50 backdrop-blur-md px-4 py-2.5 text-xs text-zinc-200 flex items-center gap-2.5">
              <span
                className="h-3.5 w-3.5 rounded-full border-2 border-white/20 animate-spin"
                style={{ borderTopColor: palette.accent }}
              />
              <span>
                Loading real 3W sensor readings and running predictions for{' '}
                <span className="font-mono theme-accent-text">{selectedRecording}</span>…
              </span>
            </div>
          )}
        </div>

        {/* Main Content */}
        <main className="relative z-10 flex-1 mx-auto w-full max-w-7xl px-4 sm:px-6 pt-5 pb-28">
          <ErrorBoundary key={page}>
            <AnimatePresence mode="wait">
              <motion.div
                key={page}
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -8 }}
                transition={{ duration: 0.24, ease: [0.16, 1, 0.3, 1] }}
              >
                {page === 'overview' && (
                  <OverviewPage
                    replay={replay}
                    windowIdx={safeWindowIdx}
                    isPlaying={isPlaying}
                    onSeek={setWindowIdx}
                    onNavigate={setPage}
                    accentHex={palette.accent}
                  />
                )}
                {page === 'sensors' && (
                  <SensorMonitoringPage
                    replay={replay}
                    windowIdx={safeWindowIdx}
                    isPlaying={isPlaying}
                  />
                )}
                {page === 'detection' && (
                  <DetectionExplainPage
                    replay={replay}
                    windowIdx={safeWindowIdx}
                    isPlaying={isPlaying}
                    explanation={explanation}
                    shapError={shapError}
                    accentHex={palette.accent}
                  />
                )}
                {page === 'performance' && (
                  <ModelPerformancePage performance={performance} accentHex={palette.accent} />
                )}
              </motion.div>
            </AnimatePresence>
          </ErrorBoundary>
        </main>

        {/* Floating Spring-Magnified Dock */}
        <Dock items={dockItems} baseItemSize={44} magnification={62} distance={130} />
      </div>
    </ClickSpark>
  )
}
