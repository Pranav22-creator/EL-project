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
} from '../types/api'

const API_BASE = '/api'

async function fetchJson<T>(url: string): Promise<T> {
  const resp = await fetch(`${API_BASE}${url}`)
  if (!resp.ok) {
    let detail = `HTTP ${resp.status} ${resp.statusText}`
    try {
      const body = await resp.json()
      if (body?.detail) detail = String(body.detail)
    } catch {
      // keep status text
    }
    throw new Error(detail)
  }
  return (await resp.json()) as T
}

export const api = {
  getHealth: () => fetchJson<HealthResponse>('/health'),
  getWells: () => fetchJson<{ count: number; wells: WellSummary[] }>('/wells'),
  getRecordings: (wellId?: string) => {
    const q = wellId ? `?well_id=${encodeURIComponent(wellId)}` : ''
    return fetchJson<{ count: number; recordings: RecordingSummary[] }>(`/recordings${q}`)
  },
  getReplay: (recordingId: string) =>
    fetchJson<ReplayResponse>(`/replay/${encodeURIComponent(recordingId)}`),
  getLocalShap: (recordingId: string, windowIdx: number) =>
    fetchJson<LocalShapResponse>(
      `/replay/${encodeURIComponent(recordingId)}/explain/${windowIdx}`
    ),
  getValidation: () => fetchJson<ValidationBundle>('/validation'),
  getModelComparison: () => fetchJson<ModelComparisonResponse>('/model-comparison'),
  getGlobalShap: () => fetchJson<GlobalShapResponse>('/explainability/global'),
  getErrorAnalysis: () => fetchJson<ErrorAnalysisResponse>('/error-analysis'),
  getReport: () => fetchJson<{ markdown: string }>('/report'),
}

