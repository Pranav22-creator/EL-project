import type {
  HealthResponse,
  PerformanceResponse,
  RecordingItem,
  ReplayResponse,
  ShapExplanation,
  WellItem,
} from '../types/api'

async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(`/api${url}`)
  if (!res.ok) {
    let msg = `HTTP ${res.status}`
    try {
      const data = await res.json()
      if (data?.detail) msg = String(data.detail)
    } catch {
      // ignore parse error
    }
    throw new Error(msg)
  }
  return (await res.json()) as T
}

export const api = {
  health: () => getJson<HealthResponse>('/health'),
  wells: () => getJson<{ count: number; wells: WellItem[] }>('/wells'),
  recordings: (wellId: string) =>
    getJson<{ count: number; recordings: RecordingItem[] }>(
      `/recordings?well_id=${encodeURIComponent(wellId)}`
    ),
  replay: (recordingId: string) =>
    getJson<ReplayResponse>(`/replay/${encodeURIComponent(recordingId)}`),
  explain: (recordingId: string, windowIdx: number) =>
    getJson<ShapExplanation>(
      `/replay/${encodeURIComponent(recordingId)}/explain/${windowIdx}`
    ),
  performance: () => getJson<PerformanceResponse>('/performance'),
}
