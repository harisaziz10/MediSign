/** Thin wrapper around the FastAPI backend. Everything goes through /api. */

export const API_BASE = '/api'

export interface SignInfo {
  name: string
  category: string
  description: string
  examples: number
  has_reference: boolean
}

export interface HealthInfo {
  status: string
  model_loaded: boolean
  backend: string
  n_classes: number
  seq_len: number
  n_features: number
  version: string
}

export interface ReferenceClip {
  sign: string
  frames: number[][][] // (T, 75, 3)
  hands: number[][] // (T, 2)
  n_frames: number
  n_points: number
  n_examples?: number
  placeholder?: boolean
}

export interface Prediction {
  sign: string | null
  confidence: number
  state: 'idle' | 'signing' | 'result'
  emitted?: boolean
  reason?: string
  frames?: number
  top?: Array<{ sign: string; confidence: number }>
  warning?: string
  error?: string
}

export class ApiError extends Error {
  constructor(message: string, readonly status?: number) {
    super(message)
    this.name = 'ApiError'
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(`${API_BASE}${path}`, {
      headers: { 'Content-Type': 'application/json' },
      ...init,
    })
  } catch {
    throw new ApiError('Cannot reach the MediSign backend. Is it running on port 8000?')
  }
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = await res.json()
      detail = body.detail ?? detail
    } catch {
      /* keep statusText */
    }
    throw new ApiError(detail, res.status)
  }
  return (await res.json()) as T
}

export const api = {
  health: () => request<HealthInfo>('/health'),
  signs: () => request<SignInfo[]>('/signs'),
  config: () => request<Record<string, unknown>>('/config'),
  reference: (sign: string) => request<ReferenceClip>(`/reference/${encodeURIComponent(sign)}`),

  recognizeClip: (frames: number[][]) =>
    request<Prediction>('/recognize', { method: 'POST', body: JSON.stringify({ frames }) }),

  feedback: (payload: {
    frames: number[][]
    label: string
    signer_id?: string
    consent: boolean
    note?: string
  }) => request<{ saved: string }>('/feedback', { method: 'POST', body: JSON.stringify(payload) }),

  collect: (payload: {
    frames: number[][]
    label: string
    signer_id: string
    consent: boolean
  }) => request<{ saved: string }>('/collect', { method: 'POST', body: JSON.stringify(payload) }),

  listCollected: (signerId?: string) =>
    request<Array<Record<string, string>>>(
      `/collect${signerId ? `?signer_id=${encodeURIComponent(signerId)}` : ''}`,
    ),

  deleteCollected: (clipId: string) =>
    request<{ deleted: string }>(`/collect/${encodeURIComponent(clipId)}`, { method: 'DELETE' }),
}

/** WebSocket URL for live recognition, on whatever origin the app is served from. */
export function wsUrl(): string {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${proto}//${location.host}${API_BASE}/ws/recognize`
}
