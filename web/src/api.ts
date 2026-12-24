import type { IngestResult, NewDocument, QueryResponse, Stats } from './types'

// In `npm run dev` the page lives on :5173 and calls the API on :8000 (the API allows that
// origin). In a build served by FastAPI at /ui/ the API is the same origin, so the base is empty.
const DEFAULT_BASE = import.meta.env.DEV ? 'http://localhost:8000' : ''
export const API_BASE: string = String(import.meta.env.VITE_API_URL ?? DEFAULT_BASE).replace(/\/$/, '')

export class ApiError extends Error {
  status: number | null

  constructor(message: string, status: number | null = null) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

// FastAPI reports a bad request as {"detail": "..."} or {"detail": [{"msg": "..."}]}.
function describeDetail(detail: unknown): string {
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    return detail
      .map((d) => (d && typeof d === 'object' && 'msg' in d ? String((d as { msg: unknown }).msg) : ''))
      .filter(Boolean)
      .join('; ')
  }
  return ''
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(`${API_BASE}${path}`, init)
  } catch {
    const where = API_BASE || window.location.origin
    throw new ApiError(`Can't reach the API at ${where}. Start it with: uvicorn verityrag.api:app --port 8000`)
  }
  if (!res.ok) {
    let detail = ''
    try {
      detail = describeDetail(((await res.json()) as { detail?: unknown }).detail)
    } catch {
      // The body was not JSON; the status line is all there is to report.
    }
    throw new ApiError(`The API answered ${res.status}${detail ? `: ${detail}` : ''}`, res.status)
  }
  return (await res.json()) as T
}

const jsonPost = (body: unknown): RequestInit => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

export const getStats = () => request<Stats>('/stats')
export const ask = (question: string) => request<QueryResponse>('/query', jsonPost({ question }))
export const ingest = (doc: NewDocument) => request<IngestResult>('/ingest', jsonPost(doc))

export const errorMessage = (e: unknown): string => (e instanceof Error ? e.message : String(e))
