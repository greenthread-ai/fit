import type { FitRequest, FitResponse, PlanRequest, PlanResponse, SkuRow } from './types'

export async function postFit(req: FitRequest, signal?: AbortSignal): Promise<FitResponse> {
  const r = await fetch('/api/v1/fit', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
    signal,
  })
  const body = (await r.json()) as FitResponse
  if (!r.ok) {
    const msg = body.error ? `${body.error.code}: ${body.error.message}` : `HTTP ${r.status}`
    throw new Error(msg)
  }
  return body
}

export async function postPlan(req: PlanRequest, signal?: AbortSignal): Promise<PlanResponse> {
  const r = await fetch('/api/v1/plan', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
    signal,
  })
  const body = (await r.json()) as PlanResponse
  if (!r.ok) {
    const msg = body.error ? `${body.error.code}: ${body.error.message}` : `HTTP ${r.status}`
    throw new Error(msg)
  }
  return body
}

export async function fetchGPUs(): Promise<SkuRow[]> {
  const r = await fetch('/api/v1/gpus')
  const body = (await r.json()) as { gpus: SkuRow[] }
  return body.gpus
}
