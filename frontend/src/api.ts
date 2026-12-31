import type {
  BatchUploadResponse,
  HSVParams,
  LockedCell,
  PieceRecord,
  SearchRequest,
  SearchResultItem,
  SolveResponse,
  StateResponse,
} from './types'

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `HTTP ${res.status}`
    try {
      const body = await res.json()
      if (body?.detail) msg = String(body.detail)
    } catch {
      // ignore parse failure
    }
    throw new Error(msg)
  }
  return (await res.json()) as T
}

export async function fetchState(): Promise<StateResponse> {
  return handleJson<StateResponse>(await fetch('/api/state'))
}

export async function uploadBatch(
  file: File,
  hsv: HSVParams
): Promise<BatchUploadResponse> {
  const form = new FormData()
  form.append('file', file)
  form.append('h_min', String(hsv.h_min))
  form.append('h_max', String(hsv.h_max))
  form.append('s_min', String(hsv.s_min))
  form.append('v_min', String(hsv.v_min))
  return handleJson<BatchUploadResponse>(
    await fetch('/api/batches', { method: 'POST', body: form })
  )
}

export async function resegmentBatch(
  batchId: number,
  hsv: HSVParams
): Promise<BatchUploadResponse> {
  return handleJson<BatchUploadResponse>(
    await fetch(`/api/batches/${batchId}/resegment`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(hsv),
    })
  )
}

export async function deleteBatch(batchId: number): Promise<{ deleted: boolean }> {
  return handleJson<{ deleted: boolean }>(
    await fetch(`/api/batches/${batchId}`, { method: 'DELETE' })
  )
}

export async function patchPieceEdges(
  pieceId: number,
  edgeTypes: number[]
): Promise<PieceRecord> {
  return handleJson<PieceRecord>(
    await fetch(`/api/pieces/${pieceId}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ edge_types: edgeTypes }),
    })
  )
}

export async function deletePiece(pieceId: number): Promise<{ deleted: boolean }> {
  return handleJson<{ deleted: boolean }>(
    await fetch(`/api/pieces/${pieceId}`, { method: 'DELETE' })
  )
}

export async function runSolve(): Promise<SolveResponse> {
  return handleJson<SolveResponse>(await fetch('/api/solve', { method: 'POST' }))
}

export async function setGridLock(params: {
  row: number
  col: number
  piece_id: number | null
  rotation_deg: number
  locked: boolean
}): Promise<Record<string, LockedCell>> {
  return handleJson<Record<string, LockedCell>>(
    await fetch('/api/grid/lock', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
    })
  )
}

export async function searchPieces(req: SearchRequest): Promise<SearchResultItem[]> {
  return handleJson<SearchResultItem[]>(
    await fetch('/api/search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req),
    })
  )
}
