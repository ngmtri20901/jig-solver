import type {
  AuthStatus,
  BatchUploadResponse,
  BoardAnalyzeRequest,
  BoardContextState,
  ClusterMember,
  ClusterRecord,
  LockedCell,
  PieceRecord,
  PromoteClusterResponse,
  SearchRequest,
  SearchResultItem,
  SegmentParams,
  SolveRequest,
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

export async function fetchAuthMe(): Promise<AuthStatus> {
  return handleJson<AuthStatus>(await fetch('/api/auth/me', { credentials: 'same-origin' }))
}

export async function login(
  username: string,
  password: string
): Promise<{ authenticated: boolean; username: string; session_days: number }> {
  return handleJson(
    await fetch('/api/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      credentials: 'same-origin',
      body: JSON.stringify({ username, password }),
    })
  )
}

export async function logout(): Promise<{ authenticated: boolean }> {
  return handleJson(
    await fetch('/api/auth/logout', { method: 'POST', credentials: 'same-origin' })
  )
}

export async function fetchState(): Promise<StateResponse> {
  return handleJson<StateResponse>(await fetch('/api/state'))
}

export async function uploadBatch(
  file: File,
  params: SegmentParams
): Promise<BatchUploadResponse> {
  const form = new FormData()
  form.append('file', file)
  form.append('mode', params.mode)
  form.append('delta_e', String(params.delta_e))
  form.append('shadow_suppress', String(params.shadow_suppress))
  form.append('bg_samples_json', JSON.stringify(params.bg_samples))
  form.append('h_min', String(params.hsv.h_min))
  form.append('h_max', String(params.hsv.h_max))
  form.append('s_min', String(params.hsv.s_min))
  form.append('v_min', String(params.hsv.v_min))
  return handleJson<BatchUploadResponse>(
    await fetch('/api/batches', { method: 'POST', body: form })
  )
}

export async function resegmentBatch(
  batchId: number,
  params: SegmentParams
): Promise<BatchUploadResponse> {
  return handleJson<BatchUploadResponse>(
    await fetch(`/api/batches/${batchId}/resegment`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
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

export async function runSolve(req?: SolveRequest): Promise<SolveResponse> {
  return handleJson<SolveResponse>(
    await fetch('/api/solve', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req ?? { mode: 'auto', target_cols: null }),
    })
  )
}

export async function clearGridLocks(): Promise<Record<string, LockedCell>> {
  return handleJson<Record<string, LockedCell>>(
    await fetch('/api/grid/locks', { method: 'DELETE' })
  )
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

export async function promoteCluster(
  batchId: number,
  params: { blob_id: number; rows: number; cols: number; name?: string }
): Promise<PromoteClusterResponse> {
  return handleJson<PromoteClusterResponse>(
    await fetch(`/api/batches/${batchId}/promote-cluster`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
    })
  )
}

export async function createCluster(params: {
  name?: string
  members: ClusterMember[]
}): Promise<ClusterRecord> {
  return handleJson<ClusterRecord>(
    await fetch('/api/clusters', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
    })
  )
}

export async function deleteCluster(clusterId: number): Promise<{ deleted: boolean }> {
  return handleJson<{ deleted: boolean }>(
    await fetch(`/api/clusters/${clusterId}`, { method: 'DELETE' })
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

export async function uploadReferenceBoard(
  file: File
): Promise<{ reference_board_url: string }> {
  const form = new FormData()
  form.append('file', file)
  return handleJson<{ reference_board_url: string }>(
    await fetch('/api/reference-board', { method: 'POST', body: form })
  )
}

export async function deleteReferenceBoard(): Promise<{ deleted: boolean }> {
  return handleJson<{ deleted: boolean }>(
    await fetch('/api/reference-board', { method: 'DELETE' })
  )
}

export async function uploadProgressBoard(file: File): Promise<BoardContextState> {
  const form = new FormData()
  form.append('file', file)
  return handleJson<BoardContextState>(
    await fetch('/api/board/progress', { method: 'POST', body: form })
  )
}

export async function deleteProgressBoard(): Promise<BoardContextState> {
  return handleJson<BoardContextState>(
    await fetch('/api/board/progress', { method: 'DELETE' })
  )
}

export async function autoAlignBoard(): Promise<{
  matched: boolean
  corners: number[][] | null
}> {
  return handleJson(await fetch('/api/board/auto-align', { method: 'POST' }))
}

export async function analyzeBoard(req: BoardAnalyzeRequest): Promise<BoardContextState> {
  return handleJson<BoardContextState>(
    await fetch('/api/board/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req),
    })
  )
}

export async function patchBoardCells(
  updates: { row: number; col: number; state: 'occupied' | 'hole' | 'ignored' }[]
): Promise<BoardContextState> {
  return handleJson<BoardContextState>(
    await fetch('/api/board/cells', {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ updates }),
    })
  )
}

export async function patchBoardFrontier(params: {
  row: number
  col: number
  direction: number
  expected_piece_edge_type: number
}): Promise<BoardContextState> {
  return handleJson<BoardContextState>(
    await fetch('/api/board/frontier', {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
    })
  )
}
