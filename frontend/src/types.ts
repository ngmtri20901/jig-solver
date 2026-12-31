export interface HSVParams {
  h_min: number
  h_max: number
  s_min: number
  v_min: number
}

export interface EdgeData {
  edge_index: number // 0: Top, 1: Right, 2: Bottom, 3: Left
  edge_type: number // -1: Blank, 0: Flat, 1: Tab
  length: number
  curve: number[][]
  colors: number[][]
}

export interface PieceRecord {
  id: number
  batch_id: number
  crop_url: string
  center_x: number
  center_y: number
  center_x_ratio: number
  center_y_ratio: number
  bbox: number[]
  area: number
  edges: EdgeData[]
  mean_lab: number[]
  mean_hex: string
}

export interface BatchRecord {
  id: number
  created_at: string
  orig_url: string
  annotated_url: string
  width: number
  height: number
  scale_factor: number
  hsv_params: HSVParams
  piece_ids: number[]
}

export interface LockedCell {
  piece_id: number
  rotation_deg: number
}

export interface CandidateItem {
  piece_id: number
  rotation_deg: number
  score: number
  is_best_buddy: boolean
}

export type ConfidenceLevel = 'high' | 'medium' | 'low'

export interface GridCell {
  row: number
  col: number
  piece_id: number | null
  rotation_deg: number
  confidence: ConfidenceLevel
  locked: boolean
  score: number | null
  candidates: CandidateItem[]
}

export interface SolveResponse {
  rows: number
  cols: number
  cells: GridCell[]
  placed_count: number
  total_pieces: number
  locked_count: number
  backtracks_used: number
  elapsed_ms: number
}

export interface StateResponse {
  batches: BatchRecord[]
  pieces: PieceRecord[]
  locked_grid: Record<string, LockedCell>
  last_solve: SolveResponse | null
}

export interface BatchUploadResponse {
  batch: BatchRecord
  new_pieces: PieceRecord[]
}

export interface SearchRequest {
  top: number | null
  right: number | null
  bottom: number | null
  left: number | null
  target_hex: string | null
  exclude_locked: boolean
}

export interface SearchResultItem {
  piece_id: number
  rotation_deg: number
  edge_types: number[]
  color_distance: number | null
}

export function edgeSymbol(edgeType: number | null): string {
  if (edgeType === 1) return '+'
  if (edgeType === -1) return '-'
  if (edgeType === 0) return '|'
  return '?'
}

export function edgeLabel(edgeType: number | null): string {
  if (edgeType === 1) return 'Lồi'
  if (edgeType === -1) return 'Lõm'
  if (edgeType === 0) return 'Thẳng'
  return 'Bất kỳ'
}
