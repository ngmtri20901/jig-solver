export interface HSVParams {
  h_min: number
  h_max: number
  s_min: number
  v_min: number
}

export type SegmentMode = 'auto_lab' | 'sample_lab' | 'hsv'

export interface SegmentParams {
  mode: SegmentMode
  delta_e: number
  shadow_suppress: boolean
  bg_samples: [number, number][]
  hsv: HSVParams
}

export interface SegmentDebugStats {
  mode: string
  raw_contours: number
  rejected_too_small: number
  rejected_too_large: number
  rejected_border: number
  rejected_shape: number
  kept: number
  median_area: number
  elapsed_ms: number
}

export interface EdgeData {
  edge_index: number // 0: Top, 1: Right, 2: Bottom, 3: Left
  edge_type: number // -1: Blank, 0: Flat, 1: Tab
  length: number
  curve: number[][]
  colors: number[][]
  is_internal?: boolean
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
  cluster_id?: number | null
}

export interface MergedBlobRecord {
  blob_id: number
  bbox: number[]
  center_x_ratio: number
  center_y_ratio: number
  area: number
  estimated_pieces: number
  suggested_rows: number
  suggested_cols: number
}

export interface BatchRecord {
  id: number
  created_at: string
  orig_url: string
  annotated_url: string
  mask_url?: string | null
  width: number
  height: number
  scale_factor: number
  hsv_params: HSVParams
  segment_params?: SegmentParams
  debug_stats?: SegmentDebugStats | null
  piece_ids: number[]
  merged_blobs?: MergedBlobRecord[]
}

export interface ClusterMember {
  dr: number
  dc: number
  piece_id: number
  rotation_deg: number
}

export interface ClusterRecord {
  id: number
  name: string
  source: 'image_rect' | 'manual'
  members: ClusterMember[]
}

export interface PromoteClusterResponse {
  batch: BatchRecord
  cluster: ClusterRecord
  new_pieces: PieceRecord[]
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

export type GridCellStatus = 'piece' | 'occupied' | 'ignored' | 'empty'

export interface GridCell {
  row: number
  col: number
  piece_id: number | null
  rotation_deg: number
  confidence: ConfidenceLevel
  locked: boolean
  score: number | null
  cell_status?: GridCellStatus
  candidates: CandidateItem[]
}

export interface OuterBorders {
  top: boolean
  right: boolean
  bottom: boolean
  left: boolean
}

export interface BoardFrontierEdge {
  row: number
  col: number
  direction: number
  expected_piece_edge_type: number
  confidence: number
  length: number
  curve: number[][]
  colors: number[][]
  manual_override: boolean
}

export interface BoardCellPrior {
  row: number
  col: number
  ref_mean_lab: number[]
  ref_edge_lab: number[][]
}

export interface BoardContextState {
  reference_url: string | null
  reference_corners: number[][]
  progress_url: string | null
  progress_warped_url: string | null
  progress_mask_url: string | null
  progress_corners: number[][]
  grid_rows: number
  grid_cols: number
  outer_borders: OuterBorders
  table_bg_samples: number[][]
  bg_delta_e: number
  cell_states: string[][]
  frontier_edges: BoardFrontierEdge[]
  cell_priors: BoardCellPrior[]
  hole_count: number
  occupied_count: number
}

export interface BoardAnalyzeRequest {
  grid_rows: number
  grid_cols: number
  reference_corners: number[][]
  progress_corners: number[][]
  outer_borders: OuterBorders
  table_bg_samples: number[][]
  bg_delta_e: number
  preserve_manual_cells?: boolean
}

export type SolveMode = 'auto' | 'border_only' | 'grid_2d' | 'board_hole'

export interface SolveRequest {
  mode: SolveMode
  target_cols: number | null
  w_ref?: number
  w_frontier?: number
  strict_frontier_types?: boolean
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
  mode_used?: string
}

export interface AuthStatus {
  auth_enabled: boolean
  authenticated: boolean
  username: string | null
}

export interface StateResponse {
  batches: BatchRecord[]
  pieces: PieceRecord[]
  locked_grid: Record<string, LockedCell>
  last_solve: SolveResponse | null
  clusters?: ClusterRecord[]
  reference_board_url?: string | null
  board_context?: BoardContextState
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
