from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator, model_validator


class HSVParams(BaseModel):
    h_min: int = Field(default=85, ge=0, le=179)
    h_max: int = Field(default=140, ge=0, le=179)
    s_min: int = Field(default=60, ge=0, le=255)
    v_min: int = Field(default=20, ge=0, le=255)


class SegmentDebugStats(BaseModel):
    mode: str
    raw_contours: int = 0
    rejected_too_small: int = 0
    rejected_too_large: int = 0
    rejected_border: int = 0
    rejected_shape: int = 0
    kept: int = 0
    median_area: float = 0.0
    elapsed_ms: float = 0.0


class SegmentParams(BaseModel):
    mode: Literal["auto_lab", "sample_lab", "hsv"] = "auto_lab"
    delta_e: float = Field(default=15.0, ge=4.0, le=60.0)
    shadow_suppress: bool = True
    bg_samples: list[list[float]] = Field(default_factory=list)
    hsv: HSVParams = Field(default_factory=HSVParams)

    @model_validator(mode="before")
    @classmethod
    def coerce_legacy_hsv(cls, data: Any) -> Any:
        if isinstance(data, dict) and "mode" not in data and any(
            k in data for k in ("h_min", "h_max", "s_min", "v_min")
        ):
            return {
                "mode": "hsv",
                "hsv": {
                    "h_min": data.get("h_min", 85),
                    "h_max": data.get("h_max", 140),
                    "s_min": data.get("s_min", 60),
                    "v_min": data.get("v_min", 20),
                },
            }
        return data

    @field_validator("bg_samples")
    @classmethod
    def validate_bg_samples(cls, v: list[list[float]]) -> list[list[float]]:
        cleaned: list[list[float]] = []
        for pt in v[:10]:
            if len(pt) == 2:
                xr = max(0.0, min(1.0, float(pt[0])))
                yr = max(0.0, min(1.0, float(pt[1])))
                cleaned.append([round(xr, 5), round(yr, 5)])
        return cleaned


class EdgeData(BaseModel):
    edge_index: int = Field(ge=0, le=3)  # 0: Top, 1: Right, 2: Bottom, 3: Left
    edge_type: int = Field(ge=-1, le=1)  # -1: Blank, 0: Flat, 1: Tab
    length: float
    curve: list[list[float]]  # 50x2 normalized coordinates
    colors: list[list[float]]  # 50x3 CIELAB border samples
    is_internal: bool = False


class PieceRecord(BaseModel):
    id: int
    batch_id: int
    crop_url: str
    center_x: float
    center_y: float
    center_x_ratio: float
    center_y_ratio: float
    bbox: list[int]  # [x, y, w, h]
    area: float
    edges: list[EdgeData]  # length 4, ordered 0..3
    mean_lab: list[float]
    mean_hex: str
    cluster_id: int | None = None


class MergedBlobRecord(BaseModel):
    blob_id: int
    bbox: list[int]
    center_x_ratio: float
    center_y_ratio: float
    area: float
    estimated_pieces: int = 2
    suggested_rows: int = 1
    suggested_cols: int = 2


class BatchRecord(BaseModel):
    id: int
    created_at: str
    orig_url: str
    annotated_url: str
    mask_url: str | None = None
    width: int
    height: int
    scale_factor: float
    hsv_params: HSVParams = Field(default_factory=HSVParams)
    segment_params: SegmentParams = Field(default_factory=SegmentParams)
    debug_stats: SegmentDebugStats | None = None
    piece_ids: list[int] = Field(default_factory=list)
    merged_blobs: list[MergedBlobRecord] = Field(default_factory=list)


class ClusterMember(BaseModel):
    dr: int = Field(ge=0)
    dc: int = Field(ge=0)
    piece_id: int
    rotation_deg: int = 0

    @field_validator("rotation_deg")
    @classmethod
    def validate_rotation(cls, v: int) -> int:
        if v not in (0, 90, 180, 270):
            raise ValueError("rotation_deg must be one of 0, 90, 180, 270")
        return v


class ClusterRecord(BaseModel):
    id: int
    name: str
    source: Literal["image_rect", "manual"] = "manual"
    members: list[ClusterMember] = Field(default_factory=list)


class CreateClusterRequest(BaseModel):
    name: str | None = None
    members: list[ClusterMember]


class PromoteClusterRequest(BaseModel):
    blob_id: int
    rows: int = Field(ge=1, le=8)
    cols: int = Field(ge=1, le=8)
    name: str | None = None


class PromoteClusterResponse(BaseModel):
    batch: BatchRecord
    cluster: ClusterRecord
    new_pieces: list[PieceRecord]


class LockedCell(BaseModel):
    piece_id: int
    rotation_deg: int = 0

    @field_validator("rotation_deg")
    @classmethod
    def validate_rotation(cls, v: int) -> int:
        if v not in (0, 90, 180, 270):
            raise ValueError("rotation_deg must be one of 0, 90, 180, 270")
        return v


class CandidateItem(BaseModel):
    piece_id: int
    rotation_deg: int
    score: float
    is_best_buddy: bool = False


class GridCell(BaseModel):
    row: int
    col: int
    piece_id: int | None = None
    rotation_deg: int = 0
    confidence: Literal["high", "medium", "low"] = "low"
    locked: bool = False
    score: float | None = None
    cell_status: Literal["piece", "occupied", "ignored", "empty"] = "piece"
    candidates: list[CandidateItem] = Field(default_factory=list)


class OuterBorders(BaseModel):
    top: bool = True
    right: bool = True
    bottom: bool = True
    left: bool = True


class BoardFrontierEdge(BaseModel):
    row: int = Field(ge=0)
    col: int = Field(ge=0)
    direction: int = Field(ge=0, le=3)  # 0:Top, 1:Right, 2:Bottom, 3:Left (from hole cell)
    expected_piece_edge_type: int = Field(default=0, ge=-1, le=1)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    length: float = 200.0
    curve: list[list[float]] = Field(default_factory=list)
    colors: list[list[float]] = Field(default_factory=list)
    manual_override: bool = False


class BoardCellPrior(BaseModel):
    row: int = Field(ge=0)
    col: int = Field(ge=0)
    ref_mean_lab: list[float] = Field(default_factory=list)
    ref_edge_lab: list[list[float]] = Field(default_factory=list)  # 4x3 [Top, Right, Bottom, Left]


def _default_quad_corners() -> list[list[float]]:
    return [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]


class BoardContextState(BaseModel):
    reference_url: str | None = None
    reference_corners: list[list[float]] = Field(default_factory=_default_quad_corners)
    progress_url: str | None = None
    progress_warped_url: str | None = None
    progress_mask_url: str | None = None
    progress_corners: list[list[float]] = Field(default_factory=_default_quad_corners)
    grid_rows: int = Field(default=25, ge=1, le=100)
    grid_cols: int = Field(default=40, ge=1, le=120)
    outer_borders: OuterBorders = Field(default_factory=OuterBorders)
    table_bg_samples: list[list[float]] = Field(default_factory=list)
    bg_delta_e: float = Field(default=16.0, ge=4.0, le=60.0)
    cell_states: list[list[str]] = Field(default_factory=list)
    frontier_edges: list[BoardFrontierEdge] = Field(default_factory=list)
    cell_priors: list[BoardCellPrior] = Field(default_factory=list)
    hole_count: int = 0
    occupied_count: int = 0


class BoardAnalyzeRequest(BaseModel):
    grid_rows: int = Field(default=25, ge=1, le=100)
    grid_cols: int = Field(default=40, ge=1, le=120)
    reference_corners: list[list[float]] = Field(default_factory=_default_quad_corners)
    progress_corners: list[list[float]] = Field(default_factory=_default_quad_corners)
    outer_borders: OuterBorders = Field(default_factory=OuterBorders)
    table_bg_samples: list[list[float]] = Field(default_factory=list)
    bg_delta_e: float = Field(default=16.0, ge=4.0, le=60.0)
    preserve_manual_cells: bool = False


class BoardCellUpdate(BaseModel):
    row: int = Field(ge=0)
    col: int = Field(ge=0)
    state: Literal["occupied", "hole", "ignored"]


class BoardCellsPatchRequest(BaseModel):
    updates: list[BoardCellUpdate] = Field(default_factory=list)


class BoardFrontierPatchRequest(BaseModel):
    row: int = Field(ge=0)
    col: int = Field(ge=0)
    direction: int = Field(ge=0, le=3)
    expected_piece_edge_type: int = Field(ge=-1, le=1)


class SolveRequest(BaseModel):
    mode: Literal["auto", "border_only", "grid_2d", "board_hole"] = "auto"
    target_cols: int | None = Field(default=None, ge=1, le=200)
    w_shape: float = Field(default=0.7, ge=0.0, le=1.0)
    w_color: float = Field(default=0.3, ge=0.0, le=1.0)
    length_tol: float = Field(default=0.12, ge=0.02, le=0.5)
    beam_width: int = Field(default=10, ge=1, le=50)
    w_ref: float = Field(default=0.35, ge=0.0, le=2.0)
    w_frontier: float = Field(default=0.65, ge=0.0, le=2.0)
    strict_frontier_types: bool = False


class SolveResponse(BaseModel):
    rows: int
    cols: int
    cells: list[GridCell]
    placed_count: int
    total_pieces: int
    locked_count: int
    backtracks_used: int
    elapsed_ms: float
    mode_used: str = "grid_2d"


class PiecePatchRequest(BaseModel):
    edge_types: list[int]

    @field_validator("edge_types")
    @classmethod
    def validate_edge_types(cls, v: list[int]) -> list[int]:
        if len(v) != 4 or any(t not in (-1, 0, 1) for t in v):
            raise ValueError("edge_types must have length 4 with values in {-1, 0, 1}")
        return v


class LockGridRequest(BaseModel):
    row: int = Field(ge=0)
    col: int = Field(ge=0)
    piece_id: int | None = None
    rotation_deg: int = 0
    locked: bool = True

    @field_validator("rotation_deg")
    @classmethod
    def validate_rotation(cls, v: int) -> int:
        if v not in (0, 90, 180, 270):
            raise ValueError("rotation_deg must be one of 0, 90, 180, 270")
        return v


class SearchRequest(BaseModel):
    top: int | None = Field(default=None, ge=-1, le=1)
    right: int | None = Field(default=None, ge=-1, le=1)
    bottom: int | None = Field(default=None, ge=-1, le=1)
    left: int | None = Field(default=None, ge=-1, le=1)
    target_hex: str | None = None
    exclude_locked: bool = False


class SearchResultItem(BaseModel):
    piece_id: int
    rotation_deg: int
    edge_types: list[int]
    color_distance: float | None = None


class StateResponse(BaseModel):
    batches: list[BatchRecord]
    pieces: list[PieceRecord]
    locked_grid: dict[str, LockedCell]
    last_solve: SolveResponse | None = None
    clusters: list[ClusterRecord] = Field(default_factory=list)
    reference_board_url: str | None = None
    board_context: BoardContextState = Field(default_factory=BoardContextState)


class BatchUploadResponse(BaseModel):
    batch: BatchRecord
    new_pieces: list[PieceRecord]
