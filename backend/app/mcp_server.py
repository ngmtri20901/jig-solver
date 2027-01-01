from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Literal

from mcp.server.fastmcp import FastMCP, Image

from .mcp_backend import SkySolverBackend, create_backend
from .models import (
    BoardFrontierPatchRequest,
    LockGridRequest,
    PieceRecord,
    PromoteClusterRequest,
    SearchRequest,
    SolveRequest,
)
from .visuals import (
    encode_jpeg,
    render_board_view as _render_board_view_jpg,
    render_board_vs_reference as _render_board_vs_reference_jpg,
    render_candidate_previews_2x2 as _render_candidate_previews_jpg,
    render_contact_sheet as _render_contact_sheet_jpg,
    render_merged_blobs_grid as _render_merged_blobs_jpg,
    render_tray_locator as _render_tray_locator_jpg,
    resize_max_dim,
)

mcp = FastMCP("SkySolver")
_backend: SkySolverBackend | None = None


def get_backend() -> SkySolverBackend:
    global _backend
    if _backend is None:
        _backend = create_backend()
    return _backend


def set_backend(backend: SkySolverBackend | None) -> None:
    """Allow tests to inject an isolated backend instance."""
    global _backend
    _backend = backend


def _edge_types(piece: PieceRecord) -> list[int]:
    by_idx = {e.edge_index: e.edge_type for e in piece.edges}
    return [by_idx.get(i, 0) for i in range(4)]


# =====================================================================
# Group 1 — Auto-QA & Pool Cleanup
# =====================================================================


@mcp.tool()
def get_pool_summary() -> dict:
    """Get summary statistics of the SkySolver piece pool, batches, clusters, locks, and solver status."""
    st = get_backend().get_state()
    locked_ids = {lk.piece_id for lk in st.locked_grid.values()}
    flat_pieces = [
        p.id for p in st.pieces if any((not e.is_internal) and e.edge_type == 0 for e in p.edges)
    ]
    corner_pieces = [
        p.id
        for p in st.pieces
        if sum(1 for e in p.edges if (not e.is_internal) and e.edge_type == 0) >= 2
    ]
    merged_blobs_total = sum(len(b.merged_blobs) for b in st.batches)
    return {
        "batches": len(st.batches),
        "total_pieces": len(st.pieces),
        "flat_pieces": len(flat_pieces),
        "corner_pieces": len(corner_pieces),
        "clusters": len(st.clusters),
        "locked_count": len(st.locked_grid),
        "unused_count": max(0, len(st.pieces) - len(locked_ids)),
        "merged_blobs_total": merged_blobs_total,
        "has_reference_board": bool(st.reference_board_url),
        "reference_board_url": st.reference_board_url,
        "last_solve": (
            {
                "rows": st.last_solve.rows,
                "cols": st.last_solve.cols,
                "placed_count": st.last_solve.placed_count,
                "locked_count": st.last_solve.locked_count,
                "mode_used": st.last_solve.mode_used,
                "elapsed_ms": st.last_solve.elapsed_ms,
                "backtracks_used": st.last_solve.backtracks_used,
            }
            if st.last_solve
            else None
        ),
        "batches_detail": [
            {
                "id": b.id,
                "pieces": len(b.piece_ids),
                "merged_blobs": len(b.merged_blobs),
                "scale_factor": b.scale_factor,
            }
            for b in st.batches
        ],
    }


@mcp.tool()
def get_contact_sheet(
    batch_id: int | None = None,
    piece_ids: list[int] | None = None,
    only_unlocked: bool = False,
    limit: int = 25,
    offset: int = 0,
) -> list:
    """
    Render up to ~25 cropped pieces with #ID, cluster tag, lock status, and 4 colored edge symbols
    (|=Flat, +=Tab, -=Blank, ==Internal) into ONE compact JPEG Contact Sheet for fast visual QA.
    """
    backend = get_backend()
    st = backend.get_state()
    locked_ids = {lk.piece_id for lk in st.locked_grid.values()}

    selected = list(st.pieces)
    if batch_id is not None:
        selected = [p for p in selected if p.batch_id == batch_id]
    if piece_ids is not None:
        wanted = set(piece_ids)
        selected = [p for p in selected if p.id in wanted]
    if only_unlocked:
        selected = [p for p in selected if p.id not in locked_ids]

    total_matched = len(selected)
    limit = max(1, min(30, int(limit)))
    offset = max(0, int(offset))
    page = selected[offset : offset + limit]
    if not page:
        return [json.dumps({"total_matched": total_matched, "shown": 0, "items": []})]

    title = (
        f"Contact Sheet | batch={batch_id or 'all'} | "
        f"showing {offset + 1}-{offset + len(page)} of {total_matched}"
    )
    jpg = _render_contact_sheet_jpg(
        page,
        load_rgba=backend.load_piece_rgba,
        locked_piece_ids=locked_ids,
        cols=5,
        title=title,
    )
    meta = {
        "total_matched": total_matched,
        "offset": offset,
        "shown": len(page),
        "piece_ids": [p.id for p in page],
        "legend": {"|": "Flat(0)", "+": "Tab(1)", "-": "Blank(-1)", "=": "Internal"},
    }
    return [Image(data=jpg, format="jpeg"), json.dumps(meta, ensure_ascii=False)]


@mcp.tool()
def update_piece_edges(piece_id: int, edge_types: list[int]) -> dict:
    """
    Manually fix the 4 edge types [top, right, bottom, left] of a piece.
    Values must be in {-1: Blank, 0: Flat, 1: Tab}.
    """
    if len(edge_types) != 4 or any(t not in (-1, 0, 1) for t in edge_types):
        raise ValueError("edge_types must be a list of 4 integers in {-1, 0, 1}")
    updated = get_backend().update_piece_edges(piece_id, [int(t) for t in edge_types])
    if updated is None:
        raise ValueError(f"Piece #{piece_id} not found")
    return {
        "id": updated.id,
        "batch_id": updated.batch_id,
        "edge_types": _edge_types(updated),
        "mean_hex": updated.mean_hex,
    }


@mcp.tool()
def delete_piece(piece_id: int) -> dict:
    """Delete a noisy/invalid piece from the pool."""
    ok = get_backend().delete_piece(piece_id)
    if not ok:
        raise ValueError(f"Piece #{piece_id} not found")
    return {"deleted": True, "piece_id": piece_id}


@mcp.tool()
def get_merged_blobs_preview(batch_id: int) -> list:
    """Show cropped previews of touching/merged blobs (Dinh #id) detected in a batch."""
    backend = get_backend()
    st = backend.get_state()
    batch = next((b for b in st.batches if b.id == batch_id), None)
    if batch is None:
        raise ValueError(f"Batch #{batch_id} not found")
    img = backend.load_batch_bgr(batch)
    if img is None:
        raise ValueError(f"Original image for batch #{batch_id} not available")
    jpg = _render_merged_blobs_jpg(batch, img, batch.merged_blobs)
    meta = {
        "batch_id": batch_id,
        "blobs": [mb.model_dump() for mb in batch.merged_blobs],
    }
    return [Image(data=jpg, format="jpeg"), json.dumps(meta, ensure_ascii=False)]


@mcp.tool()
def promote_merged_blob(
    batch_id: int, blob_id: int, rows: int, cols: int, name: str | None = None
) -> dict:
    """Promote a touching rectangular blob (Dinh #blob_id) into a rigid cluster of rows x cols pieces."""
    res = get_backend().promote_cluster(
        batch_id,
        PromoteClusterRequest(blob_id=blob_id, rows=rows, cols=cols, name=name),
    )
    if res is None:
        raise ValueError(f"Blob #{blob_id} in batch #{batch_id} not found")
    return {
        "cluster_id": res.cluster.id,
        "name": res.cluster.name,
        "new_piece_ids": [p.id for p in res.new_pieces],
    }


# =====================================================================
# Group 2 — Visual Tie-Breaker (Killer Feature)
# =====================================================================


@mcp.tool()
def get_uncertain_cells(
    confidence: list[str] | None = None,
    limit: int = 10,
) -> dict:
    """
    List unlocked solver cells where the solver is uncertain (default: medium/low confidence),
    sorted by tightest score ratio (hardest ambiguity first).
    """
    st = get_backend().get_state()
    if st.last_solve is None:
        return {"has_solve": False, "cells": []}
    wanted = set(confidence or ["low", "medium"])
    items: list[dict] = []
    for cell in st.last_solve.cells:
        if cell.locked or cell.piece_id is None:
            continue
        if cell.confidence not in wanted:
            continue
        cands = cell.candidates
        ratio: float | None = None
        if len(cands) >= 2:
            ratio = round(cands[1].score / (cands[0].score + 1e-6), 3)
        items.append(
            {
                "row": cell.row,
                "col": cell.col,
                "piece_id": cell.piece_id,
                "rotation_deg": cell.rotation_deg,
                "confidence": cell.confidence,
                "score": cell.score,
                "ratio_2_over_1": ratio,
                "top_candidates": [c.model_dump() for c in cands[:5]],
            }
        )
    items.sort(key=lambda x: (0 if x["confidence"] == "low" else 1, x["ratio_2_over_1"] or 0.0))
    return {
        "has_solve": True,
        "rows": st.last_solve.rows,
        "cols": st.last_solve.cols,
        "total_matching": len(items),
        "cells": items[: max(1, min(50, int(limit)))],
    }


@mcp.tool()
def render_candidate_previews(row: int, col: int) -> list:
    """
    Render a 2x2 visual tie-breaker JPEG placing the Top 4 candidates for (row, col)
    tightly inside its 3x3 neighborhood so you can visually judge gradient & seam continuity.
    """
    backend = get_backend()
    st = backend.get_state()
    if st.last_solve is None:
        raise ValueError("No solve result yet. Call run_solver first.")
    grid_lookup = {(c.row, c.col): c for c in st.last_solve.cells}
    target = grid_lookup.get((row, col))
    if target is None:
        raise ValueError(f"Cell ({row}, {col}) is outside grid {st.last_solve.rows}x{st.last_solve.cols}")
    pieces_by_id = {p.id: p for p in st.pieces}
    prog_warped = backend.load_progress_warped_bgr()
    jpg = _render_candidate_previews_jpg(
        row=row,
        col=col,
        candidates=target.candidates,
        grid_lookup=grid_lookup,
        pieces_by_id=pieces_by_id,
        load_rgba=backend.load_piece_rgba,
        progress_warped_bgr=prog_warped,
        grid_rows=st.last_solve.rows,
        grid_cols=st.last_solve.cols,
    )
    meta = {
        "row": row,
        "col": col,
        "current_piece_id": target.piece_id,
        "current_rotation_deg": target.rotation_deg,
        "confidence": target.confidence,
        "locked": target.locked,
        "candidates": [c.model_dump() for c in target.candidates[:4]],
    }
    return [Image(data=jpg, format="jpeg"), json.dumps(meta, ensure_ascii=False)]


@mcp.tool()
def render_board_view(
    row_start: int | None = None,
    row_end: int | None = None,
    col_start: int | None = None,
    col_end: int | None = None,
) -> list:
    """Render the current solved board (or a sub-window) tightly with confidence borders and #ID."""
    backend = get_backend()
    st = backend.get_state()
    if st.last_solve is None:
        raise ValueError("No solve result yet. Call run_solver first.")
    pieces_by_id = {p.id: p for p in st.pieces}
    prog_warped = backend.load_progress_warped_bgr()
    jpg = _render_board_view_jpg(
        st.last_solve,
        pieces_by_id=pieces_by_id,
        load_rgba=backend.load_piece_rgba,
        row_start=row_start,
        row_end=row_end,
        col_start=col_start,
        col_end=col_end,
        progress_warped_bgr=prog_warped,
    )
    meta = {
        "rows": st.last_solve.rows,
        "cols": st.last_solve.cols,
        "placed_count": st.last_solve.placed_count,
        "locked_count": st.last_solve.locked_count,
        "mode_used": st.last_solve.mode_used,
    }
    return [Image(data=jpg, format="jpeg"), json.dumps(meta, ensure_ascii=False)]


# =====================================================================
# Group 3 — Solver Control & Locking
# =====================================================================


@mcp.tool()
def run_solver(
    mode: Literal["auto", "border_only", "grid_2d", "board_hole"] = "auto",
    target_cols: int | None = None,
    w_shape: float = 0.7,
    w_color: float = 0.3,
    length_tol: float = 0.12,
    beam_width: int = 10,
    w_ref: float = 0.35,
    w_frontier: float = 0.65,
    strict_frontier_types: bool = False,
) -> dict:
    """Re-run the global SkySolver algorithm (supports board_hole wavefront mode)."""
    req = SolveRequest(
        mode=mode,
        target_cols=target_cols,
        w_shape=w_shape,
        w_color=w_color,
        length_tol=length_tol,
        beam_width=beam_width,
        w_ref=w_ref,
        w_frontier=w_frontier,
        strict_frontier_types=strict_frontier_types,
    )
    res = get_backend().run_solver(req)
    conf_counts = {"high": 0, "medium": 0, "low": 0}
    for c in res.cells:
        if c.piece_id is not None:
            conf_counts[c.confidence] = conf_counts.get(c.confidence, 0) + 1
    return {
        "rows": res.rows,
        "cols": res.cols,
        "placed_count": res.placed_count,
        "total_pieces": res.total_pieces,
        "locked_count": res.locked_count,
        "backtracks_used": res.backtracks_used,
        "elapsed_ms": res.elapsed_ms,
        "mode_used": res.mode_used,
        "confidence_counts": conf_counts,
    }


@mcp.tool()
def lock_cell(row: int, col: int, piece_id: int, rotation_deg: int = 0) -> dict:
    """Lock a verified piece at (row, col) with clockwise rotation_deg in {0, 90, 180, 270}."""
    locks = get_backend().set_grid_lock(
        LockGridRequest(
            row=row,
            col=col,
            piece_id=piece_id,
            rotation_deg=rotation_deg,
            locked=True,
        )
    )
    return {"locked_count": len(locks), "cell": f"{row},{col}", "piece_id": piece_id, "rotation_deg": rotation_deg}


@mcp.tool()
def unlock_cell(row: int, col: int) -> dict:
    """Remove the lock on cell (row, col)."""
    locks = get_backend().set_grid_lock(
        LockGridRequest(row=row, col=col, piece_id=None, rotation_deg=0, locked=False)
    )
    return {"locked_count": len(locks), "unlocked": f"{row},{col}"}


@mcp.tool()
def find_pieces_by_constraints(
    top: int | None = None,
    right: int | None = None,
    bottom: int | None = None,
    left: int | None = None,
    reference_piece_id: int | None = None,
    target_hex: str | None = None,
    exclude_locked: bool = True,
    limit: int = 20,
) -> dict:
    """
    Search pieces matching a 4-edge pattern (0=Flat, 1=Tab, -1=Blank, None=Any),
    optionally sorted by color proximity to reference_piece_id or target_hex.
    """
    backend = get_backend()
    hex_val = target_hex
    if hex_val is None and reference_piece_id is not None:
        st = backend.get_state()
        ref = next((p for p in st.pieces if p.id == reference_piece_id), None)
        if ref is not None:
            hex_val = ref.mean_hex
    results = backend.search_pieces(
        SearchRequest(
            top=top,
            right=right,
            bottom=bottom,
            left=left,
            target_hex=hex_val,
            exclude_locked=exclude_locked,
        )
    )
    return {
        "total": len(results),
        "target_hex": hex_val,
        "items": [r.model_dump() for r in results[: max(1, min(100, int(limit)))]],
    }


# =====================================================================
# Group 4 — Physical Bridge & Reference Board
# =====================================================================


@mcp.tool()
def locate_pieces_on_tray(piece_ids: list[int]) -> list:
    """
    Return exact tray locations (batch #ID, x/y ratios, quadrant) and highlighted JPEG images
    for one or more piece IDs so you can grab them from the bed/tray in 2 seconds.
    """
    backend = get_backend()
    st = backend.get_state()
    pieces_by_id = {p.id: p for p in st.pieces}
    batches_by_id = {b.id: b for b in st.batches}

    grouped: dict[int, list[PieceRecord]] = {}
    missing: list[int] = []
    for pid in piece_ids:
        p = pieces_by_id.get(pid)
        if p is None:
            missing.append(pid)
            continue
        grouped.setdefault(p.batch_id, []).append(p)

    outputs: list = []
    locations: list[dict] = []
    for bid, plist in sorted(grouped.items()):
        batch = batches_by_id.get(bid)
        if batch is None:
            continue
        for p in plist:
            horiz = "left" if p.center_x_ratio < 0.33 else ("right" if p.center_x_ratio > 0.67 else "center")
            vert = "top" if p.center_y_ratio < 0.33 else ("bottom" if p.center_y_ratio > 0.67 else "middle")
            locations.append(
                {
                    "piece_id": p.id,
                    "batch_id": bid,
                    "x_ratio": p.center_x_ratio,
                    "y_ratio": p.center_y_ratio,
                    "quadrant": f"{vert}-{horiz}",
                }
            )
        img = backend.load_batch_bgr(batch)
        if img is not None:
            jpg = _render_tray_locator_jpg(batch, img, plist)
            outputs.append(Image(data=jpg, format="jpeg"))

    outputs.append(
        json.dumps({"locations": locations, "missing": missing}, ensure_ascii=False)
    )
    return outputs


@mcp.tool()
def set_reference_board(
    image_path: str | None = None,
    image_base64: str | None = None,
) -> dict:
    """
    Upload a photo of the whole assembled puzzle (local file path or base64 JPEG/PNG)
    as the visual reference board. You can also upload it directly from Tab 1 in the Android PWA.
    """
    raw: bytes | None = None
    if image_path:
        raw = Path(image_path).read_bytes()
    elif image_base64:
        b64 = image_base64.split(",", 1)[-1]
        raw = base64.b64decode(b64)
    if not raw:
        raise ValueError("Provide either image_path or image_base64")
    url = get_backend().set_reference_board_bytes(raw)
    return {"reference_board_url": url}


@mcp.tool()
def get_reference_board(compare_with_board: bool = True) -> list:
    """View the saved reference board photo, optionally compared alongside the current solver board."""
    backend = get_backend()
    ref_bgr = backend.load_reference_board_bgr()
    if ref_bgr is None:
        return [json.dumps({"has_reference_board": False, "message": "No reference board uploaded yet."})]

    board_jpg: bytes | None = None
    if compare_with_board:
        st = backend.get_state()
        if st.last_solve is not None:
            pieces_by_id = {p.id: p for p in st.pieces}
            board_jpg = _render_board_view_jpg(
                st.last_solve,
                pieces_by_id=pieces_by_id,
                load_rgba=backend.load_piece_rgba,
            )
    jpg = _render_board_vs_reference_jpg(ref_bgr, board_jpg_bytes=board_jpg)
    return [Image(data=jpg, format="jpeg")]


@mcp.tool()
def get_board_context() -> list:
    """
    Get the analyzed board progress context (grid size, occupied/hole counts, outer borders,
    frontier edges summary) and the progress_mask overlay JPEG if available.
    """
    backend = get_backend()
    st = backend.get_state()
    bc = st.board_context
    meta = {
        "has_reference": bool(bc.reference_url),
        "has_progress": bool(bc.progress_url),
        "has_warped": bool(bc.progress_warped_url),
        "grid_rows": bc.grid_rows,
        "grid_cols": bc.grid_cols,
        "outer_borders": bc.outer_borders.model_dump(),
        "occupied_count": bc.occupied_count,
        "hole_count": bc.hole_count,
        "frontier_count": len(bc.frontier_edges),
        "prior_count": len(bc.cell_priors),
        "frontier_sample": [
            {
                "row": fe.row,
                "col": fe.col,
                "direction": fe.direction,
                "expected_piece_edge_type": fe.expected_piece_edge_type,
                "confidence": fe.confidence,
                "manual_override": fe.manual_override,
            }
            for fe in bc.frontier_edges[:40]
        ],
    }
    outputs: list = []
    mask_bgr = backend.load_progress_mask_bgr()
    if mask_bgr is not None:
        jpg = encode_jpeg(resize_max_dim(mask_bgr, 1400), quality=85)
        outputs.append(Image(data=jpg, format="jpeg"))
    outputs.append(json.dumps(meta, ensure_ascii=False))
    return outputs


@mcp.tool()
def update_board_frontier_edge(
    row: int, col: int, direction: int, expected_piece_edge_type: int
) -> dict:
    """
    Manually override the expected loose-piece edge type (-1:Blank, 0:Unknown, 1:Tab)
    for a frontier edge on hole cell (row, col) facing direction (0:Top, 1:Right, 2:Bottom, 3:Left).
    """
    bc = get_backend().patch_board_frontier(
        BoardFrontierPatchRequest(
            row=row,
            col=col,
            direction=direction,
            expected_piece_edge_type=expected_piece_edge_type,
        )
    )
    return {
        "updated": True,
        "row": row,
        "col": col,
        "direction": direction,
        "expected_piece_edge_type": expected_piece_edge_type,
        "frontier_count": len(bc.frontier_edges),
    }


# =====================================================================
# Resources (2)
# =====================================================================


@mcp.resource("skysolver://state/summary")
def resource_state_summary() -> str:
    return json.dumps(get_pool_summary(), ensure_ascii=False, indent=2)


@mcp.resource("skysolver://grid/current")
def resource_grid_current() -> str:
    st = get_backend().get_state()
    if st.last_solve is None:
        return json.dumps({"has_solve": False})
    return st.last_solve.model_dump_json(indent=2)


# =====================================================================
# Prompts (3)
# =====================================================================


@mcp.prompt()
def qa_batch(batch_id: int | None = None) -> str:
    target = f"batch #{batch_id}" if batch_id is not None else "all batches"
    return (
        f"Run visual QA on SkySolver {target}.\n"
        f"1. Call get_pool_summary().\n"
        f"2. Call get_contact_sheet(batch_id={batch_id!r}, offset=0, limit=25) and paginate until all pieces are checked.\n"
        f"3. Spot any noise contours (suggest delete_piece) or wrong edge classifications (suggest update_piece_edges).\n"
        f"4. If merged_blobs > 0, inspect them with get_merged_blobs_preview and suggest rows x cols promotion."
    )


@mcp.prompt()
def tiebreak_uncertain(max_cells: int = 3) -> str:
    return (
        f"Act as visual tie-breaker for up to {max_cells} most uncertain SkySolver cells.\n"
        f"1. Call get_uncertain_cells(limit={max_cells}).\n"
        f"2. For each cell, call render_candidate_previews(row, col) and inspect gradient + seam alignment carefully.\n"
        f"3. Recommend the best candidate #1..#4 with brief visual reasoning. Do not lock cells without user confirmation."
    )


@mcp.prompt()
def border_1d_copilot() -> str:
    return (
        "Help assemble the 1D top sky border row.\n"
        "1. Call get_pool_summary() and run_solver(mode='border_only').\n"
        "2. Call render_board_view() to inspect color gradient continuity left-to-right.\n"
        "3. Call get_uncertain_cells(limit=5) and preview candidates for any seam breaks.\n"
        "4. When pieces are confirmed, tell the user where to pick them using locate_pieces_on_tray."
    )


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
