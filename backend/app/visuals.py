from __future__ import annotations

import math
from typing import Callable

import cv2
import numpy as np

from .models import (
    BatchRecord,
    CandidateItem,
    GridCell,
    MergedBlobRecord,
    PieceRecord,
    SolveResponse,
)

# Dark slate palette matching the SkySolver PWA
BG_SLATE = (59, 41, 30)  # #1e293b in BGR
PANEL_BG = (42, 23, 15)  # #0f172a in BGR
HEADER_BG = (69, 49, 34)  # #223145 in BGR
BORDER_MUTED = (95, 76, 58)

TEXT_LIGHT = (248, 250, 252)
TEXT_MUTED = (180, 195, 210)

CONF_BGR = {
    "high": (129, 185, 16),  # emerald-500
    "medium": (11, 158, 245),  # amber-500
    "low": (94, 63, 244),  # rose-500
}

EDGE_FLAT_BGR = (248, 204, 56)  # cyan-ish sky highlight
EDGE_TAB_BGR = (129, 185, 16)  # emerald
EDGE_BLANK_BGR = (11, 158, 245)  # amber
EDGE_INTERNAL_BGR = (148, 130, 110)

LoadRgbaFn = Callable[[PieceRecord], np.ndarray | None]
LoadBatchBgrFn = Callable[[BatchRecord], np.ndarray | None]


def encode_jpeg(img_bgr: np.ndarray, quality: int = 85) -> bytes:
    """Encode BGR image to compact JPEG bytes suitable for MCP ImageContent."""
    ok, buf = cv2.imencode(
        ".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(max(30, min(95, quality)))]
    )
    if not ok:
        raise RuntimeError("Failed to encode JPEG image")
    return buf.tobytes()


def resize_max_dim(img: np.ndarray, max_dim: int) -> np.ndarray:
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_dim or longest == 0:
        return img
    scale = max_dim / float(longest)
    return cv2.resize(
        img,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def rotate_rgba(rgba: np.ndarray, rotation_deg: int) -> np.ndarray:
    """Rotate an RGBA numpy array clockwise by 0/90/180/270 degrees."""
    rot = int(rotation_deg) % 360
    if rot == 90:
        return cv2.rotate(rgba, cv2.ROTATE_90_CLOCKWISE)
    if rot == 180:
        return cv2.rotate(rgba, cv2.ROTATE_180)
    if rot == 270:
        return cv2.rotate(rgba, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return rgba


def composite_rgba_centered(
    canvas_bgr: np.ndarray,
    rgba: np.ndarray,
    cx: int,
    cy: int,
    max_box: int,
) -> None:
    """Alpha-blend an RGBA crop centered at (cx, cy) scaled to fit within max_box."""
    if rgba is None or rgba.size == 0:
        return
    h, w = rgba.shape[:2]
    if h <= 0 or w <= 0:
        return
    scale = min(max_box / float(w), max_box / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(rgba, (nw, nh), interpolation=interp)

    ch, cw = canvas_bgr.shape[:2]
    x0 = cx - nw // 2
    y0 = cy - nh // 2
    x1 = x0 + nw
    y1 = y0 + nh

    # Clip to canvas
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(cw, x1), min(ch, y1)
    if cx1 <= cx0 or cy1 <= cy0:
        return

    sx0, sy0 = cx0 - x0, cy0 - y0
    sx1, sy1 = sx0 + (cx1 - cx0), sy0 + (cy1 - cy0)
    patch = resized[sy0:sy1, sx0:sx1]

    if patch.shape[2] == 4:
        alpha = patch[:, :, 3:4].astype(np.float32) / 255.0
        fg_bgr = patch[:, :, [2, 1, 0]].astype(np.float32)
    else:
        alpha = np.ones((patch.shape[0], patch.shape[1], 1), dtype=np.float32)
        fg_bgr = patch[:, :, [2, 1, 0]].astype(np.float32)

    roi = canvas_bgr[cy0:cy1, cx0:cx1].astype(np.float32)
    blended = fg_bgr * alpha + roi * (1.0 - alpha)
    canvas_bgr[cy0:cy1, cx0:cx1] = np.clip(blended, 0, 255).astype(np.uint8)


def _edge_type_symbol(edge_type: int, is_internal: bool = False) -> str:
    if is_internal:
        return "="
    if edge_type == 1:
        return "+"
    if edge_type == -1:
        return "-"
    return "|"


def _edge_color(edge_type: int, is_internal: bool = False) -> tuple[int, int, int]:
    if is_internal:
        return EDGE_INTERNAL_BGR
    if edge_type == 1:
        return EDGE_TAB_BGR
    if edge_type == -1:
        return EDGE_BLANK_BGR
    return EDGE_FLAT_BGR


def _draw_outlined_text(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float,
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    cv2.putText(
        img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (10, 10, 15), thickness + 2, cv2.LINE_AA
    )
    cv2.putText(
        img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA
    )


def render_contact_sheet(
    pieces: list[PieceRecord],
    load_rgba: LoadRgbaFn,
    locked_piece_ids: set[int] | None = None,
    cols: int = 5,
    tile_size: int = 220,
    title: str | None = None,
    quality: int = 85,
) -> bytes:
    """Render up to ~25 pieces into a compact annotated Contact Sheet JPEG."""
    locked_ids = locked_piece_ids or set()
    cols = max(1, min(cols, max(1, len(pieces))))
    rows = max(1, math.ceil(max(1, len(pieces)) / float(cols)))
    top_pad = 38 if title else 0

    canvas_w = cols * tile_size
    canvas_h = top_pad + rows * tile_size
    canvas = np.full((canvas_h, canvas_w, 3), BG_SLATE, dtype=np.uint8)

    if title:
        cv2.rectangle(canvas, (0, 0), (canvas_w, top_pad), HEADER_BG, -1)
        _draw_outlined_text(canvas, title, (12, 26), 0.65, TEXT_LIGHT, 2)

    for idx, p in enumerate(pieces):
        r = idx // cols
        c = idx % cols
        x0 = c * tile_size
        y0 = top_pad + r * tile_size
        x1 = x0 + tile_size
        y1 = y0 + tile_size

        cv2.rectangle(canvas, (x0 + 2, y0 + 2), (x1 - 2, y1 - 2), PANEL_BG, -1)
        is_locked = p.id in locked_ids
        border_col = CONF_BGR["high"] if is_locked else BORDER_MUTED
        cv2.rectangle(canvas, (x0 + 2, y0 + 2), (x1 - 2, y1 - 2), border_col, 2 if is_locked else 1)

        rgba = load_rgba(p)
        cx = x0 + tile_size // 2
        cy = y0 + tile_size // 2 + 4
        if rgba is not None:
            composite_rgba_centered(canvas, rgba, cx, cy, int(tile_size * 0.66))

        # Top-left ID badge
        badge = f"#{p.id}"
        if p.cluster_id is not None:
            badge += f" C{p.cluster_id}"
        _draw_outlined_text(canvas, badge, (x0 + 8, y0 + 22), 0.56, TEXT_LIGHT, 1)

        # Top-right lock tag
        if is_locked:
            _draw_outlined_text(canvas, "LOCK", (x1 - 54, y0 + 20), 0.45, CONF_BGR["high"], 1)

        # 4 colored edge markers (0:Top, 1:Right, 2:Bottom, 3:Left)
        edges_by_idx = {e.edge_index: e for e in p.edges}
        edge_pos = {
            0: (cx - 6, y0 + 40),
            1: (x1 - 20, cy + 5),
            2: (cx - 6, y1 - 12),
            3: (x0 + 8, cy + 5),
        }
        for eidx, (ex, ey) in edge_pos.items():
            e = edges_by_idx.get(eidx)
            if e is None:
                continue
            sym = _edge_type_symbol(e.edge_type, bool(e.is_internal))
            col = _edge_color(e.edge_type, bool(e.is_internal))
            _draw_outlined_text(canvas, sym, (ex, ey), 0.62, col, 2)

        # Batch tag bottom-right
        _draw_outlined_text(canvas, f"B{p.batch_id}", (x1 - 34, y1 - 10), 0.42, TEXT_MUTED, 1)

    return encode_jpeg(canvas, quality=quality)


def _crop_warped_cell(
    progress_warped_bgr: np.ndarray,
    rows: int,
    cols: int,
    r: int,
    c: int,
    out_size: int,
) -> np.ndarray | None:
    if rows <= 0 or cols <= 0 or not (0 <= r < rows and 0 <= c < cols):
        return None
    wh, ww = progress_warped_bgr.shape[:2]
    cw = ww / float(cols)
    ch = wh / float(rows)
    x0 = max(0, int(round(c * cw)))
    y0 = max(0, int(round(r * ch)))
    x1 = min(ww, int(round((c + 1) * cw)))
    y1 = min(wh, int(round((r + 1) * ch)))
    if x1 <= x0 or y1 <= y0:
        return None
    crop = progress_warped_bgr[y0:y1, x0:x1]
    return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)


def render_candidate_previews_2x2(
    row: int,
    col: int,
    candidates: list[CandidateItem],
    grid_lookup: dict[tuple[int, int], GridCell],
    pieces_by_id: dict[int, PieceRecord],
    load_rgba: LoadRgbaFn,
    quality: int = 85,
    progress_warped_bgr: np.ndarray | None = None,
    grid_rows: int = 0,
    grid_cols: int = 0,
) -> bytes:
    """
    Render a 2x2 visual tie-breaker JPEG (960x960) showing top 4 candidates
    placed tightly inside their 3x3 neighborhood.
    """
    panel_size = 480
    header_h = 36
    cell_step = 112
    piece_box = 140
    canvas = np.full((panel_size * 2, panel_size * 2, 3), BG_SLATE, dtype=np.uint8)

    top4 = candidates[:4]
    for i in range(4):
        pr = i // 2
        pc = i % 2
        px0 = pc * panel_size
        py0 = pr * panel_size
        px1 = px0 + panel_size
        py1 = py0 + panel_size

        cv2.rectangle(canvas, (px0 + 2, py0 + 2), (px1 - 2, py1 - 2), PANEL_BG, -1)
        cv2.rectangle(canvas, (px0 + 2, py0 + 2), (px1 - 2, py1 - 2), BORDER_MUTED, 2)
        cv2.rectangle(canvas, (px0 + 2, py0 + 2), (px1 - 2, py0 + header_h), HEADER_BG, -1)

        if i >= len(top4):
            _draw_outlined_text(
                canvas,
                f"#{i + 1}: (no candidate)",
                (px0 + 12, py0 + 24),
                0.55,
                TEXT_MUTED,
                1,
            )
            continue

        cand = top4[i]
        bb_tag = " [BB]" if cand.is_best_buddy else ""
        label = (
            f"#{i + 1}: Piece #{cand.piece_id} ({cand.rotation_deg}d) "
            f"score={cand.score:.3f}{bb_tag}"
        )
        hdr_col = CONF_BGR["high"] if i == 0 else TEXT_LIGHT
        _draw_outlined_text(canvas, label, (px0 + 10, py0 + 24), 0.50, hdr_col, 1)

        center_x = px0 + panel_size // 2
        center_y = py0 + header_h + (panel_size - header_h) // 2

        # Draw surrounding 8 neighbors first, then candidate on top
        draw_order = [
            (dr, dc)
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if not (dr == 0 and dc == 0)
        ] + [(0, 0)]

        for dr, dc in draw_order:
            ncx = center_x + dc * cell_step
            ncy = center_y + dr * cell_step
            if dr == 0 and dc == 0:
                p = pieces_by_id.get(cand.piece_id)
                if p is not None:
                    rgba = load_rgba(p)
                    if rgba is not None:
                        composite_rgba_centered(
                            canvas, rotate_rgba(rgba, cand.rotation_deg), ncx, ncy, piece_box
                        )
                # Subtle highlight frame around center candidate
                half = cell_step // 2
                cv2.rectangle(
                    canvas,
                    (ncx - half, ncy - half),
                    (ncx + half, ncy + half),
                    CONF_BGR["medium"] if i > 0 else CONF_BGR["high"],
                    2,
                )
                _draw_outlined_text(
                    canvas,
                    f"#{cand.piece_id}",
                    (ncx - half + 5, ncy - half + 18),
                    0.46,
                    TEXT_LIGHT,
                    1,
                )
            else:
                nb_cell = grid_lookup.get((row + dr, col + dc))
                if nb_cell is None:
                    continue
                if nb_cell.cell_status == "occupied" and progress_warped_bgr is not None:
                    occ_crop = _crop_warped_cell(
                        progress_warped_bgr, grid_rows, grid_cols, row + dr, col + dc, cell_step
                    )
                    if occ_crop is not None:
                        half = cell_step // 2
                        bx0, by0 = max(0, ncx - half), max(0, ncy - half)
                        bx1, by1 = min(canvas.shape[1], bx0 + cell_step), min(canvas.shape[0], by0 + cell_step)
                        canvas[by0:by1, bx0:bx1] = occ_crop[: by1 - by0, : bx1 - bx0]
                        cv2.rectangle(canvas, (bx0, by0), (bx1, by1), BORDER_MUTED, 1)
                    continue
                if nb_cell.piece_id is None:
                    continue
                p = pieces_by_id.get(nb_cell.piece_id)
                if p is None:
                    continue
                rgba = load_rgba(p)
                if rgba is not None:
                    composite_rgba_centered(
                        canvas, rotate_rgba(rgba, nb_cell.rotation_deg), ncx, ncy, piece_box
                    )
                if nb_cell.locked:
                    half = cell_step // 2
                    cv2.circle(canvas, (ncx + half - 10, ncy - half + 10), 5, CONF_BGR["high"], -1)
                _draw_outlined_text(
                    canvas,
                    f"#{nb_cell.piece_id}",
                    (ncx - cell_step // 2 + 4, ncy - cell_step // 2 + 16),
                    0.40,
                    TEXT_MUTED,
                    1,
                )

    return encode_jpeg(canvas, quality=quality)


def render_board_view(
    solve_res: SolveResponse,
    pieces_by_id: dict[int, PieceRecord],
    load_rgba: LoadRgbaFn,
    row_start: int | None = None,
    row_end: int | None = None,
    col_start: int | None = None,
    col_end: int | None = None,
    max_dim: int = 1400,
    quality: int = 85,
    progress_warped_bgr: np.ndarray | None = None,
) -> bytes:
    """Render current solver grid (or sub-region) tightly with confidence borders and #ID."""
    if solve_res.rows <= 0 or solve_res.cols <= 0:
        canvas = np.full((240, 560, 3), PANEL_BG, dtype=np.uint8)
        _draw_outlined_text(canvas, "No solve result yet", (40, 130), 0.9, TEXT_MUTED, 2)
        return encode_jpeg(canvas, quality=quality)

    r0 = max(0, row_start if row_start is not None else 0)
    r1 = min(solve_res.rows - 1, row_end if row_end is not None else solve_res.rows - 1)
    c0 = max(0, col_start if col_start is not None else 0)
    c1 = min(solve_res.cols - 1, col_end if col_end is not None else solve_res.cols - 1)
    if r1 < r0 or c1 < c0:
        r0, r1 = 0, solve_res.rows - 1
        c0, c1 = 0, solve_res.cols - 1

    grid_lookup = {(cell.row, cell.col): cell for cell in solve_res.cells}
    n_rows = r1 - r0 + 1
    n_cols = c1 - c0 + 1

    # Tight seamless spacing
    cell_step = 112
    piece_box = 140
    pad = 24
    header_h = 38
    canvas_w = pad * 2 + n_cols * cell_step
    canvas_h = header_h + pad * 2 + n_rows * cell_step
    canvas = np.full((canvas_h, canvas_w, 3), PANEL_BG, dtype=np.uint8)

    cv2.rectangle(canvas, (0, 0), (canvas_w, header_h), HEADER_BG, -1)
    hdr = (
        f"Board {solve_res.rows}x{solve_res.cols} | view r{r0}-{r1}, c{c0}-{c1} | "
        f"placed {solve_res.placed_count}/{solve_res.total_pieces} | locked {solve_res.locked_count}"
    )
    _draw_outlined_text(canvas, hdr, (12, 26), 0.56, TEXT_LIGHT, 1)

    for rr in range(r0, r1 + 1):
        for cc in range(c0, c1 + 1):
            cell = grid_lookup.get((rr, cc))
            cx = pad + (cc - c0) * cell_step + cell_step // 2
            cy = header_h + pad + (rr - r0) * cell_step + cell_step // 2
            if cell is not None and cell.cell_status == "occupied" and progress_warped_bgr is not None:
                occ_crop = _crop_warped_cell(
                    progress_warped_bgr, solve_res.rows, solve_res.cols, rr, cc, cell_step
                )
                if occ_crop is not None:
                    ox0 = pad + (cc - c0) * cell_step
                    oy0 = header_h + pad + (rr - r0) * cell_step
                    canvas[oy0 : oy0 + cell_step, ox0 : ox0 + cell_step] = occ_crop
                continue
            if cell is not None and cell.piece_id is not None:
                p = pieces_by_id.get(cell.piece_id)
                if p is not None:
                    rgba = load_rgba(p)
                    if rgba is not None:
                        composite_rgba_centered(
                            canvas, rotate_rgba(rgba, cell.rotation_deg), cx, cy, piece_box
                        )

    # Second pass: thin confidence frames + #ID labels so overlaps never hide IDs
    for rr in range(r0, r1 + 1):
        for cc in range(c0, c1 + 1):
            cell = grid_lookup.get((rr, cc))
            x0 = pad + (cc - c0) * cell_step
            y0 = header_h + pad + (rr - r0) * cell_step
            x1 = x0 + cell_step
            y1 = y0 + cell_step
            if cell is not None and cell.cell_status == "occupied":
                cv2.rectangle(canvas, (x0, y0), (x1, y1), BORDER_MUTED, 1)
                continue
            if cell is None or cell.piece_id is None:
                cv2.rectangle(canvas, (x0 + 2, y0 + 2), (x1 - 2, y1 - 2), BORDER_MUTED, 1)
                _draw_outlined_text(canvas, f"{rr},{cc}", (x0 + 8, y0 + 22), 0.40, TEXT_MUTED, 1)
                continue
            bcol = CONF_BGR["high"] if cell.locked else CONF_BGR.get(cell.confidence, CONF_BGR["low"])
            cv2.rectangle(canvas, (x0 + 1, y0 + 1), (x1 - 1, y1 - 1), bcol, 2 if cell.locked else 1)
            lbl = f"#{cell.piece_id}" + ("*" if cell.locked else "")
            _draw_outlined_text(canvas, lbl, (x0 + 4, y0 + 17), 0.44, TEXT_LIGHT, 1)

    canvas = resize_max_dim(canvas, max_dim=max_dim)
    return encode_jpeg(canvas, quality=quality)


def render_tray_locator(
    batch: BatchRecord,
    batch_img_bgr: np.ndarray,
    target_pieces: list[PieceRecord],
    max_dim: int = 1280,
    quality: int = 85,
) -> bytes:
    """Highlight one or more target pieces on their original tray photo with red circles and #ID."""
    img = batch_img_bgr.copy()
    h, w = img.shape[:2]
    scale = min(1.0, max_dim / float(max(h, w))) if max(h, w) > 0 else 1.0
    if scale < 1.0:
        img = cv2.resize(
            img,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    for p in target_pieces:
        cx = int(round(p.center_x_ratio * img.shape[1]))
        cy = int(round(p.center_y_ratio * img.shape[0]))
        bw = max(24, int(round(p.bbox[2] * scale)))
        bh = max(24, int(round(p.bbox[3] * scale)))
        radius = max(26, int(round(max(bw, bh) * 0.65)))
        cv2.circle(img, (cx, cy), radius + 4, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), radius, (60, 60, 255), 4, cv2.LINE_AA)
        _draw_outlined_text(
            img,
            f"#{p.id}",
            (max(4, cx - 22), max(24, cy - radius - 8)),
            0.85,
            (90, 255, 255),
            2,
        )

    cv2.rectangle(img, (0, 0), (img.shape[1], 34), HEADER_BG, -1)
    ids_txt = ", ".join(f"#{p.id}" for p in target_pieces)
    _draw_outlined_text(img, f"Batch #{batch.id} | Locate: {ids_txt}", (10, 24), 0.6, TEXT_LIGHT, 1)
    return encode_jpeg(img, quality=quality)


def render_merged_blobs_grid(
    batch: BatchRecord,
    batch_img_bgr: np.ndarray,
    blobs: list[MergedBlobRecord],
    tile_size: int = 240,
    quality: int = 85,
) -> bytes:
    """Render cropped merged blobs (Dinh #id) from a batch photo."""
    if not blobs:
        canvas = np.full((180, 480, 3), PANEL_BG, dtype=np.uint8)
        _draw_outlined_text(canvas, f"Batch #{batch.id}: no merged blobs", (20, 100), 0.65, TEXT_MUTED, 1)
        return encode_jpeg(canvas, quality=quality)

    cols = max(1, min(4, len(blobs)))
    rows = max(1, math.ceil(len(blobs) / float(cols)))
    header_h = 34
    canvas = np.full((header_h + rows * tile_size, cols * tile_size, 3), BG_SLATE, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], header_h), HEADER_BG, -1)
    _draw_outlined_text(
        canvas, f"Batch #{batch.id} - Merged Blobs ({len(blobs)})", (10, 23), 0.58, TEXT_LIGHT, 1
    )

    ih, iw = batch_img_bgr.shape[:2]
    for i, b in enumerate(blobs):
        r = i // cols
        c = i % cols
        x0 = c * tile_size
        y0 = header_h + r * tile_size
        cv2.rectangle(canvas, (x0 + 2, y0 + 2), (x0 + tile_size - 2, y0 + tile_size - 2), PANEL_BG, -1)
        bx, by, bw, bh = b.bbox
        pad = int(max(bw, bh) * 0.18) + 8
        sx0, sy0 = max(0, bx - pad), max(0, by - pad)
        sx1, sy1 = min(iw, bx + bw + pad), min(ih, by + bh + pad)
        crop = batch_img_bgr[sy0:sy1, sx0:sx1]
        if crop.size > 0:
            crop_fit = resize_max_dim(crop, tile_size - 40)
            ch, cw = crop_fit.shape[:2]
            ox = x0 + (tile_size - cw) // 2
            oy = y0 + 28 + ((tile_size - 34) - ch) // 2
            canvas[oy : oy + ch, ox : ox + cw] = crop_fit
        lbl = f"Dinh #{b.blob_id} (~{b.estimated_pieces}p, {b.suggested_rows}x{b.suggested_cols})"
        _draw_outlined_text(canvas, lbl, (x0 + 8, y0 + 20), 0.45, CONF_BGR["low"], 1)

    return encode_jpeg(canvas, quality=quality)


def render_board_vs_reference(
    ref_bgr: np.ndarray,
    board_jpg_bytes: bytes | None = None,
    max_dim: int = 1400,
    quality: int = 85,
) -> bytes:
    """Render reference board photo side-by-side (or stacked if wide) with the solver board."""
    ref_resized = resize_max_dim(ref_bgr, max_dim=max_dim)
    if not board_jpg_bytes:
        out = ref_resized.copy()
        cv2.rectangle(out, (0, 0), (out.shape[1], 34), HEADER_BG, -1)
        _draw_outlined_text(out, "Reference Board (no solve yet)", (10, 24), 0.6, TEXT_LIGHT, 1)
        return encode_jpeg(out, quality=quality)

    arr = np.frombuffer(board_jpg_bytes, dtype=np.uint8)
    board_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if board_bgr is None:
        return encode_jpeg(ref_resized, quality=quality)

    # Stack vertically if aspect ratio is wide, else side-by-side
    if ref_resized.shape[1] >= ref_resized.shape[0] * 1.25:
        target_w = min(max_dim, max(ref_resized.shape[1], board_bgr.shape[1]))
        r_h = max(1, int(round(ref_resized.shape[0] * (target_w / float(ref_resized.shape[1])))))
        b_h = max(1, int(round(board_bgr.shape[0] * (target_w / float(board_bgr.shape[1])))))
        r_img = cv2.resize(ref_resized, (target_w, r_h), interpolation=cv2.INTER_AREA)
        b_img = cv2.resize(board_bgr, (target_w, b_h), interpolation=cv2.INTER_AREA)
        sep = np.full((6, target_w, 3), BORDER_MUTED, dtype=np.uint8)
        combined = np.vstack([r_img, sep, b_img])
    else:
        target_h = min(900, max(ref_resized.shape[0], board_bgr.shape[0]))
        r_w = max(1, int(round(ref_resized.shape[1] * (target_h / float(ref_resized.shape[0])))))
        b_w = max(1, int(round(board_bgr.shape[1] * (target_h / float(board_bgr.shape[0])))))
        r_img = cv2.resize(ref_resized, (r_w, target_h), interpolation=cv2.INTER_AREA)
        b_img = cv2.resize(board_bgr, (b_w, target_h), interpolation=cv2.INTER_AREA)
        sep = np.full((target_h, 6, 3), BORDER_MUTED, dtype=np.uint8)
        combined = np.hstack([r_img, sep, b_img])

    combined = resize_max_dim(combined, max_dim=max_dim)
    return encode_jpeg(combined, quality=quality)
