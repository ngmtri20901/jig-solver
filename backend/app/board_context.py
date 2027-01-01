from __future__ import annotations

import cv2
import numpy as np

from .models import (
    BoardCellPrior,
    BoardFrontierEdge,
    PieceRecord,
)

NUM_CURVE_POINTS = 50
MID_START = 10
MID_END = 40
TARGET_PIECE_SIDE = 200.0


def compute_warped_size(grid_rows: int, grid_cols: int) -> tuple[int, int, int]:
    """Return (out_w, out_h, cell_px) keeping warped image reasonably bounded."""
    rows = max(1, int(grid_rows))
    cols = max(1, int(grid_cols))
    cell_px = min(120, max(44, int(1800 // max(rows, cols, 1))))
    return cols * cell_px, rows * cell_px, cell_px


def _sanitize_corners(corners_norm: list[list[float]] | None) -> list[list[float]]:
    default = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    if not corners_norm or len(corners_norm) != 4:
        return default
    cleaned: list[list[float]] = []
    for pt in corners_norm:
        if len(pt) != 2:
            return default
        xr = float(np.clip(float(pt[0]), 0.0, 1.0))
        yr = float(np.clip(float(pt[1]), 0.0, 1.0))
        cleaned.append([round(xr, 5), round(yr, 5)])
    return cleaned


def warp_quad(
    img_bgr: np.ndarray,
    corners_norm: list[list[float]] | None,
    out_w: int,
    out_h: int,
) -> np.ndarray:
    """Perspective-rectify normalized quad [TL, TR, BR, BL] into (out_w, out_h)."""
    h, w = img_bgr.shape[:2]
    corners = _sanitize_corners(corners_norm)
    src = np.array(
        [[pt[0] * max(w - 1, 1), pt[1] * max(h - 1, 1)] for pt in corners],
        dtype=np.float32,
    )
    dst = np.array(
        [
            [0.0, 0.0],
            [float(max(out_w - 1, 1)), 0.0],
            [float(max(out_w - 1, 1)), float(max(out_h - 1, 1))],
            [0.0, float(max(out_h - 1, 1))],
        ],
        dtype=np.float32,
    )
    mat = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(
        img_bgr,
        mat,
        (max(1, int(out_w)), max(1, int(out_h))),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def auto_estimate_progress_corners(
    progress_bgr: np.ndarray,
    ref_warped_bgr: np.ndarray,
) -> list[list[float]] | None:
    """
    Estimate the 4 normalized puzzle corners [TL, TR, BR, BL] in progress_bgr
    by matching SIFT (fallback ORB) features from ref_warped_bgr via RANSAC homography.
    """
    prog_gray = cv2.cvtColor(progress_bgr, cv2.COLOR_BGR2GRAY)
    ref_gray = cv2.cvtColor(ref_warped_bgr, cv2.COLOR_BGR2GRAY)

    # Cap detection size for speed & robustness
    ref_h, ref_w = ref_gray.shape[:2]
    prog_h, prog_w = prog_gray.shape[:2]
    max_det = 1400.0
    ref_s = min(1.0, max_det / float(max(ref_h, ref_w, 1)))
    prog_s = min(1.0, max_det / float(max(prog_h, prog_w, 1)))

    ref_det = (
        cv2.resize(ref_gray, (max(1, int(ref_w * ref_s)), max(1, int(ref_h * ref_s))))
        if ref_s < 1.0
        else ref_gray
    )
    prog_det = (
        cv2.resize(prog_gray, (max(1, int(prog_w * prog_s)), max(1, int(prog_h * prog_s))))
        if prog_s < 1.0
        else prog_gray
    )

    detectors: list[tuple[str, object]] = []
    if hasattr(cv2, "SIFT_create"):
        try:
            detectors.append(("sift", cv2.SIFT_create(nfeatures=3000)))
        except cv2.error:
            pass
    detectors.append(("orb", cv2.ORB_create(nfeatures=3000)))

    for kind, det in detectors:
        kp_r, des_r = det.detectAndCompute(ref_det, None)  # type: ignore[attr-defined]
        kp_p, des_p = det.detectAndCompute(prog_det, None)  # type: ignore[attr-defined]
        if des_r is None or des_p is None or len(kp_r) < 12 or len(kp_p) < 12:
            continue

        norm = cv2.NORM_L2 if kind == "sift" else cv2.NORM_HAMMING
        matcher = cv2.BFMatcher(norm, crossCheck=False)
        try:
            knn = matcher.knnMatch(des_r, des_p, k=2)
        except cv2.error:
            continue

        good = []
        for pair in knn:
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                good.append(pair[0])
        if len(good) < 12:
            continue

        src_pts = np.float32([kp_r[m.queryIdx].pt for m in good]).reshape(-1, 1, 2) / ref_s
        dst_pts = np.float32([kp_p[m.trainIdx].pt for m in good]).reshape(-1, 1, 2) / prog_s
        hom, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        if hom is None or mask is None:
            continue
        inliers = int(np.sum(mask))
        if inliers < 12:
            continue

        ref_corners = np.float32(
            [
                [[0.0, 0.0]],
                [[float(ref_w - 1), 0.0]],
                [[float(ref_w - 1), float(ref_h - 1)]],
                [[0.0, float(ref_h - 1)]],
            ]
        )
        proj = cv2.perspectiveTransform(ref_corners, hom).reshape(4, 2)
        norm_pts = np.column_stack(
            [proj[:, 0] / float(max(prog_w - 1, 1)), proj[:, 1] / float(max(prog_h - 1, 1))]
        )

        # Validate convexity, bounds, and minimum area
        if np.any(norm_pts < -0.15) or np.any(norm_pts > 1.15):
            continue
        quad_f32 = norm_pts.astype(np.float32)
        if not cv2.isContourConvex(quad_f32):
            continue
        area = abs(float(cv2.contourArea(quad_f32)))
        if area < 0.05:
            continue

        clamped = np.clip(norm_pts, 0.0, 1.0)
        return [[round(float(x), 5), round(float(y), 5)] for x, y in clamped]

    return None


def _bgr_to_lab_f32(img_bgr: np.ndarray) -> np.ndarray:
    """Convert uint8 BGR image to float32 CIELAB (L in [0,100], a/b in [-128,127])."""
    return cv2.cvtColor(img_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)


def _reinhard_transfer_lab(
    src_lab: np.ndarray,
    dst_mean: np.ndarray,
    dst_std: np.ndarray,
    src_mean: np.ndarray,
    src_std: np.ndarray,
) -> np.ndarray:
    scale = np.clip(dst_std / np.maximum(src_std, 1e-3), 0.4, 2.5)
    return (src_lab - src_mean) * scale + dst_mean


def build_wood_mask(
    progress_warped_bgr: np.ndarray,
    ref_warped_bgr: np.ndarray | None,
    table_bg_samples: list[list[float]] | None,
    bg_delta_e: float,
    cell_px: int,
) -> np.ndarray:
    """
    Build binary wood mask (255 = exposed table/hole, 0 = assembled puzzle).
    Uses multi-point CIELAB sampling when table_bg_samples are provided,
    otherwise falls back to lighting-transferred comparison vs ref_warped_bgr.
    """
    h, w = progress_warped_bgr.shape[:2]
    blurred = cv2.GaussianBlur(progress_warped_bgr, (5, 5), 0)
    lab = _bgr_to_lab_f32(blurred)

    if table_bg_samples:
        samples: list[np.ndarray] = []
        half_p = 4  # 9x9 median patch
        for pt in table_bg_samples[:10]:
            if len(pt) != 2:
                continue
            cx = int(np.clip(round(float(pt[0]) * (w - 1)), 0, w - 1))
            cy = int(np.clip(round(float(pt[1]) * (h - 1)), 0, h - 1))
            x0, x1 = max(0, cx - half_p), min(w, cx + half_p + 1)
            y0, y1 = max(0, cy - half_p), min(h, cy + half_p + 1)
            patch = lab[y0:y1, x0:x1].reshape(-1, 3)
            samples.append(np.median(patch, axis=0).astype(np.float32))
        if samples:
            min_de = np.full((h, w), np.inf, dtype=np.float32)
            for s in samples:
                dL = lab[:, :, 0] - s[0]
                da = lab[:, :, 1] - s[1]
                db = lab[:, :, 2] - s[2]
                # Mild shadow suppression so darker wood near piece rims still counts as wood
                dL = np.where(dL < 0.0, dL * 0.55, dL)
                de = np.sqrt(dL * dL + da * da + db * db)
                min_de = np.minimum(min_de, de)
            raw_mask = (min_de <= float(bg_delta_e)).astype(np.uint8) * 255
        else:
            raw_mask = np.zeros((h, w), dtype=np.uint8)
    elif ref_warped_bgr is not None:
        ref_blur = cv2.GaussianBlur(ref_warped_bgr, (5, 5), 0)
        if ref_blur.shape[:2] != (h, w):
            ref_blur = cv2.resize(ref_blur, (w, h), interpolation=cv2.INTER_AREA)
        ref_lab = _bgr_to_lab_f32(ref_blur)
        p_mean = np.mean(lab.reshape(-1, 3), axis=0)
        p_std = np.std(lab.reshape(-1, 3), axis=0)
        r_mean = np.mean(ref_lab.reshape(-1, 3), axis=0)
        r_std = np.std(ref_lab.reshape(-1, 3), axis=0)
        ref_matched = _reinhard_transfer_lab(ref_lab, p_mean, p_std, r_mean, r_std)
        diff = lab - ref_matched
        de = np.sqrt(np.sum(diff * diff, axis=2))
        thr = max(float(bg_delta_e), 18.0)
        raw_mask = (de > thr).astype(np.uint8) * 255
    else:
        raw_mask = np.zeros((h, w), dtype=np.uint8)

    k = max(3, int(cell_px // 14) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    return cleaned


def classify_grid_cells(
    wood_mask: np.ndarray,
    grid_rows: int,
    grid_cols: int,
    cell_px: int,
    prev_states: list[list[str]] | None = None,
    preserve_manual: bool = False,
) -> list[list[str]]:
    """Classify each grid cell into 'hole' (>=45% wood in core 60%) or 'occupied'."""
    states: list[list[str]] = []
    pad = max(1, int(round(cell_px * 0.20)))
    has_prev = (
        preserve_manual
        and prev_states is not None
        and len(prev_states) == grid_rows
        and all(len(row) == grid_cols for row in prev_states)
    )
    for r in range(grid_rows):
        row_list: list[str] = []
        y0 = r * cell_px + pad
        y1 = (r + 1) * cell_px - pad
        if y1 <= y0:
            y0, y1 = r * cell_px, (r + 1) * cell_px
        for c in range(grid_cols):
            if has_prev and prev_states is not None and prev_states[r][c] == "ignored":
                row_list.append("ignored")
                continue
            x0 = c * cell_px + pad
            x1 = (c + 1) * cell_px - pad
            if x1 <= x0:
                x0, x1 = c * cell_px, (c + 1) * cell_px
            core = wood_mask[y0:y1, x0:x1]
            wood_frac = float(np.mean(core > 0)) if core.size > 0 else 0.0
            row_list.append("hole" if wood_frac >= 0.45 else "occupied")
        states.append(row_list)
    return states


def _resample_uniform(pts: np.ndarray, n_samples: int = NUM_CURVE_POINTS) -> np.ndarray:
    if len(pts) < 2:
        return np.repeat(pts[:1], n_samples, axis=0)
    diffs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total < 1e-6:
        return np.repeat(pts[:1], n_samples, axis=0)
    targets = np.linspace(0.0, total, n_samples)
    out = np.column_stack([np.interp(targets, cum, pts[:, j]) for j in range(pts.shape[1])])
    return out


def _extract_single_frontier_strip(
    assembled_mask: np.ndarray,
    progress_lab: np.ndarray,
    r: int,
    c: int,
    direction: int,
    cell_px: int,
) -> tuple[int, float, list[list[float]], list[list[float]]]:
    """
    Extract canonical boundary curve and CIELAB border colors between hole (r, c)
    and occupied neighbor in `direction` (0:Top, 1:Right, 2:Bottom, 3:Left).
    """
    h, w = assembled_mask.shape[:2]
    pad = max(8, int(round(cell_px * 0.42)))
    y0_cell = r * cell_px
    y1_cell = (r + 1) * cell_px
    x0_cell = c * cell_px
    x1_cell = (c + 1) * cell_px

    # Determine ROI bounds in warped image centered on the shared edge
    if direction == 2:  # occupied below
        ry0, ry1 = y1_cell - pad, y1_cell + pad
        rx0, rx1 = x0_cell, x1_cell
    elif direction == 0:  # occupied above
        ry0, ry1 = y0_cell - pad, y0_cell + pad
        rx0, rx1 = x0_cell, x1_cell
    elif direction == 1:  # occupied right
        ry0, ry1 = y0_cell, y1_cell
        rx0, rx1 = x1_cell - pad, x1_cell + pad
    else:  # direction == 3, occupied left
        ry0, ry1 = y0_cell, y1_cell
        rx0, rx1 = x0_cell - pad, x0_cell + pad

    # Pad extraction safely with border replication / zero mask outside image
    need_h = ry1 - ry0
    need_w = rx1 - rx0
    m_roi = np.zeros((need_h, need_w), dtype=np.uint8)
    l_roi = np.zeros((need_h, need_w, 3), dtype=np.float32)

    sy0, sy1 = max(0, ry0), min(h, ry1)
    sx0, sx1 = max(0, rx0), min(w, rx1)
    if sy1 > sy0 and sx1 > sx0:
        m_roi[sy0 - ry0 : sy1 - ry0, sx0 - rx0 : sx1 - rx0] = assembled_mask[sy0:sy1, sx0:sx1]
        l_roi[sy0 - ry0 : sy1 - ry0, sx0 - rx0 : sx1 - rx0] = progress_lab[sy0:sy1, sx0:sx1]

    # Rotate so occupied puzzle is BELOW (y >= pad) and hole is ABOVE (y < pad)
    if direction == 0:
        m_roi = cv2.rotate(m_roi, cv2.ROTATE_180)
        l_roi = cv2.rotate(l_roi, cv2.ROTATE_180)
    elif direction == 1:
        m_roi = cv2.rotate(m_roi, cv2.ROTATE_90_COUNTERCLOCKWISE)
        l_roi = cv2.rotate(l_roi, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif direction == 3:
        m_roi = cv2.rotate(m_roi, cv2.ROTATE_90_CLOCKWISE)
        l_roi = cv2.rotate(l_roi, cv2.ROTATE_90_CLOCKWISE)

    rh, rw = m_roi.shape[:2]
    # Per-column topmost occupied pixel gives a clean monotonic baseline robust to small holes
    xs_raw = np.arange(rw, dtype=np.float64)
    ys_raw = np.full(rw, float(pad), dtype=np.float64)
    found_cols = 0
    for x in range(rw):
        col_idx = np.nonzero(m_roi[:, x] > 0)[0]
        if len(col_idx) > 0:
            ys_raw[x] = float(col_idx[0])
            found_cols += 1

    if found_cols < max(4, rw // 4):
        return 0, 0.0, [], []

    scale_factor = TARGET_PIECE_SIDE / float(max(cell_px, 1))
    # Smooth tiny 1px stair-stepping while keeping tab shape crisp
    ys_smooth = cv2.GaussianBlur(
        ys_raw.reshape(1, -1).astype(np.float32), (5, 1), 0
    ).reshape(-1).astype(np.float64)

    # Canonical edge coordinates: x runs 0..L left->right; +y points UP into hole (out of occupied)
    curve_local = np.column_stack([xs_raw * scale_factor, (float(pad) - ys_smooth) * scale_factor])
    # Also track corresponding pixel coords to sample interior occupied colors
    img_coords = np.column_stack([xs_raw, ys_smooth])
    joint = np.hstack([curve_local, img_coords])
    sampled = _resample_uniform(joint, NUM_CURVE_POINTS)
    curve_50 = sampled[:, :2]
    pts_50 = sampled[:, 2:4]

    mid_y = curve_50[MID_START:MID_END, 1]
    max_y = float(np.max(mid_y))
    min_y = float(np.min(mid_y))

    # Occupied protrudes into hole (tab on occupied) -> loose piece must be Blank (-1)
    if max_y > 22.0 and max_y >= abs(min_y):
        expected_type = -1
        conf = float(min(1.0, max_y / 42.0))
    elif min_y < -22.0:
        expected_type = 1
        conf = float(min(1.0, abs(min_y) / 42.0))
    else:
        expected_type = 0
        conf = 0.25

    # Sample CIELAB colors stepping downward (+y) inside the occupied puzzle
    step_in = max(4, int(round(cell_px * 0.08)))
    colors_50: list[list[float]] = []
    for px, py in pts_50:
        sx = int(np.clip(round(px), 0, rw - 1))
        sy = int(np.clip(round(py + step_in), 0, rh - 1))
        x0, x1 = max(0, sx - 1), min(rw, sx + 2)
        y0, y1 = max(0, sy - 1), min(rh, sy + 2)
        patch = l_roi[y0:y1, x0:x1]
        pm = m_roi[y0:y1, x0:x1] > 0
        if np.any(pm):
            lab_v = np.median(patch[pm], axis=0)
        else:
            lab_v = np.median(patch.reshape(-1, 3), axis=0)
        colors_50.append([round(float(lab_v[0]), 2), round(float(lab_v[1]), 2), round(float(lab_v[2]), 2)])

    curve_list = [[round(float(x), 3), round(float(y), 3)] for x, y in curve_50]
    return expected_type, round(conf, 3), curve_list, colors_50


def extract_frontier_edges(
    progress_warped_bgr: np.ndarray,
    wood_mask: np.ndarray,
    cell_states: list[list[str]],
    cell_px: int,
    existing_manual: dict[tuple[int, int, int], BoardFrontierEdge] | None = None,
) -> list[BoardFrontierEdge]:
    """Extract frontier edges between every 'hole' cell and adjacent 'occupied' cells."""
    rows = len(cell_states)
    cols = len(cell_states[0]) if rows > 0 else 0
    if rows == 0 or cols == 0:
        return []

    assembled_mask = (wood_mask == 0).astype(np.uint8) * 255
    progress_lab = _bgr_to_lab_f32(cv2.GaussianBlur(progress_warped_bgr, (3, 3), 0))
    manual_map = existing_manual or {}
    edges: list[BoardFrontierEdge] = []

    dirs = ((0, -1, 0), (1, 0, 1), (2, 1, 0), (3, 0, -1))
    for r in range(rows):
        for c in range(cols):
            if cell_states[r][c] != "hole":
                continue
            for d, dr, dc in dirs:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < rows and 0 <= nc < cols):
                    continue
                if cell_states[nr][nc] != "occupied":
                    continue
                expected_type, conf, curve_list, colors_list = _extract_single_frontier_strip(
                    assembled_mask, progress_lab, r, c, d, cell_px
                )
                prev = manual_map.get((r, c, d))
                if prev is not None and prev.manual_override:
                    edges.append(
                        BoardFrontierEdge(
                            row=r,
                            col=c,
                            direction=d,
                            expected_piece_edge_type=prev.expected_piece_edge_type,
                            confidence=1.0,
                            length=TARGET_PIECE_SIDE,
                            curve=curve_list,
                            colors=colors_list,
                            manual_override=True,
                        )
                    )
                else:
                    edges.append(
                        BoardFrontierEdge(
                            row=r,
                            col=c,
                            direction=d,
                            expected_piece_edge_type=expected_type,
                            confidence=conf,
                            length=TARGET_PIECE_SIDE,
                            curve=curve_list,
                            colors=colors_list,
                            manual_override=False,
                        )
                    )
    return edges


def compute_reference_priors(
    ref_warped_bgr: np.ndarray | None,
    progress_warped_bgr: np.ndarray | None,
    cell_states: list[list[str]],
    cell_px: int,
    pieces: list[PieceRecord],
) -> list[BoardCellPrior]:
    """
    Compute lighting-calibrated CIELAB mean + 4-edge gradient priors for every 'hole' cell.
    Applies clamped Reinhard transfer from ref_warped_bgr to loose pieces (preferred)
    or to occupied cells of progress_warped_bgr.
    """
    if ref_warped_bgr is None:
        return []
    rows = len(cell_states)
    cols = len(cell_states[0]) if rows > 0 else 0
    if rows == 0 or cols == 0:
        return []

    ref_lab = _bgr_to_lab_f32(cv2.GaussianBlur(ref_warped_bgr, (3, 3), 0))
    raw_means: dict[tuple[int, int], np.ndarray] = {}
    raw_edges: dict[tuple[int, int], list[np.ndarray]] = {}

    pad_core = max(1, int(round(cell_px * 0.15)))
    strip = max(2, int(round(cell_px * 0.25)))

    for r in range(rows):
        for c in range(cols):
            if cell_states[r][c] != "hole":
                continue
            y0, y1 = r * cell_px, (r + 1) * cell_px
            x0, x1 = c * cell_px, (c + 1) * cell_px
            cell_lab = ref_lab[y0:y1, x0:x1]
            if cell_lab.size == 0:
                continue
            core = cell_lab[pad_core : cell_px - pad_core, pad_core : cell_px - pad_core]
            mean_v = (
                np.median(core.reshape(-1, 3), axis=0)
                if core.size > 0
                else np.median(cell_lab.reshape(-1, 3), axis=0)
            )
            e_top = np.median(cell_lab[:strip, :].reshape(-1, 3), axis=0)
            e_right = np.median(cell_lab[:, cell_px - strip :].reshape(-1, 3), axis=0)
            e_bottom = np.median(cell_lab[cell_px - strip :, :].reshape(-1, 3), axis=0)
            e_left = np.median(cell_lab[:, :strip].reshape(-1, 3), axis=0)
            raw_means[(r, c)] = mean_v.astype(np.float32)
            raw_edges[(r, c)] = [
                e_top.astype(np.float32),
                e_right.astype(np.float32),
                e_bottom.astype(np.float32),
                e_left.astype(np.float32),
            ]

    if not raw_means:
        return []

    # Reinhard LAB lighting calibration
    use_transfer = False
    src_mean = np.zeros(3, dtype=np.float32)
    src_std = np.ones(3, dtype=np.float32)
    dst_mean = np.zeros(3, dtype=np.float32)
    dst_std = np.ones(3, dtype=np.float32)

    if len(pieces) >= 4 and len(raw_means) >= 4:
        ref_arr = np.vstack(list(raw_means.values()))
        piece_arr = np.array([p.mean_lab for p in pieces], dtype=np.float32)
        src_mean = np.mean(ref_arr, axis=0)
        src_std = np.std(ref_arr, axis=0)
        dst_mean = np.mean(piece_arr, axis=0)
        dst_std = np.std(piece_arr, axis=0)
        use_transfer = True
    elif progress_warped_bgr is not None:
        occ_ref = []
        occ_prog = []
        prog_lab = _bgr_to_lab_f32(progress_warped_bgr)
        for r in range(rows):
            for c in range(cols):
                if cell_states[r][c] != "occupied":
                    continue
                y0, y1 = r * cell_px + pad_core, (r + 1) * cell_px - pad_core
                x0, x1 = c * cell_px + pad_core, (c + 1) * cell_px - pad_core
                if y1 <= y0 or x1 <= x0:
                    continue
                occ_ref.append(np.median(ref_lab[y0:y1, x0:x1].reshape(-1, 3), axis=0))
                occ_prog.append(np.median(prog_lab[y0:y1, x0:x1].reshape(-1, 3), axis=0))
        if len(occ_ref) >= 8:
            ref_arr = np.vstack(occ_ref)
            prog_arr = np.vstack(occ_prog)
            src_mean = np.mean(ref_arr, axis=0)
            src_std = np.std(ref_arr, axis=0)
            dst_mean = np.mean(prog_arr, axis=0)
            dst_std = np.std(prog_arr, axis=0)
            use_transfer = True

    priors: list[BoardCellPrior] = []
    for (r, c), rm in sorted(raw_means.items()):
        re = raw_edges[(r, c)]
        if use_transfer:
            cm = _reinhard_transfer_lab(rm, dst_mean, dst_std, src_mean, src_std)
            ce = [_reinhard_transfer_lab(v, dst_mean, dst_std, src_mean, src_std) for v in re]
        else:
            cm = rm
            ce = re
        priors.append(
            BoardCellPrior(
                row=r,
                col=c,
                ref_mean_lab=[round(float(x), 2) for x in cm],
                ref_edge_lab=[[round(float(x), 2) for x in ev] for ev in ce],
            )
        )
    return priors


def render_board_mask_overlay(
    progress_warped_bgr: np.ndarray,
    cell_states: list[list[str]],
    frontier_edges: list[BoardFrontierEdge],
    cell_px: int,
) -> np.ndarray:
    """Render visual overlay showing occupied/hole/ignored cells and frontier +/- edge types."""
    out = progress_warped_bgr.copy()
    overlay = progress_warped_bgr.copy()
    rows = len(cell_states)
    cols = len(cell_states[0]) if rows > 0 else 0

    for r in range(rows):
        for c in range(cols):
            x0, y0 = c * cell_px, r * cell_px
            x1, y1 = x0 + cell_px, y0 + cell_px
            st = cell_states[r][c]
            if st == "occupied":
                cv2.rectangle(overlay, (x0, y0), (x1, y1), (70, 180, 60), -1)
            elif st == "ignored":
                cv2.rectangle(overlay, (x0, y0), (x1, y1), (20, 20, 25), -1)
            else:
                cv2.rectangle(overlay, (x0, y0), (x1, y1), (200, 190, 40), -1)

    cv2.addWeighted(overlay, 0.28, out, 0.72, 0, out)

    for r in range(rows):
        for c in range(cols):
            x0, y0 = c * cell_px, r * cell_px
            x1, y1 = x0 + cell_px, y0 + cell_px
            st = cell_states[r][c]
            col = (
                (90, 220, 120)
                if st == "occupied"
                else (248, 204, 56)
                if st == "hole"
                else (90, 90, 100)
            )
            cv2.rectangle(out, (x0, y0), (x1, y1), col, 1)

    # Draw frontier edge markers (+ = loose piece needs Tab, - = needs Blank)
    for fe in frontier_edges:
        x0, y0 = fe.col * cell_px, fe.row * cell_px
        cx, cy = x0 + cell_px // 2, y0 + cell_px // 2
        if fe.direction == 0:
            mx, my = cx, y0 + 10
        elif fe.direction == 1:
            mx, my = x0 + cell_px - 10, cy
        elif fe.direction == 2:
            mx, my = cx, y0 + cell_px - 10
        else:
            mx, my = x0 + 10, cy
        sym = "+" if fe.expected_piece_edge_type == 1 else ("-" if fe.expected_piece_edge_type == -1 else "?")
        scol = (80, 255, 140) if fe.expected_piece_edge_type == 1 else ((40, 190, 255) if fe.expected_piece_edge_type == -1 else (200, 200, 210))
        cv2.circle(out, (mx, my), max(6, min(11, cell_px // 7)), (15, 20, 30), -1)
        f_scale = max(0.35, min(0.55, cell_px / 110.0))
        cv2.putText(out, sym, (mx - 4, my + 4), cv2.FONT_HERSHEY_SIMPLEX, f_scale, scol, 2, cv2.LINE_AA)

    return out
