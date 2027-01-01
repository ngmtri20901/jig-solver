from __future__ import annotations

import cv2
import numpy as np

NUM_SAMPLE_POINTS = 50
MID_START = 10  # 20%
MID_END = 40  # 80% -> middle 60%


def _signed_area(pts: np.ndarray) -> float:
    """Shoelace signed area in image coords (x right, y down). Positive = clockwise."""
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _estimate_piece_angle(pts: np.ndarray) -> float:
    """
    Estimate the upright orientation angle (in [-45, 45] deg) of a puzzle piece
    using a 90-degree-periodic, length-weighted tangent histogram.
    Unlike eroded-blob minAreaRect, this never snaps to 45 deg diagonals.
    """
    n = len(pts)
    if n < 12:
        return 0.0
    step = max(2, n // 80)
    d = np.roll(pts, -step, axis=0) - np.roll(pts, step, axis=0)
    lens = np.linalg.norm(d, axis=1)
    a90 = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 90.0
    hist, _ = np.histogram(a90, bins=180, range=(0.0, 90.0), weights=lens)
    ker = np.array([1.0, 2.0, 4.0, 6.0, 8.0, 6.0, 4.0, 2.0, 1.0], dtype=np.float64)
    ker /= ker.sum()
    padded = np.concatenate([hist[-4:], hist, hist[:4]])
    smooth = np.convolve(padded, ker, mode="valid")
    theta = (int(np.argmax(smooth)) + 0.5) * 0.5
    if theta > 45.0:
        theta -= 90.0
    return float(theta)


def _find_core_box_corners(rot_mask: np.ndarray) -> np.ndarray:
    """
    2-pass alternating core-profile bounding box on the upright binary mask.
    Strips protruding tabs cleanly along both axes so theoretical corners sit
    right on the piece shoulders rather than on tab tips.
    Returns 4 corners in clockwise order: [TL, TR, BR, BL].
    """
    mb = rot_mask > 0
    ys_all, xs_all = np.nonzero(mb)
    if len(xs_all) == 0:
        return np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)

    fx0, fx1 = int(xs_all.min()), int(xs_all.max())
    fy0, fy1 = int(ys_all.min()), int(ys_all.max())

    col_h = mb.sum(axis=0)
    row_w = mb.sum(axis=1)
    nz_col = col_h[col_h > 0]
    nz_row = row_w[row_w > 0]

    xs_c = np.nonzero(col_h >= 0.45 * float(np.percentile(nz_col, 75)))[0]
    ys_c = np.nonzero(row_w >= 0.45 * float(np.percentile(nz_row, 75)))[0]

    ix0, ix1 = (int(xs_c[0]), int(xs_c[-1])) if len(xs_c) >= 2 else (fx0, fx1)
    iy0, iy1 = (int(ys_c[0]), int(ys_c[-1])) if len(ys_c) >= 2 else (fy0, fy1)

    for _ in range(2):
        rw_in = mb[:, ix0 : ix1 + 1].sum(axis=1)
        ch_in = mb[iy0 : iy1 + 1, :].sum(axis=0)
        ys_next = np.nonzero(rw_in >= 0.45 * float(max(ix1 - ix0 + 1, 1)))[0]
        xs_next = np.nonzero(ch_in >= 0.45 * float(max(iy1 - iy0 + 1, 1)))[0]
        if len(xs_next) >= 2:
            ix0, ix1 = int(xs_next[0]), int(xs_next[-1])
        if len(ys_next) >= 2:
            iy0, iy1 = int(ys_next[0]), int(ys_next[-1])

    return np.array(
        [
            [float(ix0), float(iy0)],
            [float(ix1), float(iy0)],
            [float(ix1), float(iy1)],
            [float(ix0), float(iy1)],
        ],
        dtype=np.float64,
    )


def _find_four_corner_indices(
    rot_pts: np.ndarray,
    theoretical_corners: np.ndarray,
    centroid: np.ndarray,
) -> list[int]:
    """
    Step 2.2: Project each theoretical core-rectangle corner to the closest point
    on the original rotated contour within that corner's quadrant.
    """
    n = len(rot_pts)
    dx = rot_pts[:, 0] - centroid[0]
    dy = rot_pts[:, 1] - centroid[1]

    quadrant_masks = [
        (dx <= 0) & (dy <= 0),  # TL
        (dx >= 0) & (dy <= 0),  # TR
        (dx >= 0) & (dy >= 0),  # BR
        (dx <= 0) & (dy >= 0),  # BL
    ]

    indices: list[int] = []
    for corner, qmask in zip(theoretical_corners, quadrant_masks):
        dists = np.sum((rot_pts - corner) ** 2, axis=1)
        if np.any(qmask):
            q_indices = np.nonzero(qmask)[0]
            best_idx = int(q_indices[np.argmin(dists[q_indices])])
        else:
            best_idx = int(np.argmin(dists))
        indices.append(best_idx)

    # Ensure strictly distinct indices in clockwise cyclic order
    if len(set(indices)) < 4:
        # Fallback: pick closest contour points separated by at least n//8
        indices = []
        used = np.zeros(n, dtype=bool)
        min_sep = max(3, n // 10)
        for corner in theoretical_corners:
            dists = np.sum((rot_pts - corner) ** 2, axis=1)
            dists[used] = np.inf
            best_idx = int(np.argmin(dists))
            indices.append(best_idx)
            for off in range(-min_sep, min_sep + 1):
                used[(best_idx + off) % n] = True

    # Sort cyclically starting from TL (index 0)
    tl_idx = indices[0]
    rel = [(idx - tl_idx) % n for idx in indices]
    if not (rel[0] < rel[1] < rel[2] < rel[3]):
        # Re-order the 4 chosen points by cyclic offset while keeping TL first
        paired = sorted(zip(rel, indices), key=lambda p: p[0])
        indices = [p[1] for p in paired]

    return indices


def _slice_closed_contour(pts: np.ndarray, start_idx: int, end_idx: int) -> np.ndarray:
    """Slice closed contour clockwise from start_idx to end_idx inclusive."""
    if start_idx <= end_idx:
        return pts[start_idx : end_idx + 1]
    return np.vstack([pts[start_idx:], pts[: end_idx + 1]])


def _resample_arc_length(
    curve_local: np.ndarray, img_pts: np.ndarray, n_samples: int = NUM_SAMPLE_POINTS
) -> tuple[np.ndarray, np.ndarray]:
    """Resample both local curve coordinates and corresponding image coords uniformly by arc length."""
    if len(curve_local) < 2:
        c = np.repeat(curve_local[:1], n_samples, axis=0)
        p = np.repeat(img_pts[:1], n_samples, axis=0)
        return c, p

    diffs = np.diff(curve_local, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total < 1e-6:
        c = np.repeat(curve_local[:1], n_samples, axis=0)
        p = np.repeat(img_pts[:1], n_samples, axis=0)
        return c, p

    targets = np.linspace(0.0, total, n_samples)
    c_x = np.interp(targets, cum, curve_local[:, 0])
    c_y = np.interp(targets, cum, curve_local[:, 1])
    i_x = np.interp(targets, cum, img_pts[:, 0])
    i_y = np.interp(targets, cum, img_pts[:, 1])

    return np.column_stack([c_x, c_y]), np.column_stack([i_x, i_y])


def measure_core_side(contour: np.ndarray) -> float:
    """
    Measure the tab-free core body side length (average of core width & height)
    in raw image pixels so scale_factor stays consistent between border batches
    (3 tabs) and interior batches (4 tabs).
    """
    x, y, w, h = cv2.boundingRect(contour)
    pad = 12
    local_cnt = contour.reshape(-1, 2).astype(np.float64) - np.array([x - pad, y - pad], dtype=np.float64)
    roi_w = w + 2 * pad
    roi_h = h + 2 * pad
    piece_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
    cv2.drawContours(piece_mask, [np.round(local_cnt).astype(np.int32)], -1, 255, thickness=-1)

    angle = _estimate_piece_angle(local_cnt)
    center = (float(local_cnt[:, 0].mean()), float(local_cnt[:, 1].mean()))
    diag = int(np.ceil(np.hypot(roi_w, roi_h))) + 16
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rot_mat[0, 2] += diag / 2.0 - center[0]
    rot_mat[1, 2] += diag / 2.0 - center[1]
    rot_mask = cv2.warpAffine(piece_mask, rot_mat, (diag, diag), flags=cv2.INTER_NEAREST, borderValue=0)

    corners = _find_core_box_corners(rot_mask)
    core_w = float(corners[1, 0] - corners[0, 0])
    core_h = float(corners[2, 1] - corners[1, 1])
    return max(1.0, 0.5 * (core_w + core_h))


def _sample_edge_colors_lab(
    rot_bgr: np.ndarray,
    rot_mask: np.ndarray,
    img_pts: np.ndarray,
    centroid: np.ndarray,
    core_corners: np.ndarray | None = None,
    step_px: float | None = None,
) -> np.ndarray:
    """
    Step 3.5: Sample clean interior border colors in CIELAB.
    Steps inward by max(6.0, 0.055 * core_side), takes the median of a 5x5 patch
    inside the mask, and filters out dark cardboard bevel/shadow pixels.
    """
    h, w = rot_bgr.shape[:2]
    n = len(img_pts)

    if core_corners is not None:
        ix0 = int(round(core_corners[0, 0]))
        iy0 = int(round(core_corners[0, 1]))
        ix1 = int(round(core_corners[1, 0]))
        iy1 = int(round(core_corners[2, 1]))
        core_side = 0.5 * (max(1, ix1 - ix0) + max(1, iy1 - iy0))
    else:
        ix0, iy0, ix1, iy1 = 0, 0, w - 1, h - 1
        core_side = 0.5 * min(h, w)

    if step_px is None:
        step_px = max(6.0, 0.055 * core_side)

    # Compute interior piece median lightness to detect dark rim shadow contamination
    pad_in = min(6, max(1, int(core_side * 0.08)))
    cy0 = max(0, iy0 + pad_in)
    cy1 = min(h, iy1 - pad_in)
    cx0 = max(0, ix0 + pad_in)
    cx1 = min(w, ix1 - pad_in)
    min_valid_L = 0.0
    if cy1 > cy0 and cx1 > cx0:
        inner_bgr = rot_bgr[cy0:cy1, cx0:cx1]
        inner_mask = rot_mask[cy0:cy1, cx0:cx1] > 0
        if np.any(inner_mask):
            inner_lab = cv2.cvtColor(
                inner_bgr[inner_mask].reshape(-1, 1, 3).astype(np.float32) / 255.0,
                cv2.COLOR_BGR2Lab,
            ).reshape(-1, 3)
            piece_med_L = float(np.median(inner_lab[:, 0]))
            if piece_med_L > 35.0:
                min_valid_L = 0.55 * piece_med_L

    def sample_patch_lab(pt_xy: np.ndarray) -> np.ndarray:
        sx = int(round(np.clip(pt_xy[0], 0, w - 1)))
        sy = int(round(np.clip(pt_xy[1], 0, h - 1)))
        y0, y1 = max(0, sy - 2), min(h, sy + 3)
        x0, x1 = max(0, sx - 2), min(w, sx + 3)
        patch = rot_bgr[y0:y1, x0:x1]
        patch_mask = rot_mask[y0:y1, x0:x1] > 0
        pixels = patch[patch_mask] if np.any(patch_mask) else patch.reshape(-1, 3)
        lab_px = cv2.cvtColor(
            pixels.reshape(-1, 1, 3).astype(np.float32) / 255.0,
            cv2.COLOR_BGR2Lab,
        ).reshape(-1, 3)
        if min_valid_L > 0.0:
            bright = lab_px[lab_px[:, 0] >= min_valid_L]
            if len(bright) >= 3:
                return np.median(bright, axis=0)
        return np.median(lab_px, axis=0)

    lab_samples = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        p_prev = img_pts[max(0, i - 1)]
        p_next = img_pts[min(n - 1, i + 1)]
        tangent = p_next - p_prev
        t_norm = float(np.linalg.norm(tangent))
        if t_norm > 1e-6:
            u = tangent / t_norm
            n_in = np.array([-u[1], u[0]], dtype=np.float64)
        else:
            d = centroid - img_pts[i]
            d_norm = float(np.linalg.norm(d))
            n_in = d / d_norm if d_norm > 1e-6 else np.array([0.0, 0.0])

        sp = img_pts[i] + n_in * step_px
        sx = int(round(np.clip(sp[0], 0, w - 1)))
        sy = int(round(np.clip(sp[1], 0, h - 1)))

        d_cent = centroid - img_pts[i]
        dc_norm = float(np.linalg.norm(d_cent))
        u_cent = d_cent / dc_norm if dc_norm > 1e-6 else np.array([0.0, 0.0])

        if rot_mask[sy, sx] == 0:
            sp = img_pts[i] + u_cent * step_px

        sample = sample_patch_lab(sp)
        if min_valid_L > 0.0 and float(sample[0]) < min_valid_L and dc_norm > 1e-6:
            sp2 = sp + u_cent * 3.5
            sample2 = sample_patch_lab(sp2)
            if float(sample2[0]) > float(sample[0]):
                sample = sample2

        lab_samples[i] = sample

    return lab_samples


def lab_to_hex(lab: list[float]) -> str:
    """Convert a single CIELAB triple (OpenCV float32 scale: L 0..100, a/b -128..127) to #RRGGBB."""
    arr = np.array([[[lab[0], lab[1], lab[2]]]], dtype=np.float32)
    bgr = cv2.cvtColor(arr, cv2.COLOR_Lab2BGR)
    bgr_u8 = np.clip(bgr[0, 0] * 255.0, 0, 255).astype(np.uint8)
    b, g, r = int(bgr_u8[0]), int(bgr_u8[1]), int(bgr_u8[2])
    return f"#{r:02x}{g:02x}{b:02x}"


def hex_to_lab(hex_color: str) -> list[float]:
    """Convert #RRGGBB hex string to OpenCV float32 CIELAB triple."""
    s = hex_color.strip().lstrip("#")
    if len(s) != 6:
        raise ValueError(f"Invalid hex color: {hex_color}")
    r = int(s[0:2], 16)
    g = int(s[2:4], 16)
    b = int(s[4:6], 16)
    bgr = np.array([[[b / 255.0, g / 255.0, r / 255.0]]], dtype=np.float32)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)[0, 0]
    return [float(lab[0]), float(lab[1]), float(lab[2])]


def extract_piece_features(
    img_bgr: np.ndarray, contour: np.ndarray, scale_factor: float
) -> tuple[np.ndarray, list[dict], list[float], str]:
    """
    Steps 2 & 3:
    - Erode mask to isolate core rectangle and rotate piece upright.
    - Project theoretical corners onto original contour to split into 4 clockwise edges.
    - Compute normalized 50-point curve signature, edge type (1/0/-1), and 50 CIELAB border colors.
    Returns (crop_rgba, edges, mean_lab, mean_hex).
    """
    img_h, img_w = img_bgr.shape[:2]
    x, y, w, h = cv2.boundingRect(contour)
    pad = 24
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(img_w, x + w + pad)
    y1 = min(img_h, y + h + pad)

    roi_bgr = img_bgr[y0:y1, x0:x1].copy()
    roi_h, roi_w = roi_bgr.shape[:2]
    local_cnt = contour.reshape(-1, 2).astype(np.float64) - np.array([x0, y0], dtype=np.float64)

    piece_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
    cv2.drawContours(piece_mask, [np.round(local_cnt).astype(np.int32)], -1, 255, thickness=-1)
    orig_area = float(cv2.countNonZero(piece_mask))

    # Step 2.1: Tangent-Mod-90 orientation estimation (never snaps to 45 deg diagonals)
    angle = _estimate_piece_angle(local_cnt)
    center = (float(local_cnt[:, 0].mean()), float(local_cnt[:, 1].mean()))

    # Compute expanded canvas to avoid clipping during rotation
    diag = int(np.ceil(np.hypot(roi_w, roi_h))) + 24
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rot_mat[0, 2] += diag / 2.0 - center[0]
    rot_mat[1, 2] += diag / 2.0 - center[1]

    rot_bgr = cv2.warpAffine(
        roi_bgr, rot_mat, (diag, diag), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    rot_mask = cv2.warpAffine(
        piece_mask, rot_mat, (diag, diag), flags=cv2.INTER_NEAREST, borderValue=0
    )

    # Rotate contour points directly for maximum precision
    ones = np.ones((len(local_cnt), 1), dtype=np.float64)
    rot_pts = (rot_mat @ np.hstack([local_cnt, ones]).T).T

    # Ensure clockwise winding in image coords (positive signed area)
    if _signed_area(rot_pts) < 0:
        rot_pts = rot_pts[::-1].copy()

    mask_ys, mask_xs = np.nonzero(rot_mask > 0)
    if len(mask_xs) > 0:
        mx0, mx1 = int(mask_xs.min()), int(mask_xs.max())
        my0, my1 = int(mask_ys.min()), int(mask_ys.max())
    else:
        mx0, my0, mx1, my1 = 0, 0, diag - 1, diag - 1

    # Step 2.2: 2-pass alternating core-profile box corners projected to contour
    theoretical_corners = _find_core_box_corners(rot_mask)
    centroid = theoretical_corners.mean(axis=0)
    corner_indices = _find_four_corner_indices(rot_pts, theoretical_corners, centroid)

    # Step 2.3 & Step 3: Slice 4 clockwise edges and encode curves + CIELAB colors
    edges: list[dict] = []
    all_labs: list[np.ndarray] = []

    for edge_idx in range(4):
        start_i = corner_indices[edge_idx]
        end_i = corner_indices[(edge_idx + 1) % 4]
        seg_pts = _slice_closed_contour(rot_pts, start_i, end_i)

        p0 = seg_pts[0]
        p1 = seg_pts[-1]
        vec = p1 - p0
        raw_len = float(np.linalg.norm(vec))
        norm_len = raw_len * scale_factor

        if raw_len > 1e-6:
            u = vec / raw_len
        else:
            u = np.array([1.0, 0.0], dtype=np.float64)

        # Clockwise contour in image coords (x right, y down) -> outward normal is (u_y, -u_x)
        n_out = np.array([u[1], -u[0]], dtype=np.float64)

        rel = seg_pts - p0
        x_local = (rel @ u) * scale_factor
        y_local = (rel @ n_out) * scale_factor
        curve_local = np.column_stack([x_local, y_local])

        curve_50, img_pts_50 = _resample_arc_length(curve_local, seg_pts, NUM_SAMPLE_POINTS)

        mid_y = curve_50[MID_START:MID_END, 1]
        thresh = 0.12 * norm_len
        if float(np.max(mid_y)) > thresh:
            edge_type = 1  # Tab (Lồi)
        elif float(np.min(mid_y)) < -thresh:
            edge_type = -1  # Blank (Lõm)
        else:
            edge_type = 0  # Flat (Thẳng)

        colors_50 = _sample_edge_colors_lab(
            rot_bgr,
            rot_mask,
            img_pts_50,
            centroid,
            core_corners=theoretical_corners,
        )
        all_labs.append(colors_50)

        edges.append(
            {
                "edge_index": edge_idx,
                "edge_type": edge_type,
                "length": round(norm_len, 4),
                "curve": [[round(float(px), 4), round(float(py), 4)] for px, py in curve_50],
                "colors": [
                    [round(float(l), 3), round(float(a), 3), round(float(b), 3)]
                    for l, a, b in colors_50
                ],
            }
        )

    all_labs_arr = np.vstack(all_labs)
    mean_lab_arr = all_labs_arr.mean(axis=0)
    mean_lab = [round(float(v), 3) for v in mean_lab_arr]
    mean_hex = lab_to_hex(mean_lab)

    # Tight upright RGBA crop for UI rendering
    crop_pad = 4
    cx0 = max(0, mx0 - crop_pad)
    cy0 = max(0, my0 - crop_pad)
    cx1 = min(diag, mx1 + crop_pad + 1)
    cy1 = min(diag, my1 + crop_pad + 1)
    crop_bgr = rot_bgr[cy0:cy1, cx0:cx1]
    crop_alpha = rot_mask[cy0:cy1, cx0:cx1]
    crop_rgba = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGBA)
    crop_rgba[:, :, 3] = crop_alpha

    return crop_rgba, edges, mean_lab, mean_hex


def _split_segment_monotonically(seg_pts: np.ndarray, num_parts: int, targets: list[np.ndarray]) -> list[np.ndarray]:
    """
    Split an ordered perimeter segment into `num_parts` contiguous sub-segments
    by projecting each interior target split point monotonically along the segment.
    """
    if num_parts <= 1 or len(seg_pts) < 4:
        return [seg_pts]

    split_indices = [0]
    n = len(seg_pts)
    for k in range(1, num_parts):
        lo = split_indices[-1] + 1
        hi = n - (num_parts - k)
        if lo >= hi:
            split_indices.append(min(n - 1, lo))
            continue
        sub = seg_pts[lo:hi]
        dists = np.sum((sub - targets[k - 1]) ** 2, axis=1)
        best = lo + int(np.argmin(dists))
        split_indices.append(best)
    split_indices.append(n - 1)

    parts: list[np.ndarray] = []
    for k in range(num_parts):
        a = split_indices[k]
        b = split_indices[k + 1]
        parts.append(seg_pts[a : b + 1])
    return parts


def _encode_outer_edge(
    edge_idx: int,
    seg_pts: np.ndarray,
    scale_factor: float,
    rot_bgr: np.ndarray,
    rot_mask: np.ndarray,
    centroid: np.ndarray,
    core_corners: np.ndarray,
) -> tuple[dict, np.ndarray]:
    """Encode a real outer perimeter sub-edge into a 50-point curve + shadow-free CIELAB colors."""
    p0 = seg_pts[0]
    p1 = seg_pts[-1]
    vec = p1 - p0
    raw_len = float(np.linalg.norm(vec))
    norm_len = raw_len * scale_factor
    u = vec / raw_len if raw_len > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)
    n_out = np.array([u[1], -u[0]], dtype=np.float64)

    rel = seg_pts - p0
    curve_local = np.column_stack([(rel @ u) * scale_factor, (rel @ n_out) * scale_factor])
    curve_50, img_pts_50 = _resample_arc_length(curve_local, seg_pts, NUM_SAMPLE_POINTS)

    mid_y = curve_50[MID_START:MID_END, 1]
    thresh = 0.12 * norm_len
    if float(np.max(mid_y)) > thresh:
        edge_type = 1
    elif float(np.min(mid_y)) < -thresh:
        edge_type = -1
    else:
        edge_type = 0

    colors_50 = _sample_edge_colors_lab(
        rot_bgr,
        rot_mask,
        img_pts_50,
        centroid,
        core_corners=core_corners,
    )
    edge_dict = {
        "edge_index": edge_idx,
        "edge_type": edge_type,
        "length": round(norm_len, 4),
        "curve": [[round(float(px), 4), round(float(py), 4)] for px, py in curve_50],
        "colors": [
            [round(float(l), 3), round(float(a), 3), round(float(b), 3)]
            for l, a, b in colors_50
        ],
        "is_internal": False,
    }
    return edge_dict, colors_50


def _make_internal_edge(edge_idx: int, norm_len: float, fill_lab: list[float]) -> dict:
    """Create a dummy internal edge marker for glued seams inside a rectangular super-piece."""
    xs = np.linspace(0.0, norm_len, NUM_SAMPLE_POINTS)
    return {
        "edge_index": edge_idx,
        "edge_type": 0,
        "length": round(float(norm_len), 4),
        "curve": [[round(float(x), 4), 0.0] for x in xs],
        "colors": [[round(float(fill_lab[0]), 3), round(float(fill_lab[1]), 3), round(float(fill_lab[2]), 3)] for _ in range(NUM_SAMPLE_POINTS)],
        "is_internal": True,
    }


def extract_rect_cluster_features(
    img_bgr: np.ndarray,
    contour: np.ndarray,
    rows: int,
    cols: int,
    scale_factor: float,
) -> list[dict]:
    """
    Split a pre-assembled rectangular R x C glued cluster blob directly into R*C
    sub-pieces while preserving the real outer perimeter curves & CIELAB border colors
    and marking internal glued seams with `is_internal = True`.
    """
    img_h, img_w = img_bgr.shape[:2]
    x, y, w, h = cv2.boundingRect(contour)
    pad = 24
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(img_w, x + w + pad)
    y1 = min(img_h, y + h + pad)

    roi_bgr = img_bgr[y0:y1, x0:x1].copy()
    roi_h, roi_w = roi_bgr.shape[:2]
    local_cnt = contour.reshape(-1, 2).astype(np.float64) - np.array([x0, y0], dtype=np.float64)

    blob_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
    cv2.drawContours(blob_mask, [np.round(local_cnt).astype(np.int32)], -1, 255, thickness=-1)

    angle = _estimate_piece_angle(local_cnt)
    center = (float(local_cnt[:, 0].mean()), float(local_cnt[:, 1].mean()))
    diag = int(np.ceil(np.hypot(roi_w, roi_h))) + 28

    def _rotate_blob(ang: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rm = cv2.getRotationMatrix2D(center, ang, 1.0)
        rm[0, 2] += diag / 2.0 - center[0]
        rm[1, 2] += diag / 2.0 - center[1]
        rb = cv2.warpAffine(roi_bgr, rm, (diag, diag), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        rmask = cv2.warpAffine(blob_mask, rm, (diag, diag), flags=cv2.INTER_NEAREST, borderValue=0)
        ones = np.ones((len(local_cnt), 1), dtype=np.float64)
        rp = (rm @ np.hstack([local_cnt, ones]).T).T
        if _signed_area(rp) < 0:
            rp = rp[::-1].copy()
        cc = _find_core_box_corners(rmask)
        return rm, rb, rmask, rp, cc

    rot_mat, rot_bgr, rot_mask, rot_pts, core_corners = _rotate_blob(angle)
    core_w = float(core_corners[1, 0] - core_corners[0, 0])
    core_h = float(core_corners[2, 1] - core_corners[1, 1])

    # Align the cluster's long axis with the requested (rows, cols)
    if (cols > rows and core_h > core_w * 1.15) or (rows > cols and core_w > core_h * 1.15):
        angle += 90.0
        rot_mat, rot_bgr, rot_mask, rot_pts, core_corners = _rotate_blob(angle)

    ix0, iy0 = float(core_corners[0, 0]), float(core_corners[0, 1])
    ix1, iy1 = float(core_corners[2, 0]), float(core_corners[2, 1])
    cell_w = max(1.0, (ix1 - ix0) / float(cols))
    cell_h = max(1.0, (iy1 - iy0) / float(rows))
    cell_side = 0.5 * (cell_w + cell_h)
    centroid = core_corners.mean(axis=0)

    corner_indices = _find_four_corner_indices(rot_pts, core_corners, centroid)
    top_seg = _slice_closed_contour(rot_pts, corner_indices[0], corner_indices[1])
    right_seg = _slice_closed_contour(rot_pts, corner_indices[1], corner_indices[2])
    bottom_seg = _slice_closed_contour(rot_pts, corner_indices[2], corner_indices[3])
    left_seg = _slice_closed_contour(rot_pts, corner_indices[3], corner_indices[0])

    top_parts = _split_segment_monotonically(
        top_seg,
        cols,
        [np.array([ix0 + k * cell_w, iy0]) for k in range(1, cols)],
    )
    right_parts = _split_segment_monotonically(
        right_seg,
        rows,
        [np.array([ix1, iy0 + k * cell_h]) for k in range(1, rows)],
    )
    bottom_parts = _split_segment_monotonically(
        bottom_seg,
        cols,
        [np.array([ix1 - k * cell_w, iy1]) for k in range(1, cols)],
    )
    left_parts = _split_segment_monotonically(
        left_seg,
        rows,
        [np.array([ix0, iy1 - k * cell_h]) for k in range(1, rows)],
    )

    inv_rot_mat = cv2.invertAffineTransform(rot_mat)
    tab_margin = max(6, int(round(0.28 * cell_side)))

    results: list[dict] = []
    for r in range(rows):
        for c in range(cols):
            cx_lo = ix0 + c * cell_w
            cx_hi = ix0 + (c + 1) * cell_w
            cy_lo = iy0 + r * cell_h
            cy_hi = iy0 + (r + 1) * cell_h
            cell_corners = np.array(
                [[cx_lo, cy_lo], [cx_hi, cy_lo], [cx_hi, cy_hi], [cx_lo, cy_hi]],
                dtype=np.float64,
            )
            cell_center_rot = np.array([0.5 * (cx_lo + cx_hi), 0.5 * (cy_lo + cy_hi)], dtype=np.float64)

            # Interior fallback color for internal seams or fully surrounded cells
            sy0 = max(0, int(round(cy_lo + 4)))
            sy1 = min(diag, int(round(cy_hi - 4)))
            sx0 = max(0, int(round(cx_lo + 4)))
            sx1 = min(diag, int(round(cx_hi - 4)))
            if sy1 > sy0 and sx1 > sx0:
                patch = rot_bgr[sy0:sy1, sx0:sx1]
                pmask = rot_mask[sy0:sy1, sx0:sx1] > 0
                px = patch[pmask] if np.any(pmask) else patch.reshape(-1, 3)
                lab_px = cv2.cvtColor(
                    px.reshape(-1, 1, 3).astype(np.float32) / 255.0,
                    cv2.COLOR_BGR2Lab,
                ).reshape(-1, 3)
                med_lab = np.median(lab_px, axis=0)
                cell_fill_lab = [round(float(v), 3) for v in med_lab]
            else:
                cell_fill_lab = [70.0, 0.0, 0.0]

            edges: list[dict] = []
            outer_labs: list[np.ndarray] = []

            # 0: Top
            if r == 0:
                ed, cl = _encode_outer_edge(0, top_parts[c], scale_factor, rot_bgr, rot_mask, cell_center_rot, cell_corners)
                edges.append(ed)
                outer_labs.append(cl)
            else:
                edges.append(_make_internal_edge(0, cell_w * scale_factor, cell_fill_lab))

            # 1: Right
            if c == cols - 1:
                ed, cl = _encode_outer_edge(1, right_parts[r], scale_factor, rot_bgr, rot_mask, cell_center_rot, cell_corners)
                edges.append(ed)
                outer_labs.append(cl)
            else:
                edges.append(_make_internal_edge(1, cell_h * scale_factor, cell_fill_lab))

            # 2: Bottom (bottom_parts is ordered Right->Left: index cols-1-c corresponds to col c)
            if r == rows - 1:
                ed, cl = _encode_outer_edge(2, bottom_parts[cols - 1 - c], scale_factor, rot_bgr, rot_mask, cell_center_rot, cell_corners)
                edges.append(ed)
                outer_labs.append(cl)
            else:
                edges.append(_make_internal_edge(2, cell_w * scale_factor, cell_fill_lab))

            # 3: Left (left_parts is ordered Bottom->Top: index rows-1-r corresponds to row r)
            if c == 0:
                ed, cl = _encode_outer_edge(3, left_parts[rows - 1 - r], scale_factor, rot_bgr, rot_mask, cell_center_rot, cell_corners)
                edges.append(ed)
                outer_labs.append(cl)
            else:
                edges.append(_make_internal_edge(3, cell_h * scale_factor, cell_fill_lab))

            if outer_labs:
                mean_lab_arr = np.vstack(outer_labs).mean(axis=0)
                mean_lab = [round(float(v), 3) for v in mean_lab_arr]
            else:
                mean_lab = cell_fill_lab
            mean_hex = lab_to_hex(mean_lab)

            # Crop upright RGBA sub-piece (margin only on outer perimeter sides)
            crop_x0 = max(0, int(round(cx_lo - (tab_margin if c == 0 else 0))))
            crop_x1 = min(diag, int(round(cx_hi + (tab_margin if c == cols - 1 else 0))))
            crop_y0 = max(0, int(round(cy_lo - (tab_margin if r == 0 else 0))))
            crop_y1 = min(diag, int(round(cy_hi + (tab_margin if r == rows - 1 else 0))))
            crop_bgr = rot_bgr[crop_y0:crop_y1, crop_x0:crop_x1]
            crop_alpha = rot_mask[crop_y0:crop_y1, crop_x0:crop_x1]
            crop_rgba = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGBA)
            crop_rgba[:, :, 3] = crop_alpha

            # Map cell center back to original tray image coordinates
            orig_pt = inv_rot_mat @ np.array([cell_center_rot[0], cell_center_rot[1], 1.0], dtype=np.float64)
            orig_cx = float(np.clip(orig_pt[0] + x0, 0.0, img_w - 1.0))
            orig_cy = float(np.clip(orig_pt[1] + y0, 0.0, img_h - 1.0))
            bw = int(round(cell_w))
            bh = int(round(cell_h))
            bx = int(max(0, round(orig_cx - bw / 2.0)))
            by = int(max(0, round(orig_cy - bh / 2.0)))

            results.append(
                {
                    "dr": r,
                    "dc": c,
                    "crop_rgba": crop_rgba,
                    "edges": edges,
                    "mean_lab": mean_lab,
                    "mean_hex": mean_hex,
                    "center_x": orig_cx,
                    "center_y": orig_cy,
                    "center_x_ratio": orig_cx / float(img_w),
                    "center_y_ratio": orig_cy / float(img_h),
                    "bbox": [bx, by, bw, bh],
                    "area": float(bw * bh),
                }
            )

    return results
