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


def _normalize_rect_angle(rect: tuple[tuple[float, float], tuple[float, float], float]) -> float:
    """Normalize minAreaRect angle into [-45, 45] degrees."""
    (_, _), (rw, rh), angle = rect
    if rw < rh:
        angle += 90.0
    while angle > 45.0:
        angle -= 90.0
    while angle < -45.0:
        angle += 90.0
    return float(angle)


def _keep_largest_component(mask: np.ndarray) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = np.zeros_like(mask)
    out[labels == largest] = 255
    return out


def _find_core_rect(
    piece_mask: np.ndarray, orig_area: float
) -> tuple[tuple[tuple[float, float], tuple[float, float], float], float]:
    """
    Step 2.1: Mask Erosion to isolate the rectangular core body of the puzzle piece,
    stripping away protruding tabs without using coarse approxPolyDP.
    Returns (core_rect, total_erode_radius).
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    eroded = piece_mask.copy()
    erode_radius = 0.0
    target_min_area = 0.40 * orig_area
    floor_area = 0.25 * orig_area

    for _ in range(30):
        cand = cv2.erode(eroded, kernel, iterations=1)
        cand = _keep_largest_component(cand)
        cand_area = float(cv2.countNonZero(cand))
        if cand_area < floor_area:
            break
        eroded = cand
        erode_radius += 2.0
        if cand_area <= target_min_area:
            break

    cnts, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        cnts, _ = cv2.findContours(piece_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        erode_radius = 0.0
    largest_cnt = max(cnts, key=cv2.contourArea)
    rect = cv2.minAreaRect(largest_cnt)
    return rect, erode_radius


def _order_box_points_cw(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points clockwise starting at Top-Left: [TL, TR, BR, BL]."""
    pts = pts.astype(np.float64)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float64)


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


def _sample_edge_colors_lab(
    rot_bgr: np.ndarray,
    rot_mask: np.ndarray,
    img_pts: np.ndarray,
    centroid: np.ndarray,
    step_px: float = 4.5,
) -> np.ndarray:
    """
    Step 3.5: At each of the 50 resampled points, step 4-5px inward along the local
    normal (falling back to centroid direction if outside mask), take the 3x3 mean BGR,
    and convert to CIELAB.
    """
    h, w = rot_bgr.shape[:2]
    n = len(img_pts)
    bgr_samples = np.zeros((n, 1, 3), dtype=np.float32)

    for i in range(n):
        p_prev = img_pts[max(0, i - 1)]
        p_next = img_pts[min(n - 1, i + 1)]
        tangent = p_next - p_prev
        t_norm = float(np.linalg.norm(tangent))
        if t_norm > 1e-6:
            u = tangent / t_norm
            # Contour is clockwise in image coords (x right, y down),
            # so inward normal is (-u_y, u_x).
            n_in = np.array([-u[1], u[0]], dtype=np.float64)
        else:
            d = centroid - img_pts[i]
            d_norm = float(np.linalg.norm(d))
            n_in = d / d_norm if d_norm > 1e-6 else np.array([0.0, 0.0])

        sp = img_pts[i] + n_in * step_px
        sx = int(round(np.clip(sp[0], 0, w - 1)))
        sy = int(round(np.clip(sp[1], 0, h - 1)))

        if rot_mask[sy, sx] == 0:
            d = centroid - img_pts[i]
            d_norm = float(np.linalg.norm(d))
            if d_norm > 1e-6:
                sp = img_pts[i] + (d / d_norm) * step_px
                sx = int(round(np.clip(sp[0], 0, w - 1)))
                sy = int(round(np.clip(sp[1], 0, h - 1)))

        y0, y1 = max(0, sy - 1), min(h, sy + 2)
        x0, x1 = max(0, sx - 1), min(w, sx + 2)
        patch = rot_bgr[y0:y1, x0:x1]
        patch_mask = rot_mask[y0:y1, x0:x1] > 0
        if np.any(patch_mask):
            mean_bgr = patch[patch_mask].mean(axis=0)
        else:
            mean_bgr = patch.reshape(-1, 3).mean(axis=0)
        bgr_samples[i, 0, :] = mean_bgr / 255.0

    lab_samples = cv2.cvtColor(bgr_samples, cv2.COLOR_BGR2Lab)
    return lab_samples.reshape(n, 3).astype(np.float64)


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

    # Step 2.1: Mask erosion core rect
    core_rect, erode_radius = _find_core_rect(piece_mask, orig_area)
    angle = _normalize_rect_angle(core_rect)
    center = core_rect[0]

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

    # Rotate core rectangle corners and expand back by erode_radius
    core_box = cv2.boxPoints(core_rect)
    core_box_ones = np.ones((4, 1), dtype=np.float64)
    rot_box = (rot_mat @ np.hstack([core_box, core_box_ones]).T).T
    rot_box_cw = _order_box_points_cw(rot_box)

    mask_ys, mask_xs = np.nonzero(rot_mask > 0)
    if len(mask_xs) > 0:
        mx0, mx1 = int(mask_xs.min()), int(mask_xs.max())
        my0, my1 = int(mask_ys.min()), int(mask_ys.max())
    else:
        mx0, my0, mx1, my1 = 0, 0, diag - 1, diag - 1

    # Expand theoretical corners outward from center of core box by erode_radius
    box_center = rot_box_cw.mean(axis=0)
    expanded_corners = np.zeros_like(rot_box_cw)
    for i in range(4):
        vec = rot_box_cw[i] - box_center
        v_norm = float(np.linalg.norm(vec))
        if v_norm > 1e-6:
            expanded_corners[i] = rot_box_cw[i] + (vec / v_norm) * (erode_radius * 1.414)
        else:
            expanded_corners[i] = rot_box_cw[i]
    expanded_corners[:, 0] = np.clip(expanded_corners[:, 0], mx0, mx1)
    expanded_corners[:, 1] = np.clip(expanded_corners[:, 1], my0, my1)

    centroid = np.array([float(mask_xs.mean()), float(mask_ys.mean())]) if len(mask_xs) > 0 else box_center
    corner_indices = _find_four_corner_indices(rot_pts, expanded_corners, centroid)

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

        colors_50 = _sample_edge_colors_lab(rot_bgr, rot_mask, img_pts_50, centroid, step_px=4.5)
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
