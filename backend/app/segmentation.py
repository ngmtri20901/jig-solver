from __future__ import annotations

import io
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from .models import HSVParams, SegmentDebugStats, SegmentParams

TARGET_PIECE_SIDE = 200.0


@dataclass
class SegmentResult:
    pieces_meta: list[dict[str, Any]]
    scale_factor: float
    fg_mask: np.ndarray
    debug_stats: SegmentDebugStats
    rejected_merged_contours: list[np.ndarray] = field(default_factory=list)


def decode_and_orient_image(image_bytes: bytes, max_dim: int = 2400) -> np.ndarray:
    """Decode image bytes, apply EXIF orientation, cap max dimension, return BGR."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")
        w, h = img.size
        longest = max(w, h)
        if longest > max_dim:
            scale = max_dim / float(longest)
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        rgb = np.array(img, dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _build_background_mask_hsv(hsv: np.ndarray, params: HSVParams) -> np.ndarray:
    """Build HSV background mask supporting hue wrap-around (h_min > h_max)."""
    if params.h_min <= params.h_max:
        lower = np.array([params.h_min, params.s_min, params.v_min], dtype=np.uint8)
        upper = np.array([params.h_max, 255, 255], dtype=np.uint8)
        return cv2.inRange(hsv, lower, upper)
    lower1 = np.array([params.h_min, params.s_min, params.v_min], dtype=np.uint8)
    upper1 = np.array([179, 255, 255], dtype=np.uint8)
    lower2 = np.array([0, params.s_min, params.v_min], dtype=np.uint8)
    upper2 = np.array([params.h_max, 255, 255], dtype=np.uint8)
    return cv2.bitwise_or(cv2.inRange(hsv, lower1, upper1), cv2.inRange(hsv, lower2, upper2))


def _build_fg_mask_auto_lab(img_bgr: np.ndarray, params: SegmentParams) -> np.ndarray:
    """
    Zero-tap local CIELAB background subtraction.
    Estimates the smooth background surface directly under each pixel using a large
    median filter on a downsampled image, removing multi-fabric backgrounds while
    preserving both orange and white/light-gray sky pieces.
    """
    img_h, img_w = img_bgr.shape[:2]
    blurred = cv2.GaussianBlur(img_bgr, (5, 5), 0)
    lab_u8 = cv2.cvtColor(blurred, cv2.COLOR_BGR2Lab)

    scale = max(4, min(10, int(round(max(img_h, img_w) / 300.0))))
    sw = max(32, img_w // scale)
    sh = max(32, img_h // scale)
    small = cv2.resize(lab_u8, (sw, sh), interpolation=cv2.INTER_AREA)

    k_bg = max(21, min(55, (min(sw, sh) // 3) | 1))
    bg_small = cv2.medianBlur(small, k_bg)
    bg_u8 = cv2.resize(bg_small, (img_w, img_h), interpolation=cv2.INTER_LINEAR)

    diff = lab_u8.astype(np.float32) - bg_u8.astype(np.float32)
    dL = diff[:, :, 0] * (100.0 / 255.0)
    da = diff[:, :, 1]
    db = diff[:, :, 2]

    if params.shadow_suppress:
        dL = np.where(dL < 0.0, dL * 0.45, dL)

    de = np.sqrt(dL * dL + da * da + db * db)
    return (de > float(params.delta_e)).astype(np.uint8) * 255


def _build_fg_mask_sample_lab(img_bgr: np.ndarray, params: SegmentParams) -> np.ndarray:
    """
    Multi-point CIELAB background sampling.
    User taps 1-5 background points on the image; pixels close in CIELAB to any
    sampled background tone are removed.
    """
    if not params.bg_samples:
        return _build_fg_mask_auto_lab(img_bgr, params)

    img_h, img_w = img_bgr.shape[:2]
    blurred = cv2.GaussianBlur(img_bgr, (5, 5), 0)
    lab = cv2.cvtColor(blurred.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)

    samples: list[np.ndarray] = []
    half_patch = 4  # 9x9 patch
    for xr, yr in params.bg_samples:
        cx = int(np.clip(round(xr * (img_w - 1)), 0, img_w - 1))
        cy = int(np.clip(round(yr * (img_h - 1)), 0, img_h - 1))
        x0, x1 = max(0, cx - half_patch), min(img_w, cx + half_patch + 1)
        y0, y1 = max(0, cy - half_patch), min(img_h, cy + half_patch + 1)
        patch = lab[y0:y1, x0:x1].reshape(-1, 3)
        samples.append(np.median(patch, axis=0).astype(np.float32))

    min_de = np.full((img_h, img_w), np.inf, dtype=np.float32)
    for s in samples:
        dL = lab[:, :, 0] - s[0]
        da = lab[:, :, 1] - s[1]
        db = lab[:, :, 2] - s[2]
        if params.shadow_suppress:
            dL = np.where(dL < 0.0, dL * 0.45, dL)
        de = np.sqrt(dL * dL + da * da + db * db)
        min_de = np.minimum(min_de, de)

    return (min_de > float(params.delta_e)).astype(np.uint8) * 255


def _touches_border_excessively(contour: np.ndarray, img_w: int, img_h: int) -> bool:
    """Discard frame/edge artifacts that touch too much of the image boundary."""
    pts = contour.reshape(-1, 2)
    margin = 2
    on_border = (
        (pts[:, 0] <= margin)
        | (pts[:, 0] >= img_w - 1 - margin)
        | (pts[:, 1] <= margin)
        | (pts[:, 1] >= img_h - 1 - margin)
    )
    if len(pts) == 0:
        return True
    if float(np.sum(on_border)) / float(len(pts)) > 0.35:
        return True
    x, y, w, h = cv2.boundingRect(contour)
    if (w >= 0.90 * img_w) or (h >= 0.90 * img_h):
        return True
    return False


def segment_batch(
    img_bgr: np.ndarray, params: SegmentParams | HSVParams
) -> SegmentResult:
    """
    Step 1: Segment puzzle pieces from real-world fabric backgrounds using one of:
    - auto_lab (default): Local CIELAB median background subtraction + shadow suppression
    - sample_lab: Multi-point CIELAB sampling from user taps
    - hsv: Classic single-range HSV background keying

    Applies 2-tier filtering (absolute % area + shape -> robust median area) and
    returns full mask and debug stats.
    """
    t0 = time.perf_counter()
    if isinstance(params, HSVParams):
        seg_params = SegmentParams(mode="hsv", hsv=params)
    else:
        seg_params = params

    img_h, img_w = img_bgr.shape[:2]
    img_area = float(img_h * img_w)

    effective_mode = seg_params.mode
    if effective_mode == "auto_lab":
        fg_mask = _build_fg_mask_auto_lab(img_bgr, seg_params)
    elif effective_mode == "sample_lab":
        if not seg_params.bg_samples:
            effective_mode = "auto_lab"
        fg_mask = _build_fg_mask_sample_lab(img_bgr, seg_params)
    else:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        bg_mask = _build_background_mask_hsv(hsv, seg_params.hsv)
        fg_mask = cv2.bitwise_not(bg_mask)

    k = max(5, int(min(img_h, img_w) * 0.003) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    stats = SegmentDebugStats(mode=effective_mode, raw_contours=len(contours))
    min_abs_area = max(200.0, 0.0008 * img_area)
    max_abs_area = 0.08 * img_area

    # Tier 1: Independent of median_area (percent area + border + puzzle-piece shape)
    tier1: list[tuple[np.ndarray, float, float, list[int]]] = []
    shape_rejected: list[tuple[np.ndarray, float]] = []
    rejected_merged: list[np.ndarray] = []

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_abs_area:
            stats.rejected_too_small += 1
            continue
        if area > max_abs_area:
            stats.rejected_too_large += 1
            if not _touches_border_excessively(cnt, img_w, img_h):
                rejected_merged.append(cnt)
            continue
        if _touches_border_excessively(cnt, img_w, img_h):
            stats.rejected_border += 1
            continue

        hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
        solidity = area / max(hull_area, 1.0)
        if solidity < 0.50:
            stats.rejected_shape += 1
            shape_rejected.append((cnt, area))
            continue

        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        short_side = max(min(rw, rh), 1e-6)
        long_side = max(rw, rh)
        aspect = long_side / short_side
        if aspect > 2.2:
            stats.rejected_shape += 1
            shape_rejected.append((cnt, area))
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        extent = area / max(float(w * h), 1.0)
        if extent < 0.35:
            stats.rejected_shape += 1
            shape_rejected.append((cnt, area))
            continue

        side_avg = float((rw + rh) / 2.0)
        tier1.append((cnt, area, side_avg, [int(x), int(y), int(w), int(h)]))

    if not tier1:
        stats.elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return SegmentResult(
            pieces_meta=[],
            scale_factor=1.0,
            fg_mask=fg_mask,
            debug_stats=stats,
            rejected_merged_contours=rejected_merged,
        )

    # Tier 2: Robust median area on clean Tier-1 survivors
    areas = np.array([item[1] for item in tier1], dtype=np.float64)
    median_area = float(np.median(areas))
    stats.median_area = round(median_area, 1)
    low_area = 0.45 * median_area
    high_area = 1.85 * median_area

    # Flag touching pairs rejected by Tier-1 shape checks (e.g. aspect > 2.2)
    for cnt, area in shape_rejected:
        if area >= 1.55 * median_area:
            rejected_merged.append(cnt)

    kept: list[dict[str, Any]] = []
    sides: list[float] = []
    for cnt, area, side_avg, bbox in tier1:
        if area < low_area:
            stats.rejected_too_small += 1
            continue
        if area > high_area:
            stats.rejected_too_large += 1
            rejected_merged.append(cnt)
            continue

        sides.append(side_avg)
        x, y, w, h = bbox
        moments = cv2.moments(cnt)
        if moments["m00"] > 1e-6:
            cx = float(moments["m10"] / moments["m00"])
            cy = float(moments["m01"] / moments["m00"])
        else:
            cx = float(x + w / 2.0)
            cy = float(y + h / 2.0)

        kept.append(
            {
                "contour": cnt,
                "area": area,
                "bbox": bbox,
                "center_x": cx,
                "center_y": cy,
                "center_x_ratio": cx / float(img_w),
                "center_y_ratio": cy / float(img_h),
            }
        )

    stats.kept = len(kept)
    if not kept:
        stats.elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return SegmentResult(
            pieces_meta=[],
            scale_factor=1.0,
            fg_mask=fg_mask,
            debug_stats=stats,
            rejected_merged_contours=rejected_merged,
        )

    median_side = float(np.median(np.array(sides, dtype=np.float64)))
    scale_factor = TARGET_PIECE_SIDE / max(median_side, 1.0)

    # Sort pieces and merged blobs in reading order (row bands of 0.5 * median_side)
    band = max(10.0, 0.5 * median_side)
    kept.sort(key=lambda item: (int(item["center_y"] // band), item["center_x"]))

    def _blob_sort_key(cnt: np.ndarray) -> tuple[int, float]:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        return (int((by + bh * 0.5) // band), float(bx + bw * 0.5))

    rejected_merged.sort(key=_blob_sort_key)

    stats.elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return SegmentResult(
        pieces_meta=kept,
        scale_factor=float(scale_factor),
        fg_mask=fg_mask,
        debug_stats=stats,
        rejected_merged_contours=rejected_merged,
    )


def render_annotated_image(
    img_bgr: np.ndarray,
    pieces_meta: list[dict[str, Any]],
    rejected_merged_contours: list[np.ndarray] | None = None,
    merged_blob_ids: list[int] | None = None,
) -> np.ndarray:
    """
    Draw bright green contours and large #ID badges for valid pieces,
    plus red contours labeled 'Dinh #id' for rejected oversized/merged blobs.
    """
    annotated = img_bgr.copy()
    h, w = annotated.shape[:2]

    if pieces_meta:
        median_w = float(np.median([m["bbox"][2] for m in pieces_meta]))
    else:
        median_w = max(80.0, w * 0.05)

    contour_thick = max(2, int(round(median_w * 0.025)))
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Draw rejected merged/oversized contours in red first
    if rejected_merged_contours:
        warn_scale = max(0.55, min(2.0, median_w / 120.0))
        warn_thick = max(2, int(round(warn_scale * 2.0)))
        for idx, cnt in enumerate(rejected_merged_contours):
            bid = (
                merged_blob_ids[idx]
                if merged_blob_ids is not None and idx < len(merged_blob_ids)
                else idx + 1
            )
            cv2.drawContours(annotated, [cnt], -1, (50, 50, 255), contour_thick + 1, cv2.LINE_AA)
            bx, by, bw, bh = cv2.boundingRect(cnt)
            label = f"Dinh #{bid}"
            (tw, th), _ = cv2.getTextSize(label, font, warn_scale, warn_thick)
            tx = max(4, min(w - tw - 4, bx + (bw - tw) // 2))
            ty = max(th + 4, min(h - 4, by + (bh + th) // 2))
            cv2.putText(
                annotated,
                label,
                (tx, ty),
                font,
                warn_scale,
                (15, 23, 42),
                warn_thick + 3,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                label,
                (tx, ty),
                font,
                warn_scale,
                (80, 80, 255),
                warn_thick,
                cv2.LINE_AA,
            )

    if not pieces_meta:
        return annotated

    font_scale = max(0.7, min(3.2, median_w / 95.0))
    text_thick = max(2, int(round(font_scale * 2.4)))
    outline_thick = text_thick + max(3, int(round(font_scale * 2.8)))

    for item in pieces_meta:
        cnt = item["contour"]
        pid = item["id"]
        cv2.drawContours(annotated, [cnt], -1, (0, 255, 140), contour_thick, cv2.LINE_AA)

        label = f"#{pid}"
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, text_thick)
        tx = int(round(item["center_x"] - tw / 2.0))
        ty = int(round(item["center_y"] + th / 2.0))

        tx = max(4, min(w - tw - 4, tx))
        ty = max(th + 4, min(h - 4, ty))

        cv2.putText(
            annotated,
            label,
            (tx, ty),
            font,
            font_scale,
            (15, 23, 42),
            outline_thick,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            label,
            (tx, ty),
            font,
            font_scale,
            (0, 240, 255),
            text_thick,
            cv2.LINE_AA,
        )

    return annotated
