from __future__ import annotations

import io
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from .models import HSVParams

TARGET_PIECE_SIDE = 200.0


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


def _build_background_mask(hsv: np.ndarray, params: HSVParams) -> np.ndarray:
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
    if float(np.sum(on_border)) / float(len(pts)) > 0.50:
        return True
    x, y, w, h = cv2.boundingRect(contour)
    if (w >= 0.90 * img_w) or (h >= 0.90 * img_h):
        return True
    return False


def segment_batch(
    img_bgr: np.ndarray, hsv_params: HSVParams
) -> tuple[list[dict[str, Any]], float]:
    """
    Step 1: Segment puzzle pieces from a high-contrast background and compute
    batch scale_factor normalizing median piece side length to 200.0 units.
    """
    img_h, img_w = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    bg_mask = _build_background_mask(hsv, hsv_params)
    fg_mask = cv2.bitwise_not(bg_mask)

    k = max(5, int(min(img_h, img_w) * 0.003) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    min_pre_area = max(200.0, 0.0004 * img_h * img_w)
    pre_contours: list[tuple[np.ndarray, float]] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_pre_area:
            continue
        if _touches_border_excessively(cnt, img_w, img_h):
            continue
        pre_contours.append((cnt, area))

    if not pre_contours:
        return [], 1.0

    areas = np.array([a for _, a in pre_contours], dtype=np.float64)
    median_area = float(np.median(areas))
    low_area = 0.25 * median_area
    high_area = 2.5 * median_area

    kept: list[dict[str, Any]] = []
    sides: list[float] = []
    for cnt, area in pre_contours:
        if area < low_area or area > high_area:
            continue
        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        side_avg = float((rw + rh) / 2.0)
        sides.append(side_avg)

        x, y, w, h = cv2.boundingRect(cnt)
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
                "bbox": [int(x), int(y), int(w), int(h)],
                "center_x": cx,
                "center_y": cy,
                "center_x_ratio": cx / float(img_w),
                "center_y_ratio": cy / float(img_h),
            }
        )

    if not kept:
        return [], 1.0

    median_side = float(np.median(np.array(sides, dtype=np.float64)))
    scale_factor = TARGET_PIECE_SIDE / max(median_side, 1.0)

    # Sort pieces in reading order (row bands of 0.5 * median_side, then left-to-right)
    band = max(10.0, 0.5 * median_side)
    kept.sort(key=lambda item: (int(item["center_y"] // band), item["center_x"]))

    return kept, float(scale_factor)


def render_annotated_image(
    img_bgr: np.ndarray, pieces_meta: list[dict[str, Any]]
) -> np.ndarray:
    """Draw bright contours and large legible #ID badges on the original tray image."""
    annotated = img_bgr.copy()
    if not pieces_meta:
        return annotated

    median_w = float(np.median([m["bbox"][2] for m in pieces_meta]))
    contour_thick = max(2, int(round(median_w * 0.02)))
    font = cv2.FONT_HERSHEY_SIMPLEX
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

        # Clamp text inside image
        h, w = annotated.shape[:2]
        tx = max(4, min(w - tw - 4, tx))
        ty = max(th + 4, min(h - 4, ty))

        # Dark halo + bright yellow text for high legibility on any sky shade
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
