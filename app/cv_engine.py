"""Deterministic Computer Vision QA checks, video keyframe extraction, and print-proof redline renderer."""

from __future__ import annotations

import io
import math
import re
import shutil
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.schemas import AuditFinding, AuditReport, BrandProfile, PlatformPreset


@dataclass
class ExtractedFrame:
    frame_index: int
    timestamp_ms: int
    timecode: str
    png_bytes: bytes


@dataclass
class CarouselGridTile:
    index: int
    row: int
    col: int
    label: str
    png_bytes: bytes
    width_px: int
    height_px: int


def _hex_to_rgb(hex_code: str) -> tuple[int, int, int]:
    h = hex_code.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(
        max(0, min(255, int(rgb[0]))),
        max(0, min(255, int(rgb[1]))),
        max(0, min(255, int(rgb[2]))),
    )


def _color_distance(c1: tuple[int, int, int], c2: tuple[int, int, int]) -> float:
    """Weighted perceptual RGB distance (redmean approximation)."""
    rmean = (c1[0] + c2[0]) / 2.0
    dr = c1[0] - c2[0]
    dg = c1[1] - c2[1]
    db = c1[2] - c2[2]
    return math.sqrt(
        (2.0 + rmean / 256.0) * (dr * dr)
        + 4.0 * (dg * dg)
        + (2.0 + (255.0 - rmean) / 256.0) * (db * db)
    )


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    def _lin(c: float) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(rgb[0]) + 0.7152 * _lin(rgb[1]) + 0.0722 * _lin(rgb[2])


def _wcag_contrast(c1: tuple[int, int, int], c2: tuple[int, int, int]) -> float:
    l1 = _relative_luminance(c1)
    l2 = _relative_luminance(c2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def format_timecode(ms: int) -> str:
    total_s, rem_ms = divmod(max(0, ms), 1000)
    hours, rem_s = divmod(total_s, 3600)
    minutes, seconds = divmod(rem_s, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{rem_ms:03d}"


def detect_format_and_platforms(
    image_bytes: bytes,
    requested: PlatformPreset = "auto",
) -> tuple[PlatformPreset, int, int, str, list[str]]:
    """Detects exact WxH, aspect ratio label, resolved safe-zone preset, and all matching platforms."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            w, h = img.size
    except Exception:
        return (requested if requested != "auto" else "generic"), 0, 0, "Unknown", ["Web / General Display"]

    if w <= 0 or h <= 0:
        return (requested if requested != "auto" else "generic"), 0, 0, "Unknown", ["Web / General Display"]

    ratio = w / float(h)
    high_res_print = min(w, h) >= 1200

    if ratio <= 0.72:
        auto_preset: PlatformPreset = "reels_shorts_9_16"
        ratio_label = "9:16 Portrait"
        platforms = [
            "Instagram Reels",
            "YouTube Shorts",
            "TikTok",
            "Instagram & Facebook Stories",
            "WhatsApp Status",
            "Snapchat Spotlight",
        ]
    elif ratio < 0.88:
        auto_preset = "portrait_4_5"
        ratio_label = "4:5 Portrait Feed"
        platforms = [
            "Instagram Portrait Feed (4:5)",
            "Facebook Mobile Feed",
            "LinkedIn Vertical Ad",
            "Pinterest Standard Pin",
        ]
        if high_res_print:
            platforms.append("Print Poster / Flyer")
    elif ratio <= 1.15:
        auto_preset = "square_1_1"
        ratio_label = "1:1 Square"
        platforms = [
            "Instagram Square Feed",
            "Facebook Feed & Carousel",
            "LinkedIn Single Image",
            "X / Twitter Feed",
            "WhatsApp Business Catalog",
        ]
    elif ratio >= 1.45:
        auto_preset = "widescreen_16_9"
        ratio_label = "16:9 Widescreen"
        platforms = [
            "YouTube Widescreen",
            "LinkedIn Video & Banner",
            "CTV / OTT Display",
            "Digital OOH Screen",
            "Website Hero",
        ]
    else:
        auto_preset = "print_bleed" if high_res_print else "generic"
        ratio_label = "4:3 / Print Landscape"
        platforms = [
            "Print Flyer / Magazine Proof",
            "IAB Digital Display",
            "Presentation / Deck Hero",
            "Facebook Classic Feed",
        ]

    resolved = auto_preset if requested == "auto" else requested
    return resolved, w, h, ratio_label, platforms


def infer_platform_preset(image_bytes: bytes, requested: PlatformPreset = "auto") -> PlatformPreset:
    """Infers the optimal safe-zone preset from actual asset aspect ratio when preset='auto'."""
    resolved, _, _, _, _ = detect_format_and_platforms(image_bytes, requested)
    return resolved


def _find_uniform_gutters(axis_std: np.ndarray, total_len: int, max_ratio: float = 0.08) -> list[tuple[int, int]]:
    """Finds contiguous internal low-variance gutter bands (white/gray/black grid dividers)."""
    low = axis_std <= 6.5
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for i, flag in enumerate(low):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            spans.append((start, i))
            start = None
    if start is not None:
        spans.append((start, len(low)))

    min_edge = int(total_len * 0.08)
    max_edge = int(total_len * 0.92)
    max_gutter = max(4, int(total_len * max_ratio))
    internal: list[tuple[int, int]] = []
    for s, e in spans:
        if s >= min_edge and e <= max_edge and 2 <= (e - s) <= max_gutter:
            internal.append((s, e))
    return internal


def _intervals_from_gutters(gutters: list[tuple[int, int]], total_len: int, min_seg: int) -> list[tuple[int, int]]:
    segs: list[tuple[int, int]] = []
    cur = 0
    for gs, ge in gutters:
        if gs - cur >= min_seg:
            segs.append((cur, gs))
        cur = ge
    if total_len - cur >= min_seg:
        segs.append((cur, total_len))
    return segs


def detect_and_split_carousel_or_grid(image_bytes: bytes) -> tuple[bool, str, list[CarouselGridTile]]:
    """Detects composite multi-post grids (2x2, 3x3) or horizontal carousel strips and splits into individual slides."""
    try:
        pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        return False, "", []

    w, h = pil.size
    if w < 300 or h < 200:
        return False, "", []

    arr = np.array(pil)
    # Trim 2% outer border noise before computing column/row uniformity
    y0, y1 = int(h * 0.02), max(int(h * 0.98), int(h * 0.02) + 10)
    x0, x1 = int(w * 0.02), max(int(w * 0.98), int(w * 0.02) + 10)
    col_std = np.std(arr[y0:y1, :, :], axis=(0, 2))
    row_std = np.std(arr[:, x0:x1, :], axis=(1, 2))

    v_gutters = _find_uniform_gutters(col_std, w)
    h_gutters = _find_uniform_gutters(row_std, h)

    x_segs = _intervals_from_gutters(v_gutters, w, max(120, int(w * 0.14))) if v_gutters else [(0, w)]
    y_segs = _intervals_from_gutters(h_gutters, h, max(120, int(h * 0.14))) if h_gutters else [(0, h)]

    # Strip outer blank frame margins if gutters trimmed evenly
    def _regular_segments(segs: list[tuple[int, int]]) -> bool:
        if len(segs) <= 1:
            return True
        lens = [e - s for s, e in segs]
        return max(lens) / max(1.0, float(min(lens))) <= 1.25

    valid_grid = False
    if len(x_segs) >= 2 and len(y_segs) >= 2 and _regular_segments(x_segs) and _regular_segments(y_segs):
        valid_grid = True
    elif len(x_segs) >= 2 and len(y_segs) == 1 and _regular_segments(x_segs):
        tw = x_segs[0][1] - x_segs[0][0]
        th = y_segs[0][1] - y_segs[0][0]
        if 0.45 <= (tw / float(max(1, th))) <= 1.85 and (w / float(h) >= 1.65 or len(x_segs) >= 3):
            valid_grid = True
    elif len(y_segs) >= 2 and len(x_segs) == 1 and _regular_segments(y_segs):
        tw = x_segs[0][1] - x_segs[0][0]
        th = y_segs[0][1] - y_segs[0][0]
        if 0.45 <= (tw / float(max(1, th))) <= 1.85 and (h / float(w) >= 1.65 or len(y_segs) >= 3):
            valid_grid = True

    if valid_grid:
        tiles: list[CarouselGridTile] = []
        idx = 0
        for r_i, (sy, ey) in enumerate(y_segs):
            for c_i, (sx, ex) in enumerate(x_segs):
                crop = pil.crop((sx, sy, ex, ey))
                # Ensure tile has non-empty creative content (skip blank leftover cells)
                if float(np.std(np.array(crop))) < 6.0:
                    continue
                buf = io.BytesIO()
                crop.save(buf, format="PNG")
                lbl = (
                    f"Slide {idx + 1}"
                    if len(y_segs) == 1 or len(x_segs) == 1
                    else f"Grid R{r_i + 1}·C{c_i + 1}"
                )
                tiles.append(
                    CarouselGridTile(
                        index=idx,
                        row=r_i,
                        col=c_i,
                        label=lbl,
                        png_bytes=buf.getvalue(),
                        width_px=ex - sx,
                        height_px=ey - sy,
                    )
                )
                idx += 1
        if len(tiles) >= 2:
            layout = (
                f"1×{len(tiles)} Carousel Strip"
                if len(y_segs) == 1
                else (f"{len(tiles)}×1 Post Stack" if len(x_segs) == 1 else f"{len(y_segs)}×{len(x_segs)} Post Grid")
            )
            return True, layout, tiles

    # Case B: Seamless Horizontal Carousel Strip without gutters (e.g. 5400x1080 = 5x 1:1, 3240x1350 = 3x 4:5)
    overall_ratio = w / float(h)
    if overall_ratio >= 1.92:
        targets = (1.0, 0.8, 0.5625)  # 1:1, 4:5, 9:16 slide ratios
        best_n = 0
        best_err = 999.0
        for n in range(2, 11):
            slide_w = w / float(n)
            if slide_w < 280:
                continue
            sr = slide_w / float(h)
            err = min(abs(sr - t) for t in targets)
            if err <= 0.035 and (w % n == 0 or err < best_err):
                if err < best_err or (abs(err - best_err) < 0.005 and w % n == 0):
                    best_err = err
                    best_n = n
        if best_n >= 2:
            tiles = []
            for i in range(best_n):
                sx = int(round(i * w / best_n))
                ex = int(round((i + 1) * w / best_n))
                crop = pil.crop((sx, 0, ex, h))
                buf = io.BytesIO()
                crop.save(buf, format="PNG")
                tiles.append(
                    CarouselGridTile(
                        index=i,
                        row=0,
                        col=i,
                        label=f"Slide {i + 1}",
                        png_bytes=buf.getvalue(),
                        width_px=ex - sx,
                        height_px=h,
                    )
                )
            return True, f"1×{best_n} Seamless Carousel", tiles

    return False, "", []


def carousel_platforms_for_tile(tile_bytes: bytes, grid_layout: str, tile_count: int) -> tuple[PlatformPreset, int, int, str, list[str]]:
    """Builds carousel/grid format metadata & matching platforms based on per-slide dimensions."""
    resolved, tw, th, base_ratio, _ = detect_format_and_platforms(tile_bytes, "auto")
    label = f"{grid_layout} ({tile_count} tiles · {tw}×{th}px {base_ratio})"
    platforms = [
        "Instagram Carousel",
        "LinkedIn Document / Carousel",
        "Facebook Multi-Card Carousel",
    ]
    if "Grid" in grid_layout:
        platforms.append("Instagram Profile Grid Sheet")
    else:
        platforms.append("TikTok Photo Carousel")
    return resolved, tw, th, label, platforms


def _norm_box(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> list[int]:
    return [
        max(0, min(1000, int(round(y1 / h * 1000)))),
        max(0, min(1000, int(round(x1 / w * 1000)))),
        max(0, min(1000, int(round(y2 / h * 1000)))),
        max(0, min(1000, int(round(x2 / w * 1000)))),
    ]


def _box_iou(a: list[int], b: list[int]) -> float:
    ay1, ax1, ay2, ax2 = a
    by1, bx1, by2, bx2 = b
    iy1, ix1 = max(ay1, by1), max(ax1, bx1)
    iy2, ix2 = min(ay2, by2), min(ax2, bx2)
    if iy2 <= iy1 or ix2 <= ix1:
        return 0.0
    inter = (iy2 - iy1) * (ix2 - ix1)
    area_a = max(1, (ay2 - ay1) * (ax2 - ax1))
    area_b = max(1, (by2 - by1) * (bx2 - bx1))
    return inter / float(area_a + area_b - inter)


def _has_text_glyph_structure(roi_gray: np.ndarray, otsu_mask: np.ndarray) -> bool:
    """Returns True only if the ROI contains >=4 consistent character-sized strokes (excludes sky/stars/terrain)."""
    rh, rw = roi_gray.shape
    if rh < 10 or rw < 24:
        return False

    # Pick whichever binary polarity represents the smaller foreground (<45% area)
    fg_white = otsu_mask > 0
    fg_ratio = float(np.mean(fg_white))
    fg_bin = (fg_white if fg_ratio <= 0.5 else ~fg_white).astype(np.uint8)
    fg_area_ratio = float(np.mean(fg_bin > 0))
    if fg_area_ratio < 0.015 or fg_area_ratio > 0.48:
        return False

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(fg_bin, connectivity=8)
    glyph_heights: list[int] = []
    for lbl in range(1, num_labels):
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        # Exclude 1-2px stars/noise and massive solid blocks
        if ch >= 6 and cw >= 2 and area >= 8 and ch <= rh * 0.95 and cw <= rw * 0.45:
            glyph_heights.append(ch)

    if len(glyph_heights) < 4:
        return False

    med_h = float(np.median(glyph_heights))
    consistent = [gh for gh in glyph_heights if 0.45 * med_h <= gh <= 2.2 * med_h]
    return len(consistent) >= 4


def _is_compact_foreground_intrusion(
    x: int,
    y: int,
    bw: int,
    bh: int,
    w: int,
    h: int,
    edges: np.ndarray,
    gray: np.ndarray,
    allow_wide: bool = False,
) -> bool:
    """Distinguishes discrete foreground elements (logos/text/badges) from full-bleed background photos."""
    if bw < 14 or bh < 10:
        return False
    max_w_ratio = 0.96 if allow_wide else 0.70
    if bw > w * max_w_ratio or bh > h * 0.70:
        return False
    roi_edges = edges[y : y + bh, x : x + bw] > 0
    edge_density = float(np.mean(roi_edges))
    if edge_density < 0.018 or int(np.sum(roi_edges)) < 35:
        return False
    roi_gray = gray[y : y + bh, x : x + bw]
    if float(np.std(roi_gray)) < 16.0:
        return False
    return True


def run_cv_checks(
    image_bytes: bytes,
    brand: BrandProfile,
    platform_preset: PlatformPreset = "auto",
    frame_index: int = 0,
    timestamp_ms: int | None = None,
) -> list[AuditFinding]:
    """Runs deterministic OpenCV/Pillow geometry, graphic-color, and text-contrast checks."""
    resolved_preset = infer_platform_preset(image_bytes, platform_preset)
    pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = pil_img.size
    rgb = np.array(pil_img)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    findings: list[AuditFinding] = []
    next_id = 1

    # 1. Edge Safe-Zone Geometry Check (strictly compact foreground elements, never full-bleed photo)
    margin_pct = brand.safe_zone_margin_pct
    mx = max(4, int(w * (margin_pct / 100.0)))
    my = max(4, int(h * (margin_pct / 100.0)))

    edges = cv2.Canny(gray, 80, 180)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    dilated = cv2.dilate(edges, kernel, iterations=1)

    safe_mask = np.zeros_like(gray)
    safe_mask[:my, :] = 255
    safe_mask[h - my :, :] = 255
    safe_mask[:, :mx] = 255
    safe_mask[:, w - mx :] = 255

    edge_intrusion = cv2.bitwise_and(dilated, safe_mask)
    contours, _ = cv2.findContours(edge_intrusion, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    intrusion_boxes = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw * bh >= max(160, int(w * h * 0.0007)) and _is_compact_foreground_intrusion(
            x, y, bw, bh, w, h, edges, gray
        ):
            intrusion_boxes.append((bw * bh, x, y, x + bw, y + bh))
    intrusion_boxes.sort(reverse=True)

    if intrusion_boxes:
        _, x1, y1, x2, y2 = intrusion_boxes[0]
        findings.append(
            AuditFinding(
                id=next_id,
                severity="FIX",
                category="safe_zone",
                bbox_norm=_norm_box(x1, y1, x2, y2, w, h),
                timestamp_ms=timestamp_ms,
                frame_index=frame_index,
                title=f"Foreground element intrudes into {margin_pct:.0f}% safe zone",
                detail=(
                    f"Foreground graphic/text at ({x1},{y1})–({x2},{y2}) sits inside the "
                    f"{margin_pct:.1f}% canvas margin ({mx}px H / {my}px V), risking trim or UI clipping."
                ),
                suggested_fix=f"Shift this foreground element inward by at least {max(mx, my)}px so all edges clear the {margin_pct:.0f}% safe margin.",
                source="cv",
            )
        )
        next_id += 1
    else:
        findings.append(
            AuditFinding(
                id=next_id,
                severity="PASS",
                category="safe_zone",
                bbox_norm=[
                    int(margin_pct * 10),
                    int(margin_pct * 10),
                    int((100 - margin_pct) * 10),
                    int((100 - margin_pct) * 10),
                ],
                timestamp_ms=timestamp_ms,
                frame_index=frame_index,
                title=f"Edge safe zone ({margin_pct:.0f}%) respected",
                detail=f"All foreground graphics and copy stay inside the {margin_pct:.0f}% outer safe margin.",
                suggested_fix="No action required — margin clearance looks clean.",
                source="cv",
            )
        )
        next_id += 1

    # 2. Platform UI Safe-Zone Clash (Instagram Reels / YouTube Shorts / TikTok 9:16)
    if resolved_preset == "reels_shorts_9_16":
        ui_mask = np.zeros_like(gray)
        bot_y = int(h * 0.80)
        right_x = int(w * 0.86)
        ui_mask[bot_y:, :] = 255
        ui_mask[int(h * 0.45) :, right_x:] = 255
        ui_intrusion = cv2.bitwise_and(dilated, ui_mask)
        ui_cnts, _ = cv2.findContours(ui_intrusion, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ui_boxes = []
        for c in ui_cnts:
            ux, uy, ubw, ubh = cv2.boundingRect(c)
            if ubw * ubh >= max(250, int(w * h * 0.001)) and _is_compact_foreground_intrusion(
                ux, uy, ubw, ubh, w, h, edges, gray, allow_wide=True
            ):
                ui_boxes.append((ubw * ubh, ux, uy, ubw, ubh))
        ui_boxes.sort(reverse=True)
        if ui_boxes:
            _, ux, uy, ubw, ubh = ui_boxes[0]
            findings.append(
                AuditFinding(
                    id=next_id,
                    severity="FIX",
                    category="platform_ui",
                    bbox_norm=_norm_box(ux, uy, ux + ubw, uy + ubh, w, h),
                    timestamp_ms=timestamp_ms,
                    frame_index=frame_index,
                    title="Reels/Shorts UI overlay clash",
                    detail="Text or graphic element sits in the bottom 20% caption strip or right 14% action-button zone.",
                    suggested_fix="Move captions/logos above 80% height and left of 86% width to avoid Reels/Shorts UI occlusion.",
                    source="cv",
                )
            )
            next_id += 1

    # 3. Solid Graphic / UI Hex Palette Check (exempts continuous photographic skies, skin tones & textures)
    palette_hex = list(dict.fromkeys(brand.primary_hex_palette + brand.secondary_hex_palette))
    palette_rgb = [_hex_to_rgb(hx) for hx in palette_hex]
    if palette_rgb:
        small = cv2.resize(rgb, (160, max(90, int(160 * h / max(1, w)))), interpolation=cv2.INTER_AREA)
        sh, sw, _ = small.shape
        small_area = float(sh * sw)
        small_gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)

        grad_x = cv2.Sobel(small_gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(small_gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = cv2.magnitude(grad_x, grad_y)

        # Compute local 5x5 grayscale std to distinguish true solid vector/UI fills from smooth sky/photo gradients
        g_f = small_gray.astype(np.float32)
        mean_local = cv2.boxFilter(g_f, -1, (5, 5))
        sq_mean_local = cv2.boxFilter(g_f * g_f, -1, (5, 5))
        local_std = np.sqrt(np.maximum(0.0, sq_mean_local - mean_local * mean_local))

        # True graphic/UI regions are ultra-uniform; photographic backdrops have gradient/grain or span edges
        graphic_flat_mask = ((grad_mag < 8.0) & (local_std < 3.0)).astype(np.uint8) * 255
        num_cc, labels_cc, stats_cc, _ = cv2.connectedComponentsWithStats(graphic_flat_mask, connectivity=8)

        worst_offbrand = None
        best_match_dist = 9999.0
        best_match_hex = palette_hex[0]

        for lbl in range(1, num_cc):
            cx = int(stats_cc[lbl, cv2.CC_STAT_LEFT])
            cy = int(stats_cc[lbl, cv2.CC_STAT_TOP])
            cbw = int(stats_cc[lbl, cv2.CC_STAT_WIDTH])
            cbh = int(stats_cc[lbl, cv2.CC_STAT_HEIGHT])
            area = int(stats_cc[lbl, cv2.CC_STAT_AREA])
            share = area / small_area
            if share < 0.015:
                continue

            comp_mask = labels_cc == lbl
            med_rgb = tuple(int(v) for v in np.median(small[comp_mask], axis=0))
            nearest_idx = min(range(len(palette_rgb)), key=lambda i: _color_distance(med_rgb, palette_rgb[i]))
            dist = _color_distance(med_rgb, palette_rgb[nearest_idx])
            if dist < best_match_dist:
                best_match_dist = dist
                best_match_hex = palette_hex[nearest_idx]

            # Count how many canvas borders this region touches; photographic backdrops wrap >=3 borders or >42% area
            borders_touched = (
                int(cx <= 2)
                + int(cy <= 2)
                + int(cx + cbw >= sw - 2)
                + int(cy + cbh >= sh - 2)
            )
            is_bounded_graphic = (share <= 0.42) and (borders_touched <= 2)
            if is_bounded_graphic and dist > brand.color_tolerance_delta and worst_offbrand is None:
                worst_offbrand = (
                    _rgb_to_hex(med_rgb),
                    palette_hex[nearest_idx],
                    dist,
                    share,
                    _norm_box(cx, cy, cx + cbw, cy + cbh, sw, sh),
                )

        if worst_offbrand is not None:
            found_hex, target_hex, dist, share, bbox = worst_offbrand
            findings.append(
                AuditFinding(
                    id=next_id,
                    severity="FIX",
                    category="color",
                    bbox_norm=bbox,
                    timestamp_ms=timestamp_ms,
                    frame_index=frame_index,
                    title=f"Off-brand graphic fill {found_hex}",
                    detail=(
                        f"Solid graphic/UI region (~{share*100:.1f}% of canvas) uses {found_hex}, "
                        f"deviating from nearest approved swatch {target_hex} (delta={dist:.0f} > {brand.color_tolerance_delta:.0f})."
                    ),
                    suggested_fix=f"Replace graphic fill {found_hex} with approved brand swatch {target_hex}.",
                    source="cv",
                )
            )
            next_id += 1
        elif best_match_dist <= brand.color_tolerance_delta:
            findings.append(
                AuditFinding(
                    id=next_id,
                    severity="PASS",
                    category="color",
                    bbox_norm=[40, 40, 160, 260],
                    timestamp_ms=timestamp_ms,
                    frame_index=frame_index,
                    title=f"Brand color palette aligned ({best_match_hex})",
                    detail=f"Graphic surfaces closely match approved brand swatch {best_match_hex}.",
                    suggested_fix="Brand color fidelity verified.",
                    source="cv",
                )
            )
            next_id += 1

    # 4. WCAG Contrast Check (strictly gated on regions with actual text/glyph strokes)
    text_edges = cv2.Canny(gray, 22, 65)
    block_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    text_blobs = cv2.dilate(text_edges, block_kernel, iterations=1)
    t_cnts, _ = cv2.findContours(text_blobs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    low_contrast_candidate = None
    good_contrast_candidate = None

    for cnt in sorted(t_cnts, key=cv2.contourArea, reverse=True)[:24]:
        tx, ty, tbw, tbh = cv2.boundingRect(cnt)
        if tbw < 36 or tbh < 12 or tbw > w * 0.85 or tbh > h * 0.28:
            continue
        pad_i = 9 if tbh > 28 and tbw > 48 else 0
        roi = rgb[ty + pad_i : ty + tbh - pad_i, tx + pad_i : tx + tbw - pad_i]
        roi_edges = text_edges[ty + pad_i : ty + tbh - pad_i, tx + pad_i : tx + tbw - pad_i] > 0
        if np.sum(roi_edges) < 18:
            continue
        roi_gray = gray[ty + pad_i : ty + tbh - pad_i, tx + pad_i : tx + tbw - pad_i]
        if float(np.std(roi_gray)) < 2.0:
            continue
        _, otsu_mask = cv2.threshold(roi_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if not _has_text_glyph_structure(roi_gray, otsu_mask):
            continue
        lo_mask = otsu_mask == 0
        hi_mask = otsu_mask == 255
        if np.sum(lo_mask) < 10 or np.sum(hi_mask) < 10:
            continue
        c_dark = tuple(int(v) for v in np.median(roi[lo_mask], axis=0))
        c_light = tuple(int(v) for v in np.median(roi[hi_mask], axis=0))
        ratio = _wcag_contrast(c_dark, c_light)
        bbox = _norm_box(tx, ty, tx + tbw, ty + tbh, w, h)
        if ratio < brand.min_contrast_ratio and low_contrast_candidate is None:
            low_contrast_candidate = (ratio, c_dark, c_light, bbox)
        elif ratio >= brand.min_contrast_ratio and good_contrast_candidate is None:
            good_contrast_candidate = (ratio, bbox)

    if low_contrast_candidate is not None:
        ratio, c1, c2, bbox = low_contrast_candidate
        findings.append(
            AuditFinding(
                id=next_id,
                severity="FIX",
                category="contrast",
                bbox_norm=bbox,
                timestamp_ms=timestamp_ms,
                frame_index=frame_index,
                title=f"Low text contrast ratio ({ratio:.1f}:1)",
                detail=(
                    f"Detected text block contrast {_rgb_to_hex(c1)} vs {_rgb_to_hex(c2)} is {ratio:.2f}:1, "
                    f"below the brand minimum of {brand.min_contrast_ratio:.1f}:1."
                ),
                suggested_fix="Increase foreground/background luminance separation or add a dark/light scrim behind the text.",
                source="cv",
            )
        )
    elif good_contrast_candidate is not None:
        ratio, bbox = good_contrast_candidate
        findings.append(
            AuditFinding(
                id=next_id,
                severity="PASS",
                category="contrast",
                bbox_norm=bbox,
                timestamp_ms=timestamp_ms,
                frame_index=frame_index,
                title=f"Strong legibility & contrast ({ratio:.1f}:1)",
                detail=f"Sampled typography block achieves {ratio:.2f}:1 contrast (>= {brand.min_contrast_ratio:.1f}:1).",
                suggested_fix="Legibility passes WCAG standard.",
                source="cv",
            )
        )

    return findings


def extract_ocr_words_tesseract(image_bytes: bytes) -> tuple[str, list[tuple[str, list[int]]]]:
    """Extracts normalized OCR text and word bounding boxes [y1, x1, y2, x2] via tesseract CLI when installed."""
    if not shutil.which("tesseract"):
        return "", []
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            w, h = img.size
            rgb = img.convert("RGB")
            with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
                rgb.save(tmp.name, format="PNG")
                proc = subprocess.run(
                    ["tesseract", tmp.name, "stdout", "--psm", "11", "tsv"],
                    capture_output=True,
                    text=True,
                    timeout=8,
                )
        if proc.returncode != 0 or not proc.stdout:
            return "", []
        words: list[tuple[str, list[int]]] = []
        raw_tokens: list[str] = []
        for line in proc.stdout.splitlines()[1:]:
            cols = line.split("\t")
            if len(cols) < 12:
                continue
            txt = unicodedata.normalize("NFKC", cols[11]).strip()
            if not txt:
                continue
            try:
                conf = float(cols[10])
                left, top, bw, bh = int(cols[6]), int(cols[7]), int(cols[8]), int(cols[9])
            except ValueError:
                continue
            if conf < 20 or bw <= 0 or bh <= 0:
                continue
            bbox = _norm_box(left, top, left + bw, top + bh, max(1, w), max(1, h))
            words.append((txt, bbox))
            raw_tokens.append(txt)
        return " ".join(raw_tokens), words
    except Exception:
        return "", []


def _norm_alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", unicodedata.normalize("NFKC", text).lower()).strip()


def evaluate_mandatory_copy_rules(
    ocr_text: str,
    ocr_boxes: list[tuple[str, list[int]]],
    brand: BrandProfile,
    frame_index: int = 0,
    timestamp_ms: int | None = None,
) -> list[AuditFinding]:
    """Deterministic server-side checks for banned words & mandatory disclaimers (never fluctuates with AI phrasing)."""
    findings: list[AuditFinding] = []
    norm_full = unicodedata.normalize("NFKC", ocr_text or "").strip()
    norm_clean = _norm_alnum(norm_full)

    # 1. Forbidden terms (word-boundary normalized match — avoids substring false positives)
    for term in brand.forbidden_terms:
        clean_term = unicodedata.normalize("NFKC", term).strip()
        if not clean_term:
            continue
        pattern = re.compile(rf"(?<!\w){re.escape(clean_term)}(?!\w)", re.IGNORECASE)
        if norm_full and pattern.search(norm_full):
            hit_box = [280, 120, 480, 880]
            for word, wbox in ocr_boxes:
                if pattern.search(word):
                    hit_box = wbox
                    break
            findings.append(
                AuditFinding(
                    id=1,
                    severity="FIX",
                    category="copy",
                    bbox_norm=hit_box,
                    timestamp_ms=timestamp_ms,
                    frame_index=frame_index,
                    title=f"Forbidden term detected: '{clean_term}'",
                    detail=f"OCR detected prohibited term '{clean_term}' in creative copy.",
                    suggested_fix=f"Remove '{clean_term}' and replace with approved brand phrasing.",
                    source="cv",
                    rule_id="RULE-COPY-FORBIDDEN",
                    status="FAIL",
                    hard_block=True,
                    observed=clean_term,
                    expected="Must not appear",
                    confidence=0.98,
                    technique="ocr_rule",
                )
            )

    # 2. Mandatory disclaimers
    for disc in brand.required_disclaimers:
        clean_disc = disc.strip()
        if not clean_disc:
            continue
        disc_tokens = [t for t in _norm_alnum(clean_disc).split() if len(t) > 2]
        if not norm_clean:
            findings.append(
                AuditFinding(
                    id=1,
                    severity="WARN",
                    category="copy",
                    bbox_norm=[850, 80, 960, 920],
                    timestamp_ms=timestamp_ms,
                    frame_index=frame_index,
                    title="Verify mandatory disclaimer presence",
                    detail=f"OCR text could not be deterministically extracted to verify '{clean_disc}'.",
                    suggested_fix=f"Confirm '{clean_disc}' is clearly legible in the footer.",
                    source="cv",
                    rule_id="RULE-COPY-DISCLAIMER",
                    status="UNVERIFIED",
                    hard_block=False,
                    observed="OCR unavailable",
                    expected=clean_disc,
                    confidence=0.5,
                    technique="ocr_rule",
                )
            )
            continue

        matched_tokens = sum(1 for t in disc_tokens if re.search(rf"\b{re.escape(t)}\b", norm_clean))
        ratio_ok = (matched_tokens / float(max(1, len(disc_tokens)))) >= 0.70
        if not ratio_ok:
            findings.append(
                AuditFinding(
                    id=1,
                    severity="FIX",
                    category="copy",
                    bbox_norm=[850, 80, 960, 920],
                    timestamp_ms=timestamp_ms,
                    frame_index=frame_index,
                    title="Missing mandatory disclaimer",
                    detail=f"Required legal/brand disclaimer '{clean_disc}' was not found in extracted copy.",
                    suggested_fix=f"Add legible footer text: '{clean_disc}'.",
                    source="cv",
                    rule_id="RULE-COPY-DISCLAIMER",
                    status="FAIL",
                    hard_block=True,
                    observed="Not detected in OCR",
                    expected=clean_disc,
                    confidence=0.95,
                    technique="ocr_rule",
                )
            )
        else:
            findings.append(
                AuditFinding(
                    id=1,
                    severity="PASS",
                    category="copy",
                    bbox_norm=[850, 80, 960, 920],
                    timestamp_ms=timestamp_ms,
                    frame_index=frame_index,
                    title="Mandatory disclaimer verified",
                    detail=f"Detected required disclaimer '{clean_disc}' in creative copy.",
                    suggested_fix="No action required.",
                    source="cv",
                    rule_id="RULE-COPY-DISCLAIMER",
                    status="PASS",
                    hard_block=False,
                    observed=clean_disc,
                    expected=clean_disc,
                    confidence=0.96,
                    technique="ocr_rule",
                )
            )

    return findings


def merge_and_renumber_findings(
    cv_findings: list[AuditFinding],
    ai_findings: list[AuditFinding],
) -> list[AuditFinding]:
    """Deduplicates overlapping CV and Gemini findings, reconciles contradictions, and renumbers 1..N."""
    merged: list[AuditFinding] = []
    for cf in cv_findings:
        if not cf.rule_id:
            cf.rule_id = f"CV-{cf.category.upper()}"
        cf.status = "PASS" if cf.severity == "PASS" else ("WARN" if cf.severity == "WARN" and cf.status != "UNVERIFIED" else cf.status)
        if cf.severity == "FIX":
            cf.status = "FAIL"
            if cf.category in ("safe_zone", "platform_ui", "logo", "copy"):
                cf.hard_block = True
        if cf.technique == "hybrid":
            cf.technique = "deterministic_cv"
        merged.append(cf)
    related_groups = {
        "color": {"color", "photography"},
        "contrast": {"contrast", "copy", "typography"},
        "safe_zone": {"safe_zone", "platform_ui", "logo"},
        "platform_ui": {"safe_zone", "platform_ui", "logo"},
        "logo": {"safe_zone", "platform_ui", "logo"},
    }

    for af in ai_findings:
        if not af.rule_id:
            af.rule_id = f"AI-{af.category.upper()}"
        af.status = "FAIL" if af.severity == "FIX" else ("WARN" if af.severity == "WARN" else "PASS")
        if af.severity == "FIX" and af.category in ("safe_zone", "platform_ui", "copy", "logo"):
            af.hard_block = True

        matched_existing: AuditFinding | None = None
        for existing in merged:
            if existing.frame_index != af.frame_index:
                continue
            iou = _box_iou(existing.bbox_norm, af.bbox_norm)
            same_or_related = (
                existing.category == af.category
                or af.category in related_groups.get(existing.category, set())
            )
            if (existing.severity == af.severity and same_or_related and iou > 0.30) or (
                existing.severity == af.severity and iou > 0.55
            ):
                matched_existing = existing
                break

        if matched_existing is not None:
            if matched_existing.source == "cv" and af.source == "gemini":
                matched_existing.source = "cv+gemini"
                matched_existing.technique = "hybrid"
                if af.detail and af.detail not in matched_existing.detail:
                    matched_existing.detail = f"{matched_existing.detail} ({af.title}: {af.detail})"[:450]
            continue
        merged.append(af)

    # Reconcile contradictions: never emit a PASS on the same region & related category as a FIX
    def _center_inside(inner: list[int], outer: list[int]) -> bool:
        cy = (inner[0] + inner[2]) / 2.0
        cx = (inner[1] + inner[3]) / 2.0
        return outer[0] <= cy <= outer[2] and outer[1] <= cx <= outer[3]

    fix_items = [f for f in merged if f.severity == "FIX"]
    reconciled: list[AuditFinding] = []
    for item in merged:
        if item.severity == "PASS":
            contradicted = False
            for fx in fix_items:
                if fx.frame_index != item.frame_index:
                    continue
                rel = item.category == fx.category or item.category in related_groups.get(fx.category, set())
                if rel and (
                    _box_iou(item.bbox_norm, fx.bbox_norm) >= 0.18
                    or _center_inside(item.bbox_norm, fx.bbox_norm)
                    or _center_inside(fx.bbox_norm, item.bbox_norm)
                ):
                    contradicted = True
                    break
            if contradicted:
                continue
        reconciled.append(item)

    severity_rank = {"FIX": 0, "WARN": 1, "PASS": 2}
    reconciled.sort(key=lambda f: (severity_rank.get(f.severity, 9), f.frame_index, f.id))
    for idx, item in enumerate(reconciled, start=1):
        item.id = idx
    return reconciled


def _draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    color: tuple[int, int, int, int],
    width: int = 4,
    dash: int = 14,
    gap: int = 8,
) -> None:
    x1, y1, x2, y2 = box
    for x in range(x1, x2, dash + gap):
        xe = min(x + dash, x2)
        draw.line([(x, y1), (xe, y1)], fill=color, width=width)
        draw.line([(x, y2), (xe, y2)], fill=color, width=width)
    for y in range(y1, y2, dash + gap):
        ye = min(y + dash, y2)
        draw.line([(x1, y), (x1, ye)], fill=color, width=width)
        draw.line([(x2, y), (x2, ye)], fill=color, width=width)


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _concise_pill_label(item: AuditFinding) -> str:
    """Formats a crisp short label for an on-image Apple-style floating callout pill."""
    title = item.title.strip()
    replacements = (
        ("Foreground element intrudes into ", "Safe zone breach "),
        ("Element intrudes into ", "Safe zone breach "),
        (" safe zone", ""),
        ("Edge safe zone (", "Safe zone ok ("),
        (") respected", ")"),
        ("Off-brand graphic fill ", "Off-brand fill "),
        ("Off-brand fill color ", "Off-brand color "),
        ("Low text contrast ratio ", "Low contrast "),
        ("Low contrast ratio ", "Low contrast "),
        ("Strong legibility & contrast ", "Contrast ok "),
        ("Brand color palette aligned ", "Palette ok "),
        ("Reels/Shorts UI overlay clash", "Reels UI clash"),
        ("Verify mandatory disclaimer presence", "Check disclaimer"),
        ("Hero visual framing verified", "Hero framing ok"),
    )
    for src, dst in replacements:
        title = title.replace(src, dst)
    if len(title) > 26:
        title = title[:24].rstrip() + "…"
    prefix = f"✓ {item.id}" if item.severity == "PASS" else f"{item.id}"
    return f"{prefix} • {title}"


def _rects_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 4) -> bool:
    return not (
        a[2] + pad <= b[0]
        or b[2] + pad <= a[0]
        or a[3] + pad <= b[1]
        or b[3] + pad <= a[1]
    )


def _place_callout_pill(
    px1: int,
    py1: int,
    px2: int,
    py2: int,
    pill_w: int,
    pill_h: int,
    img_w: int,
    img_h: int,
    placed: list[tuple[int, int, int, int]],
) -> tuple[int, int, int, int]:
    """Finds a non-overlapping, edge-clamped position for a floating callout pill."""
    margin = 6
    max_x = max(margin, img_w - pill_w - margin)
    max_y = max(margin, img_h - pill_h - margin)
    gap = 6

    candidate_anchors = [
        (px1, py1 - pill_h - gap),
        (px1, py2 + gap),
        (px2 - pill_w, py1 - pill_h - gap),
        (px2 - pill_w, py2 + gap),
        (px1 + 8, py1 + 8),
        (px1 + 8, py2 - pill_h - 8),
    ]

    candidates: list[tuple[int, int]] = list(candidate_anchors)
    for step in range(1, 7):
        offset = step * (pill_h + 6)
        candidates.append((px1, py1 - pill_h - gap - offset))
        candidates.append((px1, py2 + gap + offset))
        candidates.append((px1 + offset, py1 + 8))

    for raw_x, raw_y in candidates:
        cx1 = max(margin, min(max_x, raw_x))
        cy1 = max(margin, min(max_y, raw_y))
        rect = (cx1, cy1, cx1 + pill_w, cy1 + pill_h)
        if not any(_rects_overlap(rect, prev) for prev in placed):
            placed.append(rect)
            return rect

    cx1 = max(margin, min(max_x, px1))
    cy1 = max(margin, min(max_y, py1 + 6))
    rect = (cx1, cy1, cx1 + pill_w, cy1 + pill_h)
    placed.append(rect)
    return rect


def render_proof_image(
    image_bytes: bytes,
    findings: list[AuditFinding],
    brand: BrandProfile,
    platform_preset: PlatformPreset = "generic",
    timecode: str | None = None,
) -> bytes:
    """Draws numbered dashed red/amber FIX/WARN boxes, green PASS callouts, and Apple-style floating callout pills."""
    resolved_preset = infer_platform_preset(image_bytes, platform_preset)
    base = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    w, h = base.size

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ov_draw = ImageDraw.Draw(overlay)

    mx = int(w * (brand.safe_zone_margin_pct / 100.0))
    my = int(h * (brand.safe_zone_margin_pct / 100.0))
    _draw_dashed_rect(
        ov_draw,
        (mx, my, max(mx + 1, w - mx), max(my + 1, h - my)),
        color=(56, 189, 248, 120),
        width=max(1, min(3, w // 400)),
        dash=10,
        gap=10,
    )

    if resolved_preset == "reels_shorts_9_16":
        bot_y = int(h * 0.80)
        right_x = int(w * 0.86)
        ov_draw.rectangle([(0, bot_y), (w, h)], fill=(139, 92, 246, 28))
        ov_draw.rectangle([(right_x, int(h * 0.45)), (w, bot_y)], fill=(139, 92, 246, 28))

    palette = {
        "FIX": ((225, 29, 72, 255), (225, 29, 72, 28), (159, 18, 57, 238)),
        "WARN": ((217, 119, 6, 255), (217, 119, 6, 24), (146, 64, 14, 238)),
        "PASS": ((5, 150, 105, 255), (5, 150, 105, 18), (6, 95, 70, 235)),
    }

    line_w = max(3, min(5, w // 240))
    font_size = max(13, min(19, w // 48))
    badge_font = _load_font(font_size)
    stamp_font = _load_font(max(12, font_size - 1))

    ordered_boxes = sorted(findings, key=lambda f: {"PASS": 0, "WARN": 1, "FIX": 2}[f.severity])
    box_coords: dict[int, tuple[int, int, int, int]] = {}
    for item in ordered_boxes:
        y1, x1, y2, x2 = item.bbox_norm
        px1 = max(2, min(w - 4, int(x1 / 1000.0 * w)))
        py1 = max(2, min(h - 4, int(y1 / 1000.0 * h)))
        px2 = max(px1 + 12, min(w - 2, int(x2 / 1000.0 * w)))
        py2 = max(py1 + 12, min(h - 2, int(y2 / 1000.0 * h)))
        box_coords[item.id] = (px1, py1, px2, py2)

        stroke, fill, _ = palette[item.severity]
        ov_draw.rectangle([(px1, py1), (px2, py2)], fill=fill)
        if item.severity == "PASS":
            ov_draw.rectangle([(px1, py1), (px2, py2)], outline=stroke, width=max(2, line_w - 1))
        else:
            _draw_dashed_rect(ov_draw, (px1, py1, px2, py2), color=stroke, width=line_w)

    placed_pills: list[tuple[int, int, int, int]] = []
    ordered_pills = sorted(findings, key=lambda f: ({"FIX": 0, "WARN": 1, "PASS": 2}[f.severity], f.id))
    for item in ordered_pills:
        px1, py1, px2, py2 = box_coords[item.id]
        stroke, _, pill_bg = palette[item.severity]
        label = _concise_pill_label(item)
        tb = ov_draw.textbbox((0, 0), label, font=badge_font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad_x, pad_y = 12, 6
        pill_w = min(w - 12, tw + pad_x * 2)
        pill_h = th + pad_y * 2

        bx1, by1, bx2, by2 = _place_callout_pill(
            px1, py1, px2, py2, pill_w, pill_h, w, h, placed_pills
        )
        ov_draw.rounded_rectangle(
            [(bx1 + 1, by1 + 2), (bx2 + 1, by2 + 2)],
            radius=pill_h // 2,
            fill=(2, 6, 23, 120),
        )
        ov_draw.rounded_rectangle(
            [(bx1, by1), (bx2, by2)],
            radius=pill_h // 2,
            fill=pill_bg,
            outline=(255, 255, 255, 170),
            width=1,
        )
        ov_draw.rounded_rectangle(
            [(bx1, by1), (bx2, by2)],
            radius=pill_h // 2,
            outline=stroke,
            width=2,
        )
        ov_draw.text((bx1 + pad_x, by1 + pad_y - 1), label, font=badge_font, fill=(255, 255, 255, 255))

    composited = Image.alpha_composite(base, overlay).convert("RGB")

    fix_c = sum(1 for f in findings if f.severity == "FIX")
    warn_c = sum(1 for f in findings if f.severity == "WARN")
    pass_c = sum(1 for f in findings if f.severity == "PASS")
    bar_h = 34
    canvas = Image.new("RGB", (w, h + bar_h), (15, 23, 42))
    canvas.paste(composited, (0, 0))
    bar_draw = ImageDraw.Draw(canvas)
    tc_part = f" • TC {timecode}" if timecode else ""
    stamp = f"QUNO PROOF • {brand.name}{tc_part}  |  FIX: {fix_c}  WARN: {warn_c}  PASS: {pass_c}"
    bar_draw.text((12, h + 8), stamp, font=stamp_font, fill=(241, 245, 249))

    out = io.BytesIO()
    canvas.save(out, format="PNG", optimize=True)
    return out.getvalue()


def stamp_rough_fix_banner(image_bytes: bytes, brand_name: str) -> bytes:
    """Appends a clear advisory footer bar confirming original artwork remains untouched."""
    base = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = base.size
    font = _load_font(max(12, min(17, w // 50)))
    bar_h = 34
    canvas = Image.new("RGB", (w, h + bar_h), (6, 78, 59))
    canvas.paste(base, (0, 0))
    draw = ImageDraw.Draw(canvas)
    stamp = f"QUNO ROUGH FIX IDEA • {brand_name}  |  ADVISORY PREVIEW — ORIGINAL SOURCE UNTOUCHED"
    draw.text((12, h + 8), stamp, font=font, fill=(236, 253, 245))
    out = io.BytesIO()
    canvas.save(out, format="PNG", optimize=True)
    return out.getvalue()


def synthesize_rough_fix_image(
    image_bytes: bytes,
    findings: list[AuditFinding],
    brand: BrandProfile,
    platform_preset: PlatformPreset = "generic",
) -> tuple[bytes, list[str]]:
    """Generates a deterministic visual rough-fix advisory preview from detected findings."""
    resolved_preset = infer_platform_preset(image_bytes, platform_preset)
    base = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    w, h = base.size
    arr = np.array(base)

    changes: list[str] = []
    primary_rgb = _hex_to_rgb(brand.primary_hex_palette[0]) if brand.primary_hex_palette else (26, 35, 126)
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ov_draw = ImageDraw.Draw(overlay)
    font = _load_font(max(13, min(18, w // 46)))
    small_font = _load_font(max(11, min(14, w // 62)))

    mx = int(w * (brand.safe_zone_margin_pct / 100.0))
    my = int(h * (brand.safe_zone_margin_pct / 100.0))
    _draw_dashed_rect(
        ov_draw,
        (mx, my, max(mx + 1, w - mx), max(my + 1, h - my)),
        color=(16, 185, 129, 175),
        width=max(2, min(3, w // 360)),
        dash=10,
        gap=8,
    )

    actionable = [f for f in findings if f.severity in ("FIX", "WARN")]
    needs_disclaimer = False

    for item in actionable:
        y1, x1, y2, x2 = item.bbox_norm
        px1 = max(0, min(w - 2, int(x1 / 1000.0 * w)))
        py1 = max(0, min(h - 2, int(y1 / 1000.0 * h)))
        px2 = max(px1 + 8, min(w, int(x2 / 1000.0 * w)))
        py2 = max(py1 + 8, min(h, int(y2 / 1000.0 * h)))
        cat = item.category.lower()

        if cat == "color":
            region = arr[py1:py2, px1:px2, :3].astype(np.float32)
            if region.size > 0:
                target = np.array(primary_rgb, dtype=np.float32)
                blended = np.clip(region * 0.35 + target * 0.65, 0, 255).astype(np.uint8)
                arr[py1:py2, px1:px2, :3] = blended
                changes.append(f"Recolored off-brand graphic fill toward {brand.primary_hex_palette[0]}")

        elif cat == "contrast":
            ov_draw.rounded_rectangle(
                [(max(0, px1 - 8), max(0, py1 - 6)), (min(w, px2 + 8), min(h, py2 + 6))],
                radius=10,
                fill=(primary_rgb[0], primary_rgb[1], primary_rgb[2], 175),
            )
            ov_draw.text(
                (px1 + 6, max(4, py1 + 2)),
                "HIGH-CONTRAST SCRIM APPLIED",
                font=small_font,
                fill=(255, 255, 255, 235),
            )
            changes.append("Added dark brand scrim behind low-contrast typography")

        elif cat in ("safe_zone", "platform_ui", "logo", "occlusion"):
            # Show clean nudge guide inside the safe border
            cx = (px1 + px2) // 2
            cy = (py1 + py2) // 2
            tx = max(mx + 24, min(w - mx - 24, cx))
            ty = max(my + 24, min(int(h * 0.76) if resolved_preset == "reels_shorts_9_16" else h - my - 24, cy))
            ov_draw.rounded_rectangle(
                [(px1, py1), (px2, py2)],
                radius=8,
                outline=(16, 185, 129, 230),
                fill=(16, 185, 129, 32),
                width=2,
            )
            ov_draw.line([(cx, cy), (tx, ty)], fill=(16, 185, 129, 240), width=3)
            ov_draw.ellipse([(tx - 6, ty - 6), (tx + 6, ty + 6)], fill=(16, 185, 129, 255))
            changes.append(f"Marked safe-zone reposition target for #{item.id} ({item.title})")

        elif cat == "copy" and ("disclaimer" in item.title.lower() or "disclaimer" in item.detail.lower()):
            needs_disclaimer = True

    if needs_disclaimer and brand.required_disclaimers:
        disc_text = brand.required_disclaimers[0][:90]
        bottom_y = int(h * 0.76) if resolved_preset == "reels_shorts_9_16" else h - my - 34
        top_y = max(my + 10, bottom_y - 30)
        ov_draw.rounded_rectangle(
            [(mx + 12, top_y), (w - mx - 12, top_y + 30)],
            radius=8,
            fill=(15, 23, 42, 210),
            outline=(16, 185, 129, 200),
            width=1,
        )
        ov_draw.text((mx + 22, top_y + 7), disc_text, font=small_font, fill=(248, 250, 252, 255))
        changes.append(f"Inserted readable disclaimer bar: '{disc_text}'")

    if not changes:
        changes.append("Verified safe margins and balanced layout framing (no major visual alterations needed)")

    fixed_base = Image.fromarray(arr, mode="RGBA")
    composited = Image.alpha_composite(fixed_base, overlay).convert("RGB")
    buf = io.BytesIO()
    composited.save(buf, format="PNG")
    stamped = stamp_rough_fix_banner(buf.getvalue(), brand.name)
    return stamped, list(dict.fromkeys(changes))


def extract_video_keyframes(
    video_bytes: bytes,
    max_seconds: float = 65.0,
    max_frames: int = 10,
) -> list[ExtractedFrame]:
    """Extracts representative keyframes (1fps + scene deltas) from a short MP4/MOV/WebM video."""
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
        tmp.write(video_bytes)
        tmp.flush()

        cap = cv2.VideoCapture(tmp.name)
        if not cap.isOpened():
            raise ValueError("Could not decode video file. Ensure it is a valid MP4/MOV/WebM.")

        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
            if fps <= 0 or fps > 240:
                fps = 24.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            duration_s = total_frames / fps if total_frames > 0 else 0.0
            if duration_s > max_seconds:
                raise ValueError(
                    f"Video duration {duration_s:.1f}s exceeds the {max_seconds:.0f}s MVP limit."
                )

            sample_step = max(1, int(round(fps * 1.0)))
            candidates: list[tuple[int, int, np.ndarray, float]] = []
            prev_small: np.ndarray | None = None
            frame_idx = 0

            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % sample_step == 0:
                    ts_ms = int(round((frame_idx / fps) * 1000.0))
                    small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (96, 54))
                    delta = 100.0 if prev_small is None else float(np.mean(cv2.absdiff(small, prev_small)))
                    prev_small = small
                    candidates.append((frame_idx, ts_ms, frame.copy(), delta))
                frame_idx += 1
        finally:
            cap.release()

    if not candidates:
        raise ValueError("Video contained zero readable frames.")

    if len(candidates) > max_frames:
        must_keep = {0, len(candidates) - 1}
        ranked = sorted(
            [i for i in range(1, len(candidates) - 1)],
            key=lambda i: candidates[i][3],
            reverse=True,
        )
        for i in ranked[: max(0, max_frames - len(must_keep))]:
            must_keep.add(i)
        selected = [candidates[i] for i in sorted(must_keep)]
    else:
        selected = candidates

    extracted: list[ExtractedFrame] = []
    for out_idx, (_, ts_ms, bgr_frame, _) in enumerate(selected):
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        pil_frame = Image.fromarray(rgb_frame)
        pil_frame.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        pil_frame.save(buf, format="PNG")
        extracted.append(
            ExtractedFrame(
                frame_index=out_idx,
                timestamp_ms=ts_ms,
                timecode=format_timecode(ts_ms),
                png_bytes=buf.getvalue(),
            )
        )
    return extracted


def check_official_logo(
    image_bytes: bytes,
    logo_bytes: bytes,
    frame_index: int = 0,
    timestamp_ms: int | None = None,
) -> AuditFinding | None:
    """Deterministic OpenCV multi-scale & aspect-distortion verification against the uploaded official brand logo."""
    try:
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        pil_logo = Image.open(io.BytesIO(logo_bytes)).convert("RGBA")
    except Exception:
        return None

    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    ih, iw = img_bgr.shape[:2]
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    img_edges = cv2.dilate(cv2.Canny(img_gray, 60, 160), np.ones((3, 3), np.uint8))

    alpha = np.array(pil_logo)[:, :, 3]
    ys, xs = np.where(alpha > 20)
    if len(xs) > 10 and len(ys) > 10:
        pil_logo = pil_logo.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))

    lw0, lh0 = pil_logo.size
    if lw0 < 12 or lh0 < 12 or iw < 80 or ih < 80:
        return None

    logo_rgb = Image.new("RGB", pil_logo.size, (255, 255, 255))
    logo_rgb.paste(pil_logo, mask=pil_logo.split()[3])
    logo_gray = cv2.cvtColor(np.array(logo_rgb), cv2.COLOR_RGB2GRAY)

    def _score_template(tw: int, th: int) -> tuple[float, tuple[int, int, int, int]]:
        t_g = cv2.resize(logo_gray, (tw, th), interpolation=cv2.INTER_AREA)
        t_e = cv2.dilate(cv2.Canny(t_g, 60, 160), np.ones((3, 3), np.uint8))
        if np.count_nonzero(t_e) < 12:
            return -1.0, (0, 0, 10, 10)
        g_res = cv2.matchTemplate(img_gray, t_g, cv2.TM_CCOEFF_NORMED)
        e_res = cv2.matchTemplate(img_edges, t_e, cv2.TM_CCOEFF_NORMED)
        comb = 0.55 * g_res + 0.45 * e_res
        _, mv, _, ml = cv2.minMaxLoc(comb)
        return float(mv), (ml[0], ml[1], ml[0] + tw, ml[1] + th)

    best_normal = (-1.0, (0, 0, 10, 10))
    best_distorted = (-1.0, (0, 0, 10, 10))

    for scale_frac in (0.10, 0.14, 0.17, 0.20, 0.24, 0.28, 0.34):
        tw = max(18, int(iw * scale_frac))
        th = max(12, int(tw * (lh0 / float(lw0))))
        if tw >= iw - 4 or th >= ih - 4:
            continue
        nv, nbox = _score_template(tw, th)
        if nv > best_normal[0]:
            best_normal = (nv, nbox)

        for stretch in (0.72, 1.38):
            stw = max(16, int(tw * stretch))
            if stw >= iw - 4:
                continue
            dv, dbox = _score_template(stw, th)
            if dv > best_distorted[0]:
                best_distorted = (dv, dbox)

    norm_score, (nx1, ny1, nx2, ny2) = best_normal
    dist_score, (dx1, dy1, dx2, dy2) = best_distorted

    if dist_score >= 0.55 and dist_score > norm_score + 0.06:
        return AuditFinding(
            id=1,
            severity="FIX",
            category="logo",
            bbox_norm=_norm_box(dx1, dy1, dx2, dy2, iw, ih),
            timestamp_ms=timestamp_ms,
            frame_index=frame_index,
            title="Official logo aspect ratio distorted",
            detail=f"Detected logo proportions appear stretched/squashed compared to locked official brand logo (match {dist_score:.2f} vs {norm_score:.2f}).",
            suggested_fix="Replace with the unmodified official brand logo at 1:1 original proportions.",
            source="cv",
        )

    if norm_score >= 0.38:
        return AuditFinding(
            id=1,
            severity="PASS",
            category="logo",
            bbox_norm=_norm_box(nx1, ny1, nx2, ny2, iw, ih),
            timestamp_ms=timestamp_ms,
            frame_index=frame_index,
            title="Official brand logo verified",
            detail=f"Proportionally accurate official brand mark detected (similarity {norm_score:.2f}).",
            suggested_fix="Official logo lockup matches brand asset.",
            source="cv",
        )

    return AuditFinding(
        id=1,
        severity="WARN",
        category="logo",
        bbox_norm=[30, 30, 160, 260],
        timestamp_ms=timestamp_ms,
        frame_index=frame_index,
        title="Official brand logo not clearly matched",
        detail="Could not match the uploaded transparent official logo asset at standard proportions.",
        suggested_fix="Confirm the current official brand logo file is placed cleanly without heavy occlusion or recoloring.",
        source="cv",
    )


def build_pdf_proof_pack(
    report: AuditReport,
    frame_images: list[tuple[str, bytes]],
) -> bytes:
    """Renders a clean multi-page Client-Ready PDF Proof Pack (Summary Page + Annotated Proof Frames)."""
    pw, ph = 1240, 1754  # A4 @ ~150dpi
    pages: list[Image.Image] = []

    p1 = Image.new("RGB", (pw, ph), (248, 250, 252))
    draw = ImageDraw.Draw(p1)
    h_font = _load_font(34)
    sub_font = _load_font(20)
    body_font = _load_font(17)
    small_font = _load_font(14)

    # Dark header band
    draw.rectangle([(0, 0), (pw, 150)], fill=(15, 23, 42))
    draw.text((48, 34), f"QUNO CREATIVE PROOF PACK — {report.brand_name}", font=h_font, fill=(255, 255, 255))
    draw.text(
        (48, 86),
        f"Audit ID: {report.audit_id}  |  Verdict: {report.summary.approval_status}  |  Score: {report.summary.score_pct}%",
        font=sub_font,
        fill=(147, 197, 253),
    )

    y = 180
    plats = ", ".join(report.summary.compatible_platforms or [report.summary.resolved_preset])
    draw.text((48, y), f"Detected Format: {report.summary.width_px}x{report.summary.height_px}px ({report.summary.aspect_ratio_label})", font=sub_font, fill=(30, 41, 59))
    y += 32
    draw.text((48, y), f"Matching Platforms: {plats[:95]}", font=body_font, fill=(71, 85, 105))
    y += 34

    if report.director_signoff:
        so = report.director_signoff
        draw.rounded_rectangle([(48, y), (pw - 48, y + 66)], radius=12, fill=(236, 253, 245), outline=(16, 185, 129), width=2)
        draw.text((66, y + 12), f"DIRECTOR SIGN-OFF: {so.decision} by {so.reviewer_name}", font=sub_font, fill=(6, 95, 70))
        draw.text((66, y + 38), f"Note: {so.note or 'None'} ({so.signed_at[:19]})", font=small_font, fill=(6, 95, 70))
        y += 84

    if report.revision_diff:
        rd = report.revision_diff
        draw.rounded_rectangle([(48, y), (pw - 48, y + 66)], radius=12, fill=(239, 246, 255), outline=(59, 130, 246), width=2)
        draw.text(
            (66, y + 12),
            f"REVISION DIFF vs {rd.parent_audit_id}: Score {rd.score_delta:+d}%  |  Resolved: {len(rd.resolved_issues)}  |  Still Open: {len(rd.remaining_issues)}",
            font=body_font,
            fill=(30, 64, 175),
        )
        y += 82

    draw.text((48, y), "FINDINGS & RECOMMENDED FIXES", font=sub_font, fill=(15, 23, 42))
    y += 36

    for item in report.findings[:18]:
        if y > ph - 140:
            pages.append(p1)
            p1 = Image.new("RGB", (pw, ph), (248, 250, 252))
            draw = ImageDraw.Draw(p1)
            y = 60
        pill_col = (225, 29, 72) if item.severity == "FIX" else ((217, 119, 6) if item.severity == "WARN" else (5, 150, 105))
        draw.rounded_rectangle([(48, y), (pw - 48, y + 76)], radius=10, fill=(255, 255, 255), outline=(226, 232, 240), width=1)
        draw.rectangle([(48, y), (56, y + 76)], fill=pill_col)
        draw.text((70, y + 10), f"#{item.id} [{item.severity}] {item.title[:72]}", font=body_font, fill=(15, 23, 42))
        draw.text((70, y + 40), f"Fix: {item.suggested_fix[:98]}", font=small_font, fill=(71, 85, 105))
        y += 88

    pages.append(p1)

    for label, img_bytes in frame_images:
        try:
            im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        except Exception:
            continue
        page = Image.new("RGB", (pw, ph), (15, 23, 42))
        pdraw = ImageDraw.Draw(page)
        pdraw.text((48, 36), f"{report.brand_name} — {label}", font=h_font, fill=(248, 250, 252))
        im.thumbnail((pw - 96, ph - 160), Image.Resampling.LANCZOS)
        ix = (pw - im.width) // 2
        iy = 110 + ((ph - 150 - im.height) // 2)
        page.paste(im, (ix, iy))
        pages.append(page)

    out = io.BytesIO()
    pages[0].save(out, format="PDF", save_all=True, append_images=pages[1:], resolution=144.0)
    return out.getvalue()
