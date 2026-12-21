# SPDX-License-Identifier: GPL-3.0-or-later
"""Multi-tile panorama planning and linear raw RGB+IR 2D registration/feathering."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


DEFAULT_TARGET_OVERLAP_RATIO = 0.175
DEFAULT_MIN_OVERLAP_RATIO = 0.15
DEFAULT_MAX_PANORAMA_MM = 100.0
MF_2TILE_TARGET_OVERLAP_RATIO = 0.32
MF_3TILE_TARGET_OVERLAP_RATIO = 0.28
MF_MIN_OVERLAP_RATIO = 0.22
LS9000_SINGLE_PASS_MAX_MM = 83.67
LS9000_TILE1_MAX_MM = 74.0
LS9000_REST_TILE_MAX_MM = 63.0
LS9000_MIN_OVERLAP_MM = 12.0


def choose_panorama_overlap_ratios(
    h_mm: float,
    max_tile_h_mm: float,
) -> tuple[float, float]:
    """Select (target_overlap_ratio, min_overlap_ratio) preserving 35mm defaults and optimizing LS-9000 612/617."""
    if float(max_tile_h_mm) < 55.0:
        return DEFAULT_TARGET_OVERLAP_RATIO, DEFAULT_MIN_OVERLAP_RATIO
    n_tiles = estimate_panorama_tile_count(
        h_mm,
        max_single_pass_mm=max_tile_h_mm,
        min_overlap_ratio=MF_MIN_OVERLAP_RATIO,
    )
    if n_tiles <= 2:
        return MF_2TILE_TARGET_OVERLAP_RATIO, MF_MIN_OVERLAP_RATIO
    return MF_3TILE_TARGET_OVERLAP_RATIO, MF_MIN_OVERLAP_RATIO


@dataclass
class PanoramaTilePlan:
    """Planned single hardware scan tile along the strip feed axis."""

    index: int
    req_y_mm: float
    req_h_mm: float
    expected_overlap_prev_mm: float = 0.0


@dataclass
class SeamStitchStats:
    """Diagnostics for one adjacent tile seam registration and blend."""

    seam_index: int
    expected_overlap_px: int
    actual_overlap_px: int
    dy_px: int
    dx_px: int
    ncc_score: float
    blend_rows: int
    fallback: bool


def estimate_panorama_tile_count(
    length_mm: float,
    max_single_pass_mm: float = 37.84,
    min_overlap_ratio: float = DEFAULT_MIN_OVERLAP_RATIO,
) -> int:
    """Return the minimum number of overlapping tiles needed to cover length_mm."""
    length = float(length_mm)
    limit = max(1.0, float(max_single_pass_mm))
    if length <= limit + 1e-6:
        return 1

    min_ov = max(0.0, min(0.45, float(min_overlap_ratio)))
    n = 2
    while n < 16:
        max_cover = limit * (n - (n - 1) * min_ov)
        if length <= max_cover + 1e-6:
            return n
        n += 1
    return n


def plan_panorama_tiles_mm(
    y_mm: float,
    h_mm: float,
    max_tile_h_mm: float,
    target_overlap_ratio: float = DEFAULT_TARGET_OVERLAP_RATIO,
    min_overlap_ratio: float = DEFAULT_MIN_OVERLAP_RATIO,
) -> list[PanoramaTilePlan]:
    """Split [y_mm, y_mm + h_mm] into overlapping tiles each <= max_tile_h_mm."""
    start_y = max(0.0, float(y_mm))
    total_h = max(1.0, float(h_mm))
    limit = max(4.0, float(max_tile_h_mm))

    n_tiles = estimate_panorama_tile_count(
        total_h,
        max_single_pass_mm=limit,
        min_overlap_ratio=min_overlap_ratio,
    )
    if n_tiles <= 1:
        return [
            PanoramaTilePlan(
                index=0,
                req_y_mm=start_y,
                req_h_mm=min(total_h, limit),
                expected_overlap_prev_mm=0.0,
            )
        ]

    target_ov = max(0.0, min(0.45, float(target_overlap_ratio)))
    raw_tile_mm = total_h / (n_tiles - (n_tiles - 1) * target_ov)
    tile_mm = min(limit, max(4.0, raw_tile_mm))
    # Guarantee that even with rounding, n_tiles can span total_h without gaps
    min_needed_tile = total_h / float(n_tiles)
    if tile_mm < min_needed_tile:
        tile_mm = min(limit, min_needed_tile)

    span_starts = max(0.0, total_h - tile_mm)
    plans: list[PanoramaTilePlan] = []
    for i in range(n_tiles):
        tile_y = start_y + (span_starts * float(i) / float(n_tiles - 1))
        if i == 0:
            ov_prev = 0.0
        else:
            prev = plans[-1]
            ov_prev = max(0.0, (prev.req_y_mm + prev.req_h_mm) - tile_y)
        plans.append(
            PanoramaTilePlan(
                index=i,
                req_y_mm=tile_y,
                req_h_mm=tile_mm,
                expected_overlap_prev_mm=ov_prev,
            )
        )
    return plans


def plan_ls9000_panorama_tiles_mm(
    y_mm: float,
    h_mm: float,
    *,
    single_pass_max_mm: float = LS9000_SINGLE_PASS_MAX_MM,
    tile1_max_mm: float = LS9000_TILE1_MAX_MM,
    rest_max_mm: float = LS9000_REST_TILE_MAX_MM,
    min_overlap_mm: float = LS9000_MIN_OVERLAP_MM,
    hw_start_mm: Optional[float] = None,
) -> list[PanoramaTilePlan]:
    """Plan LS-9000 ED single/multi-tile medium-format scan with equal seam overlaps.

    - Any frame <= `single_pass_max_mm` (83.67 mm = 13,176 MUD, covering 6x4.5..6x9 83.5 mm)
      is planned as 1 single-pass tile.
    - Multi-tile panoramas cap Tile 1 <= 74.0 mm (when starting inside Zone 0 `hw_start_mm <= 35.0 mm`,
      else 63.0 mm) and Tile 2..N <= 63.0 mm to prevent LS-9000 Zone 1/2 optical vignetting,
      yielding 2 tiles for 6x12 (114 mm) and exactly 3 equal-overlap tiles for 6x17 (168..176 mm).
    """
    start_y = max(0.0, float(y_mm))
    total_h = max(1.0, float(h_mm))
    single_cap = max(10.0, float(single_pass_max_mm))
    if total_h <= single_cap + 1e-6:
        return [PanoramaTilePlan(index=0, req_y_mm=start_y, req_h_mm=total_h, expected_overlap_prev_mm=0.0)]

    t1_cap = float(tile1_max_mm) if (hw_start_mm is None or float(hw_start_mm) <= 35.0) else float(rest_max_mm)
    rest_cap = max(16.0, float(rest_max_mm))
    min_ov = max(4.0, min(rest_cap * 0.4, float(min_overlap_mm)))
    max_step = max(10.0, rest_cap - min_ov)

    rem_after_t1 = max(0.0, total_h - t1_cap)
    n_rest = max(1, int(math.ceil((rem_after_t1 - 1e-6) / max_step)))
    t1_h = t1_cap
    rest_h = rest_cap
    ov_mm = (t1_h + n_rest * rest_h - total_h) / float(n_rest)
    if ov_mm > 20.0:
        excess = (ov_mm - 20.0) * float(n_rest)
        shrink = excess / float(n_rest + 1)
        t1_h = max(48.0, t1_h - shrink)
        rest_h = max(48.0, rest_h - shrink)
        ov_mm = max(0.0, (t1_h + n_rest * rest_h - total_h) / float(n_rest))

    plans: list[PanoramaTilePlan] = [
        PanoramaTilePlan(index=0, req_y_mm=start_y, req_h_mm=t1_h, expected_overlap_prev_mm=0.0)
    ]
    cur_end = start_y + t1_h
    for ri in range(n_rest):
        ty = cur_end - ov_mm
        plans.append(
            PanoramaTilePlan(
                index=ri + 1,
                req_y_mm=ty,
                req_h_mm=rest_h,
                expected_overlap_prev_mm=ov_mm,
            )
        )
        cur_end = ty + rest_h
    return plans


def estimate_ls9000_panorama_tile_count(
    length_mm: float,
    single_pass_max_mm: float = LS9000_SINGLE_PASS_MAX_MM,
    *,
    y_mm: float = 0.0,
    hw_start_mm: Optional[float] = None,
) -> int:
    """Return the exact LS-9000 tile count matching `plan_ls9000_panorama_tiles_mm`."""
    return len(
        plan_ls9000_panorama_tiles_mm(
            y_mm=y_mm,
            h_mm=length_mm,
            single_pass_max_mm=single_pass_max_mm,
            hw_start_mm=hw_start_mm,
        )
    )


def shift_ccd_axis(arr: np.ndarray, dx: int) -> np.ndarray:
    """Shift array along CCD width axis (axis=1) by dx pixels with edge-replicate padding."""
    dx_i = int(dx)
    if dx_i == 0:
        return arr
    pad_w = abs(dx_i)
    width = arr.shape[1]
    if arr.ndim == 3:
        padded = np.pad(arr, ((0, 0), (pad_w, pad_w), (0, 0)), mode="edge")
    else:
        padded = np.pad(arr, ((0, 0), (pad_w, pad_w)), mode="edge")
    start = pad_w - dx_i
    return np.ascontiguousarray(padded[:, start : start + width])


def detect_frozen_scanlines(
    rgb: np.ndarray,
    min_run_rows: int = 32,
    row_delta_thr: float = 0.005,
    ccd_std_thr: float = 0.02,
) -> tuple[bool, int, int]:
    """Detect consecutive frozen scanlines (stuck carriage streaking) in central 70% CCD width."""
    if rgb is None or rgb.ndim < 2 or rgb.shape[0] < int(min_run_rows) + 1 or rgb.shape[1] < 4:
        return False, 0, 0
    w = rgb.shape[1]
    x0 = max(0, int(round(w * 0.15)))
    x1 = min(w, int(round(w * 0.85)))
    if (x1 - x0) < 4:
        x0, x1 = 0, w
    center = _to_luma_01(rgb[:, x0:x1])
    row_deltas = np.mean(np.abs(np.diff(center, axis=0)), axis=1)
    frozen_mask = row_deltas < float(row_delta_thr)
    if not np.any(frozen_mask):
        return False, 0, 0

    padded = np.concatenate([[False], frozen_mask, [False]])
    edges = np.diff(padded.astype(np.int8))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]
    best_start = 0
    best_len = 0
    for s, e in zip(starts, ends):
        run_len = int(e - s)
        if run_len < int(min_run_rows):
            continue
        band = center[int(s) : int(e) + 1, :]
        ccd_std = float(np.std(np.mean(band, axis=0)))
        if ccd_std > float(ccd_std_thr) and run_len > best_len:
            best_len = run_len
            best_start = int(s)

    if best_len >= int(min_run_rows):
        return True, best_start, best_len
    return False, 0, 0


def _to_luma_01(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8/uint16 RGB (H, W, 3) or 2D slice to float32 luma in [0, 1]."""
    arr = rgb.astype(np.float32)
    if rgb.dtype == np.uint16:
        arr = arr / 65535.0
    elif rgb.dtype == np.uint8:
        arr = arr / 255.0
    elif float(np.max(arr)) > 1.5:
        arr = arr / 255.0
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(np.float32)
    return arr[..., 0].astype(np.float32) if arr.ndim == 3 else arr.astype(np.float32)


def _compute_ncc_map(hay: np.ndarray, tpl: np.ndarray) -> np.ndarray:
    """Compute normalized cross-correlation map of shape (ny, nx) as float32."""
    if cv2 is not None:
        return cv2.matchTemplate(hay.astype(np.float32), tpl.astype(np.float32), cv2.TM_CCOEFF_NORMED)

    th, tw = tpl.shape[:2]
    ny = hay.shape[0] - th + 1
    nx = hay.shape[1] - tw + 1
    if ny <= 0 or nx <= 0:
        return np.zeros((1, 1), dtype=np.float32)
    tpl_zm = tpl - float(np.mean(tpl))
    tpl_norm = float(np.sqrt(np.sum(tpl_zm * tpl_zm)))
    if tpl_norm <= 1e-8:
        return np.zeros((ny, nx), dtype=np.float32)

    out = np.zeros((ny, nx), dtype=np.float32)
    for cy in range(ny):
        for cx in range(nx):
            patch = hay[cy : cy + th, cx : cx + tw]
            p_zm = patch - float(np.mean(patch))
            denom = float(np.sqrt(np.sum(p_zm * p_zm))) * tpl_norm
            out[cy, cx] = float(np.sum(p_zm * tpl_zm) / denom) if denom > 1e-8 else 0.0
    return out


def _match_template_ncc(hay: np.ndarray, tpl: np.ndarray) -> tuple[int, int, float]:
    """Run normalized cross-correlation template matching returning (rx, ry, max_val)."""
    ncc_map = _compute_ncc_map(hay, tpl)
    if cv2 is not None:
        _, max_val, _, max_loc = cv2.minMaxLoc(ncc_map)
        return int(max_loc[0]), int(max_loc[1]), float(max_val)
    ry, rx = np.unravel_index(int(np.argmax(ncc_map)), ncc_map.shape)
    return int(rx), int(ry), float(ncc_map[ry, rx])


def _is_ncc_peak_distinct_y(
    ncc_map: np.ndarray,
    rx: int,
    ry: int,
    best_val: float,
    excl_y: int,
) -> bool:
    """Reject 1D horizontal-ridge ambiguities (e.g. flat horizon/sea) along the feed axis."""
    ny = ncc_map.shape[0]
    if ny < 5:
        return True
    col_x = max(0, min(ncc_map.shape[1] - 1, int(rx)))
    y_profile = ncc_map[:, col_x]
    prominence_med = float(best_val) - float(np.median(y_profile))
    if prominence_med < 0.006:
        return False
    prominence_q75 = float(best_val) - float(np.percentile(y_profile, 75))
    if prominence_q75 < 0.004:
        return False
    if prominence_med < 0.05:
        radius = max(3, min(ny // 3, int(excl_y)))
        far_mask = np.abs(np.arange(ny) - int(ry)) > radius
        if np.any(far_mask):
            far_max = float(np.max(ncc_map[far_mask, :]))
            if (float(best_val) - far_max) < 0.002:
                return False
    return True


def _resize_area_f32(gray: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    if cv2 is not None:
        return cv2.resize(gray, (target_w, target_h), interpolation=cv2.INTER_AREA).astype(np.float32)
    ys = np.linspace(0, max(0, gray.shape[0] - 1), target_h).round().astype(np.intp)
    xs = np.linspace(0, max(0, gray.shape[1] - 1), target_w).round().astype(np.intp)
    return gray[np.ix_(ys, xs)].astype(np.float32)


def _coerce_dtype(arr: np.ndarray, target_dtype: np.dtype) -> np.ndarray:
    """Coerce uint8/uint16 array to target_dtype with proper full-scale conversion."""
    if arr.dtype == target_dtype:
        return arr
    if target_dtype == np.uint16 and arr.dtype == np.uint8:
        return (arr.astype(np.uint16) * 257).astype(np.uint16)
    if target_dtype == np.uint8 and arr.dtype == np.uint16:
        return (arr >> 8).astype(np.uint8)
    return arr.astype(target_dtype)


def _blend_seam_band(
    prev_arr: np.ndarray,
    next_aligned: np.ndarray,
    seam_start: int,
    blend_h: int,
    pre_h: int,
    ramp_h: int,
    alpha: Optional[np.ndarray],
) -> np.ndarray:
    """Concatenate prev_arr and next_aligned with a centered linear feathering band."""
    if blend_h < 2 or ramp_h < 2 or alpha is None:
        return np.concatenate([prev_arr[:seam_start], next_aligned[blend_h:]], axis=0)

    mid_start = seam_start + pre_h
    mid_end = mid_start + ramp_h
    next_mid_start = pre_h
    next_mid_end = pre_h + ramp_h

    alpha_view = alpha[:, None, None] if prev_arr.ndim == 3 else alpha[:, None]
    max_val = 65535.0 if prev_arr.dtype == np.uint16 else 255.0
    blended = (
        np.rint(
            prev_arr[mid_start:mid_end].astype(np.float32) * (1.0 - alpha_view)
            + next_aligned[next_mid_start:next_mid_end].astype(np.float32) * alpha_view
        )
        .clip(0.0, max_val)
        .astype(prev_arr.dtype)
    )
    parts = [prev_arr[:mid_start], blended, next_aligned[next_mid_end:]]
    return np.concatenate(parts, axis=0)


def register_and_blend_seam(
    prev_rgb: np.ndarray,
    next_rgb: np.ndarray,
    prev_ir: Optional[np.ndarray],
    next_ir: Optional[np.ndarray],
    expected_overlap_px: int,
    dpi: int,
    center_mask_ratio: float = 0.75,
    min_ncc: float = 0.35,
    min_std: float = 0.002,
    seam_index: int = 0,
) -> tuple[np.ndarray, Optional[np.ndarray], SeamStitchStats]:
    """
    Register adjacent panorama tiles using the central 70-80% film area
    (excluding SA-21 guide rails and 35mm perforations) and apply centered linear
    alpha blending (feathering) simultaneously to both RGB and IR arrays.
    """
    if prev_rgb.shape[1:] != next_rgb.shape[1:]:
        raise ValueError(f"타일 폭/채널 불일치: prev={prev_rgb.shape}, next={next_rgb.shape}")

    next_rgb = _coerce_dtype(next_rgb, prev_rgb.dtype)
    hp, w = prev_rgb.shape[:2]
    hn = next_rgb.shape[0]
    max_ov = max(0, min(hp - 1, hn - 1))
    exp_ov = min(max_ov, max(0, int(round(expected_overlap_px))))

    px_per_mm = max(1.0, float(dpi) / 25.4)
    col_margin = int(round(w * (1.0 - float(center_mask_ratio)) * 0.5))
    max_dx = max(2, min(int(round(w * 0.03)), int(round(0.6 * px_per_mm))))

    x0 = max(max_dx, col_margin)
    x1 = min(w - max_dx, w - col_margin)
    if (x1 - x0) < 8:
        max_dx = min(max_dx, max(1, w // 8))
        x0 = max(max_dx, min(col_margin, w // 4))
        x1 = min(w - max_dx, max(x0 + 4, w - min(col_margin, w // 4)))

    # Top-anchored compact template so both smaller and larger overlaps remain detectable
    tpl_top = max(0, min(int(round(0.3 * px_per_mm)), int(round(exp_ov * 0.08))))
    max_tpl_h = max(0, hn - tpl_top)
    tpl_h = min(max_tpl_h, max(8, int(round(min(2.2 * px_per_mm, max(8.0, exp_ov * 0.40))))))
    expected_match_row = hp - exp_ov + tpl_top
    search_margin_y = max(12, int(round(max(5.5 * px_per_mm, exp_ov * 0.70))))

    sy0 = max(0, expected_match_row - search_margin_y)
    sy1 = min(hp, expected_match_row + tpl_h + search_margin_y)

    seam_start = max(0, hp - exp_ov)
    best_dx = 0
    best_ncc = 0.0
    fallback = True

    if (
        (sy1 - sy0) >= tpl_h
        and (x1 - x0) >= 8
        and (x1 + max_dx) <= w
        and (x0 - max_dx) >= 0
        and tpl_h >= 4
    ):
        hay_luma = _to_luma_01(prev_rgb[sy0:sy1, x0 - max_dx : x1 + max_dx])
        tpl_luma = _to_luma_01(next_rgb[tpl_top : tpl_top + tpl_h, x0:x1])

        tpl_std = float(np.std(tpl_luma))
        hay_std = float(np.std(hay_luma))
        tpl_y_std = float(np.std(tpl_luma - np.mean(tpl_luma, axis=0, keepdims=True)))
        hay_y_std = float(np.std(hay_luma - np.mean(hay_luma, axis=0, keepdims=True)))
        tpl_row_delta = (
            float(np.mean(np.abs(np.diff(tpl_luma, axis=0))))
            if tpl_luma.shape[0] >= 2
            else 0.0
        )
        tpl_not_frozen = not (tpl_row_delta < 0.005 and tpl_std > 0.02 and tpl_y_std < 0.05 * tpl_std)
        if (
            tpl_std >= min_std
            and hay_std >= min_std
            and tpl_y_std >= max(float(min_std), 0.05 * tpl_std)
            and hay_y_std >= min_std
            and tpl_not_frozen
        ):
            peak_valid = True
            ds = max(1, int(round(float(w) / 600.0)))
            if ds > 1 and (tpl_luma.shape[0] // ds) >= 8 and (tpl_luma.shape[1] // ds) >= 8:
                hay_ds_h = (hay_luma.shape[0] // ds) * ds
                hay_ds_w = (hay_luma.shape[1] // ds) * ds
                tpl_ds_h = (tpl_luma.shape[0] // ds) * ds
                tpl_ds_w = (tpl_luma.shape[1] // ds) * ds
                hay_ds = _resize_area_f32(hay_luma[:hay_ds_h, :hay_ds_w], hay_ds_h // ds, hay_ds_w // ds)
                tpl_ds = _resize_area_f32(tpl_luma[:tpl_ds_h, :tpl_ds_w], tpl_ds_h // ds, tpl_ds_w // ds)
                ncc_map_ds = _compute_ncc_map(hay_ds, tpl_ds)
                if cv2 is not None:
                    _, ncc_ds_val, _, max_loc_ds = cv2.minMaxLoc(ncc_map_ds)
                    rx_ds, ry_ds, ncc_ds = int(max_loc_ds[0]), int(max_loc_ds[1]), float(ncc_ds_val)
                else:
                    ry_i, rx_i = np.unravel_index(int(np.argmax(ncc_map_ds)), ncc_map_ds.shape)
                    rx_ds, ry_ds, ncc_ds = int(rx_i), int(ry_i), float(ncc_map_ds[ry_i, rx_i])

                excl_y_ds = max(3, int(round(1.5 * px_per_mm / float(ds))))
                stage1_distinct = _is_ncc_peak_distinct_y(ncc_map_ds, rx_ds, ry_ds, ncc_ds, excl_y_ds)
                if not stage1_distinct or ncc_ds < min_ncc:
                    peak_valid = False
                    best_ncc = ncc_ds
                else:
                    # Stage 2: refine at full 1:1 resolution around coarse peak
                    coarse_ry = int(ry_ds) * ds
                    coarse_rx = int(rx_ds) * ds
                    if tpl_h <= 512:
                        fine_off_y = 0
                        fine_tpl_h = tpl_h
                    else:
                        fine_tpl_h = 384
                        # Pick the 384-row band with highest vertical gradient energy
                        grad_y = np.abs(np.diff(tpl_luma, axis=0)).mean(axis=1)
                        csum = np.concatenate([[0.0], np.cumsum(grad_y, dtype=np.float64)])
                        energies = csum[fine_tpl_h:] - csum[:-fine_tpl_h]
                        fine_off_y = int(np.argmax(energies)) if energies.size > 0 else max(0, (tpl_h - fine_tpl_h) // 2)
                    tpl_fine = tpl_luma[fine_off_y : fine_off_y + fine_tpl_h, :]

                    pad_ref = ds + 4
                    fy0 = max(0, coarse_ry + fine_off_y - pad_ref)
                    fy1 = min(hay_luma.shape[0], coarse_ry + fine_off_y + fine_tpl_h + pad_ref)
                    fx0 = max(0, coarse_rx - pad_ref)
                    fx1 = min(hay_luma.shape[1], coarse_rx + tpl_fine.shape[1] + pad_ref)

                    if (fy1 - fy0) >= fine_tpl_h and (fx1 - fx0) >= tpl_fine.shape[1]:
                        hay_fine = hay_luma[fy0:fy1, fx0:fx1]
                        if ds >= 3 and cv2 is not None:
                            hay_fine_in = cv2.GaussianBlur(hay_fine, (3, 3), 0.8)
                            tpl_fine_in = cv2.GaussianBlur(tpl_fine, (3, 3), 0.8)
                        else:
                            hay_fine_in = hay_fine
                            tpl_fine_in = tpl_fine
                        rx_f, ry_f, ncc_f = _match_template_ncc(hay_fine_in, tpl_fine_in)
                        fine_min_ncc = min(float(min_ncc), 0.25)
                        if ncc_f >= fine_min_ncc:
                            best_ry = fy0 + ry_f - fine_off_y
                            best_rx = fx0 + rx_f
                            best_ncc = max(ncc_f, ncc_ds)
                        else:
                            best_ry = coarse_ry
                            best_rx = coarse_rx
                            best_ncc = ncc_ds
                    else:
                        best_ry = coarse_ry
                        best_rx = coarse_rx
                        best_ncc = ncc_ds
            else:
                ncc_map = _compute_ncc_map(hay_luma, tpl_luma)
                if cv2 is not None:
                    _, best_ncc_val, _, max_loc = cv2.minMaxLoc(ncc_map)
                    best_rx, best_ry, best_ncc = int(max_loc[0]), int(max_loc[1]), float(best_ncc_val)
                else:
                    ry_i, rx_i = np.unravel_index(int(np.argmax(ncc_map)), ncc_map.shape)
                    best_rx, best_ry, best_ncc = int(rx_i), int(ry_i), float(ncc_map[ry_i, rx_i])
                excl_y = max(3, int(round(1.5 * px_per_mm)))
                peak_valid = _is_ncc_peak_distinct_y(ncc_map, best_rx, best_ry, best_ncc, excl_y)

            if peak_valid and best_ncc >= min_ncc:
                matched_h, matched_w = tpl_luma.shape[:2]
                if (
                    0 <= int(best_ry)
                    and (int(best_ry) + matched_h) <= hay_luma.shape[0]
                    and 0 <= int(best_rx)
                    and (int(best_rx) + matched_w) <= hay_luma.shape[1]
                ):
                    hay_matched = hay_luma[int(best_ry) : int(best_ry) + matched_h, int(best_rx) : int(best_rx) + matched_w]
                    hm_std = float(np.std(hay_matched))
                    hm_y_std = float(np.std(hay_matched - np.mean(hay_matched, axis=0, keepdims=True)))
                    hm_row_delta = (
                        float(np.mean(np.abs(np.diff(hay_matched, axis=0))))
                        if matched_h >= 2
                        else 0.0
                    )
                    if hm_y_std < max(float(min_std), 0.05 * hm_std) or (hm_row_delta < 0.005 and hm_std > 0.02 and hm_y_std < 0.05 * hm_std):
                        peak_valid = False
                        fallback = True
            if peak_valid and best_ncc >= min_ncc:
                raw_seam_start = (sy0 + int(best_ry)) - tpl_top
                min_seam_start = max(0, hp - hn + 1)
                if min_seam_start <= raw_seam_start <= hp:
                    seam_start = raw_seam_start
                    best_dx = max(-max_dx, min(max_dx, int(best_rx) - max_dx))
                    fallback = False

    actual_ov = max(0, hp - seam_start)
    blend_h = min(actual_ov, hn)
    next_rgb_aligned = shift_ccd_axis(next_rgb, best_dx)

    if blend_h >= 2:
        ramp_mm = 3.0 if exp_ov > int(round(10.0 * px_per_mm)) else 1.5
        ramp_h = min(blend_h, max(32, int(round(ramp_mm * px_per_mm))))
        if ramp_h >= blend_h:
            ramp_h = blend_h
            pre_h = 0
        else:
            pre_h = (blend_h - ramp_h) // 2
        alpha = np.linspace(0.0, 1.0, ramp_h + 2, dtype=np.float32)[1:-1]
    else:
        ramp_h = 0
        pre_h = 0
        alpha = None

    out_rgb = _blend_seam_band(prev_rgb, next_rgb_aligned, seam_start, blend_h, pre_h, ramp_h, alpha)

    out_ir: Optional[np.ndarray] = None
    if prev_ir is not None and next_ir is not None:
        next_ir = _coerce_dtype(next_ir, prev_ir.dtype)
        next_ir_aligned = shift_ccd_axis(next_ir, best_dx)
        out_ir = _blend_seam_band(prev_ir, next_ir_aligned, seam_start, blend_h, pre_h, ramp_h, alpha)

    stats = SeamStitchStats(
        seam_index=int(seam_index),
        expected_overlap_px=int(exp_ov),
        actual_overlap_px=int(actual_ov),
        dy_px=int(actual_ov - exp_ov),
        dx_px=int(best_dx),
        ncc_score=round(float(best_ncc), 4),
        blend_rows=int(ramp_h),
        fallback=bool(fallback),
    )
    return (
        np.ascontiguousarray(out_rgb),
        np.ascontiguousarray(out_ir) if out_ir is not None else None,
        stats,
    )


def stitch_panorama_tiles(
    tiles_rgb: list[np.ndarray],
    tiles_ir: Optional[list[Optional[np.ndarray]]],
    expected_overlaps_px: list[int],
    dpi: int,
    center_mask_ratio: float = 0.75,
) -> tuple[np.ndarray, Optional[np.ndarray], list[SeamStitchStats]]:
    """Sequentially register and feather-blend a list of linear raw RGB (+ optional IR) tiles."""
    if not tiles_rgb:
        raise ValueError("병합할 파노라마 타일이 없습니다.")
    if len(tiles_rgb) == 1:
        ir0 = tiles_ir[0] if tiles_ir else None
        return np.ascontiguousarray(tiles_rgb[0]), (np.ascontiguousarray(ir0) if ir0 is not None else None), []

    acc_rgb = tiles_rgb[0]
    acc_ir = tiles_ir[0] if (tiles_ir is not None and len(tiles_ir) > 0) else None
    seam_stats: list[SeamStitchStats] = []

    for i in range(1, len(tiles_rgb)):
        exp_ov = expected_overlaps_px[i - 1] if (i - 1) < len(expected_overlaps_px) else max(16, tiles_rgb[i].shape[0] // 6)
        next_ir = tiles_ir[i] if (tiles_ir is not None and i < len(tiles_ir)) else None
        acc_rgb, acc_ir, stats = register_and_blend_seam(
            prev_rgb=acc_rgb,
            next_rgb=tiles_rgb[i],
            prev_ir=acc_ir,
            next_ir=next_ir,
            expected_overlap_px=exp_ov,
            dpi=dpi,
            center_mask_ratio=center_mask_ratio,
            seam_index=i - 1,
        )
        seam_stats.append(stats)

    return acc_rgb, acc_ir, seam_stats
