# SPDX-License-Identifier: GPL-3.0-or-later
"""High-level Coolscan (V ED [LS-50] / 5000 ED [LS-5000] / 4000 ED [LS-4000] / 9000 ED [LS-9000]) SCSI command controller."""
from __future__ import annotations

import math
import os
import re

from dataclasses import asdict, dataclass, field
import struct
import sys
import threading
import time
from typing import Callable, Optional

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from .hdr_exposure import (
    DualExposureConfig,
    DualExposureDiagnostics,
    compute_high_pass_exposures,
    merge_dual_exposure,
)
from .ls5000_twoline import (
    ScanTruncationInfo,
    compute_two_line_wire_geometry,
    parse_truncation_cooperation_record,
    trim_two_line_buffers,
    unpack_read28_two_line_pairs_into_16,
    use_ls5000_two_line,
)
from .ls9000_threeline import (
    LS9000_THREE_LINE_BAND_MUD,
    balance_ls9000_three_line_gains,
    compute_three_line_wire_geometry,
    ls9000_three_line_gap,
    trim_three_line_buffers,
    unpack_read28_ls9000_three_line_steps_into_16,
    use_ls9000_three_line,
)
from .panorama import (
    DEFAULT_MAX_PANORAMA_MM,
    SeamStitchStats,
    choose_panorama_overlap_ratios,
    detect_frozen_scanlines,
    plan_ls9000_panorama_tiles_mm,
    plan_panorama_tiles_mm,
    shift_ccd_axis,
    stitch_panorama_tiles,
)
from .processing import compute_raw_ir_stats
from .sense_codes import SenseInfo, decode_sense
from .transport import (
    DeviceSummary,
    ScannerTransport,
    TransportError,
    create_transport,
)

ADAPTER_MAP = {
    "6Strip": ("SA-21", "SA-21 (35mm 필름 스트립 자동 급지 어댑터, 2~6컷)"),
    "36Strip": ("SA-30", "SA-30 (35mm 롤 필름 어댑터, 최대 40컷)"),
    "Mount": ("MA-21", "MA-21 (35mm 슬라이드 마운트 어댑터)"),
    "Strip": ("FH-3", "FH-3 (슬라이드 어댑터용 35mm 스트립 홀더)"),
    "Feeder": ("SF-210", "SF-210 (슬라이드 자동 급지기)"),
    "240": ("IA-20(S)", "IA-20(S) (APS 필름 어댑터)"),
    "FH-3": ("FH-3", "FH-3 (35mm 스트립 필름 홀더)"),
    "FH-G1": ("FH-G1", "FH-G1 (메디컬 슬라이드 홀더)"),
    "FH-A1": ("FH-A1", "FH-A1 (특수 홀더)"),
    "SL-1": ("SL-1", "SL-1 (LS-9000 내장 전동 필름 홀더 트레이)"),
}


def _decode_ls9000_holder(page_code: Optional[int], raw_text: str) -> tuple[str, str]:
    """Map LS-9000 holder VPD (0x10..0x1F) string and page code to canonical Nikon holder model."""
    text = (raw_text or "").strip()
    lower = text.lower()
    if page_code == 0x10 or not lower or lower in ("unknown", "none"):
        return "NONE", "장착된 필름 홀더 없음 (SL-1 트레이 비어 있음)"
    if "fh-869gr" in lower or ("brownie" in lower and "rot" in lower):
        return "FH-869GR", "FH-869GR (120/220 중형 회전 유리 필름 홀더)"
    if "fh-869g" in lower or ("brownie" in lower and ("with g" in lower or "glass" in lower)):
        return "FH-869G", "FH-869G (120/220 중형 유리 필름 스트립 홀더)"
    if "fh-869m" in lower or ("brownie" in lower and ("mount" in lower or "slide" in lower)):
        return "FH-869M", "FH-869M (120/220 중형 슬라이드 마운트 홀더)"
    if "fh-869s" in lower or "brownie" in lower or "120" in lower:
        return "FH-869S", "FH-869S (120/220 중형 필름 스트립 홀더)"
    if "fh-835m" in lower or ("35mm" in lower and ("mount" in lower or "slide" in lower)):
        return "FH-835M", "FH-835M (35mm 슬라이드 마운트 홀더, 최대 5컷)"
    if "fh-835s" in lower or "35mm" in lower:
        return "FH-835S", "FH-835S (35mm 필름 스트립 홀더, 최대 12컷)"
    if "fh-8g1" in lower or "medical" in lower:
        return "FH-8G1", "FH-8G1 (메디컬 슬라이드 홀더)"
    if "fh-816" in lower or "16mm" in lower:
        return "FH-816", "FH-816 (16mm 필름 홀더)"
    pg_tag = f" (VPD 0x{page_code:02X})" if page_code is not None else ""
    return text, f"LS-9000 홀더 '{text}'{pg_tag}"

_VED_OVERVIEW_DPI = 97
_VED_OVERVIEW_LENGTH_MUD = 47672
_VED_OVERVIEW_WINDOW_HEIGHT_MUD = 1294
_VED_OVERVIEW_WIDTH_PX = 170
_VED_OVERVIEW_LINE_BYTES = 1024
_VED_OVERVIEW_LINE_TRAILER_BYTES = 4


def _decode_ved_overview_data(raw: bytes, line_count: int, max_bits: int = 14) -> np.ndarray:
    """Decode LS-50/LS-5000 1024-byte padded overview lines (6B header + 3x96 channel-planar RGB16 + padding)."""
    if line_count <= 0 or len(raw) != line_count * _VED_OVERVIEW_LINE_BYTES:
        raise ValueError(
            f"VED overview data length mismatch: {len(raw)} bytes for {line_count} lines"
        )

    valid_w = 96
    pixel_bytes = valid_w * 3 * 2  # 576 bytes
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(line_count, _VED_OVERVIEW_LINE_BYTES)
    # 앞 6바이트(00 3c 00 4f 00 55)를 건너뛰고 576바이트 추출
    valid = blocks[:, 6 : 6 + pixel_bytes].copy()

    rgb16 = np.frombuffer(valid.tobytes(), dtype=">u2").reshape(
        line_count, 3, valid_w
    ).transpose(0, 2, 1)
    # CCD 끝단 SA-21 가이드 레일 차광부(2px) 제외 후 상하 반전
    rgb16 = rgb16[:, -3::-1, :]
    full_scale = float((1 << max(8, min(16, int(max_bits)))) - 1)
    return np.ascontiguousarray(
        np.clip((rgb16.astype(np.float32) / full_scale) * 255.0, 0.0, 255.0)
        .astype(np.uint8)
    )


def _rgb_to_luma_01(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB uint8/uint16 image (H, W, 3) or grayscale (H, W) to float32 luma in [0, 1]."""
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


def _resize_gray_area(gray: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Downsample/resample float32 grayscale image to (target_h, target_w)."""
    if cv2 is not None:
        return cv2.resize(gray, (target_w, target_h), interpolation=cv2.INTER_AREA).astype(np.float32)
    ys = np.linspace(0, max(0, gray.shape[0] - 1), target_h).round().astype(np.intp)
    xs = np.linspace(0, max(0, gray.shape[1] - 1), target_w).round().astype(np.intp)
    return gray[np.ix_(ys, xs)].astype(np.float32)


def estimate_y_offset_from_probe(
    overview_rgb: np.ndarray,
    overview_h_mm: float,
    probe_rgb: np.ndarray,
    probe_h_mm: float,
    probe_hw_y_mm: float,
    probe_req_y_mm: float,
    y_scale: float = 1.0,
    search_margin_mm: float = 15.0,
    min_confidence: float = 0.55,
    min_offset_mm: float = -10.0,
    max_offset_mm: float = 15.0,
    overview_lead_mm: float = 0.0,
) -> tuple[Optional[float], float]:
    """Estimate strip Y offset (mm) by cross-correlating a scan_kind=0x01 probe against the overview."""
    if overview_rgb is None or probe_rgb is None or overview_rgb.size == 0 or probe_rgb.size == 0:
        return None, 0.0
    if overview_h_mm <= 0.0 or probe_h_mm <= 0.0:
        return None, 0.0

    ov_gray = _rgb_to_luma_01(overview_rgb)
    pr_gray = _rgb_to_luma_01(probe_rgb)
    h_ov, w_ov = ov_gray.shape[:2]
    if h_ov < 20 or w_ov < 10:
        return None, 0.0

    mm_per_px_ov = float(overview_h_mm) / float(h_ov)
    tpl_h = max(12, int(round(float(probe_h_mm) / mm_per_px_ov)))
    tpl_w = w_ov
    if tpl_h >= h_ov:
        return None, 0.0

    probe_resized = _resize_gray_area(pr_gray, tpl_h, tpl_w)
    max_dx = min(3, max(1, int(w_ov * 0.04)))
    x0 = max(max_dx, int(w_ov * 0.15))
    x1 = min(w_ov - max_dx, int(w_ov * 0.85))
    if (x1 - x0) < 8:
        return None, 0.0

    tpl = probe_resized[:, x0:x1]
    if float(np.std(tpl)) < 0.008:
        return None, 0.0

    center_y_mm = float(probe_req_y_mm) + float(overview_lead_mm)
    r_min = max(0, int(np.floor((center_y_mm - float(search_margin_mm)) / mm_per_px_ov)))
    r_max_start = min(
        h_ov - tpl_h,
        int(np.ceil((center_y_mm + float(search_margin_mm)) / mm_per_px_ov)),
    )
    if r_max_start < r_min:
        r_min, r_max_start = 0, h_ov - tpl_h

    hay = ov_gray[r_min : r_max_start + tpl_h, x0 - max_dx : x1 + max_dx]
    if hay.shape[0] < tpl_h or hay.shape[1] < (x1 - x0):
        return None, 0.0

    if cv2 is not None:
        res = cv2.matchTemplate(hay.astype(np.float32), tpl.astype(np.float32), cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        rx, ry = int(max_loc[0]), int(max_loc[1])
    else:
        n_y = hay.shape[0] - tpl_h + 1
        n_x = hay.shape[1] - (x1 - x0) + 1
        tw = x1 - x0
        tpl_zm = tpl - float(np.mean(tpl))
        tpl_norm = float(np.sqrt(np.sum(tpl_zm * tpl_zm)))
        if tpl_norm <= 1e-8:
            return None, 0.0
        res = np.zeros((n_y, n_x), dtype=np.float32)
        for cy in range(n_y):
            for cx in range(n_x):
                patch = hay[cy : cy + tpl_h, cx : cx + tw]
                p_zm = patch - float(np.mean(patch))
                denom = float(np.sqrt(np.sum(p_zm * p_zm))) * tpl_norm
                res[cy, cx] = float(np.sum(p_zm * tpl_zm) / denom) if denom > 1e-8 else 0.0
        ry, rx = np.unravel_index(int(np.argmax(res)), res.shape)
        max_val = float(res[ry, rx])

    # 3-point parabolic sub-pixel refinement along Y
    delta = 0.0
    if 0 < ry < res.shape[0] - 1:
        y_m1 = float(res[ry - 1, rx])
        y_0 = float(res[ry, rx])
        y_p1 = float(res[ry + 1, rx])
        denom = 2.0 * (y_m1 - 2.0 * y_0 + y_p1)
        if abs(denom) > 1e-9:
            delta = max(-0.5, min(0.5, (y_m1 - y_p1) / denom))

    ry_sub = float(ry) + delta
    matched_y_mm = (float(r_min) + ry_sub) * mm_per_px_ov - float(overview_lead_mm)
    offset_mm = float(probe_hw_y_mm) - matched_y_mm * float(y_scale)

    conf = float(max_val)
    if conf < float(min_confidence) or not (float(min_offset_mm) <= offset_mm <= float(max_offset_mm)):
        return None, conf
    return round(offset_mm, 2), conf


def prepend_leading_edge_to_overview(
    overview_rgb: np.ndarray,
    overview_h_mm: float,
    probe_rgb: np.ndarray,
    probe_h_mm: float,
    y_scale: float = 1.0,
    min_confidence: float = 0.55,
    min_lead_mm: float = 0.5,
    max_lead_mm: float = 10.0,
    template_mm: float = 12.0,
) -> tuple[Optional[np.ndarray], float, Optional[float], float]:
    """Align a hw_y=0 probe with the 97-DPI overview and prepend the missing leading edge."""
    if overview_rgb is None or probe_rgb is None or overview_rgb.size == 0 or probe_rgb.size == 0:
        return None, 0.0, None, 0.0
    if overview_h_mm <= 0.0 or probe_h_mm <= 0.0:
        return None, 0.0, None, 0.0

    h_ov, w_ov = overview_rgb.shape[:2]
    if h_ov < 24 or w_ov < 10:
        return None, 0.0, None, 0.0

    mm_per_px_ov = float(overview_h_mm) / float(h_ov)
    tpl_h = min(h_ov // 2, max(16, int(round(float(template_mm) / mm_per_px_ov))))
    probe_ov_h = max(tpl_h + 2, int(round(float(probe_h_mm) / mm_per_px_ov)))

    if probe_rgb.ndim == 2:
        probe_3 = np.repeat(probe_rgb[:, :, None], 3, axis=2)
    else:
        probe_3 = probe_rgb[..., :3]
    probe_f = probe_3.astype(np.float32) * (255.0 / 65535.0) if probe_3.dtype == np.uint16 else probe_3.astype(np.float32)

    if cv2 is not None:
        probe_resized_f = cv2.resize(probe_f, (w_ov, probe_ov_h), interpolation=cv2.INTER_AREA).astype(np.float32)
    else:
        ys_r = np.linspace(0, max(0, probe_f.shape[0] - 1), probe_ov_h).round().astype(np.intp)
        xs_r = np.linspace(0, max(0, probe_f.shape[1] - 1), w_ov).round().astype(np.intp)
        probe_resized_f = probe_f[np.ix_(ys_r, xs_r)].astype(np.float32)

    ov_gray = _rgb_to_luma_01(overview_rgb)
    pr_gray = _rgb_to_luma_01(probe_resized_f)

    max_dx = min(3, max(1, int(w_ov * 0.04)))
    x0 = max(max_dx, int(w_ov * 0.15))
    x1 = min(w_ov - max_dx, int(w_ov * 0.85))
    if (x1 - x0) < 8 or tpl_h < 12 or probe_ov_h <= tpl_h + 2:
        return None, 0.0, None, 0.0

    ov_tpl = ov_gray[:tpl_h, x0:x1]
    if float(np.std(ov_tpl)) < 0.008:
        return None, 0.0, None, 0.0

    max_search_rows = min(probe_ov_h - tpl_h, max(1, int(np.ceil(float(max_lead_mm) / mm_per_px_ov))))
    hay = pr_gray[: max_search_rows + tpl_h, x0 - max_dx : x1 + max_dx]
    if hay.shape[0] < tpl_h or hay.shape[1] < (x1 - x0):
        return None, 0.0, None, 0.0

    if cv2 is not None:
        res = cv2.matchTemplate(hay.astype(np.float32), ov_tpl.astype(np.float32), cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        rx, ry = int(max_loc[0]), int(max_loc[1])
    else:
        n_y = hay.shape[0] - tpl_h + 1
        n_x = hay.shape[1] - (x1 - x0) + 1
        tw = x1 - x0
        tpl_zm = ov_tpl - float(np.mean(ov_tpl))
        tpl_norm = float(np.sqrt(np.sum(tpl_zm * tpl_zm)))
        if tpl_norm <= 1e-8:
            return None, 0.0, None, 0.0
        res = np.zeros((n_y, n_x), dtype=np.float32)
        for cy in range(n_y):
            for cx in range(n_x):
                patch = hay[cy : cy + tpl_h, cx : cx + tw]
                p_zm = patch - float(np.mean(patch))
                denom = float(np.sqrt(np.sum(p_zm * p_zm))) * tpl_norm
                res[cy, cx] = float(np.sum(p_zm * tpl_zm) / denom) if denom > 1e-8 else 0.0
        ry, rx = np.unravel_index(int(np.argmax(res)), res.shape)
        max_val = float(res[ry, rx])

    delta = 0.0
    if 0 < ry < res.shape[0] - 1:
        y_m1 = float(res[ry - 1, rx])
        y_0 = float(res[ry, rx])
        y_p1 = float(res[ry + 1, rx])
        denom = 2.0 * (y_m1 - 2.0 * y_0 + y_p1)
        if abs(denom) > 1e-9:
            delta = max(-0.5, min(0.5, (y_m1 - y_p1) / denom))

    ry_sub = max(0.0, float(ry) + delta)
    lead_mm = ry_sub * mm_per_px_ov
    conf = float(max_val)

    if conf < float(min_confidence) or not (0.0 <= lead_mm <= float(max_lead_mm)):
        return None, 0.0, None, conf

    measured_offset_mm = round(lead_mm * float(y_scale), 2)
    if lead_mm < float(min_lead_mm):
        return None, 0.0, measured_offset_mm, conf

    lead_px_i = max(1, min(probe_ov_h - tpl_h, int(round(ry_sub))))
    dx_px = int(rx) - max_dx
    if dx_px != 0:
        probe_aligned_f = shift_ccd_axis(probe_resized_f, -dx_px).astype(np.float32)
    else:
        probe_aligned_f = probe_resized_f

    ov_f = (overview_rgb[..., :3] if overview_rgb.ndim == 3 else np.repeat(overview_rgb[:, :, None], 3, axis=2)).astype(np.float32)
    if overview_rgb.dtype == np.uint16:
        ov_f = ov_f * (255.0 / 65535.0)

    ov_ovl = ov_f[:tpl_h, x0:x1]
    pr_ovl = probe_aligned_f[lead_px_i : lead_px_i + tpl_h, x0:x1]
    matched_probe_f = probe_aligned_f[: lead_px_i + tpl_h].copy()
    for ch in range(3):
        std_pr = float(np.std(pr_ovl[..., ch]))
        std_ov = float(np.std(ov_ovl[..., ch]))
        gain = float(np.clip(std_ov / std_pr, 0.35, 2.8)) if std_pr > 1.5 else 1.0
        mean_pr = float(np.mean(pr_ovl[..., ch]))
        mean_ov = float(np.mean(ov_ovl[..., ch]))
        matched_probe_f[..., ch] = (matched_probe_f[..., ch] - mean_pr) * gain + mean_ov

    lead_part_f = matched_probe_f[:lead_px_i]
    ov_blended_f = ov_f.copy()
    blend_px = min(3, lead_px_i, tpl_h)
    if blend_px > 0:
        alpha = (np.arange(1, blend_px + 1, dtype=np.float32) / float(blend_px + 1))[:, None, None]
        ov_blended_f[:blend_px] = (
            (1.0 - alpha) * matched_probe_f[lead_px_i : lead_px_i + blend_px]
            + alpha * ov_f[:blend_px]
        )

    merged_f = np.concatenate([lead_part_f, ov_blended_f], axis=0)
    merged_u8 = np.ascontiguousarray(np.clip(np.rint(merged_f), 0.0, 255.0).astype(np.uint8))
    prepended_mm = float(lead_px_i) * mm_per_px_ov
    return merged_u8, round(prepended_mm, 3), measured_offset_mm, conf

@dataclass
class ScannerProfile:
    """Model-specific geometry and SCSI protocol behavior for LS-50, LS-5000, LS-4000, and LS-9000."""

    model_key: str = "LS-50"
    mud: int = 4000
    max_x_mud: int = 3946
    slot_pitch_mud: int = 6000
    slot_max_h_mud: int = 5959
    max_slots: int = 6
    max_bits: int = 14
    use_usb_512_block_padding: bool = True
    get_window_includes_ir: bool = False
    set_window_ctrl_byte: int = 0x80
    supports_multisampling: bool = False
    supports_panorama_tiling: bool = True
    max_panorama_mm: float = DEFAULT_MAX_PANORAMA_MM
    max_y_mud: int = 0
    ccd_lines: int = 1
    focus_max: int = 0
    holder_vpd_page: int = 0
    min_x_dpi: int = 100
    min_y_dpi: int = 100

    @classmethod
    def for_model(cls, product: str) -> "ScannerProfile":
        p = (product or "").upper()
        if re.search(r"\bLS-9000\b", p) or "9000 ED" in p:
            return cls(
                model_key="LS-9000",
                mud=4000,
                max_x_mud=8964,
                slot_pitch_mud=13176,
                slot_max_h_mud=13176,
                max_slots=1,
                max_bits=16,
                use_usb_512_block_padding=False,
                get_window_includes_ir=False,
                set_window_ctrl_byte=0x80,
                supports_multisampling=True,
                supports_panorama_tiling=True,
                max_panorama_mm=180.0,
                max_y_mud=33228,
                ccd_lines=3,
                focus_max=450,
                min_x_dpi=666,
                min_y_dpi=333,
            )
        if re.search(r"\bLS-5000\b", p) or "5000 ED" in p:
            return cls(
                model_key="LS-5000",
                mud=4000,
                max_x_mud=3946,
                slot_pitch_mud=6000,
                slot_max_h_mud=5959,
                max_slots=6,
                max_bits=16,
                use_usb_512_block_padding=True,
                get_window_includes_ir=False,
                set_window_ctrl_byte=0x80,
                supports_multisampling=True,
                supports_panorama_tiling=True,
                max_panorama_mm=DEFAULT_MAX_PANORAMA_MM,
            )
        if re.search(r"\bLS-4000\b", p) or "4000 ED" in p:
            return cls(
                model_key="LS-4000",
                mud=4000,
                max_x_mud=3946,
                slot_pitch_mud=6000,
                slot_max_h_mud=5959,
                max_slots=6,
                max_bits=14,
                use_usb_512_block_padding=False,
                get_window_includes_ir=False,
                set_window_ctrl_byte=0x80,
                supports_multisampling=True,
                supports_panorama_tiling=True,
                max_panorama_mm=DEFAULT_MAX_PANORAMA_MM,
            )
        if not p or re.search(r"\bLS-50\b", p) or "V ED" in p:
            return cls(
                model_key="LS-50",
                mud=4000,
                max_x_mud=3946,
                slot_pitch_mud=6000,
                slot_max_h_mud=5959,
                max_slots=6,
                max_bits=14,
                use_usb_512_block_padding=True,
                get_window_includes_ir=False,
                set_window_ctrl_byte=0x80,
                supports_multisampling=False,
                supports_panorama_tiling=True,
                max_panorama_mm=DEFAULT_MAX_PANORAMA_MM,
            )
        raise ValueError(
            f"지원하지 않는 스캐너 모델입니다: {product} "
            "(지원 기종: Coolscan V ED [LS-50], Super Coolscan 5000 ED [LS-5000], Coolscan 4000 ED [LS-4000], Super Coolscan 9000 ED [LS-9000])"
        )


@dataclass
class ScannerIdentity:
    vendor: str
    product: str
    revision: str
    raw_inquiry: bytes


@dataclass
class AdapterInfo:
    raw_code: str
    model: str
    description_ko: str
    vpd_pages: dict[int, bytes] = field(default_factory=dict)
    holder_vpd_page: Optional[int] = None
    loader_model: str = ""

    @property
    def is_sa21(self) -> bool:
        return self.model == "SA-21"

    @property
    def is_present(self) -> bool:
        return self.model not in ("NONE", "UNKNOWN", "")


@dataclass
class DiagnosticSnapshot:
    usb: DeviceSummary
    identity: ScannerIdentity
    ready_sense: SenseInfo
    adapter: AdapterInfo
    vendor_e1_reads: dict[int, tuple[bytes, SenseInfo]]

    @property
    def device(self) -> DeviceSummary:
        return self.usb


class CoolscanScanner:
    """Controller for Coolscan V ED (LS-50) USB, Super Coolscan 5000 ED (LS-5000) USB, and Coolscan 4000 ED (LS-4000) FireWire scanners."""

    STRIP_WIDTH_MM = 25.06
    MUD = 4000
    MAX_X_MUD = 3946
    SLOT_PITCH_MUD = 6000
    SLOT_N_Y_CORR_MUD = 236  # +1.50 mm, measured F2..F6 constant offset (F1 = 0)
    SLOT_MAX_H_MUD = 5959
    MAX_SINGLE_PASS_MM = round(SLOT_MAX_H_MUD * 25.4 / MUD, 2)  # 37.84 mm
    MAX_PANORAMA_MM = DEFAULT_MAX_PANORAMA_MM
    MAX_SLOTS = 6

# 모델별 프리뷰 좌표 대비 고해상도 스캔 Y축 오프셋 (mm)
    LS4000_Y_OFFSET_MM = 3.80
    LS50_Y_OFFSET_MM = 1.5  # LS-50 실측하면서 조정할 값
    LS5000_Y_OFFSET_MM = 1.0  # LS-5000 실기 기준 초기 기본값 (자동 Y보정으로 정밀 보정)
    LS9000_Y_OFFSET_MM = 0.0  # LS-9000 실기 기준 초기 기본값 (전동 홀더 스테이지 실측 후 조정)
    # LS-9000 83x83 (scan_kind=0x02) overview hardware gain ratio vs calibrated scan_kind=0x01 (w43=0x02)
    LS9000_OVERVIEW83_GAIN = 5.82
    # LS-9000 real-hardware verified linear Dual Exposure Pass-2 ceiling (tested linear to 4,000,000)
    LS9000_MAX_DUAL_EXPOSURE = 4_000_000
    # LS-9000 real-hardware measured open-gate neutral slide reference exposures (~56k DN bare lamp, ~40k DN IT8 Dmin)
    LS9000_SLIDE_FIXED_EXPOSURES: dict[int, int] = {1: 277393, 2: 238481, 3: 206353}
    # LS-9000 FH-835M (VPD 0x14, boundaryx=5905 inside 0..10000 MUD CCD) hardware X origin centering 1200..6672 opening
    LS9000_FH835M_X_ORIGIN_MUD = 984
    # LS-50 97 DPI 연속 오버뷰 물리 라인 피치 (gw1=97x97 DPI 기준 4000/97 ≈ 41.2371 MUD/line; 프리뷰 가로 늘어남 방지)
    LS50_OVERVIEW_LINE_PITCH_MUD = MUD / _VED_OVERVIEW_DPI
    # LS-5000 97 DPI 연속 오버뷰 물리 라인 피치 (실기 F1→F5/F6 42.45 MUD/line 기준 1.0295/1.0195 보정, ~41.642 MUD/line)
    LS5000_OVERVIEW_LINE_PITCH_MUD = (MUD / _VED_OVERVIEW_DPI) * (1.0295 / 1.0195)
    # LS-50/LS-5000 본스캔 이송 원점(hw_y) 배율 보정 (명령 대비 실제 이송비 ~0.981 → 1.0195x; F2~F6 누적 앞당김 보정)
    LS50_Y_SCALE = 1.0195
    LS5000_Y_SCALE = 1.0195  # LS-5000 실기 400/2000/4000 DPI 타일 정합 실측 모터 이송비 (오버뷰 피치는 LS5000_OVERVIEW_LINE_PITCH_MUD로 분리)
    LS50_MAX_BASE_MUD = 2500
    LS5000_MAX_BASE_MUD = 854  # LS-5000 SA-21 F6 bd_starts[0] <= 856 (7의 배수 최대값 = 7 * 122)
    LS5000_SLOT6_Y_CORR_MM = -0.52  # LS-5000 SA-21 Slot 6(F6, target_y_mud >= 30000) 말단 롤러 이송 보정
    # Nikon LS-5000 power-on neutral slide reference exposures (avoids C-41 orange-mask defaults)
    SLIDE_FIXED_EXPOSURES: dict[int, int] = {1: 58566, 2: 53629, 3: 45359}
    # SA-30 (또는 SA-30 개조 SA-21) 롤 필름 구간 이동: 6컷 x 38.0mm(8퍼포레이션) 단위로 기준 Y를 옮긴다
    ROLL_SECTION_FRAMES = 6
    ROLL_FRAME_PITCH_MM = 38.0
    ROLL_SECTION_PREVIEW_SLOTS = 8  # 구간 프리뷰 길이 (연속 97 DPI 프리뷰 ~303mm와 동일한 8슬롯)

    def _log_debug(self, func_name: str, details: dict) -> None:
        """Write detailed scan/hardware operation log to logs/scan_debug.log without locking."""
        try:
            if sys.platform == "darwin" and getattr(sys, "frozen", False):
                log_dir = os.path.expanduser("~/Library/Logs/ScanStudioForCoolscan")
            else:
                if getattr(sys, "frozen", False):
                    base_dir = os.path.dirname(os.path.abspath(sys.executable))
                else:
                    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
                log_dir = os.path.join(base_dir, "logs")
            os.makedirs(log_dir, exist_ok=True)
            log_path = os.path.join(log_dir, "scan_debug.log")
            ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
            ts_ms = f"{ts}.{int((time.time() % 1) * 1000):03d}"
            lines = [f"[{ts_ms}] FUNC: {func_name}"]
            for k, v in details.items():
                lines.append(f"  - {k}: {v}")
            lines.append("-" * 60)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        except Exception:
            pass


    @property
    def max_x_mm(self) -> float:
        return self.profile.max_x_mud * 25.4 / self.profile.mud

    @property
    def max_single_pass_mm(self) -> float:
        return round(self.profile.slot_max_h_mud * 25.4 / self.profile.mud, 2)

    @property
    def is_single_slide_adapter(self) -> bool:
        """Return True only when MA-21 single slide mount adapter ('Mount') is attached (never SA-21/LS-9000/None)."""
        if self.profile.model_key == "LS-9000" or self._adapter is None:
            return False
        return self._adapter.model == "MA-21" or self._adapter.raw_code == "Mount"

    @property
    def supports_roll_sections(self) -> bool:
        """True when a 35mm roll feeder (SA-30 / SA-30-modded SA-21) reports more than 6 addressable frames."""
        if self.profile.model_key == "LS-9000" or self.is_single_slide_adapter:
            return False
        return int(self.profile.max_slots) > self.MAX_SLOTS

    @property
    def roll_section_advance_mm(self) -> float:
        return float(self.ROLL_SECTION_FRAMES * self.ROLL_FRAME_PITCH_MM)

    @property
    def max_roll_base_mm(self) -> float:
        """Largest roll base (film mm) that still leaves two addressable slots before the last hardware slot."""
        if not self.supports_roll_sections:
            return 0.0
        limit_mud = (int(self.profile.max_slots) - 3) * int(self.profile.slot_pitch_mud)
        return max(0.0, limit_mud * 25.4 / max(1, self.profile.mud) / max(1e-6, self.y_scale()))

    @property
    def roll_base_mm(self) -> float:
        return float(self._roll_base_mm) if self.supports_roll_sections else 0.0

    def set_roll_base_mm(self, base_mm: float) -> float:
        """Move the strip coordinate origin along the roll (film mm); 0 restores the normal first-section origin."""
        if not self.supports_roll_sections:
            self._roll_base_mm = 0.0
            return 0.0
        new_base = min(self.max_roll_base_mm, max(0.0, float(base_mm)))
        if abs(new_base - self._roll_base_mm) > 1e-6:
            self._overview_lead_mm = 0.0
            self._last_overview_result = None
        self._roll_base_mm = new_base
        return new_base

    def _hw_y_origin_mm(self) -> float:
        """Additive hardware Y origin (mm): LS-9000 holder lead bar, or the active SA-30 roll section base."""
        return self._ls9000_holder_y_origin_mm() + self.roll_base_mm * self.y_scale()

    def _roll_section_origin_mud(self) -> Optional[int]:
        """Hardware Y (MUD) of canvas y=0 for a roll section beyond the first one (None when inactive)."""
        if self.roll_base_mm <= 0.0:
            return None
        hw_mm = max(0.0, self.roll_base_mm * self.y_scale() + self.get_y_offset_mm())
        origin, _, _ = self._encode_transport_origin(int(round(hw_mm * self.profile.mud / 25.4)))
        return origin

    @property
    def max_panorama_mm(self) -> float:
        if self.is_single_slide_adapter:
            return self.max_single_pass_mm
        span_mud = max(
            int(self.profile.max_y_mud),
            self.profile.max_slots * self.profile.slot_pitch_mud,
        )
        max_strip_mm = span_mud * 25.4 / self.profile.mud
        return round(min(float(self.profile.max_panorama_mm), max_strip_mm), 2)

    @property
    def max_frame_length_mm(self) -> float:
        if self.is_single_slide_adapter:
            return self.max_single_pass_mm
        return self.max_panorama_mm if self.supports_panorama_tiling else self.max_single_pass_mm

    @property
    def supports_panorama_tiling(self) -> bool:
        if self.is_single_slide_adapter:
            return False
        return bool(self.profile.supports_panorama_tiling)

    def _is_ls9000_fh869_holder(self) -> bool:
        if self.profile.model_key != "LS-9000":
            return False
        holder = self._adapter.model if self._adapter is not None else ""
        if holder in ("FH-869G", "FH-869S", "FH-869GR"):
            return True
        return (not holder) and int(getattr(self.profile, "holder_vpd_page", 0) or 0) in (0x16, 0x17, 0x18, 0x19)

    def _is_ls9000_fh835m_holder(self) -> bool:
        if self.profile.model_key != "LS-9000":
            return False
        holder = self._adapter.model if self._adapter is not None else ""
        if holder == "FH-835M":
            return True
        return (not holder) and int(getattr(self.profile, "holder_vpd_page", 0) or 0) == 0x14

    def _ls9000_holder_x_origin_mud(self) -> int:
        """Hardware CCD X origin offset (MUD) for centered 35mm holders on LS-9000 (0 for FH-869* and other models)."""
        if self._is_ls9000_fh835m_holder():
            return int(self.LS9000_FH835M_X_ORIGIN_MUD)
        return 0

    def _ls9000_holder_y_origin_mm(self) -> float:
        """Hardware Y start margin (mm) to skip the opaque leading metal bar on LS-9000 holders."""
        if self._is_ls9000_fh869_holder():
            return 6.0
        return 0.0

    @property
    def strip_height_mm(self) -> float:
        """Usable film height along CCD axis (trims FH-869 lower 3.4mm metal rail; full CCD width otherwise)."""
        if self._is_ls9000_fh869_holder():
            return round(min(53.5, self.max_x_mm), 2)
        return round(self.max_x_mm, 2)

    @property
    def strip_length_mm(self) -> float:
        """Usable strip/holder length along feed axis (MA-21 single slide; 232mm for SA-21; holder-specific for LS-9000)."""
        if self.is_single_slide_adapter:
            return self.max_single_pass_mm
        if self.profile.model_key != "LS-9000":
            return 232.0
        max_y_mm = round(self._max_y_span_mud() * 25.4 / max(1, self.profile.mud), 2)
        holder = self._adapter.model if self._adapter is not None else ""
        if self._is_ls9000_fh869_holder():
            # Active glass window is ~6..208mm (202mm), giving clean right margin for 7-cut P27 (F7)
            return round(min(202.0, max(100.0, max_y_mm - self._ls9000_holder_y_origin_mm())), 2)
        if holder == "FH-835M":
            return round(min(255.0, max_y_mm), 2)
        if holder == "FH-835S":
            return round(min(232.0, max_y_mm), 2)
        return round(min(200.0, max_y_mm), 2) if max_y_mm >= 180.0 else max_y_mm

    def _max_y_span_mud(self) -> int:
        if self.is_single_slide_adapter:
            return int(self.profile.slot_max_h_mud)
        if self.profile.model_key == "LS-9000":
            if int(self.profile.max_y_mud) > 0:
                return int(self.profile.max_y_mud)
            return self.profile.max_slots * self.profile.slot_pitch_mud
        if self.profile.model_key in ("LS-50", "LS-5000"):
            return self.profile.max_slots * self.profile.slot_pitch_mud + self.LS50_MAX_BASE_MUD
        return self.profile.max_slots * self.profile.slot_pitch_mud

    class ScannerSenseError(RuntimeError):
        """RuntimeError carrying decoded SCSI SenseInfo for structured handling."""

        def __init__(self, sense: SenseInfo, message: str):
            super().__init__(message)
            self.sense = sense

    def __init__(self, transport: Optional[ScannerTransport] = None):
        self._transport: Optional[ScannerTransport] = transport
        self._auto_transport = transport is None
        self._cached_exposures: Optional[dict[int, int]] = None
        self._strip_overview_exposures: Optional[dict[int, int]] = None
        self._last_dual_base_exposures: Optional[dict[int, int]] = None
        self._last_dual_high_exposures: Optional[dict[int, int]] = None
        self._y_offset_override_mm: Optional[float] = None
        self._ma21_y_offset_mm: float = 0.0
        self._overview_lead_mm: float = 0.0
        self._roll_base_mm: float = 0.0
        self._roll_y_scale: Optional[float] = None
        self._roll_full_preview_unsupported: bool = False
        self._last_overview_result: Optional["ScanResult"] = None
        if transport is not None and transport.summary is not None:
            self.profile = ScannerProfile.for_model(
                transport.summary.product_code or transport.summary.model_name
            )
        else:
            self.profile = ScannerProfile()
        self._identity: Optional[ScannerIdentity] = None
        self._adapter: Optional[AdapterInfo] = None
        self._profile_loaded: bool = False
        self._ls5000_lut_mode: Optional[str] = None
        self._ls9000_overview_dpi_cache: Optional[tuple[int, int, int]] = None
        self._last_ls9000_ae_probe: Optional[dict] = None

    def default_y_offset_mm(self) -> float:
        if self.is_single_slide_adapter:
            return 0.0
        if self.profile.model_key == "LS-50":
            return float(self.LS50_Y_OFFSET_MM)
        if self.profile.model_key == "LS-5000":
            return float(self.LS5000_Y_OFFSET_MM)
        if self.profile.model_key == "LS-9000":
            return float(self.LS9000_Y_OFFSET_MM)
        return float(self.LS4000_Y_OFFSET_MM)

    def get_y_offset_mm(self) -> float:
        if self.is_single_slide_adapter:
            return float(self._ma21_y_offset_mm)
        if self._y_offset_override_mm is not None:
            return float(self._y_offset_override_mm)
        return self.default_y_offset_mm()

    def set_y_offset_mm(self, offset_mm: Optional[float]) -> None:
        if self.is_single_slide_adapter:
            self._ma21_y_offset_mm = 0.0 if offset_mm is None else float(offset_mm)
            return
        self._y_offset_override_mm = None if offset_mm is None else float(offset_mm)

    def y_scale(self) -> float:
        if self.is_single_slide_adapter:
            return 1.0
        if self._roll_y_scale is not None and self.supports_roll_sections:
            # SA-30 롤 급지 모드 실측 이송 배율 (자동 Y보정 2점 프로브; SA-21 기본 상수는 변경하지 않음)
            return float(self._roll_y_scale)
        if self.profile.model_key == "LS-50":
            return float(self.LS50_Y_SCALE)
        if self.profile.model_key == "LS-5000":
            return float(self.LS5000_Y_SCALE)
        return 1.0

    @property
    def supports_multisampling(self) -> bool:
        return bool(self.profile.supports_multisampling)

    @property
    def transport(self) -> ScannerTransport:
        if self._transport is None:
            self._transport = create_transport()
        return self._transport

    @transport.setter
    def transport(self, value: Optional[ScannerTransport]) -> None:
        self._transport = value
        self._auto_transport = value is None
        self._profile_loaded = False
        self._identity = None
        self._adapter = None
        self._overview_lead_mm = 0.0
        self._roll_base_mm = 0.0
        self._roll_y_scale = None
        self._roll_full_preview_unsupported = False
        self._ls9000_overview_dpi_cache = None

    def display_model_name(self) -> str:
        if self._identity is not None and self._identity.product:
            return self._identity.product
        if self._transport is not None and self._transport.summary is not None:
            return self._transport.summary.product_code or self._transport.summary.model_name
        return "Coolscan Scanner"

    def display_adapter_name(self) -> str:
        if self._adapter is not None and self._adapter.model:
            return self._adapter.model
        if self.profile.model_key == "LS-9000":
            return "SL-1"
        return "SA-21"

    def clear_exposure_cache(self) -> None:
        """Clear cached per-channel auto-exposure values (e.g., on film swap)."""
        self._cached_exposures = None
        self._strip_overview_exposures = None
        self._last_ls9000_ae_probe = None
        self._overview_lead_mm = 0.0

    def poll_film_state(self) -> tuple[bool, bool, SenseInfo]:
        """Lightweight read-only TUR poll returning (film_ready, media_changed, sense)."""
        try:
            self.open()
            s = self.test_unit_ready()
            media_changed = False
            for _ in range(3):
                if not s.is_unit_attention:
                    break
                media_changed = True
                self.clear_exposure_cache()
                if self.profile.model_key == "LS-9000":
                    self._profile_loaded = False
                    self._adapter = None
                time.sleep(0.08)
                s = self.test_unit_ready()
            if not s.is_ok:
                self.clear_exposure_cache()
            elif media_changed and self.profile.model_key == "LS-9000":
                try:
                    self._ensure_profile()
                except Exception:
                    pass
            return s.is_ok, media_changed, s
        except TransportError as exc:
            if exc.is_disconnected:
                self.close()
            raise

    def open(self) -> DeviceSummary:
        summary = self.transport.open()
        if not self._profile_loaded:
            self.profile = ScannerProfile.for_model(summary.product_code or summary.model_name)
        return summary

    def close(self) -> None:
        if self._transport is not None:
            try:
                self._transport.close()
            finally:
                if self._auto_transport:
                    self._transport = None
        self._profile_loaded = False
        self._identity = None
        self._adapter = None
        self._overview_lead_mm = 0.0
        self._roll_base_mm = 0.0
        self._roll_y_scale = None
        self._roll_full_preview_unsupported = False
        self._ls9000_overview_dpi_cache = None

    def cancel_pending_io(self) -> None:
        transport = self._transport
        if transport is not None:
            transport.cancel_io()

    def __enter__(self) -> "CoolscanScanner":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # --- Core Read-Only SCSI Commands ---

    def test_unit_ready(self) -> SenseInfo:
        """Opcode 0x00: TEST UNIT READY."""
        cdb = bytes([0x00, 0x00, 0x00, 0x00, 0x00, 0x00])
        _, sense = self.transport.execute_cdb(cdb, direction=ScannerTransport.DIR_NONE)
        return sense

    def inquiry(self, alloc_len: int = 96) -> tuple[ScannerIdentity, SenseInfo]:
        """Opcode 0x12: Standard SCSI INQUIRY."""
        cdb = bytes([0x12, 0x00, 0x00, 0x00, alloc_len & 0xFF, 0x00])
        data, sense = self.transport.execute_cdb(
            cdb, direction=ScannerTransport.DIR_IN, alloc_len=alloc_len
        )
        vendor = data[8:16].decode("ascii", errors="replace").strip() if len(data) >= 16 else ""
        product = data[16:32].decode("ascii", errors="replace").strip() if len(data) >= 32 else ""
        revision = data[32:36].decode("ascii", errors="replace").strip() if len(data) >= 36 else ""
        ident = ScannerIdentity(vendor=vendor, product=product, revision=revision, raw_inquiry=data)
        if product:
            self._identity = ident
        return ident, sense

    def inquiry_vpd(self, page_code: int, alloc_len: int = 64, vendor_ctrl: bool = True) -> tuple[bytes, SenseInfo]:
        """Opcode 0x12 (EVPD=1): Vital Product Data page query."""
        ctrl = 0x80 if vendor_ctrl else 0x00
        cdb = bytes([0x12, 0x01, page_code & 0xFF, 0x00, alloc_len & 0xFF, ctrl])
        return self.transport.execute_cdb(
            cdb, direction=ScannerTransport.DIR_IN, alloc_len=alloc_len
        )

    def mode_sense(self, page_code: int = 0x03, alloc_len: int = 20) -> tuple[bytes, SenseInfo]:
        """Opcode 0x1A: MODE SENSE (6)."""
        cdb = bytes([0x1A, 0x18, page_code & 0x3F, 0x00, alloc_len & 0xFF, 0x00])
        return self.transport.execute_cdb(
            cdb, direction=ScannerTransport.DIR_IN, alloc_len=alloc_len
        )

    def vendor_read_e1(self, subcmd: int, alloc_len: Optional[int] = None) -> tuple[bytes, SenseInfo]:
        """Opcode 0xE1: Vendor Read Sensor / Telemetry Data."""
        if alloc_len is None:
            alloc_len = 13 if subcmd == 0x80 else 9
        cdb = bytes([
            0xE1,
            0x00,
            subcmd & 0xFF,
            0x00,
            0x00,
            0x00,
            (alloc_len >> 16) & 0xFF,
            (alloc_len >> 8) & 0xFF,
            alloc_len & 0xFF,
            0x00,
        ])
        return self.transport.execute_cdb(
            cdb, direction=ScannerTransport.DIR_IN, alloc_len=alloc_len
        )

    def vendor_write_e0(self, subcmd: int, payload: bytes) -> SenseInfo:
        """Opcode 0xE0: Vendor Write Control Data."""
        n = len(payload)
        cdb = bytes([
            0xE0,
            0x00,
            subcmd & 0xFF,
            0x00,
            0x00,
            0x00,
            (n >> 16) & 0xFF,
            (n >> 8) & 0xFF,
            n & 0xFF,
            0x00,
        ])
        _, sense = self.transport.execute_cdb(
            cdb, direction=ScannerTransport.DIR_OUT, data_out=payload
        )
        return sense

    def vendor_trigger_c1(self) -> SenseInfo:
        """Opcode 0xC1: Vendor Trigger Operation."""
        cdb = bytes([0xC1, 0x00, 0x00, 0x00, 0x00, 0x00])
        _, sense = self.transport.execute_cdb(cdb, direction=ScannerTransport.DIR_NONE)
        return sense

    def get_adapter_info(self) -> AdapterInfo:
        """Query supported VPD pages (0x00, 0x01, 0xC0, 0xC1, etc.) to identify SA-21 and film state."""
        pages: dict[int, bytes] = {}

        # 1. Query VPD 0x00 (Supported VPD pages)
        vpd0, _ = self.inquiry_vpd(0x00, alloc_len=64, vendor_ctrl=False)
        if not vpd0:
            vpd0, _ = self.inquiry_vpd(0x00, alloc_len=64, vendor_ctrl=True)
        if len(vpd0) >= 4:
            pages[0x00] = vpd0
            page_len = vpd0[3]
            supported = list(vpd0[4 : 4 + page_len])
        else:
            supported = [0x01, 0xC0, 0xC1]

        # Ensure 0x01, 0xC0, 0xC1 are probed when relevant
        for p in (0x01, 0xC0, 0xC1):
            if p not in supported:
                supported.append(p)

        detected_code = ""
        loader_model = ""
        holder_pages: dict[int, str] = {}
        for p in supported:
            if p == 0x00:
                continue
            pdata, _ = self.inquiry_vpd(p, alloc_len=96 if p == 0xC1 else 64, vendor_ctrl=True)
            if pdata:
                pages[p] = pdata
                if len(pdata) > 5:
                    tail = pdata[5:].split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip()
                    if p == 0x01 and tail == "SL-1":
                        loader_model = "SL-1"
                    if 0x10 <= p <= 0x1F:
                        holder_pages[p] = tail
                    for key in ADAPTER_MAP:
                        if key == "SL-1":
                            continue
                        if tail.startswith(key) or key.encode("ascii") in pdata:
                            detected_code = key
                            break

        if self.profile.model_key == "LS-9000" or loader_model == "SL-1" or holder_pages:
            preferred_page: Optional[int] = None
            c1_data = pages.get(0xC1, b"")
            if len(c1_data) > 15 and 0x10 <= c1_data[15] <= 0x1F:
                preferred_page = int(c1_data[15])
                if preferred_page not in holder_pages:
                    pdata, _ = self.inquiry_vpd(preferred_page, alloc_len=64, vendor_ctrl=True)
                    if pdata:
                        pages[preferred_page] = pdata
                        holder_pages[preferred_page] = (
                            pdata[5:].split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip()
                            if len(pdata) > 5
                            else ""
                        )
            if preferred_page is None and holder_pages:
                preferred_page = next(iter(holder_pages))
            holder_text = holder_pages.get(preferred_page, "") if preferred_page is not None else ""
            model, desc = _decode_ls9000_holder(preferred_page, holder_text)
            info = AdapterInfo(
                raw_code=holder_text,
                model=model,
                description_ko=desc,
                vpd_pages=pages,
                holder_vpd_page=preferred_page,
                loader_model=loader_model or "SL-1",
            )
            self._adapter = info
            return info

        if detected_code in ADAPTER_MAP:
            model, desc = ADAPTER_MAP[detected_code]
        elif any(p in pages for p in (0x01, 0xC0, 0xC1)):
            raw_id = pages.get(0x01, pages.get(0xC1, pages.get(0xC0, b"")))
            ascii_part = raw_id[4:].split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip()
            if not ascii_part or set(ascii_part) <= {" "}:
                model, desc = "NONE", "장착된 어댑터 없음 (또는 어댑터 접점 미인식)"
                detected_code = ""
            else:
                model, desc = ascii_part, f"어댑터 코드 '{ascii_part}'"
                detected_code = ascii_part
        else:
            model, desc = "UNKNOWN", "어댑터 VPD 정보 응답 없음"

        info = AdapterInfo(
            raw_code=detected_code,
            model=model,
            description_ko=desc,
            vpd_pages=pages,
        )
        self._adapter = info
        return info

    def _ensure_profile(self) -> ScannerProfile:
        """Load scanner model identity and VPD 0xC1 hardware geometry once per connection."""
        if self._profile_loaded:
            return self.profile

        ident, inq_sense = self.inquiry(alloc_len=96)
        if not inq_sense.is_ok and inq_sense.is_unit_attention:
            time.sleep(0.05)
            ident, _ = self.inquiry(alloc_len=96)

        profile = ScannerProfile.for_model(ident.product)
        c1, s_c1 = self.inquiry_vpd(0xC1, alloc_len=96, vendor_ctrl=True)
        if s_c1.is_ok and len(c1) >= 83:
            resx_max = struct.unpack(">H", c1[20:22])[0]
            boundaryx = struct.unpack(">I", c1[36:40])[0]
            boundaryy = struct.unpack(">I", c1[58:62])[0]
            maxbits = int(c1[82])

            if profile.model_key == "LS-9000":
                if 0x10 <= c1[15] <= 0x1F:
                    profile.holder_vpd_page = int(c1[15])
                if 1000 <= resx_max <= 8000:
                    profile.mud = resx_max
                resx_min = struct.unpack(">H", c1[22:24])[0]
                resy_min = struct.unpack(">H", c1[44:46])[0]
                if 100 <= resx_min <= profile.mud:
                    profile.min_x_dpi = int(resx_min)
                if 100 <= resy_min <= profile.mud:
                    profile.min_y_dpi = int(resy_min)
                if 1000 <= boundaryx <= 12000:
                    profile.max_x_mud = boundaryx
                max_y_end = struct.unpack(">I", c1[46:50])[0]
                if 1000 <= max_y_end <= 60000:
                    profile.max_y_mud = max_y_end + 1
                if 1000 <= boundaryy <= 20000:
                    profile.slot_max_h_mud = boundaryy
                    profile.slot_pitch_mud = boundaryy
                if 8 <= maxbits <= 16:
                    profile.max_bits = maxbits
                profile.max_slots = int(c1[74]) if 1 <= c1[74] <= 40 else 1
                focus_max = struct.unpack(">I", c1[76:80])[0]
                if 50 <= focus_max <= 10000:
                    profile.focus_max = focus_max
                if len(c1) >= 87 and 1 <= c1[86] <= 8:
                    profile.ccd_lines = int(c1[86])
            else:
                if 1000 <= resx_max <= 8000:
                    profile.mud = resx_max
                    profile.slot_pitch_mud = int(round(resx_max * 1.5))
                if 1000 <= boundaryx <= 10000:
                    profile.max_x_mud = boundaryx
                if 1000 <= boundaryy <= 20000:
                    profile.slot_max_h_mud = boundaryy
                if 8 <= maxbits <= 16:
                    profile.max_bits = maxbits
                if 1 <= c1[74] <= 40:
                    profile.max_slots = int(c1[74])
                profile.slot_pitch_mud = max(profile.slot_pitch_mud, profile.slot_max_h_mud)

        self.profile = profile
        self._profile_loaded = True
        if profile.model_key == "LS-9000" and 0x10 <= int(profile.holder_vpd_page or 0) <= 0x1F:
            pg = int(profile.holder_vpd_page)
            if self._adapter is None or self._adapter.holder_vpd_page != pg:
                try:
                    pdata, _ = self.inquiry_vpd(pg, alloc_len=64, vendor_ctrl=True)
                    holder_text = (
                        pdata[5:].split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip()
                        if len(pdata) > 5
                        else ""
                    )
                    if holder_text:
                        h_model, h_desc = _decode_ls9000_holder(pg, holder_text)
                        self._adapter = AdapterInfo(
                            raw_code=holder_text,
                            model=h_model,
                            description_ko=h_desc,
                            vpd_pages={pg: pdata, 0xC1: c1},
                            holder_vpd_page=pg,
                            loader_model="SL-1",
                        )
                except Exception:
                    pass
        self._log_debug("ensure_profile", {
            "product": ident.product,
            "model_key": profile.model_key,
            "max_bits": profile.max_bits,
            "mud": profile.mud,
            "max_x_mud": profile.max_x_mud,
            "slot_max_h_mud": profile.slot_max_h_mud,
            "max_slots": profile.max_slots,
            "vpd_c1_len": len(c1),
            "vpd_c1_tail_hex": c1[70:].hex(" ") if len(c1) > 70 else c1.hex(" "),
        })
        return profile

    def collect_diagnostics(self) -> DiagnosticSnapshot:
        """Run a 100% read-only diagnostic check on the scanner and SA-21."""
        dev_info = self.open()

        # Recover automatically if a previous run left stale bytes in pipes
        try:
            tur1 = self.test_unit_ready()
        except TransportError:
            self.recover_pipe()
            tur1 = self.test_unit_ready()
        ready_sense = tur1
        for _ in range(3):
            if not ready_sense.is_unit_attention:
                break
            time.sleep(0.1)
            ready_sense = self.test_unit_ready()

        self._profile_loaded = False
        self._ensure_profile()
        ident = self._identity
        if ident is None:
            ident, _ = self.inquiry(alloc_len=96)
        adapter = self.get_adapter_info()

        e1_reads: dict[int, tuple[bytes, SenseInfo]] = {}
        # Safe read-only telemetry subcommands (LS-9000 requires exact 13B alloc_len for 0x80/0x81/0xC1)
        if self.profile.model_key == "LS-9000":
            e1_probes = ((0x80, 13), (0x81, 13), (0xC1, 13))
        else:
            e1_probes = ((0x80, None), (0x44, None), (0xC0, None))
        for sub, alen in e1_probes:
            try:
                data, s = self.vendor_read_e1(sub, alloc_len=alen)
                e1_reads[sub] = (data, s)
            except Exception:
                break

        return DiagnosticSnapshot(
            usb=dev_info,
            identity=ident,
            ready_sense=ready_sense,
            adapter=adapter,
            vendor_e1_reads=e1_reads,
        )

    # --- Motion, Reservation, Window, LUT & High-Res Scanning Commands ---

    def _retry_on_ua(self, fn: Callable[[], SenseInfo]) -> SenseInfo:
        """Execute a control SCSI command and retry once if scanner reports Unit Attention."""
        sense = fn()
        if sense.is_unit_attention:
            try:
                self.test_unit_ready()
            except Exception:
                pass
            time.sleep(0.08)
            sense = fn()
        return sense

    @staticmethod
    def _is_command_sequence_error(sense: SenseInfo) -> bool:
        return sense.sense_key == 0x05 and sense.asc == 0x2C

    def _retry_on_sequence_error(
        self,
        fn: Callable[[], SenseInfo],
        cancel_event: Optional[threading.Event] = None,
    ) -> SenseInfo:
        """Execute a control SCSI command and recover once on 0x05/2C/xx command sequence error."""
        sense = self._retry_on_ua(fn)
        if self._is_command_sequence_error(sense):
            try:
                self.abort()
                self.wait_ready(timeout_s=10.0, poll_interval_s=0.1, cancel_event=cancel_event)
            except InterruptedError:
                raise
            except Exception:
                pass
            sense = self._retry_on_ua(fn)
        return sense

    def _is_cancel_exception(
        self,
        exc: BaseException,
        cancel_event: Optional[threading.Event] = None,
    ) -> bool:
        return (
            isinstance(exc, InterruptedError)
            or (isinstance(exc, TransportError) and exc.is_aborted)
            or (cancel_event is not None and cancel_event.is_set())
        )

    def _cleanup_after_abort(self, needs_transport_recover: bool = False) -> None:
        """Reset transport if needed, issue SCSI ABORT (0xC0), and settle scanner ready state."""
        if self._transport is None:
            return
        needs_recover = needs_transport_recover or bool(getattr(self._transport, "needs_recovery", False))
        if needs_recover:
            self.recover_pipe()
            return
        try:
            self.abort()
            self.wait_ready(timeout_s=5.0, poll_interval_s=0.1)
        except TransportError:
            self.recover_pipe()
        except Exception:
            pass

    def recover_pipe(self) -> None:
        """Recover transport channel, issue SCSI ABORT (0xC0), and settle TUR."""
        if self._transport is None:
            return
        if self._transport.is_open:
            try:
                self._transport.recover()
            except Exception:
                pass
        if not self._transport.is_open:
            try:
                self.open()
            except Exception:
                return
        self._transport.set_timeouts(read_s=120, write_s=30)
        try:
            self.abort()
        except Exception:
            pass
        try:
            self.wait_ready(timeout_s=5.0, poll_interval_s=0.1)
        except Exception:
            try:
                self.test_unit_ready()
            except Exception:
                pass

    def _prepare_and_wait_ready(self, cancel_event: Optional[threading.Event] = None) -> None:
        """Open transport, configure timeouts, load profile, and auto-recover once on stale state."""
        try:
            self.open()
            self.transport.set_timeouts(read_s=120, write_s=30)
            self.wait_ready(timeout_s=45.0, cancel_event=cancel_event)
        except self.ScannerSenseError as exc:
            if exc.sense.is_init_required:
                self.initialize_scanner(cancel_event=cancel_event)
                self.wait_ready(timeout_s=45.0, cancel_event=cancel_event)
            elif self._is_command_sequence_error(exc.sense):
                self._cleanup_after_abort(needs_transport_recover=False)
                self.wait_ready(timeout_s=45.0, cancel_event=cancel_event)
            else:
                raise
        except TransportError as exc:
            if self._is_cancel_exception(exc, cancel_event):
                self._cleanup_after_abort(needs_transport_recover=True)
                raise InterruptedError("사용자 요청으로 작업이 중단되었습니다.") from exc
            self.close()
            self.open()
            self.recover_pipe()
            self.wait_ready(timeout_s=45.0, cancel_event=cancel_event)
        self._ensure_profile()

    def _query_mud(self) -> int:
        """Read Basic Measurement Unit divisor via MODE SENSE(03)."""
        try:
            data, sense = self.mode_sense(0x03, alloc_len=20)
            if sense.is_ok and len(data) >= 10:
                mud = struct.unpack(">H", data[8:10])[0]
                if mud > 0:
                    return mud
        except Exception:
            pass
        return self.profile.mud

    def mode_select_mud(self, mud: Optional[int] = None) -> SenseInfo:
        """Opcode 0x15: Configure Measurement Unit Divisor (standard = 4000)."""
        target_mud = mud if mud is not None else self.profile.mud
        payload = (
            bytes.fromhex("00 00 00 08 00 00 00 00 00 00 00 01 03 06 00 00")
            + struct.pack(">H", target_mud)
            + b"\x00\x00"
        )
        cdb = bytes([0x15, 0x10, 0x00, 0x00, len(payload), 0x00])
        _, sense = self.transport.execute_cdb(
            cdb, direction=ScannerTransport.DIR_OUT, data_out=payload
        )
        return sense

    def set_strip_boundaries(
        self,
        n_frames: Optional[int] = None,
        frame_step_mud: Optional[int] = None,
        max_x_mud: Optional[int] = None,
        base_offset_mud: int = 0,
        frame_ranges_mud: Optional[list[tuple[int, int]]] = None,
    ) -> SenseInfo:
        """Opcode 0x2A (DTC=0x88, DTQ=0x03): Upload SA-21 strip frame boundaries."""
        step = frame_step_mud if frame_step_mud is not None else self.profile.slot_pitch_mud
        x_lim = max_x_mud if max_x_mud is not None else self.profile.max_x_mud

        hw_max_frames = 0
        hw_active_frames = 0
        try:
            c1, s_c1 = self.inquiry_vpd(0xC1, alloc_len=96, vendor_ctrl=True)
            if s_c1.is_ok and len(c1) > 75:
                if 1 <= c1[74] <= 40:
                    hw_max_frames = int(c1[74])
                if 1 <= c1[75] <= 40:
                    hw_active_frames = int(c1[75])
        except Exception:
            pass

        x_end = max(1, int(x_lim) - 1)
        if frame_ranges_mud:
            ranges = list(frame_ranges_mud)
            if hw_max_frames > 0:
                ranges = ranges[:hw_max_frames]
            frames = max(1, len(ranges))
            bd = bytearray(struct.pack(">HBB", 4 + frames * 16, frames, frames))
            for y0, y1 in ranges:
                bd.extend(
                    struct.pack(
                        ">IIII",
                        max(0, int(y0)),
                        0,
                        max(0, int(y1)),
                        x_end,
                    )
                )
        else:
            if n_frames is None:
                frames = hw_max_frames or hw_active_frames or self.profile.max_slots
            else:
                frames = int(n_frames)
                if hw_max_frames > 0:
                    frames = min(frames, hw_max_frames)
            frames = max(1, frames)

            base = max(0, int(base_offset_mud))
            bd = bytearray(struct.pack(">HBB", 4 + frames * 16, frames, frames))
            for i in range(frames):
                y0 = base + i * step
                y1 = y0 + step - 1
                bd.extend(
                    struct.pack(
                        ">IIII",
                        y0,
                        0,
                        y1,
                        x_end,
                    )
                )
        n = len(bd)
        cdb = bytes([
            0x2A,
            0x00,
            0x88,
            0x00,
            0x00,
            0x03,
            (n >> 16) & 0xFF,
            (n >> 8) & 0xFF,
            n & 0xFF,
            0x00,
        ])
        _, sense = self.transport.execute_cdb(
            cdb, direction=ScannerTransport.DIR_OUT, data_out=bytes(bd)
        )
        return sense

    @staticmethod
    def _build_ls50_frame_table(
        hw_y_start_mud: int,
        max_slots: int,
        slot_pitch_mud: int,
        max_base_mud: int = LS50_MAX_BASE_MUD,
    ) -> list[tuple[int, int]]:
        """Build 6-slot LS-50/LS-5000 boundary ranges anchored near y=0 when hw_y falls above max_base_mud."""
        hw_y = max(0, int(hw_y_start_mud))
        max_base = max(0, int(max_base_mud))
        slot_idx = min(max_slots - 1, hw_y // slot_pitch_mud)
        raw_base = max(0, hw_y - slot_idx * slot_pitch_mud)
        if raw_base <= max_base or (slot_idx >= max_slots - 1 and max_base >= CoolscanScanner.LS50_MAX_BASE_MUD):
            base = min(max_base, raw_base)
            return [
                (base + i * slot_pitch_mud, base + (i + 1) * slot_pitch_mud - 1)
                for i in range(max_slots)
            ]

        target_slot = min(max_slots - 1, slot_idx + 1) if slot_idx < max_slots - 1 else max_slots - 1
        if (
            max_slots > CoolscanScanner.MAX_SLOTS
            and target_slot < max_slots - 1
            and hw_y > target_slot * (slot_pitch_mud - 7)
        ):
            # SA-30 롤(40슬롯): hw_y가 슬롯 배수 직전이면 7 MUD 반올림으로 6006 MUD 초과 슬롯이 생기므로 한 칸 더 나눈다
            target_slot += 1
        starts = [0]
        for i in range(1, target_slot):
            s_i, _, _ = CoolscanScanner._encode_transport_origin(
                int(round(hw_y * i / target_slot))
            )
            s_i = max(starts[-1] + 7, min(hw_y - 7 * (target_slot - i), s_i))
            starts.append(s_i)
        for j in range(target_slot, max_slots):
            starts.append(hw_y + (j - target_slot) * slot_pitch_mud)

        max_end = max_slots * slot_pitch_mud + CoolscanScanner.LS50_MAX_BASE_MUD - 1
        ranges: list[tuple[int, int]] = []
        for i in range(len(starts) - 1):
            ranges.append((starts[i], starts[i + 1] - 1))
        ranges.append((starts[-1], min(max_end, starts[-1] + slot_pitch_mud - 1)))
        return ranges

    @staticmethod
    def _encode_transport_origin(y_mud: int) -> tuple[int, int, int]:
        """Encode native Y (MUD) into scanner's exact (native_origin, selector, code) identity."""
        q = max(0, int(round(max(0, int(y_mud)) / 7.0)))
        native_origin = q * 7
        selector, rem = divmod(q, 108)  # 756 = 7 * 108
        code = rem  # 0..107 범위이므로 상위 바이트(0x00) 유지
        return native_origin, selector, code

    def set_frame_table_8f(self, frame_starts_mud: list[int]) -> SenseInfo:
        """Opcode 0x2A (DTC=0x8F, DTQ=0x03): Upload detected frame start positions for single-pass scan."""
        starts = list(frame_starts_mud)[:40]
        if not starts:
            starts = [0]
        n_frames = len(starts)
        bd = bytearray(struct.pack(">HBB", 2 + n_frames * 8, n_frames, 0x00))
        for y_mud in starts:
            native_origin, selector, code = self._encode_transport_origin(y_mud)
            bd.extend(struct.pack(">IHH", native_origin, selector, code))
        n = len(bd)
        cdb = bytes([
            0x2A,
            0x00,
            0x8F,
            0x00,
            0x00,
            0x03,
            (n >> 16) & 0xFF,
            (n >> 8) & 0xFF,
            n & 0xFF,
            0x00,
        ])
        _, sense = self.transport.execute_cdb(
            cdb, direction=ScannerTransport.DIR_OUT, data_out=bytes(bd)
        )
        return sense

    def reserve(self) -> SenseInfo:
        """Opcode 0x16: RESERVE UNIT."""
        cdb = bytes([0x16, 0x00, 0x00, 0x00, 0x00, 0x00])
        _, sense = self.transport.execute_cdb(cdb, direction=ScannerTransport.DIR_NONE)
        return sense

    def release(self) -> SenseInfo:
        """Opcode 0x17: RELEASE UNIT."""
        cdb = bytes([0x17, 0x00, 0x00, 0x00, 0x00, 0x00])
        _, sense = self.transport.execute_cdb(cdb, direction=ScannerTransport.DIR_NONE)
        return sense

    def abort(self) -> SenseInfo:
        """Opcode 0xC0: Vendor Abort Active Operation."""
        cdb = bytes([0xC0, 0x00, 0x00, 0x00, 0x00, 0x00])
        _, sense = self.transport.execute_cdb(cdb, direction=ScannerTransport.DIR_NONE)
        return sense

    def wait_ready(
        self,
        timeout_s: float = 60.0,
        poll_interval_s: float = 0.15,
        cancel_event: Optional[threading.Event] = None,
    ) -> SenseInfo:
        """Poll TEST UNIT READY until scanner is idle or raises on error/timeout."""
        deadline = time.monotonic() + timeout_s
        last_sense: Optional[SenseInfo] = None
        while time.monotonic() < deadline:
            if cancel_event and cancel_event.is_set():
                try:
                    self.abort()
                except Exception:
                    pass
                raise InterruptedError("사용자 요청으로 작업이 중단되었습니다.")

            sense = self.test_unit_ready()
            last_sense = sense
            if sense.is_ok:
                return sense
            if sense.is_busy_warming_up or sense.is_unit_attention:
                time.sleep(poll_interval_s)
                continue
            raise self.ScannerSenseError(sense, f"스캐너 준비 실패: {sense.summary_ko()}")

        detail = last_sense.summary_ko() if last_sense else "응답 없음"
        raise TimeoutError(f"스캐너 대기 시간 초과 ({timeout_s:.0f}s): {detail}")

    def _wait_eject_settle(
        self,
        timeout_s: float = 45.0,
        cancel_event: Optional[threading.Event] = None,
        poll_interval_s: float = 0.15,
    ) -> tuple[SenseInfo, bool]:
        """Poll TEST UNIT READY during/after eject; returns (final_sense, saw_busy) without failing on 0x02/3A."""
        deadline = time.monotonic() + timeout_s
        last_sense: Optional[SenseInfo] = None
        saw_busy = False
        while time.monotonic() < deadline:
            if cancel_event and cancel_event.is_set():
                try:
                    self.abort()
                except Exception:
                    pass
                raise InterruptedError("사용자 요청으로 작업이 중단되었습니다.")

            sense = self.test_unit_ready()
            last_sense = sense
            if sense.is_busy_warming_up:
                saw_busy = True
                time.sleep(poll_interval_s)
                continue
            if sense.is_unit_attention:
                time.sleep(poll_interval_s)
                continue
            return sense, saw_busy

        detail = last_sense.summary_ko() if last_sense else "응답 없음"
        raise TimeoutError(f"스캐너 대기 시간 초과 ({timeout_s:.0f}s): {detail}")

    def send_diagnostic(self, self_test: bool = True) -> SenseInfo:
        """Opcode 0x1D: SCSI SEND DIAGNOSTIC to initialize/reset scanner state."""
        cdb = bytes([0x1D, 0x04 if self_test else 0x00, 0x00, 0x00, 0x00, 0x00])
        _, sense = self.transport.execute_cdb(cdb, direction=ScannerTransport.DIR_NONE)
        return sense

    def initialize_scanner(
        self,
        cancel_event: Optional[threading.Event] = None,
        timeout_s: float = 45.0,
    ) -> SenseInfo:
        """Issue SEND DIAGNOSTIC (0x1D) to clear 0x02/04/02 (Initialization Required) and wait for settle."""
        s_diag = self._retry_on_ua(lambda: self.send_diagnostic(self_test=True))
        if s_diag.sense_key == 0x05 and s_diag.asc == 0x24:
            s_diag = self._retry_on_ua(lambda: self.send_diagnostic(self_test=False))
        post_init, saw_busy = self._wait_eject_settle(
            timeout_s=timeout_s, cancel_event=cancel_event
        )
        self._log_debug("initialize_scanner", {
            "diag_sense": s_diag.summary_ko(),
            "saw_busy": saw_busy,
            "post_tur": post_init.summary_ko(),
        })
        return post_init

    def eject_film(self, cancel_event: Optional[threading.Event] = None) -> None:
        """Eject strip film from SA-21 using RESERVE + 0xE0(0xD0, 13B) + 0xC1 with 0x02/04/02 init recovery."""
        self._cached_exposures = None
        self._overview_lead_mm = 0.0
        self._roll_base_mm = 0.0
        if self.is_single_slide_adapter:
            self._log_debug("eject_film_manual_ma21", {
                "model": self.profile.model_key,
                "adapter": self.display_adapter_name(),
            })
            return
        reserved = False
        try:
            self.open()
            self.transport.set_timeouts(read_s=60, write_s=30)

            try:
                pre_tur, _ = self._wait_eject_settle(timeout_s=15.0, cancel_event=cancel_event)
            except TransportError as exc:
                if self._is_cancel_exception(exc, cancel_event):
                    raise InterruptedError("사용자 요청으로 필름 배출이 중단되었습니다.") from exc
                self.recover_pipe()
                pre_tur, _ = self._wait_eject_settle(timeout_s=10.0, cancel_event=cancel_event)

            if pre_tur.is_init_required:
                pre_tur = self.initialize_scanner(cancel_event=cancel_event)

            s_res = self._retry_on_ua(self.reserve)
            if not s_res.is_ok and not s_res.is_unit_attention:
                try:
                    self.abort()
                    self._wait_eject_settle(timeout_s=5.0, cancel_event=cancel_event)
                except InterruptedError:
                    raise
                except Exception:
                    pass
                s_res = self._retry_on_ua(self.reserve)
            reserved = s_res.is_ok

            for attempt in (1, 2):
                s_w = self._retry_on_ua(lambda: self.vendor_write_e0(0xD0, bytes(13)))
                if not s_w.is_ok:
                    try:
                        self.abort()
                        self._wait_eject_settle(timeout_s=10.0, cancel_event=cancel_event)
                    except InterruptedError:
                        raise
                    except Exception:
                        pass
                    s_w = self._retry_on_ua(lambda: self.vendor_write_e0(0xD0, bytes(13)))
                if not s_w.is_ok:
                    self._log_debug("eject_film", {
                        "attempt": attempt,
                        "pre_tur": pre_tur.summary_ko(),
                        "e0_d0": s_w.summary_ko(),
                    })
                    raise self.ScannerSenseError(s_w, f"필름 배출 명령(0xE0/0xD0) 실패: {s_w.summary_ko()}")

                t_c1 = time.monotonic()
                s_t = self.vendor_trigger_c1()
                if s_t.is_unit_attention:
                    try:
                        self.test_unit_ready()
                    except Exception:
                        pass
                    s_w = self._retry_on_ua(lambda: self.vendor_write_e0(0xD0, bytes(13)))
                    if not s_w.is_ok:
                        self._log_debug("eject_film", {
                            "attempt": attempt,
                            "pre_tur": pre_tur.summary_ko(),
                            "e0_d0": s_w.summary_ko(),
                        })
                        raise self.ScannerSenseError(s_w, f"필름 배출 명령(0xE0/0xD0) 실패: {s_w.summary_ko()}")
                    t_c1 = time.monotonic()
                    s_t = self.vendor_trigger_c1()

                if not s_t.is_ok and not s_t.is_busy_warming_up:
                    if attempt == 1 and self._is_command_sequence_error(s_t):
                        try:
                            self.abort()
                            self._wait_eject_settle(timeout_s=10.0, cancel_event=cancel_event)
                        except InterruptedError:
                            raise
                        except Exception:
                            pass
                        continue
                    self._log_debug("eject_film", {
                        "attempt": attempt,
                        "pre_tur": pre_tur.summary_ko(),
                        "e0_d0": s_w.summary_ko(),
                        "c1": s_t.summary_ko(),
                    })
                    raise self.ScannerSenseError(s_t, f"필름 배출 트리거(0xC1) 실패: {s_t.summary_ko()}")

                post_tur, settle_busy = self._wait_eject_settle(timeout_s=45.0, cancel_event=cancel_event)
                saw_busy = bool(s_t.is_busy_warming_up) or settle_busy
                elapsed_c1 = time.monotonic() - t_c1

                self._log_debug("eject_film", {
                    "attempt": attempt,
                    "pre_tur": pre_tur.summary_ko(),
                    "e0_d0": s_w.summary_ko(),
                    "c1": s_t.summary_ko(),
                    "saw_busy": saw_busy,
                    "elapsed_s": f"{elapsed_c1:.2f}",
                    "post_tur": post_tur.summary_ko(),
                })

                if post_tur.is_init_required and attempt == 1:
                    if reserved:
                        try:
                            self.release()
                        except Exception:
                            pass
                        reserved = False
                    pre_tur = self.initialize_scanner(cancel_event=cancel_event)
                    s_res = self._retry_on_ua(self.reserve)
                    reserved = s_res.is_ok
                    continue

                if post_tur.sense_key == 0x02 and post_tur.asc == 0x3A:
                    return
                if post_tur.is_ok:
                    if attempt == 1 and not saw_busy and elapsed_c1 < 0.5:
                        try:
                            self.abort()
                        except Exception:
                            pass
                        time.sleep(0.2)
                        continue
                    return
                raise self.ScannerSenseError(post_tur, f"필름 배출 실패: {post_tur.summary_ko()}")
        except BaseException as exc:
            needs_rec = isinstance(exc, TransportError) or isinstance(exc.__cause__, TransportError)
            self._cleanup_after_abort(needs_transport_recover=needs_rec)
            if self._is_cancel_exception(exc, cancel_event) and not isinstance(exc, InterruptedError):
                raise InterruptedError("사용자 요청으로 필름 배출이 중단되었습니다.") from exc
            raise
        finally:
            if reserved:
                try:
                    self.release()
                except Exception:
                    pass

    def load_film(self, cancel_event: Optional[threading.Event] = None) -> None:
        """Feed/load strip film into SA-21 using Vendor 0xE0(0xD1, 13B zeros) + 0xC1 trigger."""
        self._cached_exposures = None
        self._overview_lead_mm = 0.0
        self._roll_base_mm = 0.0
        self.open()
        self.transport.set_timeouts(read_s=60, write_s=30)
        s_w = self._retry_on_ua(lambda: self.vendor_write_e0(0xD1, bytes(13)))
        if not s_w.is_ok:
            raise self.ScannerSenseError(s_w, f"필름 로딩 명령(0xE0/0xD1) 실패: {s_w.summary_ko()}")
        s_t = self.vendor_trigger_c1()
        if not s_t.is_ok and not s_t.is_busy_warming_up:
            raise self.ScannerSenseError(s_t, f"필름 로딩 트리거(0xC1) 실패: {s_t.summary_ko()}")
        self.wait_ready(timeout_s=45.0, cancel_event=cancel_event)

    def autofocus(
        self,
        x_mm: float = 12.0,
        y_mm: float = 20.0,
        cancel_event: Optional[threading.Event] = None,
        keep_timeout: bool = False,
    ) -> dict:
        """Run optical autofocus at (x_mm, y_mm) via MODE SELECT -> 0xE0(0xA0) -> 0xC1 -> 0xE1(0xC1)."""
        try:
            self.open()
            if not keep_timeout:
                self.transport.set_timeouts(read_s=60, write_s=30)
            self._ensure_profile()
            try:
                self.wait_ready(timeout_s=45.0, cancel_event=cancel_event)
            except BaseException as exc:
                self._log_debug("autofocus", {
                    "stage": "pre_wait_ready",
                    "x_mm": round(x_mm, 2),
                    "y_mm": round(y_mm, 2),
                    "error": repr(exc),
                })
                raise
            if not keep_timeout:
                s_ms = self._retry_on_sequence_error(
                    lambda: self.mode_select_mud(self.profile.mud),
                    cancel_event=cancel_event,
                )
                if not s_ms.is_ok:
                    raise self.ScannerSenseError(s_ms, f"MODE SELECT({self.profile.mud}) 실패: {s_ms.summary_ko()}")

            mud = self.profile.mud
            max_x = max(1, self.profile.max_x_mud - 1)
            if self.profile.model_key == "LS-9000":
                # Real-hardware verified on LS-9000 rev 1.01: 0xE0(0xA0) AF accepts y_mud inside
                # Zone 0 (<= ~12,800 MUD / 81.3 mm) and returns 02/04/02 above slot_max_h_mud (13,176).
                max_y = max(1, min(self.profile.slot_max_h_mud - 400, self.profile.max_y_mud - 1))
            else:
                max_y = max(1, self.profile.max_slots * self.profile.slot_pitch_mud - 1)
            hw_x_mm = max(0.0, self.max_x_mm - x_mm)
            x_origin_mud = self._ls9000_holder_x_origin_mud()
            x_mud = x_origin_mud + min(max_x, max(0, int(round(hw_x_mm * mud / 25.4))))
            y_mud = min(max_y, max(0, int(round(y_mm * mud / 25.4))))
            payload = b"\x00" + struct.pack(">II", x_mud, y_mud)

            s_w = self._retry_on_sequence_error(
                lambda: self.vendor_write_e0(0xA0, payload),
                cancel_event=cancel_event,
            )
            if not s_w.is_ok:
                self._log_debug("autofocus", {
                    "x_mud": x_mud,
                    "y_mud": y_mud,
                    "e0_a0": s_w.summary_ko(),
                })
                raise self.ScannerSenseError(s_w, f"AF 위치 설정(0xE0/0xA0) 실패: {s_w.summary_ko()}")
            s_t = self.vendor_trigger_c1()
            if self._is_command_sequence_error(s_t):
                self._cleanup_after_abort(needs_transport_recover=False)
                self.wait_ready(timeout_s=10.0, poll_interval_s=0.1, cancel_event=cancel_event)
                s_w = self._retry_on_ua(lambda: self.vendor_write_e0(0xA0, payload))
                if not s_w.is_ok:
                    raise self.ScannerSenseError(s_w, f"AF 위치 설정(0xE0/0xA0) 실패: {s_w.summary_ko()}")
                s_t = self.vendor_trigger_c1()
            if not s_t.is_ok and not s_t.is_busy_warming_up:
                self._log_debug("autofocus", {
                    "x_mud": x_mud,
                    "y_mud": y_mud,
                    "e0_a0": s_w.summary_ko(),
                    "c1": s_t.summary_ko(),
                })
                raise self.ScannerSenseError(s_t, f"AF 실행(0xC1) 실패: {s_t.summary_ko()}")
            try:
                self.wait_ready(timeout_s=45.0, cancel_event=cancel_event)
            except BaseException as exc:
                self._log_debug("autofocus", {
                    "stage": "post_c1_wait_ready",
                    "x_mud": x_mud,
                    "y_mud": y_mud,
                    "e0_a0": s_w.summary_ko(),
                    "c1": s_t.summary_ko(),
                    "error": repr(exc),
                })
                if isinstance(exc, self.ScannerSenseError) and exc.sense.is_init_required:
                    # Recover scanner cleanly out of 02/04/02 so subsequent commands never stay wedged
                    self.initialize_scanner(cancel_event=cancel_event)
                    self.wait_ready(timeout_s=45.0, cancel_event=cancel_event)
                raise

            data, _ = self.vendor_read_e1(0xC1, alloc_len=13)
            focus_pos = struct.unpack(">I", data[1:5])[0] if len(data) >= 5 else 0
            self._log_debug("autofocus", {
                "x_mud": x_mud,
                "y_mud": y_mud,
                "e0_a0": s_w.summary_ko(),
                "c1": s_t.summary_ko(),
                "focus_pos": focus_pos,
            })
            return {"focus_pos": focus_pos, "x_mm": x_mm, "y_mm": y_mm, "raw": data.hex()}
        except BaseException as exc:
            needs_rec = isinstance(exc, TransportError) or isinstance(exc.__cause__, TransportError)
            self._cleanup_after_abort(needs_transport_recover=needs_rec)
            if self._is_cancel_exception(exc, cancel_event) and not isinstance(exc, InterruptedError):
                raise InterruptedError("사용자 요청으로 오토포커스(AF)가 중단되었습니다.") from exc
            raise

    def move_to_frame_position(
        self,
        x_mm: float,
        y_mm: float,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        """[2단계] 프레임 위치 이송: VENDOR 0xE0(sub=0xA0) + VENDOR 0xC1 명령으로 필름을 지정 좌표로 이동."""
        self.open()
        self.transport.set_timeouts(read_s=60, write_s=30)
        self._ensure_profile()
        self.wait_ready(timeout_s=45.0, cancel_event=cancel_event)
        self._retry_on_ua(lambda: self.mode_select_mud(self.profile.mud))

        mud = self.profile.mud
        max_x = max(1, self.profile.max_x_mud - 1)
        max_y = max(
            1,
            (
                self.profile.max_y_mud
                if (self.profile.model_key == "LS-9000" and self.profile.max_y_mud > 0)
                else self.profile.max_slots * self.profile.slot_pitch_mud
            )
            - 1,
        )
        hw_x_mm = max(0.0, self.max_x_mm - x_mm)
        x_origin_mud = self._ls9000_holder_x_origin_mud()
        x_mud = x_origin_mud + min(max_x, max(0, int(round(hw_x_mm * mud / 25.4))))
        y_mud = min(max_y, max(0, int(round(y_mm * mud / 25.4))))
        payload = b"\x00" + struct.pack(">II", x_mud, y_mud)

        s_w = self._retry_on_ua(lambda: self.vendor_write_e0(0xA0, payload))
        if not s_w.is_ok:
            raise self.ScannerSenseError(s_w, f"프레임 위치 이송 설정(0xE0/0xA0) 실패: {s_w.summary_ko()}")
        s_t = self.vendor_trigger_c1()
        if not s_t.is_ok and not s_t.is_busy_warming_up:
            raise self.ScannerSenseError(s_t, f"프레임 이송 트리거(0xC1) 실패: {s_t.summary_ko()}")
        self.wait_ready(timeout_s=45.0, cancel_event=cancel_event)

    def get_window(self, wid: int) -> bytes:
        """Opcode 0x25: GET WINDOW. wid=0 uses 0x46/ctrl=0x80; wid>0 uses 0x3A (58B)."""
        if wid == 0:
            cdb = bytes([0x25, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46, 0x80])
            alloc_len = 0x46
        else:
            cdb = bytes([0x25, 0x01, 0x00, 0x00, 0x00, wid & 0xFF, 0x00, 0x00, 0x3A, 0x00])
            alloc_len = 0x3A
        data, sense = self.transport.execute_cdb(
            cdb, direction=ScannerTransport.DIR_IN, alloc_len=alloc_len
        )
        if not sense.is_ok:
            raise self.ScannerSenseError(sense, f"GET WINDOW(wid={wid}) 실패: {sense.summary_ko()}")
        return data

    def _send_lut_raw(self, wid: int, dtq: int, payload: bytes) -> SenseInfo:
        n_bytes = len(payload)
        cdb = bytes([
            0x2A,
            0x00,
            0x03,
            0x00,
            wid & 0xFF,
            dtq & 0xFF,
            (n_bytes >> 16) & 0xFF,
            (n_bytes >> 8) & 0xFF,
            n_bytes & 0xFF,
            0x00,
        ])
        _, sense = self.transport.execute_cdb(
            cdb, direction=ScannerTransport.DIR_OUT, data_out=payload
        )
        return sense

    def send_linear_lut(self, wid: int, bit_depth: int = 14) -> SenseInfo:
        """Opcode 0x2A (DTC=0x03): Download linear identity LUT matching scanner max_bits."""
        del bit_depth  # Coolscan expects full-scale linear LUT even for 8-bit scans
        if self.profile.model_key == "LS-9000":
            # LS-9000 ED uses built-in 16-bit linear readout and rejects 0x2A/0x03 with 0x05/24/00
            return decode_sense(bytes(18))
        if self.profile.model_key != "LS-5000":
            n_lut = 1 << self.profile.max_bits
            payload = np.arange(n_lut, dtype=">u2").tobytes()
            return self._send_lut_raw(wid, 0x01, payload)

        # LS-5000 ED: 16-bit (131072B) LUT can return 0x05/24/00 depending on firmware LUT RAM size.
        # Auto-probe once per session and cache the accepted LUT format (or skip if firmware is fixed-linear).
        def _build_mode_payload(mode: str) -> tuple[int, bytes]:
            if mode == "16bit_u2":
                return 0x01, np.arange(1 << 16, dtype=">u2").tobytes()
            if mode == "14bit_u2":
                vals = np.rint(np.linspace(0, (1 << self.profile.max_bits) - 1, 1 << 14)).astype(">u2")
                return 0x01, vals.tobytes()
            if mode == "12bit_u2":
                vals = np.rint(np.linspace(0, (1 << self.profile.max_bits) - 1, 1 << 12)).astype(">u2")
                return 0x01, vals.tobytes()
            if mode == "8bit_dtq1":
                return 0x01, np.arange(256, dtype=np.uint8).tobytes()
            return 0x00, np.arange(256, dtype=np.uint8).tobytes()

        if self._ls5000_lut_mode == "skip":
            return decode_sense(bytes(18))
        if self._ls5000_lut_mode is not None:
            dtq, payload = _build_mode_payload(self._ls5000_lut_mode)
            return self._send_lut_raw(wid, dtq, payload)

        candidates = ("16bit_u2", "14bit_u2", "12bit_u2", "8bit_dtq1", "8bit_dtq0")
        tried: list[str] = []
        for mode in candidates:
            dtq, payload = _build_mode_payload(mode)
            sense = self._send_lut_raw(wid, dtq, payload)
            tried.append(f"{mode}({len(payload)}B,dtq={dtq})={sense.sense_key:02X}/{sense.asc:02X}/{sense.ascq:02X}")
            if sense.is_ok:
                self._ls5000_lut_mode = mode
                self._log_debug("send_linear_lut_ls5000", {"wid": wid, "selected": mode, "tried": tried})
                return sense
            if not (sense.sense_key == 0x05 and sense.asc == 0x24):
                self._log_debug("send_linear_lut_ls5000", {"wid": wid, "error": sense.summary_ko(), "tried": tried})
                return sense

        # Firmware rejected all 0x2A/0x03 LUT sizes with 0x05/24/00 -> bypass and use built-in linear LUT
        self._ls5000_lut_mode = "skip"
        self._log_debug("send_linear_lut_ls5000", {"wid": wid, "selected": "skip", "tried": tried})
        return decode_sense(bytes(18))

    def set_window(
        self,
        wid: int,
        x_res: int,
        y_res: int,
        x_off_mud: int,
        y_off_mud: int,
        w_mud: int,
        h_mud: int,
        bpp: int,
        scan_kind: int,
        exposure: int = 60000,
        negative: bool = False,
        skip_shading: bool = False,
        two_line: bool = False,
        three_line: bool = False,
    ) -> SenseInfo:
        """Opcode 0x24: SET WINDOW (58-byte Coolscan parameter block)."""
        buf = bytearray(58)
        buf[0:8] = b"\x00\x00\x00\x00\x00\x00\x00\x32"
        w = memoryview(buf)[8:58]
        w[0] = wid & 0xFF
        w[1] = 0x00
        struct.pack_into(">HH", w, 2, x_res, y_res)
        struct.pack_into(">IIII", w, 6, x_off_mud, y_off_mud, w_mud, h_mud)
        w[22:25] = b"\x00\x00\x00"
        w[25] = 0x05
        w[26] = self.profile.max_bits if (bpp > 8 or self.profile.model_key == "LS-9000") else 8
        w[27:40] = bytes(13)  # w[28] must be 0x00
        w[40] = 0x00
        w[41] = 0x80 | (0 if negative else 1)  # 0x81 = uninverted linear transmittance
        w[42] = scan_kind & 0xFF  # 0x01=normal, 0x20=AE, 0x40=AE_WB
        w[43] = 0x04 if (skip_shading and self.profile.model_key == "LS-9000") else 0x02
        w[44] = 0x40 if (two_line or three_line) else 0x02
        w[45] = 0xFF
        exp_val = (
            0
            if (wid == 9 or (scan_kind == 0x40 and int(exposure) == 0))
            else max(1, int(exposure))
        )
        struct.pack_into(">I", w, 46, exp_val)

        cdb = bytes([0x24, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x3A, self.profile.set_window_ctrl_byte])
        _, sense = self.transport.execute_cdb(
            cdb, direction=ScannerTransport.DIR_OUT, data_out=bytes(buf)
        )
        self._log_debug("set_window", {
            "wid": wid,
            "res": x_res,
            "x": x_off_mud,
            "y": y_off_mud,
            "w": w_mud,
            "h": h_mud,
            "bpp": bpp,
            "kind": scan_kind,
            "exp": exposure,
            "two_line": bool(two_line),
            "three_line": bool(three_line),
            "sense": sense.summary_ko(),
        })

        return sense

    def _issue_scan(self, window_ids: list[int], allow_reissue: bool = True) -> SenseInfo:
        """Opcode 0x1B: SCAN with automatic 0x09/80/06 REISSUE handling."""
        payload = bytes(window_ids)
        cdb = bytes([0x1B, 0x00, 0x00, 0x00, len(payload) & 0xFF, 0x00])
        t0 = time.perf_counter()
        _, first_sense = self.transport.execute_cdb(
            cdb, direction=ScannerTransport.DIR_OUT, data_out=payload
        )
        first_ms = (time.perf_counter() - t0) * 1000.0

        sense = first_sense
        reissued = False
        second_ms = 0.0
        if allow_reissue and sense.is_reissue:
            reissued = True
            t1 = time.perf_counter()
            _, sense = self.transport.execute_cdb(
                cdb, direction=ScannerTransport.DIR_OUT, data_out=payload
            )
            second_ms = (time.perf_counter() - t1) * 1000.0

        self._log_debug("issue_scan", {
            "model": self.profile.model_key,
            "window_ids": window_ids,
            "allow_reissue": allow_reissue,
            "first_sense": first_sense.summary_ko(),
            "first_ms": f"{first_ms:.1f}",
            "reissued": reissued,
            "second_ms": f"{second_ms:.1f}",
            "final_sense": sense.summary_ko(),
        })
        return sense

    def _read_cooperation_record_87(self) -> bytes:
        """Opcode 0x28 (DTC=0x87): Read LS-5000 cooperation / truncation record."""
        hdr_cdb = bytes([0x28, 0x00, 0x87, 0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x00])
        hdr, s_hdr = self.transport.execute_cdb(
            hdr_cdb, direction=ScannerTransport.DIR_IN, alloc_len=6
        )
        if not s_hdr.is_ok or len(hdr) < 6:
            self._log_debug("read_cooperation_87", {
                "stage": "header",
                "len": len(hdr),
                "sense": s_hdr.summary_ko(),
            })
            return bytes(hdr)
        valid_len = int.from_bytes(hdr[2:6], "big")
        if 0 < valid_len <= 256:
            total = 6 + valid_len
            full_cdb = bytes([
                0x28,
                0x00,
                0x87,
                0x00,
                0x00,
                0x00,
                (total >> 16) & 0xFF,
                (total >> 8) & 0xFF,
                total & 0xFF,
                0x00,
            ])
            full, s_full = self.transport.execute_cdb(
                full_cdb, direction=ScannerTransport.DIR_IN, alloc_len=total
            )
            self._log_debug("read_cooperation_87", {
                "stage": "full",
                "valid_len": valid_len,
                "total": total,
                "got": len(full),
                "hex": bytes(full[:36]).hex(" "),
                "sense": s_full.summary_ko(),
            })
            return bytes(full)
        return bytes(hdr)

    def _issue_scan_with_cooperation(
        self, window_ids: list[int], max_retries: int = 6
    ) -> tuple[SenseInfo, Optional[ScanTruncationInfo]]:
        """Opcode 0x1B: SCAN with 0x09/80 cooperation 0x87 truncation handshake (up to `max_retries` retries)."""
        payload = bytes(window_ids)
        cdb = bytes([0x1B, 0x00, 0x00, 0x00, len(payload) & 0xFF, 0x00])
        truncation: Optional[ScanTruncationInfo] = None
        sense = decode_sense(bytes(18))
        retries = 0
        limit = max(1, int(max_retries))
        for attempt in range(limit + 1):
            _, sense = self.transport.execute_cdb(
                cdb, direction=ScannerTransport.DIR_OUT, data_out=payload
            )
            if sense.sense_key == 0x09 and sense.asc == 0x80:
                rec = self._read_cooperation_record_87()
                parsed = parse_truncation_cooperation_record(rec)
                if parsed is not None:
                    truncation = parsed
                if attempt < limit:
                    retries = attempt + 1
                    continue
            break
        self._log_debug("issue_scan_with_cooperation", {
            "model": self.profile.model_key,
            "window_ids": window_ids,
            "retries": retries,
            "final_sense": sense.summary_ko(),
            "truncation": asdict(truncation) if truncation is not None else None,
        })
        return sense, truncation


    def _measure_ls9000_auto_exposure(
        self,
        x_off_mud: int,
        y_off_mud: int,
        w_mud: int,
        h_mud: int,
        cancel_event: Optional[threading.Event] = None,
        target_dn: float = 36000.0,
        max_exp: int = 1_400_000,
    ) -> dict[int, int]:
        """Closed-loop linear hardware AE for LS-9000 using a fast 666x333 probe."""
        t_ae = time.perf_counter()
        mud = self.profile.mud
        px = max(1, mud // max(666, int(self.profile.min_x_dpi or 666)))
        py = max(1, mud // max(333, int(self.profile.min_y_dpi or 333)))
        x_dpi = mud // px
        y_dpi = mud // py

        max_x_mud = self._ls9000_holder_x_origin_mud() + self.profile.max_x_mud
        max_y_mud = self._max_y_span_mud()
        probe_x = min(max(0, int(x_off_mud)), max(0, max_x_mud - px * 4))
        probe_w_mud = min(max(px * 4, int(w_mud)), max_x_mud - probe_x)
        lw = max(4, (probe_w_mud // px) & ~1)

        # Keep probe compact (up to 32 lines ≈ 6.1 mm) centered inside the AE ROI
        target_lh = max(8, min(32, max(8, int(h_mud) // py)))
        probe_h_mud = target_lh * py
        center_y = int(y_off_mud) + max(0, int(h_mud) // 2)
        probe_y = min(max(0, center_y - probe_h_mud // 2), max(0, max_y_mud - probe_h_mud))

        exposures = {1: 70389, 2: 60614, 3: 51989}
        eff_target_dn = max(4000.0, min(58000.0, float(target_dn)))
        min_exp = 5000
        eff_max_exp = max(min_exp, int(max_exp))
        passes = 0
        last_probe_rgb: Optional[np.ndarray] = None
        last_probe_exp: Optional[dict[int, int]] = None

        for pass_idx in range(2):
            passes = pass_idx + 1
            used_exp = dict(exposures)
            probe_rgb, _ = self._scan_single_tile(
                x_off_mud=probe_x,
                y_off_mud=probe_y,
                lw=lw,
                lh=target_lh,
                pitch=px,
                real_dpi=x_dpi,
                bit_depth=16,
                include_ir=False,
                exposures=used_exp,
                cancel_event=cancel_event,
                y_dpi=y_dpi,
                pitch_y=py,
                skip_shading=False,
            )
            last_probe_rgb = probe_rgb
            last_probe_exp = used_exp
            h_p, w_p = probe_rgb.shape[:2]
            cx0, cx1 = int(w_p * 0.15), max(int(w_p * 0.15) + 1, int(w_p * 0.85))
            roi = probe_rgb[:, cx0:cx1, :]
            p995 = [float(np.percentile(roi[..., c], 99.5)) for c in range(3)]

            next_exp: dict[int, int] = {}
            needs_refine = False
            for idx, wid in enumerate((1, 2, 3)):
                val = p995[idx]
                cur = exposures[wid]
                if val >= 62000.0:
                    est = max(min_exp, int(round(cur * 0.35)))
                    needs_refine = True
                elif val < 400.0:
                    est = min(eff_max_exp, int(round(cur * 6.0)))
                    needs_refine = True
                else:
                    ratio = eff_target_dn / max(100.0, val)
                    est = int(round(cur * ratio))
                next_exp[wid] = max(min_exp, min(eff_max_exp, est))

            exposures = next_exp
            if not needs_refine:
                break

        self._last_ls9000_ae_probe = (
            {
                "x_off_mud": probe_x,
                "y_off_mud": probe_y,
                "w_mud": lw * px,
                "h_mud": target_lh * py,
                "exposures": dict(last_probe_exp),
                "rgb": last_probe_rgb,
            }
            if last_probe_rgb is not None and last_probe_exp is not None
            else None
        )
        self._cached_exposures = dict(exposures)
        self._log_debug("measure_auto_exposure", {
            "model": self.profile.model_key,
            "mode": "ls9000_linear_probe",
            "passes": passes,
            "probe_y_mud": probe_y,
            "target_dn": eff_target_dn,
            "max_exp": eff_max_exp,
            "total_s": f"{time.perf_counter() - t_ae:.2f}",
            "exposures": exposures,
        })
        return exposures

    def measure_auto_exposure(
        self,
        x_off_mud: int,
        y_off_mud: int,
        w_mud: int,
        h_mud: int,
        real_dpi: int,
        cancel_event: Optional[threading.Event] = None,
    ) -> dict[int, int]:
        """Run AE_WB (scan_kind=0x40) on RGB windows (or linear probe on LS-9000) and read exposures."""
        try:
            if self.profile.model_key == "LS-9000":
                return self._measure_ls9000_auto_exposure(
                    x_off_mud=x_off_mud,
                    y_off_mud=y_off_mud,
                    w_mud=w_mud,
                    h_mud=h_mud,
                    cancel_event=cancel_event,
                )
            t_ae = time.perf_counter()

            def _run_ae_once(init_exp: int) -> tuple[dict[int, int], float, float]:
                def _set_ae_windows() -> None:
                    for wid in (1, 2, 3):
                        s_w = self._retry_on_sequence_error(
                            lambda w_id=wid, i_exp=init_exp: self.set_window(
                                wid=w_id,
                                x_res=real_dpi,
                                y_res=real_dpi,
                                x_off_mud=x_off_mud,
                                y_off_mud=y_off_mud,
                                w_mud=w_mud,
                                h_mud=h_mud,
                                bpp=self.profile.max_bits,
                                scan_kind=0x40,
                                exposure=i_exp,
                            ),
                            cancel_event=cancel_event,
                        )
                        if not s_w.is_ok:
                            raise self.ScannerSenseError(s_w, f"AE SET WINDOW(wid={wid}) 실패: {s_w.summary_ko()}")

                _set_ae_windows()

                t_scan = time.perf_counter()
                s_scan = self._issue_scan([1, 2, 3])
                if self._is_command_sequence_error(s_scan):
                    self._cleanup_after_abort(needs_transport_recover=False)
                    self.wait_ready(timeout_s=10.0, poll_interval_s=0.1, cancel_event=cancel_event)
                    _set_ae_windows()
                    s_scan = self._issue_scan([1, 2, 3])
                sc_s = time.perf_counter() - t_scan
                if not s_scan.is_ok and not s_scan.is_busy_warming_up:
                    raise self.ScannerSenseError(s_scan, f"자동 노출(AE) 스캔 실패: {s_scan.summary_ko()}")

                t_wait = time.perf_counter()
                self.wait_ready(timeout_s=60.0, poll_interval_s=0.05, cancel_event=cancel_event)
                wt_s = time.perf_counter() - t_wait

                res_exp: dict[int, int] = {}
                for wid in (1, 2, 3):
                    gw = self.get_window(wid)
                    exp = struct.unpack(">I", gw[54:58])[0] if len(gw) >= 58 else 60000
                    res_exp[wid] = exp if exp > 0 else 60000
                return res_exp, sc_s, wt_s

            exposures, scan_s, wait_s = _run_ae_once(50000)
            if (
                self._last_dual_high_exposures is not None
                and exposures == self._last_dual_high_exposures
            ):
                exposures_retry, scan_s_r, wait_s_r = _run_ae_once(0)
                scan_s += scan_s_r
                wait_s += wait_s_r
                if exposures_retry == self._last_dual_high_exposures:
                    fallback_exp = (
                        dict(self._last_dual_base_exposures)
                        if self._last_dual_base_exposures
                        else dict(self.SLIDE_FIXED_EXPOSURES)
                    )
                    self._log_debug("measure_auto_exposure_stale_latch_fallback", {
                        "model": self.profile.model_key,
                        "dpi": real_dpi,
                        "stale_exposures": exposures_retry,
                        "fallback_exposures": fallback_exp,
                    })
                    exposures = fallback_exp
                else:
                    exposures = exposures_retry
            self._cached_exposures = exposures
            self._log_debug("measure_auto_exposure", {
                "model": self.profile.model_key,
                "dpi": real_dpi,
                "scan_s": f"{scan_s:.2f}",
                "wait_s": f"{wait_s:.2f}",
                "total_s": f"{time.perf_counter() - t_ae:.2f}",
                "exposures": exposures,
            })
            return exposures
        except BaseException as exc:
            needs_rec = isinstance(exc, TransportError) or isinstance(exc.__cause__, TransportError)
            self._cleanup_after_abort(needs_transport_recover=needs_rec)
            if self._is_cancel_exception(exc, cancel_event) and not isinstance(exc, InterruptedError):
                raise InterruptedError("사용자 요청으로 자동 노출(AE) 측정이 중단되었습니다.") from exc
            raise

    @staticmethod
    def _is_end_of_film_sense(sense: SenseInfo) -> bool:
        return (
            (sense.sense_key == 0x02 and sense.asc == 0x3A)
            or (sense.sense_key == 0x09 and sense.asc == 0x80 and sense.ascq in (0x01, 0x02))
            or (sense.sense_key == 0x03 and sense.asc == 0x3B and sense.ascq in (0x00, 0x0E))
        )

    def _read_scan_lines_28_two_line(
        self,
        *,
        lw: int,
        lh: int,
        n_colors: int,
        bytes_per_pixel: int,
        shift_bits: int,
        padded_line_bytes: int,
        truncation: Optional[ScanTruncationInfo],
        include_ir: bool,
        cancel_event: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> tuple[np.ndarray, Optional[np.ndarray], dict]:
        """Read LS-5000 4000 DPI 2-line interleaved pair chunks via READ(0x28) and trim to `lh`."""
        raw_1line_bytes = n_colors * lw * bytes_per_pixel
        first_pad, wire_pair_bytes, lines_first, lines_last, total_pairs = compute_two_line_wire_geometry(
            raw_1line_bytes, padded_line_bytes, lh, truncation
        )
        pairs_per_chunk = max(1, min(16, 524_288 // max(1, wire_pair_bytes)))

        rgb_buf = np.zeros((total_pairs * 2, lw, 3), dtype=np.uint16)
        ir_buf = np.zeros((total_pairs * 2, lw), dtype=np.uint16) if include_ir else None

        pair = 0
        last_cb_t = 0.0
        n_reads = 0
        n_busy_retries = 0
        first_read_len: Optional[int] = None
        first_xfer_in: Optional[int] = None
        fallback_reason: Optional[str] = None

        while pair < total_pairs:
            if cancel_event and cancel_event.is_set():
                try:
                    self.abort()
                except Exception:
                    pass
                raise InterruptedError("사용자 요청으로 스캔이 취소되었습니다.")

            n_pairs = min(pairs_per_chunk, total_pairs - pair)
            xfer_in = n_pairs * wire_pair_bytes
            cdb_rd = bytes([
                0x28,
                0x00,
                0x00,
                0x00,
                0x00,
                0x00,
                (xfer_in >> 16) & 0xFF,
                (xfer_in >> 8) & 0xFF,
                xfer_in & 0xFF,
                0x00,
            ])

            retry_with_smaller_chunk = False
            while True:
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("사용자 요청으로 스캔이 취소되었습니다.")
                try:
                    raw, sr = self.transport.execute_cdb(
                        cdb_rd,
                        direction=ScannerTransport.DIR_IN,
                        alloc_len=xfer_in,
                        chunk_size=max(65536, xfer_in),
                    )
                except TransportError as exc:
                    if self._is_cancel_exception(exc, cancel_event):
                        raise InterruptedError("사용자 요청으로 스캔이 취소되었습니다.") from exc
                    raise
                if sr.is_busy_warming_up:
                    n_busy_retries += 1
                    self.wait_ready(timeout_s=60.0, poll_interval_s=0.001, cancel_event=cancel_event)
                    continue
                if not sr.is_ok:
                    if pair == 0 and pairs_per_chunk > 1 and sr.sense_key == 0x05 and sr.asc == 0x24:
                        fallback_reason = f"sense_{sr.sense_key:02X}_{sr.asc:02X}_{sr.ascq:02X}"
                        pairs_per_chunk = max(1, n_pairs // 2)
                        retry_with_smaller_chunk = True
                        break
                    raise self.ScannerSenseError(
                        sr, f"2라인 영상 수신(pair={pair}/{total_pairs}) 실패: {sr.summary_ko()}"
                    )
                if len(raw) == 0:
                    raise TransportError(f"2라인 영상 수신(pair={pair}/{total_pairs}) 데이터 없음 (0B)")
                n_reads += 1
                if first_read_len is None:
                    first_read_len = len(raw)
                    first_xfer_in = xfer_in
                break

            if retry_with_smaller_chunk:
                continue

            if len(raw) < xfer_in and n_pairs > 1:
                got_pairs = len(raw) // wire_pair_bytes
                if got_pairs >= 1:
                    n_pairs = got_pairs
                    xfer_in = n_pairs * wire_pair_bytes
                    if got_pairs < pairs_per_chunk:
                        fallback_reason = f"short_read_{len(raw)}B_clamped_to_{got_pairs}P"
                        pairs_per_chunk = got_pairs
                else:
                    fallback_reason = f"short_read_{len(raw)}B_lt_1pair"
                    pairs_per_chunk = 1
                    continue

            unpack_read28_two_line_pairs_into_16(
                raw=raw[:xfer_in],
                lw=lw,
                n_colors=n_colors,
                bytes_per_pixel=bytes_per_pixel,
                shift_bits=shift_bits,
                wire_pair_bytes=wire_pair_bytes,
                first_pad=first_pad,
                n_pairs=n_pairs,
                rgb_out=rgb_buf,
                pair_offset=pair,
                ir_out=ir_buf,
            )

            pair += n_pairs
            if progress_cb:
                now_t = time.perf_counter()
                if pair >= total_pairs or (now_t - last_cb_t) >= 0.08:
                    last_cb_t = now_t
                    done_lines = min(lh, max(0, pair * 2 - lines_first))
                    progress_cb(min(1.0, pair / max(1, total_pairs)), f"2라인 수신 중 ({done_lines}/{lh})")

        rgb, ir = trim_two_line_buffers(rgb_buf, ir_buf, lh=lh, lines_first=lines_first)
        return rgb, ir, {
            "two_line": True,
            "first_pad": first_pad,
            "wire_pair_bytes": wire_pair_bytes,
            "lines_first": lines_first,
            "lines_last": lines_last,
            "total_pairs": total_pairs,
            "pairs_per_chunk": pairs_per_chunk,
            "n_reads": n_reads,
            "busy_retries": n_busy_retries,
            "first_read_len": first_read_len,
            "first_xfer_in": first_xfer_in,
            "fallback": fallback_reason,
        }

    def _read_scan_lines_28_three_line(
        self,
        *,
        wire_lw: int,
        out_lw: int,
        wire_lh: int,
        out_lh: int,
        gap: int,
        n_colors: int,
        bytes_per_pixel: int,
        shift_bits: int,
        truncation: Optional[ScanTruncationInfo],
        include_ir: bool,
        cancel_event: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> tuple[np.ndarray, Optional[np.ndarray], dict]:
        """Read LS-9000 3-line interleaved CCD step chunks via READ(0x28), trim, and flatten 3-CCD gains."""
        eff_wire_lh = int(wire_lh) if int(wire_lh) > 0 else int(out_lh)
        target_lh = min(int(out_lh), eff_wire_lh) if int(out_lh) > 0 else eff_wire_lh
        raw_1line_bytes = n_colors * wire_lw * bytes_per_pixel
        first_pad, wire_step_bytes, lines_first, lines_last, total_steps = compute_three_line_wire_geometry(
            raw_1line_bytes=raw_1line_bytes,
            lh=eff_wire_lh,
            gap=gap,
            truncation=truncation,
        )
        steps_per_chunk = max(1, min(16, 524_288 // max(1, wire_step_bytes)))
        g = max(1, int(gap))
        n_bands = (total_steps + g - 1) // g if total_steps > 0 else 0
        buf_rows = max(n_bands * 3 * g, target_lh + int(lines_first))

        rgb_buf = np.zeros((buf_rows, out_lw, 3), dtype=np.uint16)
        ir_buf = np.zeros((buf_rows, out_lw), dtype=np.uint16) if include_ir else None

        step = 0
        last_cb_t = 0.0
        n_reads = 0
        n_busy_retries = 0
        first_read_len: Optional[int] = None
        first_xfer_in: Optional[int] = None
        fallback_reason: Optional[str] = None

        while step < total_steps:
            if cancel_event and cancel_event.is_set():
                try:
                    self.abort()
                except Exception:
                    pass
                raise InterruptedError("사용자 요청으로 스캔이 취소되었습니다.")

            n_steps = min(steps_per_chunk, total_steps - step)
            xfer_in = n_steps * wire_step_bytes
            cdb_rd = bytes([
                0x28,
                0x00,
                0x00,
                0x00,
                0x00,
                0x00,
                (xfer_in >> 16) & 0xFF,
                (xfer_in >> 8) & 0xFF,
                xfer_in & 0xFF,
                0x00,
            ])

            retry_with_smaller_chunk = False
            while True:
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("사용자 요청으로 스캔이 취소되었습니다.")
                try:
                    raw, sr = self.transport.execute_cdb(
                        cdb_rd,
                        direction=ScannerTransport.DIR_IN,
                        alloc_len=xfer_in,
                        chunk_size=max(65536, xfer_in),
                    )
                except TransportError as exc:
                    if self._is_cancel_exception(exc, cancel_event):
                        raise InterruptedError("사용자 요청으로 스캔이 취소되었습니다.") from exc
                    raise
                if sr.is_busy_warming_up:
                    n_busy_retries += 1
                    self.wait_ready(timeout_s=60.0, poll_interval_s=0.001, cancel_event=cancel_event)
                    continue
                if not sr.is_ok:
                    if step == 0 and steps_per_chunk > 1 and sr.sense_key == 0x05 and sr.asc == 0x24:
                        fallback_reason = f"sense_{sr.sense_key:02X}_{sr.asc:02X}_{sr.ascq:02X}"
                        steps_per_chunk = max(1, n_steps // 2)
                        retry_with_smaller_chunk = True
                        break
                    raise self.ScannerSenseError(
                        sr, f"3라인 영상 수신(step={step}/{total_steps}) 실패: {sr.summary_ko()}"
                    )
                if len(raw) == 0:
                    raise TransportError(f"3라인 영상 수신(step={step}/{total_steps}) 데이터 없음 (0B)")
                n_reads += 1
                if first_read_len is None:
                    first_read_len = len(raw)
                    first_xfer_in = xfer_in
                break

            if retry_with_smaller_chunk:
                continue

            if len(raw) < xfer_in and n_steps > 1:
                got_steps = len(raw) // wire_step_bytes
                if got_steps >= 1:
                    n_steps = got_steps
                    xfer_in = n_steps * wire_step_bytes
                    if got_steps < steps_per_chunk:
                        fallback_reason = f"short_read_{len(raw)}B_clamped_to_{got_steps}S"
                        steps_per_chunk = got_steps
                else:
                    fallback_reason = f"short_read_{len(raw)}B_lt_1step"
                    steps_per_chunk = 1
                    continue

            unpack_read28_ls9000_three_line_steps_into_16(
                raw=raw[:xfer_in],
                wire_lw=wire_lw,
                out_lw=out_lw,
                n_colors=n_colors,
                bytes_per_pixel=bytes_per_pixel,
                shift_bits=shift_bits,
                wire_step_bytes=wire_step_bytes,
                first_pad=first_pad,
                n_steps=n_steps,
                gap=g,
                rgb_out=rgb_buf,
                step_offset=step,
                ir_out=ir_buf,
            )

            step += n_steps
            if progress_cb:
                now_t = time.perf_counter()
                if step >= total_steps or (now_t - last_cb_t) >= 0.08:
                    last_cb_t = now_t
                    done_lines = min(target_lh, max(0, step * 3 - lines_first))
                    progress_cb(min(1.0, step / max(1, total_steps)), f"3라인 수신 중 ({done_lines}/{target_lh})")

        rgb, ir = trim_three_line_buffers(rgb_buf, ir_buf, lh=target_lh, lines_first=lines_first)
        rgb, ir, bal_diag = balance_ls9000_three_line_gains(
            rgb, gap=g, ir=ir, lines_first=lines_first
        )
        return rgb, ir, {
            "three_line": True,
            "gap": g,
            "wire_lw": wire_lw,
            "wire_lh": eff_wire_lh,
            "out_lh": target_lh,
            "x_bin": max(1, wire_lw // max(1, out_lw)),
            "first_pad": first_pad,
            "wire_step_bytes": wire_step_bytes,
            "lines_first": lines_first,
            "lines_last": lines_last,
            "total_steps": total_steps,
            "steps_per_chunk": steps_per_chunk,
            "n_reads": n_reads,
            "busy_retries": n_busy_retries,
            "first_read_len": first_read_len,
            "first_xfer_in": first_xfer_in,
            "fallback": fallback_reason,
            "gain_balance": bal_diag,
        }

    def _scan_single_tile(
        self,
        x_off_mud: int,
        y_off_mud: int,
        lw: int,
        lh: int,
        pitch: int,
        real_dpi: int,
        bit_depth: int,
        include_ir: bool,
        exposures: dict[int, int],
        cancel_event: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
        y_dpi: Optional[int] = None,
        pitch_y: Optional[int] = None,
        skip_shading: bool = False,
        skip_get_window: bool = False,
        skip_lut: bool = False,
        scan_kind: int = 0x01,
        timing_out: Optional[dict[str, float]] = None,
        two_line: bool = False,
        three_line: bool = False,
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Execute LUT -> SET WINDOW -> GET WINDOW -> SCAN -> line READ(0x28) for one tile."""
        t_tile0 = time.perf_counter()
        eff_y_dpi = int(y_dpi) if y_dpi is not None else int(real_dpi)
        eff_pitch_y = int(pitch_y) if pitch_y is not None else int(pitch)
        hw_16bit = (bit_depth > 8) or (self.profile.model_key == "LS-9000")
        if not hw_16bit and (lw & 1) and lw > 2:
            lw -= 1
        rw = lw * pitch
        rh = lh * eff_pitch_y
        if three_line:
            # LS-9000 3-line hardware rounds window height down to a 36-MUD band multiple.
            # Round UP within slot_max_h_mud (13,176 = 366*36) so requested frame height is
            # never truncated, then trust GET WINDOW(1) for exact wire_lh and trim back to lh.
            band_mud = LS9000_THREE_LINE_BAND_MUD
            rh_aligned = ((rh + band_mud - 1) // band_mud) * band_mud
            max_band_mud = (self.profile.slot_max_h_mud // band_mud) * band_mud
            rh = min(max_band_mud, rh_aligned)
        window_ids = [1, 2, 3] + ([9] if include_ir else [])

        self.wait_ready(timeout_s=30.0, poll_interval_s=0.005, cancel_event=cancel_event)
        t_after_ready = time.perf_counter()

        for wid in window_ids:
            if not skip_lut:
                s_lut = self.send_linear_lut(wid, bit_depth=bit_depth)
                if not s_lut.is_ok:
                    raise self.ScannerSenseError(s_lut, f"SEND LUT(wid={wid}) 실패: {s_lut.summary_ko()}")
            s_win = self.set_window(
                wid=wid,
                x_res=real_dpi,
                y_res=eff_y_dpi,
                x_off_mud=x_off_mud,
                y_off_mud=y_off_mud,
                w_mud=rw,
                h_mud=rh,
                bpp=self.profile.max_bits if hw_16bit else bit_depth,
                scan_kind=scan_kind,
                exposure=exposures.get(wid, 0),
                skip_shading=skip_shading,
                two_line=two_line,
                three_line=three_line,
            )
            if not s_win.is_ok and not (three_line and s_win.sense_key == 0x01):
                raise self.ScannerSenseError(s_win, f"SET WINDOW(wid={wid}) 실패: {s_win.summary_ko()}")

        # LS-50/LS-5000 verifies (1, 2, 3); LS-4000 can verify active windows per profile.
        # On LS-9000 3-line scans, always read GET WINDOW(1) to sync exact hardware wire width/height.
        gw1_info = ""
        wire_lw = (lw * pitch) if three_line else lw
        eff_out_lw = lw
        wire_lh = (rh // eff_pitch_y) if three_line else lh
        if not skip_get_window or three_line:
            gw_ids = window_ids if self.profile.get_window_includes_ir else [1, 2, 3]
            gw1 = b""
            for wid in gw_ids:
                gw = self.get_window(wid)
                if wid == 1 and isinstance(gw, (bytes, bytearray)):
                    gw1 = bytes(gw)
            if len(gw1) >= 30:
                gx_res, gy_res = struct.unpack_from(">HH", gw1, 10)
                gx_off, gy_off, gw_mud, gh_mud = struct.unpack_from(">IIII", gw1, 14)
                gw1_info = f"res={gx_res}x{gy_res}, off=({gx_off},{gy_off}), size=({gw_mud}x{gh_mud})"
                if three_line and gw_mud > 0:
                    # Real LS-9000 3-line mode (w[44]=0x40) ALWAYS streams full 4000 DPI
                    # optical width (gw_mud pixels per color-line) on the wire even when
                    # GET WINDOW(1) reports sub-optical gx_res (2000/1333/1000/666 DPI).
                    if gw_mud >= lw:
                        wire_lw = int(gw_mud)
                        if pitch > 1 and wire_lw < lw * pitch:
                            eff_out_lw = max(1, wire_lw // pitch)
                if three_line and gy_res > 0 and gh_mud > 0:
                    gw_py = max(1, self.profile.mud // gy_res)
                    synced_h = gh_mud // gw_py
                    if synced_h > 0:
                        wire_lh = int(synced_h)
        t_after_cmd = time.perf_counter()

        truncation: Optional[ScanTruncationInfo] = None
        if two_line or three_line:
            s_scan, truncation = self._issue_scan_with_cooperation(window_ids, max_retries=6)
        else:
            s_scan = self._issue_scan(window_ids)
        if not s_scan.is_ok and not s_scan.is_busy_warming_up:
            raise self.ScannerSenseError(s_scan, f"SCAN(0x1B) 실패: {s_scan.summary_ko()}")
        t_after_scan = time.perf_counter()

        # Wait once after SCAN so carriage reaches start; poll at 5ms to minimize inter-pass dead time
        self.wait_ready(timeout_s=60.0, poll_interval_s=0.005, cancel_event=cancel_event)
        t_after_seek = time.perf_counter()

        bytes_per_pixel = 2 if hw_16bit else 1
        n_colors = len(window_ids)
        line_bytes = n_colors * lw * bytes_per_pixel
        # LS-50 / LS-5000 USB ASIC pads each scanline individually to a 512-byte multiple;
        # LS-5000 ED supports multi-line READ(0x28) up to 128 KB (N * padded_line_bytes) with auto-fallback;
        # LS-4000 FireWire uses multi-line READ(0x28) up to 64 KB without 512B padding.
        if self.profile.use_usb_512_block_padding:
            padded_line_bytes = ((line_bytes + 511) // 512) * 512
        else:
            padded_line_bytes = line_bytes

        shift_bits = max(0, 16 - self.profile.max_bits)
        t_read_start = time.perf_counter()
        if three_line:
            gap = ls9000_three_line_gap(pitch) or 1
            rgb, ir, tl3_meta = self._read_scan_lines_28_three_line(
                wire_lw=wire_lw,
                out_lw=eff_out_lw,
                wire_lh=wire_lh,
                out_lh=lh,
                gap=gap,
                n_colors=n_colors,
                bytes_per_pixel=bytes_per_pixel,
                shift_bits=shift_bits,
                truncation=truncation,
                include_ir=include_ir,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
            )
            read_s = time.perf_counter() - t_read_start
            if timing_out is not None:
                timing_out.update({
                    "pre_ready_s": round(t_after_ready - t_tile0, 3),
                    "cmd_s": round(t_after_cmd - t_after_ready, 3),
                    "scan_cmd_s": round(t_after_scan - t_after_cmd, 3),
                    "seek_s": round(t_after_seek - t_after_scan, 3),
                    "read_s": round(read_s, 3),
                    "total_s": round(time.perf_counter() - t_tile0, 3),
                })
            self._log_debug("scan_single_tile_perf", {
                "model": self.profile.model_key,
                "dpi": real_dpi,
                "gw1": gw1_info,
                "lh": lh,
                "lw": lw,
                "channels": n_colors,
                "line_bytes": line_bytes,
                "padded_line_bytes": padded_line_bytes,
                **tl3_meta,
                "read_s": f"{read_s:.2f}",
                "ms_per_line": f"{(read_s * 1000.0 / max(1, lh)):.2f}",
            })
            if bit_depth <= 8 and rgb.dtype == np.uint16:
                rgb = np.ascontiguousarray((rgb >> 8).astype(np.uint8))
                if ir is not None and ir.dtype == np.uint16:
                    ir = np.ascontiguousarray((ir >> 8).astype(np.uint8))
            return rgb, ir
        if two_line:
            rgb, ir, tl_meta = self._read_scan_lines_28_two_line(
                lw=lw,
                lh=lh,
                n_colors=n_colors,
                bytes_per_pixel=bytes_per_pixel,
                shift_bits=shift_bits,
                padded_line_bytes=padded_line_bytes,
                truncation=truncation,
                include_ir=include_ir,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
            )
            read_s = time.perf_counter() - t_read_start
            if timing_out is not None:
                timing_out.update({
                    "pre_ready_s": round(t_after_ready - t_tile0, 3),
                    "cmd_s": round(t_after_cmd - t_after_ready, 3),
                    "scan_cmd_s": round(t_after_scan - t_after_cmd, 3),
                    "seek_s": round(t_after_seek - t_after_scan, 3),
                    "read_s": round(read_s, 3),
                    "total_s": round(time.perf_counter() - t_tile0, 3),
                })
            self._log_debug("scan_single_tile_perf", {
                "model": self.profile.model_key,
                "dpi": real_dpi,
                "gw1": gw1_info,
                "lh": lh,
                "lw": lw,
                "channels": n_colors,
                "line_bytes": line_bytes,
                "padded_line_bytes": padded_line_bytes,
                **tl_meta,
                "read_s": f"{read_s:.2f}",
                "ms_per_line": f"{(read_s * 1000.0 / max(1, lh)):.2f}",
            })
            if bit_depth <= 8 and rgb.dtype == np.uint16:
                rgb = np.ascontiguousarray((rgb >> 8).astype(np.uint8))
                if ir is not None and ir.dtype == np.uint16:
                    ir = np.ascontiguousarray((ir >> 8).astype(np.uint8))
            return rgb, ir

        if self.profile.model_key == "LS-5000":
            lines_per_chunk = max(1, min(32, 131072 // max(1, padded_line_bytes)))
        elif self.profile.use_usb_512_block_padding:
            lines_per_chunk = 1
        else:
            lines_per_chunk = max(1, min(32, 65536 // max(1, line_bytes)))

        rgb = np.zeros((lh, lw, 3), dtype=np.uint16 if bytes_per_pixel == 2 else np.uint8)
        ir = (
            np.zeros((lh, lw), dtype=np.uint16 if bytes_per_pixel == 2 else np.uint8)
            if include_ir
            else None
        )

        y = 0
        last_cb_t = 0.0
        n_reads = 0
        n_busy_retries = 0
        first_read_len: Optional[int] = None
        first_xfer_in: Optional[int] = None
        first_pad_hex: Optional[str] = None
        fallback_reason: Optional[str] = None
        while y < lh:
            if cancel_event and cancel_event.is_set():
                try:
                    self.abort()
                except Exception:
                    pass
                raise InterruptedError("사용자 요청으로 스캔이 취소되었습니다.")

            n_lines = min(lines_per_chunk, lh - y)
            xfer_in = n_lines * padded_line_bytes

            cdb_rd = bytes([
                0x28,
                0x00,
                0x00,
                0x00,
                0x00,
                0x00,
                (xfer_in >> 16) & 0xFF,
                (xfer_in >> 8) & 0xFF,
                xfer_in & 0xFF,
                0x00,
            ])

            retry_with_smaller_chunk = False
            while True:
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("사용자 요청으로 스캔이 취소되었습니다.")
                try:
                    raw, sr = self.transport.execute_cdb(
                        cdb_rd,
                        direction=ScannerTransport.DIR_IN,
                        alloc_len=xfer_in,
                        chunk_size=max(65536, xfer_in),
                    )
                except TransportError as exc:
                    if self._is_cancel_exception(exc, cancel_event):
                        raise InterruptedError("사용자 요청으로 스캔이 취소되었습니다.") from exc
                    raise
                if sr.is_busy_warming_up:
                    n_busy_retries += 1
                    self.wait_ready(timeout_s=60.0, poll_interval_s=0.001, cancel_event=cancel_event)
                    continue
                if not sr.is_ok:
                    if (
                        self.profile.model_key == "LS-5000"
                        and lines_per_chunk > 1
                        and y == 0
                        and sr.sense_key == 0x05
                        and sr.asc == 0x24
                    ):
                        fallback_reason = f"sense_{sr.sense_key:02X}_{sr.asc:02X}_{sr.ascq:02X}"
                        lines_per_chunk = 1
                        retry_with_smaller_chunk = True
                        break
                    raise self.ScannerSenseError(sr, f"영상 라인 수신(y={y}/{lh}) 실패: {sr.summary_ko()}")
                if len(raw) == 0:
                    raise TransportError(f"영상 라인 수신(y={y}/{lh}) 데이터 없음 (0B)")
                n_reads += 1
                if first_read_len is None:
                    first_read_len = len(raw)
                    first_xfer_in = xfer_in
                    if padded_line_bytes > line_bytes and len(raw) >= padded_line_bytes:
                        first_pad_hex = raw[line_bytes : min(padded_line_bytes, line_bytes + 16)].hex(" ")
                break

            if retry_with_smaller_chunk:
                continue

            if len(raw) < xfer_in and n_lines > 1:
                got_lines = len(raw) // padded_line_bytes
                if got_lines >= 1:
                    n_lines = got_lines
                    xfer_in = n_lines * padded_line_bytes
                    if got_lines < lines_per_chunk:
                        fallback_reason = f"short_read_{len(raw)}B_clamped_to_{got_lines}L"
                        lines_per_chunk = got_lines
                elif self.profile.model_key == "LS-5000":
                    fallback_reason = f"short_read_{len(raw)}B_lt_1line"
                    lines_per_chunk = 1
                    continue

            raw_chunk = raw[:xfer_in]
            if len(raw_chunk) < xfer_in:
                raw_chunk = raw_chunk + bytes(xfer_in - len(raw_chunk))

            if padded_line_bytes != line_bytes:
                valid_u8 = np.ascontiguousarray(
                    np.frombuffer(raw_chunk, dtype=np.uint8)
                    .reshape(n_lines, padded_line_bytes)[:, :line_bytes]
                )
            else:
                valid_u8 = np.frombuffer(raw_chunk, dtype=np.uint8)

            if bytes_per_pixel == 2:
                block = valid_u8.view(">u2").reshape(n_lines, n_colors, lw)
                if shift_bits:
                    block = block.astype(np.uint16) << shift_bits
                rgb[y : y + n_lines, :, :] = block[:, :3, ::-1].transpose(0, 2, 1)
                if ir is not None:
                    ir[y : y + n_lines, :] = block[:, 3, ::-1]
            else:
                block = valid_u8.reshape(n_lines, n_colors, lw)
                rgb[y : y + n_lines, :, :] = block[:, :3, ::-1].transpose(0, 2, 1)
                if ir is not None:
                    ir[y : y + n_lines, :] = block[:, 3, ::-1]

            y += n_lines
            if progress_cb:
                now_t = time.perf_counter()
                if y >= lh or (now_t - last_cb_t) >= 0.08:
                    last_cb_t = now_t
                    progress_cb(y / lh, f"라인 수신 중 ({y}/{lh})")

        read_s = time.perf_counter() - t_read_start
        if timing_out is not None:
            timing_out.update({
                "pre_ready_s": round(t_after_ready - t_tile0, 3),
                "cmd_s": round(t_after_cmd - t_after_ready, 3),
                "scan_cmd_s": round(t_after_scan - t_after_cmd, 3),
                "seek_s": round(t_after_seek - t_after_scan, 3),
                "read_s": round(read_s, 3),
                "total_s": round(time.perf_counter() - t_tile0, 3),
            })
        self._log_debug("scan_single_tile_perf", {
            "model": self.profile.model_key,
            "dpi": real_dpi,
            "gw1": gw1_info,
            "lh": lh,
            "lw": lw,
            "channels": n_colors,
            "line_bytes": line_bytes,
            "padded_line_bytes": padded_line_bytes,
            "lines_per_chunk": lines_per_chunk,
            "n_reads": n_reads,
            "busy_retries": n_busy_retries,
            "first_read_len": first_read_len,
            "first_xfer_in": first_xfer_in,
            "first_pad_hex": first_pad_hex,
            "fallback": fallback_reason,
            "read_s": f"{read_s:.2f}",
            "ms_per_line": f"{(read_s * 1000.0 / max(1, lh)):.2f}",
        })

        if hw_16bit and bit_depth <= 8:
            rgb = np.ascontiguousarray((rgb >> 8).astype(np.uint8))
            if ir is not None:
                ir = np.ascontiguousarray((ir >> 8).astype(np.uint8))

        return rgb, ir



    def _compute_window_geometry(
        self,
        x_mm: float,
        y_mm: float,
        w_mm: float,
        h_mm: float,
        dpi: int,
    ) -> tuple[int, int, int, int, int, int]:
        """Compute snapped optical divisor geometry in active profile MUD units (with X mirror)."""
        mud = self.profile.mud
        max_x_mud = self.profile.max_x_mud
        min_dpi = max(100, int(getattr(self.profile, "min_x_dpi", 100) or 100))
        pitch = max(1, mud // max(min_dpi, int(dpi)))
        real_dpi = mud // pitch

        ccd_w_mm = self.max_x_mm
        x_origin_mud = self._ls9000_holder_x_origin_mud()
        hw_x_mm = max(0.0, ccd_w_mm - (x_mm + w_mm))
        rel_x_off = min(max_x_mud - 4, max(0, int(round(hw_x_mm * mud / 25.4))))
        x_off_mud = x_origin_mud + rel_x_off
        max_w_mud = max_x_mud - rel_x_off
        req_w_mud = min(max_w_mud, max(16, int(round(w_mm * mud / 25.4))))

        # Force even logical_width so 8-bit odd_padding is always 0
        lw = max(2, (req_w_mud // pitch) & ~1)
        if lw * pitch > max_w_mud and lw >= 4:
            lw -= 2

        y_off_mud = max(0, int(round(y_mm * mud / 25.4)))
        h_mud = max(16, int(round(h_mm * mud / 25.4)))
        return pitch, real_dpi, x_off_mud, y_off_mud, lw, h_mud

    @staticmethod
    def _build_ls4000_tile_boundaries(
        hw_y_start_mud: int,
        tile_h_mud: int,
        max_slots: int,
        slot_pitch_mud: int,
    ) -> Optional[list[tuple[int, int]]]:
        """Build shifted monotonic SA-21 boundaries anchoring an active slot origin at hw_y_start_mud."""
        if max_slots <= 1:
            return None
        y0 = max(0, int(hw_y_start_mud))
        slot_idx = min(max_slots - 1, y0 // slot_pitch_mud)
        max_end = max_slots * slot_pitch_mud - 1
        base = max(0, y0 - slot_idx * slot_pitch_mud)
        if base <= 2500 or slot_idx >= max_slots - 1:
            return [
                (base + i * slot_pitch_mud, min(max_end, base + (i + 1) * slot_pitch_mud - 1))
                for i in range(max_slots)
            ]

        target_slot = min(max_slots - 1, max(1, (y0 + slot_pitch_mud - 1) // slot_pitch_mud))
        starts = [0]
        for i in range(1, target_slot):
            s_i = (y0 * i) // target_slot
            s_i = max(starts[-1] + 7, min(y0 - 7 * (target_slot - i), s_i))
            starts.append(s_i)
        starts.append(min(y0, max_end - (max_slots - 1 - target_slot) * 7))
        for j in range(target_slot + 1, max_slots):
            rem_slots = max_slots - 1 - j
            s_j = min(max_end - rem_slots * 7, starts[-1] + slot_pitch_mud)
            s_j = max(starts[-1] + 7, s_j)
            starts.append(s_j)

        ranges: list[tuple[int, int]] = []
        for i in range(len(starts) - 1):
            ranges.append((starts[i], starts[i + 1] - 1))
        ranges.append((starts[-1], min(max_end, starts[-1] + slot_pitch_mud - 1)))
        return ranges

    def _apply_tile_transport_boundaries(
        self,
        hw_y_start_mud: int,
        tile_h_mud: int,
        cancel_event: Optional[threading.Event] = None,
    ) -> list[int]:
        """Configure SA-21 slot boundaries (0x88) and frame table (0x8F) for a given hardware Y window."""
        if self.is_single_slide_adapter:
            y0 = max(0, int(hw_y_start_mud))
            self._log_debug("apply_tile_boundaries", {
                "model": self.profile.model_key,
                "adapter": self.display_adapter_name(),
                "hw_y_start_mud": y0,
                "tile_h_mud": tile_h_mud,
                "skipped": "MA-21",
            })
            return [y0]
        if self.profile.model_key == "LS-9000":
            # LS-9000 SL-1 motorized holder addresses full Y travel directly in SET WINDOW without 0x88/0x8F
            return [max(0, int(hw_y_start_mud))]
        ls5000_non_uniform_oversized = False
        if self.profile.model_key in ("LS-50", "LS-5000"):
            max_base_mud = (
                self.LS5000_MAX_BASE_MUD if self.profile.model_key == "LS-5000" else self.LS50_MAX_BASE_MUD
            )
            custom_ranges: Optional[list[tuple[int, int]]] = self._build_ls50_frame_table(
                hw_y_start_mud,
                self.profile.max_slots,
                self.profile.slot_pitch_mud,
                max_base_mud=max_base_mud,
            )
            if self.profile.model_key == "LS-5000" and custom_ranges is not None:
                ls5000_non_uniform_oversized = any(
                    (y1 - y0 + 1) > self.profile.slot_pitch_mud for y0, y1 in custom_ranges
                )
        else:
            custom_ranges = self._build_ls4000_tile_boundaries(
                hw_y_start_mud,
                tile_h_mud,
                self.profile.max_slots,
                self.profile.slot_pitch_mud,
            )

        def _commit_ranges(
            target_ranges: Optional[list[tuple[int, int]]],
        ) -> tuple[list[int], SenseInfo, Optional[SenseInfo]]:
            def _send_bd() -> SenseInfo:
                if target_ranges is None:
                    return self.set_strip_boundaries(
                        n_frames=self.profile.max_slots,
                        frame_step_mud=self.profile.slot_pitch_mud,
                        max_x_mud=self.profile.max_x_mud,
                        base_offset_mud=0,
                    )
                return self.set_strip_boundaries(
                    max_x_mud=self.profile.max_x_mud,
                    frame_ranges_mud=target_ranges,
                )

            cur_starts = (
                [i * self.profile.slot_pitch_mud for i in range(self.profile.max_slots)]
                if target_ranges is None
                else [y0 for y0, _ in target_ranges]
            )
            s_bd_cur = self._retry_on_ua(_send_bd)
            if not s_bd_cur.is_ok:
                try:
                    self.abort()
                    self.wait_ready(timeout_s=10.0, poll_interval_s=0.1, cancel_event=cancel_event)
                except InterruptedError:
                    raise
                except Exception:
                    pass
                s_bd_cur = self._retry_on_ua(_send_bd)
            if not s_bd_cur.is_ok:
                return cur_starts, s_bd_cur, None

            s_8f_cur = self._retry_on_ua(lambda: self.set_frame_table_8f(cur_starts))
            if not s_8f_cur.is_ok:
                try:
                    self.abort()
                    self.wait_ready(timeout_s=10.0, poll_interval_s=0.1, cancel_event=cancel_event)
                except InterruptedError:
                    raise
                except Exception:
                    pass
                s_8f_cur = self._retry_on_ua(lambda: self.set_frame_table_8f(cur_starts))
            return cur_starts, s_bd_cur, s_8f_cur

        try:
            starts, s_bd, s_8f = _commit_ranges(custom_ranges)
        except InterruptedError:
            raise
        except Exception as exc:
            if not ls5000_non_uniform_oversized:
                raise
            starts, s_bd, s_8f = [], SenseInfo(b"", 0x02, 0x05, 0x24, 0x00), None
            self._log_debug("apply_tile_boundaries_fallback_exc", {
                "model": self.profile.model_key,
                "hw_y_start_mud": hw_y_start_mud,
                "error": repr(exc),
            })

        if ls5000_non_uniform_oversized and (not s_bd.is_ok or s_8f is None or not s_8f.is_ok):
            fb_base = self.LS5000_MAX_BASE_MUD
            fallback_ranges = [
                (fb_base + i * self.profile.slot_pitch_mud, fb_base + (i + 1) * self.profile.slot_pitch_mud - 1)
                for i in range(self.profile.max_slots)
            ]
            self._log_debug("apply_tile_boundaries_fallback", {
                "model": self.profile.model_key,
                "hw_y_start_mud": hw_y_start_mud,
                "rejected_starts": starts,
                "s_bd": s_bd.summary_ko(),
                "s_8f": s_8f.summary_ko() if s_8f is not None else "None",
                "fallback_base_mud": fb_base,
            })
            starts, s_bd, s_8f = _commit_ranges(fallback_ranges)

        if not s_bd.is_ok:
            self._log_debug("apply_tile_boundaries", {
                "model": self.profile.model_key,
                "hw_y_start_mud": hw_y_start_mud,
                "tile_h_mud": tile_h_mud,
                "starts": starts,
                "s_bd": s_bd.summary_ko(),
            })
            raise self.ScannerSenseError(s_bd, f"SET BOUNDARY 실패: {s_bd.summary_ko()}")

        assert s_8f is not None
        self._log_debug("apply_tile_boundaries", {
            "model": self.profile.model_key,
            "hw_y_start_mud": hw_y_start_mud,
            "tile_h_mud": tile_h_mud,
            "starts": starts,
            "s_bd": s_bd.summary_ko(),
            "s_8f": s_8f.summary_ko(),
        })
        if not s_8f.is_ok:
            raise self.ScannerSenseError(s_8f, f"SET FRAME TABLE(0x8F) 실패: {s_8f.summary_ko()}")
        return starts

    @staticmethod
    def _shift_ccd_axis(arr: np.ndarray, dx: int) -> np.ndarray:
        """Shift array along CCD width axis (axis=1) by dx pixels with edge-replicate padding."""
        return shift_ccd_axis(arr, dx)

    @classmethod
    def _stitch_slot_seam(
        cls,
        prev_rgb: np.ndarray,
        next_rgb: np.ndarray,
        prev_ir: Optional[np.ndarray],
        next_ir: Optional[np.ndarray],
        expected_cut: int,
        pitch: int,
        bit_depth: int,
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Register and stitch adjacent SA-21 slot tiles using overlap matching in the center
        70% of the CCD width so rounded gate notches do not disturb alignment or leave gaps.
        """
        hp, w = prev_rgb.shape[:2]
        hn = next_rgb.shape[0]
        max_cut_allowed = min(hp, expected_cut + max(2, int(round(12 / pitch))))
        best_cut = min(expected_cut, hp)
        best_dx = 0

        tpl_h = min(hn, max(2, int(round(48 / pitch))))
        search_margin_y = max(3, int(round(48 / pitch)))
        max_dx = max(2, min(int(w * 0.04), int(round(36 / pitch))))
        x0 = max(max_dx, int(w * 0.15))
        x1 = min(w - max_dx, int(w * 0.85))

        sy0 = max(0, expected_cut - search_margin_y)
        max_start = min(hp - tpl_h, max_cut_allowed)

        if max_start >= sy0 and (x1 - x0) >= 8 and tpl_h >= 2:
            sy1 = max_start + tpl_h
            hay = prev_rgb[sy0:sy1, x0 - max_dx : x1 + max_dx].mean(axis=2).astype(np.float32)
            tpl = next_rgb[:tpl_h, x0:x1].mean(axis=2).astype(np.float32)

            full_scale = 65535.0 if prev_rgb.dtype == np.uint16 else float((1 << min(14, max(8, bit_depth))) - 1)
            if float(np.std(tpl)) > 0.008 * full_scale:
                if cv2 is not None:
                    res = cv2.matchTemplate(hay, tpl, cv2.TM_SQDIFF)
                    min_val, _, min_loc, _ = cv2.minMaxLoc(res)
                    rx, ry = min_loc
                    mae = float(np.sqrt(max(0.0, min_val) / float(tpl.size)))
                else:
                    n_y = hay.shape[0] - tpl_h + 1
                    n_x = 2 * max_dx + 1
                    tw = x1 - x0
                    best_sq = float("inf")
                    rx, ry = max_dx, max(0, best_cut - sy0)
                    for cy in range(n_y):
                        for cx in range(n_x):
                            diff = hay[cy : cy + tpl_h, cx : cx + tw] - tpl
                            sq = float(np.sum(diff * diff))
                            if sq < best_sq:
                                best_sq = sq
                                ry, rx = cy, cx
                    mae = float(np.sqrt(max(0.0, best_sq) / float(tpl.size)))

                if mae < 0.10 * full_scale:
                    best_cut = min(max_cut_allowed, sy0 + int(ry))
                    best_dx = int(rx) - max_dx

        next_rgb_aligned = cls._shift_ccd_axis(next_rgb, best_dx)
        out_rgb = np.concatenate([prev_rgb[:best_cut], next_rgb_aligned], axis=0)

        out_ir: Optional[np.ndarray] = None
        if prev_ir is not None and next_ir is not None:
            next_ir_aligned = cls._shift_ccd_axis(next_ir, best_dx)
            out_ir = np.concatenate([prev_ir[:best_cut], next_ir_aligned], axis=0)
        elif prev_ir is not None:
            out_ir = prev_ir[:best_cut]

        return out_rgb, out_ir

    def _restore_base_exposures_after_dual_pass(
        self,
        *,
        base_exposures: dict[int, int],
        x_off_mud: int,
        y_off_mud: int,
        w_mud: int,
        h_mud: int,
        real_dpi: int,
        bit_depth: int,
    ) -> None:
        """Restore 0 EV base exposures to hardware RGB windows and cache so Pass-2 boosted exposures never latch."""
        self._cached_exposures = {int(k): int(v) for k, v in base_exposures.items()}
        try:
            for wid in (1, 2, 3):
                if wid in base_exposures:
                    self.set_window(
                        wid=wid,
                        x_res=real_dpi,
                        y_res=real_dpi,
                        x_off_mud=x_off_mud,
                        y_off_mud=y_off_mud,
                        w_mud=w_mud,
                        h_mud=h_mud,
                        bpp=bit_depth,
                        scan_kind=0x01,
                        exposure=int(base_exposures[wid]),
                    )
        except Exception:
            pass

    @staticmethod
    def _valid_locked_exposures(
        locked_exposures: Optional[dict[int, int]],
    ) -> Optional[dict[int, int]]:
        """Validate and normalize a persisted RGB `{1, 2, 3}` exposure dict."""
        if not isinstance(locked_exposures, dict):
            return None
        parsed: dict[int, int] = {}
        for wid in (1, 2, 3):
            val = locked_exposures.get(wid)
            if val is None:
                val = locked_exposures.get(str(wid))  # type: ignore[arg-type]
            if val is None:
                return None
            iv = int(val)
            if iv <= 0:
                return None
            parsed[wid] = iv
        return parsed

    def scan_window(
        self,
        x_mm: float,
        y_mm: float,
        w_mm: float,
        h_mm: float,
        dpi: int = 2000,
        bit_depth: int = 14,
        include_ir: bool = True,
        autofocus_first: bool = False,
        multisampling: int = 1,
        cancel_event: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
        skip_ae: bool = False,
        y_offset_mm: Optional[float] = None,
        fast_preview: bool = False,
        dual_exposure: bool = False,
        dual_exposure_ev: float = 1.5,
        film_type: str = "color_negative",
        fast_scan: bool = True,
        locked_exposures: Optional[dict[int, int]] = None,
        is_it8: bool = False,
    ) -> ScanResult:
        """Execute a single continuous scan (SET WINDOW 1회 → SCAN 1회 → READ 루프 → 단일 이미지 반환)."""
        t0 = time.perf_counter()
        self._prepare_and_wait_ready(cancel_event=cancel_event)
        mud = self.profile.mud
        do_dual_exp = bool(dual_exposure and not fast_preview)
        effective_samples = (
            1
            if do_dual_exp
            else (
                int(multisampling)
                if (self.profile.supports_multisampling and int(multisampling) in (1, 2, 4, 8, 16))
                else 1
            )
        )

        pitch, real_dpi, x_off_mud, y_start_mud, lw, h_mud = self._compute_window_geometry(
            x_mm=x_mm, y_mm=y_mm, w_mm=w_mm, h_mm=h_mm, dpi=dpi
        )
        if (
            h_mud > self.profile.slot_max_h_mud
            and self.profile.supports_panorama_tiling
            and not self.is_single_slide_adapter
        ):
            return self._scan_panorama_tiled(
                x_mm=x_mm,
                y_mm=y_mm,
                w_mm=w_mm,
                h_mm=h_mm,
                dpi=dpi,
                bit_depth=bit_depth,
                include_ir=include_ir,
                autofocus_first=autofocus_first,
                multisampling=effective_samples,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
                skip_ae=skip_ae,
                y_offset_mm=y_offset_mm,
                fast_preview=fast_preview,
                dual_exposure=dual_exposure,
                dual_exposure_ev=dual_exposure_ev,
                film_type=film_type,
                fast_scan=fast_scan,
                locked_exposures=locked_exposures,
                is_it8=is_it8,
                t0=t0,
            )

        use_ls9000_fast_preview = bool(
            fast_preview
            and self.profile.model_key == "LS-9000"
            and not include_ir
            and effective_samples == 1
        )
        x_origin_mud = self._ls9000_holder_x_origin_mud()
        if use_ls9000_fast_preview:
            min_x = max(666, int(self.profile.min_x_dpi or 666))
            min_y = max(333, int(self.profile.min_y_dpi or 333))
            pitch = max(1, mud // min_x)
            real_dpi = mud // pitch
            pitch_y = max(pitch, mud // min_y)
            y_dpi = mud // pitch_y
            # Ensure even width for exact 2:1 X-axis downsampling to square 333 DPI
            max_x_end = x_origin_mud + self.profile.max_x_mud
            lw = max(4, (min(max_x_end - x_off_mud, int(round(w_mm * mud / 25.4))) // pitch) & ~1)
        else:
            pitch_y = pitch
            y_dpi = real_dpi

        max_h_mud = self.profile.slot_max_h_mud
        if h_mud > max_h_mud:
            h_mud = (max_h_mud // pitch_y) * pitch_y
        lh = h_mud // pitch_y

        # 1. 사용자 지정 좌표에 모델별 Y 보정 적용 (선단 보강 병합 시 lead_mm 차감 후 오프셋 반영)
        eff_offset_mm = float(y_offset_mm) if y_offset_mm is not None else self.get_y_offset_mm()
        lead_mm = 0.0 if y_offset_mm is not None else float(self._overview_lead_mm)
        holder_y_origin_mm = self._hw_y_origin_mm()
        calibrated_y_mm = max(0.0, (y_mm - lead_mm) * self.y_scale() + eff_offset_mm + holder_y_origin_mm)
        target_y_mud = int(round(calibrated_y_mm * mud / 25.4))
        slot6_corr_mm = 0.0
        if (
            self.profile.model_key == "LS-5000"
            and not self.is_single_slide_adapter
            and target_y_mud >= (self.profile.max_slots - 1) * self.profile.slot_pitch_mud
        ):
            slot6_corr_mm = float(self.LS5000_SLOT6_Y_CORR_MM)
            calibrated_y_mm = max(0.0, calibrated_y_mm + slot6_corr_mm)
            target_y_mud = int(round(calibrated_y_mm * mud / 25.4))

        # 2. LS-50/LS-5000/LS-4000은 7 MUD 단위 정렬, LS-9000은 전동 홀더 전체 Y범위 직접 지정
        max_span_mud = self._max_y_span_mud()
        hw_y_start_mud = min(max(0, target_y_mud), max(0, max_span_mud - pitch_y * 2))
        if self.profile.model_key != "LS-9000":
            hw_y_start_mud, _, _ = self._encode_transport_origin(hw_y_start_mud)
        capped_h_mud = min(h_mud, max_h_mud, max(pitch_y * 2, max_span_mud - hw_y_start_mud))
        hw_h_mud = max(pitch_y * 2, (capped_h_mud // pitch_y) * pitch_y)

        hw_lh = max(2, hw_h_mud // pitch_y)

        if self.profile.model_key == "LS-9000" or self.is_single_slide_adapter:
            planned_ranges = None
            bd_starts = [hw_y_start_mud]
        elif self.profile.model_key in ("LS-50", "LS-5000"):
            max_base_mud = (
                self.LS5000_MAX_BASE_MUD if self.profile.model_key == "LS-5000" else self.LS50_MAX_BASE_MUD
            )
            planned_ranges = self._build_ls50_frame_table(
                hw_y_start_mud,
                self.profile.max_slots,
                self.profile.slot_pitch_mud,
                max_base_mud=max_base_mud,
            )
            bd_starts = [y0 for y0, _ in planned_ranges]
        else:
            planned_ranges = self._build_ls4000_tile_boundaries(
                hw_y_start_mud,
                hw_h_mud,
                self.profile.max_slots,
                self.profile.slot_pitch_mud,
            )
            bd_starts = (
                [y0 for y0, _ in planned_ranges]
                if planned_ranges is not None
                else [i * self.profile.slot_pitch_mud for i in range(self.profile.max_slots)]
            )
        target_vs_hw_str = (
            f"target_y={target_y_mud}, hw_y={hw_y_start_mud}, hw_lh={hw_lh}, "
            f"bd_starts={bd_starts}"
        )

        self._log_debug("scan_window", {
            "adapter": self.display_adapter_name(),
            "requested_mm": f"x={x_mm:.2f}, y={y_mm:.2f}, w={w_mm:.2f}, h={h_mm:.2f}, dpi={dpi}, bpp={bit_depth}",
            "y_offset_mm": f"{eff_offset_mm:+.2f}",
            "slot6_corr_mm": f"{slot6_corr_mm:+.2f}",
            "overview_lead_mm": f"{lead_mm:.2f}",
            "skip_ae": skip_ae,
            "target_vs_hw_mud": target_vs_hw_str,
        })

        reserved = False
        try:
            s_res = self._retry_on_sequence_error(self.reserve, cancel_event=cancel_event)
            if not s_res.is_ok and not s_res.is_unit_attention:
                raise self.ScannerSenseError(s_res, f"스캐너 점유(RESERVE) 실패: {s_res.summary_ko()}")
            reserved = s_res.is_ok

            s_ms = self._retry_on_sequence_error(
                lambda: self.mode_select_mud(self.profile.mud),
                cancel_event=cancel_event,
            )
            if not s_ms.is_ok:
                raise self.ScannerSenseError(s_ms, f"MODE SELECT({self.profile.mud}) 실패: {s_ms.summary_ko()}")

            bd_starts = self._apply_tile_transport_boundaries(
                hw_y_start_mud,
                hw_h_mud,
                cancel_event=cancel_event,
            )

            focus_pos: Optional[int] = None
            if autofocus_first:
                if progress_cb:
                    progress_cb(0.05, "오토포커스(AF) 수행 중...")
                af_y = (hw_y_start_mud + hw_h_mud // 2) * 25.4 / mud
                af_res = self.autofocus(x_mm + w_mm * 0.5, af_y, cancel_event=cancel_event, keep_timeout=True)
                focus_pos = af_res.get("focus_pos")

            valid_locked = self._valid_locked_exposures(locked_exposures)
            if valid_locked is not None:
                exposures = dict(valid_locked)
            elif skip_ae:
                if film_type in ("slide_positive", "positive"):
                    exposures = dict(
                        self.LS9000_SLIDE_FIXED_EXPOSURES
                        if self.profile.model_key == "LS-9000"
                        else self.SLIDE_FIXED_EXPOSURES
                    )
                else:
                    base_exp = self._strip_overview_exposures or self._cached_exposures
                    exposures = (
                        dict(base_exp)
                        if base_exp
                        else {1: 72851, 2: 112781, 3: 126529}
                    )
            else:
                if progress_cb:
                    progress_cb(0.10, "자동 노출(AE · 중앙 30%) 측정 중...")
                ae_w_mud = min(lw * pitch, max(2 * pitch, (int(round(lw * pitch * 0.30)) // pitch) * pitch))
                ae_h_mud = min(hw_h_mud, max(2 * pitch, (int(round(hw_h_mud * 0.30)) // pitch) * pitch))
                ae_x_off = x_off_mud + max(0, (lw * pitch - ae_w_mud) // 2)
                ae_y_off = hw_y_start_mud + max(0, (hw_h_mud - ae_h_mud) // 2)
                if use_ls9000_fast_preview:
                    exposures = self._measure_ls9000_auto_exposure(
                        x_off_mud=ae_x_off,
                        y_off_mud=ae_y_off,
                        w_mud=ae_w_mud,
                        h_mud=ae_h_mud,
                        cancel_event=cancel_event,
                        target_dn=26000.0,
                        max_exp=420_000,
                    )
                else:
                    exposures = self.measure_auto_exposure(
                        x_off_mud=ae_x_off,
                        y_off_mud=ae_y_off,
                        w_mud=ae_w_mud,
                        h_mud=ae_h_mud,
                        real_dpi=real_dpi,
                        cancel_event=cancel_event,
                    )

            do_dual_exp = bool(dual_exposure and not fast_preview)
            eff_dual_ev = max(0.25, float(dual_exposure_ev)) if do_dual_exp else 0.0
            two_line = use_ls5000_two_line(
                self.profile.model_key, pitch, real_dpi, y_dpi, fast_scan
            )
            three_line = (
                (not two_line)
                and (not use_ls9000_fast_preview)
                and (real_dpi == y_dpi)
                and use_ls9000_three_line(self.profile.model_key, pitch, fast_scan, is_it8=is_it8)
            )

            def _acquire_averaged_pass(
                pass_exposures: dict[int, int],
                pass_include_ir: bool,
                p_start: float,
                p_span: float,
                pass_prefix: str = "",
            ) -> tuple[np.ndarray, Optional[np.ndarray]]:
                acc_rgb_p: Optional[np.ndarray] = None
                acc_ir_p: Optional[np.ndarray] = None
                for sample_idx in range(effective_samples):
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("사용자 요청으로 스캔이 취소되었습니다.")

                    def single_cb(
                        frac: float,
                        msg: str,
                        s_idx: int = sample_idx,
                    ) -> None:
                        if progress_cb:
                            overall = p_start + p_span * ((s_idx + frac) / effective_samples)
                            if effective_samples > 1:
                                pass_msg = f"{pass_prefix}샘플링 {s_idx + 1}/{effective_samples}회차 스캔 중... ({msg})"
                            else:
                                pass_msg = f"{pass_prefix}{msg}"
                            progress_cb(overall, pass_msg)

                    pass_rgb, pass_ir = self._scan_single_tile(
                        x_off_mud=x_off_mud,
                        y_off_mud=hw_y_start_mud,
                        lw=lw,
                        lh=hw_lh,
                        pitch=pitch,
                        real_dpi=real_dpi,
                        bit_depth=bit_depth,
                        include_ir=pass_include_ir,
                        exposures=pass_exposures,
                        cancel_event=cancel_event,
                        progress_cb=single_cb,
                        y_dpi=y_dpi if use_ls9000_fast_preview else None,
                        pitch_y=pitch_y if use_ls9000_fast_preview else None,
                        two_line=two_line,
                        three_line=three_line,
                    )

                    if effective_samples == 1:
                        acc_rgb_p, acc_ir_p = pass_rgb, pass_ir
                    else:
                        if acc_rgb_p is None:
                            acc_rgb_p = pass_rgb.astype(np.uint32)
                        else:
                            acc_rgb_p += pass_rgb
                        if pass_ir is not None:
                            if acc_ir_p is None:
                                acc_ir_p = pass_ir.astype(np.uint32)
                            else:
                                acc_ir_p += pass_ir

                if effective_samples > 1:
                    assert acc_rgb_p is not None
                    out_dtype = np.uint16 if bit_depth > 8 else np.uint8
                    max_val = 65535 if bit_depth > 8 else 255
                    acc_rgb_p = np.clip((acc_rgb_p + (effective_samples // 2)) // effective_samples, 0, max_val).astype(out_dtype)
                    if acc_ir_p is not None:
                        acc_ir_p = np.clip((acc_ir_p + (effective_samples // 2)) // effective_samples, 0, max_val).astype(out_dtype)

                assert acc_rgb_p is not None
                return acc_rgb_p, acc_ir_p

            dual_exp_info: Optional[dict] = None
            reported_dual_ev = eff_dual_ev
            if do_dual_exp:
                max_dual_exp = (
                    self.LS9000_MAX_DUAL_EXPOSURE
                    if self.profile.model_key == "LS-9000"
                    else 600_000
                )
                high_exposures = compute_high_pass_exposures(
                    exposures, eff_dual_ev, max_exposure=max_dual_exp
                )
                exp_ratios = [
                    float(high_exposures[w]) / float(max(1, exposures[w]))
                    for w in (1, 2, 3)
                    if w in exposures and w in high_exposures
                ]
                med_ratio = float(np.median(exp_ratios)) if exp_ratios else 1.0
                if med_ratio < 1.04:
                    # Hardware exposure ceiling already reached -> skip Pass 2 instead of darkening!
                    do_dual_exp = False
                    reported_dual_ev = 0.0
                    full_rgb, full_ir = _acquire_averaged_pass(exposures, include_ir, 0.15, 0.85, "")
                else:
                    full_rgb, full_ir = _acquire_averaged_pass(
                        exposures, include_ir, 0.15, 0.40, "듀얼 노출 1/2 (기준) · "
                    )
                    self._last_dual_base_exposures = {int(k): int(v) for k, v in exposures.items()}
                    self._last_dual_high_exposures = {int(k): int(v) for k, v in high_exposures.items()}
                    actual_dual_ev = math.log2(max(1.0, med_ratio))
                    reported_dual_ev = (
                        eff_dual_ev
                        if abs(actual_dual_ev - eff_dual_ev) < 0.02
                        else round(actual_dual_ev, 2)
                    )
                    self.wait_ready(timeout_s=30.0, poll_interval_s=0.01, cancel_event=cancel_event)
                    restore_lw = lw - 1 if (bit_depth <= 8 and (lw & 1) and lw > 2) else lw
                    try:
                        high_rgb, _ = _acquire_averaged_pass(
                            high_exposures, False, 0.55, 0.40, f"듀얼 노출 2/2 (+{reported_dual_ev:.1f} EV) · "
                        )
                    finally:
                        self._restore_base_exposures_after_dual_pass(
                            base_exposures=exposures,
                            x_off_mud=x_off_mud,
                            y_off_mud=hw_y_start_mud,
                            w_mud=restore_lw * pitch,
                            h_mud=hw_h_mud,
                            real_dpi=real_dpi,
                            bit_depth=bit_depth,
                        )
                    if progress_cb:
                        progress_cb(0.96, "듀얼 노출 서브픽셀 정렬 및 선형 병합 중...")
                    full_rgb, dual_diag = merge_dual_exposure(
                        full_rgb, high_rgb, ev_offset=actual_dual_ev
                    )
                    dual_exp_info = asdict(dual_diag)
                    self._log_debug("dual_exposure_merge", {
                        "model": self.profile.model_key,
                        "adapter": self.display_adapter_name(),
                        "dpi": real_dpi,
                        "base_exposures": exposures,
                        "high_exposures": high_exposures,
                        "actual_dual_ev": round(actual_dual_ev, 3),
                        **dual_exp_info,
                    })
            else:
                full_rgb, full_ir = _acquire_averaged_pass(exposures, include_ir, 0.15, 0.85, "")
            out_dpi = real_dpi
            if use_ls9000_fast_preview and pitch_y > pitch and full_rgb.shape[1] >= 4:
                # Resample asymmetric 666x333 fast preview along X to exact square 333 DPI
                target_w = max(2, int(round(full_rgb.shape[1] * float(pitch) / float(pitch_y))))
                if cv2 is not None:
                    full_rgb = np.ascontiguousarray(
                        cv2.resize(full_rgb, (target_w, full_rgb.shape[0]), interpolation=cv2.INTER_AREA)
                    )
                else:
                    even_w = (full_rgb.shape[1] // 2) * 2
                    full_rgb = np.ascontiguousarray(
                        ((full_rgb[:, 0:even_w:2, :].astype(np.uint32) + full_rgb[:, 1:even_w:2, :].astype(np.uint32) + 1) >> 1)
                        .astype(full_rgb.dtype)
                    )
                out_dpi = y_dpi

            if full_ir is not None:
                try:
                    ir_stats = compute_raw_ir_stats(full_ir)
                    self._log_debug("scan_window_ir_stats", {
                        "model": self.profile.model_key,
                        "dpi": real_dpi,
                        "bit_depth": self.profile.max_bits if bit_depth > 8 else 8,
                        "exposures": exposures,
                        **ir_stats,
                    })
                except Exception:
                    pass

            if progress_cb:
                progress_cb(1.0, "스캔 완료")

            actual_w_mm = lw * pitch * 25.4 / mud
            actual_h_mm = hw_lh * pitch_y * 25.4 / mud
            hw_y_mm = hw_y_start_mud * 25.4 / mud
            if (
                self.profile.model_key == "LS-5000"
                and not self.is_single_slide_adapter
                and self._last_overview_result is not None
                and real_dpi <= 600
            ):
                try:
                    ov = self._last_overview_result
                    y_sc = self.y_scale()
                    imp_off, diag_conf = estimate_y_offset_from_probe(
                        overview_rgb=ov.rgb,
                        overview_h_mm=float(ov.h_mm),
                        probe_rgb=full_rgb,
                        probe_h_mm=float(actual_h_mm),
                        probe_hw_y_mm=float(hw_y_mm),
                        probe_req_y_mm=float(y_mm),
                        y_scale=y_sc,
                        overview_lead_mm=float(self._overview_lead_mm),
                    )
                    if imp_off is not None:
                        m_y_mm = (float(hw_y_mm) - float(imp_off)) / max(1e-6, y_sc)
                        d_mm = m_y_mm - float(y_mm)
                        raw_d_mm: Optional[float] = d_mm
                    else:
                        m_y_mm = None
                        d_mm = None
                        raw_imp_off, _ = estimate_y_offset_from_probe(
                            overview_rgb=ov.rgb,
                            overview_h_mm=float(ov.h_mm),
                            probe_rgb=full_rgb,
                            probe_h_mm=float(actual_h_mm),
                            probe_hw_y_mm=float(hw_y_mm),
                            probe_req_y_mm=float(y_mm),
                            y_scale=y_sc,
                            min_confidence=0.0,
                            overview_lead_mm=float(self._overview_lead_mm),
                        )
                        if raw_imp_off is not None:
                            raw_m_y_mm = (float(hw_y_mm) - float(raw_imp_off)) / max(1e-6, y_sc)
                            raw_d_mm = raw_m_y_mm - float(y_mm)
                        else:
                            raw_d_mm = None
                    self._log_debug("ls5000_frame_ov_diag", {
                        "req_y_mm": f"{y_mm:.2f}",
                        "hw_y_mm": f"{hw_y_mm:.2f}",
                        "eff_offset_mm": f"{eff_offset_mm:+.2f}",
                        "implied_offset_mm": f"{imp_off:+.2f}" if imp_off is not None else "None",
                        "matched_y_mm": f"{m_y_mm:.2f}" if m_y_mm is not None else "None",
                        "delta_mm": f"{d_mm:+.2f}" if d_mm is not None else "None",
                        "raw_delta_mm": f"{raw_d_mm:+.2f}" if raw_d_mm is not None else "None",
                        "conf": f"{diag_conf:.4f}",
                        "bd_starts_0": int(bd_starts[0]) if bd_starts else 0,
                        "bd_starts": bd_starts,
                    })
                except Exception:
                    pass
            effective_bpp = self.profile.max_bits if bit_depth > 8 else 8
            return ScanResult(
                rgb=full_rgb,
                ir=full_ir,
                dpi=out_dpi,
                bit_depth=effective_bpp,
                width_px=int(full_rgb.shape[1]),
                height_px=int(full_rgb.shape[0]),
                x_mm=max(0.0, (x_off_mud - x_origin_mud) * 25.4 / mud),
                y_mm=max(0.0, hw_y_mm - holder_y_origin_mm),
                w_mm=actual_w_mm,
                h_mm=actual_h_mm,
                elapsed_s=time.perf_counter() - t0,
                focus_pos=focus_pos,
                multisampling=effective_samples,
                exposures={int(k): int(v) for k, v in exposures.items()},
                dual_exposure=do_dual_exp,
                dual_exposure_ev=reported_dual_ev,
                dual_exposure_info=dual_exp_info,
            )

        except BaseException as exc:
            self._log_debug("scan_window_error", {"error": repr(exc)})
            needs_rec = isinstance(exc, TransportError) or isinstance(exc.__cause__, TransportError)
            self._cleanup_after_abort(needs_transport_recover=needs_rec)
            if self._is_cancel_exception(exc, cancel_event) and not isinstance(exc, InterruptedError):
                raise InterruptedError("사용자 요청으로 스캔이 취소되었습니다.") from exc
            raise
        finally:
            if reserved:
                try:
                    self.release()
                except Exception:
                    pass

    def _scan_panorama_tiled(
        self,
        x_mm: float,
        y_mm: float,
        w_mm: float,
        h_mm: float,
        dpi: int = 2000,
        bit_depth: int = 14,
        include_ir: bool = True,
        autofocus_first: bool = False,
        multisampling: int = 1,
        cancel_event: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
        skip_ae: bool = False,
        y_offset_mm: Optional[float] = None,
        fast_preview: bool = False,
        dual_exposure: bool = False,
        dual_exposure_ev: float = 1.5,
        film_type: str = "color_negative",
        fast_scan: bool = True,
        locked_exposures: Optional[dict[int, int]] = None,
        is_it8: bool = False,
        t0: Optional[float] = None,
    ) -> ScanResult:
        """Execute multi-tile seamless panorama scan (>37.84mm) with single center AF/AE lock and raw RGB+IR stitch."""
        if t0 is None:
            t0 = time.perf_counter()

        mud = self.profile.mud
        do_dual_exp = bool(dual_exposure and not fast_preview)
        effective_samples = (
            1
            if do_dual_exp
            else (
                int(multisampling)
                if (self.profile.supports_multisampling and int(multisampling) in (1, 2, 4, 8, 16))
                else 1
            )
        )
        pitch, real_dpi, x_off_mud, _, lw, _ = self._compute_window_geometry(
            x_mm=x_mm, y_mm=y_mm, w_mm=w_mm, h_mm=h_mm, dpi=dpi
        )
        use_ls9000_fast_preview = bool(
            fast_preview
            and self.profile.model_key == "LS-9000"
            and not include_ir
            and effective_samples == 1
        )
        x_origin_mud = self._ls9000_holder_x_origin_mud()
        if use_ls9000_fast_preview:
            min_x = max(666, int(self.profile.min_x_dpi or 666))
            min_y = max(333, int(self.profile.min_y_dpi or 333))
            pitch = max(1, mud // min_x)
            real_dpi = mud // pitch
            pitch_y = max(pitch, mud // min_y)
            y_dpi = mud // pitch_y
            max_x_end = x_origin_mud + self.profile.max_x_mud
            lw = max(4, (min(max_x_end - x_off_mud, int(round(w_mm * mud / 25.4))) // pitch) & ~1)
        else:
            pitch_y = pitch
            y_dpi = real_dpi
        out_dpi = y_dpi if use_ls9000_fast_preview else real_dpi

        eff_offset_mm = float(y_offset_mm) if y_offset_mm is not None else self.get_y_offset_mm()
        lead_mm = 0.0 if y_offset_mm is not None else float(self._overview_lead_mm)
        holder_y_origin_mm = self._hw_y_origin_mm()
        y_scale = self.y_scale()
        max_span_mud = self._max_y_span_mud()

        max_tile_h_mud = (self.profile.slot_max_h_mud // pitch_y) * pitch_y
        if self.profile.model_key == "LS-9000":
            # Real-hardware verified LS-9000 non-vignetting equal-overlap panorama planner:
            # 6x9 (<= 83.67 mm) = 1 tile; 6x12 (114 mm) = 2 tiles; 6x17 (168..176 mm) = 3 equal-overlap tiles.
            hw_start_est_mm = max(0.0, (y_mm - lead_mm) * y_scale + eff_offset_mm + holder_y_origin_mm)
            tile_plans = plan_ls9000_panorama_tiles_mm(
                y_mm=y_mm,
                h_mm=h_mm,
                single_pass_max_mm=self.max_single_pass_mm,
                hw_start_mm=hw_start_est_mm,
            )
            t1_cap_mm = 74.0 if hw_start_est_mm <= 35.0 else 63.0
            if len(tile_plans) > 1:
                safe_ls9000_tile_mud = (int(round(t1_cap_mm * mud / 25.4)) // pitch_y) * pitch_y
                max_tile_h_mud = min(max_tile_h_mud, max(pitch_y * 16, safe_ls9000_tile_mud))
        else:
            max_tile_h_mm = max_tile_h_mud * 25.4 / mud
            target_ov, min_ov = choose_panorama_overlap_ratios(h_mm, max_tile_h_mm)
            tile_plans = plan_panorama_tiles_mm(
                y_mm=y_mm,
                h_mm=h_mm,
                max_tile_h_mm=max_tile_h_mm,
                target_overlap_ratio=target_ov,
                min_overlap_ratio=min_ov,
            )

        hw_tiles: list[dict] = []
        slot6_thresh_mud = (self.profile.max_slots - 1) * self.profile.slot_pitch_mud
        for plan in tile_plans:
            cal_y_mm = max(0.0, (plan.req_y_mm - lead_mm) * y_scale + eff_offset_mm + holder_y_origin_mm)
            raw_y_unclamped = int(round(cal_y_mm * mud / 25.4))
            if (
                self.profile.model_key == "LS-5000"
                and not self.is_single_slide_adapter
                and raw_y_unclamped >= slot6_thresh_mud
            ):
                cal_y_mm = max(0.0, cal_y_mm + float(self.LS5000_SLOT6_Y_CORR_MM))
                raw_y_unclamped = int(round(cal_y_mm * mud / 25.4))
            raw_y_mud = min(
                max(0, raw_y_unclamped),
                max(0, max_span_mud - pitch_y * 2),
            )
            hw_y_mud = raw_y_mud if self.profile.model_key == "LS-9000" else ((raw_y_mud // 7) * 7)

            req_tile_h_mud = max(pitch_y * 2, (int(round(plan.req_h_mm * mud / 25.4)) // pitch_y) * pitch_y)
            avail_h_mud = max(pitch_y * 2, ((max_span_mud - hw_y_mud) // pitch_y) * pitch_y)
            hw_h_mud = min(req_tile_h_mud, max_tile_h_mud, avail_h_mud)
            hw_lh = max(2, hw_h_mud // pitch_y)

            if hw_tiles:
                prev = hw_tiles[-1]
                step_phys_mud = float(hw_y_mud - prev["hw_y_mud"]) / max(1e-6, y_scale)
                min_new_mud = max(pitch_y * 16, 64)
                if step_phys_mud + hw_h_mud <= prev["hw_h_mud"] + min_new_mud:
                    continue
                if hw_y_mud >= max_span_mud - pitch_y * 2:
                    break
                expected_ov_mm = max(0.0, (float(prev["hw_h_mud"]) - step_phys_mud) * 25.4 / mud)
            else:
                expected_ov_mm = 0.0

            hw_tiles.append({
                "index": len(hw_tiles),
                "req_y_mm": plan.req_y_mm,
                "req_h_mm": plan.req_h_mm,
                "hw_y_mud": hw_y_mud,
                "hw_h_mud": hw_h_mud,
                "hw_lh": hw_lh,
                "expected_overlap_prev_mm": expected_ov_mm,
            })

        if not hw_tiles:
            raise RuntimeError("유효한 파노라마 스캔 타일을 생성하지 못했습니다.")

        pano_start_hw_mud = hw_tiles[0]["hw_y_mud"]
        pano_end_hw_mud = hw_tiles[-1]["hw_y_mud"] + int(round(hw_tiles[-1]["hw_h_mud"] * y_scale))
        pano_center_hw_mud = (pano_start_hw_mud + pano_end_hw_mud) // 2

        self._log_debug("scan_panorama_plan", {
            "model": self.profile.model_key,
            "requested_mm": f"x={x_mm:.2f}, y={y_mm:.2f}, w={w_mm:.2f}, h={h_mm:.2f}, dpi={dpi}, bpp={bit_depth}",
            "y_offset_mm": f"{eff_offset_mm:+.2f}",
            "overview_lead_mm": f"{lead_mm:.2f}",
            "tile_count": len(hw_tiles),
            "tiles": [
                {
                    "idx": t["index"],
                    "hw_y_mud": t["hw_y_mud"],
                    "hw_h_mud": t["hw_h_mud"],
                    "hw_lh": t["hw_lh"],
                    "ov_prev_mm": round(t["expected_overlap_prev_mm"], 2),
                }
                for t in hw_tiles
            ],
        })

        reserved = False
        try:
            s_res = self._retry_on_sequence_error(self.reserve, cancel_event=cancel_event)
            if not s_res.is_ok and not s_res.is_unit_attention:
                raise self.ScannerSenseError(s_res, f"스캐너 점유(RESERVE) 실패: {s_res.summary_ko()}")
            reserved = s_res.is_ok

            s_ms = self._retry_on_sequence_error(
                lambda: self.mode_select_mud(self.profile.mud),
                cancel_event=cancel_event,
            )
            if not s_ms.is_ok:
                raise self.ScannerSenseError(s_ms, f"MODE SELECT({self.profile.mud}) 실패: {s_ms.summary_ko()}")

            focus_pos: Optional[int] = None
            if autofocus_first:
                if progress_cb:
                    progress_cb(0.04, "파노라마 중앙 오토포커스(AF) 수행 중...")
                af_max_y_mud = (
                    max_span_mud - 1
                    if self.profile.model_key == "LS-9000"
                    else self.profile.max_slots * self.profile.slot_pitch_mud - 1
                )
                af_target_mud = min(pano_center_hw_mud, af_max_y_mud)
                af_win_h = min(max_tile_h_mud, pitch * 200)
                af_win_y = max(0, min(af_target_mud - af_win_h // 2, af_max_y_mud - af_win_h))
                if self.profile.model_key in ("LS-50", "LS-5000"):
                    af_win_y = (af_win_y // 7) * 7
                self._apply_tile_transport_boundaries(af_win_y, af_win_h, cancel_event=cancel_event)
                af_y_mm = af_target_mud * 25.4 / mud
                af_res = self.autofocus(x_mm + w_mm * 0.5, af_y_mm, cancel_event=cancel_event, keep_timeout=True)
                focus_pos = af_res.get("focus_pos")

            valid_locked = self._valid_locked_exposures(locked_exposures)
            if valid_locked is not None:
                exposures = dict(valid_locked)
            elif skip_ae:
                if film_type in ("slide_positive", "positive"):
                    exposures = dict(
                        self.LS9000_SLIDE_FIXED_EXPOSURES
                        if self.profile.model_key == "LS-9000"
                        else self.SLIDE_FIXED_EXPOSURES
                    )
                else:
                    base_exp = self._strip_overview_exposures or self._cached_exposures
                    exposures = (
                        dict(base_exp)
                        if base_exp
                        else {1: 72851, 2: 112781, 3: 126529}
                    )
            else:
                if progress_cb:
                    progress_cb(0.09, "파노라마 중앙 30% 자동 노출(AE) 측정 중...")
                ae_w_mud = min(lw * pitch, max(2 * pitch, (int(round(lw * pitch * 0.30)) // pitch) * pitch))
                total_pano_h_mud = max(pitch * 2, pano_end_hw_mud - pano_start_hw_mud)
                ae_h_mud = min(max_tile_h_mud, max(2 * pitch, (int(round(total_pano_h_mud * 0.30)) // pitch) * pitch))
                ae_x_off = x_off_mud + max(0, (lw * pitch - ae_w_mud) // 2)
                ae_y_off = min(max(0, pano_center_hw_mud - ae_h_mud // 2), max(0, max_span_mud - ae_h_mud))
                if self.profile.model_key in ("LS-50", "LS-5000"):
                    ae_y_off = (ae_y_off // 7) * 7
                self._apply_tile_transport_boundaries(ae_y_off, ae_h_mud, cancel_event=cancel_event)
                exposures = self.measure_auto_exposure(
                    x_off_mud=ae_x_off,
                    y_off_mud=ae_y_off,
                    w_mud=ae_w_mud,
                    h_mud=ae_h_mud,
                    real_dpi=real_dpi,
                    cancel_event=cancel_event,
                )

            do_dual_exp = bool(dual_exposure and not fast_preview)
            eff_dual_ev = max(0.25, float(dual_exposure_ev)) if do_dual_exp else 0.0
            two_line = use_ls5000_two_line(
                self.profile.model_key, pitch, real_dpi, y_dpi, fast_scan
            )
            three_line = (
                (not two_line)
                and (not use_ls9000_fast_preview)
                and (real_dpi == y_dpi)
                and use_ls9000_three_line(self.profile.model_key, pitch, fast_scan, is_it8=is_it8)
            )
            max_dual_exp = (
                self.LS9000_MAX_DUAL_EXPOSURE
                if self.profile.model_key == "LS-9000"
                else 600_000
            )
            high_exposures = (
                compute_high_pass_exposures(exposures, eff_dual_ev, max_exposure=max_dual_exp)
                if do_dual_exp
                else {}
            )
            if do_dual_exp:
                exp_ratios = [
                    float(high_exposures[w]) / float(max(1, exposures[w]))
                    for w in (1, 2, 3)
                    if w in exposures and w in high_exposures
                ]
                med_ratio = float(np.median(exp_ratios)) if exp_ratios else 1.0
                if med_ratio < 1.04:
                    do_dual_exp = False
                    high_exposures = {}
                    actual_dual_ev = 0.0
                    reported_dual_ev = 0.0
                else:
                    self._last_dual_base_exposures = {int(k): int(v) for k, v in exposures.items()}
                    self._last_dual_high_exposures = {int(k): int(v) for k, v in high_exposures.items()}
                    actual_dual_ev = math.log2(max(1.0, med_ratio))
                    reported_dual_ev = (
                        eff_dual_ev
                        if abs(actual_dual_ev - eff_dual_ev) < 0.02
                        else round(actual_dual_ev, 2)
                    )
            else:
                actual_dual_ev = 0.0
                reported_dual_ev = 0.0
            passes_per_tile = 2 if do_dual_exp else 1

            n_tiles = len(hw_tiles)
            total_units = n_tiles * effective_samples * passes_per_tile
            tiles_rgb: list[np.ndarray] = []
            tiles_ir: Optional[list[Optional[np.ndarray]]] = [] if include_ir else None
            frozen_tiles: list[dict] = []
            tile_dual_diags: list[dict] = []

            for ti, tile in enumerate(hw_tiles):
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("사용자 요청으로 스캔이 취소되었습니다.")

                try:
                    self.wait_ready(timeout_s=30.0, poll_interval_s=0.01, cancel_event=cancel_event)
                    self._apply_tile_transport_boundaries(
                        tile["hw_y_mud"],
                        tile["hw_h_mud"],
                        cancel_event=cancel_event,
                    )

                    def _acquire_tile_pass(
                        pass_exposures: dict[int, int],
                        pass_include_ir: bool,
                        pass_idx: int,
                        pass_tag: str = "",
                    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
                        t_acc_rgb: Optional[np.ndarray] = None
                        t_acc_ir: Optional[np.ndarray] = None
                        for sample_idx in range(effective_samples):
                            if cancel_event and cancel_event.is_set():
                                raise InterruptedError("사용자 요청으로 스캔이 취소되었습니다.")

                            unit_idx = (ti * passes_per_tile + pass_idx) * effective_samples + sample_idx

                            def tile_cb(
                                frac: float,
                                msg: str,
                                u_idx: int = unit_idx,
                                t_idx: int = ti,
                                s_idx: int = sample_idx,
                                p_tag: str = pass_tag,
                            ) -> None:
                                if progress_cb:
                                    overall = 0.12 + 0.80 * ((u_idx + frac) / max(1, total_units))
                                    if effective_samples > 1:
                                        p_msg = f"파노라마 타일 {t_idx + 1}/{n_tiles}{p_tag} · 샘플링 {s_idx + 1}/{effective_samples} ({msg})"
                                    else:
                                        p_msg = f"파노라마 타일 {t_idx + 1}/{n_tiles}{p_tag} 스캔 중 ({msg})"
                                    progress_cb(overall, p_msg)

                            pass_rgb, pass_ir = self._scan_single_tile(
                                x_off_mud=x_off_mud,
                                y_off_mud=tile["hw_y_mud"],
                                lw=lw,
                                lh=tile["hw_lh"],
                                pitch=pitch,
                                real_dpi=real_dpi,
                                bit_depth=bit_depth,
                                include_ir=pass_include_ir,
                                exposures=pass_exposures,
                                cancel_event=cancel_event,
                                progress_cb=tile_cb,
                                y_dpi=y_dpi,
                                pitch_y=pitch_y,
                                two_line=two_line,
                                three_line=three_line,
                            )

                            if effective_samples == 1:
                                t_acc_rgb, t_acc_ir = pass_rgb, pass_ir
                            else:
                                if t_acc_rgb is None:
                                    t_acc_rgb = pass_rgb.astype(np.uint32)
                                else:
                                    t_acc_rgb += pass_rgb
                                if pass_ir is not None:
                                    if t_acc_ir is None:
                                        t_acc_ir = pass_ir.astype(np.uint32)
                                    else:
                                        t_acc_ir += pass_ir

                        if effective_samples > 1:
                            assert t_acc_rgb is not None
                            out_dtype = np.uint16 if bit_depth > 8 else np.uint8
                            max_val = 65535 if bit_depth > 8 else 255
                            t_acc_rgb = np.clip((t_acc_rgb + (effective_samples // 2)) // effective_samples, 0, max_val).astype(out_dtype)
                            if t_acc_ir is not None:
                                t_acc_ir = np.clip((t_acc_ir + (effective_samples // 2)) // effective_samples, 0, max_val).astype(out_dtype)

                        assert t_acc_rgb is not None
                        return t_acc_rgb, t_acc_ir

                    if do_dual_exp:
                        acc_rgb, acc_ir = _acquire_tile_pass(exposures, include_ir, 0, " [듀얼 1/2]")
                        self.wait_ready(timeout_s=30.0, poll_interval_s=0.01, cancel_event=cancel_event)
                        restore_lw = lw - 1 if (bit_depth <= 8 and (lw & 1) and lw > 2) else lw
                        try:
                            tile_high_rgb, _ = _acquire_tile_pass(
                                high_exposures, False, 1, f" [듀얼 2/2 +{reported_dual_ev:.1f}EV]"
                            )
                        finally:
                            self._restore_base_exposures_after_dual_pass(
                                base_exposures=exposures,
                                x_off_mud=x_off_mud,
                                y_off_mud=tile["hw_y_mud"],
                                w_mud=restore_lw * pitch,
                                h_mud=tile["hw_h_mud"],
                                real_dpi=real_dpi,
                                bit_depth=bit_depth,
                            )
                        acc_rgb, t_dual_diag = merge_dual_exposure(
                            acc_rgb, tile_high_rgb, ev_offset=actual_dual_ev
                        )
                        t_diag_d = asdict(t_dual_diag)
                        tile_dual_diags.append({"tile": ti, **t_diag_d})
                        self._log_debug("dual_exposure_merge", {
                            "model": self.profile.model_key,
                            "adapter": self.display_adapter_name(),
                            "tile": ti,
                            "dpi": real_dpi,
                            "base_exposures": exposures,
                            "high_exposures": high_exposures,
                            "actual_dual_ev": round(actual_dual_ev, 3),
                            **t_diag_d,
                        })
                    else:
                        acc_rgb, acc_ir = _acquire_tile_pass(exposures, include_ir, 0, "")
                    if use_ls9000_fast_preview and y_dpi < real_dpi:
                        # Resample asymmetric 666x333 tile to square 333 DPI before stitching
                        out_w = max(2, int(round(acc_rgb.shape[1] * y_dpi / real_dpi)))
                        if cv2 is not None:
                            acc_rgb = np.ascontiguousarray(
                                cv2.resize(acc_rgb, (out_w, acc_rgb.shape[0]), interpolation=cv2.INTER_AREA)
                            )
                        else:
                            xs = np.linspace(0, acc_rgb.shape[1] - 1, out_w).round().astype(np.intp)
                            acc_rgb = np.ascontiguousarray(acc_rgb[:, xs, :])
                    is_frozen, f_start, f_len = detect_frozen_scanlines(acc_rgb)
                    if is_frozen:
                        frozen_info = {
                            "tile": ti,
                            "hw_y_mud": tile["hw_y_mud"],
                            "hw_h_mud": tile["hw_h_mud"],
                            "start_row": f_start,
                            "run_len": f_len,
                        }
                        frozen_tiles.append(frozen_info)
                        self._log_debug("scan_panorama_tile_frozen", frozen_info)
                    tiles_rgb.append(acc_rgb)
                    if tiles_ir is not None:
                        tiles_ir.append(acc_ir)
                except self.ScannerSenseError as exc:
                    if ti >= 1 and self._is_end_of_film_sense(exc.sense):
                        self._log_debug("scan_panorama_eof", {
                            "stopped_at_tile": ti,
                            "sense": exc.sense.summary_ko(),
                        })
                        try:
                            self.abort()
                            self.wait_ready(timeout_s=5.0, poll_interval_s=0.1, cancel_event=cancel_event)
                        except InterruptedError:
                            raise
                        except Exception:
                            pass
                        hw_tiles = hw_tiles[:ti]
                        n_tiles = len(hw_tiles)
                        break
                    raise

            if cancel_event and cancel_event.is_set():
                raise InterruptedError("사용자 요청으로 스캔이 취소되었습니다.")

            if progress_cb:
                progress_cb(0.94, "파노라마 타일 2D 정합 및 무이음새 병합 중...")

            expected_overlaps_px = [
                int(round(t["expected_overlap_prev_mm"] * out_dpi / 25.4))
                for t in hw_tiles[1:]
            ]
            full_rgb, full_ir, seam_stats = stitch_panorama_tiles(
                tiles_rgb=tiles_rgb,
                tiles_ir=tiles_ir,
                expected_overlaps_px=expected_overlaps_px,
                dpi=out_dpi,
            )

            self._log_debug("scan_panorama_stitch", {
                "model": self.profile.model_key,
                "dpi": out_dpi,
                "bit_depth": self.profile.max_bits if bit_depth > 8 else 8,
                "exposures": exposures,
                "focus_pos": focus_pos,
                "tile_count": n_tiles,
                "final_shape": list(full_rgb.shape),
                "seams": [asdict(s) for s in seam_stats],
                "frozen_tiles": frozen_tiles,
            })

            if full_ir is not None:
                try:
                    ir_stats = compute_raw_ir_stats(full_ir)
                    self._log_debug("scan_window_ir_stats", {
                        "model": self.profile.model_key,
                        "dpi": out_dpi,
                        "bit_depth": self.profile.max_bits if bit_depth > 8 else 8,
                        "exposures": exposures,
                        **ir_stats,
                    })
                except Exception:
                    pass

            if progress_cb:
                progress_cb(1.0, "파노라마 스캔 완료")

            actual_w_mm = full_rgb.shape[1] * 25.4 / out_dpi
            actual_h_mm = full_rgb.shape[0] * 25.4 / out_dpi
            effective_bpp = self.profile.max_bits if bit_depth > 8 else 8
            pano_dual_info: Optional[dict] = None
            if do_dual_exp and tile_dual_diags:
                n_d = float(len(tile_dual_diags))
                pano_dual_info = {
                    "ev_requested": reported_dual_ev,
                    "dx_px": sum(float(d["dx_px"]) for d in tile_dual_diags) / n_d,
                    "dy_px": sum(float(d["dy_px"]) for d in tile_dual_diags) / n_d,
                    "k_eff": tuple(
                        sum(float(d["k_eff"][c]) for d in tile_dual_diags) / n_d for c in range(3)
                    ),
                    "align_fallback": any(bool(d["align_fallback"]) for d in tile_dual_diags),
                    "merge_fallback": any(bool(d["merge_fallback"]) for d in tile_dual_diags),
                    "tiles": tile_dual_diags,
                }
            return ScanResult(
                rgb=full_rgb,
                ir=full_ir,
                dpi=out_dpi,
                bit_depth=effective_bpp,
                width_px=int(full_rgb.shape[1]),
                height_px=int(full_rgb.shape[0]),
                x_mm=max(0.0, (x_off_mud - x_origin_mud) * 25.4 / mud),
                y_mm=max(0.0, pano_start_hw_mud * 25.4 / mud - holder_y_origin_mm),
                w_mm=actual_w_mm,
                h_mm=actual_h_mm,
                elapsed_s=time.perf_counter() - t0,
                focus_pos=focus_pos,
                multisampling=effective_samples,
                tile_count=n_tiles,
                stitch_info={"seams": [asdict(s) for s in seam_stats], "frozen_tiles": frozen_tiles},
                exposures={int(k): int(v) for k, v in exposures.items()},
                dual_exposure=do_dual_exp,
                dual_exposure_ev=reported_dual_ev,
                dual_exposure_info=pano_dual_info,
            )
        except BaseException as exc:
            self._log_debug("scan_panorama_error", {"error": repr(exc)})
            needs_rec = isinstance(exc, TransportError) or isinstance(exc.__cause__, TransportError)
            self._cleanup_after_abort(needs_transport_recover=needs_rec)
            if self._is_cancel_exception(exc, cancel_event) and not isinstance(exc, InterruptedError):
                raise InterruptedError("사용자 요청으로 스캔이 취소되었습니다.") from exc
            raise
        finally:
            if reserved:
                try:
                    self.release()
                except Exception:
                    pass

    def calibrate_strip_y_offset(
        self,
        overview_result: "ScanResult",
        cancel_event: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> tuple[Optional[float], float, int]:
        """Run a fast single-pass scan_kind=0x01 probe and calibrate Y offset against the overview."""
        if self.is_single_slide_adapter:
            return None, 0.0, 1
        if (
            overview_result is None
            or overview_result.rgb is None
            or overview_result.rgb.size == 0
            or float(overview_result.h_mm) < 35.0
        ):
            return None, 0.0, 1

        self._prepare_and_wait_ready(cancel_event=cancel_event)
        if self.profile.model_key == "LS-9000":
            # LS-9000 holder overview uses exact scan_kind=0x01 stage coordinates (zero roller slip)
            self.set_y_offset_mm(0.0)
            return 0.0, 1.0, 1

        lead_mm = float(getattr(overview_result, "lead_prepended_mm", 0.0) or 0.0)
        is_ls5000 = self.profile.model_key == "LS-5000"
        if is_ls5000:
            # LS-5000: keep bd_starts[0] well inside [0..856] and match F1-F6 h_mud=5950
            if float(overview_result.h_mm) - lead_mm >= 76.0:
                candidates: list[tuple[int, float, float]] = [
                    (2, 38.0, self.max_single_pass_mm),
                    (1, 2.0, 26.0),
                ]
            else:
                candidates = [(1, 2.0, 26.0)]
            probe_offset = 1.0
        else:
            candidates = [(1, 8.0, 26.0)]
            if float(overview_result.h_mm) - lead_mm >= 76.0:
                candidates.append((2, 46.0, 26.0))
            probe_offset = 3.0 if self.profile.model_key == "LS-50" else self.default_y_offset_mm()

        # Check primary candidate central 70% contrast in overview; swap if primary looks blank
        ov_gray = _rgb_to_luma_01(overview_result.rgb)
        h_ov, w_ov = ov_gray.shape[:2]
        mm_per_px = float(overview_result.h_mm) / max(1, h_ov)
        x0 = max(1, int(w_ov * 0.15))
        x1 = min(w_ov - 1, int(w_ov * 0.85))
        if len(candidates) == 2 and x1 > x0:
            def _slice_std(y0_mm: float, h_mm: float) -> float:
                r0 = max(0, min(h_ov - 1, int(round(y0_mm / mm_per_px))))
                r1 = max(r0 + 1, min(h_ov, int(round((y0_mm + h_mm) / mm_per_px))))
                return float(np.std(ov_gray[r0:r1, x0:x1]))

            std1 = _slice_std(candidates[0][1] + lead_mm, candidates[0][2])
            std2 = _slice_std(candidates[1][1] + lead_mm, candidates[1][2])
            if std1 < 0.008 and std2 > std1:
                candidates = [candidates[1], candidates[0]]

        probe_dpi = 400 if is_ls5000 else 200
        best_conf = 0.0
        last_frame_idx = candidates[0][0]

        for idx, (frame_idx, probe_y_req, probe_h_mm) in enumerate(candidates):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("사용자 요청으로 작업이 중단되었습니다.")
            last_frame_idx = frame_idx

            def _probe_cb(frac: float, msg: str, c_idx: int = idx, f_num: int = frame_idx) -> None:
                if progress_cb:
                    base = c_idx / len(candidates)
                    progress_cb(
                        base + frac / len(candidates),
                        f"자동 Y보정 프로브 F{f_num} ({msg})",
                    )

            try:
                probe_res = self.scan_window(
                    x_mm=0.0,
                    y_mm=probe_y_req,
                    w_mm=self.max_x_mm,
                    h_mm=probe_h_mm,
                    dpi=probe_dpi,
                    bit_depth=14,
                    include_ir=False,
                    autofocus_first=False,
                    multisampling=1,
                    cancel_event=cancel_event,
                    progress_cb=_probe_cb,
                    skip_ae=True,
                    y_offset_mm=probe_offset,
                )
            except self.ScannerSenseError:
                if probe_dpi == 400:
                    raise
                probe_res = self.scan_window(
                    x_mm=0.0,
                    y_mm=probe_y_req,
                    w_mm=self.max_x_mm,
                    h_mm=probe_h_mm,
                    dpi=400,
                    bit_depth=14,
                    include_ir=False,
                    autofocus_first=False,
                    multisampling=1,
                    cancel_event=cancel_event,
                    progress_cb=_probe_cb,
                    skip_ae=True,
                    y_offset_mm=probe_offset,
                )

            y_sc = self.y_scale()
            measured, conf = estimate_y_offset_from_probe(
                overview_rgb=overview_result.rgb,
                overview_h_mm=float(overview_result.h_mm),
                probe_rgb=probe_res.rgb,
                probe_h_mm=float(probe_res.h_mm),
                probe_hw_y_mm=float(probe_res.y_mm),
                probe_req_y_mm=probe_y_req,
                y_scale=y_sc,
                overview_lead_mm=lead_mm,
            )
            matched_y_mm = (
                (float(probe_res.y_mm) - float(measured)) / max(1e-6, y_sc)
                if measured is not None
                else None
            )
            best_conf = max(best_conf, conf)
            self._log_debug("calibrate_strip_y_offset", {
                "frame": frame_idx,
                "probe_dpi": probe_res.dpi,
                "probe_hw_y_mm": f"{probe_res.y_mm:.2f}",
                "probe_req_y_mm": f"{probe_y_req:.2f}",
                "probe_h_mm": f"{probe_res.h_mm:.2f}",
                "ov_h_mm": f"{float(overview_result.h_mm):.2f}",
                "ov_h_px": int(overview_result.rgb.shape[0]),
                "matched_y_mm": f"{matched_y_mm:.2f}" if matched_y_mm is not None else "None",
                "measured_offset_mm": f"{measured:+.2f}" if measured is not None else "None",
                "confidence": f"{conf:.4f}",
            })
            if measured is not None:
                self.set_y_offset_mm(measured)
                if self.supports_roll_sections and self.roll_base_mm <= 0.0 and matched_y_mm is not None:
                    refined = self._calibrate_roll_y_scale(
                        overview_result,
                        lead_mm=lead_mm,
                        near_matched_y_mm=float(matched_y_mm),
                        near_hw_y_mm=float(probe_res.y_mm),
                        probe_dpi=int(probe_res.dpi),
                        cancel_event=cancel_event,
                        progress_cb=progress_cb,
                    )
                    if refined is not None:
                        measured = refined
                return measured, conf, frame_idx

        return None, best_conf, last_frame_idx

    def _calibrate_roll_y_scale(
        self,
        overview_result: "ScanResult",
        lead_mm: float,
        near_matched_y_mm: float,
        near_hw_y_mm: float,
        probe_dpi: int,
        cancel_event: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> Optional[float]:
        """Solve roll feed scale from a ~6-frame baseline, then refine it on a far frame of a full-roll preview."""
        refined: Optional[float] = None
        min_far_y_mm = 0.0
        for max_far_frames in (6.0, 30.0):
            step = self._roll_scale_probe(
                overview_result,
                lead_mm=lead_mm,
                near_matched_y_mm=near_matched_y_mm,
                near_hw_y_mm=near_hw_y_mm,
                probe_dpi=probe_dpi,
                max_far_frames=max_far_frames,
                min_far_y_mm=min_far_y_mm,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
            )
            if step is None:
                break
            refined, far_y_used = step
            min_far_y_mm = far_y_used + 6.0 * float(self.ROLL_FRAME_PITCH_MM)
        return refined

    def _roll_scale_probe(
        self,
        overview_result: "ScanResult",
        lead_mm: float,
        near_matched_y_mm: float,
        near_hw_y_mm: float,
        probe_dpi: int,
        max_far_frames: float,
        min_far_y_mm: float,
        cancel_event: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> Optional[tuple[float, float]]:
        """SA-30 roll mode: probe a second, far frame and solve feed scale + offset from the two matches.

        The fixed SA-21 feed ratio (LS50_Y_SCALE / LS5000_Y_SCALE) does not hold once the feeder runs
        in SA-30 mode, which shows up as frames drifting toward the next cut further down the roll.
        Returns (refined Y offset mm, far probe y mm), or None when the far probe is unusable (scale unchanged).
        """
        pitch_mm = float(self.ROLL_FRAME_PITCH_MM)
        probe_h_mm = float(self.max_single_pass_mm)
        ov_film_mm = float(overview_result.h_mm) - float(lead_mm)
        ov_gray = _rgb_to_luma_01(overview_result.rgb)
        h_ov, w_ov = ov_gray.shape[:2]
        mm_per_px = float(overview_result.h_mm) / max(1, h_ov)
        x0 = max(1, int(w_ov * 0.15))
        x1 = min(w_ov - 1, int(w_ov * 0.85))

        far_y = min(float(max_far_frames), np.floor((ov_film_mm - probe_h_mm - 2.0) / pitch_mm)) * pitch_mm
        while far_y - near_matched_y_mm >= 3.0 * pitch_mm - 1.0 and far_y >= float(min_far_y_mm):
            r0 = max(0, min(h_ov - 1, int(round((far_y + lead_mm) / mm_per_px))))
            r1 = max(r0 + 1, min(h_ov, int(round((far_y + lead_mm + probe_h_mm) / mm_per_px))))
            if x1 > x0 and float(np.std(ov_gray[r0:r1, x0:x1])) >= 0.008:
                break
            far_y -= pitch_mm
        else:
            self._log_debug("calibrate_roll_y_scale", {"skipped": "no far frame with image content"})
            return None

        cur_scale = self.y_scale()
        cur_offset = self.get_y_offset_mm()
        try:
            probe_res = self.scan_window(
                x_mm=0.0,
                y_mm=float(far_y),
                w_mm=self.max_x_mm,
                h_mm=probe_h_mm,
                dpi=int(probe_dpi),
                bit_depth=14,
                include_ir=False,
                autofocus_first=False,
                multisampling=1,
                cancel_event=cancel_event,
                progress_cb=(lambda frac, msg: progress_cb(frac, f"롤 이송 배율 프로브 ({msg})")) if progress_cb else None,
                skip_ae=True,
                y_offset_mm=cur_offset,
            )
        except InterruptedError:
            raise
        except Exception as exc:
            self._log_debug("calibrate_roll_y_scale", {"skipped": repr(exc)})
            return None

        far_off, far_conf = estimate_y_offset_from_probe(
            overview_rgb=overview_result.rgb,
            overview_h_mm=float(overview_result.h_mm),
            probe_rgb=probe_res.rgb,
            probe_h_mm=float(probe_res.h_mm),
            probe_hw_y_mm=float(probe_res.y_mm),
            probe_req_y_mm=float(far_y),
            y_scale=cur_scale,
            min_offset_mm=-20.0,
            max_offset_mm=25.0,
            overview_lead_mm=lead_mm,
        )
        details = {
            "model": self.profile.model_key,
            "near_matched_y_mm": f"{near_matched_y_mm:.2f}",
            "near_hw_y_mm": f"{near_hw_y_mm:.2f}",
            "far_req_y_mm": f"{far_y:.2f}",
            "far_hw_y_mm": f"{float(probe_res.y_mm):.2f}",
            "far_conf": f"{far_conf:.4f}",
            "prev_scale": f"{cur_scale:.5f}",
            "prev_offset_mm": f"{cur_offset:+.2f}",
        }
        if far_off is None:
            details["skipped"] = "far probe match failed"
            self._log_debug("calibrate_roll_y_scale", details)
            return None
        far_matched_y_mm = (float(probe_res.y_mm) - float(far_off)) / max(1e-6, cur_scale)
        span_mm = far_matched_y_mm - near_matched_y_mm
        new_scale = (float(probe_res.y_mm) - near_hw_y_mm) / span_mm if span_mm > 1.0 else 0.0
        details["far_matched_y_mm"] = f"{far_matched_y_mm:.2f}"
        details["new_scale"] = f"{new_scale:.5f}"
        if not (0.96 <= new_scale <= 1.05):
            details["skipped"] = "scale out of range"
            self._log_debug("calibrate_roll_y_scale", details)
            return None
        new_offset = round(near_hw_y_mm - new_scale * near_matched_y_mm, 2)
        self._roll_y_scale = float(new_scale)
        self.set_y_offset_mm(new_offset)
        details["new_offset_mm"] = f"{new_offset:+.2f}"
        self._log_debug("calibrate_roll_y_scale", details)
        return new_offset, float(far_y)

    def _prepend_overview_leading_edge(
        self,
        ov_result: "ScanResult",
        cancel_event: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> "ScanResult":
        """Probe hw_y=0..22mm with scan_kind=0x01 and prepend missing film leading edge onto 97-DPI overview."""
        if (
            ov_result is None
            or ov_result.rgb is None
            or ov_result.rgb.size == 0
            or float(ov_result.h_mm) < 20.0
        ):
            return ov_result

        h_ov, w_ov = ov_result.rgb.shape[:2]
        mm_per_px = float(ov_result.h_mm) / max(1, h_ov)
        tpl_h = min(h_ov // 2, max(16, int(round(12.0 / mm_per_px))))
        x0 = max(1, int(w_ov * 0.15))
        x1 = min(w_ov - 1, int(w_ov * 0.85))
        if x1 <= x0 or float(np.std(_rgb_to_luma_01(ov_result.rgb)[:tpl_h, x0:x1])) < 0.008:
            return ov_result

        self._overview_lead_mm = 0.0
        try:
            def _probe_cb(frac: float, msg: str) -> None:
                if progress_cb:
                    progress_cb(0.86 + 0.12 * frac, f"선단 누락 영역 스캔 중... ({msg})")

            probe_dpi = 400 if self.profile.model_key == "LS-5000" else 200
            try:
                probe_res = self.scan_window(
                    x_mm=0.0,
                    y_mm=0.0,
                    w_mm=self.max_x_mm,
                    h_mm=22.0,
                    dpi=probe_dpi,
                    bit_depth=14,
                    include_ir=False,
                    autofocus_first=False,
                    multisampling=1,
                    cancel_event=cancel_event,
                    progress_cb=_probe_cb,
                    skip_ae=True,
                    y_offset_mm=0.0,
                )
            except self.ScannerSenseError:
                if probe_dpi == 400:
                    raise
                probe_res = self.scan_window(
                    x_mm=0.0,
                    y_mm=0.0,
                    w_mm=self.max_x_mm,
                    h_mm=22.0,
                    dpi=400,
                    bit_depth=14,
                    include_ir=False,
                    autofocus_first=False,
                    multisampling=1,
                    cancel_event=cancel_event,
                    progress_cb=_probe_cb,
                    skip_ae=True,
                    y_offset_mm=0.0,
                )

            merged_rgb, prepended_mm, measured_offset_mm, conf = prepend_leading_edge_to_overview(
                overview_rgb=ov_result.rgb,
                overview_h_mm=float(ov_result.h_mm),
                probe_rgb=probe_res.rgb,
                probe_h_mm=float(probe_res.h_mm),
                y_scale=self.y_scale(),
            )
            self._log_debug("overview_prepend_lead", {
                "model": self.profile.model_key,
                "probe_dpi": probe_res.dpi,
                "prepended_mm": f"{prepended_mm:.3f}",
                "measured_offset_mm": f"{measured_offset_mm:+.2f}" if measured_offset_mm is not None else "None",
                "confidence": f"{conf:.4f}",
                "merged": merged_rgb is not None,
            })
            ov_result.y_offset_confidence = float(conf)
            if merged_rgb is not None and prepended_mm > 0.0:
                self._overview_lead_mm = float(prepended_mm)
                ov_result.rgb = merged_rgb
                ov_result.height_px = int(merged_rgb.shape[0])
                ov_result.h_mm = float(ov_result.h_mm) + float(prepended_mm)
                ov_result.lead_prepended_mm = float(prepended_mm)
        except InterruptedError:
            raise
        except Exception as exc:
            self._log_debug("overview_prepend_lead_fallback", {"error": repr(exc)})
        return ov_result

    def _probe_ls9000_overview_dpi(self) -> tuple[int, int, int]:
        """Probe LS-9000 native 83x83 overview mode (scan_kind=0x02, VPD 0xC1 0x0053) with 666x333 fallback."""
        if self._ls9000_overview_dpi_cache is not None:
            return self._ls9000_overview_dpi_cache
        mud = self.profile.mud
        min_x = max(666, int(self.profile.min_x_dpi or 666))
        min_y = max(333, int(self.profile.min_y_dpi or 333))
        candidates = (
            (83, 83, 0x02),     # Native LS-9000 VPD 0xC1 (0x0053) single-pass ~18s continuous overview!
            (100, 100, 0x01),
            (125, 125, 0x01),
            (200, 200, 0x01),
            (min_x, min_y, 0x01),
        )
        max_x_mud = max(16, self.profile.max_x_mud)
        tried: list[str] = []
        selected = (min_x, min_y, 0x01)
        for rx, ry, sk in candidates:
            px = max(1, mud // rx)
            py = max(1, mud // ry)
            eff_x = rx if sk == 0x02 else (mud // px)
            eff_y = ry if sk == 0x02 else (mud // py)
            lw = max(4, (max_x_mud // px) & ~1)
            lh = 8
            s_probe = self.set_window(
                wid=1,
                x_res=eff_x,
                y_res=eff_y,
                x_off_mud=0,
                y_off_mud=0,
                w_mud=lw * px,
                h_mud=lh * py,
                bpp=self.profile.max_bits,
                scan_kind=sk,
                exposure=80000,
            )
            tried.append(
                f"{eff_x}x{eff_y}(sk=0x{sk:02X})={'OK' if s_probe.is_ok else f'{s_probe.sense_key:02X}/{s_probe.asc:02X}'}"
            )
            if s_probe.is_ok:
                selected = (eff_x, eff_y, sk)
                break
        self._ls9000_overview_dpi_cache = selected
        self._log_debug(
            "ls9000_overview_dpi_probe",
            {"selected": f"{selected[0]}x{selected[1]}(sk=0x{selected[2]:02X})", "tried": tried},
        )
        return selected

    @staticmethod
    def _merge_ls9000_overview_parts(
        parts: list[np.ndarray],
        overlap_lines: list[int],
    ) -> np.ndarray:
        """Merge LS-9000 overview passes with defensive tail-drop trim and fast overlap seam alignment."""
        if not parts:
            return np.zeros((0, 0, 3), dtype=np.uint16)
        if len(parts) == 1:
            return parts[0]

        merged = parts[0]
        for idx in range(1, len(parts)):
            nxt = parts[idx]
            ov = max(0, int(overlap_lines[idx - 1]) if idx - 1 < len(overlap_lines) else 0)
            hp, w = merged.shape[:2]
            hn = nxt.shape[0]
            if ov <= 0 or hp <= ov + 4 or hn < 8:
                merged = np.concatenate([merged, nxt], axis=0)
                continue

            # 1. Defensive guard: trim any trailing dark optical-vignette lines on prev pass
            tail_check = min(hp, ov + 12)
            tail_means = merged[hp - tail_check : hp].mean(axis=(1, 2))
            ref_hi = float(np.percentile(tail_means[: max(1, tail_check // 2)], 75))
            trim_end = hp
            if ref_hi > 1500.0:
                dark_thresh = min(600.0, ref_hi * 0.25)
                while trim_end > hp - ov and float(merged[trim_end - 1].mean()) < dark_thresh:
                    trim_end -= 1

            # 2. Fast exact-cut alignment inside the overlap strip (absorbs Zone 0->1 ~1mm handover offset)
            nominal_cut = max(1, min(trim_end, hp - ov))
            best_cut = nominal_cut
            tpl_h = min(12, max(4, ov // 2), hn)
            search_margin = min(20, max(8, ov))
            x0 = max(0, int(w * 0.15))
            x1 = min(w, max(x0 + 8, int(w * 0.85)))
            sy0 = max(0, nominal_cut - search_margin)
            max_start = min(trim_end - tpl_h, nominal_cut + search_margin)
            if max_start >= sy0 and (x1 - x0) >= 8 and tpl_h >= 4:
                tpl = nxt[:tpl_h, x0:x1].mean(axis=2).astype(np.float32)
                if float(np.std(tpl)) > 150.0:
                    hay = merged[sy0 : max_start + tpl_h, x0:x1].mean(axis=2).astype(np.float32)
                    if cv2 is not None:
                        res = cv2.matchTemplate(hay, tpl, cv2.TM_SQDIFF)
                        min_val, _, min_loc, _ = cv2.minMaxLoc(res)
                        ry = int(min_loc[1])
                        rmse = float(np.sqrt(max(0.0, min_val) / float(tpl.size)))
                    else:
                        n_y = hay.shape[0] - tpl_h + 1
                        best_sq = float("inf")
                        ry = max(0, nominal_cut - sy0)
                        for cy in range(n_y):
                            diff = hay[cy : cy + tpl_h] - tpl
                            sq = float(np.sum(diff * diff))
                            if sq < best_sq:
                                best_sq = sq
                                ry = cy
                        rmse = float(np.sqrt(max(0.0, best_sq) / float(tpl.size)))
                    if rmse < 4000.0:
                        best_cut = sy0 + ry

            merged = np.concatenate([merged[:best_cut], nxt], axis=0)
        return merged

    @staticmethod
    def _calibrate_ls9000_overview_to_ref(
        ov_rgb: np.ndarray,
        ov_x_off_mud: int,
        ov_y_off_mud: int,
        ov_px: int,
        ov_py: int,
        ov_exposures: dict[int, int],
        ref_exposures: dict[int, int],
        ae_probe: Optional[dict],
    ) -> tuple[np.ndarray, dict[int, int], dict[int, float]]:
        """Normalize LS-9000 83x83 (scan_kind=0x02) raw DN to match calibrated scan_kind=0x01 at ref_exposures.

        LS-9000 firmware can run 83x83 (sk=0x02) at either ~1.0x or ~5.82x analog/LED gain relative to
        calibrated 666x333..4000 DPI (sk=0x01, w43=0x02) depending on firmware shading state.
        Comparing the exact overlapping physical ROI between the AE probe (sk=0x01) and the 83x83 overview
        measures the live per-channel gain ratio with zero extra scan time and scales ov_rgb 1:1 to ref_exposures.
        """
        default_gains = {1: 1.0, 2: 1.0, 3: 1.0}
        if (
            ae_probe is None
            or ov_rgb is None
            or ov_rgb.ndim != 3
            or ov_rgb.shape[2] < 3
            or ov_rgb.dtype != np.uint16
            or ov_px <= 0
            or ov_py <= 0
        ):
            return ov_rgb, dict(ref_exposures), default_gains

        probe_rgb = ae_probe.get("rgb")
        probe_exp = ae_probe.get("exposures")
        if (
            not isinstance(probe_rgb, np.ndarray)
            or probe_rgb.ndim != 3
            or probe_rgb.shape[2] < 3
            or probe_rgb.size == 0
            or not isinstance(probe_exp, dict)
        ):
            return ov_rgb, dict(ref_exposures), default_gains

        h_ov, w_ov = ov_rgb.shape[:2]
        ov_hw_x_end = int(ov_x_off_mud) + w_ov * int(ov_px)
        pr_x0 = int(ae_probe.get("x_off_mud", 0))
        pr_w = max(1, int(ae_probe.get("w_mud", 0)))
        pr_x1 = pr_x0 + pr_w
        pr_y0 = int(ae_probe.get("y_off_mud", 0))
        pr_h = max(1, int(ae_probe.get("h_mud", 0)))
        pr_y1 = pr_y0 + pr_h

        # Trim 10% on each X side of both ROIs to avoid 1-pixel edge quantization mismatch.
        # Note: _scan_single_tile mirrors X via ::-1, so col=0 corresponds to high hw_x (ov_hw_x_end / pr_x1).
        trim_x_mud = int(round(pr_w * 0.10))
        x_a = pr_x0 + trim_x_mud
        x_b = pr_x1 - trim_x_mud
        c0 = max(0, min(w_ov - 1, int(round((ov_hw_x_end - x_b) / float(ov_px)))))
        c1 = max(c0 + 1, min(w_ov, int(round((ov_hw_x_end - x_a) / float(ov_px)))))
        r0 = max(0, min(h_ov - 1, int(round((pr_y0 - int(ov_y_off_mud)) / float(ov_py)))))
        r1 = max(r0 + 1, min(h_ov, int(round((pr_y1 - int(ov_y_off_mud)) / float(ov_py)))))

        w_pr = probe_rgb.shape[1]
        pc0 = max(0, min(w_pr - 1, int(round(w_pr * 0.10))))
        pc1 = max(pc0 + 1, min(w_pr, int(round(w_pr * 0.90))))

        ov_roi = ov_rgb[r0:r1, c0:c1, :3]
        pr_roi = probe_rgb[:, pc0:pc1, :3]
        if ov_roi.shape[0] < 2 or ov_roi.shape[1] < 4 or pr_roi.shape[0] < 2 or pr_roi.shape[1] < 4:
            return ov_rgb, dict(ref_exposures), default_gains

        ov_h_roi, ov_w_roi = ov_roi.shape[:2]
        if cv2 is not None:
            pr_ds = cv2.resize(
                pr_roi.astype(np.float32),
                (ov_w_roi, ov_h_roi),
                interpolation=cv2.INTER_AREA,
            )
        else:
            ys = np.linspace(0, pr_roi.shape[0] - 1, ov_h_roi).round().astype(np.intp)
            xs = np.linspace(0, pr_roi.shape[1] - 1, ov_w_roi).round().astype(np.intp)
            pr_ds = pr_roi[np.ix_(ys, xs)].astype(np.float32)

        ov_f = ov_roi.astype(np.float32)
        scales: dict[int, float] = {}
        measured_gains: dict[int, float] = {}
        for idx, wid in enumerate((1, 2, 3)):
            p_ch = pr_ds[..., idx]
            o_ch = ov_f[..., idx]
            e_ref = float(ref_exposures.get(wid, 0) or 0)
            e_pr = float(probe_exp.get(wid, 0) or 0)
            e_ov = float(ov_exposures.get(wid, 0) or 0)
            if e_ref <= 0.0 or e_pr <= 0.0 or e_ov <= 0.0:
                scales[wid] = 1.0
                measured_gains[wid] = 1.0
                continue
            valid = (p_ch >= 200.0) & (p_ch <= 58000.0) & (o_ch >= 200.0) & (o_ch <= 58000.0)
            if int(np.count_nonzero(valid)) < max(8, int(p_ch.size * 0.15)):
                valid = (p_ch >= 80.0) & (p_ch <= 63000.0) & (o_ch >= 80.0) & (o_ch <= 63000.0)
            if int(np.count_nonzero(valid)) < 4:
                scales[wid] = 1.0
                measured_gains[wid] = round(e_ref / e_ov, 4)
                continue
            raw_pr_over_ov = float(np.sum(p_ch[valid])) / max(1.0, float(np.sum(o_ch[valid])))
            scale_c = raw_pr_over_ov * (e_ref / e_pr)
            scale_c = float(max(0.15, min(10.0, scale_c)))
            scales[wid] = scale_c
            measured_gains[wid] = round(e_ref / max(1.0, e_ov * scale_c), 4)

        if any(abs(scales[w] - 1.0) > 0.02 for w in (1, 2, 3)):
            out = np.empty_like(ov_rgb)
            for idx, wid in enumerate((1, 2, 3)):
                out[..., idx] = np.clip(
                    np.rint(ov_rgb[..., idx].astype(np.float32) * np.float32(scales[wid])),
                    0.0,
                    65535.0,
                ).astype(np.uint16)
            return out, dict(ref_exposures), measured_gains

        return ov_rgb, dict(ref_exposures), measured_gains

    def _scan_ls9000_holder_overview(
        self,
        length_mm: float,
        height_mm: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
        skip_ae: bool = False,
        film_type: str = "color_negative",
        t0: Optional[float] = None,
    ) -> ScanResult:
        """Scan LS-9000 holder overview in 3 non-vignetting passes (Pass 1 <=74mm, Pass 2..N <=63mm, 2mm overlap)."""
        if t0 is None:
            t0 = time.perf_counter()
        mud = self.profile.mud
        max_y_mud = self._max_y_span_mud()
        max_x_mud = self.profile.max_x_mud

        reserved = False
        try:
            s_res = self._retry_on_sequence_error(self.reserve, cancel_event=cancel_event)
            if not s_res.is_ok and not s_res.is_unit_attention:
                raise self.ScannerSenseError(s_res, f"스캐너 점유(RESERVE) 실패: {s_res.summary_ko()}")
            reserved = s_res.is_ok

            s_ms = self._retry_on_sequence_error(
                lambda: self.mode_select_mud(self.profile.mud),
                cancel_event=cancel_event,
            )
            if not s_ms.is_ok:
                raise self.ScannerSenseError(s_ms, f"MODE SELECT({self.profile.mud}) 실패: {s_ms.summary_ko()}")

            # Probe native 83x83 (scan_kind=0x02) single-pass overview first, with 666x333 3-pass fallback
            x_dpi, y_dpi, ov_scan_kind = self._probe_ls9000_overview_dpi()
            px = max(1, mud // x_dpi)
            py = max(1, mud // y_dpi)

            eff_w_mm = min(self.strip_height_mm, float(height_mm)) if height_mm is not None else self.strip_height_mm
            x_origin_mud = self._ls9000_holder_x_origin_mud()
            y_origin_mm = self._ls9000_holder_y_origin_mm()
            y_origin_mud = min(max(0, int(round(y_origin_mm * mud / 25.4))), max(0, max_y_mud - py * 8))
            avail_y_mud = max(py * 8, max_y_mud - y_origin_mud)
            max_len_mm = avail_y_mud * 25.4 / mud
            target_len_mm = min(float(length_mm), max_len_mm)
            total_h_mud = min(avail_y_mud, max(py * 8, (int(round(target_len_mm * mud / 25.4)) // py) * py))
            req_w_mud = min(max_x_mud, int(round(eff_w_mm * mud / 25.4)))
            max_even_lw = max(4, (max_x_mud // px) & ~1)
            lw = min(max_even_lw, max(4, int(round(req_w_mud / (2.0 * px))) * 2))
            # Anchor overview to x_mm=0.0 (top edge) so trimming eff_w_mm excludes the lower 3.4mm FH-869 metal rail
            hw_x_off_mud = x_origin_mud + max(0, max_x_mud - lw * px)

            total_lines = max(8, total_h_mud // py)
            tile_ranges: list[tuple[int, int]] = []
            overlap_lines_list: list[int] = []
            if ov_scan_kind == 0x02:
                # Native LS-9000 83x83 DPI continuous overview (VPD 0xC1 0x0053):
                # sweeps the ENTIRE 196..211 mm holder in 1 seamless ~18s pass with exact pitch=48 MUD/line!
                tile_ranges.append((y_origin_mud, total_lines * py))
            else:
                # Fallback 666x333 (scan_kind=0x01) non-vignetting 3-pass budget:
                # Pass 1 (Zone 0) <= 80.5 mm (safe inside 83.67 mm); Pass 2..N (Zone 1/2) <= 63.0 mm with 2.0 mm overlap.
                pass1_cap_lines = max(8, min(self.profile.slot_max_h_mud, int(round(80.5 * mud / 25.4))) // py)
                rest_cap_lines = max(8, min(self.profile.slot_max_h_mud, int(round(63.0 * mud / 25.4))) // py)
                ov_lines_nom = max(4, int(round(2.0 * mud / 25.4)) // py)

                if total_lines <= pass1_cap_lines:
                    tile_ranges.append((y_origin_mud, total_lines * py))
                else:
                    step_cap = max(8, rest_cap_lines - ov_lines_nom)
                    rem_after_p1 = total_lines - pass1_cap_lines
                    n_rest = max(1, (rem_after_p1 + step_cap - 1) // step_cap)
                    p1_lines = max(
                        min(pass1_cap_lines, total_lines - n_rest * step_cap),
                        min(pass1_cap_lines, (total_lines + n_rest) // (n_rest + 1)),
                    )
                    rem_lines = total_lines - p1_lines
                    if rem_lines > n_rest * step_cap:
                        p1_lines = min(pass1_cap_lines, total_lines - n_rest * step_cap)
                        rem_lines = total_lines - p1_lines
                    tile_ranges.append((y_origin_mud, p1_lines * py))
                    cur_end_line = p1_lines
                    base_step = rem_lines // n_rest
                    extra_step = rem_lines % n_rest
                    for ri in range(n_rest):
                        net_step = base_step + (1 if ri < extra_step else 0)
                        start_line = max(0, cur_end_line - ov_lines_nom)
                        actual_ov = cur_end_line - start_line
                        span_lines = min(rest_cap_lines, actual_ov + net_step)
                        tile_ranges.append((y_origin_mud + start_line * py, span_lines * py))
                        overlap_lines_list.append(actual_ov)
                        cur_end_line = start_line + span_lines

            if progress_cb:
                progress_cb(0.04, "홀더 기준 자동 노출(AE) 측정 중...")
            # Run real hardware AE ONCE before Pass 1 (or single fixed-exposure gain probe for LS-9000 slides)
            # so '스트립 컬러,노출 잠금' and IT8 ICC slide scans share exact 1:1 hardware RGB exposure.
            ae_py = max(1, mud // max(333, int(self.profile.min_y_dpi or 333)))
            ae_rel_mm = 18.0 if self._is_ls9000_fh835m_holder() else min(28.0, max(12.0, target_len_mm * 0.20))
            ae_y = min(
                max(y_origin_mud, y_origin_mud + int(round(ae_rel_mm * mud / 25.4))),
                max(0, max_y_mud - ae_py * 32),
            )
            ae_w_mud = max(px * 4, int(lw * px * 0.70))
            max_hw_x_end = x_origin_mud + max_x_mud
            ae_x_mud = min(max(x_origin_mud, hw_x_off_mud + int(lw * px * 0.15)), max(0, max_hw_x_end - ae_w_mud))
            self._last_ls9000_ae_probe = None
            if skip_ae and film_type in ("slide_positive", "positive"):
                exposures = dict(self.LS9000_SLIDE_FIXED_EXPOSURES)
                self._cached_exposures = dict(exposures)
                # Capture a fast 32-line sk=0x01 reference probe at LS9000_SLIDE_FIXED_EXPOSURES so
                # _calibrate_ls9000_overview_to_ref() measures live 83x83 hardware gain (1.0x vs 5.82x).
                pr_px = max(1, mud // max(666, int(self.profile.min_x_dpi or 666)))
                pr_lw = max(4, (min(ae_w_mud, max_hw_x_end - ae_x_mud) // pr_px) & ~1)
                pr_rgb, _ = self._scan_single_tile(
                    x_off_mud=ae_x_mud,
                    y_off_mud=ae_y,
                    lw=pr_lw,
                    lh=32,
                    pitch=pr_px,
                    real_dpi=mud // pr_px,
                    bit_depth=16,
                    include_ir=False,
                    exposures=exposures,
                    cancel_event=cancel_event,
                    y_dpi=mud // ae_py,
                    pitch_y=ae_py,
                    skip_shading=False,
                )
                self._last_ls9000_ae_probe = {
                    "x_off_mud": ae_x_mud,
                    "y_off_mud": ae_y,
                    "w_mud": pr_lw * pr_px,
                    "h_mud": 32 * ae_py,
                    "exposures": dict(exposures),
                    "rgb": pr_rgb,
                }
            else:
                exposures = self._measure_ls9000_auto_exposure(
                    x_off_mud=ae_x_mud,
                    y_off_mud=ae_y,
                    w_mud=ae_w_mud,
                    h_mud=ae_py * 32,
                    cancel_event=cancel_event,
                    target_dn=28000.0,
                    max_exp=1_400_000,
                )
            self._strip_overview_exposures = dict(exposures)
            if ov_scan_kind == 0x02:
                # Scan 83x83 (scan_kind=0x02) with conservative /LS9000_OVERVIEW83_GAIN headroom so highlights
                # never clip if firmware selects the ~5.82x gain step; after readout, dynamically measure the
                # actual live gain ratio against the sk=0x01 AE probe and normalize raw DN 1:1 to exposures.
                tile_exposures = {
                    k: max(5000, int(round(v / self.LS9000_OVERVIEW83_GAIN)))
                    for k, v in exposures.items()
                }
                equiv_ov_exposures = dict(exposures)
            else:
                tile_exposures = dict(exposures)
                equiv_ov_exposures = dict(exposures)

            parts_u16: list[np.ndarray] = []
            pass_timings: list[dict[str, float]] = []
            n_tiles = max(1, len(tile_ranges))
            for ti, (ty_mud, th_mud) in enumerate(tile_ranges):
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("사용자 요청으로 홀더 프리뷰가 중단되었습니다.")
                tlh = max(2, th_mud // py)

                def _tile_cb(frac: float, msg: str, idx: int = ti) -> None:
                    if progress_cb:
                        overall = 0.08 + 0.90 * ((idx + frac) / n_tiles)
                        if n_tiles == 1:
                            progress_cb(overall, f"홀더 전체 고속 프리뷰 ({msg})")
                        else:
                            progress_cb(overall, f"홀더 프리뷰 구간 {idx + 1}/{n_tiles} ({msg})")

                # Pass 1 sends linear LUT + standard shading calibration (w43=0x02);
                # Passes 2..N skip redundant LUT, shading calibration (w43=0x04), and GET WINDOW.
                t_info: dict[str, float] = {}
                t_rgb, _ = self._scan_single_tile(
                    x_off_mud=hw_x_off_mud,
                    y_off_mud=ty_mud,
                    lw=lw,
                    lh=tlh,
                    pitch=px,
                    real_dpi=x_dpi,
                    bit_depth=16,
                    include_ir=False,
                    exposures=tile_exposures,
                    cancel_event=cancel_event,
                    progress_cb=_tile_cb,
                    y_dpi=y_dpi,
                    pitch_y=py,
                    skip_shading=(ti > 0),
                    skip_get_window=(ti > 0),
                    skip_lut=(ti > 0),
                    scan_kind=ov_scan_kind,
                    timing_out=t_info,
                )
                t_info["hw_y0_mm"] = round(ty_mud * 25.4 / mud, 2)
                t_info["hw_h_mm"] = round(th_mud * 25.4 / mud, 2)
                pass_timings.append(t_info)
                parts_u16.append(t_rgb)

            if not parts_u16:
                raise RuntimeError("LS-9000 홀더 프리뷰 이미지를 수신하지 못했습니다.")

            t_merge0 = time.perf_counter()
            full_raw_u16 = self._merge_ls9000_overview_parts(parts_u16, overlap_lines_list)
            measured_ov83_gain: dict[int, float] = {1: 1.0, 2: 1.0, 3: 1.0}
            if ov_scan_kind == 0x02:
                full_raw_u16, equiv_ov_exposures, measured_ov83_gain = self._calibrate_ls9000_overview_to_ref(
                    ov_rgb=full_raw_u16,
                    ov_x_off_mud=hw_x_off_mud,
                    ov_y_off_mud=y_origin_mud,
                    ov_px=px,
                    ov_py=py,
                    ov_exposures=tile_exposures,
                    ref_exposures=exposures,
                    ae_probe=self._last_ls9000_ae_probe,
                )
            actual_w_mm = lw * px * 25.4 / mud
            actual_h_mm = full_raw_u16.shape[0] * py * 25.4 / mud

            # Keep native square 83 DPI directly (zero resample loss); resample asymmetric 666x333 to 120 DPI
            if ov_scan_kind == 0x02 and x_dpi == y_dpi:
                disp_dpi = y_dpi
                disp_rgb = np.ascontiguousarray(full_raw_u16)
            else:
                disp_dpi = min(120, y_dpi)
                out_w = max(32, int(round(actual_w_mm * disp_dpi / 25.4)))
                out_h = max(32, int(round(actual_h_mm * disp_dpi / 25.4)))
                if cv2 is not None:
                    disp_rgb = np.ascontiguousarray(
                        cv2.resize(full_raw_u16, (out_w, out_h), interpolation=cv2.INTER_AREA)
                    )
                else:
                    ys = np.linspace(0, max(0, full_raw_u16.shape[0] - 1), out_h).round().astype(np.intp)
                    xs = np.linspace(0, max(0, full_raw_u16.shape[1] - 1), out_w).round().astype(np.intp)
                    disp_rgb = np.ascontiguousarray(full_raw_u16[np.ix_(ys, xs)])
            merge_resize_s = time.perf_counter() - t_merge0
            grand_total_s = time.perf_counter() - t0

            self._log_debug("ls9000_overview_perf", {
                "hw_dpi": f"{x_dpi}x{y_dpi}(sk=0x{ov_scan_kind:02X})",
                "out_dpi": disp_dpi,
                "n_passes": n_tiles,
                "exposures": exposures,
                "tile_exposures": tile_exposures,
                "measured_ov83_gain": measured_ov83_gain,
                "passes": pass_timings,
                "merge_resize_s": f"{merge_resize_s:.3f}",
                "grand_total_s": f"{grand_total_s:.2f}",
                "out_shape": list(disp_rgb.shape),
                "actual_mm": f"{actual_w_mm:.2f}x{actual_h_mm:.2f}",
            })

            if progress_cb:
                progress_cb(1.0, "홀더 프리뷰 완료")

            res = ScanResult(
                rgb=disp_rgb,
                ir=None,
                dpi=disp_dpi,
                bit_depth=16,
                width_px=int(disp_rgb.shape[1]),
                height_px=int(disp_rgb.shape[0]),
                x_mm=0.0,
                y_mm=0.0,
                w_mm=actual_w_mm,
                h_mm=actual_h_mm,
                elapsed_s=grand_total_s,
                exposures={int(k): int(v) for k, v in equiv_ov_exposures.items()},
            )
            self._last_overview_result = res
            return res
        except BaseException as exc:
            self._log_debug("scan_ls9000_overview_error", {"error": repr(exc)})
            needs_rec = isinstance(exc, TransportError) or isinstance(exc.__cause__, TransportError)
            self._cleanup_after_abort(needs_transport_recover=needs_rec)
            if self._is_cancel_exception(exc, cancel_event) and not isinstance(exc, InterruptedError):
                raise InterruptedError("사용자 요청으로 홀더 프리뷰가 중단되었습니다.") from exc
            raise
        finally:
            if reserved:
                try:
                    self.release()
                except Exception:
                    pass

    def scan_strip_overview(
        self,
        dpi: int = 100,
        length_mm: float = 232.0,
        height_mm: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
        prepend_lead: bool = True,
        skip_ae: bool = False,
        film_type: str = "color_negative",
        use_continuous: bool = True,
        roll_full_preview: bool = False,
    ) -> ScanResult:
        """Scan 6-slot 35mm strip panorama at fast 100 DPI (or LS-9000 holder overview) with shared AE.

        roll_full_preview: SA-30 roll feeders only - run the continuous 97 DPI overview over every
        addressable slot (up to 40 frames) in one pass instead of the fixed ~303 mm SA-21 window.
        """
        t0 = time.perf_counter()
        self._overview_lead_mm = 0.0
        self._prepare_and_wait_ready(cancel_event=cancel_event)

        if self.profile.model_key == "LS-9000":
            return self._scan_ls9000_holder_overview(
                length_mm=min(float(length_mm), self.strip_length_mm) if length_mm > 0 else self.strip_length_mm,
                height_mm=height_mm,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
                skip_ae=skip_ae,
                film_type=film_type,
                t0=t0,
            )

        if self.is_single_slide_adapter:
            eff_height_mm = min(float(height_mm), self.max_x_mm) if height_mm is not None else self.max_x_mm
            slide_len_mm = (
                min(float(length_mm), self.max_single_pass_mm)
                if float(length_mm) > 0.0
                else self.max_single_pass_mm
            )
            res = self.scan_window(
                x_mm=0.0,
                y_mm=0.0,
                w_mm=eff_height_mm,
                h_mm=slide_len_mm,
                dpi=400,
                bit_depth=14,
                include_ir=False,
                autofocus_first=False,
                multisampling=1,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
                skip_ae=skip_ae,
                y_offset_mm=0.0,
                film_type=film_type,
            )
            ov_exp = res.exposures or self._cached_exposures
            if ov_exp:
                self._strip_overview_exposures = dict(ov_exp)
            ov_res = ScanResult(
                rgb=res.rgb,
                ir=None,
                dpi=res.dpi,
                bit_depth=res.bit_depth,
                width_px=res.width_px,
                height_px=res.height_px,
                x_mm=0.0,
                y_mm=0.0,
                w_mm=res.w_mm,
                h_mm=res.h_mm,
                elapsed_s=time.perf_counter() - t0,
                exposures=dict(ov_exp) if ov_exp else None,
            )
            self._last_overview_result = ov_res
            return ov_res

        eff_height_mm = float(height_mm) if height_mm is not None else self.max_x_mm
        max_addressable_mm = self.profile.max_slots * self.profile.slot_pitch_mud * 25.4 / self.profile.mud
        clamped_len_mm = min(float(length_mm), max_addressable_mm)
        pitch, real_dpi, x_off_mud, _, lw, total_h_mud = self._compute_window_geometry(
            x_mm=0.0, y_mm=0.0, w_mm=eff_height_mm, h_mm=clamped_len_mm, dpi=dpi
        )

        cont_result: Optional[ScanResult] = None
        b4_film_ejected = False
        reserved = False
        try:
            s_res = self._retry_on_sequence_error(self.reserve, cancel_event=cancel_event)
            if not s_res.is_ok and not s_res.is_unit_attention:
                raise self.ScannerSenseError(s_res, f"스캐너 점유(RESERVE) 실패: {s_res.summary_ko()}")
            reserved = s_res.is_ok

            s_ms = self._retry_on_sequence_error(
                lambda: self.mode_select_mud(self.profile.mud),
                cancel_event=cancel_event,
            )
            if not s_ms.is_ok:
                raise self.ScannerSenseError(s_ms, f"MODE SELECT({self.profile.mud}) 실패: {s_ms.summary_ko()}")
            try:
                self.set_frame_table_8f(
                    [i * self.profile.slot_pitch_mud for i in range(self.profile.max_slots)]
                )
            except Exception:
                pass

            is_slide_film = str(film_type).strip().lower() in ("positive", "slide_positive")
            if is_slide_film and skip_ae:
                exposures = dict(self.SLIDE_FIXED_EXPOSURES)
            else:
                exposures = self._cached_exposures or {1: 72851, 2: 112781, 3: 126529}
            self._strip_overview_exposures = dict(exposures)

            # SA-30 롤 구간(2구간 이후)은 연속 프리뷰(hw_y=0 고정) 대신 절대 Y 슬롯 분할 프리뷰를 사용한다
            roll_origin_mud = self._roll_section_origin_mud()

            # Try continuous 97-DPI strip scan (0xE0/0xB4 -> 0xC1 -> scan_kind=0x02)
            # SA-30 롤 전체 고속 프리뷰: 연속 프리뷰 창 길이를 전체 슬롯(최대 40컷)으로 늘린다.
            # 펌웨어가 긴 창을 거부하면 표준 길이(~303mm)로 재시도하고 이후에는 표준 길이만 쓴다.
            roll_full_h_mud = 0
            if (
                roll_full_preview
                and use_continuous
                and roll_origin_mud is None
                and self.supports_roll_sections
                and not self._roll_full_preview_unsupported
            ):
                roll_full_h_mud = int(self.profile.max_slots) * int(self.profile.slot_pitch_mud)

            if use_continuous and roll_origin_mud is None:
                cont_done = False
                b4_active = False
                try:
                    is_ved = self.profile.model_key in ("LS-50", "LS-5000")
                    cont_dpi = _VED_OVERVIEW_DPI
                    cont_pitch = max(1, self.profile.mud // cont_dpi)
                    if is_ved:
                        cont_lw = _VED_OVERVIEW_WIDTH_PX
                        cont_w_mud = self.profile.max_x_mud
                        cont_h_mud = _VED_OVERVIEW_LENGTH_MUD
                        cont_line_bytes = _VED_OVERVIEW_LINE_BYTES
                        chunk_bytes = 131072
                        line_pitch_mud = (
                            self.LS5000_OVERVIEW_LINE_PITCH_MUD
                            if self.profile.model_key == "LS-5000"
                            else self.LS50_OVERVIEW_LINE_PITCH_MUD
                        )
                    else:
                        cont_lw = max(2, (self.profile.max_x_mud // cont_pitch) & ~1)
                        cont_w_mud = self.profile.max_x_mud
                        cont_h_mud = _VED_OVERVIEW_LENGTH_MUD
                        cont_line_bytes = cont_lw * 3 * 2
                        chunk_bytes = cont_lw * 64 * 3 * 2
                        line_pitch_mud = cont_pitch + 1

                    std_cont_h_mud = cont_h_mud
                    cont_bpp = self.profile.max_bits

                    cont_ok = False
                    for cont_attempt in range(2):
                        cont_h_mud = roll_full_h_mud if roll_full_h_mud > std_cont_h_mud else std_cont_h_mud
                        cont_lh = max(2, cont_h_mud // cont_pitch)
                        # Both LS-50 and LS-4000 require standard 6-slot boundaries loaded before 0xE0/0xB4
                        s_pre_bd = self._retry_on_ua(
                            lambda: self.set_strip_boundaries(
                                n_frames=self.profile.max_slots,
                                frame_step_mud=self.profile.slot_pitch_mud,
                                max_x_mud=self.profile.max_x_mud,
                            )
                        )
                        if not s_pre_bd.is_ok:
                            if cont_attempt == 0:
                                self._log_debug("scan_strip_overview_cont_abort", {
                                    "stage": "set_strip_boundaries",
                                    "attempt": cont_attempt,
                                    "sense": s_pre_bd.summary_ko(),
                                })
                                try:
                                    self.abort()
                                    self.wait_ready(timeout_s=10.0, poll_interval_s=0.05, cancel_event=cancel_event)
                                    self._retry_on_ua(lambda: self.mode_select_mud(self.profile.mud))
                                    self._retry_on_ua(
                                        lambda: self.set_frame_table_8f(
                                            [i * self.profile.slot_pitch_mud for i in range(self.profile.max_slots)]
                                        )
                                    )
                                except InterruptedError:
                                    raise
                                except Exception:
                                    pass
                                continue
                            raise self.ScannerSenseError(s_pre_bd, f"PRE-BOUNDARY 실패: {s_pre_bd.summary_ko()}")

                        s_b4 = self._retry_on_ua(
                            lambda: self.vendor_write_e0(0xB4, bytes.fromhex("0000000e1000000001"))
                        )
                        s_c1_str = "skipped"
                        if s_b4.is_ok:
                            b4_active = True
                            s_c1 = self.vendor_trigger_c1()
                            s_c1_str = s_c1.summary_ko()
                            if s_c1.is_ok or s_c1.is_busy_warming_up:
                                self.wait_ready(timeout_s=30.0, poll_interval_s=0.05, cancel_event=cancel_event)
                        self._log_debug("scan_strip_overview_b4", {
                            "model": self.profile.model_key,
                            "attempt": cont_attempt,
                            "s_b4": s_b4.summary_ko(),
                            "s_c1": s_c1_str,
                        })

                        cont_ok = s_b4.is_ok
                        if cont_ok:
                            for wid in (1, 2, 3):
                                s_sw = self._retry_on_ua(
                                    lambda w_id=wid: self.set_window(
                                        wid=w_id,
                                        x_res=cont_dpi,
                                        y_res=cont_dpi,
                                        x_off_mud=0,
                                        y_off_mud=0,
                                        w_mud=cont_w_mud,
                                        h_mud=cont_h_mud,
                                        bpp=cont_bpp,
                                        scan_kind=0x02,
                                        exposure=exposures.get(w_id, 100000),
                                    )
                                )
                                if not s_sw.is_ok:
                                    self._log_debug("scan_strip_overview_cont_abort", {
                                        "stage": "set_window",
                                        "attempt": cont_attempt,
                                        "wid": wid,
                                        "sense": s_sw.summary_ko(),
                                    })
                                    cont_ok = False
                                    break
                        if cont_ok:
                            for wid in (1, 2, 3):
                                s_lut = self.send_linear_lut(wid, bit_depth=cont_bpp)
                                if not s_lut.is_ok:
                                    self._log_debug("scan_strip_overview_cont_abort", {
                                        "stage": "send_linear_lut",
                                        "attempt": cont_attempt,
                                        "wid": wid,
                                        "sense": s_lut.summary_ko(),
                                    })
                                    cont_ok = False
                                    break

                        if cont_ok:
                            break
                        if roll_full_h_mud:
                            self._log_debug("scan_strip_overview_roll_full_rejected", {
                                "model": self.profile.model_key,
                                "h_mud": roll_full_h_mud,
                                "attempt": cont_attempt,
                            })
                            self._roll_full_preview_unsupported = True
                            roll_full_h_mud = 0
                        if cont_attempt == 0:
                            if b4_active:
                                try:
                                    self.vendor_write_e0(0xB4, bytes(9))
                                    self.vendor_trigger_c1()
                                    self.wait_ready(timeout_s=15.0, poll_interval_s=0.05, cancel_event=cancel_event)
                                except InterruptedError:
                                    raise
                                except Exception:
                                    pass
                                b4_active = False
                            try:
                                self.abort()
                                self.wait_ready(timeout_s=10.0, poll_interval_s=0.05, cancel_event=cancel_event)
                                self._retry_on_ua(lambda: self.mode_select_mud(self.profile.mud))
                                self._retry_on_ua(
                                    lambda: self.set_frame_table_8f(
                                        [i * self.profile.slot_pitch_mud for i in range(self.profile.max_slots)]
                                    )
                                )
                            except InterruptedError:
                                raise
                            except Exception:
                                pass

                    d87_24 = b""
                    if cont_ok:
                        s_sc = self._issue_scan([1, 2, 3])
                        is_d87_handshake = (
                            s_sc.sense_key == 0x09 and s_sc.asc == 0x80 and s_sc.ascq == 0x01
                        )
                        if s_sc.is_ok or is_d87_handshake:
                            _, s_d87_6 = self.transport.execute_cdb(
                                bytes([0x28, 0x00, 0x87, 0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x80]),
                                direction=ScannerTransport.DIR_IN,
                                alloc_len=6,
                            )
                            d87_24, s_d87_24 = self.transport.execute_cdb(
                                bytes([0x28, 0x00, 0x87, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x80]),
                                direction=ScannerTransport.DIR_IN,
                                alloc_len=24,
                            )
                            if is_d87_handshake:
                                s_sc = self._issue_scan([1, 2, 3])
                                self._log_debug("scan_strip_overview_d87_handshake", {
                                    "model": self.profile.model_key,
                                    "s_d87_6": s_d87_6.summary_ko(),
                                    "s_d87_24": s_d87_24.summary_ko(),
                                    "reissued_sense": s_sc.summary_ko(),
                                })
                        else:
                            self._log_debug("scan_strip_overview_cont_abort", {
                                "stage": "issue_scan",
                                "sense": s_sc.summary_ko(),
                            })
                            if roll_full_h_mud:
                                self._roll_full_preview_unsupported = True
                    else:
                        s_sc = None

                    if s_sc is not None and s_sc.is_ok:
                        if progress_cb:
                            progress_cb(
                                0.15,
                                "롤 전체 고속 연속 스캔 중 (97 DPI)..." if roll_full_h_mud else "고속 연속 스트립 스캔 중 (97 DPI)...",
                            )
                        self.wait_ready(timeout_s=30.0, poll_interval_s=0.05, cancel_event=cancel_event)
                        gw1 = b""
                        for wid in (1, 2, 3):
                            gw = self.get_window(wid)
                            if wid == 1:
                                gw1 = gw

                        total_bytes = cont_lh * cont_line_bytes
                        buf = bytearray()
                        read_chunks = 0
                        last_read_sense: Optional[SenseInfo] = None
                        t_read0 = time.perf_counter()
                        while len(buf) < total_bytes:
                            if cancel_event is not None and cancel_event.is_set():
                                raise InterruptedError("사용자 중단")
                            want = min(chunk_bytes, total_bytes - len(buf))
                            cdb = bytes([
                                0x28, 0x00, 0x00, 0x00, 0x00, 0x00,
                                (want >> 16) & 0xFF, (want >> 8) & 0xFF, want & 0xFF, 0x80,
                            ])
                            d, s_r = self.transport.execute_cdb(cdb, direction=ScannerTransport.DIR_IN, alloc_len=want)
                            read_chunks += 1
                            last_read_sense = s_r
                            if d:
                                buf.extend(d)
                            if not s_r.is_ok or len(d) == 0:
                                break
                            if progress_cb:
                                scale_span = 0.70 if prepend_lead else 0.80
                                progress_cb(0.15 + scale_span * (len(buf) / max(1, total_bytes)), "연속 스트립 수신 중...")

                        gw1_info = ""
                        if len(gw1) >= 30:
                            gx_res, gy_res = struct.unpack_from(">HH", gw1, 10)
                            gx_off, gy_off, gw_mud, gh_mud = struct.unpack_from(">IIII", gw1, 14)
                            gw1_info = f"res={gx_res}x{gy_res}, off=({gx_off},{gy_off}), size=({gw_mud}x{gh_mud})"

                        self._log_debug("scan_strip_overview_ved97", {
                            "expected_bytes": total_bytes,
                            "received_bytes": len(buf),
                            "mod_1024": len(buf) % 1024,
                            "read_chunks": read_chunks,
                            "read_s": f"{time.perf_counter() - t_read0:.2f}",
                            "last_read_sense": last_read_sense.summary_ko() if last_read_sense is not None else "none",
                            "roll_full_h_mud": roll_full_h_mud,
                            "line_pitch_mud": line_pitch_mud,
                            "gw1": gw1_info,
                            "d87_24_hex": d87_24.hex(" ") if d87_24 else "",
                            "mid_32_hex": bytes(buf[len(buf)//2 : len(buf)//2 + 32]).hex(" ") if len(buf) >= 32 else "",
                        })

                        if is_ved:
                            n_lines = len(buf) // _VED_OVERVIEW_LINE_BYTES
                            if n_lines >= 10:
                                full_rgb = _decode_ved_overview_data(
                                    bytes(buf[: n_lines * _VED_OVERVIEW_LINE_BYTES]),
                                    n_lines,
                                    max_bits=self.profile.max_bits,
                                )
                        else:
                            n_lines = len(buf) // (cont_lw * 6)
                            if n_lines >= 10:
                                arr16 = np.frombuffer(buf[: n_lines * cont_lw * 6], dtype=">u2").reshape(n_lines, 3, cont_lw)
                                full_rgb = np.clip(
                                    (arr16.transpose(0, 2, 1).astype(np.float32) / float((1 << cont_bpp) - 1)) * 255.0,
                                    0.0,
                                    255.0,
                                ).astype(np.uint8)
                                full_rgb = np.ascontiguousarray(full_rgb[:, ::-1, :])

                        if n_lines >= 10:
                            non_empty = np.where(full_rgb.max(axis=(1, 2)) > 4)[0]
                            if len(non_empty) > 0:
                                keep_lines = max(min(n_lines, 200), min(n_lines, int(non_empty[-1]) + 4))
                                full_rgb = full_rgb[:keep_lines]
                            cont_done = True
                            cont_result = ScanResult(
                                rgb=full_rgb,
                                ir=None,
                                dpi=cont_dpi,
                                bit_depth=8,
                                width_px=int(full_rgb.shape[1]),
                                height_px=int(full_rgb.shape[0]),
                                x_mm=0.0,
                                y_mm=0.0,
                                w_mm=full_rgb.shape[1] * cont_pitch * 25.4 / self.profile.mud,
                                h_mm=full_rgb.shape[0] * line_pitch_mud * 25.4 / self.profile.mud,
                                elapsed_s=time.perf_counter() - t0,
                            )
                except InterruptedError:
                    raise
                except TransportError as exc:
                    if self._is_cancel_exception(exc, cancel_event):
                        raise InterruptedError("사용자 요청으로 통스트립 프리뷰가 중단되었습니다.") from exc
                    self._log_debug("scan_strip_overview_cont_fallback", {"reason": repr(exc)})
                except Exception as exc:
                    self._log_debug("scan_strip_overview_cont_fallback", {"reason": repr(exc)})
                finally:
                    needs_rec = bool(getattr(self._transport, "needs_recovery", False))
                    if not cont_done or needs_rec:
                        try:
                            self._cleanup_after_abort(needs_transport_recover=needs_rec)
                        except Exception:
                            pass
                    if b4_active:
                        if cont_done and progress_cb:
                            progress_cb(0.86 if prepend_lead else 0.96, "필름 원점 복귀 대기 중...")
                        t_off = time.perf_counter()
                        s_b4_off_str = "skipped"
                        s_c1_off_str = "skipped"
                        post_tur_str = "none"
                        b4_off_err: Optional[str] = None
                        e1_c0_hex = ""
                        try:
                            s_b4_off = self.vendor_write_e0(0xB4, bytes(9))
                            s_b4_off_str = s_b4_off.summary_ko()
                            s_c1_off = self.vendor_trigger_c1()
                            s_c1_off_str = s_c1_off.summary_ko()
                            # 롤 전체 프리뷰는 최대 ~1.5m를 되감으므로 원점 복귀 대기를 넉넉히 둔다
                            s_post = self.wait_ready(
                                timeout_s=180.0 if roll_full_h_mud else 15.0, poll_interval_s=0.05
                            )
                            post_tur_str = s_post.summary_ko()
                        except self.ScannerSenseError as exc:
                            post_tur_str = exc.sense.summary_ko()
                            b4_off_err = repr(exc)
                            if exc.sense.sense_key == 0x02 and exc.sense.asc == 0x3A:
                                b4_film_ejected = True
                        except Exception as exc:
                            b4_off_err = repr(exc)
                            try:
                                s_chk = self.test_unit_ready()
                                post_tur_str = s_chk.summary_ko()
                                if s_chk.sense_key == 0x02 and s_chk.asc == 0x3A:
                                    b4_film_ejected = True
                            except Exception:
                                pass
                        if b4_off_err:
                            try:
                                d_c0, _ = self.vendor_read_e1(0xC0)
                                e1_c0_hex = d_c0.hex(" ") if d_c0 else ""
                            except Exception:
                                pass
                        self._log_debug("scan_strip_overview_b4_off", {
                            "model": self.profile.model_key,
                            "cont_done": cont_done,
                            "s_b4_off": s_b4_off_str,
                            "s_c1_off": s_c1_off_str,
                            "elapsed_s": f"{time.perf_counter() - t_off:.2f}",
                            "post_tur": post_tur_str,
                            "ejected": b4_film_ejected,
                            "error": b4_off_err,
                            "e1_c0_hex": e1_c0_hex,
                        })

            if cont_result is None:
                # Fallback: slot-by-slot overview scan when continuous 97-DPI scan is unsupported
                slot_step_mud = self.profile.slot_pitch_mud
                slot_max_h = self.profile.slot_max_h_mud
                max_span_mud = self.profile.max_slots * slot_step_mud
                n_slots = max(1, min(self.profile.max_slots, int(np.ceil(total_h_mud / slot_step_mud))))
                # 롤 구간: 타일 한 장이 담는 실제 필름 길이(최대 slot_max_h)를 넘지 않게 전진시켜 빈틈 없이 잇는다.
                # 필름 전진량 = 명령 전진량 / y_scale 이므로 타일은 그만큼만 남기고 다음 타일을 붙인다.
                roll_scale = max(1e-6, self.y_scale())
                roll_film_step_mud = min(slot_step_mud / roll_scale, float((slot_max_h // pitch) * pitch))
                roll_hw_step_mud = roll_film_step_mud * roll_scale
                roll_film_step_px = roll_film_step_mud / pitch
                if roll_origin_mud is not None:
                    roll_limit_mud = (self.profile.max_slots - 1) * slot_step_mud
                    n_slots = max(
                        1,
                        min(
                            self.ROLL_SECTION_PREVIEW_SLOTS,
                            int((roll_limit_mud - roll_origin_mud) // roll_hw_step_mud),
                        ),
                    )
                    self._log_debug("scan_strip_overview_roll_section", {
                        "model": self.profile.model_key,
                        "roll_base_mm": f"{self.roll_base_mm:.2f}",
                        "roll_origin_mud": roll_origin_mud,
                        "n_slots": n_slots,
                        "y_offset_mm": f"{self.get_y_offset_mm():+.2f}",
                    })

                rgb_parts: list[np.ndarray] = []
                for ti in range(n_slots):
                    if roll_origin_mud is not None:
                        ty_mud, _, _ = self._encode_transport_origin(
                            roll_origin_mud + int(round(ti * roll_hw_step_mud))
                        )
                        rem_mud = slot_max_h
                    else:
                        raw_ty_mud = ti * slot_step_mud
                        ty_mud, _, _ = self._encode_transport_origin(raw_ty_mud)
                        rem_mud = min(slot_max_h, max_span_mud - ty_mud, total_h_mud - ty_mud)
                    if rem_mud <= pitch * 2:
                        break
                    tlh = max(2, rem_mud // pitch)

                    def tile_cb(frac: float, msg: str, idx: int = ti) -> None:
                        if progress_cb:
                            overall = 0.05 + 0.95 * ((idx + frac) / n_slots)
                            progress_cb(overall, f"통스트립 슬롯 {idx + 1}/{n_slots} ({msg})")

                    try:
                        self._apply_tile_transport_boundaries(
                            ty_mud,
                            tlh * pitch,
                            cancel_event=cancel_event,
                        )
                        t_rgb, _ = self._scan_single_tile(
                            x_off_mud=x_off_mud,
                            y_off_mud=ty_mud,
                            lw=lw,
                            lh=tlh,
                            pitch=pitch,
                            real_dpi=real_dpi,
                            bit_depth=8,
                            include_ir=False,
                            exposures=exposures,
                            cancel_event=cancel_event,
                            progress_cb=tile_cb,
                        )
                        if roll_origin_mud is not None:
                            keep_px = int(round((ti + 1) * roll_film_step_px)) - int(round(ti * roll_film_step_px))
                            t_rgb = t_rgb[: max(2, min(int(t_rgb.shape[0]), keep_px))]
                        rgb_parts.append(t_rgb)
                    except self.ScannerSenseError as exc:
                        if ti >= 1 and self._is_end_of_film_sense(exc.sense):
                            break
                        if roll_origin_mud is not None and self._is_end_of_film_sense(exc.sense):
                            raise RuntimeError(
                                f"롤 필름이 이 구간(+{self.roll_base_mm:.0f} mm)까지 닿지 않습니다. "
                                "이전 구간으로 돌아가 주세요."
                            ) from exc
                        raise

                if not rgb_parts:
                    raise RuntimeError("통스트립 프리뷰 이미지를 수신하지 못했습니다.")

                full_rgb = np.concatenate(rgb_parts, axis=0) if len(rgb_parts) > 1 else rgb_parts[0]
                if progress_cb:
                    progress_cb(1.0, "통스트립 프리뷰 완료")

                actual_w_mm = full_rgb.shape[1] * 25.4 / real_dpi
                actual_h_mm = full_rgb.shape[0] * 25.4 / real_dpi
                final_res = ScanResult(
                    rgb=full_rgb,
                    ir=None,
                    dpi=real_dpi,
                    bit_depth=8,
                    width_px=int(full_rgb.shape[1]),
                    height_px=int(full_rgb.shape[0]),
                    x_mm=0.0,
                    y_mm=0.0,
                    w_mm=actual_w_mm,
                    h_mm=actual_h_mm,
                    elapsed_s=time.perf_counter() - t0,
                )
                self._last_overview_result = final_res
                return final_res
        except BaseException as exc:
            self._log_debug("scan_window_error", {"error": repr(exc)})
            needs_rec = isinstance(exc, TransportError) or isinstance(exc.__cause__, TransportError)
            self._cleanup_after_abort(needs_transport_recover=needs_rec)
            if self._is_cancel_exception(exc, cancel_event) and not isinstance(exc, InterruptedError):
                raise InterruptedError("사용자 요청으로 통스트립 프리뷰가 중단되었습니다.") from exc
            raise
        finally:
            if reserved:
                try:
                    self.release()
                except Exception:
                    pass

        assert cont_result is not None
        cont_result.film_ejected_after_overview = b4_film_ejected
        if prepend_lead and not b4_film_ejected:
            cont_result = self._prepend_overview_leading_edge(
                cont_result,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
            )
            cont_result.elapsed_s = time.perf_counter() - t0
        if progress_cb:
            if b4_film_ejected:
                progress_cb(1.0, "통스트립 프리뷰 완료 (주의: SA-21 필름 자체 배출 감지)")
            else:
                progress_cb(1.0, "통스트립 프리뷰 완료")
        self._last_overview_result = cont_result
        return cont_result


@dataclass
class ScanResult:
    """Scanned image container returned by CoolscanScanner and SimulatedCoolscanScanner."""

    rgb: np.ndarray
    ir: Optional[np.ndarray]
    dpi: int
    bit_depth: int
    width_px: int
    height_px: int
    x_mm: float
    y_mm: float
    w_mm: float
    h_mm: float
    elapsed_s: float = 0.0
    focus_pos: Optional[int] = None
    multisampling: int = 1
    tile_count: int = 1
    stitch_info: Optional[dict] = None
    lead_prepended_mm: float = 0.0
    measured_y_offset_mm: Optional[float] = None
    y_offset_confidence: float = 0.0
    exposures: Optional[dict[int, int]] = None
    dual_exposure: bool = False
    dual_exposure_ev: float = 0.0
    dual_exposure_info: Optional[dict] = None
    film_ejected_after_overview: bool = False
