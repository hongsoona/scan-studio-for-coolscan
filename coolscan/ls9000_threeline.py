# SPDX-License-Identifier: GPL-3.0-or-later
"""LS-9000 ED native 3-line CCD readout decoder and closed-loop gain flattening.

Implements the Nikon Super Coolscan 9000 ED (`LS-9000`) 3-line simultaneous CCD
readout geometry (`w[44]=0x40`, optical inter-line spacing = 12 optical lines,
36 MUD per 3-CCD band):
- Strict model/pitch/mode gating (`ls9000_three_line_gap`, `use_ls9000_three_line`)
  restricted to `LS-9000` at optical divisor pitches `{1, 2, 3, 4, 6}`
  (`4000 / 2000 / 1333 / 1000 / 666 DPI`) when fast scan is enabled and not IT8.
- 3-line step wire geometry calculation (`compute_three_line_wire_geometry`)
  reusing `ScanTruncationInfo` from `0x09/80 -> READ(0x28, DTC=0x87)` cooperation.
- Vectorized 3-line band deinterleaving, X-mirroring, sub-optical full-4000-DPI
  box averaging (`pitch > 1`), and vertical trim
  (`unpack_read28_ls9000_three_line_steps_into_16`,
  `unpack_read28_ls9000_three_line_steps_16`, `trim_three_line_buffers`).
- Closed-loop interquartile-mean (IQM) 3-CCD boundary gain flattening
  (`balance_ls9000_three_line_gains`) bounded to `±1.5%` while preserving
  vertical gradients (e.g., skies).
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .ls5000_twoline import ScanTruncationInfo


LS9000_OPTICAL_THREE_LINE_GAP = 12
LS9000_THREE_LINE_BAND_MUD = 36
LS9000_THREE_LINE_MAX_GAIN_DELTA = 0.015


def ls9000_three_line_gap(pitch: int) -> Optional[int]:
    """Return inter-CCD band gap (`12 // pitch`) for LS-9000 optical divisors only.

    Supported pitches:
    - `1` (4000 DPI) -> `12`
    - `2` (2000 DPI) -> `6`
    - `3` (1333 DPI) -> `4`
    - `4` (1000 DPI) -> `3`
    - `6` (666 DPI)  -> `2`

    Non-divisors (e.g. `800 / 500 / 400 DPI`, pitch `5 / 8 / 10`) return `None`.
    """
    p = int(pitch)
    if p in (1, 2, 3, 4, 6):
        return LS9000_OPTICAL_THREE_LINE_GAP // p
    return None


def use_ls9000_three_line(
    model_key: str,
    pitch: int,
    fast_scan: bool,
    is_it8: bool = False,
) -> bool:
    """Return True ONLY when LS-9000 3-line simultaneous CCD readout applies."""
    return (
        str(model_key) == "LS-9000"
        and bool(fast_scan)
        and not bool(is_it8)
        and ls9000_three_line_gap(pitch) is not None
    )


def compute_three_line_wire_geometry(
    raw_1line_bytes: int,
    lh: int,
    gap: int,
    truncation: Optional[ScanTruncationInfo],
) -> tuple[int, int, int, int, int]:
    """Compute `(first_pad, wire_step_bytes, lines_first, lines_last, total_steps)`.

    Each hardware 3-line step delivers 3 simultaneous lines (one per CCD line)
    covering bands of `3 * gap` output rows (`36 MUD/band`).
    """
    g = max(1, int(gap))
    if truncation is None:
        row_first = 0
        row_last = 0
        lines_first = 0
        lines_last = 0
    else:
        row_first = int(truncation.row_first)
        row_last = int(truncation.row_last)
        lines_first = int(truncation.lines_first)
        lines_last = int(truncation.lines_last)

    first_pad = row_first * 3
    wire_step_bytes = (int(raw_1line_bytes) + row_first + row_last) * 3
    total_rows = max(0, int(lh) + lines_first + lines_last)
    band_rows = 3 * g
    n_bands = (total_rows + band_rows - 1) // band_rows if total_rows > 0 else 0
    total_steps = n_bands * g
    return first_pad, wire_step_bytes, lines_first, lines_last, total_steps


def unpack_read28_ls9000_three_line_steps_into_16(
    raw: bytes | bytearray | memoryview,
    wire_lw: int,
    out_lw: int,
    n_colors: int,
    bytes_per_pixel: int,
    shift_bits: int,
    wire_step_bytes: int,
    first_pad: int,
    n_steps: int,
    gap: int,
    rgb_out: np.ndarray,
    step_offset: int = 0,
    ir_out: Optional[np.ndarray] = None,
) -> None:
    """Unpack `n_steps` LS-9000 3-line `READ(0x28)` step blocks into `uint16` buffers.

    Each step block has length `wire_step_bytes`, begins with `first_pad` ignored
    bytes, and is followed by `n_colors` (`3` or `4`) sequential color planes
    (`R`, `G`, `B`, optional `IR`). Within each color plane, pixels across the 3
    parallel CCD lines are interleaved as
    `[L0_x0, L1_x0, L2_x0, L0_x1, L1_x1, L2_x1, ...]` (`>u2` for 16-bit or `u1`
    for 8-bit) across `wire_lw` wire pixels.

    Samples are X-mirrored (`::-1`), box-averaged by `x_bin = wire_lw // out_lw`
    when sub-optical full-4000-DPI optical width is delivered (`x_bin > 1`),
    converted to 16-bit, and placed into 3-CCD band rows:
    `dst_row = (step // gap) * (3 * gap) + ccd_line * gap + (step % gap)`.
    """
    wire_lw = int(wire_lw)
    out_lw = int(out_lw)
    n_colors = int(n_colors)
    bytes_per_pixel = int(bytes_per_pixel)
    shift_bits = int(shift_bits)
    wire_step_bytes = int(wire_step_bytes)
    first_pad = int(first_pad)
    n_steps = int(n_steps)
    gap = int(gap)
    step_offset = int(step_offset)

    if n_steps <= 0 or wire_lw <= 0 or out_lw <= 0 or n_colors < 3 or gap <= 0:
        return
    if bytes_per_pixel not in (1, 2):
        raise ValueError(f"Unsupported bytes_per_pixel={bytes_per_pixel}; expected 1 or 2")
    if wire_lw < out_lw:
        raise ValueError(f"wire_lw ({wire_lw}) must be >= out_lw ({out_lw})")

    payload_bytes = n_colors * wire_lw * 3 * bytes_per_pixel
    if first_pad < 0 or first_pad + payload_bytes > wire_step_bytes:
        raise ValueError(
            f"Invalid 3-line step geometry: first_pad={first_pad}, "
            f"payload_bytes={payload_bytes}, wire_step_bytes={wire_step_bytes}"
        )

    max_rows = int(rgb_out.shape[0])
    if max_rows <= 0:
        return

    needed_bytes = n_steps * wire_step_bytes
    raw_mv = memoryview(raw)
    if len(raw_mv) < needed_bytes:
        padded = bytearray(needed_bytes)
        if len(raw_mv) > 0:
            padded[: len(raw_mv)] = raw_mv
        buf_u8 = np.frombuffer(padded, dtype=np.uint8)
    else:
        buf_u8 = np.frombuffer(raw_mv[:needed_bytes], dtype=np.uint8)

    if first_pad == 0 and payload_bytes == wire_step_bytes:
        payload_u8 = buf_u8.reshape(n_steps, payload_bytes)
    else:
        payload_u8 = np.ascontiguousarray(
            buf_u8.reshape(n_steps, wire_step_bytes)[:, first_pad : first_pad + payload_bytes]
        )

    if bytes_per_pixel == 2:
        # Shape: (n_steps, n_colors, wire_lw, 3) where last axis is [CCD0, CCD1, CCD2]
        samples = payload_u8.view(">u2").reshape(n_steps, n_colors, wire_lw, 3)
        mirrored = samples[:, :, ::-1, :].astype(np.uint16, copy=False)
        if shift_bits > 0:
            mirrored = (mirrored << np.uint16(shift_bits)).astype(np.uint16, copy=False)
    else:
        samples_u8 = payload_u8.reshape(n_steps, n_colors, wire_lw, 3)
        v16 = samples_u8[:, :, ::-1, :].astype(np.uint16)
        mirrored = ((v16 << np.uint16(8)) | v16).astype(np.uint16, copy=False)

    # Sub-optical full-width box averaging across x_bin optical pixels -> out_lw
    x_bin = max(1, wire_lw // out_lw)
    if x_bin > 1:
        usable_w = out_lw * x_bin
        binned_u32 = mirrored[:, :, :usable_w, :].reshape(
            n_steps, n_colors, out_lw, x_bin, 3
        ).astype(np.uint32)
        averaged = ((binned_u32.sum(axis=3) + np.uint32(x_bin // 2)) // np.uint32(x_bin)).astype(np.uint16)
    else:
        averaged = mirrored[:, :, :out_lw, :]

    # Reorder to (n_steps, 3, out_lw, n_colors)
    step_lines = averaged.transpose(0, 3, 2, 1)

    step_ids = np.arange(step_offset, step_offset + n_steps, dtype=np.intp)
    bands = step_ids // gap
    rem = step_ids % gap
    base_rows = bands * (3 * gap) + rem

    for c_line in range(3):
        dst_rows = base_rows + c_line * gap
        valid = dst_rows < max_rows
        if np.any(valid):
            rgb_out[dst_rows[valid], :out_lw, :] = step_lines[valid, c_line, :, :3]
            if ir_out is not None and n_colors >= 4:
                ir_valid = valid & (dst_rows < int(ir_out.shape[0]))
                if np.any(ir_valid):
                    ir_out[dst_rows[ir_valid], :out_lw] = step_lines[ir_valid, c_line, :, 3]


def unpack_read28_ls9000_three_line_steps_16(
    raw: bytes | bytearray | memoryview,
    wire_lw: int,
    out_lw: int,
    n_colors: int,
    bytes_per_pixel: int,
    shift_bits: int,
    wire_step_bytes: int,
    first_pad: int,
    n_steps: int,
    gap: int,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Convenience wrapper returning freshly allocated `(rgb_u16, ir_u16)` band buffers."""
    g = max(1, int(gap))
    n_steps_i = max(0, int(n_steps))
    n_bands = (n_steps_i + g - 1) // g if n_steps_i > 0 else 0
    rows = n_bands * 3 * g
    width = max(0, int(out_lw))
    rgb = np.zeros((rows, width, 3), dtype=np.uint16)
    ir = np.zeros((rows, width), dtype=np.uint16) if int(n_colors) >= 4 else None
    unpack_read28_ls9000_three_line_steps_into_16(
        raw=raw,
        wire_lw=wire_lw,
        out_lw=out_lw,
        n_colors=n_colors,
        bytes_per_pixel=bytes_per_pixel,
        shift_bits=shift_bits,
        wire_step_bytes=wire_step_bytes,
        first_pad=first_pad,
        n_steps=n_steps_i,
        gap=g,
        rgb_out=rgb,
        step_offset=0,
        ir_out=ir,
    )
    return rgb, ir


def trim_three_line_buffers(
    rgb: np.ndarray,
    ir: Optional[np.ndarray],
    lh: int,
    lines_first: int,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Slice `[lines_first : lines_first + lh]` cleanly to exact output height `lh`."""
    lh = max(0, int(lh))
    start = max(0, int(lines_first))
    end = start + lh

    rgb_slice = rgb[start:end]
    if rgb_slice.shape[0] < lh:
        rgb_out = np.zeros((lh,) + rgb.shape[1:], dtype=rgb.dtype)
        if rgb_slice.shape[0] > 0:
            rgb_out[: rgb_slice.shape[0]] = rgb_slice
    else:
        rgb_out = np.ascontiguousarray(rgb_slice)

    if ir is None:
        return rgb_out, None

    ir_slice = ir[start:end]
    if ir_slice.shape[0] < lh:
        ir_out = np.zeros((lh,) + ir.shape[1:], dtype=ir.dtype)
        if ir_slice.shape[0] > 0:
            ir_out[: ir_slice.shape[0]] = ir_slice
    else:
        ir_out = np.ascontiguousarray(ir_slice)

    return rgb_out, ir_out


def _iqm_log_ratio(a: np.ndarray, b: np.ndarray, min_dn: float = 256.0, max_dn: float = 62000.0) -> tuple[Optional[float], int]:
    """Compute interquartile mean (25%..75%) of `log(b / a)` over valid smooth pixel pairs."""
    if a.size == 0 or b.size == 0:
        return None, 0
    af = a.astype(np.float32, copy=False)
    bf = b.astype(np.float32, copy=False)
    valid = (af >= min_dn) & (af <= max_dn) & (bf >= min_dn) & (bf <= max_dn)
    if not np.any(valid):
        return None, 0
    ratios = np.log(bf[valid] / af[valid])
    # Reject sharp scene edges (> ~20% single-row jump) so only smooth content drives gain estimation
    smooth = np.abs(ratios) < 0.20
    vals = ratios[smooth]
    count = int(vals.size)
    if count < 16:
        return None, count
    q25, q75 = np.percentile(vals, [25.0, 75.0])
    mid = vals[(vals >= q25) & (vals <= q75)]
    if mid.size == 0:
        return float(np.median(vals)), count
    return float(np.mean(mid)), count


def _estimate_plane_three_ccd_scales(
    plane: np.ndarray,
    gap: int,
    lines_first: int,
    max_correction: float,
) -> tuple[tuple[float, float, float], dict]:
    """Estimate closed-loop `(s0, s1, s2)` gain correction multipliers for one 16-bit plane."""
    h, w = plane.shape[:2]
    g = int(gap)
    if h < 3 * g + 1 or w < 4 or g <= 0:
        return (1.0, 1.0, 1.0), {"applied": False, "reason": "too_small", "counts": (0, 0, 0)}

    # Exclude 5% outer X edges to avoid holder frame shadow borders
    x0 = int(w * 0.05) if w >= 40 else 0
    x1 = max(x0 + 1, w - x0)

    ccd_of_row = ((np.arange(h, dtype=np.intp) + max(0, int(lines_first))) // g) % 3
    trans_idx = np.where(ccd_of_row[:-1] != ccd_of_row[1:])[0]
    if trans_idx.size < 3:
        return (1.0, 1.0, 1.0), {"applied": False, "reason": "no_boundaries", "counts": (0, 0, 0)}

    idx_01 = trans_idx[(ccd_of_row[trans_idx] == 0) & (ccd_of_row[trans_idx + 1] == 1)]
    idx_12 = trans_idx[(ccd_of_row[trans_idx] == 1) & (ccd_of_row[trans_idx + 1] == 2)]
    idx_20 = trans_idx[(ccd_of_row[trans_idx] == 2) & (ccd_of_row[trans_idx + 1] == 0)]

    if idx_01.size == 0 or idx_12.size == 0 or idx_20.size == 0:
        return (1.0, 1.0, 1.0), {"applied": False, "reason": "incomplete_loop", "counts": (0, 0, 0)}

    d01, n01 = _iqm_log_ratio(plane[idx_01, x0:x1], plane[idx_01 + 1, x0:x1])
    d12, n12 = _iqm_log_ratio(plane[idx_12, x0:x1], plane[idx_12 + 1, x0:x1])
    d20, n20 = _iqm_log_ratio(plane[idx_20, x0:x1], plane[idx_20 + 1, x0:x1])

    if d01 is None or d12 is None or d20 is None:
        return (1.0, 1.0, 1.0), {"applied": False, "reason": "insufficient_samples", "counts": (n01, n12, n20)}

    # Closed-loop scene vertical gradient cancels CCD gains identically:
    # (g1 - g0 + delta) + (g2 - g1 + delta) + (g0 - g2 + delta) = 3 * delta
    delta = (d01 + d12 + d20) / 3.0
    r01 = d01 - delta  # g1 - g0
    r12 = d12 - delta  # g2 - g1
    r20 = d20 - delta  # g0 - g2

    # Zero-mean solution (g0 + g1 + g2 = 0)
    g0 = (r20 - r01) / 3.0
    g1 = (r01 - r12) / 3.0
    g2 = (r12 - r20) / 3.0

    lo = 1.0 - float(max_correction)
    hi = 1.0 + float(max_correction)
    scales = (
        float(max(lo, min(hi, math.exp(-g0)))),
        float(max(lo, min(hi, math.exp(-g1)))),
        float(max(lo, min(hi, math.exp(-g2)))),
    )
    applied = any(abs(s - 1.0) > 1e-5 for s in scales)
    return scales, {
        "applied": applied,
        "scales": tuple(round(s, 6) for s in scales),
        "grad_delta": round(delta, 6),
        "counts": (n01, n12, n20),
    }


def balance_ls9000_three_line_gains(
    rgb: np.ndarray,
    gap: int,
    ir: Optional[np.ndarray] = None,
    lines_first: int = 0,
    max_correction: float = LS9000_THREE_LINE_MAX_GAIN_DELTA,
) -> tuple[np.ndarray, Optional[np.ndarray], dict]:
    """Flatten subtle 3-CCD gain mismatch on linear 16-bit Raw RGB (+ optional IR).

    Uses closed-loop IQM log-ratios across adjacent `CCD 0->1`, `1->2`, and `2->0`
    1-pixel boundaries so vertical scene gradients cancel out cleanly while subtle
    periodic 3-CCD sensitivity differences are flattened within `±max_correction`
    (default `±1.5%`).
    """
    g = int(gap)
    max_corr = max(0.0, min(0.05, float(max_correction)))
    if (
        rgb is None
        or rgb.ndim != 3
        or rgb.shape[2] < 3
        or rgb.dtype != np.uint16
        or g <= 0
        or max_corr <= 0.0
    ):
        return rgb, ir, {"applied": False, "gap": g}

    h = int(rgb.shape[0])
    ccd_of_row = ((np.arange(h, dtype=np.intp) + max(0, int(lines_first))) // g) % 3

    rgb_out = rgb.copy()
    ch_diags: dict[str, dict] = {}
    any_applied = False
    for ch_idx, ch_name in enumerate(("R", "G", "B")):
        scales, diag = _estimate_plane_three_ccd_scales(
            rgb[..., ch_idx], gap=g, lines_first=lines_first, max_correction=max_corr
        )
        ch_diags[ch_name] = diag
        if diag.get("applied"):
            any_applied = True
            row_scale = np.array(scales, dtype=np.float32)[ccd_of_row][:, None]
            rgb_out[..., ch_idx] = np.clip(
                np.rint(rgb[..., ch_idx].astype(np.float32) * row_scale),
                0.0,
                65535.0,
            ).astype(np.uint16)

    ir_out = ir
    if ir is not None and ir.ndim == 2 and ir.dtype == np.uint16 and ir.shape[0] == h:
        ir_scales, ir_diag = _estimate_plane_three_ccd_scales(
            ir, gap=g, lines_first=lines_first, max_correction=max_corr
        )
        ch_diags["IR"] = ir_diag
        if ir_diag.get("applied"):
            any_applied = True
            row_scale = np.array(ir_scales, dtype=np.float32)[ccd_of_row][:, None]
            ir_out = np.clip(
                np.rint(ir.astype(np.float32) * row_scale),
                0.0,
                65535.0,
            ).astype(np.uint16)
        else:
            ir_out = ir.copy()

    return rgb_out, ir_out, {"applied": any_applied, "gap": g, "channels": ch_diags}
