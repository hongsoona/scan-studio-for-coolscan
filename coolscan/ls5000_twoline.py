# SPDX-License-Identifier: GPL-3.0-or-later
"""LS-5000 4000 DPI 2-line fast-scan readout protocol and unpacking helpers.

Implements the Nikon Super Coolscan 5000 ED (`LS-5000`) dual-line CCD fast-scan
readout geometry:
- Activation predicate (`use_ls5000_two_line`) restricted strictly to `LS-5000`
  at native 4000x4000 DPI (`pitch == 1`) with fast scan enabled.
- `READ(0x28)` data-type `0x87` (`TRUNCATED BY DRIVER TYPE2`, Table 2-11-5-3)
  cooperation record parsing (`ScanTruncationInfo`, `parse_truncation_cooperation_record`).
- Two-line pair wire geometry calculation (`compute_two_line_wire_geometry`).
- Vectorized deinterleaving, X-mirroring, bit-shift / 8-to-16 promotion, and
  vertical trim (`unpack_read28_two_line_pairs_into_16`,
  `unpack_read28_two_line_pairs_16`, `trim_two_line_buffers`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


def use_ls5000_two_line(
    model_key: str,
    pitch: int,
    x_dpi: int,
    y_dpi: int,
    fast_scan: bool,
) -> bool:
    """Return True ONLY when LS-5000 4000 DPI 2-line fast-scan mode applies."""
    return (
        str(model_key) == "LS-5000"
        and int(pitch) == 1
        and int(x_dpi) == 4000
        and int(y_dpi) == 4000
        and bool(fast_scan)
    )


@dataclass(frozen=True)
class ScanTruncationInfo:
    """Parsed `READ(0x28)` data-type `0x87` (`TRUNCATED BY DRIVER TYPE2`) record."""

    position_flags: int = 0
    per_color_first: int = 0
    per_color_last: int = 0
    all_colors_first: int = 0
    all_colors_last: int = 0
    lines_first: int = 0
    lines_last: int = 0

    @property
    def row_first(self) -> int:
        """Per-1-line leading padding bytes (sum of per-color and all-colors first)."""
        return int(self.per_color_first) + int(self.all_colors_first)

    @property
    def row_last(self) -> int:
        """Per-1-line trailing padding bytes (sum of per-color and all-colors last)."""
        return int(self.per_color_last) + int(self.all_colors_last)

    @property
    def first_pad(self) -> int:
        """Leading padding bytes before the first color plane in each 2-line pair block."""
        return self.row_first * 2

    def wire_pair_bytes(self, raw_1line_bytes: int) -> int:
        """Total wire bytes per 2-line pair block."""
        return (int(raw_1line_bytes) + self.row_first + self.row_last) * 2

    def total_pairs(self, lh: int) -> int:
        """Total 2-line pair blocks required to cover `lh` plus vertical trim lines."""
        return (int(lh) + int(self.lines_first) + int(self.lines_last) + 1) // 2


def compute_two_line_wire_geometry(
    raw_1line_bytes: int,
    padded_1line_bytes: int,
    lh: int,
    truncation: Optional[ScanTruncationInfo],
) -> tuple[int, int, int, int, int]:
    """Compute `(first_pad, wire_pair_bytes, lines_first, lines_last, total_pairs)`.

    When `truncation` is `None`, falls back to zero padding/trim with
    `wire_pair_bytes = padded_1line_bytes * 2` and `total_pairs = (lh + 1) // 2`.
    """
    if truncation is None:
        return (
            0,
            int(padded_1line_bytes) * 2,
            0,
            0,
            (int(lh) + 1) // 2,
        )
    return (
        truncation.first_pad,
        truncation.wire_pair_bytes(raw_1line_bytes),
        int(truncation.lines_first),
        int(truncation.lines_last),
        truncation.total_pairs(lh),
    )


def parse_truncation_cooperation_record(
    data: bytes | bytearray | memoryview,
) -> Optional[ScanTruncationInfo]:
    """Parse an LS-5000 `0x87` (`TRUNCATED BY DRIVER TYPE2`, Table 2-11-5-3) record.

    Accepts either:
    - `[6-byte 0x87 header + >=23-byte payload]` (`len(data) >= 29 and data[0] == 0x87`)
    - Bare `[>=23-byte payload]` (`len(data) >= 23 and data[0] == 6`)

    Returns `None` if the buffer is too short or does not have record type `6`.
    """
    buf = memoryview(data)
    if len(buf) >= 29 and buf[0] == 0x87:
        rec = buf[6:]
    elif len(buf) >= 23 and buf[0] == 6:
        rec = buf
    else:
        return None

    if len(rec) < 23 or rec[0] != 6:
        return None

    return ScanTruncationInfo(
        position_flags=int(rec[5]) | (int(rec[6]) << 8),
        per_color_first=int.from_bytes(rec[7:9], "big"),
        per_color_last=int.from_bytes(rec[9:11], "big"),
        all_colors_first=int.from_bytes(rec[11:13], "big"),
        all_colors_last=int.from_bytes(rec[13:15], "big"),
        lines_first=int.from_bytes(rec[19:21], "big"),
        lines_last=int.from_bytes(rec[21:23], "big"),
    )


def unpack_read28_two_line_pairs_into_16(
    raw: bytes | bytearray | memoryview,
    lw: int,
    n_colors: int,
    bytes_per_pixel: int,
    shift_bits: int,
    wire_pair_bytes: int,
    first_pad: int,
    n_pairs: int,
    rgb_out: np.ndarray,
    pair_offset: int = 0,
    ir_out: Optional[np.ndarray] = None,
) -> None:
    """Unpack `n_pairs` LS-5000 2-line interleaved `READ(0x28)` pair blocks into `uint16` buffers.

    Each pair block has length `wire_pair_bytes`, begins with `first_pad` ignored
    bytes, and is followed by `n_colors` (`3` or `4`) sequential color planes
    (`R`, `G`, `B`, optional `IR`). Within each color plane, pixels are interleaved
    as `[A_x0, B_x0, A_x1, B_x1, ..., A_x(lw-1), B_x(lw-1)]` (big-endian `>u2` for
    16-bit or `u1` for 8-bit). Samples are deinterleaved into Line A (`2*p`) and
    Line B (`2*p + 1`), X-mirrored (`src_x = lw - 1 - dst_x`), and converted to
    16-bit (`<< shift_bits` for 16-bit, `(v << 8) | v` for 8-bit).

    Short trailing `raw` buffers are safely zero-padded to `n_pairs * wire_pair_bytes`.
    """
    lw = int(lw)
    n_colors = int(n_colors)
    bytes_per_pixel = int(bytes_per_pixel)
    shift_bits = int(shift_bits)
    wire_pair_bytes = int(wire_pair_bytes)
    first_pad = int(first_pad)
    n_pairs = int(n_pairs)
    pair_offset = int(pair_offset)

    if n_pairs <= 0 or lw <= 0 or n_colors < 3:
        return
    if bytes_per_pixel not in (1, 2):
        raise ValueError(f"Unsupported bytes_per_pixel={bytes_per_pixel}; expected 1 or 2")

    payload_bytes = n_colors * lw * 2 * bytes_per_pixel
    if first_pad < 0 or first_pad + payload_bytes > wire_pair_bytes:
        raise ValueError(
            f"Invalid 2-line pair geometry: first_pad={first_pad}, "
            f"payload_bytes={payload_bytes}, wire_pair_bytes={wire_pair_bytes}"
        )

    y0 = pair_offset * 2
    max_rows = int(rgb_out.shape[0]) - y0
    if max_rows <= 0:
        return
    out_rows = min(n_pairs * 2, max_rows)

    needed_bytes = n_pairs * wire_pair_bytes
    raw_mv = memoryview(raw)
    if len(raw_mv) < needed_bytes:
        padded = bytearray(needed_bytes)
        if len(raw_mv) > 0:
            padded[: len(raw_mv)] = raw_mv
        buf_u8 = np.frombuffer(padded, dtype=np.uint8)
    else:
        buf_u8 = np.frombuffer(raw_mv[:needed_bytes], dtype=np.uint8)

    # Extract payload bytes from each pair block: shape (n_pairs, payload_bytes)
    if first_pad == 0 and payload_bytes == wire_pair_bytes:
        payload_u8 = buf_u8.reshape(n_pairs, payload_bytes)
    else:
        payload_u8 = np.ascontiguousarray(
            buf_u8.reshape(n_pairs, wire_pair_bytes)[:, first_pad : first_pad + payload_bytes]
        )

    if bytes_per_pixel == 2:
        # Shape: (n_pairs, n_colors, lw, 2) where last axis is [Line A, Line B]
        samples = payload_u8.view(">u2").reshape(n_pairs, n_colors, lw, 2)
        # Mirror X (axis 2) and reorder to (n_pairs, 2, lw, n_colors) -> (n_pairs*2, lw, n_colors)
        deint = samples[:, :, ::-1, :].transpose(0, 3, 2, 1).reshape(n_pairs * 2, lw, n_colors)
        deint_u16 = deint.astype(np.uint16, copy=False)
        if shift_bits > 0:
            deint_u16 = deint_u16 << np.uint16(shift_bits)
    else:
        samples_u8 = payload_u8.reshape(n_pairs, n_colors, lw, 2)
        deint_u8 = samples_u8[:, :, ::-1, :].transpose(0, 3, 2, 1).reshape(n_pairs * 2, lw, n_colors)
        v16 = deint_u8.astype(np.uint16)
        deint_u16 = (v16 << np.uint16(8)) | v16

    rgb_out[y0 : y0 + out_rows, :lw, :] = deint_u16[:out_rows, :, :3]
    if ir_out is not None and n_colors >= 4:
        ir_rows = min(out_rows, int(ir_out.shape[0]) - y0)
        if ir_rows > 0:
            ir_out[y0 : y0 + ir_rows, :lw] = deint_u16[:ir_rows, :, 3]


def unpack_read28_two_line_pairs_16(
    raw: bytes | bytearray | memoryview,
    lw: int,
    n_colors: int,
    bytes_per_pixel: int,
    shift_bits: int,
    wire_pair_bytes: int,
    first_pad: int,
    n_pairs: int,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Convenience wrapper returning freshly allocated `(rgb_u16, ir_u16)` buffers."""
    rows = max(0, int(n_pairs) * 2)
    width = max(0, int(lw))
    rgb = np.zeros((rows, width, 3), dtype=np.uint16)
    ir = np.zeros((rows, width), dtype=np.uint16) if int(n_colors) >= 4 else None
    unpack_read28_two_line_pairs_into_16(
        raw=raw,
        lw=lw,
        n_colors=n_colors,
        bytes_per_pixel=bytes_per_pixel,
        shift_bits=shift_bits,
        wire_pair_bytes=wire_pair_bytes,
        first_pad=first_pad,
        n_pairs=n_pairs,
        rgb_out=rgb,
        pair_offset=0,
        ir_out=ir,
    )
    return rgb, ir


def trim_two_line_buffers(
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
