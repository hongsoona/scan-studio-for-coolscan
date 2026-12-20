# SPDX-License-Identifier: GPL-3.0-or-later
"""Commercial minilab color look presets (Noritsu / Frontier / Kodak) for C-41 positive output.

Pure-NumPy port of the verified ``warmscan`` lab look engine:
1. Smooth 17-knot 1D per-channel RGB tone curves (uniform step 1/16 across [0.0, 1.0])
   strictly pinned at 0.0 -> 0.0 so unexposed strip-locked film borders (0 DN) never lift.
2. Row-normalized (row sum == 1.0000) 3x3 color crosstalk matrices modeling commercial
   minilab dye separation without introducing white-balance drift on pure black/white.
3. Linear strength blending (0.0 .. 1.0, default 0.75) with the neutral input pixel.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Union

import numpy as np

DEFAULT_LAB_LOOK_STRENGTH: float = 0.75


class LabLookPreset(str, Enum):
    """Commercial minilab color look presets for C-41 color negatives."""

    NONE = "none"
    NORITSU = "noritsu"
    FRONTIER = "frontier"
    KODAK = "kodak"

    @classmethod
    def from_str_lossy(cls, value: Union[str, "LabLookPreset", None]) -> "LabLookPreset":
        """Parse a preset identifier case-insensitively, falling back to NONE."""
        if isinstance(value, cls):
            return value
        key = str(value or "").strip().lower()
        if key == "noritsu":
            return cls.NORITSU
        if key == "frontier":
            return cls.FRONTIER
        if key == "kodak":
            return cls.KODAK
        return cls.NONE


@dataclass(frozen=True)
class LabLookTable:
    """17-knot 1D RGB tone curves and row-normalized 3x3 crosstalk matrix."""

    key: str
    label: str
    curves: np.ndarray  # shape (3, 17), float32
    matrix: np.ndarray  # shape (3, 3), float32


LAB_LOOK_TABLES: dict[LabLookPreset, LabLookTable] = {
    LabLookPreset.NORITSU: LabLookTable(
        key="noritsu",
        label="Noritsu",
        curves=np.array(
            [
                [
                    0.0000, 0.0985, 0.1757, 0.2453, 0.3102, 0.3717, 0.4308, 0.4880, 0.5440,
                    0.5991, 0.6537, 0.7081, 0.7626, 0.8174, 0.8728, 0.9289, 0.9860,
                ],
                [
                    0.0000, 0.1119, 0.1942, 0.2668, 0.3335, 0.3960, 0.4554, 0.5126, 0.5680,
                    0.6222, 0.6756, 0.7284, 0.7811, 0.8337, 0.8866, 0.9400, 0.9940,
                ],
                [
                    0.0000, 0.1217, 0.2078, 0.2829, 0.3513, 0.4151, 0.4754, 0.5330, 0.5885,
                    0.6424, 0.6951, 0.7468, 0.7979, 0.8485, 0.8990, 0.9494, 1.0000,
                ],
            ],
            dtype=np.float32,
        ),
        matrix=np.array(
            [
                [0.9050, 0.1400, -0.0450],
                [-0.0450, 1.0650, -0.0200],
                [-0.0650, 0.1250, 0.9400],
            ],
            dtype=np.float32,
        ),
    ),
    LabLookPreset.FRONTIER: LabLookTable(
        key="frontier",
        label="Frontier",
        curves=np.array(
            [
                [
                    0.0000, 0.0429, 0.0960, 0.1579, 0.2266, 0.2995, 0.3740, 0.4472, 0.5197,
                    0.5916, 0.6619, 0.7297, 0.7941, 0.8543, 0.9092, 0.9581, 1.0000,
                ],
                [
                    0.0000, 0.0588, 0.1212, 0.1878, 0.2575, 0.3290, 0.4008, 0.4715, 0.5413,
                    0.6096, 0.6760, 0.7398, 0.8003, 0.8569, 0.9092, 0.9564, 0.9980,
                ],
                [
                    0.0000, 0.0468, 0.1003, 0.1602, 0.2250, 0.2934, 0.3635, 0.4339, 0.5043,
                    0.5744, 0.6432, 0.7102, 0.7743, 0.8350, 0.8913, 0.9426, 0.9880,
                ],
            ],
            dtype=np.float32,
        ),
        matrix=np.array(
            [
                [1.1550, -0.1150, -0.0400],
                [-0.0600, 1.1350, -0.0750],
                [-0.1100, 0.1450, 0.9650],
            ],
            dtype=np.float32,
        ),
    ),
    LabLookPreset.KODAK: LabLookTable(
        key="kodak",
        label="Kodak",
        curves=np.array(
            [
                [
                    0.0000, 0.0786, 0.1529, 0.2287, 0.3049, 0.3798, 0.4515, 0.5185, 0.5823,
                    0.6436, 0.7024, 0.7585, 0.8116, 0.8617, 0.9085, 0.9520, 0.9920,
                ],
                [
                    0.0000, 0.0559, 0.1158, 0.1799, 0.2468, 0.3151, 0.3829, 0.4488, 0.5136,
                    0.5776, 0.6404, 0.7018, 0.7613, 0.8186, 0.8734, 0.9253, 0.9740,
                ],
                [
                    0.0000, 0.0316, 0.0730, 0.1215, 0.1755, 0.2337, 0.2946, 0.3568, 0.4206,
                    0.4858, 0.5519, 0.6183, 0.6846, 0.7501, 0.8143, 0.8764, 0.9360,
                ],
            ],
            dtype=np.float32,
        ),
        matrix=np.array(
            [
                [1.0700, 0.0450, -0.1150],
                [0.0500, 0.9600, -0.0100],
                [-0.0600, 0.0900, 0.9700],
            ],
            dtype=np.float32,
        ),
    ),
}

LAB_LOOK_OPTIONS: tuple[tuple[str, str], ...] = (
    ("none", "없음 (None)"),
    ("noritsu", "Noritsu"),
    ("frontier", "Frontier"),
    ("kodak", "Kodak"),
)


def _eval_curve_17(curve: np.ndarray, ch: np.ndarray) -> np.ndarray:
    """Piecewise-linear evaluation of a 17-knot curve over [0.0, 1.0]."""
    idx = np.clip(ch, np.float32(0.0), np.float32(1.0)) * np.float32(16.0)
    i0 = np.minimum(idx.astype(np.int32), 15)
    t = idx - i0.astype(np.float32)
    c0 = curve[i0]
    c1 = curve[i0 + 1]
    return c0 + (c1 - c0) * t


def apply_lab_look(
    rgb_f32: np.ndarray,
    preset: Union[str, LabLookPreset, None],
    strength: float = DEFAULT_LAB_LOOK_STRENGTH,
    *,
    in_place: bool = False,
) -> np.ndarray:
    """Apply a commercial lab color look to an RGB float32 array in [0.0, 1.0].

    - Returns ``rgb_f32`` unchanged (0 DN bypass) when ``preset`` is ``"none"`` or
      ``strength <= 0.0`` (or non-finite).
    - Strictly preserves pure black ``[0.0, 0.0, 0.0] -> [0.0, 0.0, 0.0]``.
    """
    resolved = LabLookPreset.from_str_lossy(preset)
    table = LAB_LOOK_TABLES.get(resolved)
    try:
        s_val = float(strength)
    except (TypeError, ValueError):
        return rgb_f32
    if table is None or (not math.isfinite(s_val)) or s_val <= 0.0:
        return rgb_f32

    arr = np.asarray(rgb_f32, dtype=np.float32)
    if arr.size == 0 or arr.ndim < 1 or arr.shape[-1] != 3:
        return arr

    s = np.float32(min(1.0, max(0.0, s_val)))
    inv_s = np.float32(1.0) - s

    cr = _eval_curve_17(table.curves[0], arr[..., 0])
    cg = _eval_curve_17(table.curves[1], arr[..., 1])
    cb = _eval_curve_17(table.curves[2], arr[..., 2])

    m = table.matrix
    out_r = np.clip(m[0, 0] * cr + m[0, 1] * cg + m[0, 2] * cb, np.float32(0.0), np.float32(1.0))
    out_g = np.clip(m[1, 0] * cr + m[1, 1] * cg + m[1, 2] * cb, np.float32(0.0), np.float32(1.0))
    out_b = np.clip(m[2, 0] * cr + m[2, 1] * cg + m[2, 2] * cb, np.float32(0.0), np.float32(1.0))

    dst = arr if (in_place and arr is rgb_f32 and arr.flags.writeable) else np.empty_like(arr)
    dst[..., 0] = arr[..., 0] * inv_s + out_r * s
    dst[..., 1] = arr[..., 1] * inv_s + out_g * s
    dst[..., 2] = arr[..., 2] * inv_s + out_b * s
    return dst


__all__ = [
    "DEFAULT_LAB_LOOK_STRENGTH",
    "LAB_LOOK_OPTIONS",
    "LAB_LOOK_TABLES",
    "LabLookPreset",
    "LabLookTable",
    "apply_lab_look",
]
