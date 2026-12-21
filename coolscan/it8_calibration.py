# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure-Python IT8.7/1 transparency calibration, ICC v2 Matrix+Shaper generation and float32 ICC transforms.

Model- and adapter-agnostic (LS-50 / LS-4000 / LS-5000 / LS-9000, SA-21 / MA-21 / FH-869*).
Dependencies: numpy, opencv-python-headless, Pillow (PIL.ImageCms) and the Python standard library only.

IT8.7/1 patch-area geometry (ISO 12641 / ANSI IT8.7/1-1993)
-----------------------------------------------------------
``corners_xy`` are the 4 corners ``[A01, A22, L22, L01]`` (TL, TR, BR, BL) of the 22x12 colour patch grid
(normalized ``[0, 1] x [0, 1]``).

* rows ``A..L`` (12 rows x 22 columns, ids ``A01..L22``) occupy ``u in [0, 1]``, ``v in [0, 1]``;
* a spacer gap of ``IT8_GAP_ROW_UNITS`` (1.10 row units, containing column numbers ``1..22``) follows;
* the grayscale wedge ``GS0..GS23`` (24 equal steps matching the 22-col pitch, overhanging 1.0 col left for
  ``GS0`` and 1.0 col right for ``GS23``, height ``IT8_GS_ROW_UNITS = 2.0`` row units) occupies
  ``u in [-1/22, 23/22]``, ``v in [(12 + gap) / 12, (12 + gap + gs_h) / 12]``.

``get_it8_patch_boxes_norm()`` returns every cell as normalized ``(u0, v0, u1, v1)`` in the ``A01..L22`` frame.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
import hashlib
from html.parser import HTMLParser
import io
import logging
import math
import os
from pathlib import Path
import re
import socket
import ssl
import struct
import threading
import time
from typing import Callable, Optional, Sequence, Union
import urllib.error
import urllib.parse
import urllib.request
import zipfile

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

_LOG = logging.getLogger(__name__)

OUTPUT_COLOR_SPACES = ("sRGB", "AdobeRGB", "Display P3")
SILVERFAST_IT8_DOWNLOAD_URL = "https://www.silverfast.com/it8calibration/en.html"
WOLF_FAUST_IT8_URL = "https://www.targets.coloraid.de/"

# ---------------------------------------------------------------------------
# IT8.7/1 grid layout constants (ISO 12641 / shared with coolscan/gui/it8_dialog.py)
# ---------------------------------------------------------------------------
IT8_MAIN_ROWS = 12
IT8_MAIN_COLS = 22
IT8_ROW_LETTERS = "ABCDEFGHIJKL"
IT8_GRAY_CELLS = 24
IT8_GAP_ROW_UNITS = 1.10
IT8_GAP_ROW_UNITS_MAX = 2.0
IT8_GS_ROW_UNITS = 2.0
IT8_GS_ROW_UNITS_MIN = 0.5
IT8_GS_ROW_UNITS_MAX = 3.0
IT8_GRAY_ROW_UNITS = IT8_GS_ROW_UNITS  # alias
IT8_TOTAL_ROW_UNITS = IT8_MAIN_ROWS + IT8_GAP_ROW_UNITS + IT8_GS_ROW_UNITS  # 15.10 (default gap)
IT8_ASPECT = IT8_MAIN_COLS / float(IT8_MAIN_ROWS)  # width / height of the A01..L22 4-corner frame
# Exact 288 standard IT8.7/1 core patch ids (A01..L22 + GS0..GS23); SilverFast Advanced extras are excluded.
IT8_CORE_PATCH_IDS: frozenset = frozenset(
    [f"{letter}{c:02d}" for letter in "ABCDEFGHIJKL" for c in range(1, IT8_MAIN_COLS + 1)]
    + [f"GS{g}" for g in range(24)]
)


def _clamp_gap(gap_row_units: float) -> float:
    try:
        g = float(gap_row_units)
    except (TypeError, ValueError):
        g = IT8_GAP_ROW_UNITS
    if not math.isfinite(g):
        g = IT8_GAP_ROW_UNITS
    return max(0.0, min(IT8_GAP_ROW_UNITS_MAX, g))


def _clamp_gs_height(gs_row_units: float) -> float:
    try:
        h = float(gs_row_units)
    except (TypeError, ValueError):
        h = IT8_GS_ROW_UNITS
    if not math.isfinite(h):
        h = IT8_GS_ROW_UNITS
    return max(IT8_GS_ROW_UNITS_MIN, min(IT8_GS_ROW_UNITS_MAX, h))


def _total_rows(gap_row_units: float = IT8_GAP_ROW_UNITS, gs_row_units: float = IT8_GS_ROW_UNITS) -> float:
    return IT8_MAIN_ROWS + _clamp_gap(gap_row_units) + _clamp_gs_height(gs_row_units)

D50_XYZ = (0.9642, 1.0, 0.8249)
_D65_XYZ = (0.95047, 1.0, 1.08883)
_BRADFORD = np.array(
    [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]],
    dtype=np.float64,
)

_OUTPUT_SPACE_DEFS: dict[str, dict] = {
    "sRGB": {"primaries": ((0.64, 0.33), (0.30, 0.60), (0.15, 0.06)), "trc": "srgb", "desc": "sRGB IEC61966-2.1 (Coolscan)"},
    "AdobeRGB": {"primaries": ((0.64, 0.33), (0.21, 0.71), (0.15, 0.06)), "trc": 563.0 / 256.0, "desc": "Adobe RGB (1998) compatible (Coolscan)"},
    "Display P3": {"primaries": ((0.680, 0.320), (0.265, 0.690), (0.150, 0.060)), "trc": "srgb", "desc": "Display P3 (Coolscan)"},
}


# ---------------------------------------------------------------------------
# Dataclasses & generator interface
# ---------------------------------------------------------------------------
@dataclass
class IT8ReferenceData:
    target_id: str
    originator: str
    created: str
    patches_xyz_d50: dict[str, tuple[float, float, float]]
    patches_lab: dict[str, tuple[float, float, float]]
    source_path: Optional[str] = None


@dataclass
class IT8PatchSet:
    corners_xy: np.ndarray
    patches_rgb: dict[str, np.ndarray]
    warped_preview_u8: np.ndarray
    rotation_applied_deg: int = 0


@dataclass
class CalibrationReport:
    mean_de76: float
    max_de76: float
    p95_de76: float
    mean_de2000: float
    max_de2000: float
    p95_de2000: float
    gray_mean_de2000: float
    n_patches: int
    worst_patch_id: str
    matrix_3x3: list[list[float]]
    trc_gamma_est: tuple[float, float, float]


@dataclass
class CalibrationResult:
    icc_bytes: bytes
    report: CalibrationReport
    profile_name: str
    generator_name: str


class IccProfileGenerator(ABC):
    """Pluggable ICC profile generator (e.g. future ArgyllCmsGenerator)."""

    name: str = "abstract"

    @abstractmethod
    def generate(
        self,
        patch_set: IT8PatchSet,
        ref: IT8ReferenceData,
        profile_name: str = "Coolscan IT8",
    ) -> CalibrationResult:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Colour math (CIE XYZ / CIELAB D50, ΔE76, CIEDE2000)
# ---------------------------------------------------------------------------
def xyz_to_lab(xyz: np.ndarray, white: Sequence[float] = D50_XYZ) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=np.float64)
    wn = np.asarray(white, dtype=np.float64)
    t = xyz / wn
    eps = (6.0 / 29.0) ** 3
    f = np.where(t > eps, np.cbrt(np.maximum(t, 0.0)), t / (3.0 * (6.0 / 29.0) ** 2) + 4.0 / 29.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def lab_to_xyz(lab: np.ndarray, white: Sequence[float] = D50_XYZ) -> np.ndarray:
    lab = np.asarray(lab, dtype=np.float64)
    fy = (lab[..., 0] + 16.0) / 116.0
    fx = fy + lab[..., 1] / 500.0
    fz = fy - lab[..., 2] / 200.0
    d = 6.0 / 29.0

    def _finv(f: np.ndarray) -> np.ndarray:
        return np.where(f > d, f ** 3, 3.0 * d * d * (f - 4.0 / 29.0))

    wn = np.asarray(white, dtype=np.float64)
    return np.stack([_finv(fx) * wn[0], _finv(fy) * wn[1], _finv(fz) * wn[2]], axis=-1)


def delta_e76(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum((np.asarray(lab1, float) - np.asarray(lab2, float)) ** 2, axis=-1))


def delta_e2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Vectorized CIEDE2000 (Sharma et al. 2005 reference implementation)."""
    lab1 = np.asarray(lab1, dtype=np.float64)
    lab2 = np.asarray(lab2, dtype=np.float64)
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    Cbar = 0.5 * (C1 + C2)
    G = 0.5 * (1.0 - np.sqrt(Cbar ** 7 / (Cbar ** 7 + 25.0 ** 7)))
    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)
    h1p = np.where((a1p == 0) & (b1 == 0), 0.0, np.degrees(np.arctan2(b1, a1p)) % 360.0)
    h2p = np.where((a2p == 0) & (b2 == 0), 0.0, np.degrees(np.arctan2(b2, a2p)) % 360.0)
    dLp = L2 - L1
    dCp = C2p - C1p
    cprod = C1p * C2p
    dh = h2p - h1p
    dhp = np.where(cprod == 0, 0.0, np.where(np.abs(dh) <= 180.0, dh, np.where(dh > 180.0, dh - 360.0, dh + 360.0)))
    dHp = 2.0 * np.sqrt(cprod) * np.sin(np.radians(dhp / 2.0))
    Lbp = 0.5 * (L1 + L2)
    Cbp = 0.5 * (C1p + C2p)
    hs = h1p + h2p
    hbp = np.where(
        cprod == 0,
        hs,
        np.where(np.abs(h1p - h2p) <= 180.0, 0.5 * hs, np.where(hs < 360.0, 0.5 * (hs + 360.0), 0.5 * (hs - 360.0))),
    )
    T = (
        1.0
        - 0.17 * np.cos(np.radians(hbp - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hbp))
        + 0.32 * np.cos(np.radians(3.0 * hbp + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hbp - 63.0))
    )
    dtheta = 30.0 * np.exp(-(((hbp - 275.0) / 25.0) ** 2))
    Rc = 2.0 * np.sqrt(Cbp ** 7 / (Cbp ** 7 + 25.0 ** 7))
    Sl = 1.0 + 0.015 * (Lbp - 50.0) ** 2 / np.sqrt(20.0 + (Lbp - 50.0) ** 2)
    Sc = 1.0 + 0.045 * Cbp
    Sh = 1.0 + 0.015 * Cbp * T
    Rt = -np.sin(np.radians(2.0 * dtheta)) * Rc
    return np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh))


# ---------------------------------------------------------------------------
# CGATS reference parsing
# ---------------------------------------------------------------------------
# SilverFast Standard & Advanced batch codes: 1-2 letters + 6-8 digits + optional suffix
# (E150208, E150208A, E150208-1, F3100405, K3061212, A210415, FA210415, R210113, T210111). A leading letter is
# mandatory so plain dates (2015:02:08) never match.
_TARGET_CODE_RE = re.compile(r"(?<![A-Z0-9])([A-Z]{1,2}\d{6,8}(?:-\d{1,2}|[A-Z])?)(?![A-Z0-9])")


def normalize_patch_id(raw: str) -> str:
    """Normalize IT8 sample ids: 'a1' -> 'A01', 'GS00' -> 'GS0', 'Dmin' -> 'DMIN'.

    Non-standard (SilverFast Advanced / vendor) ids such as ``M01``, ``S01``, ``EXT_01`` or ``GS24`` are kept
    (uppercased, quotes/spaces stripped) so no reference row is dropped.
    """
    base = str(raw).strip().strip('"').upper().replace(" ", "")
    s = base.replace("_", "")
    if s in ("DMIN", "DMAX"):
        return s
    m = re.fullmatch(r"GS0*(\d{1,2})", s)
    if m:
        return f"GS{int(m.group(1))}"
    m = re.fullmatch(r"([A-L])0*(\d{1,2})", s)
    if m and 1 <= int(m.group(2)) <= IT8_MAIN_COLS:
        return f"{m.group(1)}{int(m.group(2)):02d}"
    return base


def _read_text(path_or_text: Union[str, Path]) -> tuple[str, Optional[str]]:
    if isinstance(path_or_text, Path):
        p = path_or_text
    else:
        s = str(path_or_text)
        if "\n" in s or "BEGIN_DATA" in s.upper():
            return s, None
        p = Path(s)
    raw = p.read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc), str(p)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace"), str(p)


def parse_cgats_reference(path_or_text: Union[str, Path]) -> IT8ReferenceData:
    """Parse a CGATS/IT8 reference (.txt/.it8; SilverFast, Wolf Faust, Kodak Q60) into D50 XYZ & Lab."""
    text, src_path = _read_text(path_or_text)
    tok_re = re.compile(r'"[^"]*"|\S+')
    header: dict[str, str] = {}
    fields: list[str] = []
    rows: list[list[str]] = []
    mode = "header"
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        up = stripped.upper()
        if up.startswith("BEGIN_DATA_FORMAT"):
            mode = "format"
            continue
        if up.startswith("END_DATA_FORMAT"):
            mode = "header"
            continue
        if up.startswith("BEGIN_DATA"):
            mode = "data"
            continue
        if up.startswith("END_DATA"):
            mode = "header"
            continue
        toks = [t.strip('"') for t in tok_re.findall(stripped)]
        if mode == "format":
            fields.extend(t.upper() for t in toks)
        elif mode == "data":
            if toks:
                rows.append(toks)
        else:
            if len(toks) >= 2:
                header.setdefault(toks[0].upper(), " ".join(toks[1:]))

    if not fields or not rows:
        raise ValueError("CGATS 레퍼런스 형식이 아닙니다 (BEGIN_DATA_FORMAT/BEGIN_DATA 누락).")

    def _idx(*names: str) -> Optional[int]:
        for n in names:
            if n in fields:
                return fields.index(n)
        return None

    i_id = _idx("SAMPLE_ID", "SAMPLE_NAME", "SAMPLE_LOC")
    i_xyz = (_idx("XYZ_X"), _idx("XYZ_Y"), _idx("XYZ_Z"))
    i_lab = (_idx("LAB_L"), _idx("LAB_A"), _idx("LAB_B"))
    if i_id is None:
        raise ValueError("CGATS 레퍼런스에 SAMPLE_ID 필드가 없습니다.")
    has_xyz = all(i is not None for i in i_xyz)
    has_lab = all(i is not None for i in i_lab)
    if not has_xyz and not has_lab:
        raise ValueError("CGATS 레퍼런스에 XYZ_X/Y/Z 또는 LAB_L/A/B 필드가 없습니다.")

    ids: list[str] = []
    xyz_vals: list[tuple[float, float, float]] = []
    lab_vals: list[Optional[tuple[float, float, float]]] = []
    need_idx = max([i_id] + [i for i in (i_xyz if has_xyz else ()) if i is not None] + [i for i in (i_lab if has_lab else ()) if i is not None])
    for r in rows:
        if len(r) <= need_idx:
            continue
        try:
            pid = normalize_patch_id(r[i_id])
            xyz = tuple(float(r[i].replace(",", ".")) for i in i_xyz) if has_xyz else None  # type: ignore[index]
            lab = tuple(float(r[i].replace(",", ".")) for i in i_lab) if has_lab else None  # type: ignore[index]
        except (ValueError, TypeError):
            continue
        ids.append(pid)
        xyz_vals.append(xyz if xyz is not None else (math.nan, math.nan, math.nan))  # type: ignore[arg-type]
        lab_vals.append(lab)  # type: ignore[arg-type]

    if not ids:
        raise ValueError("CGATS 레퍼런스에서 유효한 패치 데이터를 찾지 못했습니다.")

    if has_xyz:
        xyz_arr = np.array(xyz_vals, dtype=np.float64)
        if float(np.nanmax(xyz_arr)) > 2.0:
            xyz_arr = xyz_arr / 100.0
    else:
        xyz_arr = lab_to_xyz(np.array(lab_vals, dtype=np.float64))
    lab_arr = xyz_to_lab(xyz_arr) if (not has_lab) else np.array(lab_vals, dtype=np.float64)

    patches_xyz = {pid: tuple(float(v) for v in xyz_arr[k]) for k, pid in enumerate(ids)}
    patches_lab = {pid: tuple(float(v) for v in lab_arr[k]) for k, pid in enumerate(ids)}
    if "GS0" not in patches_xyz and "DMIN" in patches_xyz:
        patches_xyz["GS0"] = patches_xyz["DMIN"]
        patches_lab["GS0"] = patches_lab["DMIN"]
    if "GS23" not in patches_xyz and "DMAX" in patches_xyz:
        patches_xyz["GS23"] = patches_xyz["DMAX"]
        patches_lab["GS23"] = patches_lab["DMAX"]

    target_id = ""
    for key in ("TARGET", "SERIAL", "BATCH", "DESCRIPTOR", "TARGET_TYPE", "FILE_DESCRIPTOR"):
        m = _TARGET_CODE_RE.search(header.get(key, "").upper())
        if m:
            target_id = m.group(1)
            break
    if not target_id and src_path:
        m = _TARGET_CODE_RE.search(Path(src_path).stem.upper())
        if m:
            target_id = m.group(1)
    if not target_id:
        m = _TARGET_CODE_RE.search(text[:4000].upper())
        if m:
            target_id = m.group(1)
    if not target_id:
        target_id = header.get("DESCRIPTOR", "") or (Path(src_path).stem if src_path else "IT8")

    return IT8ReferenceData(
        target_id=str(target_id),
        originator=header.get("ORIGINATOR", ""),
        created=header.get("CREATED", ""),
        patches_xyz_d50=patches_xyz,
        patches_lab=patches_lab,
        source_path=src_path,
    )


# ---------------------------------------------------------------------------
# Patch geometry, corner detection & extraction
# ---------------------------------------------------------------------------
def get_it8_patch_boxes_norm(
    gap_row_units: float = IT8_GAP_ROW_UNITS,
    gs_row_units: float = IT8_GS_ROW_UNITS,
) -> dict[str, tuple[float, float, float, float]]:
    """Normalized ``(u0, v0, u1, v1)`` cell boxes in the ``[A01, A22, L22, L01]`` ``[0, 1] x [0, 1]`` frame.

    * ``A01..L22`` occupy ``u in [0, 1]``, ``v in [0, 1]`` (22 cols x 12 rows).
    * ``GS0..GS23`` span 24 equal cols matching the 22-col pitch (``u in [-1/22, 23/22]`` — ``GS0`` overhangs
      1.0 col left, ``GS23`` overhangs 1.0 col right, ``GS1..GS22`` align 1-to-1 under cols ``01..22``) and
      sit below row ``L`` at ``v in [(12 + gap) / 12, (12 + gap + gs_h) / 12]``.
    """
    gap = _clamp_gap(gap_row_units)
    gs_h = _clamp_gs_height(gs_row_units)
    boxes: dict[str, tuple[float, float, float, float]] = {}
    for r, letter in enumerate(IT8_ROW_LETTERS):
        v0, v1 = r / float(IT8_MAIN_ROWS), (r + 1) / float(IT8_MAIN_ROWS)
        for c in range(IT8_MAIN_COLS):
            boxes[f"{letter}{c + 1:02d}"] = (c / float(IT8_MAIN_COLS), v0, (c + 1) / float(IT8_MAIN_COLS), v1)
    gv0 = (IT8_MAIN_ROWS + gap) / float(IT8_MAIN_ROWS)
    gv1 = (IT8_MAIN_ROWS + gap + gs_h) / float(IT8_MAIN_ROWS)
    for k in range(IT8_GRAY_CELLS):
        boxes[f"GS{k}"] = ((k - 1) / float(IT8_MAIN_COLS), gv0, k / float(IT8_MAIN_COLS), gv1)
    return boxes


def count_core_patches(ref: IT8ReferenceData) -> tuple[int, int]:
    """Return (total_patches, matched_core_patches) for a parsed reference (core = 288 standard ids)."""
    ids = set(ref.patches_xyz_d50)
    return len(ids), len(ids & IT8_CORE_PATCH_IDS)


def _order_quad(pts: np.ndarray) -> np.ndarray:
    """Order 4 points geometrically as TL, TR, BR, BL (image coordinates, y down)."""
    p = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    s = p.sum(axis=1)
    d = p[:, 1] - p[:, 0]
    tl = p[int(np.argmin(s))]
    br = p[int(np.argmax(s))]
    tr = p[int(np.argmin(d))]
    bl = p[int(np.argmax(d))]
    out = np.array([tl, tr, br, bl], dtype=np.float64)
    if len({tuple(np.round(q, 3)) for q in out}) < 4:
        c = p.mean(axis=0)
        ang = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
        p = p[np.argsort(ang)]
        start = int(np.argmin(p.sum(axis=1)))
        out = np.roll(p, -start, axis=0)
    return out


def _rotation_from_corners(corners_xy: np.ndarray) -> int:
    c = np.asarray(corners_xy, dtype=np.float64).reshape(4, 2)
    v = c[1] - c[0]
    ang = math.degrees(math.atan2(v[1], v[0]))  # clockwise angle in image coordinates (y down)
    return int((round(ang / 90.0) * 90) % 360)


def _to_float01(rgb: np.ndarray) -> np.ndarray:
    if rgb.dtype == np.uint16:
        return rgb.astype(np.float32) * np.float32(1.0 / 65535.0)
    if rgb.dtype == np.uint8:
        return rgb.astype(np.float32) * np.float32(1.0 / 255.0)
    arr = rgb.astype(np.float32, copy=False)
    mx = float(np.nanmax(arr)) if arr.size else 1.0
    if mx > 255.5:
        return arr / np.float32(65535.0)
    if mx > 1.5:
        return arr / np.float32(255.0)
    return arr


def _preview_luma(rgb: np.ndarray) -> np.ndarray:
    f = _to_float01(rgb)
    lum = f if f.ndim == 2 else (0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2])
    hi = float(np.percentile(lum, 99.5)) if lum.size else 1.0
    lum = np.clip(lum / max(hi, 1e-4), 0.0, 1.0)
    return np.power(lum, 1.0 / 2.2).astype(np.float32)


def _canonical_size(
    px_per_unit: float,
    gap_row_units: float = IT8_GAP_ROW_UNITS,
    gs_row_units: float = IT8_GS_ROW_UNITS,
) -> tuple[int, int]:
    """Padded canonical canvas covering 24 col units (GS0..GS23) x (12 + gap + gs_h) row units."""
    return (
        max(24, int(math.ceil(IT8_GRAY_CELLS * px_per_unit))),
        max(15, int(math.ceil(_total_rows(gap_row_units, gs_row_units) * px_per_unit))),
    )


def _canonical_homography(corners_xy: np.ndarray, cw: int, ch: int) -> np.ndarray:
    dst = np.asarray(corners_xy, dtype=np.float32).reshape(4, 2)
    src = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], dtype=np.float32)
    return cv2.getPerspectiveTransform(src, dst)


def _padded_homography(corners_xy: np.ndarray, ppu: float) -> np.ndarray:
    """Homography from padded canonical canvas ``u_px=(u*22+1)*ppu, v_px=v*12*ppu`` to ``[A01,A22,L22,L01]``."""
    dst = np.asarray(corners_xy, dtype=np.float32).reshape(4, 2)
    src = np.array(
        [
            [1.0 * ppu, 0.0],
            [(IT8_MAIN_COLS + 1.0) * ppu, 0.0],
            [(IT8_MAIN_COLS + 1.0) * ppu, IT8_MAIN_ROWS * ppu],
            [1.0 * ppu, IT8_MAIN_ROWS * ppu],
        ],
        dtype=np.float32,
    )
    return cv2.getPerspectiveTransform(src, dst)


def _wedge_score_from_values(v: np.ndarray) -> float:
    v = np.asarray(v, dtype=np.float64)
    n = v.size
    if n < 3:
        return -1.0
    vc = v - v.mean()
    vv = float(vc @ vc)
    if vv < n * 1e-8:
        return -1.0
    ic = np.arange(n, dtype=np.float64) - 0.5 * (n - 1)
    corr = -float(vc @ ic) / math.sqrt(vv * float(ic @ ic))
    mono = float(np.count_nonzero(np.diff(v) <= 0.01)) / (n - 1)
    span = max(-1.0, min(1.0, (float(v[:3].sum() - v[-3:].sum()) / 3.0) / 0.5))
    return corr + 0.3 * mono + 0.2 * span


def _gray_wedge_score(
    luma: np.ndarray,
    corners_xy: np.ndarray,
    gap_row_units: float = IT8_GAP_ROW_UNITS,
    gs_row_units: float = IT8_GS_ROW_UNITS,
) -> float:
    """Score how well GS0..GS23 (bright -> dark, left -> right) appears below ``[A01, A22, L22, L01]``."""
    ppu = 10.0
    cw, ch = _canonical_size(ppu, gap_row_units, gs_row_units)
    H = _padded_homography(corners_xy, ppu)
    warped = cv2.warpPerspective(luma, H, (cw, ch), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    boxes = get_it8_patch_boxes_norm(gap_row_units, gs_row_units)
    vals = []
    for g in range(IT8_GRAY_CELLS):
        u0, v0, u1, v1 = boxes[f"GS{g}"]
        du, dv = 0.3 * (u1 - u0), 0.3 * (v1 - v0)
        x0 = int(np.clip(round(((u0 + du) * IT8_MAIN_COLS + 1.0) * ppu), 0, cw - 1))
        x1 = int(np.clip(round(((u1 - du) * IT8_MAIN_COLS + 1.0) * ppu), x0 + 1, cw))
        y0 = int(np.clip(round((v0 + dv) * IT8_MAIN_ROWS * ppu), 0, ch - 1))
        y1 = int(np.clip(round((v1 - dv) * IT8_MAIN_ROWS * ppu), y0 + 1, ch))
        patch = warped[y0:y1, x0:x1]
        vals.append(float(np.mean(patch)) if patch.size else 0.0)
    return _wedge_score_from_values(np.asarray(vals))


class _CoreGridFitter:
    """Scores how well a quad ``[A01, A22, L22, L01]`` aligns the ISO 12641 core-288 grid + 24-col GS wedge."""

    def __init__(
        self,
        img_small: np.ndarray,
        gap_row_units: float,
        ppu: float = 8.0,
        margin: float = 0.14,
        gs_row_units: float = IT8_GS_ROW_UNITS,
    ):
        self.img = np.ascontiguousarray(img_small, dtype=np.float32)
        self.img_h, self.img_w = int(self.img.shape[0]), int(self.img.shape[1])
        self.ppu = float(ppu)
        gap = _clamp_gap(gap_row_units)
        gs_h = _clamp_gs_height(gs_row_units)
        self.cw, self.ch = _canonical_size(self.ppu, gap, gs_h)
        labels = np.full((self.ch, self.cw), -1, dtype=np.int32)
        boxes = get_it8_patch_boxes_norm(gap, gs_h)
        ids = list(boxes)
        for k, pid in enumerate(ids):
            u0, v0, u1, v1 = boxes[pid]
            du, dv = (u1 - u0) * margin, (v1 - v0) * margin
            x0 = int(np.clip(round(((u0 + du) * IT8_MAIN_COLS + 1.0) * self.ppu), 0, self.cw - 1))
            x1 = int(np.clip(round(((u1 - du) * IT8_MAIN_COLS + 1.0) * self.ppu), x0 + 1, self.cw))
            y0 = int(np.clip(round((v0 + dv) * IT8_MAIN_ROWS * self.ppu), 0, self.ch - 1))
            y1 = int(np.clip(round((v1 - dv) * IT8_MAIN_ROWS * self.ppu), y0 + 1, self.ch))
            labels[y0:y1, x0:x1] = k
        self.n_core = len(ids)
        self.n_lab = self.n_core
        flat = labels.ravel()
        self.sel = np.flatnonzero(flat >= 0)
        self.lab = flat[self.sel]
        self.cnt = np.maximum(np.bincount(self.lab, minlength=self.n_lab).astype(np.float64), 1.0)
        pos = {pid: k for k, pid in enumerate(ids)}
        self.gs_idx = np.array([pos[f"GS{g}"] for g in range(IT8_GRAY_CELLS)], dtype=np.int64)
        self.main_idx = np.array([pos[f"{lt}{c:02d}"] for lt in IT8_ROW_LETTERS for c in range(1, IT8_MAIN_COLS + 1)], dtype=np.int64)
        self.main_grid_idx = self.main_idx.reshape(IT8_MAIN_ROWS, IT8_MAIN_COLS)
        self.expected_aspect = IT8_MAIN_COLS / float(IT8_MAIN_ROWS)
        self._full_pts = np.array(
            [[0.0, 0.0], [self.cw, 0.0], [self.cw, self.ch], [0.0, self.ch]], dtype=np.float32
        ).reshape(-1, 1, 2)
        # Neighbouring-cell pairs: true alignment makes neighbours distinct patches, whereas half/double-scale
        # aliasing samples the same patch twice (identical neighbours) and is penalized.
        adj_v, adj_h = [], []
        for r, letter in enumerate(IT8_ROW_LETTERS):
            for c in range(1, IT8_MAIN_COLS + 1):
                if c < IT8_MAIN_COLS:
                    adj_h.append((pos[f"{letter}{c:02d}"], pos[f"{letter}{c + 1:02d}"]))
                if r + 1 < IT8_MAIN_ROWS:
                    adj_v.append((pos[f"{letter}{c:02d}"], pos[f"{IT8_ROW_LETTERS[r + 1]}{c:02d}"]))
        for gi in range(IT8_GRAY_CELLS - 1):
            adj_h.append((pos[f"GS{gi}"], pos[f"GS{gi + 1}"]))
        self.adj_v = np.array(adj_v, dtype=np.int64)
        self.adj_h = np.array(adj_h, dtype=np.int64)

    def _contrast_term(self, means: np.ndarray, noise2: float, pairs: np.ndarray, within: float) -> float:
        d2 = np.sum((means[pairs[:, 0]] - means[pairs[:, 1]]) ** 2, axis=1)
        repeat = float(np.mean(d2 < (9.0 * noise2 + 2e-5)))
        return math.log((float(np.median(d2)) + 1e-6) / (within + 1e-5)) - 6.0 * repeat

    def _warp(self, quad: np.ndarray) -> tuple[np.ndarray, float]:
        H = _padded_homography(quad, self.ppu)
        warped = cv2.warpPerspective(
            self.img, H, (self.cw, self.ch), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(0.0, 0.0, 0.0),
        )
        pts = cv2.perspectiveTransform(self._full_pts, H).reshape(4, 2)
        oob = (
            float(np.maximum(0.0, -pts[:, 0]).sum())
            + float(np.maximum(0.0, pts[:, 0] - self.img_w).sum())
            + float(np.maximum(0.0, -pts[:, 1]).sum())
            + float(np.maximum(0.0, pts[:, 1] - self.img_h).sum())
        ) / max(float(self.img_w + self.img_h), 1.0)
        return warped.reshape(-1, 3)[self.sel].astype(np.float64), oob

    def aspect_penalty(self, quad: np.ndarray) -> float:
        q = np.asarray(quad, dtype=np.float64)
        wid = 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]))
        hei = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
        if hei < 1e-6 or wid < 1e-6:
            return 10.0
        dev = abs(math.log((wid / hei) / self.expected_aspect))
        return 3.0 * max(0.0, dev - math.log(1.35))

    def score(self, quad: np.ndarray) -> float:
        px, oob = self._warp(quad)
        mean = np.empty((self.n_lab, 3))
        var = np.empty((self.n_lab, 3))
        for c in range(3):
            s = np.bincount(self.lab, weights=px[:, c], minlength=self.n_lab)
            ss = np.bincount(self.lab, weights=px[:, c] * px[:, c], minlength=self.n_lab)
            mean[:, c] = s / self.cnt
            var[:, c] = np.maximum(ss / self.cnt - mean[:, c] ** 2, 0.0)
        cell_var = var.sum(axis=1)
        main_var = cell_var[self.main_idx]
        gs_var = cell_var[self.gs_idx]
        within = float(np.mean(main_var)) + 1.5 * float(np.mean(gs_var))
        noise2 = float(np.median(main_var))
        grid = 0.5 * (
            self._contrast_term(mean, noise2, self.adj_v, within)
            + self._contrast_term(mean, noise2, self.adj_h, within)
        )
        # Penalize uniform border columns/rows so 1-col/1-row shifts into a flat margin lose to the true core.
        mm = mean[self.main_grid_idx]  # (12, 22, 3)
        thresh = 9.0 * noise2 + 2e-5
        col_rep = np.mean(np.sum((mm[:-1] - mm[1:]) ** 2, axis=-1) < thresh, axis=0)
        row_rep = np.mean(np.sum((mm[:, :-1] - mm[:, 1:]) ** 2, axis=-1) < thresh, axis=1)
        strip_pen = 5.0 * (
            float(np.sum(np.maximum(0.0, col_rep - 0.75)))
            + float(np.sum(np.maximum(0.0, row_rep - 0.75)))
        )
        gs = mean[self.gs_idx]
        gs_luma = 0.299 * gs[:, 0] + 0.587 * gs[:, 1] + 0.114 * gs[:, 2]
        gs_chroma = float(np.mean(np.max(gs, axis=-1) - np.min(gs, axis=-1)))
        return grid - strip_pen + 2.5 * _wedge_score_from_values(gs_luma) - 5.0 * gs_chroma - 30.0 * oob


def _inset_quad(q: np.ndarray, t: float, b: float, l: float, r: float) -> np.ndarray:
    def _p(u: float, v: float) -> np.ndarray:
        return (1 - u) * (1 - v) * q[0] + u * (1 - v) * q[1] + u * v * q[2] + (1 - u) * v * q[3]

    return np.array([_p(l, t), _p(1 - r, t), _p(1 - r, 1 - b), _p(l, 1 - b)], dtype=np.float64)


def _rectified_core_search(
    img_small: np.ndarray,
    outer: np.ndarray,
    gap_row_units: float,
    _debug: Optional[dict] = None,
    fitter: Optional[_CoreGridFitter] = None,
    gs_row_units: float = IT8_GS_ROW_UNITS,
) -> np.ndarray:
    """Locate the ISO 12641 ``[A01, A22, L22, L01]`` rectangle inside rectified ``outer`` with 1D prefix-sum searches.

    In the rectified frame ``R``, ``(y_top, y_bot)`` spans top of row ``A`` to bottom of ``GS`` (``12 + gap + gs_h``
    row units) and ``(x_gs_lo, x_gs_hi)`` spans all 24 cols ``GS0..GS23`` (with ``A01..L22`` occupying the inner
    22 cols ``1..22``). The returned quad is mapped back to ``[A01, A22, L22, L01]``.
    """
    gap = _clamp_gap(gap_row_units)
    gs_h = _clamp_gs_height(gs_row_units)
    tot = _total_rows(gap, gs_h)
    q = np.asarray(outer, dtype=np.float64)
    # Expand outer by 10% on each side so eroded outer edges (e.g. dark GS23 on dark border) stay in-bounds with real pixels.
    pad = 0.10
    q_pad = _inset_quad(q, -pad, -pad, -pad, -pad)
    w_o = 0.5 * (np.linalg.norm(q_pad[1] - q_pad[0]) + np.linalg.norm(q_pad[2] - q_pad[3]))
    h_o = 0.5 * (np.linalg.norm(q_pad[3] - q_pad[0]) + np.linalg.norm(q_pad[2] - q_pad[1]))
    Wr = int(np.clip(round(w_o * 1.25), 200, 900))
    Hr = int(np.clip(round(Wr * h_o / max(w_o, 1e-6)), 120, 900))
    Hm = _canonical_homography(q_pad, Wr, Hr)
    R = cv2.warpPerspective(
        np.ascontiguousarray(img_small, dtype=np.float32), Hm, (Wr, Hr),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float64)

    main_frac = [(i / tot, (i + 1) / tot) for i in range(IT8_MAIN_ROWS)]
    gs_frac = ((IT8_MAIN_ROWS + gap) / tot, 1.0)
    coarse_margin, fine_margin = 0.22, 0.14

    def _wedge_either(v: np.ndarray) -> float:
        # Mirror-agnostic during the search (emulsion-flipped scans); the final full score picks the direction.
        return max(_wedge_score_from_values(v), _wedge_score_from_values(v[::-1]))

    def _interval_stats(
        P: np.ndarray, P2: np.ndarray, bi: np.ndarray, a: np.ndarray, b: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """P/P2: (bands, n+1, 3) prefix sums; a/b: (cells,) int bounds -> means (b,c,3), summed var (b,c)."""
        n = np.maximum(b - a, 1).astype(np.float64)[None, :, None]
        m = (P[bi, b] - P[bi, a]) / n
        v = (P2[bi, b] - P2[bi, a]) / n - m * m
        return m, np.maximum(v, 0.0).sum(axis=-1)

    def _prep_fracs(fr: list[tuple[float, float]], m_frac: float) -> tuple[np.ndarray, np.ndarray]:
        f0 = np.array([a + m_frac * (b - a) for a, b in fr], dtype=np.float64)
        f1 = np.array([b - m_frac * (b - a) for a, b in fr], dtype=np.float64)
        return f0, f1

    def _cells(lo: float, hi: float, f0: np.ndarray, f1: np.ndarray, n_max: int) -> tuple[np.ndarray, np.ndarray]:
        span = hi - lo
        a = np.clip(np.round(lo + f0 * span).astype(np.int64), 0, n_max)
        b = np.clip(np.round(lo + f1 * span).astype(np.int64), 0, n_max)
        return a, np.maximum(b, np.minimum(a + 1, n_max))

    def _contrast_2d(
        means: np.ndarray, noise2: float, within: float, strip_pen: bool = False
    ) -> tuple[float, float]:
        """Adjacent contrast along axis 0 of ``means`` (n_pairs+1, n_strips, 3); optional uniform-strip penalty."""
        d2 = np.sum((means[:-1] - means[1:]) ** 2, axis=-1)
        rep_mask = d2 < (9.0 * noise2 + 2e-5)
        repeat = float(np.mean(rep_mask))
        # Median (not mean) neighbour contrast: a few huge margin/chart-edge jumps must not dominate.
        sc = math.log((float(np.median(d2)) + 1e-6) / (within + 1e-5)) - 6.0 * repeat
        pen = 5.0 * float(np.sum(np.maximum(0.0, np.mean(rep_mask, axis=0) - 0.75))) if strip_pen else 0.0
        return sc, pen

    def _band_prefix(profiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = np.zeros(profiles.shape[:-2] + (1, 3))
        return np.concatenate([z, np.cumsum(profiles, axis=-2)], axis=-2), np.concatenate([z, np.cumsum(profiles ** 2, axis=-2)], axis=-2)

    bi_cols = np.arange(IT8_MAIN_COLS)[:, None]
    bi_rows = np.arange(IT8_MAIN_ROWS)[:, None]
    bi_one = np.array([[0]], dtype=np.int64)

    def _y_score_fn(xg0: float, xg1: float, m_frac: float = fine_margin) -> Callable[[float, float], float]:
        # Sample the inner 22 column bands (1..22 of the 24-col span) so both A01..L22 and GS1..GS22 align.
        cols = []
        span_x = xg1 - xg0
        for j in range(IT8_MAIN_COLS):
            c0 = int(round(xg0 + (j + 1.2) / IT8_GRAY_CELLS * span_x))
            c1 = int(round(xg0 + (j + 1.8) / IT8_GRAY_CELLS * span_x))
            c0, c1 = int(np.clip(c0, 0, Wr - 1)), int(np.clip(max(c1, c0 + 1), 1, Wr))
            cols.append(R[:, c0:c1].mean(axis=1))
        prof = np.stack(cols)  # (22, Hr, 3)
        P, P2 = _band_prefix(prof)
        f0, f1 = _prep_fracs(main_frac + [gs_frac], m_frac)

        def _score(y_top: float, y_bot: float) -> float:
            a, b = _cells(y_top, y_bot, f0, f1, Hr)
            m, v = _interval_stats(P, P2, bi_cols, a, b)  # (22, 13, 3), (22, 13)
            v_main = v[:, :IT8_MAIN_ROWS]
            # Real IT8 slides have '1..22' digits in the gap row, so do not penalize gap variance; the 2-row GS wedge pins Y.
            within = float(np.mean(v_main)) + 0.5 * float(np.mean(v[:, -1]))
            noise2 = float(np.median(v_main))
            mm = m[:, :IT8_MAIN_ROWS]  # (22, 12, 3)
            vc, _ = _contrast_2d(mm.transpose(1, 0, 2), noise2, within, strip_pen=False)
            hc, unif_row_pen = _contrast_2d(mm, noise2, within, strip_pen=True)
            g_rgb = m[:, -1]
            gl = 0.299 * g_rgb[:, 0] + 0.587 * g_rgb[:, 1] + 0.114 * g_rgb[:, 2]
            chroma = float(np.mean(np.max(g_rgb, axis=-1) - np.min(g_rgb, axis=-1)))
            return 0.5 * (vc + hc) - unif_row_pen + 2.5 * _wedge_either(gl) - 5.0 * chroma

        return _score

    def _x_score_fn(y_top: float, y_bot: float, m_frac: float = fine_margin) -> Callable[[float, float], float]:
        rows = []
        for f0_r, f1_r in main_frac + [gs_frac]:
            r0 = int(round(y_top + (f0_r + 0.2 * (f1_r - f0_r)) * (y_bot - y_top)))
            r1 = int(round(y_top + (f1_r - 0.2 * (f1_r - f0_r)) * (y_bot - y_top)))
            r0, r1 = int(np.clip(r0, 0, Hr - 1)), int(np.clip(max(r1, r0 + 1), 1, Hr))
            rows.append(R[r0:r1].mean(axis=0))
        prof = np.stack(rows)  # (13, Wr, 3): 12 main + GS
        P, P2 = _band_prefix(prof)
        P_main, P2_main = P[:IT8_MAIN_ROWS], P2[:IT8_MAIN_ROWS]
        P_gs, P2_gs = P[IT8_MAIN_ROWS:], P2[IT8_MAIN_ROWS:]
        # Inner 22 cols (1..22 of 24) for A01..L22; full 24 cols (0..23) for GS0..GS23.
        fm0, fm1 = _prep_fracs([((c + 1) / IT8_GRAY_CELLS, (c + 2) / IT8_GRAY_CELLS) for c in range(IT8_MAIN_COLS)], m_frac)
        fg0, fg1 = _prep_fracs([(g / IT8_GRAY_CELLS, (g + 1) / IT8_GRAY_CELLS) for g in range(IT8_GRAY_CELLS)], m_frac)

        def _score(xg0: float, xg1: float) -> float:
            a, b = _cells(xg0, xg1, fm0, fm1, Wr)
            m, v = _interval_stats(P_main, P2_main, bi_rows, a, b)  # (12, 22, 3)
            ag, bg = _cells(xg0, xg1, fg0, fg1, Wr)
            mg, vg = _interval_stats(P_gs, P2_gs, bi_one, ag, bg)  # (1, 24, 3)
            within = float(np.mean(v)) + 2.0 * float(np.mean(vg))
            noise2 = float(np.median(v))
            hc, _ = _contrast_2d(m.transpose(1, 0, 2), noise2, within, strip_pen=False)
            # Every core column A..L has distinct rows; a uniform white/black/gray border column repeats vertically.
            vc, unif_col_pen = _contrast_2d(m, noise2, within, strip_pen=True)
            gl = 0.299 * mg[0, :, 0] + 0.587 * mg[0, :, 1] + 0.114 * mg[0, :, 2]
            chroma = float(np.mean(np.max(mg[0], axis=-1) - np.min(mg[0], axis=-1)))
            gs_noise = float(np.mean(vg)) / max(noise2, 1e-6)
            return 0.5 * (hc + vc) - unif_col_pen + 4.0 * _wedge_either(gl) - 6.0 * chroma - 0.5 * math.log1p(gs_noise)

        return _score

    def _dense_pair(
        coarse_score: Callable[[float, float], float],
        fine_score: Callable[[float, float], float],
        n: int,
        step_frac: float = 0.012,
        top_k: int = 1,
    ) -> list[tuple[float, float]]:
        step_g = max(1.0, step_frac * n)
        lo_v = np.arange(0.0, 0.48 * n + 1e-9, step_g)
        grid = []
        for av in lo_v:
            for bv in lo_v:
                lo, hi = float(av), float(n - bv)
                if hi - lo < 0.2 * n:
                    continue
                grid.append((coarse_score(lo, hi), lo, hi))
        grid.sort(reverse=True)
        # Pick distinct coarse basins so a single broad suboptimal peak cannot starve the sharp true optimum.
        sep = max(2.0, 0.02 * n)
        seeds: list[tuple[float, float]] = []
        for _, lo0, hi0 in grid:
            if all(max(abs(lo0 - sl), abs(hi0 - sh)) >= sep for sl, sh in seeds):
                seeds.append((lo0, hi0))
                if len(seeds) >= 5:
                    break
        refined: list[tuple[float, float, float]] = []
        for lo0, hi0 in seeds:
            cur = (fine_score(lo0, hi0), lo0, hi0)
            step = max(0.5, 0.5 * step_g)
            while step >= 0.25:
                improved = True
                while improved:
                    improved = False
                    for dl, dh in (
                        (step, 0), (-step, 0), (0, step), (0, -step),
                        (step, step), (-step, -step),
                    ):
                        lo, hi = cur[1] + dl, cur[2] + dh
                        if lo < 0.0 or hi > float(n) or hi - lo < 0.2 * n:
                            continue
                        s = fine_score(lo, hi)
                        if s > cur[0] + 1e-9:
                            cur, improved = (s, lo, hi), True
                step /= 2.0
            if all(max(abs(cur[1] - rl), abs(cur[2] - rh)) >= 1.5 for _, rl, rh in refined):
                refined.append(cur)
        refined.sort(reverse=True)
        if not refined:
            return [(0.0, float(n))]
        return [(lo, hi) for _, lo, hi in refined[:top_k]]

    def _to_main_quad(xg0: float, xg1: float, yt: float, yb: float) -> np.ndarray:
        col_w = (xg1 - xg0) / float(IT8_GRAY_CELLS)
        lx0, lx1 = xg0 + col_w, xg1 - col_w
        ly0 = yt
        ly1 = yt + (yb - yt) * (IT8_MAIN_ROWS / tot)
        rect = np.array([[lx0, ly0], [lx1, ly0], [lx1, ly1], [lx0, ly1]], dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(rect, Hm).reshape(4, 2).astype(np.float64)

    f_pad = pad / (1.0 + 2.0 * pad)
    xg0, xg1 = f_pad * Wr, (1.0 - f_pad) * Wr
    yt, yb = f_pad * Hr, (1.0 - f_pad) * Hr
    yt, yb = _dense_pair(_y_score_fn(xg0, xg1, coarse_margin), _y_score_fn(xg0, xg1, fine_margin), Hr, 0.014)[0]
    x_cands = _dense_pair(_x_score_fn(yt, yb, coarse_margin), _x_score_fn(yt, yb, fine_margin), Wr, 0.012, top_k=4)
    xg0, xg1 = x_cands[0]
    yt2, yb2 = _dense_pair(_y_score_fn(xg0, xg1, coarse_margin), _y_score_fn(xg0, xg1, fine_margin), Hr, 0.014)[0]
    if max(abs(yt2 - yt), abs(yb2 - yb)) > 1.5:
        yt, yb = yt2, yb2
        x_cands = _dense_pair(_x_score_fn(yt, yb, coarse_margin), _x_score_fn(yt, yb, fine_margin), Wr, 0.012, top_k=4)
        xg0, xg1 = x_cands[0]
    else:
        yt, yb = yt2, yb2
    best_quad = _to_main_quad(xg0, xg1, yt, yb)
    if fitter is not None and len(x_cands) > 1:
        best_2d = -1e18
        for cx0, cx1 in x_cands:
            cand_q = _to_main_quad(cx0, cx1, yt, yb)
            s2d = max(fitter.score(cand_q), fitter.score(cand_q[[1, 0, 3, 2]])) - fitter.aspect_penalty(cand_q)
            if s2d > best_2d:
                best_2d, best_quad, xg0, xg1 = s2d, cand_q, cx0, cx1
    if _debug is not None:
        _debug.update(Hm=Hm, Wr=Wr, Hr=Hr, y_fn=_y_score_fn, x_fn=_x_score_fn, rect=(xg0, xg1, yt, yb))
    return best_quad


def _fit_core_quad(
    fitter: _CoreGridFitter,
    outer: np.ndarray,
    coarse_only: bool = False,
    fine_only: bool = False,
) -> tuple[np.ndarray, float, list[float]]:
    """Coordinate-descent inset search (top/bottom/left/right) locking the outer quad onto the core-288 grid."""
    params = [0.0, 0.0, 0.0, 0.0]

    def _ok(p: list[float]) -> bool:
        return p[0] + p[1] < 0.8 and p[2] + p[3] < 0.8

    best = fitter.score(_inset_quad(outer, *params))
    big = (np.linspace(-0.08, 0.45, 23), 2)
    fine = [(np.linspace(-0.03, 0.03, 13), 2), (np.linspace(-0.006, 0.006, 13), 1)]
    if coarse_only:
        schedules = [big]
    elif fine_only:
        schedules = fine
    else:
        schedules = [big] + fine
    for offsets, sweeps in schedules:
        absolute = offsets is big[0]
        for _ in range(sweeps):
            for side in range(4):
                base = params[side]
                for off in offsets:
                    val = float(off) if absolute else base + float(off)
                    trial = list(params)
                    trial[side] = val
                    if not _ok(trial):
                        continue
                    s = fitter.score(_inset_quad(outer, *trial))
                    if s > best + 1e-9:
                        best, params = s, trial
    return _inset_quad(outer, *params), best, params


def _refine_corners_free(
    fitter: _CoreGridFitter,
    quad: np.ndarray,
    best: float,
    fracs: Sequence[float] = (0.010, 0.004, 0.0015),
    sweeps: int = 2,
) -> tuple[np.ndarray, float]:
    """Per-corner (8 DOF) local refinement so mild perspective / keystone is matched exactly."""
    q = np.asarray(quad, dtype=np.float64).copy()
    diag = float(np.linalg.norm(q[2] - q[0]))
    for frac in fracs:
        step = diag * frac
        for _ in range(sweeps):
            for i in range(4):
                for d in range(2):
                    for sgn in (-1.0, 1.0):
                        trial = q.copy()
                        trial[i, d] += sgn * step
                        s = fitter.score(trial)
                        if s > best + 1e-9:
                            best, q = s, trial
    return q, best


def _fallback_rect(w: int, h: int) -> np.ndarray:
    """Default ``[A01, A22, L22, L01]`` rectangle leaving room below row L and 1-col overhangs for GS0..GS23."""
    x0, x1 = 0.12 * w, 0.88 * w
    y0, y1 = 0.10 * h, 0.68 * h
    bw, bh = x1 - x0, y1 - y0
    if bw / max(bh, 1e-6) > IT8_ASPECT:
        nbw = bh * IT8_ASPECT
        dx = 0.5 * (bw - nbw)
        x0, x1 = x0 + dx, x1 - dx
    else:
        nbh = bw / IT8_ASPECT
        dy = 0.5 * (bh - nbh)
        y0, y1 = y0 + dy, y1 - dy
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def _refine_quad_lines(quad: np.ndarray, contour_pts: np.ndarray) -> np.ndarray:
    """Refine a coarse TL,TR,BR,BL quad by robust line fits to contour points near each side (perspective-aware)."""
    try:
        q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
        diag = float(np.linalg.norm(q[2] - q[0]))
        tol = max(2.0, 0.015 * diag)
        lines = []
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            ab = b - a
            L = float(np.linalg.norm(ab))
            if L < 1e-6:
                return q
            u = ab / L
            nrm = np.array([-u[1], u[0]])
            rel = contour_pts - a
            t = rel @ u
            dist = np.abs(rel @ nrm)
            sel = (dist < tol) & (t > 0.08 * L) & (t < 0.92 * L)
            if int(np.count_nonzero(sel)) < 8:
                lines.append((a, u))
                continue
            vx, vy, x0, y0 = cv2.fitLine(contour_pts[sel].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).reshape(4)
            lines.append((np.array([x0, y0], dtype=np.float64), np.array([vx, vy], dtype=np.float64)))
        out = np.zeros((4, 2))
        for i in range(4):
            p1, d1 = lines[(i - 1) % 4]
            p2, d2 = lines[i]
            A = np.array([d1, -d2]).T
            if abs(float(np.linalg.det(A))) < 1e-9:
                return q
            s = np.linalg.solve(A, p2 - p1)
            out[i] = p1 + s[0] * d1
        if float(np.max(np.linalg.norm(out - q, axis=1))) > 0.12 * diag:
            return q
        return out
    except Exception:
        return np.asarray(quad, dtype=np.float64).reshape(4, 2)


def orient_it8_target_landscape(rgb: np.ndarray) -> tuple[np.ndarray, int]:
    """Rotate portrait IT8.7/1 scans (height > width, e.g. FH-835M) 90° CW into landscape."""
    arr = np.ascontiguousarray(rgb)
    if arr.ndim >= 2 and int(arr.shape[0]) > int(arr.shape[1]):
        return np.ascontiguousarray(np.rot90(arr, k=-1)), 90
    return arr, 0


def detect_it8_corners(rgb: np.ndarray, gap_row_units: float = IT8_GAP_ROW_UNITS) -> tuple[np.ndarray, int]:
    """Detect the ISO 12641 IT8.7/1 ``[A01, A22, L22, L01]`` colour-grid corners and clockwise rotation (deg).

    Returned corners are in ORIGINAL image coordinates in canonical target order:
    ``[A01 (top-left), A22 (top-right), L22 (bottom-right), L01 (bottom-left)]`` — for a 180° scan corner[0]
    is geometrically bottom-right; mirrored (emulsion-flipped) scans are encoded in the ordering itself.
    ``GS0..GS23`` (24 cols wide, 2 rows tall, overhanging 1 col left/right) sits below row ``L`` with ``GS0``
    bright on the left and ``GS23`` dark on the right. Outer labels (``A..L``, ``1..22``), logos, barcodes,
    alignment marks, headers and SilverFast Advanced extra patches are excluded.
    """
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    fallback = _fallback_rect(w, h)
    if cv2 is None or h < 32 or w < 32:
        return fallback, 0
    try:
        gap = _clamp_gap(gap_row_units)
        tot_r = _total_rows(gap, IT8_GS_ROW_UNITS)
        luma = _preview_luma(rgb)
        scale = min(1.0, 900.0 / float(max(h, w)))
        sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
        small = cv2.resize(luma, (sw, sh), interpolation=cv2.INTER_AREA)
        outer: Optional[np.ndarray] = None
        gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
        sigma = max(1.5, 0.012 * min(sw, sh))
        dens = cv2.GaussianBlur(mag, (0, 0), sigma)
        dens_u8 = np.clip(dens / max(float(np.percentile(dens, 99.5)), 1e-6) * 255.0, 0, 255).astype(np.uint8)
        thr, _ = cv2.threshold(dens_u8, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        mask = (dens_u8 >= max(8.0, 0.6 * float(thr))).astype(np.uint8)
        k = max(3, int(round(0.04 * min(sw, sh))) | 1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        def _quad_from_contour(cnt_: np.ndarray) -> np.ndarray:
            hull_ = cv2.convexHull(cnt_)
            peri_ = cv2.arcLength(hull_, True)
            approx_ = cv2.approxPolyDP(hull_, 0.02 * peri_, True)
            if (
                len(approx_) == 4
                and cv2.isContourConvex(approx_)
                and float(cv2.contourArea(approx_)) >= 0.97 * max(1.0, float(cv2.contourArea(hull_)))
            ):
                quad_ = approx_.reshape(4, 2).astype(np.float64)
            else:
                quad_ = cv2.boxPoints(cv2.minAreaRect(hull_)).astype(np.float64)
            # Straight-edge line fits keep the true perspective (keystone) of the region
            return _refine_quad_lines(_order_quad(quad_), cnt_.reshape(-1, 2).astype(np.float64)) / scale

        outers: list[np.ndarray] = []
        if contours:
            cnt = max(contours, key=cv2.contourArea)
            area_frac = cv2.contourArea(cnt) / float(sw * sh)
            if 0.04 <= area_frac <= 0.995:
                filled = np.zeros_like(mask)
                cv2.drawContours(filled, [cnt], -1, 1, thickness=-1)
                er = max(1, int(round(1.6 * sigma)))
                filled = cv2.erode(filled, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * er + 1, 2 * er + 1)))
                contours2, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                if contours2:
                    outers.append(_quad_from_contour(max(contours2, key=cv2.contourArea)))
        # Second hypothesis: the bright film area inside the dark slide mount. A high-contrast barcode / logo can
        # dominate the edge-density mask; the core lock-on then trims margins, labels, headers and Advanced extras.
        thr_b, _ = cv2.threshold(np.clip(small * 255.0, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        bright = (small * 255.0 >= max(10.0, float(thr_b))).astype(np.uint8)
        kb = max(3, int(round(0.015 * min(sw, sh))) | 1)
        bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (kb, kb)))
        bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3 * kb, 3 * kb)))
        contours_b, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if contours_b:
            cb = max(contours_b, key=cv2.contourArea)
            if 0.04 <= cv2.contourArea(cb) / float(sw * sh) <= 0.97:
                qb = _quad_from_contour(cb)
                diag_b = float(np.linalg.norm(qb[2] - qb[0]))
                if not outers or float(np.max(np.linalg.norm(_order_quad(qb) - _order_quad(outers[0]), axis=1))) > 0.03 * diag_b:
                    outers.append(qb)
        if not outers:
            mx, my = 0.02 * w, 0.02 * h
            outers.append(np.array([[mx, my], [w - mx, my], [w - mx, h - my], [mx, h - my]], dtype=np.float64))

        # Core-288 lock-on on a <= 640 px gamma-lifted RGB proxy (4 rotations x mirror per outer hypothesis).
        f = _to_float01(rgb)
        if f.ndim == 2:
            f = np.repeat(f[..., None], 3, axis=2)
        f = f[..., :3]
        fs = min(1.0, 640.0 / float(max(h, w)))
        prox = cv2.resize(np.ascontiguousarray(f, dtype=np.float32), (max(32, int(round(w * fs))), max(32, int(round(h * fs)))), interpolation=cv2.INTER_AREA)
        lum = 0.299 * prox[..., 0] + 0.587 * prox[..., 1] + 0.114 * prox[..., 2]
        hi = max(float(np.percentile(lum, 99.5)), 1e-4)
        prox = np.power(np.clip(prox / hi, 0.0, 1.0), 1.0 / 2.2).astype(np.float32)
        fit_s = _CoreGridFitter(prox, gap, ppu=5.0)  # fast search scorer
        fitter = _CoreGridFitter(prox, gap, ppu=8.0)  # final precision scorer

        def _total(f_: _CoreGridFitter, q: np.ndarray, s: Optional[float] = None) -> float:
            return (f_.score(q) if s is None else s) - f_.aspect_penalty(q)

        b_inset = (gap + IT8_GS_ROW_UNITS) / tot_r
        lr_inset = 1.0 / float(IT8_GRAY_CELLS)
        coarse = []
        for outer in outers:
            geo_s = _order_quad(outer) * fs
            for k_shift in range(4):
                cand = np.roll(geo_s, -k_shift, axis=0)
                # The full target is wider than tall (24 x ~15.1 units): skip orderings where width is the short side.
                top = 0.5 * (np.linalg.norm(cand[1] - cand[0]) + np.linalg.norm(cand[2] - cand[3]))
                side = 0.5 * (np.linalg.norm(cand[3] - cand[0]) + np.linalg.norm(cand[2] - cand[1]))
                if top < 0.75 * side:
                    continue
                # Three starts: raw cand (when dark gap splits A01..L22 from GS), tight full-core inset, and rectified search.
                starts = [
                    cand,
                    _inset_quad(cand, 0.0, b_inset, lr_inset, lr_inset),
                    _rectified_core_search(prox, cand, gap, fitter=fitter),
                ]
                for st_i, st in enumerate(starts):
                    for q0 in (st, st[[1, 0, 3, 2]]):  # normal + mirrored (emulsion flipped) ordering
                        raw_s0 = fitter.score(q0)
                        s0 = _total(fitter, q0, raw_s0)
                        if st_i < 2:
                            q_l, raw_l = _refine_corners_free(fitter, q0, raw_s0, fracs=(0.012, 0.005), sweeps=1)
                            s_l = _total(fitter, q_l, raw_l)
                        else:
                            q_l, _ = _refine_corners_free(fit_s, q0, fit_s.score(q0), fracs=(0.03, 0.012, 0.005), sweeps=1)
                            s_l = _total(fitter, q_l)
                            if s_l < s0:
                                # Coarse fit_s quantization drifted off a sharp rectified peak; snap directly with fitter.
                                q_l, raw_l = _refine_corners_free(fitter, q0, raw_s0, fracs=(0.012, 0.005), sweeps=1)
                                s_l = _total(fitter, q_l, raw_l)
                        coarse.append((s_l, q_l) if s_l >= s0 else (s0, q0))
        coarse.sort(key=lambda t: t[0], reverse=True)
        best_score, best_quad = -1e18, coarse[0][1]
        for _, start in coarse[:2]:
            q_f, s_f, _ = _fit_core_quad(fitter, start, fine_only=True)
            q_f, s_f = _refine_corners_free(fitter, q_f, s_f)
            tot = _total(fitter, q_f, s_f)
            if tot > best_score:
                best_score, best_quad = tot, q_f
        best_corners = best_quad / fs
        return best_corners.astype(np.float64), _rotation_from_corners(best_corners)
    except Exception:
        return fallback, 0


def _trimmed_mean(vals: np.ndarray, trim: float = 0.10) -> np.ndarray:
    v = np.sort(vals.reshape(-1, vals.shape[-1]), axis=0)
    n = v.shape[0]
    k = int(math.floor(n * trim))
    if n - 2 * k >= 1:
        v = v[k:n - k]
    return v.mean(axis=0)


def extract_it8_patches(
    rgb: np.ndarray,
    corners_xy: np.ndarray,
    inner_margin: float = 0.30,
    gap_row_units: float = IT8_GAP_ROW_UNITS,
    gs_row_units: float = IT8_GS_ROW_UNITS,
) -> IT8PatchSet:
    """Perspective-warp linear RGB via ``[A01, A22, L22, L01]`` onto a padded 24-col canvas and sample 288 patches."""
    if cv2 is None:
        raise RuntimeError("OpenCV(cv2)가 필요합니다.")
    gap = _clamp_gap(gap_row_units)
    gs_h = _clamp_gs_height(gs_row_units)
    corners = np.asarray(corners_xy, dtype=np.float64).reshape(4, 2)
    img = _to_float01(rgb)
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    img = np.ascontiguousarray(img[..., :3], dtype=np.float32)
    top = float(np.linalg.norm(corners[1] - corners[0]))
    bottom = float(np.linalg.norm(corners[2] - corners[3]))
    ppu = float(np.clip(max(top, bottom) / float(IT8_MAIN_COLS), 12.0, 80.0))
    cw, ch = _canonical_size(ppu, gap, gs_h)
    H = _padded_homography(corners, ppu)
    warped = cv2.warpPerspective(img, H, (cw, ch), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)

    m = float(np.clip(inner_margin, 0.0, 0.45))
    patches: dict[str, np.ndarray] = {}
    for pid, (u0, v0, u1, v1) in get_it8_patch_boxes_norm(gap_row_units=gap, gs_row_units=gs_h).items():
        du, dv = (u1 - u0) * m, (v1 - v0) * m
        x0 = int(np.clip(round(((u0 + du) * IT8_MAIN_COLS + 1.0) * ppu), 0, cw - 1))
        x1 = int(np.clip(round(((u1 - du) * IT8_MAIN_COLS + 1.0) * ppu), x0 + 1, cw))
        y0 = int(np.clip(round((v0 + dv) * IT8_MAIN_ROWS * ppu), 0, ch - 1))
        y1 = int(np.clip(round((v1 - dv) * IT8_MAIN_ROWS * ppu), y0 + 1, ch))
        cell = warped[y0:y1, x0:x1]
        patches[pid] = np.clip(_trimmed_mean(cell.astype(np.float64), 0.10), 0.0, 1.0)

    pw, phh = _canonical_size(40.0, gap, gs_h)
    prev = cv2.resize(warped, (pw, phh), interpolation=cv2.INTER_AREA)
    hi = float(np.percentile(prev, 99.5)) if prev.size else 1.0
    prev_u8 = np.clip(np.power(np.clip(prev / max(hi, 1e-4), 0.0, 1.0), 1.0 / 2.2) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return IT8PatchSet(
        corners_xy=corners.copy(),
        patches_rgb=patches,
        warped_preview_u8=np.ascontiguousarray(prev_u8),
        rotation_applied_deg=_rotation_from_corners(corners),
    )


# ---------------------------------------------------------------------------
# 1D barcode reader (Code 39 + Code 128)
# ---------------------------------------------------------------------------
_CODE39 = {
    "0": "000110100", "1": "100100001", "2": "001100001", "3": "101100000", "4": "000110001",
    "5": "100110000", "6": "001110000", "7": "000100101", "8": "100100100", "9": "001100100",
    "A": "100001001", "B": "001001001", "C": "101001000", "D": "000011001", "E": "100011000",
    "F": "001011000", "G": "000001101", "H": "100001100", "I": "001001100", "J": "000011100",
    "K": "100000011", "L": "001000011", "M": "101000010", "N": "000010011", "O": "100010010",
    "P": "001010010", "Q": "000000111", "R": "100000110", "S": "001000110", "T": "000010110",
    "U": "110000001", "V": "011000001", "W": "111000000", "X": "010010001", "Y": "110010000",
    "Z": "011010000", "-": "010000101", ".": "110000100", " ": "011000100", "*": "010010100",
    "$": "010101000", "/": "010100010", "+": "010001010", "%": "000101010",
}
_CODE39_REV = {v: k for k, v in _CODE39.items()}

_CODE128 = (
    "212222", "222122", "222221", "121223", "121322", "131222", "122213", "122312", "132212", "221213",
    "221312", "231212", "112232", "122132", "122231", "113222", "123122", "123221", "223211", "221132",
    "221231", "213212", "223112", "312131", "311222", "321122", "321221", "312212", "322112", "322211",
    "212123", "212321", "232121", "111323", "131123", "131321", "112313", "132113", "132311", "211313",
    "231113", "231311", "112133", "112331", "132131", "113123", "113321", "133121", "313121", "211331",
    "231131", "213113", "213311", "213131", "311123", "311321", "331121", "312113", "312311", "332111",
    "314111", "221411", "431111", "111224", "111422", "121124", "121421", "141122", "141221", "112214",
    "112412", "122114", "122411", "142112", "142211", "241211", "221114", "413111", "241112", "134111",
    "111242", "121142", "121241", "114212", "124112", "124211", "411212", "421112", "421211", "212141",
    "214121", "412121", "111143", "111341", "131141", "114113", "114311", "411113", "411311", "113141",
    "114131", "311141", "411131", "211412", "211214", "211232",
)
_CODE128_STOP = "2331112"
_CODE128_REV = {p: i for i, p in enumerate(_CODE128)}


def _encode_code39_runs(text: str, narrow: int = 2, wide: int = 5) -> list[int]:
    """Bar/space run widths (bar first) for '*TEXT*' (used by self-tests / synthetic targets)."""
    runs: list[int] = []
    for k, chx in enumerate(f"*{text.upper()}*"):
        pat = _CODE39[chx]
        runs.extend(wide if b == "1" else narrow for b in pat)
        if k < len(text) + 1:
            runs.append(narrow)
    return runs


def _encode_code128_runs(text: str, module: int = 2) -> list[int]:
    """Bar/space run widths for Code 128 set B (used by self-tests / synthetic targets)."""
    vals = [104] + [ord(c) - 32 for c in text]
    chk = (vals[0] + sum(i * v for i, v in enumerate(vals[1:], start=1))) % 103
    vals.append(chk)
    runs: list[int] = []
    for v in vals:
        runs.extend(int(d) * module for d in _CODE128[v])
    runs.extend(int(d) * module for d in _CODE128_STOP)
    return runs


def _decode_code39(widths: np.ndarray, bars: np.ndarray) -> list[str]:
    out: list[str] = []
    n = len(widths)

    def _cls(seg: np.ndarray) -> Optional[str]:
        if len(seg) != 9:
            return None
        order = np.argsort(seg)
        narrow_max = float(seg[order[5]])
        wide_min = float(seg[order[6]])
        if wide_min < 1.5 * narrow_max:
            return None
        pat = "".join("1" if seg[i] >= wide_min else "0" for i in range(9))
        return _CODE39_REV.get(pat)

    for i in range(0, n - 9):
        if not bars[i]:
            continue
        if _cls(widths[i:i + 9]) != "*":
            continue
        j = i + 10
        chars: list[str] = []
        while j + 9 <= n:
            c = _cls(widths[j:j + 9])
            if c is None:
                break
            if c == "*":
                if chars:
                    out.append("".join(chars))
                break
            chars.append(c)
            j += 10
    return out


def _decode_code128(widths: np.ndarray, bars: np.ndarray) -> list[str]:
    out: list[str] = []
    n = len(widths)

    def _sym(seg: np.ndarray) -> Optional[int]:
        if len(seg) != 6:
            return None
        unit = float(seg.sum()) / 11.0
        if unit <= 0:
            return None
        mods = np.clip(np.rint(seg / unit), 1, 4).astype(int)
        if int(mods.sum()) != 11:
            return None
        return _CODE128_REV.get("".join(str(m) for m in mods))

    for i in range(0, n - 6):
        if not bars[i]:
            continue
        start = _sym(widths[i:i + 6])
        if start not in (103, 104, 105):
            continue
        vals = [start]
        j = i + 6
        ok = False
        while j + 6 <= n:
            seg7 = widths[j:j + 7]
            if len(seg7) == 7:
                unit7 = float(seg7.sum()) / 13.0
                mods7 = np.clip(np.rint(seg7 / max(unit7, 1e-6)), 1, 4).astype(int)
                if "".join(str(m) for m in mods7) == _CODE128_STOP:
                    ok = True
                    break
            v = _sym(widths[j:j + 6])
            if v is None:
                break
            vals.append(v)
            j += 6
        if not ok or len(vals) < 3:
            continue
        chk = (vals[0] + sum(k * v for k, v in enumerate(vals[1:-1], start=1))) % 103
        if chk != vals[-1]:
            continue
        code_set = {103: "A", 104: "B", 105: "C"}[vals[0]]
        txt: list[str] = []
        for v in vals[1:-1]:
            if v == 99:
                code_set = "C"
            elif v == 100 and code_set != "B":
                code_set = "B"
            elif v == 101 and code_set != "A":
                code_set = "A"
            elif v >= 96:
                continue
            elif code_set == "C":
                txt.append(f"{v:02d}")
            elif code_set == "B":
                txt.append(chr(v + 32))
            else:
                txt.append(chr(v + 32) if v < 64 else chr(v - 64))
        if txt:
            out.append("".join(txt))
    return out


def _profile_runs(
    profile: np.ndarray,
    invert: bool,
    thr_frac: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray]:
    p = profile.astype(np.float32)
    if p.size < 16:
        return np.zeros(0), np.zeros(0, dtype=bool)
    lo, hi = float(np.percentile(p, 5)), float(np.percentile(p, 95))
    if hi - lo < 0.05:
        return np.zeros(0), np.zeros(0, dtype=bool)
    if thr_frac is None and cv2 is not None:
        p8 = np.clip((p - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)
        otsu_t, _ = cv2.threshold(p8, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        thr = lo + (float(otsu_t) / 255.0) * (hi - lo)
    else:
        f = 0.5 if thr_frac is None else float(thr_frac)
        thr = lo + f * (hi - lo)
    dark = p < thr
    if invert:
        dark = ~dark
    change = np.flatnonzero(np.diff(dark.astype(np.int8))) + 1
    edges = np.concatenate([[0], change, [len(dark)]])
    widths = np.diff(edges).astype(np.float64)
    bars = dark[edges[:-1]]
    return widths, bars


def _clean_code(s: str) -> Optional[str]:
    c = re.sub(r"[^A-Z0-9-]", "", s.upper()).strip("-")
    return c if 4 <= len(c) <= 16 else None


def _extract_code_from_text(s: str) -> Optional[str]:
    up = str(s or "").upper()
    m = _TARGET_CODE_RE.search(up)
    if m:
        return m.group(1)
    return _clean_code(up)


def _rectified_margin_strips(
    luma: np.ndarray,
    corners_xy: np.ndarray,
    gap_row_units: float = IT8_GAP_ROW_UNITS,
    gs_row_units: float = IT8_GS_ROW_UNITS,
) -> list[np.ndarray]:
    """Warp extended bottom/top/left/right margin strips around ``[A01, A22, L22, L01]`` into horizontal strips."""
    if cv2 is None:
        return []
    corners = np.asarray(corners_xy, dtype=np.float32).reshape(4, 2)
    src_unit = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    H_norm = cv2.getPerspectiveTransform(src_unit, corners)
    top_len = float(np.linalg.norm(corners[1] - corners[0]))
    bot_len = float(np.linalg.norm(corners[2] - corners[3]))
    ppu = float(np.clip(max(top_len, bot_len) / float(IT8_MAIN_COLS) * 1.5, 36.0, 90.0))
    gap = _clamp_gap(gap_row_units)
    gs_h = _clamp_gs_height(gs_row_units)
    gs_bot = (IT8_MAIN_ROWS + gap + gs_h) / float(IT8_MAIN_ROWS)

    def _warp_box(u0: float, v0: float, u1: float, v1: float, transpose: bool = False) -> Optional[np.ndarray]:
        pts_u = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], dtype=np.float32).reshape(-1, 1, 2)
        dst = cv2.perspectiveTransform(pts_u, H_norm).reshape(4, 2)
        sw = max(32, int(round(abs(u1 - u0) * IT8_MAIN_COLS * ppu)))
        sh = max(16, int(round(abs(v1 - v0) * IT8_MAIN_ROWS * ppu)))
        src_s = np.array([[0.0, 0.0], [sw, 0.0], [sw, sh], [0.0, sh]], dtype=np.float32)
        Hs = cv2.getPerspectiveTransform(src_s, dst)
        warped = cv2.warpPerspective(
            luma, Hs, (sw, sh), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
        )
        return np.ascontiguousarray(warped.T) if transpose else np.ascontiguousarray(warped)

    strips: list[np.ndarray] = []
    specs = (
        (-2.0 / IT8_MAIN_COLS, gs_bot, (IT8_MAIN_COLS + 2.0) / IT8_MAIN_COLS, gs_bot + 3.8 / IT8_MAIN_ROWS, False),
        (-2.0 / IT8_MAIN_COLS, -4.2 / IT8_MAIN_ROWS, (IT8_MAIN_COLS + 2.0) / IT8_MAIN_COLS, 0.0, False),
        (-4.5 / IT8_MAIN_COLS, -1.0 / IT8_MAIN_ROWS, -1.0 / IT8_MAIN_COLS, gs_bot + 1.0 / IT8_MAIN_ROWS, True),
        ((IT8_MAIN_COLS + 1.0) / IT8_MAIN_COLS, -1.0 / IT8_MAIN_ROWS, (IT8_MAIN_COLS + 4.5) / IT8_MAIN_COLS, gs_bot + 1.0 / IT8_MAIN_ROWS, True),
    )
    for u0, v0, u1, v1, tr in specs:
        s = _warp_box(u0, v0, u1, v1, transpose=tr)
        if s is not None and s.shape[0] >= 8 and s.shape[1] >= 40:
            strips.append(s)
    return strips


def _find_barcode_rois(strip: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Locate candidate 1D horizontal barcode bar-clusters inside a grayscale strip via |dI/dx| - |dI/dy| density."""
    sh, sw = strip.shape[:2]
    if cv2 is None or sh < 6 or sw < 40:
        return []
    gx = np.abs(cv2.Sobel(strip, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(strip, cv2.CV_32F, 0, 1, ksize=3))
    energy = np.maximum(0.0, gx - 0.85 * gy)
    kw = max(9, int(round(0.05 * sw)) | 1)
    kh = max(3, int(round(0.06 * sh)) | 1)
    sm = cv2.blur(energy, (kw, kh))
    mx = float(sm.max())
    if mx < 0.04:
        return []
    rois: list[tuple[float, int, int, int, int]] = []
    for frac in (0.45, 0.32):
        mask = (sm >= max(0.03, frac * mx)).astype(np.uint8)
        ck = cv2.getStructuringElement(cv2.MORPH_RECT, (max(7, kw // 2), max(3, kh)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ck)
        num, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, num):
            x, y, bw, bh, area = stats[i]
            if bw < 32 or bh < 5 or bw / max(float(bh), 1.0) < 1.8:
                continue
            # Refine exact bar rows inside (x..x+bw, y..y+bh) using horizontal gradient row energy
            sub_e = energy[y : y + bh, x : x + bw].mean(axis=1)
            if sub_e.size == 0 or float(sub_e.max()) < 0.05:
                continue
            r_sel = np.flatnonzero(sub_e >= 0.42 * float(sub_e.max()))
            if r_sel.size < 4:
                continue
            y0, y1 = y + int(r_sel[0]), y + int(r_sel[-1]) + 1
            if (x + bw - x) / max(float(y1 - y0), 1.0) < 1.8:
                continue
            score = float(sm[y0:y1, x : x + bw].mean()) * float(bw * (y1 - y0))
            if all(abs(x - rx) > 10 or abs(y0 - ry) > 8 for _, rx, ry, _, _ in rois):
                rois.append((score, int(x), int(y0), int(x + bw), int(y1)))
    rois.sort(reverse=True)
    return [(x0, y0, x1, y1) for _, x0, y0, x1, y1 in rois[:4]]


def _decode_cv2_aux(roi_u8: np.ndarray) -> list[str]:
    """Run OpenCV built-in BarcodeDetector / QRCodeDetector when available (zero external dependencies)."""
    out: list[str] = []
    if cv2 is None or roi_u8.size < 64:
        return out
    try:
        if hasattr(cv2, "barcode") and hasattr(cv2.barcode, "BarcodeDetector"):
            bd = cv2.barcode.BarcodeDetector()
            for sc in (1, 2):
                im = cv2.resize(roi_u8, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC) if sc > 1 else roi_u8
                res = bd.detectAndDecodeMulti(im) if hasattr(bd, "detectAndDecodeMulti") else None
                if res is not None and res[0]:
                    for txt in res[1]:
                        if txt:
                            out.append(str(txt))
    except Exception:
        pass
    try:
        if hasattr(cv2, "QRCodeDetector"):
            qr = cv2.QRCodeDetector()
            txt, _, _ = qr.detectAndDecode(roi_u8)
            if txt:
                out.append(str(txt))
    except Exception:
        pass
    return out


_OCR_TEMPLATES_CACHE: Optional[dict[str, list[tuple[np.ndarray, float]]]] = None


def _get_ocr_templates() -> dict[str, list[tuple[np.ndarray, float]]]:
    """Lazily build normalized sans-serif character templates (Pillow built-in DejaVuSans + optional system sans)."""
    global _OCR_TEMPLATES_CACHE
    if _OCR_TEMPLATES_CACHE is not None:
        return _OCR_TEMPLATES_CACHE
    chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"
    templates: dict[str, list[tuple[np.ndarray, float]]] = {ch: [] for ch in chars}
    pil_fonts = []
    try:
        from PIL import Image, ImageDraw, ImageFont

        try:
            pil_fonts.append(ImageFont.load_default(size=40))
        except TypeError:  # older Pillow < 10.1
            pass
        for fp in (
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ):
            try:
                pil_fonts.append(ImageFont.truetype(fp, 40))
                break
            except Exception:
                continue
        for ch in chars:
            for fnt in pil_fonts:
                im = Image.new("L", (72, 72), 0)
                ImageDraw.Draw(im).text((12, 8), ch, fill=255, font=fnt)
                arr = np.asarray(im, dtype=np.float32) / 255.0
                ys, xs = np.nonzero(arr > 0.2)
                if xs.size == 0:
                    continue
                crop = arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
                asp = crop.shape[1] / max(float(crop.shape[0]), 1.0)
                for blur in (0.0, 1.5, 2.5):
                    cb = cv2.GaussianBlur(crop, (0, 0), blur) if (blur > 0 and cv2 is not None) else crop
                    norm = cv2.resize(cb, (20, 28), interpolation=cv2.INTER_AREA) if cv2 is not None else cb
                    norm = norm - norm.mean()
                    templates[ch].append((norm / (float(np.linalg.norm(norm)) + 1e-6), asp))
    except Exception:
        pass
    if cv2 is not None and not templates["E"]:
        for ch in chars:
            canvas = np.zeros((64, 64), dtype=np.uint8)
            cv2.putText(canvas, ch, (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 255, 3, cv2.LINE_AA)
            ys, xs = np.nonzero(canvas > 64)
            if xs.size == 0:
                continue
            crop = canvas[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(np.float32) / 255.0
            asp = crop.shape[1] / max(float(crop.shape[0]), 1.0)
            norm = cv2.resize(crop, (20, 28), interpolation=cv2.INTER_AREA)
            norm = norm - norm.mean()
            templates[ch].append((norm / (float(np.linalg.norm(norm)) + 1e-6), asp))
    _OCR_TEMPLATES_CACHE = templates
    return templates


def _ocr_barcode_caption(gray_band: np.ndarray) -> Optional[tuple[str, float]]:
    """Read human-readable IT8 target code printed directly beneath a proprietary 1D barcode (e.g. SilverFast)."""
    if cv2 is None or gray_band.ndim != 2 or gray_band.shape[0] < 6 or gray_band.shape[1] < 24:
        return None
    # Trim any dark slide-mount border rows at the far edge so bg/fg stay anchored to the film + ink.
    bg = float(np.percentile(gray_band, 85))
    row_med = np.median(gray_band, axis=1)
    valid_rows = np.flatnonzero(row_med >= 0.45 * bg)
    if valid_rows.size >= 6:
        gray_band = gray_band[int(valid_rows[0]) : int(valid_rows[-1]) + 1]
    bg = float(np.percentile(gray_band, 85))
    fg = float(np.percentile(gray_band, 2))
    if bg - fg < 0.08:
        return None
    dark = np.clip((bg - gray_band) / max(bg - fg, 0.05), 0.0, 1.0)
    sh, sw = dark.shape
    sc = max(4.0, min(8.0, 64.0 / max(sh, 1)))
    up = cv2.resize(dark, (int(round(sw * sc)), int(round(sh * sc))), interpolation=cv2.INTER_CUBIC)
    Hu, Wu = up.shape
    templates = _get_ocr_templates()
    votes: dict[str, float] = {}
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    digits = "0123456789"

    def _best_char(pn: np.ndarray, asp: float, allowed: str) -> tuple[str, float]:
        bc, bs = "?", -1e9
        for ch_k in allowed:
            for tmpl, t_asp in templates.get(ch_k, ()):
                s = float((pn * tmpl).sum()) - 0.35 * abs(asp - t_asp)
                if s > bs:
                    bs, bc = s, ch_k
        return bc, bs

    for thr in (0.32, 0.39, 0.46, 0.53):
        bw = (up > thr).astype(np.uint8) * 255
        num_lab, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        clean = np.zeros_like(bw)
        for i in range(1, num_lab):
            _, y, w, h, area = stats[i]
            if h < 0.22 * Hu or area < 14:
                continue
            if y == 0 and h < 0.35 * Hu:
                continue
            if w > 0.45 * Wu:
                continue
            clean[labels == i] = 255
        col_sum = (clean > 0).sum(axis=0)
        in_c = col_sum > 0
        ch_e = np.flatnonzero(np.diff(in_c.astype(np.int8))) + 1
        segs = np.concatenate([[0], ch_e, [len(in_c)]])
        raw_boxes: list[tuple[int, int, int, int]] = []
        for i in range(len(segs) - 1):
            if in_c[segs[i]]:
                c0, c1 = int(segs[i]), int(segs[i + 1])
                ys = np.flatnonzero((clean[:, c0:c1] > 0).any(axis=1))
                if ys.size < 0.22 * Hu:
                    continue
                raw_boxes.append((c0, int(ys[0]), c1, int(ys[-1]) + 1))
        if not (7 <= len(raw_boxes) <= 12):
            continue
        r0_w = int(round(float(np.median([b[1] for b in raw_boxes]))))
        r1_w = int(round(float(np.median([b[3] for b in raw_boxes]))))
        word_h = r1_w - r0_w
        if word_h < 8:
            continue
        # Drop any narrow stray noise fragment (< 0.14 * word_h wide) that cannot be a real character.
        raw_boxes = [b for b in raw_boxes if (b[2] - b[0]) >= max(2, int(round(0.14 * word_h)))]
        if not (7 <= len(raw_boxes) <= 12):
            continue
        glyphs: list[tuple[np.ndarray, float, float]] = []
        for c0, r0, c1, r1 in raw_boxes:
            patch = up[r0_w:r1_w, c0:c1]
            asp = (c1 - c0) / max(float(word_h), 1.0)
            rel_h = (r1 - r0) / max(float(word_h), 1.0)
            p = cv2.resize(patch, (20, 28), interpolation=cv2.INTER_AREA).astype(np.float32)
            p = p - p.mean()
            pn = p / (float(np.linalg.norm(p)) + 1e-6)
            glyphs.append((pn, asp, rel_h))
        n = len(glyphs)
        # Match against SilverFast/Kodak/Fuji target code grammar: [A-Z]{1,2}\d{6,8}(?:-\d{1,2}|[A-Z])?
        cand_best: Optional[tuple[float, str]] = None
        for n_pref in (1, 2):
            for suf_kind in ("none", "letter", "dash1", "dash2"):
                suf_len = {"none": 0, "letter": 1, "dash1": 2, "dash2": 3}[suf_kind]
                n_dig = n - n_pref - suf_len
                if not (6 <= n_dig <= 8):
                    continue
                if suf_kind.startswith("dash") and glyphs[n - suf_len][2] > 0.45:
                    continue
                cs, scs = [], []
                for idx, (pn, asp, _) in enumerate(glyphs):
                    if idx < n_pref:
                        c_, s_ = _best_char(pn, asp, letters)
                    elif idx < n_pref + n_dig:
                        c_, s_ = _best_char(pn, asp, digits)
                    elif suf_kind == "letter":
                        c_, s_ = _best_char(pn, asp, letters)
                    elif idx == n - suf_len:
                        c_, s_ = "-", 0.60
                    else:
                        c_, s_ = _best_char(pn, asp, digits)
                    cs.append(c_)
                    scs.append(s_)
                code = "".join(cs)
                avg = float(np.mean(scs))
                if avg >= 0.52 and _TARGET_CODE_RE.fullmatch(code):
                    if cand_best is None or avg > cand_best[0]:
                        cand_best = (avg, code)
        if cand_best is not None:
            votes[cand_best[1]] = votes.get(cand_best[1], 0.0) + cand_best[0]
    if not votes:
        return None
    best_code, best_score = max(votes.items(), key=lambda kv: kv[1])
    return best_code, best_score


def detect_it8_target_code(
    rgb: np.ndarray,
    corners_xy: Optional[np.ndarray] = None,
    gap_row_units: float = IT8_GAP_ROW_UNITS,
) -> Optional[str]:
    """Read SilverFast/Kodak/Fuji target codes from rectified margin strips & local barcode ROIs.

    Supports Code 39, Code 128, OpenCV auxiliary barcode/QR decoders, and human-readable caption OCR directly
    anchored to detected 1D barcode bar clusters (such as LaserSoft's proprietary 30-bar SilverFast barcode).
    """
    try:
        luma = _preview_luma(rgb)
        h, w = luma.shape[:2]
        if h < 16 or w < 16:
            return None
        votes: Counter = Counter()
        ocr_votes: dict[str, float] = {}

        def _decode_profile_1d(prof: np.ndarray, thrs: Sequence[Optional[float]]) -> None:
            if prof.size < 20:
                return
            if cv2 is not None and prof.size < 900:
                p_up = cv2.resize(prof[None, :].astype(np.float32), (prof.size * 3, 1), interpolation=cv2.INTER_CUBIC)[0]
            else:
                p_up = prof.astype(np.float32)
            for thr_f in thrs:
                for direction in (1, -1):
                    pr = p_up[::direction]
                    for inv in (False, True):
                        widths, bars = _profile_runs(pr, inv, thr_frac=thr_f)
                        if len(widths) < 12:
                            continue
                        for txt in _decode_code39(widths, bars) + _decode_code128(widths, bars):
                            c = _extract_code_from_text(txt)
                            if c:
                                votes[c] += 4 if _TARGET_CODE_RE.fullmatch(c) else 1

        def _scan_strip(strip: np.ndarray, allow_flipped_caption: bool) -> None:
            sh, sw = strip.shape[:2]
            if sh < 4 or sw < 40:
                return
            # 1. Local barcode ROIs: multi-threshold 1D decoding + OpenCV auxiliary decoders
            rois = _find_barcode_rois(strip)
            for x0, y0, x1, y1 in rois:
                pad_x = max(6, int(round(0.06 * (x1 - x0))))
                rx0, rx1 = max(0, x0 - pad_x), min(sw, x1 + pad_x)
                roi = strip[y0:y1, rx0:rx1]
                rh = roi.shape[0]
                if rh >= 3 and roi.shape[1] >= 24:
                    bands_1d = [
                        roi[int(0.15 * rh) : max(1, int(0.85 * rh))].mean(axis=0),
                        roi[int(0.20 * rh) : max(1, int(0.55 * rh))].mean(axis=0),
                        roi[int(0.45 * rh) : max(1, int(0.85 * rh))].mean(axis=0),
                        roi[rh // 2],
                    ]
                    for pr in bands_1d:
                        _decode_profile_1d(pr, (None, 0.35, 0.45, 0.55, 0.65))
                    roi_u8 = np.clip(roi * 255.0, 0, 255).astype(np.uint8)
                    for txt in _decode_cv2_aux(roi_u8):
                        c = _extract_code_from_text(txt)
                        if c:
                            votes[c] += 4 if _TARGET_CODE_RE.fullmatch(c) else 1
                # If 1D barcode is a genuine multi-bar cluster (e.g. SilverFast proprietary 30-bar code) and
                # didn't decode via Code 39/128, check the human-readable caption anchored directly below/above it.
                bh = y1 - y0
                if bh >= 5 and (x1 - x0) / max(float(bh), 1.0) >= 2.2:
                    mid_w, _ = _profile_runs(roi[rh // 2], False, thr_frac=None)
                    if len(mid_w) >= 24:
                        cap_h = max(11, int(round(1.50 * bh)))
                        if y1 + 4 < sh:
                            cap_lo = strip[y1 : min(sh, y1 + cap_h), rx0:rx1]
                            res = _ocr_barcode_caption(cap_lo)
                            if res is not None:
                                ocr_votes[res[0]] = ocr_votes.get(res[0], 0.0) + res[1]
                        if allow_flipped_caption and y0 > 4:
                            cap_hi = strip[max(0, y0 - cap_h) : y0, rx0:rx1][::-1, ::-1]
                            res = _ocr_barcode_caption(cap_hi)
                            if res is not None:
                                ocr_votes[res[0]] = ocr_votes.get(res[0], 0.0) + res[1]

            # 2. Scanline fallback across the strip (for clean synthetic or wide-margin Code 39/128 strips)
            if not votes:
                n_lines = min(11, sh)
                for yy in np.linspace(0, sh - 1, n_lines).astype(int):
                    p0, p1 = max(0, yy - 1), min(sh, yy + 2)
                    _decode_profile_1d(strip[p0:p1].mean(axis=0), (None, 0.50))
                    if votes and votes.most_common(1)[0][1] >= 8:
                        break

        # Prefer rectified margin strips from [A01, A22, L22, L01] when corners are available.
        if corners_xy is not None:
            for st in _rectified_margin_strips(luma, corners_xy, gap_row_units=gap_row_units):
                _scan_strip(st, allow_flipped_caption=False)
                if votes and votes.most_common(1)[0][1] >= 8:
                    break
        # Fallback to whole-image edge bands (when corners_xy is None or rectified margins found nothing).
        if not votes and not ocr_votes:
            band_h = max(4, int(0.25 * h))
            band_w = max(4, int(0.25 * w))
            raw_bands = [
                luma[h - band_h :],
                luma[:band_h],
                np.ascontiguousarray(luma[:, :band_w].T),
                np.ascontiguousarray(luma[:, w - band_w :].T),
            ]
            for b in raw_bands:
                _scan_strip(np.ascontiguousarray(b), allow_flipped_caption=True)
                if votes and votes.most_common(1)[0][1] >= 8:
                    break
        if votes:
            return votes.most_common(1)[0][0]
        if ocr_votes:
            return max(ocr_votes.items(), key=lambda kv: kv[1])[0]
        return None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Reference download (SilverFast / Wolf Faust) with local cache
# ---------------------------------------------------------------------------
def _default_cache_dir() -> Path:
    return Path.home() / ".cache" / "ScanStudioForCoolscan" / "it8_refs"


_REF_SUFFIXES = (".txt", ".it8", ".cgats", ".cie")
_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


class _AnchorExtractor(HTMLParser):
    """Lightweight stdlib HTML anchor extractor returning ``(href, inner_text)`` pairs."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.anchors: list[tuple[str, str]] = []
        self._cur_href: Optional[str] = None
        self._cur_text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        if tag.lower() == "a":
            for k, v in attrs:
                if k.lower() == "href" and v:
                    self._cur_href = v.strip()
                    self._cur_text = []
                    break

    def handle_data(self, data: str) -> None:
        if self._cur_href is not None:
            self._cur_text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._cur_href is not None:
            self.anchors.append((self._cur_href, " ".join("".join(self._cur_text).split())))
            self._cur_href = None
            self._cur_text = []


def _build_ssl_context() -> ssl.SSLContext:
    try:
        import certifi  # type: ignore

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _describe_http_error(exc: Exception) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code} {exc.reason or ''}".strip()
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, ssl.SSLError):
            return f"SSL 오류 ({reason})"
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return "연결 시간 초과 (Timeout)"
        return f"연결 오류 ({reason})"
    if isinstance(exc, ssl.SSLError):
        return f"SSL 오류 ({exc})"
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return "연결 시간 초과 (Timeout)"
    return f"{exc.__class__.__name__}: {exc}"


def _find_local_reference_files(folder: Union[str, Path], code: str) -> list[Path]:
    """Case-insensitive flexible lookup: CODE.txt/.it8, CODE_*.txt, *_CODE.txt, *CODE*.it8 (exact matches first)."""
    try:
        d = Path(folder)
        files = [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in _REF_SUFFIXES]
    except Exception:
        return []
    c = str(code).upper()
    c_flat = c.replace("-", "")

    def _rank(p: Path) -> Optional[int]:
        stem = p.stem.upper()
        tokens = [t for t in re.split(r"[^A-Z0-9-]+", stem) if t]
        if stem == c:
            return 0
        if c in tokens:
            return 1
        if any(t.replace("-", "") == c_flat for t in tokens):
            return 2
        if c in stem:
            return 3
        if c_flat and c_flat in stem.replace("-", "").replace("_", ""):
            return 4
        return None

    ranked = [(r, p.name.lower(), p) for p in files if (r := _rank(p)) is not None]
    ranked.sort(key=lambda t: (t[0], t[1]))
    return [p for _, _, p in ranked]


def _http_get(url: str, timeout_s: float, max_bytes: int = 25 * 1024 * 1024) -> bytes:
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https", "file"):
        raise ValueError(f"지원하지 않는 URL 스킴입니다: {scheme or url}")
    req = urllib.request.Request(url, headers=_BROWSER_HEADERS)
    open_kw: dict = {"timeout": timeout_s}
    if scheme == "https":
        open_kw["context"] = _build_ssl_context()
    with urllib.request.urlopen(req, **open_kw) as resp:  # noqa: S310 (http/https/file only)
        data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("다운로드 크기 초과")
    return data


def _try_parse_ref_bytes(data: bytes) -> Optional[IT8ReferenceData]:
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        return None
    try:
        ref = parse_cgats_reference(text)
    except Exception:
        return None
    return ref if len(ref.patches_xyz_d50) >= 100 else None


def fetch_it8_reference(
    target_code: str,
    cache_dir: Optional[Union[str, Path]] = None,
    timeout_s: float = 12.0,
    index_urls: Optional[Sequence[str]] = None,
) -> tuple[Optional[Path], str]:
    """Locate/download the CGATS reference for ``target_code`` (cache first). Never raises."""
    code = re.sub(r"[^A-Za-z0-9-]", "", str(target_code or "")).upper().strip("-")
    if len(code) < 3:
        return None, "타겟 코드가 비어 있거나 너무 짧습니다 (예: E150208)."
    code_flat = code.replace("-", "")
    try:
        cdir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
        cdir.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        return None, f"레퍼런스 캐시 폴더를 만들 수 없습니다: {exc}"

    for p in _find_local_reference_files(cdir, code):
        try:
            if len(parse_cgats_reference(p).patches_xyz_d50) >= 100:
                return p, f"캐시된 레퍼런스를 사용합니다: {p.name}"
        except Exception:
            continue

    if index_urls:
        pages = list(index_urls)
    else:
        group_q = urllib.parse.quote(code[:3])
        pages = [
            f"{SILVERFAST_IT8_DOWNLOAD_URL}?group={group_q}",
            SILVERFAST_IT8_DOWNLOAD_URL,
            WOLF_FAUST_IT8_URL,
        ]
    href_re = re.compile(r"""href\s*=\s*["']([^"'#>]+)["']""", re.IGNORECASE)
    net_errors: list[str] = []
    pages_fetched = 0
    for page in pages:
        try:
            html_txt = _http_get(page, timeout_s, max_bytes=4 * 1024 * 1024).decode("utf-8", errors="replace")
            pages_fetched += 1
        except Exception as exc:
            detail = _describe_http_error(exc)
            host = urllib.parse.urlparse(page).netloc or page
            net_errors.append(f"{host}: {detail}")
            _LOG.warning("IT8 reference index fetch failed (%s): %s", page, detail)
            continue
        page_scheme = urllib.parse.urlparse(page).scheme.lower()
        # Remote pages may only lead to http(s) downloads (never injected file:// or javascript: hrefs);
        # a local file:// index (offline mirror / tests) may reference sibling local files.
        allowed_schemes = {"http", "https"} | ({"file"} if page_scheme == "file" else set())
        parser = _AnchorExtractor()
        try:
            parser.feed(html_txt)
        except Exception:
            pass
        anchors = list(parser.anchors)
        seen_hrefs = {h for h, _ in anchors}
        for raw_href in href_re.findall(html_txt):
            h_clean = raw_href.strip()
            if h_clean and h_clean not in seen_hrefs:
                anchors.append((h_clean, ""))
                seen_hrefs.add(h_clean)

        ranked_links: list[tuple[int, str]] = []
        for href, anchor_txt in anchors:
            if not href or href.startswith(("#", "javascript:", "mailto:")):
                continue
            full = urllib.parse.urljoin(page, href)
            if full == page:
                continue
            parsed_link = urllib.parse.urlparse(full)
            if parsed_link.scheme.lower() not in allowed_schemes:
                continue
            full_u = urllib.parse.unquote(full).upper()
            txt_u = anchor_txt.upper()
            url_match = (code in full_u) or (len(code_flat) >= 4 and code_flat in full_u.replace("-", ""))
            txt_match = (code in txt_u) or (len(code_flat) >= 4 and code_flat in txt_u.replace("-", ""))
            if not (url_match or txt_match):
                continue
            ext = parsed_link.path.rsplit(".", 1)[-1].upper() if "." in parsed_link.path else ""
            is_ref_ext = ext in ("TXT", "IT8", "ZIP", "CGATS", "CIE")
            prio = 0 if (url_match and is_ref_ext) else (1 if is_ref_ext else (2 if url_match else 3))
            ranked_links.append((prio, full))
        ranked_links.sort(key=lambda t: t[0])

        for link in dict.fromkeys(u for _, u in ranked_links):
            try:
                data = _http_get(link, timeout_s)
            except Exception as exc:
                detail = _describe_http_error(exc)
                net_errors.append(f"{link.rsplit('/', 1)[-1] or link}: {detail}")
                _LOG.warning("IT8 reference download failed (%s): %s", link, detail)
                continue
            payloads: list[tuple[str, bytes]] = []
            is_zip = data[:4] == b"PK\x03\x04" or data[:2] == b"PK"
            if is_zip:
                try:
                    with zipfile.ZipFile(io.BytesIO(data)) as zf:
                        fallback_members: list[tuple[str, bytes]] = []
                        for info in zf.infolist():
                            nm = info.filename.upper()
                            if info.is_dir() or info.file_size > 8 * 1024 * 1024:
                                continue
                            if nm.rsplit(".", 1)[-1] in ("TXT", "IT8", "CGATS", "CIE"):
                                payloads.append((info.filename, zf.read(info)))
                            elif info.file_size <= 2 * 1024 * 1024:
                                raw_m = zf.read(info)
                                if b"BEGIN_DATA" in raw_m:
                                    fallback_members.append((info.filename, raw_m))
                        if not payloads:
                            payloads = fallback_members
                    payloads.sort(key=lambda kv: (code not in kv[0].upper(), kv[0]))
                except Exception as exc:
                    net_errors.append(f"ZIP 압축 해제 실패 ({exc})")
                    continue
            else:
                payloads.append((link.rsplit("/", 1)[-1], data))
            for _, blob in payloads:
                ref = _try_parse_ref_bytes(blob)
                if ref is None:
                    continue
                out = cdir / f"{code}.txt"
                try:
                    out.write_bytes(blob)
                except Exception as exc:
                    return None, f"레퍼런스를 찾았지만 캐시에 저장하지 못했습니다: {exc}"
                return out, f"레퍼런스 다운로드 완료: {out.name} ({len(ref.patches_xyz_d50)}개 패치)"

    err_detail = f" [상세: {'; '.join(dict.fromkeys(net_errors[:3]))}]" if net_errors else ""
    if pages_fetched == 0 and net_errors:
        return None, (
            f"레퍼런스 서버에 연결하지 못했습니다.{err_detail} "
            "'다운로드 페이지 열기'로 직접 받은 뒤 '레퍼런스 파일 (.txt/.it8) 열기'로 지정해 주세요."
        )
    return None, (
        f"'{code}' 레퍼런스 파일을 자동으로 찾지 못했습니다.{err_detail} "
        "'다운로드 페이지 열기'에서 해당 배치 파일을 받아 '레퍼런스 파일 (.txt/.it8) 열기'로 지정해 주세요."
    )


# ---------------------------------------------------------------------------
# ICC v2 serialization & parsing
# ---------------------------------------------------------------------------
def _s15f16(v: float) -> bytes:
    fv = float(v)
    if not math.isfinite(fv):
        fv = 0.0
    iv = max(-2147483648, min(2147483647, int(round(fv * 65536.0))))
    return struct.pack(">i", iv)


def _xyz_tag(xyz: Sequence[float]) -> bytes:
    return b"XYZ " + b"\x00" * 4 + b"".join(_s15f16(v) for v in xyz)


def _desc_tag(text: str) -> bytes:
    a = text.encode("ascii", errors="replace") + b"\x00"
    return b"desc" + b"\x00" * 4 + struct.pack(">I", len(a)) + a + struct.pack(">II", 0, 0) + struct.pack(">HB", 0, 0) + b"\x00" * 67


def _text_tag(text: str) -> bytes:
    return b"text" + b"\x00" * 4 + text.encode("ascii", errors="replace") + b"\x00"


def _curv_tag(curve: Union[float, np.ndarray, Sequence[float]]) -> bytes:
    if isinstance(curve, (int, float)):
        g = int(round(float(curve) * 256.0))
        return b"curv" + b"\x00" * 4 + struct.pack(">IH", 1, max(0, min(0xFFFF, g)))
    arr = np.asarray(curve, dtype=np.float64).reshape(-1)
    if arr.size < 2:
        return b"curv" + b"\x00" * 4 + struct.pack(">I", 0)
    u16 = np.clip(np.rint(np.clip(arr, 0.0, 1.0) * 65535.0), 0, 65535).astype(">u2")
    return b"curv" + b"\x00" * 4 + struct.pack(">I", int(arr.size)) + u16.tobytes()


CLUT_GRID_SIZE: int = 17
CLUT_IN_TABLE_LEN: int = 256
CLUT_PERCEPTUAL_GAMMA: float = 2.2


def _serialize_icc_v2_profile(
    tags: Sequence[tuple[bytes, bytes]],
    device_class: bytes = b"scnr",
    pcs: bytes = b"XYZ ",
) -> bytes:
    """Serialize a standard big-endian, 4-byte-aligned ICC v2.4 profile."""
    n = len(tags)
    offset = 128 + 4 + 12 * n
    table = bytearray(struct.pack(">I", n))
    blob = bytearray()
    for sig, data in tags:
        pad = (-offset) % 4
        blob += b"\x00" * pad
        offset += pad
        table += sig + struct.pack(">II", offset, len(data))
        blob += data
        offset += len(data)
    total_pad = (-offset) % 4
    blob += b"\x00" * total_pad
    size = 128 + len(table) + len(blob)
    t = time.gmtime()
    header = bytearray(128)
    struct.pack_into(">I", header, 0, size)
    header[4:8] = b"\x00\x00\x00\x00"
    struct.pack_into(">I", header, 8, 0x02400000)
    header[12:16] = device_class
    header[16:20] = b"RGB "
    header[20:24] = pcs
    struct.pack_into(">6H", header, 24, t.tm_year, t.tm_mon, t.tm_mday, t.tm_hour, t.tm_min, t.tm_sec)
    header[36:40] = b"acsp"
    struct.pack_into(">I", header, 64, 0)
    header[68:80] = b"".join(_s15f16(v) for v in D50_XYZ)
    return bytes(header) + bytes(table) + bytes(blob)


def build_icc_v2_matrix_shaper(
    matrix_rgb_to_xyz_d50: np.ndarray,
    trc_curves: Sequence[Union[float, np.ndarray]],
    description: str = "Coolscan IT8",
    copyright_text: str = "Generated by Scan Studio for Coolscan",
    device_class: bytes = b"scnr",
    white_xyz: Sequence[float] = D50_XYZ,
) -> bytes:
    """Serialize a standard ICC v2.4 RGB Matrix+Shaper profile (big-endian, 4-byte aligned tags)."""
    M = np.asarray(matrix_rgb_to_xyz_d50, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(M)):
        raise ValueError("ICC 3x3 매트릭스에 유효하지 않은 수치(NaN/Inf)가 포함되어 있습니다.")
    if len(trc_curves) != 3:
        raise ValueError("trc_curves는 R/G/B 3개 곡선이어야 합니다.")
    tags: list[tuple[bytes, bytes]] = [
        (b"desc", _desc_tag(description)),
        (b"cprt", _text_tag(copyright_text)),
        (b"wtpt", _xyz_tag(white_xyz)),
        (b"rXYZ", _xyz_tag(M[:, 0])),
        (b"gXYZ", _xyz_tag(M[:, 1])),
        (b"bXYZ", _xyz_tag(M[:, 2])),
        (b"rTRC", _curv_tag(trc_curves[0])),
        (b"gTRC", _curv_tag(trc_curves[1])),
        (b"bTRC", _curv_tag(trc_curves[2])),
    ]
    return _serialize_icc_v2_profile(tags, device_class=device_class, pcs=b"XYZ ")


def _build_mft2_tag(
    in_tables_u16: Sequence[np.ndarray],
    grid_size: int,
    clut_u16: np.ndarray,
    out_tables_u16: Sequence[np.ndarray],
) -> bytes:
    """Build an ICC v2 `mft2` (lut16Type) `A2B0` tag encoding a 3x3-channel 3D cLUT (RGB -> D50 XYZ)."""
    in_ent = int(len(in_tables_u16[0]))
    out_ent = int(len(out_tables_u16[0]))
    out = bytearray()
    out += b"mft2"
    out += b"\x00\x00\x00\x00"
    out += bytes([3, 3, int(grid_size), 0])
    # 3x3 identity matrix (s15Fixed16Number)
    for row in range(3):
        for col in range(3):
            out += _s15f16(1.0 if row == col else 0.0)
    out += struct.pack(">HH", in_ent, out_ent)
    for tbl in in_tables_u16:
        out += np.asarray(tbl, dtype=">u2").reshape(-1).tobytes()
    out += np.asarray(clut_u16, dtype=">u2").reshape(-1).tobytes()
    for tbl in out_tables_u16:
        out += np.asarray(tbl, dtype=">u2").reshape(-1).tobytes()
    return bytes(out)


def build_icc_v2_clut_and_matrix(
    matrix_rgb_to_xyz_d50: np.ndarray,
    trc_curves: Sequence[Union[float, np.ndarray]],
    a2b0_tag: bytes,
    description: str = "Coolscan IT8",
    copyright_text: str = "Generated by Scan Studio for Coolscan",
    device_class: bytes = b"scnr",
    white_xyz: Sequence[float] = D50_XYZ,
) -> bytes:
    """Serialize a dual-mode ICC v2.4 profile containing BOTH `A2B0` (`mft2`) 3D cLUT and Matrix+Shaper tags."""
    M = np.asarray(matrix_rgb_to_xyz_d50, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(M)):
        raise ValueError("ICC 3x3 매트릭스에 유효하지 않은 수치(NaN/Inf)가 포함되어 있습니다.")
    if len(trc_curves) != 3:
        raise ValueError("trc_curves는 R/G/B 3개 곡선이어야 합니다.")
    tags: list[tuple[bytes, bytes]] = [
        (b"desc", _desc_tag(description)),
        (b"cprt", _text_tag(copyright_text)),
        (b"wtpt", _xyz_tag(white_xyz)),
        (b"rXYZ", _xyz_tag(M[:, 0])),
        (b"gXYZ", _xyz_tag(M[:, 1])),
        (b"bXYZ", _xyz_tag(M[:, 2])),
        (b"rTRC", _curv_tag(trc_curves[0])),
        (b"gTRC", _curv_tag(trc_curves[1])),
        (b"bTRC", _curv_tag(trc_curves[2])),
        (b"A2B0", bytes(a2b0_tag)),
    ]
    return _serialize_icc_v2_profile(tags, device_class=device_class, pcs=b"XYZ ")


def _bradford_adapt_matrix(src_white: Sequence[float], dst_white: Sequence[float]) -> np.ndarray:
    """Bradford chromatic adaptation matrix mapping ``src_white`` XYZ to ``dst_white`` XYZ."""
    src = _BRADFORD @ np.asarray(src_white, dtype=np.float64).reshape(3)
    dst = _BRADFORD @ np.asarray(dst_white, dtype=np.float64).reshape(3)
    ratio = np.where(np.abs(src) > 1e-9, dst / np.where(np.abs(src) > 1e-9, src, 1.0), 1.0)
    return np.linalg.inv(_BRADFORD) @ np.diag(ratio) @ _BRADFORD


def _solve_spd_cholesky(kmat: np.ndarray, rhs: np.ndarray) -> Optional[np.ndarray]:
    """Solve symmetric positive-definite linear system ``K @ W = rhs`` via Cholesky ``L @ L.T``."""
    try:
        L = np.linalg.cholesky(np.asarray(kmat, dtype=np.float64))
        y = np.linalg.solve(L, np.asarray(rhs, dtype=np.float64))
        return np.linalg.solve(L.T, y)
    except np.linalg.LinAlgError:
        return None


@dataclass
class _ParsedClut3D:
    grid_size: int
    in_tables: tuple[np.ndarray, np.ndarray, np.ndarray]   # float32 [0, 1]
    clut: np.ndarray                                       # shape (G, G, G, 3), float32 [0, 1]
    out_tables: tuple[np.ndarray, np.ndarray, np.ndarray]  # float32 [0, 1]
    pcs_kind: str                                          # "xyz" | "lab_v2" | "lab_v4"
    wtpt_adapt: np.ndarray                                 # shape (3, 3), float64

    @staticmethod
    def _sample_1d(tbl: np.ndarray, x: np.ndarray) -> np.ndarray:
        n = int(tbl.size)
        if n <= 1:
            return np.full_like(x, float(tbl[0]) if n == 1 else 0.0, dtype=np.float32)
        pos = np.clip(x, np.float32(0.0), np.float32(1.0)) * np.float32(n - 1)
        lo = np.minimum(pos.astype(np.int32), n - 2)
        f = pos - lo.astype(np.float32)
        v0 = tbl[lo]
        return v0 + f * (tbl[lo + 1] - v0)

    def eval_clut_tetrahedral(self, r: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
        """6-simplex Sakamoto tetrahedral 3D interpolation (exact along neutral diagonal R=G=B)."""
        n = self.grid_size
        max_idx = np.float32(n - 1)
        sx = np.clip(r, np.float32(0.0), np.float32(1.0)) * max_idx
        sy = np.clip(g, np.float32(0.0), np.float32(1.0)) * max_idx
        sz = np.clip(b, np.float32(0.0), np.float32(1.0)) * max_idx

        x0 = np.minimum(sx.astype(np.int32), n - 2)
        y0 = np.minimum(sy.astype(np.int32), n - 2)
        z0 = np.minimum(sz.astype(np.int32), n - 2)
        x1 = x0 + 1
        y1 = y0 + 1
        z1 = z0 + 1

        fx = sx - x0.astype(np.float32)
        fy = sy - y0.astype(np.float32)
        fz = sz - z0.astype(np.float32)

        clut = self.clut
        v000 = clut[x0, y0, z0]
        v111 = clut[x1, y1, z1]

        out = np.empty(r.shape + (3,), dtype=np.float32)

        # 6 disjoint tetrahedra partitioning the unit cube
        c1 = (fx >= fy) & (fy >= fz)
        c2 = (fx >= fy) & (~c1) & (fx >= fz)
        c3 = (fx >= fy) & (~c1) & (~c2)
        c4 = (~(fx >= fy)) & (fx >= fz)
        c5 = (~(fx >= fy)) & (~c4) & (fy >= fz)
        c6 = (~(fx >= fy)) & (~c4) & (~c5)

        def _interp(mask: np.ndarray, ax: np.ndarray, ay: np.ndarray, az: np.ndarray,
                    bx: np.ndarray, by: np.ndarray, bz: np.ndarray,
                    fa: np.ndarray, fb: np.ndarray, fc: np.ndarray) -> None:
            if not np.any(mask):
                return
            v0 = v000[mask]
            va = clut[ax[mask], ay[mask], az[mask]]
            vb = clut[bx[mask], by[mask], bz[mask]]
            v1 = v111[mask]
            out[mask] = (
                v0
                + fa[mask, None] * (va - v0)
                + fb[mask, None] * (vb - va)
                + fc[mask, None] * (v1 - vb)
            )

        _interp(c1, x1, y0, z0, x1, y1, z0, fx, fy, fz)
        _interp(c2, x1, y0, z0, x1, y0, z1, fx, fz, fy)
        _interp(c3, x0, y0, z1, x1, y0, z1, fz, fx, fy)
        _interp(c4, x0, y1, z0, x1, y1, z0, fy, fx, fz)
        _interp(c5, x0, y1, z0, x0, y1, z1, fy, fz, fx)
        _interp(c6, x0, y0, z1, x0, y1, z1, fz, fy, fx)
        return out

    def eval_rgb_to_xyz_d50(self, rgb_flat: np.ndarray) -> np.ndarray:
        """Evaluate ``(N, 3)`` device RGB in ``[0, 1]`` -> ``(N, 3)`` D50-adapted PCS XYZ (float64)."""
        x = np.asarray(rgb_flat, dtype=np.float32)
        ir = self._sample_1d(self.in_tables[0], x[:, 0])
        ig = self._sample_1d(self.in_tables[1], x[:, 1])
        ib = self._sample_1d(self.in_tables[2], x[:, 2])
        raw = self.eval_clut_tetrahedral(ir, ig, ib)
        o0 = self._sample_1d(self.out_tables[0], raw[:, 0]).astype(np.float64)
        o1 = self._sample_1d(self.out_tables[1], raw[:, 1]).astype(np.float64)
        o2 = self._sample_1d(self.out_tables[2], raw[:, 2]).astype(np.float64)

        if self.pcs_kind == "xyz":
            scale = 65535.0 / 32768.0
            xyz = np.stack([o0 * scale, o1 * scale, o2 * scale], axis=-1)
        elif self.pcs_kind == "lab_v2":
            l_star = np.clip((o0 * 65535.0 / 65280.0) * 100.0, 0.0, 100.0)
            a_star = (o1 * 65535.0 / 256.0) - 128.0
            b_star = (o2 * 65535.0 / 256.0) - 128.0
            xyz = lab_to_xyz(np.stack([l_star, a_star, b_star], axis=-1))
        else:
            l_star = np.clip(o0 * 100.0, 0.0, 100.0)
            a_star = o1 * 255.0 - 128.0
            b_star = o2 * 255.0 - 128.0
            xyz = lab_to_xyz(np.stack([l_star, a_star, b_star], axis=-1))

        if not np.allclose(self.wtpt_adapt, np.eye(3, dtype=np.float64), atol=1e-9):
            xyz = xyz @ self.wtpt_adapt.T
        return xyz


def _build_it8_3d_clut_mft2(
    trcs: Sequence[np.ndarray],
    matrix: np.ndarray,
    patch_lin: np.ndarray,
    patch_ref_xyz: np.ndarray,
) -> tuple[bytes, _ParsedClut3D]:
    """Fit Cholesky-regularized 3D Gaussian RBF residuals in perceptual space and bake 17x17x17 `mft2` `A2B0`."""
    inv_gamma = 1.0 / CLUT_PERCEPTUAL_GAMMA
    M = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    lin_arr = np.clip(np.asarray(patch_lin, dtype=np.float64).reshape(-1, 3), 0.0, 1.0)
    ref_arr = np.asarray(patch_ref_xyz, dtype=np.float64).reshape(-1, 3)

    u_patches = np.power(lin_arr, inv_gamma)
    base_patches = lin_arr @ M.T
    res_patches = ref_arr - base_patches

    # Anchor black (0,0,0) -> 0 residual and white (1,1,1) -> exact D50 white
    white_base = M @ np.ones(3, dtype=np.float64)
    centers = np.vstack([u_patches, np.zeros((1, 3), dtype=np.float64), np.ones((1, 3), dtype=np.float64)])
    residuals = np.vstack(
        [
            res_patches,
            np.zeros((1, 3), dtype=np.float64),
            (np.asarray(D50_XYZ, dtype=np.float64) - white_base).reshape(1, 3),
        ]
    )

    n = int(centers.shape[0])
    sigma = 0.22
    inv_2sig2 = 1.0 / (2.0 * sigma * sigma)
    lam = 0.025

    diff = centers[:, None, :] - centers[None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    kmat = np.exp(-dist2 * inv_2sig2)
    kmat[np.arange(n), np.arange(n)] = 1.0 + lam

    weights = _solve_spd_cholesky(kmat, residuals)
    if weights is None:
        weights = np.zeros((n, 3), dtype=np.float64)

    # Build 256-entry perceptual input 1D tables: u_c = TRC_c(d)^(1/2.2)
    x_grid = np.linspace(0.0, 1.0, CLUT_IN_TABLE_LEN, dtype=np.float64)
    in_tables_u16: list[np.ndarray] = []
    in_tables_f32: list[np.ndarray] = []
    for c in range(3):
        lin_v = np.clip(_apply_trc_table(x_grid, np.asarray(trcs[c], dtype=np.float64)), 0.0, 1.0)
        u_c = np.clip(np.power(lin_v, inv_gamma), 0.0, 1.0)
        q = np.clip(np.rint(u_c * 65535.0), 0.0, 65535.0).astype(np.uint16)
        in_tables_u16.append(q)
        in_tables_f32.append(q.astype(np.float32) / np.float32(65535.0))

    # Bake 17x17x17 3D cLUT nodes (ICC u1Fixed15Number for XYZ PCS: value * 32768.0)
    g = CLUT_GRID_SIZE
    u_axis = np.linspace(0.0, 1.0, g, dtype=np.float64)
    ur, ug, ub = np.meshgrid(u_axis, u_axis, u_axis, indexing="ij")
    u_nodes = np.stack([ur.ravel(), ug.ravel(), ub.ravel()], axis=-1)  # (G^3, 3)
    lin_nodes = np.power(u_nodes, CLUT_PERCEPTUAL_GAMMA)
    base_nodes = lin_nodes @ M.T
    rad = np.linalg.norm(u_nodes, axis=-1)
    shadow_taper = np.clip(rad / 0.05, 0.0, 1.0)[:, None]

    # Evaluate RBF residual at all 4913 nodes
    node_diff = u_nodes[:, None, :] - centers[None, :, :]
    phi = np.exp(-np.sum(node_diff * node_diff, axis=-1) * inv_2sig2)  # (G^3, N)
    delta = phi @ weights  # (G^3, 3)

    max_xyz = 65535.0 / 32768.0
    xyz_nodes = np.clip(base_nodes + shadow_taper * delta, 0.0, max_xyz)
    clut_u16 = np.clip(np.rint(xyz_nodes * 32768.0), 0.0, 65535.0).astype(np.uint16)
    clut_f32 = (clut_u16.astype(np.float32) / np.float32(65535.0)).reshape(g, g, g, 3)

    out_tables_u16 = [np.array([0, 65535], dtype=np.uint16) for _ in range(3)]
    out_tables_f32 = (
        np.array([0.0, 1.0], dtype=np.float32),
        np.array([0.0, 1.0], dtype=np.float32),
        np.array([0.0, 1.0], dtype=np.float32),
    )
    tag_bytes = _build_mft2_tag(in_tables_u16, g, clut_u16, out_tables_u16)
    parsed = _ParsedClut3D(
        grid_size=g,
        in_tables=(in_tables_f32[0], in_tables_f32[1], in_tables_f32[2]),
        clut=clut_f32,
        out_tables=out_tables_f32,
        pcs_kind="xyz",
        wtpt_adapt=np.eye(3, dtype=np.float64),
    )
    return tag_bytes, parsed


def _xy_to_xyz(x: float, y: float) -> np.ndarray:
    return np.array([x / y, 1.0, (1.0 - x - y) / y], dtype=np.float64)


def _primaries_matrix_d50(primaries: Sequence[tuple[float, float]]) -> np.ndarray:
    P = np.stack([_xy_to_xyz(*xy) for xy in primaries], axis=1)
    S = np.linalg.solve(P, np.asarray(_D65_XYZ, dtype=np.float64))
    M_d65 = P * S[None, :]
    src = _BRADFORD @ np.asarray(_D65_XYZ)
    dst = _BRADFORD @ np.asarray(D50_XYZ)
    adapt = np.linalg.inv(_BRADFORD) @ np.diag(dst / src) @ _BRADFORD
    return adapt @ M_d65


def _srgb_decode(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _encode_output(lin: np.ndarray, trc: Union[str, float]) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    if trc == "srgb":
        return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055).astype(np.float32)
    return np.power(lin, 1.0 / float(trc)).astype(np.float32)


_BUILTIN_ICC_CACHE: dict[str, bytes] = {}


def _canonical_space(space_name: str) -> str:
    key = str(space_name or "sRGB").strip().lower().replace(" ", "").replace("-", "").replace("_", "")
    for name in OUTPUT_COLOR_SPACES:
        if name.lower().replace(" ", "") == key:
            return name
    if key in ("adobergb1998", "argb"):
        return "AdobeRGB"
    if key in ("p3", "displayp3", "dcip3d65"):
        return "Display P3"
    return "sRGB"


def build_builtin_output_icc(space_name: str = "sRGB") -> bytes:
    """ICC v2 display profile for sRGB / AdobeRGB / Display P3 (D50-adapted Bradford primaries)."""
    name = _canonical_space(space_name)
    if name in _BUILTIN_ICC_CACHE:
        return _BUILTIN_ICC_CACHE[name]
    d = _OUTPUT_SPACE_DEFS[name]
    M = _primaries_matrix_d50(d["primaries"])
    if d["trc"] == "srgb":
        curve: Union[float, np.ndarray] = _srgb_decode(np.linspace(0.0, 1.0, 1024))
    else:
        curve = float(d["trc"])
    icc = build_icc_v2_matrix_shaper(M, [curve, curve, curve], description=d["desc"], device_class=b"mntr")
    _BUILTIN_ICC_CACHE[name] = icc
    return icc


def _load_icc_bytes(src: Union[bytes, bytearray, str, Path]) -> bytes:
    if isinstance(src, (bytes, bytearray)):
        return bytes(src)
    return _cached_file_bytes(str(src))


_FILE_CACHE: dict[str, tuple[float, int, bytes]] = {}
_CACHE_LOCK = threading.Lock()


def _cached_file_bytes(path: str) -> bytes:
    ap = os.path.abspath(path)
    st = os.stat(ap)
    with _CACHE_LOCK:
        hit = _FILE_CACHE.get(ap)
        if hit and hit[0] == st.st_mtime and hit[1] == st.st_size:
            return hit[2]
    with open(ap, "rb") as f:
        data = f.read()
    with _CACHE_LOCK:
        _FILE_CACHE[ap] = (st.st_mtime, st.st_size, data)
    return data


def _icc_tags(icc: bytes) -> dict[bytes, bytes]:
    if len(icc) < 132 or icc[36:40] != b"acsp":
        raise ValueError("ICC 헤더('acsp')가 올바르지 않습니다.")
    n = struct.unpack_from(">I", icc, 128)[0]
    tags: dict[bytes, bytes] = {}
    for k in range(min(n, 200)):
        sig, off, size = struct.unpack_from(">4sII", icc, 132 + 12 * k)
        if off + size <= len(icc):
            tags[sig] = icc[off:off + size]
    return tags


def _parse_curve(data: bytes) -> Callable[[np.ndarray], np.ndarray]:
    typ = data[:4]
    if typ == b"curv":
        cnt = struct.unpack_from(">I", data, 8)[0]
        if cnt == 0:
            return lambda x: x
        if cnt == 1:
            g = struct.unpack_from(">H", data, 12)[0] / 256.0
            return lambda x, g=g: np.power(np.clip(x, 0.0, 1.0), g)
        table = np.frombuffer(data, dtype=">u2", count=cnt, offset=12).astype(np.float64) / 65535.0
        grid = np.linspace(0.0, 1.0, cnt)
        return lambda x, t=table, gr=grid: np.interp(x, gr, t)
    if typ == b"para":
        ftype = struct.unpack_from(">H", data, 8)[0]
        nparams = {0: 1, 1: 3, 2: 4, 3: 5, 4: 7}.get(ftype, 1)
        p = [struct.unpack_from(">i", data, 12 + 4 * i)[0] / 65536.0 for i in range(nparams)]
        g = p[0]
        if ftype == 0:
            return lambda x: np.power(np.clip(x, 0.0, 1.0), g)
        if ftype == 1:
            a, b = p[1], p[2]
            return lambda x: np.where(x >= -b / a, np.power(np.clip(a * x + b, 0.0, None), g), 0.0)
        if ftype == 2:
            a, b, c = p[1], p[2], p[3]
            return lambda x: np.where(x >= -b / a, np.power(np.clip(a * x + b, 0.0, None), g) + c, c)
        if ftype == 3:
            a, b, c, d = p[1], p[2], p[3], p[4]
            return lambda x: np.where(x >= d, np.power(np.clip(a * x + b, 0.0, None), g), c * x)
        a, b, c, d, e, f = p[1], p[2], p[3], p[4], p[5], p[6]
        return lambda x: np.where(x >= d, np.power(np.clip(a * x + b, 0.0, None), g) + e, c * x + f)
    raise ValueError("지원하지 않는 TRC 타입입니다.")


def _read_xyz_tag(tags: dict[bytes, bytes], sig: bytes) -> Optional[np.ndarray]:
    d = tags.get(sig)
    if d is None or len(d) < 20:
        return None
    return np.array([struct.unpack_from(">i", d, 8 + 4 * i)[0] / 65536.0 for i in range(3)], dtype=np.float64)


def _parse_a2b_clut(icc: bytes, tags: Optional[dict[bytes, bytes]] = None) -> Optional[_ParsedClut3D]:
    """Parse ICC v2 `A2B0`/`A2B1`/`A2B2` (`mft2` 16-bit or `mft1` 8-bit) 3D cLUT with Bradford `wtpt -> D50`."""
    try:
        if len(icc) < 132 or icc[16:20] != b"RGB ":
            return None
        pcs_sig = icc[20:24]
        if pcs_sig == b"XYZ ":
            pcs_kind = "xyz"
        elif pcs_sig == b"Lab ":
            pcs_kind = "lab_v4" if icc[8] >= 4 else "lab_v2"
        else:
            return None
        tmap = tags if tags is not None else _icc_tags(icc)
        data = tmap.get(b"A2B0") or tmap.get(b"A2B1") or tmap.get(b"A2B2")
        if data is None or len(data) < 52:
            return None
        tag_type = data[:4]
        in_ch, out_ch, grid_size = int(data[8]), int(data[9]), int(data[10])
        if in_ch != 3 or out_ch != 3 or not (2 <= grid_size <= 65):
            return None

        clut_elems = (grid_size ** 3) * 3
        if tag_type == b"mft2":
            in_ent, out_ent = struct.unpack_from(">HH", data, 48)
            if in_ent < 2 or out_ent < 2 or in_ent > 4096 or out_ent > 4096:
                return None
            need = 52 + (3 * in_ent + clut_elems + 3 * out_ent) * 2
            if len(data) < need:
                return None
            pos = 52
            in_t = []
            for _ in range(3):
                arr = np.frombuffer(data, dtype=">u2", count=in_ent, offset=pos).astype(np.float32) / np.float32(65535.0)
                in_t.append(arr)
                pos += in_ent * 2
            clut = (
                np.frombuffer(data, dtype=">u2", count=clut_elems, offset=pos).astype(np.float32) / np.float32(65535.0)
            ).reshape(grid_size, grid_size, grid_size, 3)
            pos += clut_elems * 2
            out_t = []
            for _ in range(3):
                arr = np.frombuffer(data, dtype=">u2", count=out_ent, offset=pos).astype(np.float32) / np.float32(65535.0)
                out_t.append(arr)
                pos += out_ent * 2
        elif tag_type == b"mft1":
            in_ent, out_ent = 256, 256
            need = 48 + 3 * in_ent + clut_elems + 3 * out_ent
            if len(data) < need:
                return None
            pos = 48
            in_t = []
            for _ in range(3):
                arr = np.frombuffer(data, dtype=np.uint8, count=in_ent, offset=pos).astype(np.float32) / np.float32(255.0)
                in_t.append(arr)
                pos += in_ent
            clut = (
                np.frombuffer(data, dtype=np.uint8, count=clut_elems, offset=pos).astype(np.float32) / np.float32(255.0)
            ).reshape(grid_size, grid_size, grid_size, 3)
            pos += clut_elems
            out_t = []
            for _ in range(3):
                arr = np.frombuffer(data, dtype=np.uint8, count=out_ent, offset=pos).astype(np.float32) / np.float32(255.0)
                out_t.append(arr)
                pos += out_ent
        else:
            return None

        wtpt_adapt = np.eye(3, dtype=np.float64)
        if pcs_kind == "xyz":
            wtpt = _read_xyz_tag(tmap, b"wtpt")
            if wtpt is not None and np.all(np.isfinite(wtpt)) and np.all(wtpt > 0.05):
                if float(np.max(np.abs(wtpt - np.asarray(D50_XYZ, dtype=np.float64)))) > 0.015:
                    wtpt_adapt = _bradford_adapt_matrix(wtpt, D50_XYZ)

        return _ParsedClut3D(
            grid_size=grid_size,
            in_tables=(in_t[0], in_t[1], in_t[2]),
            clut=clut,
            out_tables=(out_t[0], out_t[1], out_t[2]),
            pcs_kind=pcs_kind,
            wtpt_adapt=wtpt_adapt,
        )
    except Exception:
        return None


def _parse_matrix_shaper_from_tags(
    icc: bytes,
    tags: dict[bytes, bytes],
) -> Optional[tuple[np.ndarray, list[Callable[[np.ndarray], np.ndarray]]]]:
    try:
        if len(icc) < 132 or icc[16:20] != b"RGB " or icc[20:24] != b"XYZ ":
            return None
        need = (b"rXYZ", b"gXYZ", b"bXYZ", b"rTRC", b"gTRC", b"bTRC")
        if not all(t in tags for t in need):
            return None
        cols = []
        for t in (b"rXYZ", b"gXYZ", b"bXYZ"):
            v = _read_xyz_tag(tags, t)
            if v is None:
                return None
            cols.append(v)
        M = np.stack(cols, axis=1).astype(np.float64)
        trcs = [_parse_curve(tags[t]) for t in (b"rTRC", b"gTRC", b"bTRC")]
        return M, trcs
    except Exception:
        return None


def _parse_matrix_shaper(icc: bytes) -> Optional[tuple[np.ndarray, list[Callable[[np.ndarray], np.ndarray]]]]:
    """Return (M_rgb->XYZ_D50, [trc_r, trc_g, trc_b]) for pure RGB Matrix+Shaper profiles, else None."""
    try:
        tags = _icc_tags(icc)
        if any(t in tags for t in (b"A2B0", b"A2B1", b"A2B2")):
            return None
        return _parse_matrix_shaper_from_tags(icc, tags)
    except Exception:
        return None


def validate_icc_profile(icc_bytes_or_path: Union[bytes, str, Path]) -> tuple[bool, str]:
    """Validate an RGB ICC profile (header + tags + PIL.ImageCms load). Returns (ok, Korean message)."""
    try:
        icc = _load_icc_bytes(icc_bytes_or_path)
    except Exception as exc:
        return False, f"ICC 파일을 읽을 수 없습니다: {exc}"
    try:
        if len(icc) < 132 or icc[36:40] != b"acsp":
            return False, "ICC 프로파일 헤더('acsp')가 올바르지 않습니다."
        declared = struct.unpack_from(">I", icc, 0)[0]
        if declared > len(icc) + 4:
            return False, "ICC 프로파일 크기 필드가 실제 파일보다 큽니다 (손상된 파일)."
        if icc[16:20] != b"RGB ":
            return False, f"RGB 프로파일이 아닙니다 (색공간: {icc[16:20].decode('latin-1').strip()})."
        tags = _icc_tags(icc)
        has_clut = any(t in tags for t in (b"A2B0", b"A2B1", b"A2B2"))
        has_matrix = _parse_matrix_shaper_from_tags(icc, tags) is not None
        from PIL import ImageCms

        prof = ImageCms.getOpenProfile(io.BytesIO(icc))
        try:
            desc = ImageCms.getProfileDescription(prof).strip()
        except Exception:
            desc = ""
        if has_clut and has_matrix:
            kind = "3D cLUT + Matrix+Shaper"
        elif has_clut:
            kind = "3D cLUT"
        else:
            kind = "Matrix+Shaper"
        ver = f"{icc[8]}.{icc[9] >> 4}"
        return True, f"유효한 ICC v{ver} 프로파일 ({kind}{', ' + desc if desc else ''})"
    except Exception as exc:
        return False, f"ICC 프로파일 검증 실패: {exc}"


def soft_gamut_clip_rgb(rgb_f32: np.ndarray) -> np.ndarray:
    """Luminance-preserving soft gamut boundary clip for linear output RGB.

    Leaves all in-gamut (min >= 0) pixels untouched; when an out-of-gamut primary goes
    negative (e.g. deep E-6 blue sky in sRGB), desaturates along the constant-luminance
    line toward neutral gray instead of hard-clipping the negative channel to zero.
    """
    arr = np.asarray(rgb_f32, dtype=np.float32)
    if arr.size == 0:
        return arr
    min_c = np.min(arr, axis=-1)
    neg_mask = min_c < np.float32(0.0)
    if not np.any(neg_mask):
        return np.clip(arr, np.float32(0.0), np.float32(1.0))

    out = arr.copy()
    neg_px = out[neg_mask]
    mc = min_c[neg_mask]
    luma = np.maximum(
        np.float32(0.0),
        np.float32(0.2126) * neg_px[:, 0]
        + np.float32(0.7152) * neg_px[:, 1]
        + np.float32(0.0722) * neg_px[:, 2],
    )
    pos_luma = luma > np.float32(1e-6)
    if np.any(pos_luma):
        lm = luma[pos_luma, None]
        t = np.clip(luma[pos_luma] / (luma[pos_luma] - mc[pos_luma]), np.float32(0.0), np.float32(1.0))[:, None]
        neg_px[pos_luma] = lm + t * (neg_px[pos_luma] - lm)
    if np.any(~pos_luma):
        neg_px[~pos_luma] = np.maximum(neg_px[~pos_luma], np.float32(0.0))
    out[neg_mask] = neg_px
    return np.clip(out, np.float32(0.0), np.float32(1.0))


def _compute_bpc_scale_offset(xyz_bp: np.ndarray) -> tuple[float, np.ndarray]:
    """Adobe-style Black Point Compensation (BPC) scale and D50-aligned XYZ offset."""
    y_bp = float(xyz_bp[1])
    if 1e-5 < y_bp < 0.15:
        scale = 1.0 / (1.0 - y_bp)
        offset = -y_bp * scale * np.asarray(D50_XYZ, dtype=np.float64)
        return scale, offset
    return 1.0, np.zeros(3, dtype=np.float64)


# ---------------------------------------------------------------------------
# float32 ICC transform (3D cLUT tetrahedral, Matrix+Shaper, BPC, soft gamut clip)
# ---------------------------------------------------------------------------
_LUT_CACHE: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]] = {}
_ICC_CLUT_CACHE: dict[str, Optional[_ParsedClut3D]] = {}
_LUT_GRID_N = 33


def _build_cms_lut(icc: bytes, space: str, intent: int) -> tuple[np.ndarray, np.ndarray]:
    key = (hashlib.sha1(icc).hexdigest(), space, int(intent))
    with _CACHE_LOCK:
        hit = _LUT_CACHE.get(key)
    if hit is not None:
        return hit
    from PIL import Image, ImageCms

    # Shadow-dense 8-bit node codes on LINEAR input (0..7 + 255*t^2.4): first interval spans 1/255 linear
    # instead of 1/32, so trilinear interpolation cannot distort deep shadows of CLUT profiles.
    nodes = np.unique(
        np.concatenate([np.arange(0, 8), np.rint(255.0 * np.linspace(0.0, 1.0, _LUT_GRID_N) ** 2.4)])
    ).astype(np.uint8)
    n_nodes = int(nodes.size)
    rr, gg, bb = np.meshgrid(nodes, nodes, nodes, indexing="ij")
    grid = np.stack([rr, gg, bb], axis=-1).reshape(1, -1, 3)
    src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
    dst = ImageCms.ImageCmsProfile(io.BytesIO(build_builtin_output_icc(space)))
    xf = ImageCms.buildTransform(src, dst, "RGB", "RGB", renderingIntent=int(intent))
    out = ImageCms.applyTransform(Image.fromarray(np.ascontiguousarray(grid), "RGB"), xf)
    lut = (np.asarray(out, dtype=np.float32).reshape(n_nodes, n_nodes, n_nodes, 3) / np.float32(255.0))
    node_pos = nodes.astype(np.float32) / np.float32(255.0)
    with _CACHE_LOCK:
        _LUT_CACHE[key] = (lut, node_pos)
    return lut, node_pos


def _trilinear(rgb: np.ndarray, lut: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    n = nodes.size
    out = np.empty(rgb.shape[:-1] + (3,), dtype=np.float32)
    flat_in = rgb.reshape(-1, 3)
    flat_out = out.reshape(-1, 3)
    chunk = 1 << 20
    for s in range(0, flat_in.shape[0], chunk):
        x = np.clip(flat_in[s:s + chunk], 0.0, 1.0)
        idx = np.empty(x.shape, dtype=np.int64)
        frac = np.empty(x.shape, dtype=np.float32)
        for c in range(3):
            i = np.clip(np.searchsorted(nodes, x[:, c], side="right") - 1, 0, n - 2)
            lo, hi = nodes[i], nodes[i + 1]
            idx[:, c] = i
            frac[:, c] = (x[:, c] - lo) / np.maximum(hi - lo, 1e-9)
        r0, g0, b0 = idx[:, 0], idx[:, 1], idx[:, 2]
        fr, fg, fb = frac[:, 0:1], frac[:, 1:2], frac[:, 2:3]
        c000 = lut[r0, g0, b0]
        c100 = lut[r0 + 1, g0, b0]
        c010 = lut[r0, g0 + 1, b0]
        c110 = lut[r0 + 1, g0 + 1, b0]
        c001 = lut[r0, g0, b0 + 1]
        c101 = lut[r0 + 1, g0, b0 + 1]
        c011 = lut[r0, g0 + 1, b0 + 1]
        c111 = lut[r0 + 1, g0 + 1, b0 + 1]
        c00 = c000 + (c100 - c000) * fr
        c10 = c010 + (c110 - c010) * fr
        c01 = c001 + (c101 - c001) * fr
        c11 = c011 + (c111 - c011) * fr
        c0 = c00 + (c10 - c00) * fg
        c1 = c01 + (c11 - c01) * fg
        flat_out[s:s + chunk] = c0 + (c1 - c0) * fb
    return out


def apply_icc_profile_f32(
    rgb_f32: np.ndarray,
    src_icc: Union[bytes, str, Path],
    output_space: str = "sRGB",
    intent: int = 1,
) -> np.ndarray:
    """Convert linear device RGB float32 [0,1] through ``src_icc`` to gamma-encoded ``output_space`` float32.

    Supports standard ICC v2 ``A2B0``/``A2B1``/``A2B2`` (``mft2`` 16-bit / ``mft1`` 8-bit, ``XYZ``/``Lab`` PCS)
    with 6-simplex tetrahedral 3D interpolation, Bradford ``wtpt -> D50`` chromatic adaptation,
    Adobe-style Black Point Compensation (BPC), and luminance-preserving soft gamut clipping,
    while maintaining full compatibility with pure Matrix+Shaper profiles.
    """
    icc = _load_icc_bytes(src_icc)
    space = _canonical_space(output_space)
    img = np.asarray(rgb_f32, dtype=np.float32)
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    img = img[..., :3]
    d = _OUTPUT_SPACE_DEFS[space]
    M_dst_inv = np.linalg.inv(_primaries_matrix_d50(d["primaries"]))

    key = hashlib.sha1(icc).hexdigest()
    with _CACHE_LOCK:
        has_cached = key in _ICC_CLUT_CACHE
        clut = _ICC_CLUT_CACHE.get(key)
    tags: Optional[dict[bytes, bytes]] = None
    if not has_cached:
        try:
            tags = _icc_tags(icc)
        except Exception:
            tags = None
        clut = _parse_a2b_clut(icc, tags) if tags is not None else None
        with _CACHE_LOCK:
            _ICC_CLUT_CACHE[key] = clut

    if clut is not None:
        xyz_bp = clut.eval_rgb_to_xyz_d50(np.zeros((1, 3), dtype=np.float32))[0]
        bpc_scale, bpc_off = _compute_bpc_scale_offset(xyz_bp)
        md_t = M_dst_inv.T.astype(np.float32)

        orig_shape = img.shape
        flat_in = np.ascontiguousarray(img, dtype=np.float32).reshape(-1, 3)
        flat_out = np.empty_like(flat_in)
        chunk = 1 << 19  # 524k pixels per chunk to cap peak memory on 4000 DPI scans
        for s in range(0, flat_in.shape[0], chunk):
            xyz = clut.eval_rgb_to_xyz_d50(flat_in[s : s + chunk])
            xyz_bpc = np.maximum(xyz * bpc_scale + bpc_off[None, :], 0.0).astype(np.float32)
            dst_lin = xyz_bpc @ md_t
            clipped = soft_gamut_clip_rgb(dst_lin)
            flat_out[s : s + chunk] = _encode_output(clipped, d["trc"])
        return flat_out.reshape(orig_shape)

    if tags is None:
        try:
            tags = _icc_tags(icc)
        except Exception:
            tags = None
    ms = _parse_matrix_shaper_from_tags(icc, tags) if tags is not None else _parse_matrix_shaper(icc)
    if ms is not None:
        M_src, trcs = ms
        bp_lin = np.array([float(trcs[c](np.array([0.0], dtype=np.float64))[0]) for c in range(3)], dtype=np.float64)
        xyz_bp = M_src @ bp_lin
        bpc_scale, bpc_off = _compute_bpc_scale_offset(xyz_bp)
        bpc_rgb_off = (M_dst_inv @ bpc_off).astype(np.float32)
        M_total = ((M_dst_inv @ M_src) * bpc_scale).astype(np.float32)

        x = np.clip(img, 0.0, 1.0)
        lin = np.empty(x.shape, dtype=np.float32)
        for c in range(3):
            lin[..., c] = trcs[c](x[..., c]).astype(np.float32)
        if cv2 is not None:
            dst_lin = cv2.transform(np.ascontiguousarray(lin), M_total)
        else:
            dst_lin = np.einsum("ij,...j->...i", M_total, lin).astype(np.float32)
        if float(np.max(np.abs(bpc_rgb_off))) > 1e-7:
            dst_lin = dst_lin + bpc_rgb_off.reshape((1,) * (dst_lin.ndim - 1) + (3,))
        clipped = soft_gamut_clip_rgb(dst_lin)
        return _encode_output(clipped, d["trc"])

    lut, nodes = _build_cms_lut(icc, space, intent)
    return _trilinear(np.ascontiguousarray(img), lut, nodes)


# ---------------------------------------------------------------------------
# Built-in Matrix+Shaper generator
# ---------------------------------------------------------------------------
def _pava(y: np.ndarray, w: Optional[np.ndarray] = None) -> np.ndarray:
    """Pool-adjacent-violators isotonic (non-decreasing) regression."""
    y = np.asarray(y, dtype=np.float64)
    w = np.ones_like(y) if w is None else np.asarray(w, dtype=np.float64)
    vals, wts, cnts = [], [], []
    for yi, wi in zip(y, w):
        vals.append(yi)
        wts.append(wi)
        cnts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            tw = wts[-2] + wts[-1]
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / tw
            c = cnts[-2] + cnts[-1]
            vals[-2:], wts[-2:], cnts[-2:] = [v], [tw], [c]
    return np.repeat(np.array(vals), cnts)


def _pchip(xk: np.ndarray, yk: np.ndarray, xq: np.ndarray) -> np.ndarray:
    """Monotone piecewise cubic Hermite interpolation (Fritsch-Carlson)."""
    xk = np.asarray(xk, dtype=np.float64)
    yk = np.asarray(yk, dtype=np.float64)
    n = xk.size
    if n < 3:
        return np.interp(xq, xk, yk)
    h = np.diff(xk)
    delta = np.diff(yk) / h
    d = np.zeros(n)
    for k in range(1, n - 1):
        if delta[k - 1] * delta[k] <= 0:
            d[k] = 0.0
        else:
            w1 = 2 * h[k] + h[k - 1]
            w2 = h[k] + 2 * h[k - 1]
            d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])

    def _end(h0: float, h1: float, d0: float, d1: float) -> float:
        dd = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if np.sign(dd) != np.sign(d0):
            return 0.0
        if np.sign(d0) != np.sign(d1) and abs(dd) > abs(3 * d0):
            return 3 * d0
        return dd

    d[0] = _end(h[0], h[1], delta[0], delta[1])
    d[-1] = _end(h[-1], h[-2], delta[-1], delta[-2])
    xq = np.clip(np.asarray(xq, dtype=np.float64), xk[0], xk[-1])
    i = np.clip(np.searchsorted(xk, xq, side="right") - 1, 0, n - 2)
    t = (xq - xk[i]) / h[i]
    h00 = (1 + 2 * t) * (1 - t) ** 2
    h10 = t * (1 - t) ** 2
    h01 = t * t * (3 - 2 * t)
    h11 = t * t * (t - 1)
    return h00 * yk[i] + h10 * h[i] * d[i] + h01 * yk[i + 1] + h11 * h[i] * d[i + 1]


def _fit_trc(device: np.ndarray, target_y: np.ndarray, n_out: int = 1024) -> np.ndarray:
    """Monotone 1D TRC (device -> linear) through (0,0), normalized so TRC(1) = 1."""
    x = np.clip(np.asarray(device, dtype=np.float64), 0.0, 1.0)
    y = np.clip(np.asarray(target_y, dtype=np.float64), 0.0, None)
    order = np.argsort(x)
    x, y = x[order], y[order]
    y = _pava(y)
    ux, inv = np.unique(np.round(x, 6), return_inverse=True)
    uy = np.array([y[inv == k].mean() for k in range(ux.size)])
    uy = _pava(uy)
    xs = np.concatenate([[0.0], ux[ux > 1e-6]])
    ys = np.concatenate([[0.0], uy[ux > 1e-6]])
    if xs[-1] < 1.0 - 1e-6:
        if xs.size >= 3:
            lo = max(0, xs.size - 4)
            slope = float(np.polyfit(xs[lo:], ys[lo:], 1)[0])
        else:
            slope = float(ys[-1] / max(xs[-1], 1e-6))
        slope = max(slope, 1e-6)
        xs = np.append(xs, 1.0)
        ys = np.append(ys, ys[-1] + slope * (1.0 - xs[-2]))
    ys = np.maximum.accumulate(np.maximum(ys, 0.0))
    grid = np.linspace(0.0, 1.0, n_out)
    curve = np.maximum.accumulate(np.clip(_pchip(xs, ys, grid), 0.0, None))
    top = float(curve[-1])
    if top <= 1e-9:
        return grid
    return np.clip(curve / top, 0.0, 1.0)


def _apply_trc_table(x: np.ndarray, table: np.ndarray) -> np.ndarray:
    return np.interp(np.clip(x, 0.0, 1.0), np.linspace(0.0, 1.0, table.size), table)


class BuiltinMatrixShaperGenerator(IccProfileGenerator):
    """Pure-Python Matrix+Shaper ICC v2 generator (PAVA + PCHIP TRCs, regularized 3x3 least squares)."""

    name = "builtin-matrix-shaper"

    def __init__(self, trc_points: int = 1024, white_weight: float = 3.0):
        self.trc_points = int(trc_points)
        self.white_weight = float(white_weight)

    def generate(
        self,
        patch_set: IT8PatchSet,
        ref: IT8ReferenceData,
        profile_name: str = "Coolscan IT8",
    ) -> CalibrationResult:
        ids = [pid for pid in patch_set.patches_rgb if pid in IT8_CORE_PATCH_IDS and pid in ref.patches_xyz_d50]
        gray_ids = [f"GS{g}" for g in range(IT8_GRAY_CELLS) if f"GS{g}" in patch_set.patches_rgb and f"GS{g}" in ref.patches_xyz_d50]
        if len(gray_ids) < 6 or len(ids) < 24:
            raise ValueError(
                f"매칭되는 패치가 부족합니다 (전체 {len(ids)}개, 그레이 {len(gray_ids)}개). 코너 위치와 레퍼런스 파일을 확인해 주세요."
            )
        dev = np.array([patch_set.patches_rgb[p] for p in ids], dtype=np.float64)
        xyz = np.array([ref.patches_xyz_d50[p] for p in ids], dtype=np.float64)
        ok = np.all(np.isfinite(dev), axis=1) & np.all(np.isfinite(xyz), axis=1)
        ids = [p for p, o in zip(ids, ok) if o]
        dev, xyz = dev[ok], xyz[ok]

        g_dev = np.array([patch_set.patches_rgb[p] for p in gray_ids], dtype=np.float64)
        g_y = np.array([ref.patches_xyz_d50[p][1] for p in gray_ids], dtype=np.float64)
        trcs = [_fit_trc(g_dev[:, c], g_y, self.trc_points) for c in range(3)]
        lin = np.stack([_apply_trc_table(dev[:, c], trcs[c]) for c in range(3)], axis=1)

        w_white = self.white_weight
        A = np.vstack([lin, np.ones((1, 3)) * w_white])
        M = np.zeros((3, 3))
        d50 = np.asarray(D50_XYZ)
        for k in range(3):
            b = np.concatenate([xyz[:, k], [d50[k] * w_white]])
            M[k], *_ = np.linalg.lstsq(A, b, rcond=None)

        a2b0_tag, clut_model = _build_it8_3d_clut_mft2(trcs, M, lin, xyz)
        pred = clut_model.eval_rgb_to_xyz_d50(dev.astype(np.float32))
        lab_pred = xyz_to_lab(np.maximum(pred, 0.0))
        lab_ref = np.array([ref.patches_lab.get(p) or tuple(xyz_to_lab(np.array(ref.patches_xyz_d50[p]))) for p in ids], dtype=np.float64)
        de76 = delta_e76(lab_pred, lab_ref)
        de00 = delta_e2000(lab_pred, lab_ref)
        is_gray = np.array([p.startswith("GS") for p in ids])
        worst = ids[int(np.argmax(de00))]

        gam = []
        grid = np.linspace(0.0, 1.0, self.trc_points)
        for t in trcs:
            sel = (grid > 0.05) & (grid < 0.95) & (t > 1e-6)
            gam.append(float(np.polyfit(np.log(grid[sel]), np.log(t[sel]), 1)[0]) if np.count_nonzero(sel) > 8 else 1.0)

        report = CalibrationReport(
            mean_de76=float(np.mean(de76)),
            max_de76=float(np.max(de76)),
            p95_de76=float(np.percentile(de76, 95)),
            mean_de2000=float(np.mean(de00)),
            max_de2000=float(np.max(de00)),
            p95_de2000=float(np.percentile(de00, 95)),
            gray_mean_de2000=float(np.mean(de00[is_gray])) if np.any(is_gray) else 0.0,
            n_patches=int(len(ids)),
            worst_patch_id=str(worst),
            matrix_3x3=[[float(v) for v in row] for row in M],
            trc_gamma_est=(gam[0], gam[1], gam[2]),
        )
        desc = f"{profile_name} ({ref.target_id})" if ref.target_id and ref.target_id not in profile_name else profile_name
        icc = build_icc_v2_clut_and_matrix(M, trcs, a2b0_tag, description=desc, device_class=b"scnr")
        return CalibrationResult(icc_bytes=icc, report=report, profile_name=profile_name, generator_name=self.name)
