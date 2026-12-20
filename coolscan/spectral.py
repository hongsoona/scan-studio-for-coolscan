# SPDX-License-Identifier: GPL-3.0-or-later
"""Narrowband RGB LED Spectral Dye Unmixing engine and exposure-adaptation helpers for C-41 negatives.

Clean-room NumPy implementation of spectral C-41 cyan/magenta/yellow dye separation for
Nikon Coolscan narrowband RGB LED scanners (635 / 530 / 470 nm) with gain-invariant
optical density, smooth softplus dye unmixing, filmic print tone curve, and per-channel
roll-lock exposure mismatch adaptation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence

import numpy as np

# Spectral sampling constants (380..780 nm at 5 nm step -> 81 samples)
DENSITY_EPS: float = 1e-5
CLIP_THRESHOLD_U16: int = 65534
CLIP_WARNING_THRESHOLD: float = 0.001
SPECTRAL_MIN_NM: float = 380.0
SPECTRAL_MAX_NM: float = 780.0
SPECTRAL_STEP_NM: float = 5.0
SPECTRAL_SAMPLES: int = 81

_FWHM_TO_SIGMA: float = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
_WAVELENGTHS_NM: np.ndarray = SPECTRAL_MIN_NM + SPECTRAL_STEP_NM * np.arange(SPECTRAL_SAMPLES, dtype=np.float64)


@dataclass(frozen=True)
class LedModel:
    """Narrowband RGB LED illumination model (peak wavelengths & FWHM in nm)."""

    peaks_nm: tuple[float, float, float] = (635.0, 530.0, 470.0)
    fwhm_nm: tuple[float, float, float] = (25.0, 25.0, 25.0)


@dataclass(frozen=True)
class SpectralStockPreset:
    """C-41 film stock dye spectra, calibration matrix, print gamma, and preflash preset."""

    key: str
    label: str
    cyan_lobes: tuple[tuple[float, float, float], ...]
    magenta_lobes: tuple[tuple[float, float, float], ...]
    yellow_lobes: tuple[tuple[float, float, float], ...]
    c_cal: tuple[tuple[float, float, float], ...]
    print_gamma: tuple[float, float, float]
    preflash: float
    unmix_strength: float


@dataclass(frozen=True)
class UnmixSolution:
    """Solved 3x3 spectral mixing/unmixing matrices and conditioning metrics."""

    preset_key: str
    mixing_matrix: np.ndarray       # (3, 3) float64 M (column-diagonal-normalized M[j,j] == 1.0)
    inverse_matrix: np.ndarray      # (3, 3) float64 M^-1
    effective_matrix: np.ndarray    # (3, 3) float64 U_eff = (1 - s)*I + s*(C_cal @ M^-1)
    condition_number: float         # ||M||_2 * ||M^-1||_2
    unmix_strength: float
    c_cal: np.ndarray               # (3, 3) float64
    print_gamma: tuple[float, float, float]
    preflash: float

    @property
    def M(self) -> np.ndarray:
        return self.mixing_matrix

    @property
    def M_inv(self) -> np.ndarray:
        return self.inverse_matrix

    @property
    def U_eff(self) -> np.ndarray:
        return self.effective_matrix


@dataclass(frozen=True)
class SpectralDiagnostics:
    """Per-frame diagnostics emitted by spectral dye unmixing and develop."""

    condition_number: float
    effective_base_rgb: tuple[float, float, float]
    effective_dark_rgb: tuple[float, float, float]
    clipped_ratio_rgb: tuple[float, float, float]
    clipping_warning: bool
    preset_key: str


SPECTRAL_PRESETS: dict[str, SpectralStockPreset] = {
    "generic_c41": SpectralStockPreset(
        key="generic_c41",
        label="Generic C-41 (표준)",
        cyan_lobes=((655.0, 95.0, 1.0), (585.0, 75.0, 0.22), (445.0, 65.0, 0.06), (515.0, 60.0, -0.05)),
        magenta_lobes=((545.0, 75.0, 1.0), (510.0, 60.0, 0.28), (440.0, 65.0, 0.24), (455.0, 55.0, -0.14)),
        yellow_lobes=((445.0, 75.0, 1.0), (485.0, 65.0, 0.16), (640.0, 80.0, 0.005)),
        c_cal=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        print_gamma=(1.0, 1.0, 1.0),
        preflash=0.0,
        unmix_strength=1.0,
    ),
    "portra_neutral": SpectralStockPreset(
        key="portra_neutral",
        label="Portra Neutral (뉴트럴 피부톤)",
        cyan_lobes=((658.0, 96.0, 1.0), (588.0, 74.0, 0.21), (446.0, 64.0, 0.055), (516.0, 60.0, -0.055)),
        magenta_lobes=((543.0, 76.0, 1.0), (508.0, 58.0, 0.26), (442.0, 66.0, 0.23), (456.0, 56.0, -0.145)),
        yellow_lobes=((446.0, 76.0, 1.0), (486.0, 64.0, 0.155), (640.0, 80.0, 0.005)),
        c_cal=((1.02, -0.02, 0.0), (-0.01, 1.01, -0.01), (0.0, -0.03, 1.02)),
        print_gamma=(1.00, 0.99, 0.98),
        preflash=0.01,
        unmix_strength=0.95,
    ),
    "fuji_cool": SpectralStockPreset(
        key="fuji_cool",
        label="Fuji Cool (쿨 톤)",
        cyan_lobes=((650.0, 92.0, 1.0), (580.0, 72.0, 0.23), (444.0, 62.0, 0.065), (512.0, 58.0, -0.048)),
        magenta_lobes=((548.0, 74.0, 1.0), (512.0, 60.0, 0.29), (438.0, 64.0, 0.25), (454.0, 54.0, -0.135)),
        yellow_lobes=((442.0, 74.0, 1.0), (484.0, 64.0, 0.165), (640.0, 80.0, 0.004)),
        c_cal=((1.03, -0.03, 0.01), (-0.02, 1.04, -0.02), (0.01, -0.04, 1.02)),
        print_gamma=(1.02, 0.99, 0.97),
        preflash=0.005,
        unmix_strength=1.0,
    ),
}


def list_spectral_presets() -> list[SpectralStockPreset]:
    """Return available C-41 spectral stock presets in canonical display order."""
    return list(SPECTRAL_PRESETS.values())


def resolve_spectral_preset(key: str) -> SpectralStockPreset:
    """Case-insensitive preset lookup; unknown keys fall back to ``generic_c41``."""
    norm = str(key or "").strip().lower()
    return SPECTRAL_PRESETS.get(norm, SPECTRAL_PRESETS["generic_c41"])


def _eval_gaussian_lobes(lobes: Sequence[tuple[float, float, float]], wavelengths_nm: np.ndarray) -> np.ndarray:
    """Evaluate sum of Gaussian spectral lobes ``(center_nm, fwhm_nm, amplitude)``."""
    spec = np.zeros_like(wavelengths_nm, dtype=np.float64)
    for center_nm, fwhm_nm, amp in lobes:
        sigma = max(1e-3, float(fwhm_nm)) * _FWHM_TO_SIGMA
        z = (wavelengths_nm - float(center_nm)) / sigma
        spec += float(amp) * np.exp(-0.5 * z * z)
    return spec


def build_led_weights(
    peaks_nm: Sequence[float] = (635.0, 530.0, 470.0),
    fwhm_nm: Sequence[float] = (25.0, 25.0, 25.0),
) -> np.ndarray:
    """Build ``(3, 81)`` unit-sum normalized Gaussian RGB LED spectral weights over 380..780 nm."""
    weights = np.zeros((3, SPECTRAL_SAMPLES), dtype=np.float64)
    for ch in range(3):
        sigma = max(1e-3, float(fwhm_nm[ch])) * _FWHM_TO_SIGMA
        z = (_WAVELENGTHS_NM - float(peaks_nm[ch])) / sigma
        g = np.exp(-0.5 * z * z)
        total = float(np.sum(g))
        weights[ch] = g / total if total > 1e-12 else (1.0 / SPECTRAL_SAMPLES)
    return weights


def build_preset_dye_spectra(preset: SpectralStockPreset) -> np.ndarray:
    """Build ``(3, 81)`` dye differential absorption spectra (rows: Cyan, Magenta, Yellow)."""
    return np.stack(
        [
            _eval_gaussian_lobes(preset.cyan_lobes, _WAVELENGTHS_NM),
            _eval_gaussian_lobes(preset.magenta_lobes, _WAVELENGTHS_NM),
            _eval_gaussian_lobes(preset.yellow_lobes, _WAVELENGTHS_NM),
        ],
        axis=0,
    )


def compute_mixing_matrix(led_weights: np.ndarray, dye_spectra: np.ndarray) -> np.ndarray:
    """Compute column-diagonal-normalized 3x3 spectral mixing matrix ``M`` (``M[j, j] == 1.0``)."""
    w = np.asarray(led_weights, dtype=np.float64)
    d = np.asarray(dye_spectra, dtype=np.float64)
    if w.shape[0] != 3 or d.shape[0] != 3 or w.shape[1] != d.shape[1]:
        raise ValueError(f"Expected (3, N) led_weights and dye_spectra, got {w.shape} and {d.shape}")
    raw_m = w @ d.T
    m = raw_m.copy()
    for j in range(3):
        diag = float(m[j, j])
        if abs(diag) <= 1e-12:
            raise ValueError(f"Degenerate spectral mixing matrix diagonal M[{j},{j}]={diag}")
        m[:, j] /= diag
    return m


def build_effective_unmix_matrix(
    preset_key: str = "generic_c41",
    unmix_strength: Optional[float] = None,
    c_cal_matrix: Optional[np.ndarray] = None,
    led_model: Optional[LedModel] = None,
) -> UnmixSolution:
    """Solve spectral mixing matrix ``M``, ``M^-1``, ``κ_2(M)``, and ``U_eff = (1-s)*I + s*(C_cal @ M^-1)``."""
    preset = resolve_spectral_preset(preset_key)
    led = led_model if led_model is not None else LedModel()
    led_w = build_led_weights(led.peaks_nm, led.fwhm_nm)
    dye_s = build_preset_dye_spectra(preset)
    m = compute_mixing_matrix(led_w, dye_s)
    m_inv = np.linalg.inv(m)
    cond2 = float(np.linalg.norm(m, 2) * np.linalg.norm(m_inv, 2))
    s = float(preset.unmix_strength if unmix_strength is None else unmix_strength)
    s = float(np.clip(s, 0.0, 1.0))
    c_cal = (
        np.asarray(preset.c_cal, dtype=np.float64)
        if c_cal_matrix is None
        else np.asarray(c_cal_matrix, dtype=np.float64).reshape(3, 3)
    )
    u_eff = (1.0 - s) * np.eye(3, dtype=np.float64) + s * (c_cal @ m_inv)
    return UnmixSolution(
        preset_key=preset.key,
        mixing_matrix=m,
        inverse_matrix=m_inv,
        effective_matrix=u_eff,
        condition_number=cond2,
        unmix_strength=s,
        c_cal=c_cal,
        print_gamma=preset.print_gamma,
        preflash=preset.preflash,
    )


def _to_linear_rgb_f32(raw_rgb: np.ndarray) -> np.ndarray:
    """Convert uint16 / uint8 / float RGB array into linear float32 in ``[0, 1]`` with 3 channels."""
    arr = np.asarray(raw_rgb)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim >= 3 and arr.shape[-1] > 3:
        arr = arr[..., :3]
    elif arr.ndim >= 3 and arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    if arr.dtype == np.uint16:
        return arr.astype(np.float32) * np.float32(1.0 / 65535.0)
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) * np.float32(1.0 / 255.0)
    return arr.astype(np.float32, copy=False)


def compute_optical_density(
    raw_rgb: np.ndarray,
    dark_level: Sequence[float] = (0.0, 0.0, 0.0),
    base_rgb: Sequence[float] = (1.0, 1.0, 1.0),
    eps: float = DENSITY_EPS,
) -> np.ndarray:
    """Compute gain-invariant optical density ``ΔD_k = -log10(max(I_k - I_dark, eps) / max(I_base_k - I_dark, eps))``."""
    lin = _to_linear_rgb_f32(raw_rgb)
    shape = (1,) * (lin.ndim - 1) + (3,)
    dark = np.asarray(dark_level, dtype=np.float32).reshape(shape)
    base = np.asarray(base_rgb, dtype=np.float32).reshape(shape)
    eps32 = np.float32(max(1e-9, float(eps)))
    num = np.maximum(lin - dark, eps32)
    den = np.maximum(base - dark, eps32)
    return (-np.log10(num / den)).astype(np.float32)


def softplus(x: np.ndarray, beta: float = 12.0) -> np.ndarray:
    """Numerically stable smooth softplus ``max(x, 0) + log1p(exp(-|beta * x|)) / beta``."""
    arr = np.asarray(x, dtype=np.float32)
    b = np.float32(max(1e-3, float(beta)))
    return (np.maximum(arr, np.float32(0.0)) + np.log1p(np.exp(-np.abs(b * arr))) / b).astype(np.float32)


def estimate_auto_base_rgb(
    raw_rgb: np.ndarray,
    dark_level: Sequence[float] = (0.0, 0.0, 0.0),
) -> tuple[float, float, float]:
    """Estimate film-base RGB via 99.6th percentile per channel (strided above 262,144 px)."""
    lin = _to_linear_rgb_f32(raw_rgb)
    if lin.size == 0:
        return (1.0, 1.0, 1.0)
    if lin.ndim == 3:
        h, w = lin.shape[:2]
        n_px = h * w
        if n_px > 262144:
            step = max(1, int(math.ceil(math.sqrt(n_px / 262144.0))))
            sample = lin[::step, ::step].reshape(-1, 3)
        else:
            sample = lin.reshape(-1, 3)
    else:
        sample = lin.reshape(-1, 3)
        if sample.shape[0] > 262144:
            step = max(1, sample.shape[0] // 262144)
            sample = sample[::step]
    p996 = np.percentile(sample, 99.6, axis=0)
    return (
        float(max(float(p996[0]), float(dark_level[0]) + DENSITY_EPS)),
        float(max(float(p996[1]), float(dark_level[1]) + DENSITY_EPS)),
        float(max(float(p996[2]), float(dark_level[2]) + DENSITY_EPS)),
    )


def compute_clipped_ratio_rgb(raw_rgb: np.ndarray) -> tuple[float, float, float]:
    """Compute per-channel fraction of sensor-saturated pixels (``>= 65534`` on 16-bit)."""
    arr = np.asarray(raw_rgb)
    if arr.size == 0:
        return (0.0, 0.0, 0.0)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim >= 3 and arr.shape[-1] > 3:
        arr = arr[..., :3]
    elif arr.ndim >= 3 and arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    flat = arr.reshape(-1, 3)
    n_px = float(max(1, flat.shape[0]))
    if flat.dtype == np.uint16:
        mask = flat >= CLIP_THRESHOLD_U16
    elif flat.dtype == np.uint8:
        mask = flat >= 254
    else:
        mask = flat >= (CLIP_THRESHOLD_U16 / 65535.0)
    counts = np.count_nonzero(mask, axis=0)
    return (float(counts[0] / n_px), float(counts[1] / n_px), float(counts[2] / n_px))


def compute_clipped_ratio_rgb_rects(
    raw_rgb: np.ndarray,
    rects: Sequence[tuple[int, int, int, int]],
    inset_frac: float = 0.03,
) -> tuple[float, float, float]:
    """Compute per-channel clipped pixel fraction restricted to pixel bounding boxes ``(x0, y0, x1, y1)``.

    Applies an optional ``inset_frac`` (default 3%) inside each box >= 10x10 px so frame borders
    and unmasked lamp light at strip ends do not trigger false highlight-clipping warnings.
    Falls back to full-buffer ``compute_clipped_ratio_rgb`` if no valid ROI pixels remain.
    """
    arr = np.asarray(raw_rgb)
    if arr.size == 0 or arr.ndim < 2:
        return (0.0, 0.0, 0.0)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim >= 3 and arr.shape[-1] > 3:
        arr = arr[..., :3]
    elif arr.ndim >= 3 and arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)

    h, w = int(arr.shape[0]), int(arr.shape[1])
    if h <= 0 or w <= 0:
        return (0.0, 0.0, 0.0)

    inset = max(0.0, min(0.45, float(inset_frac))) if math.isfinite(float(inset_frac)) else 0.03
    if arr.dtype == np.uint16:
        thr: Any = CLIP_THRESHOLD_U16
    elif arr.dtype == np.uint8:
        thr = 254
    else:
        thr = CLIP_THRESHOLD_U16 / 65535.0

    clipped = np.zeros(3, dtype=np.int64)
    total_px = 0

    for rect in rects:
        rx0, ry0, rx1, ry1 = int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])
        x0 = max(0, min(w, rx0))
        x1 = max(0, min(w, rx1))
        y0 = max(0, min(h, ry0))
        y1 = max(0, min(h, ry1))
        bw = x1 - x0
        bh = y1 - y0
        if bw <= 0 or bh <= 0:
            continue
        if inset > 0.0 and bw >= 10 and bh >= 10:
            ix = max(1, int(round(bw * inset)))
            iy = max(1, int(round(bh * inset)))
            if x0 + ix < x1 - ix and y0 + iy < y1 - iy:
                x0 += ix
                x1 -= ix
                y0 += iy
                y1 -= iy
        roi = arr[y0:y1, x0:x1]
        n_roi = int(roi.shape[0] * roi.shape[1])
        if n_roi <= 0:
            continue
        clipped += np.count_nonzero(roi >= thr, axis=(0, 1))
        total_px += n_roi

    if total_px <= 0:
        return compute_clipped_ratio_rgb(arr)

    inv_n = 1.0 / float(total_px)
    return (float(clipped[0] * inv_n), float(clipped[1] * inv_n), float(clipped[2] * inv_n))


def has_clipping_warning(
    clipped_ratio_rgb: Sequence[float],
    threshold: float = CLIP_WARNING_THRESHOLD,
) -> bool:
    """Return True if any RGB channel clipped-pixel ratio exceeds ``threshold`` (default 0.1%)."""
    return any(float(r) > float(threshold) for r in clipped_ratio_rgb)


def sample_circular_trimmed_mean(
    raw_rgb: np.ndarray,
    cx: float,
    cy: float,
    radius_px: int = 6,
) -> tuple[float, float, float]:
    """Sample a circular disk ``(dx^2 + dy^2 <= r^2)`` with 10% trimmed mean per channel in ``0.0..1.0``."""
    lin = _to_linear_rgb_f32(raw_rgb)
    if lin.ndim < 3 or lin.shape[0] == 0 or lin.shape[1] == 0:
        return (1.0, 1.0, 1.0)
    h, w = int(lin.shape[0]), int(lin.shape[1])
    r = 6 if int(radius_px) <= 0 else max(1, min(64, int(radius_px)))
    cfx = float(np.clip(float(cx), 0.0, float(w - 1)))
    cfy = float(np.clip(float(cy), 0.0, float(h - 1)))
    x0 = max(0, int(math.floor(cfx - r)))
    x1 = min(w - 1, int(math.ceil(cfx + r)))
    y0 = max(0, int(math.floor(cfy - r)))
    y1 = min(h - 1, int(math.ceil(cfy + r)))
    yy, xx = np.ogrid[y0 : y1 + 1, x0 : x1 + 1]
    disk = ((xx.astype(np.float64) - cfx) ** 2 + (yy.astype(np.float64) - cfy) ** 2) <= (float(r * r) + 1e-6)
    patch = lin[y0 : y1 + 1, x0 : x1 + 1]
    samples = patch[disk]
    if samples.shape[0] == 0:
        px = lin[int(round(cfy)), int(round(cfx))]
        return (float(px[0]), float(px[1]), float(px[2]))
    n = int(samples.shape[0])
    trim = min(int(n * 0.10), (n - 1) // 2)
    out: list[float] = []
    for ch in range(3):
        vals = np.sort(samples[:, ch].astype(np.float64))
        core = vals[trim : n - trim] if trim > 0 else vals
        out.append(float(np.mean(core)))
    return (out[0], out[1], out[2])


def _clean_rgb_triplet(vals: Sequence[float], lo: float = DENSITY_EPS, hi: float = 4.0) -> tuple[float, float, float]:
    return (
        float(np.clip(float(vals[0]), lo, hi)),
        float(np.clip(float(vals[1]), lo, hi)),
        float(np.clip(float(vals[2]), lo, hi)),
    )


def unmix_c41_frame(
    raw_rgb: np.ndarray,
    *,
    preset_key: str = "generic_c41",
    unmix_strength: Optional[float] = None,
    c_cal_matrix: Optional[np.ndarray] = None,
    dark_level: Sequence[float] = (0.0, 0.0, 0.0),
    base_rgb_override: Optional[Sequence[float]] = None,
    locked_base_rgb: Optional[Sequence[float]] = None,
    softplus_beta: float = 12.0,
    clipping_ref_rgb: Optional[np.ndarray] = None,
    led_model: Optional[LedModel] = None,
) -> tuple[np.ndarray, SpectralDiagnostics]:
    """Unmix linear C-41 RGB into smooth positive CMY dye densities with base priority: override > locked > auto."""
    eff_dark = (float(dark_level[0]), float(dark_level[1]), float(dark_level[2]))
    if base_rgb_override is not None:
        eff_base = _clean_rgb_triplet(base_rgb_override)
    elif locked_base_rgb is not None:
        eff_base = _clean_rgb_triplet(locked_base_rgb)
    else:
        eff_base = estimate_auto_base_rgb(raw_rgb, dark_level=eff_dark)

    sol = build_effective_unmix_matrix(
        preset_key=preset_key,
        unmix_strength=unmix_strength,
        c_cal_matrix=c_cal_matrix,
        led_model=led_model,
    )
    delta_d = compute_optical_density(raw_rgb, dark_level=eff_dark, base_rgb=eff_base)
    u_t = sol.effective_matrix.T.astype(np.float32)
    raw_cmy = delta_d @ u_t
    cmy = softplus(raw_cmy, beta=softplus_beta)

    clipped = compute_clipped_ratio_rgb(clipping_ref_rgb if clipping_ref_rgb is not None else raw_rgb)
    diag = SpectralDiagnostics(
        condition_number=sol.condition_number,
        effective_base_rgb=eff_base,
        effective_dark_rgb=eff_dark,
        clipped_ratio_rgb=clipped,
        clipping_warning=has_clipping_warning(clipped),
        preset_key=sol.preset_key,
    )
    return cmy, diag


def _filmic_shoulder(x: np.ndarray, knee: float = 0.84, roll: float = 0.32) -> np.ndarray:
    """Smooth highlight roll-off above ``knee`` preserving sky/highlight gradation."""
    pos = np.maximum(np.float32(0.0), x.astype(np.float32, copy=False))
    hi = pos > np.float32(knee)
    if np.any(hi):
        pos = np.where(
            hi,
            np.float32(knee) + np.float32(1.0 - knee) * np.tanh((pos - np.float32(knee)) / np.float32(roll)),
            pos,
        )
    return np.clip(pos, np.float32(0.0), np.float32(1.0))


def _filmic_shadow_toe(x: np.ndarray, toe_knee: float = 0.36, toe_strength: float = 0.32) -> np.ndarray:
    """C1-smooth filmic shadow toe below ``toe_knee`` calming shadow grain without lifting blacks."""
    pos = np.clip(x.astype(np.float32, copy=False), np.float32(0.0), np.float32(1.0))
    if toe_knee <= 1e-4 or toe_strength <= 1e-4:
        return pos
    t = np.clip(np.float32(1.0) - pos / np.float32(toe_knee), np.float32(0.0), np.float32(1.0))
    return np.clip(pos * (np.float32(1.0) - np.float32(toe_strength) * t * t), np.float32(0.0), np.float32(1.0))


def develop_spectral_c41_to_pos_f32(
    raw_rgb: np.ndarray,
    params: Any,
    roi_bounds: Optional[tuple[int, int, int, int]] = None,
    clipping_ref_rgb: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, SpectralDiagnostics]:
    """Develop linear C-41 raw RGB to positive float32 ``[0, 1]`` via spectral dye unmixing + 16K print LUT.

    Returns ``(pos_f32, diagnostics)`` ready for standard saturation, sharpening, and orientation in
    :mod:`coolscan.processing`.
    """
    preset_key = str(getattr(params, "spectral_preset", "generic_c41") or "generic_c41")
    unmix_strength = getattr(params, "spectral_unmix_strength", None)
    c_cal_matrix = getattr(params, "spectral_c_cal", None)
    dark_level = getattr(params, "spectral_dark_rgb", None) or (0.0, 0.0, 0.0)
    base_override = getattr(params, "spectral_base_rgb_override", None)
    locked_cal = getattr(params, "locked_calibration", None)
    locked_base = getattr(params, "spectral_locked_base_rgb", None)
    if locked_base is None and isinstance(locked_cal, dict):
        locked_base = locked_cal.get("spectral_base_rgb") or locked_cal.get("base_rgb_norm")
    softplus_beta = float(getattr(params, "spectral_softplus_beta", 12.0) or 12.0)

    sol = build_effective_unmix_matrix(
        preset_key=preset_key,
        unmix_strength=unmix_strength,
        c_cal_matrix=c_cal_matrix,
    )
    cmy, diag = unmix_c41_frame(
        raw_rgb,
        preset_key=preset_key,
        unmix_strength=unmix_strength,
        c_cal_matrix=c_cal_matrix,
        dark_level=dark_level,
        base_rgb_override=base_override,
        locked_base_rgb=locked_base,
        softplus_beta=softplus_beta,
        clipping_ref_rgb=clipping_ref_rgb,
    )

    h, w = int(cmy.shape[0]), int(cmy.shape[1])
    black_clip_pct = float(np.clip(float(getattr(params, "black_clip_pct", 0.1)), 0.0, 10.0))
    white_clip_pct = float(np.clip(float(getattr(params, "white_clip_pct", 0.1)), 0.0, 10.0))

    raw_preflash = getattr(params, "spectral_preflash", None)
    preflash = float(np.clip(sol.preflash if raw_preflash is None else float(raw_preflash), 0.0, 0.15))
    knee = float(np.clip(0.84 - preflash * 2.0, 0.72, 0.88))
    roll = float(np.clip(0.32 + preflash * 2.0, 0.24, 0.48))

    use_locked_bounds = (
        isinstance(locked_cal, dict)
        and "spectral_d_low" in locked_cal
        and "spectral_d_high" in locked_cal
    )
    if use_locked_bounds:
        d_low = np.asarray(locked_cal["spectral_d_low"], dtype=np.float32).reshape(3)
        d_high = np.asarray(locked_cal["spectral_d_high"], dtype=np.float32).reshape(3)
        span = np.maximum(d_high - d_low, np.float32(0.14)).astype(np.float32)
        if "spectral_gamma_blend" in locked_cal:
            gamma_blend = np.asarray(locked_cal["spectral_gamma_blend"], dtype=np.float32).reshape(3)
        else:
            gamma_blend = np.ones(3, dtype=np.float32)
    else:
        if roi_bounds is not None:
            y0 = max(0, min(h - 1, int(roi_bounds[0])))
            y1 = max(y0 + 1, min(h, int(roi_bounds[1])))
            x0 = max(0, min(w - 1, int(roi_bounds[2])))
            x1 = max(x0 + 1, min(w, int(roi_bounds[3])))
        else:
            y0 = int(h * 0.04)
            y1 = max(y0 + 1, int(h * 0.96))
            x0 = int(w * 0.04)
            x1 = max(x0 + 1, int(w * 0.96))
        roi_full = cmy[y0:y1, x0:x1]
        roi_n = roi_full.shape[0] * roi_full.shape[1]
        if roi_n > 262144:
            step = max(1, int(math.ceil(math.sqrt(roi_n / 262144.0))))
            roi_full = roi_full[::step, ::step]
        roi_flat = roi_full.reshape(-1, 3)
        roi_mean = roi_flat.mean(axis=1)
        valid = roi_mean > np.float32(0.02)
        roi_cmy = roi_flat[valid] if np.count_nonzero(valid) > max(64, int(roi_flat.shape[0] * 0.05)) else roi_flat

        pcts = np.percentile(roi_cmy, [black_clip_pct, 100.0 - white_clip_pct], axis=0).astype(np.float32)
        d_low, d_high = pcts[0], pcts[1]
        span = np.maximum(d_high - d_low, np.float32(0.14)).astype(np.float32)

        pos_roi = _filmic_shadow_toe(
            _filmic_shoulder((roi_cmy - d_low[None, :]) / span[None, :], knee=knee, roll=roll),
            toe_knee=0.36,
            toe_strength=0.32,
        )
        med = np.clip(np.median(pos_roi, axis=0), 0.05, 0.95)
        med_gray = float(np.mean(med))
        gamma_ch = np.clip(np.log(med_gray) / np.log(med), 0.80, 1.25)
        gamma_blend = (1.0 + 0.65 * (gamma_ch - 1.0)).astype(np.float32)

    raw_pg = getattr(params, "spectral_print_gamma_rgb", None)
    if raw_pg is not None and len(raw_pg) == 3:
        print_gamma = np.clip(np.asarray(raw_pg, dtype=np.float32), np.float32(0.25), np.float32(4.0))
    else:
        print_gamma = np.asarray(sol.print_gamma, dtype=np.float32)
    eff_gamma = (gamma_blend * print_gamma).astype(np.float32)

    exposure_ev = float(getattr(params, "exposure_ev", 0.0))
    contrast = float(getattr(params, "contrast", 1.0))
    temperature = float(getattr(params, "temperature", 0.0))
    tint = float(getattr(params, "tint", 0.0))
    cmy_c = int(getattr(params, "cmy_c", 0))
    cmy_m = int(getattr(params, "cmy_m", 0))
    cmy_y = int(getattr(params, "cmy_y", 0))
    cmy_d = int(getattr(params, "cmy_d", 0))

    eff_ev = exposure_ev - cmy_d * 0.05
    has_exp = abs(eff_ev) > 1e-3
    gain = float(2.0 ** eff_ev)
    has_cmy_color = bool(cmy_c or cmy_m or cmy_y)
    has_wb = abs(temperature) > 1e-2 or abs(tint) > 1e-2 or has_cmy_color
    wb = np.array([1.0 + temperature * 0.004, 1.0 - tint * 0.003, 1.0 - temperature * 0.004], dtype=np.float32)
    if has_cmy_color:
        wb = wb * np.array(
            [2.0 ** (-cmy_c * 0.03), 2.0 ** (-cmy_m * 0.03), 2.0 ** (-cmy_y * 0.03)],
            dtype=np.float32,
        )
    has_contrast = abs(contrast - 1.0) > 1e-3

    lut_n = 16384
    d_grid = np.linspace(0.0, 4.0, lut_n, dtype=np.float32)
    scale_idx = np.float32((lut_n - 1) / 4.0)
    max_idx = np.float32(lut_n - 1.00001)

    pos_out = np.empty((h, w, 3), dtype=np.float32)
    for ch in range(3):
        lin = (d_grid - d_low[ch]) / span[ch]
        g = _filmic_shoulder(lin, knee=knee, roll=roll)
        g = np.power(np.clip(g, np.float32(1e-6), np.float32(1.0)), eff_gamma[ch])
        g = _filmic_shadow_toe(g, toe_knee=0.36, toe_strength=0.32)
        sc = g * g * (np.float32(3.0) - np.float32(2.0) * g)
        g = np.clip(np.float32(0.94) * g + np.float32(0.06) * sc, np.float32(0.0), np.float32(1.0))
        if has_exp:
            g = np.clip(g * np.float32(gain), np.float32(0.0), np.float32(1.0))
        if has_wb:
            g = np.clip(g * wb[ch], np.float32(0.0), np.float32(1.0))
        if has_contrast:
            centered = g - np.float32(0.5)
            g = np.clip(
                np.float32(0.5)
                + np.sign(centered)
                * np.power(np.abs(centered) * np.float32(2.0), np.float32(contrast))
                * np.float32(0.5),
                np.float32(0.0),
                np.float32(1.0),
            )
        lut_c = g.astype(np.float32)
        dlut_c = np.diff(lut_c)
        f_idx = np.clip(cmy[..., ch] * scale_idx, np.float32(0.0), max_idx)
        i0 = np.minimum(f_idx.astype(np.int32), lut_n - 2)
        frac = f_idx - i0.astype(np.float32)
        pos_out[..., ch] = lut_c[i0] + frac * dlut_c[i0]

    return pos_out, diag


def adapt_locked_calibration_for_exposures(
    cal: Optional[dict[str, Any]],
    spectral_base_rgb: Optional[Sequence[float]],
    base_exp: Optional[dict[int, Any]],
    frame_exp: Optional[dict[int, Any]],
    rel_tol: float = 0.03,
) -> tuple[Optional[dict[str, Any]], Optional[tuple[float, float, float]]]:
    """Scale roll-locked base RGB values by per-channel ``frame_exp / base_exp`` when mismatch >= ``rel_tol``.

    Never mutates ``cal`` in place. Clamps per-channel exposure ratio to ``[0.05, 20.0]`` and adapted
    base RGB channels to ``[1e-4, 4.0]``.
    """
    cal_out: Optional[dict[str, Any]] = dict(cal) if cal is not None else None
    sb_out: Optional[tuple[float, float, float]] = (
        (float(spectral_base_rgb[0]), float(spectral_base_rgb[1]), float(spectral_base_rgb[2]))
        if spectral_base_rgb is not None
        else None
    )
    if not isinstance(base_exp, dict) or not isinstance(frame_exp, dict):
        return cal_out, sb_out

    raw_ratios: list[float] = []
    for ch in (1, 2, 3):
        b = float(base_exp.get(ch, 0) or 0)
        f = float(frame_exp.get(ch, 0) or 0)
        if b <= 0.0 or f <= 0.0:
            return cal_out, sb_out
        raw_ratios.append(f / b)

    if not any(abs(r - 1.0) >= float(rel_tol) for r in raw_ratios):
        return cal_out, sb_out

    ratios = [float(max(0.05, min(20.0, r))) for r in raw_ratios]
    if cal_out is not None:
        base_norm = cal_out.get("base_rgb_norm")
        if base_norm is not None and len(base_norm) == 3:
            cal_out["base_rgb_norm"] = [
                float(max(1e-4, min(4.0, float(base_norm[i]) * ratios[i]))) for i in range(3)
            ]
        cal_sb = cal_out.get("spectral_base_rgb")
        if cal_sb is not None and len(cal_sb) == 3:
            cal_out["spectral_base_rgb"] = (
                float(max(1e-4, min(4.0, float(cal_sb[0]) * ratios[0]))),
                float(max(1e-4, min(4.0, float(cal_sb[1]) * ratios[1]))),
                float(max(1e-4, min(4.0, float(cal_sb[2]) * ratios[2]))),
            )
    if sb_out is not None:
        sb_out = (
            float(max(1e-4, min(4.0, sb_out[0] * ratios[0]))),
            float(max(1e-4, min(4.0, sb_out[1] * ratios[1]))),
            float(max(1e-4, min(4.0, sb_out[2] * ratios[2]))),
        )
    return cal_out, sb_out
