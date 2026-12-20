# SPDX-License-Identifier: GPL-3.0-or-later
"""Model- and adapter-agnostic Dual Exposure (2-Pass HDR) alignment and linear merge."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Optional

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


@dataclass
class DualExposureConfig:
    """Tuning parameters for Dual Exposure (0 EV base + high EV shadow pass) alignment & merge."""

    ev_offset: float = 1.5
    blend_low: float = 0.78
    blend_high: float = 0.92
    align_max_dim: int = 1200
    max_shift_px: float = 25.0
    min_midtone_px: int = 256
    min_align_corr: float = 0.25


@dataclass
class DualExposureDiagnostics:
    """Telemetry from a Dual Exposure alignment and linear merge."""

    ev_requested: float
    dx_px: float
    dy_px: float
    align_method: str
    align_corr: float
    align_fallback: bool
    k_eff: tuple[float, float, float]
    black_offset: tuple[float, float, float]
    valid_midtone_px: int
    blended_high_ratio: float
    merge_fallback: bool
    elapsed_s: float


def compute_high_pass_exposures(
    base_exposures: dict[int, int],
    ev_offset: float,
    max_exposure: int = 600_000,
) -> dict[int, int]:
    """Scale RGB channel exposures {1,2,3} by 2**ev_offset with ratio-preserving max clamp."""
    gain = float(2.0 ** max(0.0, float(ev_offset)))
    cap = max(1, int(max_exposure))
    rgb_keys = [wid for wid in (1, 2, 3) if wid in base_exposures]
    if not rgb_keys:
        return {}

    scaled = {wid: max(1.0, float(base_exposures[wid]) * gain) for wid in rgb_keys}
    peak = max(scaled.values())
    if peak > float(cap):
        ratio = float(cap) / peak
        scaled = {wid: max(1.0, val * ratio) for wid, val in scaled.items()}

    out = {int(k): int(v) for k, v in base_exposures.items()}
    for wid in rgb_keys:
        out[wid] = max(1, min(cap, int(round(scaled[wid]))))
    return out


def _to_float01(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    """Convert uint16/uint8/float RGB image to float32 in [0, 1] and return its full-scale divisor."""
    if rgb.dtype == np.uint16:
        return rgb.astype(np.float32) * np.float32(1.0 / 65535.0), 65535.0
    if rgb.dtype == np.uint8:
        return rgb.astype(np.float32) * np.float32(1.0 / 255.0), 255.0
    arr = rgb.astype(np.float32, copy=False)
    scale = 65535.0 if float(np.max(arr)) > 255.0 else (255.0 if float(np.max(arr)) > 1.5 else 1.0)
    return (arr / np.float32(scale)) if scale != 1.0 else arr, scale


def _rgb_luma(rgb_f32: np.ndarray) -> np.ndarray:
    if rgb_f32.ndim == 3 and rgb_f32.shape[2] >= 3:
        return (
            np.float32(0.299) * rgb_f32[..., 0]
            + np.float32(0.587) * rgb_f32[..., 1]
            + np.float32(0.114) * rgb_f32[..., 2]
        ).astype(np.float32)
    return rgb_f32[..., 0].astype(np.float32) if rgb_f32.ndim == 3 else rgb_f32.astype(np.float32)


def _norm_corr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    n = int(np.count_nonzero(mask))
    if n < 32:
        return 0.0
    va = a[mask].astype(np.float64)
    vb = b[mask].astype(np.float64)
    va = va - np.mean(va)
    vb = vb - np.mean(vb)
    denom = float(np.sqrt(np.sum(va * va) * np.sum(vb * vb)))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(np.sum(va * vb) / denom, -1.0, 1.0))


def _downsample_2d(arr: np.ndarray, sw: int, sh: int) -> np.ndarray:
    if arr.shape[0] == sh and arr.shape[1] == sw:
        return arr.astype(np.float32, copy=False)
    if cv2 is not None:
        return cv2.resize(arr, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    ys = np.linspace(0, max(0, arr.shape[0] - 1), sh).round().astype(np.intp)
    xs = np.linspace(0, max(0, arr.shape[1] - 1), sw).round().astype(np.intp)
    return arr[np.ix_(ys, xs)].astype(np.float32)


def align_high_exposure_pass(
    base_rgb: np.ndarray,
    high_rgb: np.ndarray,
    config: Optional[DualExposureConfig] = None,
) -> tuple[np.ndarray, float, float, str, float, bool]:
    """
    Align high-exposure pass onto base-exposure pass using non-saturated midtone proxies.

    Sign convention: if `high` is shifted by (+dx, +dy) relative to `base`
    (i.e. `high[y, x] == base[y - dy, x - dx]`), this returns `(aligned_high, dx, dy, ...)`
    where `aligned_high` is warped via `WARP_INVERSE_MAP` with translation `(dx, dy)` so
    `aligned_high[y, x] == high[y + dy, x + dx] ≈ base[y, x]`.
    """
    cfg = config if config is not None else DualExposureConfig()
    if (
        base_rgb is None
        or high_rgb is None
        or base_rgb.shape != high_rgb.shape
        or base_rgb.ndim < 2
        or base_rgb.shape[0] < 16
        or base_rgb.shape[1] < 16
    ):
        return high_rgb, 0.0, 0.0, "none", 0.0, True

    h, w = int(base_rgb.shape[0]), int(base_rgb.shape[1])
    if cv2 is None:
        return high_rgb, 0.0, 0.0, "no_cv2", 0.0, True

    base_f32, _ = _to_float01(base_rgb)
    high_f32, _ = _to_float01(high_rgb)
    base_luma = _rgb_luma(base_f32)
    high_luma = _rgb_luma(high_f32)
    base_max = np.max(base_f32, axis=2) if base_f32.ndim == 3 else base_luma
    high_max = np.max(high_f32, axis=2) if high_f32.ndim == 3 else high_luma

    max_dim = max(64, int(cfg.align_max_dim))
    scale = min(1.0, float(max_dim) / float(max(h, w)))
    sw = max(16, int(round(w * scale)))
    sh = max(16, int(round(h * scale)))
    sx_inv = float(w) / float(sw)
    sy_inv = float(h) / float(sh)

    b_s = _downsample_2d(base_luma, sw, sh)
    h_s = _downsample_2d(high_luma, sw, sh)
    b_max_s = _downsample_2d(base_max, sw, sh)
    h_max_s = _downsample_2d(high_max, sw, sh)

    # Mask saturated highlights (>=0.90) and deep shadows (<=0.02)
    b_valid = (b_s > 0.02) & (b_max_s < 0.90)
    h_valid = (h_s > 0.02) & (h_max_s < 0.90)
    if int(np.count_nonzero(b_valid)) < 64 or int(np.count_nonzero(h_valid)) < 64:
        return high_rgb, 0.0, 0.0, "insufficient_midtones", 0.0, True

    # Gain-match base to high's saturation ceiling so Stage 1 phaseCorrelate sees identical
    # saturation boundaries (avoiding unshifted binary-mask silhouette lock at (0,0)).
    m_gain = (b_s > 0.03) & (b_max_s < 0.75) & (h_s > 0.06) & (h_max_s < 0.85)
    if int(np.count_nonzero(m_gain)) >= 64:
        k_est = float(np.median(h_s[m_gain] / np.maximum(b_s[m_gain], np.float32(1e-4))))
        k_est = float(np.clip(k_est, 1.0, 16.0))
    else:
        k_est = float(2.0 ** max(0.0, float(cfg.ev_offset)))

    b_match = np.clip(b_s * np.float32(k_est), np.float32(0.02 * k_est), np.float32(0.90)).astype(np.float32)
    h_match = np.clip(h_s, np.float32(0.02 * k_est), np.float32(0.90)).astype(np.float32)
    b_match = b_match - np.float32(np.mean(b_match))
    h_match = h_match - np.float32(np.mean(h_match))
    if float(np.std(b_match)) < 1e-5 or float(np.std(h_match)) < 1e-5:
        return high_rgb, 0.0, 0.0, "flat_midtones", 0.0, True

    # Stage 1: Coarse translation via Hanning-windowed phaseCorrelate
    hann = cv2.createHanningWindow((sw, sh), cv2.CV_32F)
    (dx_s, dy_s), phase_resp = cv2.phaseCorrelate(b_match, h_match, hann)
    dx_s = float(dx_s)
    dy_s = float(dy_s)
    max_shift_s = float(cfg.max_shift_px) / max(1e-6, min(sx_inv, sy_inv))
    if (
        not (math.isfinite(dx_s) and math.isfinite(dy_s))
        or math.hypot(dx_s, dy_s) > max_shift_s * 1.25
        or float(phase_resp) < 0.02
    ):
        dx_s, dy_s = 0.0, 0.0
    method = "phase"

    def _eval_warp_corr(w_mat: np.ndarray) -> float:
        h_al = cv2.warpAffine(
            h_s,
            w_mat,
            (sw, sh),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        h_mx_al = cv2.warpAffine(
            h_max_s,
            w_mat,
            (sw, sh),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=1.0,
        )
        e_mask = b_valid & (h_mx_al < 0.90)
        p_ev = max(3, min(32, int(round(max(abs(float(w_mat[0, 2])), abs(float(w_mat[1, 2]))) + 3))))
        if sh > p_ev * 2 + 8 and sw > p_ev * 2 + 8:
            e_mask[:p_ev, :] = False
            e_mask[-p_ev:, :] = False
            e_mask[:, :p_ev] = False
            e_mask[:, -p_ev:] = False
        return _norm_corr(b_s, h_al, e_mask)

    warp = np.array([[1.0, 0.0, dx_s], [0.0, 1.0, dy_s]], dtype=np.float32)
    corr = _eval_warp_corr(warp)

    # Stage 2: Sub-pixel refinement via findTransformECC (MOTION_TRANSLATION).
    # OpenCV's inputMask is in inputImage (h_s) coordinates and is warped internally with h_s;
    # erode away saturated highlights so ECC gradients never straddle clipped boundaries.
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    in_mask_bool = cv2.erode(((h_s > 0.02) & (h_max_s < 0.88)).astype(np.uint8), k_er) > 0
    pad = max(4, min(32, int(round(max(abs(dx_s), abs(dy_s)) + 4))))
    if sh > pad * 2 + 8 and sw > pad * 2 + 8:
        in_mask_bool[:pad, :] = False
        in_mask_bool[-pad:, :] = False
        in_mask_bool[:, :pad] = False
        in_mask_bool[:, -pad:] = False

    if int(np.count_nonzero(in_mask_bool)) >= 64:
        ecc_mask = (in_mask_bool.astype(np.uint8)) * 255
        b_ecc = b_s.astype(np.float32, copy=False)
        h_ecc = h_s.astype(np.float32, copy=False)
        warp_ecc = warp.copy()
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
        try:
            _, warp_ecc = cv2.findTransformECC(
                b_ecc,
                h_ecc,
                warp_ecc,
                cv2.MOTION_TRANSLATION,
                criteria,
                ecc_mask,
                1,
            )
            ecc_dx = float(warp_ecc[0, 2])
            ecc_dy = float(warp_ecc[1, 2])
            if math.isfinite(ecc_dx) and math.isfinite(ecc_dy):
                corr_ecc = _eval_warp_corr(warp_ecc)
                if corr_ecc >= corr - 1e-3:
                    dx_s, dy_s = ecc_dx, ecc_dy
                    warp = warp_ecc
                    corr = corr_ecc
                    method = "phase+ecc"
        except Exception:
            # Keep Stage 1 phaseCorrelate result on ECC non-convergence
            pass

    dx_full = dx_s * sx_inv
    dy_full = dy_s * sy_inv

    shift_mag = math.hypot(dx_full, dy_full)
    if (
        not math.isfinite(shift_mag)
        or shift_mag > float(cfg.max_shift_px)
        or corr < float(cfg.min_align_corr)
    ):
        return high_rgb, 0.0, 0.0, f"{method}_fallback", corr, True

    # Warp full-resolution high_rgb via INTER_CUBIC | WARP_INVERSE_MAP
    warp_full = np.array([[1.0, 0.0, dx_full], [0.0, 1.0, dy_full]], dtype=np.float32)
    aligned_high = cv2.warpAffine(
        high_rgb,
        warp_full,
        (w, h),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return np.ascontiguousarray(aligned_high), float(dx_full), float(dy_full), method, corr, False


def fit_effective_gain_and_black(
    base_f32: np.ndarray,
    aligned_high_f32: np.ndarray,
    ev_offset: float,
    config: Optional[DualExposureConfig] = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float], int, bool]:
    """Fit per-channel linear model `high = k_eff * base + b` via 2-pass trimmed OLS on midtones."""
    cfg = config if config is not None else DualExposureConfig()
    k_nom = float(2.0 ** max(0.0, float(ev_offset)))
    h, w = int(base_f32.shape[0]), int(base_f32.shape[1])
    stride = max(1, int(math.sqrt(max(1.0, float(h * w) / 200_000.0))))

    b_sub = base_f32[::stride, ::stride]
    h_sub = aligned_high_f32[::stride, ::stride]

    k_list: list[float] = []
    b_list: list[float] = []
    min_valid_ch = int(b_sub.shape[0] * b_sub.shape[1])
    any_fallback = False

    def _ols(x: np.ndarray, y: np.ndarray) -> Optional[tuple[float, float]]:
        if x.size < 16:
            return None
        mx = float(np.mean(x))
        my = float(np.mean(y))
        dx = x - mx
        var_x = float(np.mean(dx * dx))
        if var_x <= 1e-7:
            return None
        cov = float(np.mean(dx * (y - my)))
        k_val = cov / var_x
        b_val = my - k_val * mx
        return k_val, b_val

    for ch in range(3):
        bx = b_sub[..., ch].reshape(-1)
        hy = h_sub[..., ch].reshape(-1)
        valid = (bx >= 0.03) & (bx <= 0.80) & (hy >= 0.06) & (hy <= 0.85)
        n_valid = int(np.count_nonzero(valid))
        min_valid_ch = min(min_valid_ch, n_valid)
        if n_valid < int(cfg.min_midtone_px):
            k_list.append(k_nom)
            b_list.append(0.0)
            any_fallback = True
            continue

        xv = bx[valid].astype(np.float64)
        yv = hy[valid].astype(np.float64)
        fit1 = _ols(xv, yv)
        if fit1 is None:
            k_list.append(k_nom)
            b_list.append(0.0)
            any_fallback = True
            continue
        k1, b1 = fit1

        # Pass 2: MAD-trimmed robust refit
        resid = yv - (k1 * xv + b1)
        med_r = float(np.median(resid))
        mad = float(np.median(np.abs(resid - med_r)))
        thr = max(2.5 * 1.4826 * mad, 0.005)
        inliers = np.abs(resid - med_r) <= thr
        if int(np.count_nonzero(inliers)) >= max(32, int(cfg.min_midtone_px) // 2):
            fit2 = _ols(xv[inliers], yv[inliers])
            k_fit, b_fit = fit2 if fit2 is not None else (k1, b1)
        else:
            k_fit, b_fit = k1, b1

        if (
            not math.isfinite(k_fit)
            or not math.isfinite(b_fit)
            or not (0.45 * k_nom <= k_fit <= 2.2 * k_nom)
            or abs(b_fit) > 0.15
        ):
            k_list.append(k_nom)
            b_list.append(0.0)
            any_fallback = True
        else:
            k_list.append(float(k_fit))
            b_list.append(float(b_fit))

    return (
        (k_list[0], k_list[1], k_list[2]),
        (b_list[0], b_list[1], b_list[2]),
        int(min_valid_ch),
        bool(any_fallback),
    )


def merge_dual_exposure(
    base_rgb: np.ndarray,
    high_rgb: np.ndarray,
    ev_offset: float = 1.5,
    config: Optional[DualExposureConfig] = None,
) -> tuple[np.ndarray, DualExposureDiagnostics]:
    """
    Align and linearly merge 0 EV `base_rgb` with `+ev_offset` `high_rgb`.

    Returns `(merged_rgb, diagnostics)` preserving exact input shape and dtype (`uint16`/`uint8`).
    """
    t0 = time.perf_counter()
    cfg = config if config is not None else DualExposureConfig(ev_offset=float(ev_offset))
    eff_ev = float(ev_offset)
    k_nom = float(2.0 ** max(0.0, eff_ev))

    if (
        base_rgb is None
        or high_rgb is None
        or base_rgb.shape != high_rgb.shape
        or base_rgb.ndim != 3
        or base_rgb.shape[2] != 3
    ):
        diag = DualExposureDiagnostics(
            ev_requested=eff_ev,
            dx_px=0.0,
            dy_px=0.0,
            align_method="invalid_input",
            align_corr=0.0,
            align_fallback=True,
            k_eff=(k_nom, k_nom, k_nom),
            black_offset=(0.0, 0.0, 0.0),
            valid_midtone_px=0,
            blended_high_ratio=0.0,
            merge_fallback=True,
            elapsed_s=time.perf_counter() - t0,
        )
        return (base_rgb.copy() if base_rgb is not None else high_rgb), diag

    aligned_high, dx_px, dy_px, align_method, align_corr, align_fallback = align_high_exposure_pass(
        base_rgb, high_rgb, config=cfg
    )
    if align_fallback:
        diag = DualExposureDiagnostics(
            ev_requested=eff_ev,
            dx_px=0.0,
            dy_px=0.0,
            align_method=align_method,
            align_corr=float(align_corr),
            align_fallback=True,
            k_eff=(k_nom, k_nom, k_nom),
            black_offset=(0.0, 0.0, 0.0),
            valid_midtone_px=0,
            blended_high_ratio=0.0,
            merge_fallback=True,
            elapsed_s=time.perf_counter() - t0,
        )
        return np.ascontiguousarray(base_rgb.copy()), diag

    base_f32, scale = _to_float01(base_rgb)
    high_f32, _ = _to_float01(aligned_high)

    k_eff, b_off, valid_px, gain_fallback = fit_effective_gain_and_black(
        base_f32, high_f32, eff_ev, config=cfg
    )

    k_arr = np.array(k_eff, dtype=np.float32).reshape(1, 1, 3)
    b_arr = np.array(b_off, dtype=np.float32).reshape(1, 1, 3)
    norm_high = np.clip((high_f32 - b_arr) / k_arr, np.float32(0.0), np.float32(1.0))

    # Per-channel cosine-taper linear merge:
    # Each RGB channel computes its own saturation weight w_high[..., c] after radiometric
    # OLS normalization `(high - b_off) / k_eff`, so C-41 orange-mask Green & Blue channels
    # retain full Pass-2 high-SNR data even where Pass-2 Red saturates early.
    b_lo = float(cfg.blend_low)
    b_hi = max(b_lo + 1e-4, float(cfg.blend_high))
    t = np.clip((high_f32 - np.float32(b_lo)) / np.float32(b_hi - b_lo), np.float32(0.0), np.float32(1.0))
    w_high = np.float32(0.5) * (np.float32(1.0) + np.cos(np.float32(math.pi) * t))
    w_high = np.where(base_f32 >= np.float32(0.99), np.float32(0.0), w_high).astype(np.float32)

    merged_f32 = w_high * norm_high + (np.float32(1.0) - w_high) * base_f32
    blended_high_ratio = float(np.mean(np.any(w_high > np.float32(0.01), axis=2)))

    if base_rgb.dtype == np.uint16:
        out_rgb = np.clip(np.rint(merged_f32 * np.float32(65535.0)), 0.0, 65535.0).astype(np.uint16)
    elif base_rgb.dtype == np.uint8:
        out_rgb = np.clip(np.rint(merged_f32 * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)
    else:
        out_rgb = (merged_f32 * np.float32(scale)).astype(base_rgb.dtype)

    diag = DualExposureDiagnostics(
        ev_requested=eff_ev,
        dx_px=float(dx_px),
        dy_px=float(dy_px),
        align_method=align_method,
        align_corr=float(align_corr),
        align_fallback=False,
        k_eff=k_eff,
        black_offset=b_off,
        valid_midtone_px=int(valid_px),
        blended_high_ratio=blended_high_ratio,
        merge_fallback=bool(gain_fallback),
        elapsed_s=time.perf_counter() - t0,
    )
    return np.ascontiguousarray(out_rgb), diag
