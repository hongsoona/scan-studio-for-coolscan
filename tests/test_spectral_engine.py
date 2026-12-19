# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for the narrowband RGB LED Spectral Dye Unmixing engine and processing integration."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coolscan import (
    SPECTRAL_PRESETS,
    RenderParams,
    SpectralDiagnostics,
    adapt_locked_calibration_for_exposures,
    develop_film_frame,
    develop_film_frame_pair,
    list_spectral_presets,
    prepare_linear_raw_frame,
    resolve_spectral_preset,
    sample_circular_trimmed_mean,
    unmix_c41_frame,
)
from coolscan.spectral import (
    CLIP_THRESHOLD_U16,
    CLIP_WARNING_THRESHOLD,
    build_effective_unmix_matrix,
    compute_clipped_ratio_rgb,
    compute_optical_density,
    develop_spectral_c41_to_pos_f32,
    estimate_auto_base_rgb,
    has_clipping_warning,
    softplus,
)


def _make_synthetic_c41_u16(h: int = 96, w: int = 128) -> np.ndarray:
    """Create a realistic 16-bit linear C-41 negative with orange mask + chromatic gradient."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gx, gy = xx / max(1, w - 1), yy / max(1, h - 1)
    # Unexposed clear orange base near ~ (0.72, 0.36, 0.20); exposed scene has lower transmittance
    r = 0.72 * np.power(10.0, -(0.05 + 0.65 * gx))
    g = 0.36 * np.power(10.0, -(0.04 + 0.55 * gy + 0.15 * gx))
    b = 0.20 * np.power(10.0, -(0.04 + 0.50 * (1.0 - gx) + 0.12 * gy))
    img = np.stack([r, g, b], axis=-1)
    # Add a clear film base strip on the far left for realistic 99.6th auto base
    img[:, :4] = np.array([0.72, 0.36, 0.20], dtype=np.float32)
    return np.clip(np.rint(img * 65535.0), 100, 64000).astype(np.uint16)


class TestSpectralEngine(unittest.TestCase):
    # 1) Analog gain invariance: scaling (I - I_dark) & (I_base - I_dark) by [1.8, 1.0, 2.4]
    def test_analog_gain_invariance(self) -> None:
        rng = np.random.default_rng(42)
        dark = np.array([0.012, 0.008, 0.015], dtype=np.float32)
        base = np.array([0.38, 0.24, 0.16], dtype=np.float32)
        lin = dark + rng.uniform(0.02, 0.95, size=(64, 80, 3)).astype(np.float32) * (base - dark)

        gains = np.array([1.8, 1.0, 2.4], dtype=np.float32)
        lin_g = dark + (lin - dark) * gains
        base_g = tuple(float(v) for v in (dark + (base - dark) * gains))

        dd_1 = compute_optical_density(lin, dark_level=dark, base_rgb=base)
        dd_2 = compute_optical_density(lin_g, dark_level=dark, base_rgb=base_g)
        self.assertLess(float(np.max(np.abs(dd_1 - dd_2))), 1e-5)

        cmy_1, _ = unmix_c41_frame(lin, preset_key="portra_neutral", dark_level=dark, base_rgb_override=base)
        cmy_2, _ = unmix_c41_frame(lin_g, preset_key="portra_neutral", dark_level=dark, base_rgb_override=base_g)
        self.assertLess(float(np.max(np.abs(cmy_1 - cmy_2))), 1e-5)

        # Full develop_spectral_c41_to_pos_f32 gain invariance (with zero dark level via public API)
        lin0 = rng.uniform(0.03, 0.35, size=(64, 80, 3)).astype(np.float32)
        base0 = (0.36, 0.28, 0.22)
        lin0_g = lin0 * gains
        base0_g = tuple(float(b * g) for b, g in zip(base0, gains))
        p1 = RenderParams(
            film_type="color_negative", develop_engine="spectral",
            spectral_preset="generic_c41", spectral_base_rgb_override=base0,
        )
        p2 = RenderParams(
            film_type="color_negative", develop_engine="spectral",
            spectral_preset="generic_c41", spectral_base_rgb_override=base0_g,
        )
        pos1, _ = develop_spectral_c41_to_pos_f32(lin0, p1)
        pos2, _ = develop_spectral_c41_to_pos_f32(lin0_g, p2)
        self.assertLess(float(np.max(np.abs(pos1 - pos2))), 1e-4)

    # 2) M, M^-1, U_eff, condition number κ_2(M), unmix_strength=0 identity, fallback
    def test_mixing_matrices_conditioning_and_presets(self) -> None:
        presets = list_spectral_presets()
        self.assertEqual([p.key for p in presets], ["generic_c41", "portra_neutral", "fuji_cool"])
        self.assertEqual(set(SPECTRAL_PRESETS.keys()), {"generic_c41", "portra_neutral", "fuji_cool"})

        for key in ("generic_c41", "portra_neutral", "fuji_cool"):
            sol = build_effective_unmix_matrix(preset_key=key)
            # Column-diagonal normalized: M[j, j] == 1.0
            np.testing.assert_allclose(np.diag(sol.M), np.ones(3), atol=1e-12)
            # Strict diagonal dominance in every column: |M[j,j]| > sum_{i != j} |M[i,j]|
            for j in range(3):
                off_sum = float(np.sum(np.abs(sol.M[:, j])) - abs(sol.M[j, j]))
                self.assertGreater(abs(sol.M[j, j]), off_sum, f"{key} col {j} not strictly diag dominant")
            # Exact inverse M @ M^-1 == I
            np.testing.assert_allclose(sol.M @ sol.M_inv, np.eye(3), atol=1e-12)
            # Well-conditioned: 1.0 <= κ_2(M) < 4.0
            self.assertGreaterEqual(sol.condition_number, 1.0)
            self.assertLess(sol.condition_number, 4.0)

            # unmix_strength=0.0 yields exact identity U_eff == I
            sol_zero = build_effective_unmix_matrix(preset_key=key, unmix_strength=0.0)
            np.testing.assert_allclose(sol_zero.U_eff, np.eye(3), atol=1e-12)

        # Case-insensitive lookup + unknown fallback to generic_c41
        self.assertEqual(resolve_spectral_preset("PORTRA_NEUTRAL").key, "portra_neutral")
        self.assertEqual(resolve_spectral_preset("no_such_stock").key, "generic_c41")

        # Overflow-safe softplus
        sp = softplus(np.array([-100.0, 0.0, 100.0], dtype=np.float32), beta=12.0)
        self.assertTrue(np.all(np.isfinite(sp)))
        self.assertTrue(np.all(sp >= 0.0))
        self.assertAlmostEqual(float(sp[2]), 100.0, places=3)

    # 3) All 3 presets + develop_film_frame / pair integration + diagnostics + IR + zero regression
    def test_presets_develop_integration_diagnostics_ir_and_regression_isolation(self) -> None:
        raw_c41 = _make_synthetic_c41_u16()
        outputs: dict[str, np.ndarray] = {}
        for key in ("generic_c41", "portra_neutral", "fuji_cool"):
            diag_box: dict = {}
            params = RenderParams(
                film_type="color_negative",
                ir_dust_removal=False,
                sharpness=0.0,
                develop_engine="spectral",
                spectral_preset=key,
            )
            out16 = develop_film_frame(raw_c41, params, output_16bit=True, spectral_diag_out=diag_box)
            self.assertEqual(out16.dtype, np.uint16)
            self.assertEqual(out16.shape, raw_c41.shape)
            self.assertIn("diagnostics", diag_box)
            diag: SpectralDiagnostics = diag_box["diagnostics"]
            self.assertIsInstance(diag, SpectralDiagnostics)
            self.assertEqual(diag.preset_key, key)
            self.assertGreaterEqual(diag.condition_number, 1.0)
            self.assertLess(diag.condition_number, 4.0)
            self.assertEqual(len(diag.effective_base_rgb), 3)
            self.assertFalse(diag.clipping_warning)
            outputs[key] = out16

            # develop_film_frame_pair returns matching 16-bit & 8-bit outputs and populates diagnostics
            pair_diag: dict = {}
            p16, p8 = develop_film_frame_pair(raw_c41, params, spectral_diag_out=pair_diag)
            self.assertTrue(np.array_equal(p16, out16))
            self.assertEqual(p8.dtype, np.uint8)
            self.assertIn("diagnostics", pair_diag)

        # Distinct presets produce distinct tonal/color outputs
        self.assertFalse(np.array_equal(outputs["generic_c41"], outputs["portra_neutral"]))
        self.assertFalse(np.array_equal(outputs["generic_c41"], outputs["fuji_cool"]))

        # Clipping warning boundary (threshold == 0.001)
        clean_arr = np.full((100, 100, 3), 20000, dtype=np.uint16)  # 10,000 px
        clean_arr[0, :10, 0] = CLIP_THRESHOLD_U16  # exactly 10 / 10000 == 0.001 -> NOT > threshold
        r_eq = compute_clipped_ratio_rgb(clean_arr)
        self.assertAlmostEqual(r_eq[0], CLIP_WARNING_THRESHOLD, places=6)
        self.assertFalse(has_clipping_warning(r_eq))
        clean_arr[0, 10, 0] = CLIP_THRESHOLD_U16  # 11 / 10000 == 0.0011 > 0.001 -> warning True
        r_over = compute_clipped_ratio_rgb(clean_arr)
        self.assertTrue(has_clipping_warning(r_over))
        clip_diag: dict = {}
        develop_film_frame(
            clean_arr,
            RenderParams(film_type="color_negative", ir_dust_removal=False, develop_engine="spectral"),
            output_16bit=True,
            spectral_diag_out=clip_diag,
        )
        self.assertTrue(clip_diag["diagnostics"].clipping_warning)

        # IR dust removal works seamlessly with Spectral engine
        dusty = raw_c41.copy()
        ir = np.full(raw_c41.shape[:2], 54000, dtype=np.uint16)
        dusty[46:50, 62:66] = 1200
        ir[46:50, 62:66] = 8000
        ir_out = develop_film_frame(
            dusty,
            RenderParams(film_type="color_negative", ir_dust_removal=True, ir_sensitivity=0.65, develop_engine="spectral"),
            raw_ir=ir,
            dpi=2000,
            output_16bit=True,
        )
        self.assertEqual(ir_out.shape, dusty.shape)
        self.assertEqual(ir_out.dtype, np.uint16)

        # Zero regression: Classic C-41, Slide, B&W, and prepare_linear_raw_frame ignore Spectral settings
        classic_default = develop_film_frame(
            raw_c41, RenderParams(film_type="color_negative", ir_dust_removal=False, sharpness=0.0), output_16bit=True
        )
        classic_explicit = develop_film_frame(
            raw_c41,
            RenderParams(
                film_type="color_negative", ir_dust_removal=False, sharpness=0.0,
                develop_engine="classic", spectral_preset="fuji_cool", spectral_base_rgb_override=(0.5, 0.3, 0.2),
            ),
            output_16bit=True,
        )
        self.assertTrue(np.array_equal(classic_default, classic_explicit))

        for non_c41 in ("slide_positive", "bw_negative"):
            a = develop_film_frame(
                raw_c41, RenderParams(film_type=non_c41, ir_dust_removal=False, sharpness=0.0, develop_engine="classic"),
                output_16bit=True,
            )
            b = develop_film_frame(
                raw_c41, RenderParams(film_type=non_c41, ir_dust_removal=False, sharpness=0.0, develop_engine="spectral"),
                output_16bit=True,
            )
            self.assertTrue(np.array_equal(a, b), f"{non_c41} must ignore develop_engine='spectral'")

        self.assertTrue(np.array_equal(prepare_linear_raw_frame(raw_c41), raw_c41))

    # 4) Circular 10% trimmed mean outlier rejection (dust=0 & hot=65535)
    def test_sample_circular_trimmed_mean_rejects_outliers(self) -> None:
        h, w = 64, 64
        clean_rgb = np.array([45875, 26214, 16384], dtype=np.uint16)  # ~ (0.70, 0.40, 0.25)
        img = np.broadcast_to(clean_rgb[None, None, :], (h, w, 3)).copy()
        # Inject 4 dust (0) and 4 hot-pixel (65535) outliers inside radius=6 disk (113 px -> 10% trim = 11 each side)
        img[30, 30] = 0
        img[31, 32] = 0
        img[33, 31] = 0
        img[32, 34] = 0
        img[29, 32] = 65535
        img[32, 29] = 65535
        img[34, 33] = 65535
        img[31, 33] = 65535

        got = sample_circular_trimmed_mean(img, cx=32.0, cy=32.0, radius_px=6)
        exp = tuple(float(v) / 65535.0 for v in clean_rgb)
        for g, e in zip(got, exp):
            self.assertAlmostEqual(g, e, places=5)

        # Also works cleanly on uint8 and near image corners (clamped)
        u8_img = np.full((32, 32, 3), 128, dtype=np.uint8)
        got8 = sample_circular_trimmed_mean(u8_img, cx=0.0, cy=0.0, radius_px=6)
        for g in got8:
            self.assertAlmostEqual(g, 128.0 / 255.0, places=5)

    # 5) Base RGB priority: spectral_base_rgb_override > locked_calibration["base_rgb_norm"] > auto 99.6th
    def test_base_rgb_priority_and_exposure_adaptation(self) -> None:
        raw_c41 = _make_synthetic_c41_u16()
        auto_base = estimate_auto_base_rgb(raw_c41)
        locked_base = (0.61, 0.31, 0.17)
        override_base = (0.55, 0.29, 0.15)

        # Priority 1: override wins even when locked_calibration is also present
        d1: dict = {}
        develop_film_frame(
            raw_c41,
            RenderParams(
                film_type="color_negative",
                ir_dust_removal=False,
                develop_engine="spectral",
                locked_calibration={"base_rgb_norm": list(locked_base)},
                spectral_base_rgb_override=override_base,
            ),
            output_16bit=True,
            spectral_diag_out=d1,
        )
        np.testing.assert_allclose(d1["diagnostics"].effective_base_rgb, override_base, atol=1e-5)

        # Priority 2: locked_calibration["base_rgb_norm"] wins when override is None
        d2: dict = {}
        develop_film_frame(
            raw_c41,
            RenderParams(
                film_type="color_negative",
                ir_dust_removal=False,
                develop_engine="spectral",
                locked_calibration={"base_rgb_norm": list(locked_base)},
                spectral_base_rgb_override=None,
            ),
            output_16bit=True,
            spectral_diag_out=d2,
        )
        np.testing.assert_allclose(d2["diagnostics"].effective_base_rgb, locked_base, atol=1e-5)

        # Priority 3: auto 99.6th percentile when both override and locked_calibration are None
        d3: dict = {}
        develop_film_frame(
            raw_c41,
            RenderParams(
                film_type="color_negative",
                ir_dust_removal=False,
                develop_engine="spectral",
                locked_calibration=None,
                spectral_base_rgb_override=None,
            ),
            output_16bit=True,
            spectral_diag_out=d3,
        )
        np.testing.assert_allclose(d3["diagnostics"].effective_base_rgb, auto_base, atol=1e-5)

        # Exposure mismatch adaptation helper: < 3% unchanged, >= 3% scales non-mutating copy & clamps [0.05, 20.0]
        cal_in = {"base_rgb_norm": [0.50, 0.30, 0.20]}
        sb_in = (0.50, 0.30, 0.20)
        base_exp = {1: 100000, 2: 100000, 3: 100000}

        # Within 3% -> unchanged
        cal_same, sb_same = adapt_locked_calibration_for_exposures(
            cal_in, sb_in, base_exp, {1: 102000, 2: 99000, 3: 101000}
        )
        assert cal_same is not None and sb_same is not None
        np.testing.assert_allclose(cal_same["base_rgb_norm"], [0.50, 0.30, 0.20], atol=1e-6)
        np.testing.assert_allclose(sb_same, sb_in, atol=1e-6)

        # >= 3% mismatch -> scaled proportionally without mutating caller dict
        cal_adj, sb_adj = adapt_locked_calibration_for_exposures(
            cal_in, sb_in, base_exp, {1: 150000, 2: 100000, 3: 50000}
        )
        assert cal_adj is not None and sb_adj is not None
        self.assertEqual(cal_in["base_rgb_norm"], [0.50, 0.30, 0.20])  # caller dict untouched
        np.testing.assert_allclose(cal_adj["base_rgb_norm"], [0.75, 0.30, 0.10], atol=1e-6)
        np.testing.assert_allclose(sb_adj, (0.75, 0.30, 0.10), atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
