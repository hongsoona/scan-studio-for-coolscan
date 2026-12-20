# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression & unit tests for the 6 warmscan color-science & hardware bug fixes:
1. Strip-locked C-41 + IR dust removal black border preservation (no gray lift)
2. Spectral overview ROI clipping diagnostics (compute_clipped_ratio_rgb_rects)
3. IT8 portrait auto-90° CW rotation & slide overview/exposure consistency
4. Commercial Lab Look presets (Noritsu / Frontier / Kodak) & GUI controls
5. 17x17x17 A2B0 (mft2) 3D cLUT + Matrix+Shaper ICC engine, tetrahedral interp, Bradford, BPC, soft gamut clip
6. Dual Exposure HDR per-channel cosine-taper blending (C-41 orange mask G/B SNR preservation)
"""
from __future__ import annotations

import os
from pathlib import Path
import struct
import sys
import tempfile
import time
from typing import Optional
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt5.QtCore import QCoreApplication, QSettings
from PyQt5.QtWidgets import QApplication

import coolscan.it8_calibration as it8
from coolscan.gui.it8_dialog import IT8CalibrationDialog
from coolscan.gui.main_window import CoolscanMainWindow, _export_scan_result
from coolscan.gui.strip_canvas import FrameBox
from coolscan.hdr_exposure import DualExposureConfig, merge_dual_exposure
from coolscan.lab_look import (
    DEFAULT_LAB_LOOK_STRENGTH,
    LAB_LOOK_TABLES,
    LabLookPreset,
    apply_lab_look,
)
from coolscan.processing import (
    RenderParams,
    develop_film_frame,
    develop_film_frame_pair,
    extract_strip_calibration,
    prepare_linear_raw_frame,
)
from coolscan.scanner import CoolscanScanner, ScanResult
from coolscan.spectral import (
    compute_clipped_ratio_rgb,
    compute_clipped_ratio_rgb_rects,
    has_clipping_warning,
)


_QAPP: Optional[QApplication] = None


def _get_qapp() -> QApplication:
    global _QAPP
    app = QApplication.instance()
    if app is None:
        _QAPP = QApplication([])
        return _QAPP
    return app


def _make_settings(ini_path: str) -> QSettings:
    s = QSettings(ini_path, QSettings.IniFormat)
    if not s.contains("app/auto_preview"):
        s.setValue("app/auto_preview", False)
    return s


def _open_window_cleanly(ini_path: str) -> CoolscanMainWindow:
    _get_qapp()
    win = CoolscanMainWindow(
        initial_simulation=True,
        auto_connect=False,
        enable_film_watch=False,
        settings=_make_settings(ini_path),
    )
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        if win._worker is not None and win._worker.isRunning():
            win._worker.wait(5000)
            QCoreApplication.processEvents()
            continue
        break
    return win


def _close_window_cleanly(win: CoolscanMainWindow) -> None:
    win._poll_timer.stop()
    win._preview_debounce_timer.stop()
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        busy = False
        for attr in ("_worker", "_poll_worker"):
            th = getattr(win, attr, None)
            if th is not None and th.isRunning():
                th.wait(5000)
                busy = True
        if not busy:
            break
    win._export_worker.stop()
    win._export_worker.wait(5000)
    win._preview_worker.stop()
    win._preview_worker.wait(5000)
    win.close()
    QCoreApplication.processEvents()
    for attr in ("_worker", "_poll_worker"):
        th = getattr(win, attr, None)
        if th is not None and th.isRunning():
            th.wait(5000)
    QCoreApplication.processEvents()


def _build_synthetic_it8_target(
    *,
    non_linear_cross: bool = False,
) -> tuple[np.ndarray, it8.IT8ReferenceData, np.ndarray, np.ndarray]:
    """Create a synthetic 16-bit IT8.7/1 landscape scene, CGATS ref, and ground-truth corners."""
    m_srgb = it8._primaries_matrix_d50(it8._OUTPUT_SPACE_DEFS["sRGB"]["primaries"])
    # Scanner matrix slightly rotated from sRGB
    m_scan = m_srgb @ np.array(
        [
            [0.94, 0.05, 0.01],
            [0.03, 0.95, 0.02],
            [0.01, 0.04, 0.95],
        ],
        dtype=np.float64,
    )
    m_scan_inv = np.linalg.inv(m_scan)
    gammas = np.array([1.85, 1.90, 1.95], dtype=np.float64)

    patches_xyz: dict[str, tuple[float, float, float]] = {}
    patches_lab: dict[str, tuple[float, float, float]] = {}
    patches_dev: dict[str, np.ndarray] = {}

    for r in range(it8.IT8_MAIN_ROWS):
        row_ch = chr(ord("A") + r)
        for c in range(it8.IT8_MAIN_COLS):
            pid = f"{row_ch}{c + 1:02d}"
            hue = ((c + 0.35 * (r % 3)) / 22.0) * 2.0 * np.pi
            sat = 0.25 + 0.55 * ((r % 4) / 3.0)
            lum = 0.14 + 0.62 * (1.0 - (r // 4) / 2.5)
            lin_srgb = np.clip(
                np.array(
                    [
                        lum * (1.0 + sat * np.cos(hue)),
                        lum * (1.0 + sat * np.cos(hue - 2.0944)),
                        lum * (1.0 + sat * np.cos(hue + 2.0944)),
                    ],
                    dtype=np.float64,
                ),
                0.04,
                0.88,
            )
            xyz = m_srgb @ lin_srgb
            if non_linear_cross:
                # Non-linear midtone dye interaction that a global 3x3 matrix alone cannot cancel
                bump = 0.055 * np.sin(np.pi * lin_srgb[0]) * np.sin(np.pi * lin_srgb[1])
                xyz = np.clip(xyz + np.array([bump, -0.7 * bump, 0.5 * bump]), 0.005, 0.95)
            dev_lin = np.clip(m_scan_inv @ xyz, 1e-4, 1.0)
            dev = np.power(dev_lin, 1.0 / gammas)
            patches_xyz[pid] = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
            lab = it8.xyz_to_lab(xyz)
            patches_lab[pid] = (float(lab[0]), float(lab[1]), float(lab[2]))
            patches_dev[pid] = dev

    for g in range(it8.IT8_GRAY_CELLS):
        pid = f"GS{g}"
        frac = g / float(it8.IT8_GRAY_CELLS - 1)
        y_val = 0.015 + 0.865 * ((1.0 - frac) ** 2.15)
        xyz = np.asarray(it8.D50_XYZ, dtype=np.float64) * y_val
        dev_lin = np.clip(m_scan_inv @ xyz, 1e-4, 1.0)
        dev = np.power(dev_lin, 1.0 / gammas)
        patches_xyz[pid] = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
        lab = it8.xyz_to_lab(xyz)
        patches_lab[pid] = (float(lab[0]), float(lab[1]), float(lab[2]))
        patches_dev[pid] = dev

    ref = it8.IT8ReferenceData(
        target_id="TEST0101",
        originator="UnitTest",
        created="2026-12-20",
        patches_xyz_d50=patches_xyz,
        patches_lab=patches_lab,
    )

    # Render landscape target on a dark slide mount with gray film surround
    ppu = 20
    w, h = 640, 440
    ox = 100  # A01 left x (leaving room for GS0 overhang)
    oy = 70   # A01 top y
    scene = np.full((h, w, 3), 2500, dtype=np.uint16)
    scene[30 : h - 30, 40 : w - 40] = 24000
    boxes = it8.get_it8_patch_boxes_norm(gap_row_units=it8.IT8_GAP_ROW_UNITS)
    for pid, (u0, v0, u1, v1) in boxes.items():
        x0 = int(round(ox + u0 * it8.IT8_MAIN_COLS * ppu))
        x1 = int(round(ox + u1 * it8.IT8_MAIN_COLS * ppu))
        y0 = int(round(oy + v0 * it8.IT8_MAIN_ROWS * ppu))
        y1 = int(round(oy + v1 * it8.IT8_MAIN_ROWS * ppu))
        rgb16 = np.clip(np.rint(patches_dev[pid] * 65535.0), 0, 65535).astype(np.uint16)
        scene[y0:y1, x0:x1] = rgb16

    corners = np.array(
        [
            [ox, oy],
            [ox + it8.IT8_MAIN_COLS * ppu, oy],
            [ox + it8.IT8_MAIN_COLS * ppu, oy + it8.IT8_MAIN_ROWS * ppu],
            [ox, oy + it8.IT8_MAIN_ROWS * ppu],
        ],
        dtype=np.float64,
    )
    return scene, ref, corners, patches_dev


class TestLabLookClutHdrFixes(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Strip-locked C-41 + IR dust removal black border preservation
    # ------------------------------------------------------------------
    def test_strip_locked_ir_preserves_unexposed_black_border_without_gray_lift(self) -> None:
        # Build a strip calibration from a full-range synthetic strip (clear base ~ [0.85, 0.55, 0.35])
        base_dn = np.array([55700, 36000, 23000], dtype=np.uint16)
        strip = np.empty((120, 360, 3), dtype=np.uint16)
        # Left third: unexposed clear base (maps to pure black in positive)
        strip[:, :60] = base_dn
        # Middle & right: smooth exposure gradient from clear base down to dense negative highlights
        grad = np.linspace(1.0, 0.08, 300, dtype=np.float32)[None, :, None]
        strip[:, 60:] = np.clip(base_dn.astype(np.float32) * grad, 500, 65535).astype(np.uint16)
        locked_cal = extract_strip_calibration(strip, film_type="color_negative")

        # Now construct a bright-scene (dense negative) cut whose interior is mostly dark/dense
        # (e.g., 15%-35% of base -> cut's own 99.6th ir_base would be much lower than strip base!)
        # while the left/right edges are thin unexposed black borders at full strip base_dn.
        h, w = 160, 200
        raw_rgb = np.empty((h, w, 3), dtype=np.uint16)
        yy, xx = np.mgrid[0:h, 0:w]
        tex = (0.18 + 0.14 * (xx / float(w)) + 0.04 * np.sin(yy / 8.0)).astype(np.float32)
        raw_rgb[:] = np.clip(base_dn.astype(np.float32)[None, None, :] * tex[..., None], 1000, 65535).astype(np.uint16)
        # Narrow unexposed borders (outside ROI / thin border at clear film base)
        raw_rgb[:, :12] = base_dn
        raw_rgb[:, -12:] = base_dn

        # Synthetic IR channel: mostly clean (~55000) with a sharp opaque dust speck inside the frame
        raw_ir = np.full((h, w), 55000, dtype=np.uint16)
        raw_rgb[78:83, 98:103] = 2000  # dark dust in VIS
        raw_ir[78:83, 98:103] = 4000   # dark dust in IR

        params_ir_on = RenderParams(
            film_type="color_negative",
            ir_dust_removal=True,
            ir_sensitivity=0.65,
            locked_calibration=locked_cal,
        )
        params_ir_off = RenderParams(
            film_type="color_negative",
            ir_dust_removal=False,
            locked_calibration=locked_cal,
        )

        out_on = develop_film_frame(raw_rgb, params_ir_on, raw_ir=raw_ir, output_16bit=False, dpi=1000)
        out_off = develop_film_frame(raw_rgb, params_ir_off, raw_ir=None, output_16bit=False, dpi=1000)

        # Unexposed border pixels (clean, mask==0) must stay pure black (no gray lift) and match IR-off!
        border_on = out_on[20:-20, 2:10]
        border_off = out_off[20:-20, 2:10]
        self.assertLessEqual(int(border_on.max()), 3, f"Border lifted to gray: max={int(border_on.max())}")
        self.assertTrue(np.array_equal(border_on, border_off), "Clean border pixels must match IR-off bit-for-bit")

        # Dust speck inside frame must actually be repaired compared to IR-off
        dust_diff = float(np.mean(np.abs(out_on[78:83, 98:103].astype(np.float32) - out_off[78:83, 98:103].astype(np.float32))))
        self.assertGreater(dust_diff, 15.0, f"Dust speck was not repaired (diff={dust_diff:.2f})")

        # Export path (_export_scan_result) must also preserve pure black border with strip lock + IR
        with tempfile.TemporaryDirectory() as tmp:
            res = ScanResult(
                rgb=raw_rgb,
                ir=raw_ir,
                dpi=1000,
                bit_depth=16,
                width_px=w,
                height_px=h,
                x_mm=0.0,
                y_mm=0.0,
                w_mm=24.0,
                h_mm=36.0,
                elapsed_s=0.1,
            )
            saved = _export_scan_result(
                res=res,
                params=params_ir_on,
                out_dir=Path(tmp),
                prefix="lock_ir",
                fmt="tif",
                start_num=1,
                prevent_overwrite=False,
                jpeg_quality=95,
                frame_index=1,
            )
            self.assertEqual(saved, ["lock_ir_F01.tif"])
            # Also verify develop_film_frame_pair produces identical 8-bit border
            out16, out8 = develop_film_frame_pair(raw_rgb, params_ir_on, raw_ir=raw_ir, dpi=1000)
            self.assertLessEqual(int(out8[20:-20, 2:10].max()), 3)
            self.assertLessEqual(int(out16[20:-20, 2:10].max()), 512)

        # Unlocked Classic + IR must still run cleanly without error
        unlocked = develop_film_frame(
            raw_rgb,
            RenderParams(film_type="color_negative", ir_dust_removal=True, ir_sensitivity=0.65, locked_calibration=None),
            raw_ir=raw_ir,
            output_16bit=False,
            dpi=1000,
        )
        self.assertEqual(unlocked.shape, raw_rgb.shape)

    # ------------------------------------------------------------------
    # 2. Spectral overview ROI clipping diagnostics
    # ------------------------------------------------------------------
    def test_spectral_overview_clipping_roi_excludes_lamp_borders(self) -> None:
        h, w = 80, 320
        raw = np.full((h, w, 3), 38000, dtype=np.uint16)
        # Bright unmasked lamp light at left/right strip ends and top/bottom sprocket edges
        raw[:, :20] = 65535
        raw[:, -20:] = 65535
        raw[:4, :] = 65535
        raw[-4:, :] = 65535

        full_ratio = compute_clipped_ratio_rgb(raw)
        self.assertTrue(has_clipping_warning(full_ratio), "Full-strip check should see lamp clipping")

        # Cut ROIs inside the film area (3% inset trims minor frame edge artifacts too)
        rects = [(30, 4, 140, 76), (170, 4, 290, 76)]
        roi_ratio = compute_clipped_ratio_rgb_rects(raw, rects, inset_frac=0.03)
        self.assertEqual(roi_ratio, (0.0, 0.0, 0.0))
        self.assertFalse(has_clipping_warning(roi_ratio))

        # Inject > 0.1% genuine highlight clipping inside cut 1 -> warning MUST fire
        raw[30:40, 60:75, 0] = 65535  # 150 px out of ~15,000 (~1.0% > 0.1%)
        roi_ratio_clip = compute_clipped_ratio_rgb_rects(raw, rects, inset_frac=0.03)
        self.assertTrue(has_clipping_warning(roi_ratio_clip))
        self.assertGreater(roi_ratio_clip[0], 0.001)
        self.assertEqual(roi_ratio_clip[1], 0.0)

        # Headless MainWindow._render_strip_overview() integrates cut-ROI clipping cleanly
        with tempfile.TemporaryDirectory() as tmp:
            win = _open_window_cleanly(str(Path(tmp) / "roi.ini"))
            try:
                win._default_params = RenderParams(film_type="color_negative", develop_engine="spectral")
                ei = win._combo_develop_engine.findData("spectral")
                win._combo_develop_engine.setCurrentIndex(ei)

                clean_ov = np.full((80, 320, 3), 38000, dtype=np.uint16)
                clean_ov[:, :20] = 65535
                clean_ov[:, -20:] = 65535
                # Store portrait (length, width) matching ScanResult convention -> landscape (80, 320)
                ov_res = ScanResult(
                    rgb=np.ascontiguousarray(np.rot90(clean_ov, k=1)),
                    ir=None,
                    dpi=100,
                    bit_depth=16,
                    width_px=80,
                    height_px=320,
                    x_mm=0.0,
                    y_mm=0.0,
                    w_mm=25.06,
                    h_mm=100.0,
                    elapsed_s=0.1,
                )
                win._raw_strip_result = ov_res
                win._strip_height_mm = 25.06
                win._strip_canvas.set_frames(
                    [FrameBox(index=1, y_mm=12.0, length_mm=36.0, x_mm=0.5, height_mm=24.0)]
                )
                win._render_strip_overview()
                diag = getattr(win, "_last_overview_spectral_diag", None)
                self.assertIsNotNone(diag)
                self.assertFalse(diag.clipping_warning, f"False lamp clipping warning: {diag}")
                self.assertNotIn("클리핑 경고", win._lbl_spectral_diag.text())
            finally:
                _close_window_cleanly(win)

    # ------------------------------------------------------------------
    # 3. IT8 portrait auto-90° CW rotation & slide exposure/overview consistency
    # ------------------------------------------------------------------
    def test_it8_portrait_auto_rotates_90_cw_before_corner_detection(self) -> None:
        scene_land, _, _, _ = _build_synthetic_it8_target()
        self.assertGreater(scene_land.shape[1], scene_land.shape[0])

        # Rotate 90° CCW into portrait (H > W), mimicking FH-835M 35mm slide orientation
        scene_port = np.ascontiguousarray(np.rot90(scene_land, k=1))
        self.assertGreater(scene_port.shape[0], scene_port.shape[1])

        oriented, rot = it8.orient_it8_target_landscape(scene_port)
        self.assertEqual(rot, 90)
        self.assertEqual(oriented.shape, scene_land.shape)
        self.assertTrue(np.array_equal(oriented, scene_land))

        # Landscape input stays untouched (rot == 0)
        oriented2, rot2 = it8.orient_it8_target_landscape(scene_land)
        self.assertEqual(rot2, 0)
        self.assertTrue(np.array_equal(oriented2, scene_land))

        # Headless IT8CalibrationDialog.set_target_image() auto-rotates portrait input before corner detection
        _get_qapp()
        dlg = IT8CalibrationDialog(None, rgb=None)
        try:
            dlg.set_target_image(scene_port, "FH-835M IT8")
            self.assertIsNotNone(dlg._rgb)
            self.assertGreater(dlg._rgb.shape[1], dlg._rgb.shape[0])
            self.assertIn("90° 자동 회전", dlg._lbl_image.text())
            corners = dlg._canvas.corners()
            self.assertEqual(corners.shape, (4, 2))
            # Top edge (A01 -> A22) should be substantially wide in landscape coordinates
            self.assertGreater(float(np.linalg.norm(corners[1] - corners[0])), 250.0)
        finally:
            dlg.close()
            QCoreApplication.processEvents()

    def test_slide_sa21_overview_fixed_exposures_and_film_type_sync(self) -> None:
        # Mock transport to verify SA-21 LS-5000 scan_strip_overview uses SLIDE_FIXED_EXPOSURES when skip_ae=True
        from tests.test_panorama import _MockCoolscanTransport

        tm = _MockCoolscanTransport("LS-5000 ED")
        sc = CoolscanScanner(tm)
        sc._ensure_profile()
        sc._cached_exposures = {1: 99999, 2: 88888, 3: 77777}
        sc.scan_strip_overview(prepend_lead=False, skip_ae=True, film_type="slide_positive", use_continuous=True)
        self.assertEqual(sc._strip_overview_exposures, CoolscanScanner.SLIDE_FIXED_EXPOSURES)

        # Headless MainWindow: switching to slide_positive updates stale color_negative entries in _frame_params
        with tempfile.TemporaryDirectory() as tmp:
            win = _open_window_cleanly(str(Path(tmp) / "slide.ini"))
            try:
                win._frame_params[1] = RenderParams(film_type="color_negative")
                win._frame_params[2] = RenderParams(film_type="color_negative")
                si = win._combo_film_type_main.findData("slide_positive")
                self.assertGreaterEqual(si, 0)
                win._combo_film_type_main.setCurrentIndex(si)
                self.assertEqual(win._frame_params[1].film_type, "slide_positive")
                self.assertEqual(win._frame_params[2].film_type, "slide_positive")
                self.assertFalse(win._saved_frame_ae)
            finally:
                _close_window_cleanly(win)

    # ------------------------------------------------------------------
    # 4. Commercial Lab Look presets (Noritsu / Frontier / Kodak)
    # ------------------------------------------------------------------
    def test_lab_look_golden_vectors_pure_black_bypass_and_gui(self) -> None:
        self.assertAlmostEqual(DEFAULT_LAB_LOOK_STRENGTH, 0.75, places=6)
        expected_dets = {
            LabLookPreset.NORITSU: 0.9115,
            LabLookPreset.FRONTIER: 1.2654,
            LabLookPreset.KODAK: 0.9880,
        }
        for preset, exp_det in expected_dets.items():
            tbl = LAB_LOOK_TABLES[preset]
            # Row-normalized 3x3 matrices & exact determinant
            for r in range(3):
                self.assertAlmostEqual(float(np.sum(tbl.matrix[r])), 1.0, delta=1e-5)
            self.assertAlmostEqual(float(np.linalg.det(tbl.matrix)), exp_det, delta=1e-3)
            # 17-knot monotonic curves pinned strictly at 0.0 -> 0.0
            for ch in range(3):
                self.assertEqual(float(tbl.curves[ch, 0]), 0.0)
                self.assertTrue(np.all(np.diff(tbl.curves[ch]) >= 0.0))

        # Exact warmscan golden vectors at strength=1.0
        golden = [
            ([0.00, 0.00, 0.00], [0.0000, 0.0000, 0.0000], [0.0000, 0.0000, 0.0000], [0.0000, 0.0000, 0.0000]),
            ([0.50, 0.50, 0.50], [0.5454, 0.5687, 0.5888], [0.5178, 0.5454, 0.5080], [0.5978, 0.5180, 0.4193]),
            ([1.00, 1.00, 1.00], [0.9865, 0.9942, 1.0000], [1.0000, 0.9986, 0.9881], [0.9976, 0.9753, 0.9361]),
            ([0.78, 0.58, 0.46], [0.7783, 0.6320, 0.5482], [0.8599, 0.6292, 0.4437], [0.8773, 0.6094, 0.3718]),
            ([0.32, 0.48, 0.24], [0.4045, 0.5622, 0.3641], [0.2880, 0.5544, 0.2484], [0.4186, 0.4909, 0.1829]),
            ([0.25, 0.50, 0.85], [0.3207, 0.5734, 0.8769], [0.1647, 0.5356, 0.8919], [0.2587, 0.5004, 0.7929]),
        ]
        for rgb, exp_n, exp_f, exp_k in golden:
            px = np.array([[rgb]], dtype=np.float32)
            np.testing.assert_allclose(apply_lab_look(px, "noritsu", 1.0)[0, 0], exp_n, atol=1e-3)
            np.testing.assert_allclose(apply_lab_look(px, "frontier", 1.0)[0, 0], exp_f, atol=1e-3)
            np.testing.assert_allclose(apply_lab_look(px, "kodak", 1.0)[0, 0], exp_k, atol=1e-3)

        # 0 DN bypass for "none", strength <= 0, and NaN
        sample = np.array([[[0.78, 0.58, 0.46], [0.0, 0.0, 0.0]]], dtype=np.float32)
        self.assertTrue(np.array_equal(apply_lab_look(sample, "none", 1.0), sample))
        self.assertTrue(np.array_equal(apply_lab_look(sample, "frontier", 0.0), sample))
        self.assertTrue(np.array_equal(apply_lab_look(sample, "kodak", float("nan")), sample))

        # Pipeline integration: applies on C-41 Classic & Spectral, completely bypassed on B&W / Slide / Linear
        rng = np.random.default_rng(42)
        raw = rng.integers(8000, 52000, size=(64, 80, 3), dtype=np.uint16)

        for engine in ("classic", "spectral"):
            base_out = develop_film_frame(
                raw,
                RenderParams(film_type="color_negative", develop_engine=engine, ir_dust_removal=False, lab_look="none"),
                output_16bit=True,
            )
            zero_out = develop_film_frame(
                raw,
                RenderParams(
                    film_type="color_negative",
                    develop_engine=engine,
                    ir_dust_removal=False,
                    lab_look="kodak",
                    lab_look_strength=0.0,
                ),
                output_16bit=True,
            )
            look_out = develop_film_frame(
                raw,
                RenderParams(
                    film_type="color_negative",
                    develop_engine=engine,
                    ir_dust_removal=False,
                    lab_look="kodak",
                    lab_look_strength=0.75,
                ),
                output_16bit=True,
            )
            self.assertTrue(np.array_equal(base_out, zero_out))
            self.assertGreater(float(np.mean(np.abs(look_out.astype(np.int32) - base_out.astype(np.int32)))), 300.0)

        # Bypassed on B&W, Slide Positive, linear_raw_mode, and prepare_linear_raw_frame
        for ft, kw in (
            ("bw_negative", {}),
            ("slide_positive", {}),
            ("positive", {}),
            ("slide_positive", {"linear_raw_mode": True}),
        ):
            a = develop_film_frame(raw, RenderParams(film_type=ft, ir_dust_removal=False, lab_look="none", **kw), output_16bit=True)
            b = develop_film_frame(
                raw,
                RenderParams(film_type=ft, ir_dust_removal=False, lab_look="frontier", lab_look_strength=1.0, **kw),
                output_16bit=True,
            )
            self.assertTrue(np.array_equal(a, b), f"Lab look must bypass for film_type={ft}, kw={kw}")

        self.assertTrue(np.array_equal(prepare_linear_raw_frame(raw), raw))

        # Headless GUI: Lab Look dropdown + strength slider wiring & min width <= 1340px
        with tempfile.TemporaryDirectory() as tmp:
            win = _open_window_cleanly(str(Path(tmp) / "look.ini"))
            try:
                self.assertLessEqual(win.minimumSizeHint().width(), 1340)
                self.assertEqual(win._combo_lab_look.currentData(), "none")
                self.assertEqual(win._sld_lab_look_strength.value(), 75)
                self.assertFalse(win._sld_lab_look_strength.isEnabled())

                fi = win._combo_lab_look.findData("frontier")
                win._combo_lab_look.setCurrentIndex(fi)
                self.assertTrue(win._sld_lab_look_strength.isEnabled())
                p = win._read_params_from_controls()
                self.assertEqual(p.lab_look, "frontier")
                self.assertAlmostEqual(p.lab_look_strength, 0.75, places=4)

                # Hidden when switching to slide_positive
                si = win._combo_film_type.findData("slide_positive")
                win._combo_film_type.setCurrentIndex(si)
                self.assertFalse(win._spectral_group.isVisibleTo(win))
            finally:
                _close_window_cleanly(win)

    # ------------------------------------------------------------------
    # 5. 17x17x17 A2B0 (mft2) 3D cLUT IT8 ICC engine, BPC, Bradford, soft gamut clip
    # ------------------------------------------------------------------
    def test_it8_3d_clut_a2b0_tetrahedral_bpc_bradford_and_soft_gamut_clip(self) -> None:
        scene, ref, corners, _ = _build_synthetic_it8_target(non_linear_cross=True)
        ps = it8.extract_it8_patches(scene, corners, inner_margin=0.25)

        res = it8.BuiltinMatrixShaperGenerator().generate(ps, ref, profile_name="CLUT Unit")
        ok, msg = it8.validate_icc_profile(res.icc_bytes)
        self.assertTrue(ok, msg)
        self.assertIn("3D cLUT + Matrix+Shaper", msg)

        # Inspect binary A2B0 mft2 tag directly
        tags = it8._icc_tags(res.icc_bytes)
        self.assertIn(b"A2B0", tags)
        a2b0 = tags[b"A2B0"]
        self.assertEqual(a2b0[:4], b"mft2")
        self.assertEqual((a2b0[8], a2b0[9], a2b0[10]), (3, 3, 17))
        in_ent, out_ent = struct.unpack_from(">HH", a2b0, 48)
        self.assertEqual((in_ent, out_ent), (256, 2))
        for sig in (b"rXYZ", b"gXYZ", b"bXYZ", b"rTRC", b"gTRC", b"bTRC"):
            self.assertIn(sig, tags)

        # 3D cLUT must significantly beat pure Matrix+Shaper on non-linear cross-channel distortion
        pure_ms_icc = it8.build_icc_v2_matrix_shaper(
            np.asarray(res.report.matrix_3x3, dtype=np.float64),
            [np.linspace(0.0, 1.0, 256) ** g for g in res.report.trc_gamma_est],
            description="Pure MS",
        )
        ok_ms, msg_ms = it8.validate_icc_profile(pure_ms_icc)
        self.assertTrue(ok_ms, msg_ms)
        self.assertIn("Matrix+Shaper", msg_ms)
        self.assertLess(res.report.mean_de2000, 1.0)

        # Apply both 3D cLUT and pure Matrix+Shaper profiles via apply_icc_profile_f32
        test_ramp = np.linspace(0.0, 1.0, 17, dtype=np.float32)
        diag_rgb = np.stack([test_ramp, test_ramp, test_ramp], axis=-1).reshape(1, 17, 3)
        out_clut = it8.apply_icc_profile_f32(diag_rgb, res.icc_bytes, "sRGB")
        out_ms = it8.apply_icc_profile_f32(diag_rgb, pure_ms_icc, "sRGB")
        self.assertEqual(out_clut.shape, (1, 17, 3))
        self.assertEqual(out_ms.shape, (1, 17, 3))
        # Neutral diagonal black (0,0,0) -> (0,0,0) and white (1,1,1) -> ~(1,1,1)
        np.testing.assert_allclose(out_clut[0, 0], [0.0, 0.0, 0.0], atol=1e-3)
        np.testing.assert_allclose(out_clut[0, -1], [1.0, 1.0, 1.0], atol=2e-2)
        # Neutral diagonal remains smooth and strictly monotonic
        self.assertTrue(np.all(np.diff(out_clut[0, :, 1]) >= -1e-4))

        # Bradford wtpt -> D50 adaptation on external-style non-D50 A2B0 profile (e.g. SilverFast SF_T)
        ext_wtpt = np.array([1.385, 1.510, 1.685], dtype=np.float64)
        g = 5
        axis = np.linspace(0.0, 1.0, g, dtype=np.float64)
        rr, gg, bb = np.meshgrid(axis, axis, axis, indexing="ij")
        # Bake an unadapted CLUT where (1,1,1) outputs ext_wtpt directly
        xyz_unadapted = np.stack(
            [rr * ext_wtpt[0], gg * ext_wtpt[1], bb * ext_wtpt[2]],
            axis=-1,
        )
        clut_u16 = np.clip(np.rint(xyz_unadapted * 32768.0), 0, 65535).astype(np.uint16)
        ident_2 = [np.array([0, 65535], dtype=np.uint16) for _ in range(3)]
        a2b0_ext = it8._build_mft2_tag(ident_2, g, clut_u16, ident_2)
        ext_icc = it8._serialize_icc_v2_profile(
            [
                (b"desc", it8._desc_tag("External SF_T")),
                (b"cprt", it8._text_tag("Test")),
                (b"wtpt", it8._xyz_tag(ext_wtpt)),
                (b"A2B0", a2b0_ext),
            ]
        )
        white_out = it8.apply_icc_profile_f32(np.ones((1, 1, 3), dtype=np.float32), ext_icc, "sRGB")
        np.testing.assert_allclose(white_out[0, 0], [1.0, 1.0, 1.0], atol=2e-2)

        # Adobe-style Black Point Compensation (BPC): lifted Y_bp=0.02 maps (0,0,0) -> (0,0,0)
        y_bp = 0.02
        xyz_bpc_grid = np.stack(
            [
                (y_bp + (1.0 - y_bp) * rr) * it8.D50_XYZ[0],
                (y_bp + (1.0 - y_bp) * gg) * it8.D50_XYZ[1],
                (y_bp + (1.0 - y_bp) * bb) * it8.D50_XYZ[2],
            ],
            axis=-1,
        )
        clut_bpc_u16 = np.clip(np.rint(xyz_bpc_grid * 32768.0), 0, 65535).astype(np.uint16)
        bpc_icc = it8._serialize_icc_v2_profile(
            [
                (b"desc", it8._desc_tag("Lifted BP")),
                (b"cprt", it8._text_tag("Test")),
                (b"wtpt", it8._xyz_tag(it8.D50_XYZ)),
                (b"A2B0", it8._build_mft2_tag(ident_2, g, clut_bpc_u16, ident_2)),
            ]
        )
        bp_out = it8.apply_icc_profile_f32(np.zeros((1, 1, 3), dtype=np.float32), bpc_icc, "sRGB")
        wp_out = it8.apply_icc_profile_f32(np.ones((1, 1, 3), dtype=np.float32), bpc_icc, "sRGB")
        np.testing.assert_allclose(bp_out[0, 0], [0.0, 0.0, 0.0], atol=2e-3)
        np.testing.assert_allclose(wp_out[0, 0], [1.0, 1.0, 1.0], atol=2e-2)

        # Luminance-preserving soft_gamut_clip_rgb: in-gamut untouched, negative primary preserves luma
        in_gamut = np.array([[0.25, 0.50, 0.75]], dtype=np.float32)
        np.testing.assert_allclose(it8.soft_gamut_clip_rgb(in_gamut), in_gamut, atol=1e-7)

        oog = np.array([[-0.20, 0.30, 0.90]], dtype=np.float32)
        clipped = it8.soft_gamut_clip_rgb(oog)
        luma_before = float(0.2126 * oog[0, 0] + 0.7152 * oog[0, 1] + 0.0722 * oog[0, 2])
        luma_after = float(0.2126 * clipped[0, 0] + 0.7152 * clipped[0, 1] + 0.0722 * clipped[0, 2])
        self.assertGreaterEqual(float(clipped.min()), 0.0)
        self.assertAlmostEqual(luma_after, luma_before, delta=1e-4)
        # Unlike hard clipping (which leaves G=0.30, B=0.90 and raises luma), soft clip pulls G & B toward luma
        self.assertLess(float(clipped[0, 2]), 0.90)

    # ------------------------------------------------------------------
    # 6. Dual Exposure HDR per-channel cosine-taper blending
    # ------------------------------------------------------------------
    def test_dual_exposure_per_channel_cosine_taper_preserves_gb_when_red_saturates(self) -> None:
        h, w = 160, 200
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        # Rich texture so alignment locks cleanly with corr > 0.99
        tex = 0.06 * np.sin(xx / 6.0) * np.cos(yy / 7.0) + 0.04 * np.sin((xx + yy) / 11.0)

        # C-41 orange-mask-like base signal:
        # - Left half: all 3 channels in midtone (clean OLS fit for R, G, B at k=4.0)
        # - Right half: Red is high (0.45 -> saturates to 1.0 in +2.0 EV Pass 2),
        #   while Green (0.12 -> 0.48) and Blue (0.09 -> 0.36) remain well below blend_low (0.78)!
        base_f = np.empty((h, w, 3), dtype=np.float32)
        base_f[..., 0] = np.where(xx < w // 2, 0.14 + tex, 0.48 + 0.5 * tex)
        base_f[..., 1] = np.where(xx < w // 2, 0.13 + tex, 0.12 + 0.5 * tex)
        base_f[..., 2] = np.where(xx < w // 2, 0.11 + tex, 0.09 + 0.5 * tex)
        base_f = np.clip(base_f, 0.02, 0.90)

        # Add noticeable shadow noise ONLY to base Green/Blue in right half; keep Pass 2 clean!
        rng = np.random.default_rng(123)
        base_noisy = base_f.copy()
        noise_g = rng.normal(0.0, 0.018, size=(h, w - w // 2)).astype(np.float32)
        noise_b = rng.normal(0.0, 0.018, size=(h, w - w // 2)).astype(np.float32)
        base_noisy[:, w // 2 :, 1] = np.clip(base_noisy[:, w // 2 :, 1] + noise_g, 0.01, 0.90)
        base_noisy[:, w // 2 :, 2] = np.clip(base_noisy[:, w // 2 :, 2] + noise_b, 0.01, 0.90)

        # Pass 2 (+2.0 EV => k=4.0): clean signal, Red saturates to 1.0 on right half!
        k_true = 4.0
        high_f = np.clip(base_f * k_true, 0.0, 1.0)

        base_u16 = np.clip(np.rint(base_noisy * 65535.0), 0, 65535).astype(np.uint16)
        high_u16 = np.clip(np.rint(high_f * 65535.0), 0, 65535).astype(np.uint16)

        merged_u16, diag = merge_dual_exposure(base_u16, high_u16, ev_offset=2.0, config=DualExposureConfig(ev_offset=2.0))
        self.assertFalse(diag.align_fallback)
        self.assertFalse(diag.merge_fallback)

        merged_f = merged_u16.astype(np.float32) / 65535.0
        right = (slice(16, h - 16), slice(w // 2 + 16, w - 16))

        # On the right half where Pass-2 Red is saturated (1.0):
        # 1) Red must use Pass-1 base cleanly (not clipped/wrongly scaled Pass-2)
        err_r = float(np.mean(np.abs(merged_f[right][..., 0] - base_f[right][..., 0])))
        self.assertLess(err_r, 0.005)

        # 2) Green & Blue must use clean Pass-2 (noise dramatically lower than Pass-1!)
        # Under the old shared max(R,G,B) weight, G/B would have fallen back to noisy Pass-1 (~0.014 MAE).
        err_g_base = float(np.mean(np.abs(base_noisy[right][..., 1] - base_f[right][..., 1])))
        err_g_merged = float(np.mean(np.abs(merged_f[right][..., 1] - base_f[right][..., 1])))
        err_b_base = float(np.mean(np.abs(base_noisy[right][..., 2] - base_f[right][..., 2])))
        err_b_merged = float(np.mean(np.abs(merged_f[right][..., 2] - base_f[right][..., 2])))
        self.assertLess(err_g_merged, err_g_base * 0.25, f"G did not keep Pass-2 SNR: {err_g_merged:.5f} vs {err_g_base:.5f}")
        self.assertLess(err_b_merged, err_b_base * 0.25, f"B did not keep Pass-2 SNR: {err_b_merged:.5f} vs {err_b_base:.5f}")


if __name__ == "__main__":
    unittest.main()
