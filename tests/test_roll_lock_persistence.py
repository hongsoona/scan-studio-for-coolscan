# SPDX-License-Identifier: GPL-3.0-or-later
"""Headless GUI & integration tests for roll-level lock persistence, LS-5000 speed UI, and Spectral modes."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt5.QtCore import QCoreApplication, QEvent, QPoint, QSettings, Qt
from PyQt5.QtGui import QImage, QKeyEvent, QMouseEvent
from PyQt5.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coolscan import (
    RenderParams,
    SimulatedCoolscanScanner,
    adapt_locked_calibration_for_exposures,
)
from coolscan.gui.main_window import (
    CoolscanMainWindow,
    ScanWorker,
    _export_scan_result,
    _map_display_to_raw_xy,
)
from coolscan.gui.strip_canvas import FrameBox, StripCanvasWidget
from coolscan.scanner import ScanResult


def _make_settings(ini_path: str) -> QSettings:
    s = QSettings(ini_path, QSettings.IniFormat)
    if not s.contains("app/auto_preview"):
        s.setValue("app/auto_preview", False)
    return s


def _wait_window_ready(win: CoolscanMainWindow) -> None:
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        if win._worker is not None and win._worker.isRunning():
            win._worker.wait(5000)
            QCoreApplication.processEvents()
            continue
        break
    if win._is_busy:
        win._set_busy(False)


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


def _make_strip_scan(rgb_landscape: np.ndarray, exposures: dict[int, int]) -> ScanResult:
    """Wrap landscape (H=X, W=Y, 3) strip array in scanner-native (Y, X, 3) layout."""
    raw_rgb = np.ascontiguousarray(np.transpose(rgb_landscape, (1, 0, 2)))
    return ScanResult(
        rgb=raw_rgb,
        ir=None,
        dpi=97,
        bit_depth=16 if raw_rgb.dtype == np.uint16 else 8,
        width_px=int(raw_rgb.shape[1]),
        height_px=int(raw_rgb.shape[0]),
        x_mm=0.0,
        y_mm=0.0,
        w_mm=25.06,
        h_mm=232.0,
        exposures=dict(exposures),
    )


class TestRollLockPersistenceAndUi(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    # 1) Roll-level lock persistence across eject, new strip, ScanWorker forwarding, session-only, MA-21
    def test_roll_lock_persistence_across_eject_new_strip_scan_worker_and_ma21(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "roll_lock.ini")
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=_make_settings(ini_path),
            )
            try:
                _wait_window_ready(win)
                self.assertFalse(win._persist_strip_lock)
                self.assertFalse(win._chk_persist_strip_lock.isChecked())

                # Enable strip lock + roll-lock persistence with explicit locked calibration/exposures/spectral base
                win._chk_lock_strip_color.setChecked(True)
                self.assertTrue(win._chk_persist_strip_lock.isEnabled())
                win._chk_persist_strip_lock.setChecked(True)
                self.assertTrue(win._persist_strip_lock)

                persisted_cal = {
                    "film_type": "color_negative",
                    "base_rgb_norm": [0.71, 0.35, 0.19],
                    "d_lo": [0.05, 0.05, 0.05],
                    "d_hi": [0.85, 0.85, 0.85],
                }
                persisted_exp = {1: 92000, 2: 124000, 3: 151000}
                persisted_spec_base = (0.70, 0.34, 0.18)
                win._strip_locked_cal = dict(persisted_cal)
                win._strip_locked_exposures = dict(persisted_exp)
                win._strip_locked_spectral_base_rgb = persisted_spec_base

                # Simulate film eject -> _clear_film_session_state() preserves ALL persisted roll-lock values
                win._clear_film_session_state()
                self.assertTrue(win._is_strip_color_locked())
                self.assertTrue(win._persist_strip_lock)
                self.assertEqual(win._strip_locked_cal, persisted_cal)
                self.assertEqual(win._strip_locked_exposures, persisted_exp)
                self.assertEqual(win._strip_locked_spectral_base_rgb, persisted_spec_base)

                # Simulate a brand-new strip arriving with different pixels & different exposures
                new_strip_rgb = np.full((60, 240, 3), 18000, dtype=np.uint16)
                new_strip_res = _make_strip_scan(new_strip_rgb, exposures={1: 45000, 2: 55000, 3: 65000})
                win._raw_strip_result = new_strip_res
                win._render_strip_overview()
                # Persisted values must NOT be overwritten by the new strip!
                self.assertEqual(win._strip_locked_cal, persisted_cal)
                self.assertEqual(win._strip_locked_exposures, persisted_exp)
                self.assertEqual(win._strip_locked_spectral_base_rgb, persisted_spec_base)

                # _gather_scan_cfg() & ScanWorker forward persisted locked_exposures + lock_exposure=True -> skip_ae=True
                cfg = win._gather_scan_cfg()
                self.assertTrue(cfg["lock_exposure"])
                self.assertEqual(cfg.get("locked_exposures"), persisted_exp)

                seen_calls: list[dict] = []

                class _SpyScanner:
                    supports_multisampling = True
                    max_x_mm = 25.06
                    strip_length_mm = 232.0
                    profile = SimpleNamespace(model_key="LS-5000", max_bits=16, min_x_dpi=100)

                    def display_adapter_name(self) -> str:
                        return "SA-21"

                    def scan_window(self, x_mm, y_mm, w_mm, h_mm, **kw):
                        seen_calls.append(dict(kw))
                        return ScanResult(
                            rgb=np.full((24, 16, 3), 18000, dtype=np.uint16),
                            ir=None, dpi=400, bit_depth=16, width_px=16, height_px=24,
                            x_mm=x_mm, y_mm=y_mm, w_mm=w_mm, h_mm=h_mm,
                            exposures=dict(kw.get("locked_exposures") or {}),
                        )

                box = FrameBox(index=1, y_mm=2.0, length_mm=36.0, x_mm=0.53, height_mm=24.0)
                w_batch = ScanWorker(_SpyScanner(), "scan_frames", frames=[box], scan_cfg=cfg)
                w_batch.run()
                w_prev = ScanWorker(_SpyScanner(), "preview_frame", frames=[box], scan_cfg=cfg)
                w_prev.run()
                self.assertEqual(len(seen_calls), 2)
                for call_kw in seen_calls:
                    self.assertTrue(call_kw["skip_ae"])
                    self.assertEqual(call_kw["locked_exposures"], persisted_exp)

                # Save settings while _persist_strip_lock=True -> must NOT be saved to QSettings
                win._save_settings()
                win._settings.sync()

                # Turning OFF _chk_persist_strip_lock releases persistence
                win._chk_persist_strip_lock.setChecked(False)
                self.assertFalse(win._persist_strip_lock)

                # Re-enable, then turning OFF strip lock also clears persistence
                win._chk_persist_strip_lock.setChecked(True)
                self.assertTrue(win._persist_strip_lock)
                win._chk_lock_strip_color.setChecked(False)
                self.assertFalse(win._persist_strip_lock)
                self.assertFalse(win._chk_persist_strip_lock.isChecked())
                self.assertFalse(win._chk_persist_strip_lock.isEnabled())

                # MA-21 adapter disables _chk_persist_strip_lock even if strip lock was checked
                win._chk_lock_strip_color.setChecked(True)
                win.sim_scanner = SimulatedCoolscanScanner(adapter_model="MA-21")
                win._sync_ma21_ui(auto_apply_preset=False)
                self.assertFalse(win._chk_persist_strip_lock.isEnabled())
            finally:
                _close_window_cleanly(win)

            # Fresh MainWindow reload: _persist_strip_lock is ALWAYS False (session-only)
            win2 = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=_make_settings(ini_path),
            )
            try:
                _wait_window_ready(win2)
                self.assertFalse(win2._persist_strip_lock)
                self.assertFalse(win2._chk_persist_strip_lock.isChecked())
            finally:
                _close_window_cleanly(win2)

    # 2) Exposure mismatch adaptation (< 3% unchanged, >= 3% scaled + clamped, _effective_frame_params_lock priority)
    def test_exposure_mismatch_adaptation_and_effective_frame_params_lock(self) -> None:
        cal_orig = {"film_type": "color_negative", "base_rgb_norm": [0.60, 0.30, 0.20]}
        sb_orig = (0.60, 0.30, 0.20)
        base_exp = {1: 100000, 2: 100000, 3: 100000}

        # < 3% mismatch -> unchanged
        c_small, sb_small = adapt_locked_calibration_for_exposures(
            cal_orig, sb_orig, base_exp, {1: 102500, 2: 98000, 3: 101500}
        )
        assert c_small is not None and sb_small is not None
        np.testing.assert_allclose(c_small["base_rgb_norm"], [0.60, 0.30, 0.20], atol=1e-6)
        np.testing.assert_allclose(sb_small, sb_orig, atol=1e-6)

        # >= 3% mismatch -> scales both without mutating caller dict/tuple
        c_scaled, sb_scaled = adapt_locked_calibration_for_exposures(
            cal_orig, sb_orig, base_exp, {1: 200000, 2: 50000, 3: 100000}
        )
        assert c_scaled is not None and sb_scaled is not None
        self.assertEqual(cal_orig["base_rgb_norm"], [0.60, 0.30, 0.20])
        np.testing.assert_allclose(c_scaled["base_rgb_norm"], [1.20, 0.15, 0.20], atol=1e-6)
        np.testing.assert_allclose(sb_scaled, (1.20, 0.15, 0.20), atol=1e-6)

        # Extreme ratios clamped cleanly to ratio ∈ [0.05, 20.0] and base ∈ [1e-4, 4.0]
        c_ext, sb_ext = adapt_locked_calibration_for_exposures(
            {"base_rgb_norm": [0.10, 0.50, 0.50]},
            (0.10, 0.50, 0.50),
            base_exp,
            {1: 10_000_000, 2: 100, 3: 10_000_000},
        )
        assert c_ext is not None and sb_ext is not None
        # ch1: 0.10 * clamp(100, 20) = 2.0; ch2: 0.50 * clamp(0.001, 0.05) = 0.025; ch3: clamp(0.50 * 20, 4.0) = 4.0
        np.testing.assert_allclose(c_ext["base_rgb_norm"], [2.0, 0.025, 4.0], atol=1e-6)
        np.testing.assert_allclose(sb_ext, (2.0, 0.025, 4.0), atol=1e-6)

        # MainWindow._effective_frame_params_lock() prefers _strip_locked_exposures, falls back to _raw_strip_result.exposures
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "exp_adapt.ini")
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=_make_settings(ini_path),
            )
            try:
                _wait_window_ready(win)
                win._chk_lock_strip_color.setChecked(True)
                win._strip_locked_cal = dict(cal_orig)
                win._strip_locked_spectral_base_rgb = sb_orig
                win._strip_locked_exposures = {1: 100000, 2: 100000, 3: 100000}
                win._raw_strip_result = _make_strip_scan(
                    np.full((40, 80, 3), 20000, dtype=np.uint16),
                    exposures={1: 50000, 2: 50000, 3: 50000},
                )
                frame_res = ScanResult(
                    rgb=np.full((40, 40, 3), 20000, dtype=np.uint16), ir=None,
                    dpi=400, bit_depth=16, width_px=40, height_px=40,
                    x_mm=0.0, y_mm=0.0, w_mm=24.0, h_mm=36.0,
                    exposures={1: 150000, 2: 100000, 3: 50000},
                )
                base_p = RenderParams(film_type="color_negative", develop_engine="spectral")

                # Prefers _strip_locked_exposures (100k -> 150k/100k/50k = 1.5x / 1.0x / 0.5x)
                eff1 = win._effective_frame_params_lock(base_p, frame_res)
                assert eff1.locked_calibration is not None and eff1.spectral_base_rgb_override is not None
                np.testing.assert_allclose(eff1.locked_calibration["base_rgb_norm"], [0.90, 0.30, 0.10], atol=1e-6)
                np.testing.assert_allclose(eff1.spectral_base_rgb_override, (0.90, 0.30, 0.10), atol=1e-6)

                # Fallback to _raw_strip_result.exposures (50k -> 150k/100k/50k = 3.0x / 2.0x / 1.0x) when locked_exp is None
                win._strip_locked_exposures = None
                eff2 = win._effective_frame_params_lock(base_p, frame_res)
                assert eff2.locked_calibration is not None and eff2.spectral_base_rgb_override is not None
                np.testing.assert_allclose(eff2.locked_calibration["base_rgb_norm"], [1.80, 0.60, 0.20], atol=1e-6)
                np.testing.assert_allclose(eff2.spectral_base_rgb_override, (1.80, 0.60, 0.20), atol=1e-6)
            finally:
                _close_window_cleanly(win)

    # 3) Headless GUI: LS-5000 vs LS-50/LS-4000/LS-9000 Scan Speed UI & QSettings
    def test_ls5000_vs_other_models_scan_speed_ui_and_qsettings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "scan_speed.ini")
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=_make_settings(ini_path),
            )
            try:
                _wait_window_ready(win)
                # Default is True (고속 2-Line CCD)
                self.assertTrue(bool(win._combo_scan_speed.currentData()))

                # Switch active scanner profile across all 4 Coolscan models
                for model_key, should_show in (
                    ("LS-5000", True),
                    ("LS-50", False),
                    ("LS-4000", False),
                    ("LS-9000", False),
                ):
                    win.sim_scanner.profile = SimpleNamespace(model_key=model_key, max_bits=16)
                    win._update_scan_speed_ui()
                    self.assertEqual(not win._combo_scan_speed.isHidden(), should_show, model_key)
                    if should_show:
                        self.assertTrue(win._combo_scan_speed.isEnabled())

                # Back to LS-5000: toggle to False (일반 1-Line), verify _gather_scan_cfg & QSettings save
                win.sim_scanner.profile = SimpleNamespace(model_key="LS-5000", max_bits=16)
                win._update_scan_speed_ui()
                idx_false = win._combo_scan_speed.findData(False)
                self.assertGreaterEqual(idx_false, 0)
                win._combo_scan_speed.setCurrentIndex(idx_false)
                self.assertFalse(bool(win._gather_scan_cfg()["fast_scan"]))
                win._save_settings()
                win._settings.sync()
            finally:
                _close_window_cleanly(win)

            self.assertFalse(QSettings(ini_path, QSettings.IniFormat).value("scan/ls5000_fast_scan", True, type=bool))

            # Reload restores False
            win2 = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=_make_settings(ini_path),
            )
            try:
                _wait_window_ready(win2)
                self.assertFalse(bool(win2._combo_scan_speed.currentData()))
                self.assertFalse(bool(win2._gather_scan_cfg()["fast_scan"]))
            finally:
                _close_window_cleanly(win2)

    # 4) Headless GUI: Overview eyedropper + per-cut vs strip-lock Spectral modes + _map_display_to_raw_xy
    def test_overview_eyedropper_and_per_cut_vs_strip_lock_spectral_modes(self) -> None:
        # 4a) StripCanvasWidget eyedropper mode: hides cut boxes, left-click emits (nx, ny), right-click/ESC cancel
        canvas = StripCanvasWidget()
        canvas.resize(640, 220)
        canvas.set_strip_image(np.full((60, 240, 3), 120, dtype=np.uint8), length_mm=232.0, height_mm=25.06)
        canvas.set_frames([FrameBox(index=1, y_mm=4.0, length_mm=36.0, x_mm=0.5, height_mm=24.0)], select_idx=0)

        def _render_canvas_rgb() -> np.ndarray:
            qimg = QImage(canvas.size(), QImage.Format_RGB888)
            qimg.fill(Qt.black)
            canvas.render(qimg)
            ptr = qimg.bits()
            ptr.setsize(qimg.byteCount())
            return np.frombuffer(ptr, dtype=np.uint8).reshape(qimg.height(), qimg.width(), 3).copy()

        img_with_boxes = _render_canvas_rgb()
        canvas.set_eyedropper_mode(True)
        self.assertTrue(canvas.is_eyedropper_mode())
        img_eyedropper = _render_canvas_rgb()
        # Cut boxes hidden in eyedropper mode -> rendered pixels differ cleanly
        self.assertFalse(np.array_equal(img_with_boxes, img_eyedropper))

        clicked: list[tuple[float, float]] = []
        cancelled: list[bool] = []
        canvas.eyedropper_clicked.connect(lambda nx, ny: clicked.append((float(nx), float(ny))))
        canvas.eyedropper_cancelled.connect(lambda: cancelled.append(True))

        # Left-click center of strip rect -> exits eyedropper mode & emits normalized (nx, ny) near (0.5, 0.5)
        sr = canvas._strip_rect()
        center = QPoint(int(round(sr.center().x())), int(round(sr.center().y())))
        ev_left = QMouseEvent(QEvent.MouseButtonPress, center, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        canvas.mousePressEvent(ev_left)
        self.assertFalse(canvas.is_eyedropper_mode())
        self.assertEqual(len(clicked), 1)
        self.assertAlmostEqual(clicked[0][0], 0.5, delta=0.05)
        self.assertAlmostEqual(clicked[0][1], 0.5, delta=0.05)

        # Right-click cancels & restores normal mode
        canvas.set_eyedropper_mode(True)
        ev_right = QMouseEvent(QEvent.MouseButtonPress, center, Qt.RightButton, Qt.RightButton, Qt.NoModifier)
        canvas.mousePressEvent(ev_right)
        self.assertFalse(canvas.is_eyedropper_mode())
        self.assertEqual(len(cancelled), 1)

        # Escape key cancels & restores normal mode
        canvas.set_eyedropper_mode(True)
        ev_esc = QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
        canvas.keyPressEvent(ev_esc)
        self.assertFalse(canvas.is_eyedropper_mode())
        self.assertEqual(len(cancelled), 2)
        canvas.close()

        # 4b) _map_display_to_raw_xy exact inverse across all 8 rotation x flip orientations
        raw_h, raw_w = 40, 60
        marker_raw = np.zeros((raw_h, raw_w), dtype=np.int32)
        marker_raw[11, 23] = 1
        for rot in (0, 90, 180, 270):
            for flip in (False, True):
                disp = marker_raw.copy()
                if rot == 90:
                    disp = np.rot90(disp, k=3)
                elif rot == 180:
                    disp = np.rot90(disp, k=2)
                elif rot == 270:
                    disp = np.rot90(disp, k=1)
                if flip:
                    disp = np.fliplr(disp)
                iy, ix = np.argwhere(disp == 1)[0]
                rx, ry = _map_display_to_raw_xy(int(ix), int(iy), raw_h, raw_w, rot, flip)
                self.assertEqual((int(round(rx)), int(round(ry))), (23, 11), f"rot={rot} flip={flip}")

        # 4c) End-to-end overview eyedropper + strip-lock Spectral propagation + per-cut isolation + reset sliders
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "spectral_ui.ini")
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=_make_settings(ini_path),
            )
            try:
                _wait_window_ready(win)
                win._chk_auto_save.setChecked(False)
                self.assertLessEqual(win.minimumSizeHint().width(), 1340)

                # Feed a synthetic strip with a known clean base patch + dust/hot outliers at center (nx=0.5, ny=0.5)
                strip_raw = np.full((60, 200, 3), 24000, dtype=np.uint16)
                target_rgb = np.array([45875, 26214, 16384], dtype=np.uint16)  # ~ (0.70, 0.40, 0.25)
                strip_raw[20:42, 88:112] = target_rgb
                strip_raw[30, 100] = 0
                strip_raw[31, 101] = 65535
                strip_res = _make_strip_scan(strip_raw, exposures={1: 100000, 2: 100000, 3: 100000})
                win._raw_strip_result = strip_res
                win._chk_lock_strip_color.setChecked(True)
                win._combo_develop_engine.setCurrentIndex(win._combo_develop_engine.findData("spectral"))
                win._combo_spectral_preset.setCurrentIndex(win._combo_spectral_preset.findData("portra_neutral"))
                win._render_strip_overview()

                # Trigger overview eyedropper click at center -> 10%-trimmed circular mean rejects dust & hot pixel
                win._on_strip_eyedropper_clicked(0.5, 0.5)
                self.assertIsNotNone(win._strip_locked_spectral_base_rgb)
                assert win._strip_locked_spectral_base_rgb is not None
                exp_base = tuple(float(v) / 65535.0 for v in target_rgb)
                np.testing.assert_allclose(win._strip_locked_spectral_base_rgb, exp_base, atol=1e-4)

                # Strip-shared Spectral settings + sampled base propagate cleanly to _effective_frame_params_lock & export
                eff = win._effective_frame_params_lock(RenderParams(film_type="color_negative"))
                self.assertEqual(eff.develop_engine, "spectral")
                self.assertEqual(eff.spectral_preset, "portra_neutral")
                assert eff.spectral_base_rgb_override is not None
                np.testing.assert_allclose(eff.spectral_base_rgb_override, exp_base, atol=1e-4)

                exp_dir = Path(tmp) / "spec_export"
                frame_raw = np.ascontiguousarray(np.transpose(strip_raw[:, :80], (1, 0, 2)))
                frame_res = ScanResult(
                    rgb=frame_raw, ir=None, dpi=400, bit_depth=16,
                    width_px=int(frame_raw.shape[1]), height_px=int(frame_raw.shape[0]),
                    x_mm=0.0, y_mm=0.0, w_mm=24.0, h_mm=36.0,
                )
                saved = _export_scan_result(
                    res=frame_res,
                    params=eff,
                    out_dir=exp_dir,
                    prefix="spec",
                    fmt="jpg",
                    start_num=1,
                    prevent_overwrite=False,
                    jpeg_quality=92,
                    frame_index=1,
                )
                self.assertEqual(saved, ["spec_F01.jpg"])
                self.assertTrue((exp_dir / "spec_F01.jpg").is_file())

                # Per-cut mode (strip lock OFF): two cuts hold independent develop_engine, preset, base override
                win._chk_lock_strip_color.setChecked(False)
                p1 = RenderParams(
                    film_type="color_negative",
                    exposure_ev=0.8,
                    contrast=1.3,
                    saturation=1.2,
                    develop_engine="spectral",
                    spectral_preset="fuji_cool",
                    spectral_base_rgb_override=(0.68, 0.36, 0.21),
                )
                p2 = RenderParams(
                    film_type="color_negative",
                    develop_engine="classic",
                    spectral_preset="generic_c41",
                    spectral_base_rgb_override=None,
                )
                win._frame_params[1] = p1
                win._frame_params[2] = p2
                win._combo_dev_frame.clear()
                win._combo_dev_frame.addItem("F1", 1)
                win._combo_dev_frame.addItem("F2", 2)
                win._combo_dev_frame.setCurrentIndex(0)
                win._sync_dev_controls_from_params(p1)

                # _on_reset_sliders() resets ONLY the 8 classic sliders, preserving Spectral engine/preset/base override
                win._on_reset_sliders()
                p1_after = win._frame_params[1]
                self.assertAlmostEqual(p1_after.exposure_ev, RenderParams().exposure_ev, places=6)
                self.assertAlmostEqual(p1_after.contrast, RenderParams().contrast, places=6)
                self.assertAlmostEqual(p1_after.saturation, 1.0, places=6)
                self.assertEqual(p1_after.develop_engine, "spectral")
                self.assertEqual(p1_after.spectral_preset, "fuji_cool")
                self.assertEqual(p1_after.spectral_base_rgb_override, (0.68, 0.36, 0.21))
                # Cut 2 remains completely independent
                self.assertEqual(win._frame_params[2].develop_engine, "classic")
                self.assertEqual(win._frame_params[2].spectral_preset, "generic_c41")
                self.assertIsNone(win._frame_params[2].spectral_base_rgb_override)
            finally:
                _close_window_cleanly(win)


if __name__ == "__main__":
    unittest.main(verbosity=2)
