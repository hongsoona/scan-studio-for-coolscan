# SPDX-License-Identifier: GPL-3.0-or-later
"""Mocked-hardware tests for SA-30 (SA-30-modded SA-21) roll film section stepping and feed-scale calibration."""
from __future__ import annotations

import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt5.QtCore import QSettings
from PyQt5.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from coolscan import CoolscanScanner
from coolscan.gui.main_window import CoolscanMainWindow
from coolscan.sense_codes import SenseInfo, decode_sense
from coolscan.transport import ScannerTransport
from test_panorama import _MockCoolscanTransport, _ok_sense

MUD_PER_MM = 4000.0 / 25.4


class _RollFeederMock(_MockCoolscanTransport):
    """SA-21 mock whose VPD 0xC1 reports N addressable frames (40 = SA-30 mode) and optional film physics."""

    def __init__(
        self,
        product: str,
        max_frames: int = 40,
        physics: bool = False,
        motor_scale: float = 1.0,
        overview_start_mm: float = 0.0,
        reject_long_overview: bool = False,
    ) -> None:
        super().__init__(product=product, bcd_device=0x0110)
        self._reject_long_overview = bool(reject_long_overview)
        self._max_frames = int(max_frames)
        self._physics = bool(physics)
        self._motor_scale = float(motor_scale)
        self._overview_start_mm = float(overview_start_mm)
        self._is_ls5000 = "LS-5000" in product
        self.tile_phys_y_mm: list[float] = []

    @staticmethod
    def _pattern(phys_y_mud: np.ndarray, phys_x_mud: np.ndarray) -> np.ndarray:
        ym = phys_y_mud * (25.4 / 4000.0)
        xm = phys_x_mud * (25.4 / 4000.0)
        # Quasi-periodic (incommensurate) texture: unambiguous within the matcher's search margin over 1.5 m
        return (
            0.46
            + 0.18 * np.sin(ym * 0.71) * np.cos(xm * 0.37)
            + 0.12 * np.sin(ym * 0.2337 + 1.0)
            + 0.08 * np.sin(ym * 0.0911 + 2.0)
            + 0.10 * np.cos((ym - 0.7 * xm) * 0.53)
        )

    def execute_cdb(
        self,
        cdb: bytes,
        direction: int = ScannerTransport.DIR_NONE,
        data_out: bytes = b"",
        alloc_len: int = 0,
        chunk_size: int = 65536,
    ) -> tuple[bytes, SenseInfo]:
        op = cdb[0]
        if op == 0x12 and (cdb[1] & 0x01) and cdb[2] == 0xC1:
            raw, sense = super().execute_cdb(
                cdb, direction=direction, data_out=data_out, alloc_len=alloc_len, chunk_size=chunk_size
            )
            buf = bytearray(raw)
            buf[74] = self._max_frames
            buf[75] = self._max_frames
            if self._is_ls5000:
                buf[82] = 16
            return bytes(buf), sense
        if op == 0x24 and self._reject_long_overview and len(data_out) >= 58:
            w = data_out[8:58]
            if w[42] == 0x02 and struct.unpack_from(">I", w, 18)[0] > 47672:
                self.cdbs.append((op, cdb, data_out))
                return b"", decode_sense(b"\x02\x05\x24\x00")
        if op == 0x1B and self._physics:
            w1 = self._active_windows.get(1, {})
            if w1.get("scan_kind") == 0x01:
                self.tile_phys_y_mm.append(float(w1.get("y_off", 0)) / self._motor_scale / MUD_PER_MM)
        if op == 0x28 and self._physics and cdb[2] == 0x00:
            self.cdbs.append((op, cdb, data_out))
            w1 = self._active_windows.get(1, {})
            if w1.get("scan_kind") == 0x02:
                line_bytes = 1024
                n_lines = max(1, alloc_len // line_bytes)
                start_mud = self._overview_start_mm * MUD_PER_MM
                ys = (
                    start_mud
                    + (self._read_cursor_y + np.arange(n_lines)) * CoolscanScanner.LS5000_OVERVIEW_LINE_PITCH_MUD
                ).astype(np.float64)[:, None]
                xs = np.linspace(3946.0, 0.0, 96, dtype=np.float32)[None, :]
                vals = np.clip(self._pattern(ys, xs) * 52000.0, 400, 62000).astype(">u2")
                rgb16 = np.zeros((n_lines, 3, 96), dtype=">u2")
                for c in range(3):
                    rgb16[:, c, :] = vals
                blocks = np.zeros((n_lines, line_bytes), dtype=np.uint8)
                blocks[:, 6 : 6 + 576] = np.frombuffer(rgb16.tobytes(), dtype=np.uint8).reshape(n_lines, 576)
                self._read_cursor_y += n_lines
                return blocks.tobytes()[:alloc_len], _ok_sense()

            pitch = max(1, 4000 // max(100, int(w1.get("x_res", 400))))
            lw = max(2, int(w1.get("w_mud", 4000)) // pitch)
            lh = max(2, int(w1.get("h_mud", 4000)) // pitch)
            bpp = int(w1.get("bpp", 16))
            n_colors = max(1, len(self._last_scan_windows))
            bytes_per_px = 2 if bpp > 8 else 1
            line_bytes = n_colors * lw * bytes_per_px
            padded = ((line_bytes + 511) // 512) * 512
            n_lines = max(1, min(lh - self._read_cursor_y, alloc_len // max(1, padded)))
            phys_y_off = float(w1.get("y_off", 0)) / self._motor_scale
            ys = (phys_y_off + (self._read_cursor_y + np.arange(n_lines)) * pitch).astype(np.float64)[:, None]
            xs = np.linspace(3946.0, 0.0, lw, dtype=np.float64)[None, :]
            if bytes_per_px == 2:
                vals = np.clip(self._pattern(ys, xs) * 52000.0, 400, 62000).astype(">u2")
                block = np.zeros((n_lines, n_colors, lw), dtype=">u2")
            else:
                vals = np.clip(self._pattern(ys, xs) * 220.0, 10, 245).astype(np.uint8)
                block = np.zeros((n_lines, n_colors, lw), dtype=np.uint8)
            for c in range(n_colors):
                block[:, c, :] = vals
            self._read_cursor_y += n_lines
            out = np.zeros((n_lines, padded), dtype=np.uint8)
            out[:, :line_bytes] = np.frombuffer(block.tobytes(), dtype=np.uint8).reshape(n_lines, line_bytes)
            return out.tobytes()[:alloc_len].ljust(alloc_len, b"\x00"), _ok_sense()
        return super().execute_cdb(
            cdb, direction=direction, data_out=data_out, alloc_len=alloc_len, chunk_size=chunk_size
        )


def _scanner(product: str, **kw) -> tuple[CoolscanScanner, _RollFeederMock]:
    tm = _RollFeederMock(product, **kw)
    sc = CoolscanScanner(transport=tm)
    sc._ensure_profile()
    return sc, tm


class TestSa30RollSections(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_six_frame_sa21_is_unaffected(self) -> None:
        for prod in ("LS-50 ED", "LS-4000 ED", "LS-5000 ED"):
            sc, tm = _scanner(prod, max_frames=6)
            self.assertFalse(sc.supports_roll_sections)
            self.assertEqual(sc.set_roll_base_mm(228.0), 0.0)
            self.assertEqual(sc.roll_base_mm, 0.0)
            self.assertEqual(sc._hw_y_origin_mm(), 0.0)
            self.assertIsNone(sc._roll_section_origin_mud())
            sc._roll_y_scale = 1.0  # must be ignored outside roll mode
            nominal = 1.0 if prod == "LS-4000 ED" else 1.0195
            self.assertAlmostEqual(sc.y_scale(), nominal, places=6)
            sc.scan_strip_overview(prepend_lead=False)
            self.assertTrue(any(c["scan_kind"] == 0x02 for c in tm.set_window_calls))

    def test_ls9000_profile_never_reports_roll_sections(self) -> None:
        sc = CoolscanScanner()
        sc.profile.model_key = "LS-9000"
        sc.profile.max_slots = 12
        self.assertFalse(sc.supports_roll_sections)
        self.assertEqual(sc.set_roll_base_mm(228.0), 0.0)

    def test_roll_section_preview_and_scan_use_shifted_absolute_y(self) -> None:
        for prod in ("LS-50 ED", "LS-4000 ED", "LS-5000 ED"):
            sc, tm = _scanner(prod, max_frames=40)
            self.assertTrue(sc.supports_roll_sections)
            self.assertEqual(sc.profile.max_slots, 40)
            y_sc = sc.y_scale()

            # Section 1 keeps the continuous 97 DPI overview untouched
            sc.scan_strip_overview(prepend_lead=False)
            self.assertTrue(any(c["scan_kind"] == 0x02 for c in tm.set_window_calls))
            tm.set_window_calls.clear()

            base = sc.set_roll_base_mm(sc.roll_section_advance_mm)
            self.assertAlmostEqual(base, 228.0, places=6)
            origin = sc._roll_section_origin_mud()
            assert origin is not None
            exp_origin = (228.0 * y_sc + sc.get_y_offset_mm()) * MUD_PER_MM
            self.assertLessEqual(abs(origin - exp_origin), 4)

            ov = sc.scan_strip_overview(prepend_lead=True)
            self.assertFalse(any(c["scan_kind"] == 0x02 for c in tm.set_window_calls))
            tile_y = [c["y_off"] for c in tm.set_window_calls if c["wid"] == 1]
            self.assertEqual(len(tile_y), CoolscanScanner.ROLL_SECTION_PREVIEW_SLOTS)
            # Film advance per tile never exceeds what one tile images (5920 MUD at 100 DPI), so no gaps
            film_step = min(6000 / y_sc, 5920.0)
            for i, y in enumerate(tile_y):
                self.assertLessEqual(abs(y - (origin + i * film_step * y_sc)), 4)
            self.assertAlmostEqual(ov.h_mm, 8 * film_step / MUD_PER_MM, delta=0.6)
            self.assertEqual(sc._overview_lead_mm, 0.0)

            tm.set_window_calls.clear()
            res = sc.scan_window(
                x_mm=0.0, y_mm=28.0, w_mm=24.0, h_mm=36.0, dpi=400, include_ir=False,
                autofocus_first=True, skip_ae=True,
            )
            exp_hw_mm = 28.0 * y_sc + sc.get_y_offset_mm() + 228.0 * y_sc
            self.assertLessEqual(abs(tm.set_window_calls[-1]["y_off"] - exp_hw_mm * MUD_PER_MM), 4)
            self.assertAlmostEqual(res.y_mm, exp_hw_mm - 228.0 * y_sc, delta=0.05)
            self.assertGreater(tm.af_calls[-1][1], 36000)

            # Film swap paths drop the section; the base is clamped to the hardware table
            self.assertLessEqual(sc.set_roll_base_mm(99999.0), sc.max_roll_base_mm + 1e-6)
            sc.transport = tm
            self.assertEqual(sc._roll_base_mm, 0.0)

    def test_last_section_stays_inside_hardware_slots(self) -> None:
        sc, tm = _scanner("LS-5000 ED", max_frames=40)
        adv = sc.roll_section_advance_mm
        last_idx = int(sc.max_roll_base_mm // adv)
        self.assertEqual(last_idx, 6)  # frames 37..42 window
        sc.set_roll_base_mm(last_idx * adv)
        tm.set_window_calls.clear()
        sc.scan_strip_overview()
        tile_y = [c["y_off"] for c in tm.set_window_calls if c["wid"] == 1]
        self.assertGreaterEqual(len(tile_y), 2)
        self.assertLess(max(tile_y) + 5959, 39 * 6000)

    def test_two_point_probe_measures_roll_feed_scale(self) -> None:
        # SA-30 mode film that really advances 1:1 while the SA-21 constant assumes 1.0195
        start_mm = 1.2
        sc, tm = _scanner("LS-5000 ED", max_frames=40, physics=True, motor_scale=1.0, overview_start_mm=start_mm)
        ov = sc.scan_strip_overview(prepend_lead=False)
        self.assertAlmostEqual(ov.h_mm, 307.3, delta=0.5)

        # Before calibration a frame-6 request lands several mm late (toward the next cut)
        tm.tile_phys_y_mm.clear()
        sc.scan_window(0.0, 218.0, 25.06, 37.84, dpi=400, include_ir=False, skip_ae=True, y_offset_mm=1.2)
        self.assertGreater(tm.tile_phys_y_mm[-1] - (start_mm + 218.0), 3.0)

        measured, conf, _ = sc.calibrate_strip_y_offset(ov)
        self.assertIsNotNone(measured)
        self.assertGreaterEqual(conf, 0.9)
        assert sc._roll_y_scale is not None
        self.assertAlmostEqual(sc._roll_y_scale, 1.0, delta=0.003)
        self.assertAlmostEqual(sc.y_scale(), sc._roll_y_scale, places=9)
        # (the probe matcher carries a ~0.4 mm constant bias in this mock, same as the SA-21 path)
        self.assertAlmostEqual(sc.get_y_offset_mm(), start_mm, delta=0.7)
        self.assertEqual(CoolscanScanner.LS5000_Y_SCALE, 1.0195)

        for y_req in (28.0, 142.0, 218.0, 256.0):
            tm.tile_phys_y_mm.clear()
            sc.scan_window(0.0, y_req, 25.06, 37.84, dpi=400, include_ir=False, skip_ae=True)
            self.assertAlmostEqual(tm.tile_phys_y_mm[-1], start_mm + y_req, delta=0.8)

        # Section 2: preview rows and scans share one mapping (canvas y -> film base + y)
        sc.set_roll_base_mm(228.0)
        tm.tile_phys_y_mm.clear()
        ov2 = sc.scan_strip_overview()
        sec_origin_mm = tm.tile_phys_y_mm[0]
        self.assertAlmostEqual(sec_origin_mm, start_mm + 228.0, delta=0.8)
        rows_per_tile = ov2.height_px / 8.0
        for i, phys in enumerate(tm.tile_phys_y_mm):
            # tile i starts exactly where the rows kept from tiles 0..i-1 end (gap-free, overlap-free)
            self.assertAlmostEqual(phys - sec_origin_mm, i * rows_per_tile * 0.254, delta=0.15)
        self.assertAlmostEqual(ov2.h_mm, 8 * 5920 / MUD_PER_MM, delta=0.6)
        tm.tile_phys_y_mm.clear()
        sc.scan_window(0.0, 180.0, 25.06, 37.84, dpi=400, include_ir=False, skip_ae=True)
        self.assertAlmostEqual(tm.tile_phys_y_mm[-1], sec_origin_mm + 180.0, delta=0.1)

    def test_full_roll_continuous_preview_covers_all_slots(self) -> None:
        for prod in ("LS-50 ED", "LS-4000 ED", "LS-5000 ED"):
            sc, tm = _scanner(prod, max_frames=40)
            ov = sc.scan_strip_overview(prepend_lead=False, roll_full_preview=True)
            cont = [c for c in tm.set_window_calls if c["scan_kind"] == 0x02]
            self.assertTrue(cont)
            self.assertTrue(all(c["h_mud"] == 240000 and c["y_off"] == 0 for c in cont))
            self.assertFalse(any(c["scan_kind"] == 0x01 for c in tm.set_window_calls))
            self.assertGreater(ov.h_mm, 1500.0)
            self.assertFalse(sc._roll_full_preview_unsupported)

            # Without the option (or on a 6-frame SA-21) the window stays at the verified 47672 MUD
            tm.set_window_calls.clear()
            ov_std = sc.scan_strip_overview(prepend_lead=False)
            self.assertTrue(all(c["h_mud"] == 47672 for c in tm.set_window_calls if c["scan_kind"] == 0x02))
            self.assertLess(ov_std.h_mm, 320.0)
            sc6, tm6 = _scanner(prod, max_frames=6)
            sc6.scan_strip_overview(prepend_lead=False, roll_full_preview=True)
            self.assertTrue(all(c["h_mud"] == 47672 for c in tm6.set_window_calls if c["scan_kind"] == 0x02))

    def test_full_roll_preview_falls_back_when_firmware_rejects_long_window(self) -> None:
        sc, tm = _scanner("LS-5000 ED", max_frames=40, reject_long_overview=True)
        ov = sc.scan_strip_overview(prepend_lead=False, roll_full_preview=True)
        self.assertTrue(sc._roll_full_preview_unsupported)
        self.assertTrue(290.0 < ov.h_mm < 320.0)
        accepted = [c for c in tm.set_window_calls if c["scan_kind"] == 0x02]
        self.assertTrue(accepted and all(c["h_mud"] == 47672 for c in accepted))
        # Later previews no longer try the long window
        n_before = len(tm.cdbs)
        sc.scan_strip_overview(prepend_lead=False, roll_full_preview=True)
        long_tries = [
            c for op, c, d in tm.cdbs[n_before:]
            if op == 0x24 and len(d) >= 58 and d[50] == 0x02 and struct.unpack_from(">I", d, 26)[0] > 47672
        ]
        self.assertEqual(long_tries, [])

    def test_full_roll_scale_is_refined_on_a_far_frame(self) -> None:
        start_mm = 1.2
        sc, tm = _scanner("LS-5000 ED", max_frames=40, physics=True, motor_scale=1.004, overview_start_mm=start_mm)
        ov = sc.scan_strip_overview(prepend_lead=False, roll_full_preview=True)
        self.assertGreater(ov.h_mm, 1500.0)
        measured, _, _ = sc.calibrate_strip_y_offset(ov)
        self.assertIsNotNone(measured)
        assert sc._roll_y_scale is not None
        self.assertAlmostEqual(sc._roll_y_scale, 1.004, delta=0.0006)
        for y_req in (28.0, 600.0, 1320.0):
            tm.tile_phys_y_mm.clear()
            sc.scan_window(0.0, y_req, 25.06, 37.84, dpi=400, include_ir=False, skip_ae=True)
            self.assertAlmostEqual(tm.tile_phys_y_mm[-1], start_mm + y_req, delta=0.9)

    def test_nominal_feed_keeps_scale_near_sa21_constant(self) -> None:
        sc, _ = _scanner("LS-5000 ED", max_frames=40, physics=True, motor_scale=1.0195, overview_start_mm=1.0)
        ov = sc.scan_strip_overview(prepend_lead=False)
        measured, _, _ = sc.calibrate_strip_y_offset(ov)
        self.assertIsNotNone(measured)
        self.assertAlmostEqual(sc.y_scale(), 1.0195, delta=0.003)

    def test_gui_roll_bar_visibility_and_section_stepping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(str(Path(tmp) / "settings.ini"), QSettings.IniFormat),
            )
            try:
                self.assertFalse(win._roll_bar.isVisibleTo(win))
                win._shift_roll_section(1)  # simulator: no-op
                self.assertEqual(win._roll_section_idx, 0)

                sc, _ = _scanner("LS-5000 ED", max_frames=40)
                win._simulation_mode = False
                win.real_scanner = sc
                win._is_busy = True
                win._shift_roll_section(1)  # ignored while a scanner task is running
                self.assertEqual(win._roll_section_idx, 0)
                win._is_busy = False
                started: list[bool] = []
                win._on_scan_strip_clicked = lambda: started.append(True)  # type: ignore[method-assign]
                win._sync_roll_ui()
                self.assertTrue(win._roll_bar.isVisibleTo(win))
                # Whole-roll fast preview is the default; the 6-cut stepper only appears when it is off/refused
                self.assertTrue(win._roll_full_preview_enabled())
                self.assertFalse(win._btn_roll_next.isVisibleTo(win._roll_bar))
                sc._roll_full_preview_unsupported = True
                win._sync_roll_ui()
                self.assertFalse(win._roll_full_preview_enabled())
                self.assertTrue(win._btn_roll_next.isVisibleTo(win._roll_bar))
                sc._roll_full_preview_unsupported = False
                win._chk_roll_full.setChecked(False)
                self.assertFalse(win._roll_full_preview_enabled())
                self.assertTrue(win._btn_roll_next.isVisibleTo(win._roll_bar))
                self.assertFalse(win._btn_roll_prev.isEnabledTo(win._roll_bar))

                win._shift_roll_section(1)
                self.assertEqual(win._roll_section_idx, 1)
                self.assertAlmostEqual(sc.roll_base_mm, 228.0, places=6)
                self.assertEqual(started, [True])
                self.assertIn("7~12컷", win._lbl_roll_section.text())
                self.assertTrue(win._btn_roll_prev.isEnabledTo(win._roll_bar))

                win._shift_roll_section(99)
                self.assertEqual(win._roll_section_idx, 6)
                self.assertFalse(win._btn_roll_next.isEnabledTo(win._roll_bar))

                # Re-enabling the whole-roll preview returns to the first section
                win._chk_roll_full.setChecked(True)
                self.assertEqual(win._roll_section_idx, 0)
                self.assertEqual(sc.roll_base_mm, 0.0)
                self.assertTrue(win._roll_full_preview_enabled())

                win._chk_roll_full.setChecked(False)
                win._shift_roll_section(2)
                win._clear_film_session_state()
                self.assertEqual(win._roll_section_idx, 0)
                self.assertEqual(sc.roll_base_mm, 0.0)

                # Roll layout fills frames to the end of a long strip (capped at 40) and long strips can zoom further
                win._strip_len_mm = 1500.0
                win._strip_canvas.set_strip_image(None, length_mm=1500.0, height_mm=25.06)
                win._spin_offset.setValue(2.5)
                win._spin_pitch.setValue(38.0)
                win._spin_flen.setValue(37.84)
                win._apply_roll_preset()
                self.assertEqual(len(win._strip_canvas.frames), 39)
                win._strip_canvas.set_zoom(20.0, viewport_w=800)
                self.assertGreater(win._strip_canvas.zoom_level(), 4.0)
                win._strip_canvas.set_strip_image(None, length_mm=232.0, height_mm=25.06)
                win._strip_canvas.set_zoom(20.0, viewport_w=800)
                self.assertAlmostEqual(win._strip_canvas.zoom_level(), 4.0, places=6)

                # SA-21 (6 frames) hides the bar again
                sc6, _ = _scanner("LS-5000 ED", max_frames=6)
                win.real_scanner = sc6
                win._sync_roll_ui()
                self.assertFalse(win._roll_bar.isVisibleTo(win))
            finally:
                win._simulation_mode = True
                win._preview_worker.stop()
                win._preview_worker.wait(5000)
                win.close()


if __name__ == "__main__":
    unittest.main()
