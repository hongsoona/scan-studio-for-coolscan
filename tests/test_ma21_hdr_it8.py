# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit, mocked-hardware protocol, simulator, and headless GUI tests for MA-21 (Phase 1)."""
from __future__ import annotations

import io
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PyQt5.QtCore import QCoreApplication, QSettings
from PyQt5.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coolscan import (
    CoolscanScanner,
    DualExposureConfig,
    SimulatedCoolscanScanner,
    merge_dual_exposure,
)
from coolscan import it8_calibration as it8
from coolscan.gui.main_window import CoolscanMainWindow, ScanWorker
from coolscan.hdr_exposure import compute_high_pass_exposures
from coolscan.processing import RenderParams, develop_film_frame, save_image
from coolscan.scanner import AdapterInfo, ScanResult, ScannerProfile
from coolscan.sense_codes import SenseInfo, decode_sense
from coolscan.transport import DeviceSummary, ScannerTransport


def _ok_sense() -> SenseInfo:
    return decode_sense(bytes(4))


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
    # Let any worker spawned during close/event flush finish naturally (never cancel -> avoids modal QMessageBox)
    for attr in ("_worker", "_poll_worker"):
        th = getattr(win, attr, None)
        if th is not None and th.isRunning():
            th.wait(5000)
    QCoreApplication.processEvents()


class _Ma21MockTransport(ScannerTransport):
    """Minimal deterministic mock transport supporting switchable VPD adapter codes (Mount / 6Strip)."""

    def __init__(self, product: str, adapter_vpd_code: bytes = b"Mount") -> None:
        self.product = product
        self.adapter_vpd_code = adapter_vpd_code
        self._is_ls5000 = "LS-5000" in product
        self._is_ls50 = "LS-50" in product and not self._is_ls5000
        self._is_usb_ved = self._is_ls50 or self._is_ls5000
        bus = "usb" if self._is_usb_ved else "firewire"
        pid = 0x4002 if self._is_ls5000 else (0x4001 if self._is_ls50 else 0x4000)
        self.summary = DeviceSummary(
            device_path=f"mock://{product}",
            bus_type=bus,
            vendor_id=0x04B0,
            product_id=pid,
            bcd_device=0x0102,
            model_name=product,
            product_code=product,
            max_packet_size=512,
        )
        self._open = True
        self.cdbs: list[tuple[int, bytes, bytes]] = []
        self.af_calls: int = 0
        self.scan_passes: list[dict] = []
        self._active_windows: dict[int, dict] = {}
        self._last_scan_windows: list[int] = []
        self._read_cursor_y = 0
        self.ae_exposures = {1: 82000, 2: 114000, 3: 128000}
        self._is_ls9000 = "LS-9000" in product

    @property
    def is_open(self) -> bool:
        return self._open

    def open(self) -> DeviceSummary:
        self._open = True
        return self.summary

    def close(self) -> None:
        self._open = False

    def set_timeouts(self, read_s: float = 120.0, write_s: float = 30.0) -> None:
        pass

    def cancel_io(self) -> None:
        pass

    def recover(self) -> None:
        pass

    def execute_cdb(
        self,
        cdb: bytes,
        direction: int = ScannerTransport.DIR_NONE,
        data_out: bytes = b"",
        alloc_len: int = 0,
        chunk_size: int = 65536,
    ) -> tuple[bytes, SenseInfo]:
        op = cdb[0]
        self.cdbs.append((op, bytes(cdb), bytes(data_out)))

        if op == 0x00:
            return b"", _ok_sense()

        if op == 0x12:
            evpd = cdb[1] & 0x01
            page = cdb[2]
            if evpd:
                if page == 0x00:
                    return bytes([0x06, 0x00, 0x00, 0x03, 0x01, 0xC0, 0xC1]), _ok_sense()
                if page == 0xC1:
                    buf = bytearray(96)
                    buf[0:4] = bytes([0x06, 0xC1, 0x00, 92])
                    struct.pack_into(">H", buf, 20, 4000)
                    struct.pack_into(">I", buf, 36, 9450 if self._is_ls9000 else 3946)
                    struct.pack_into(">I", buf, 58, 31496 if self._is_ls9000 else 5959)
                    buf[74] = 6
                    buf[75] = 6
                    buf[82] = 16 if (self._is_ls5000 or self._is_ls9000) else 14
                    return bytes(buf[:alloc_len]), _ok_sense()
                buf = bytearray(max(16, alloc_len))
                code = self.adapter_vpd_code
                buf[5 : 5 + len(code)] = code
                return bytes(buf[:alloc_len]), _ok_sense()
            inq = bytearray(96)
            inq[8:16] = b"Nikon   "
            inq[16:32] = self.product.encode("ascii").ljust(16, b" ")[:16]
            inq[32:36] = b"1.02"
            return bytes(inq[:alloc_len]), _ok_sense()

        if op == 0x1A:
            buf = bytearray(20)
            struct.pack_into(">H", buf, 8, 4000)
            return bytes(buf[:alloc_len]), _ok_sense()

        if op in (0x15, 0x16, 0x17, 0xC0, 0xC1, 0x2A):
            return b"", _ok_sense()

        if op == 0xE0:
            if len(cdb) > 2 and cdb[2] == 0xA0:
                self.af_calls += 1
            return b"", _ok_sense()

        if op == 0xE1:
            buf = bytearray(max(13, alloc_len))
            if len(cdb) > 2 and cdb[2] == 0xC1:
                struct.pack_into(">I", buf, 1, 1842)
            return bytes(buf[:alloc_len]), _ok_sense()

        if op == 0x24:
            w = data_out[8:58]
            wid = w[0]
            x_res, y_res = struct.unpack_from(">HH", w, 2)
            x_off, y_off, w_mud, h_mud = struct.unpack_from(">IIII", w, 6)
            self._active_windows[wid] = {
                "wid": wid,
                "x_res": x_res,
                "y_res": y_res,
                "x_off": x_off,
                "y_off": y_off,
                "w_mud": w_mud,
                "h_mud": h_mud,
                "bpp": w[26],
                "scan_kind": w[42],
                "exp": struct.unpack_from(">I", w, 46)[0],
            }
            return b"", _ok_sense()

        if op == 0x25:
            wid = cdb[5]
            buf = bytearray(58)
            if wid in (1, 2, 3):
                struct.pack_into(">I", buf, 54, self.ae_exposures[wid])
            return bytes(buf[:alloc_len]), _ok_sense()

        if op == 0x1B:
            self._last_scan_windows = list(data_out)
            self._read_cursor_y = 0
            w1 = self._active_windows.get(1, {})
            if w1.get("scan_kind") == 0x01:
                self.scan_passes.append({
                    "window_ids": list(data_out),
                    "y_off": int(w1.get("y_off", 0)),
                    "exposures": {
                        wid: int(self._active_windows[wid]["exp"])
                        for wid in (1, 2, 3)
                        if wid in self._active_windows
                    },
                })
            return b"", _ok_sense()

        if op == 0x28:
            if cdb[2] != 0x00:
                return bytes(alloc_len), _ok_sense()
            w1 = self._active_windows.get(1, {})
            pitch = max(1, 4000 // max(100, int(w1.get("x_res", 400))))
            lw = max(2, int(w1.get("w_mud", 4000)) // pitch)
            lh = max(2, int(w1.get("h_mud", 4000)) // pitch)
            y_off = int(w1.get("y_off", 0))
            bpp = int(w1.get("bpp", 16 if (self._is_ls5000 or self._is_ls9000) else 14))
            n_colors = max(1, len(self._last_scan_windows))
            bytes_per_px = 2 if bpp > 8 else 1
            line_bytes = n_colors * lw * bytes_per_px
            padded = ((line_bytes + 511) // 512) * 512 if self._is_usb_ved else line_bytes
            n_lines = max(1, min(lh - self._read_cursor_y, alloc_len // max(1, padded)))
            ys = (float(y_off) + (self._read_cursor_y + np.arange(n_lines)) * pitch).astype(np.float32)[:, None]
            xs = (np.arange(lw, dtype=np.float32) * pitch)[None, :]
            pat = 0.22 + 0.14 * np.sin(ys * 0.0023) * np.cos(xs * 0.0031) + 0.08 * np.cos((ys + xs) * 0.0017)
            self._read_cursor_y += n_lines
            is_16 = self._is_ls5000 or self._is_ls9000
            max_dn = 65535.0 if is_16 else 16383.0
            if bytes_per_px == 2:
                block = np.zeros((n_lines, n_colors, lw), dtype=">u2")
                for c_idx, wid in enumerate(self._last_scan_windows):
                    exp_ratio = float(self._active_windows.get(wid, {}).get("exp", 82000)) / 82000.0
                    vals = np.clip(pat * exp_ratio * max_dn, 100.0, max_dn).astype(">u2")
                    block[:, c_idx, :] = vals
            else:
                vals = np.clip(pat * 220.0, 10, 245).astype(np.uint8)
                block = np.repeat(vals[:, None, :], n_colors, axis=1)
            raw_lines = np.frombuffer(block.tobytes(), dtype=np.uint8).reshape(n_lines, line_bytes)
            if padded > line_bytes:
                out = np.zeros((n_lines, padded), dtype=np.uint8)
                out[:, :line_bytes] = raw_lines
                raw = out.tobytes()
            else:
                raw = raw_lines.tobytes()
            return raw[:alloc_len].ljust(alloc_len, b"\x00"), _ok_sense()

        return b"", _ok_sense()


class TestMa21Phase1(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_ma21_mocked_hardware_protocol_and_sa21_isolation(self) -> None:
        for product, sa21_off, sa21_scale in (
            ("LS-5000 ED", 1.0, 1.0195),
            ("LS-50 ED", 1.5, 1.0195),
        ):
            tm = _Ma21MockTransport(product=product, adapter_vpd_code=b"Mount")
            sc = CoolscanScanner(transport=tm)

            # 1) VPD detection identifies MA-21 and exposes single-slide geometry/offset/scale
            info = sc.get_adapter_info()
            self.assertEqual(info.model, "MA-21")
            self.assertEqual(info.raw_code, "Mount")
            self.assertTrue(sc.is_single_slide_adapter)
            self.assertAlmostEqual(sc.y_scale(), 1.0, places=4)
            self.assertAlmostEqual(sc.default_y_offset_mm(), 0.0, places=4)
            self.assertAlmostEqual(sc.get_y_offset_mm(), 0.0, places=4)
            self.assertAlmostEqual(sc.strip_length_mm, sc.max_single_pass_mm, places=2)
            self.assertAlmostEqual(sc.max_frame_length_mm, sc.max_single_pass_mm, places=2)
            self.assertAlmostEqual(sc.max_panorama_mm, sc.max_single_pass_mm, places=2)
            self.assertFalse(sc.supports_panorama_tiling)

            # 2) MA-21 set_y_offset_mm(0.5) must NOT pollute SA-21 offset/scale on switch-back
            sc.set_y_offset_mm(0.5)
            self.assertAlmostEqual(sc.get_y_offset_mm(), 0.5, places=4)

            tm.adapter_vpd_code = b"6Strip"
            sa_info = sc.get_adapter_info()
            self.assertEqual(sa_info.model, "SA-21")
            self.assertFalse(sc.is_single_slide_adapter)
            self.assertAlmostEqual(sc.default_y_offset_mm(), sa21_off, places=4)
            self.assertAlmostEqual(sc.get_y_offset_mm(), sa21_off, places=4)
            self.assertAlmostEqual(sc.y_scale(), sa21_scale, places=4)
            self.assertTrue(sc.supports_panorama_tiling)

            # Switch back to MA-21 and verify isolated _ma21_y_offset_mm is preserved
            tm.adapter_vpd_code = b"Mount"
            sc.get_adapter_info()
            self.assertTrue(sc.is_single_slide_adapter)
            self.assertAlmostEqual(sc.get_y_offset_mm(), 0.5, places=4)

            # 3) Overview, scan_window, calibrate, and eject send ZERO strip/motorized CDBs
            tm.cdbs.clear()
            ov = sc.scan_strip_overview()
            self.assertEqual(ov.dpi, 400)
            self.assertAlmostEqual(ov.x_mm, 0.0, places=3)
            self.assertAlmostEqual(ov.y_mm, 0.0, places=3)
            self.assertAlmostEqual(ov.h_mm, sc.max_single_pass_mm, delta=0.5)
            self.assertGreater(ov.height_px, 0)
            self.assertIsNotNone(sc._strip_overview_exposures)

            res = sc.scan_window(0.53, 0.92, 24.0, 36.0, dpi=400, include_ir=True, skip_ae=True)
            self.assertEqual(res.tile_count, 1)
            self.assertGreater(res.height_px, 0)
            self.assertIsNotNone(res.ir)

            cal = sc.calibrate_strip_y_offset(ov)
            self.assertEqual(cal, (None, 0.0, 1))

            sc.eject_film()

            # Forbidden SA-21 commands: 0xE0/0xB4, 0x2A/0x88, 0x2A/0x8F, 0xE0/0xD0
            has_e0_b4 = any(op == 0xE0 and len(cdb) > 2 and cdb[2] == 0xB4 for op, cdb, _ in tm.cdbs)
            has_2a_88 = any(op == 0x2A and len(cdb) > 2 and cdb[2] == 0x88 for op, cdb, _ in tm.cdbs)
            has_2a_8f = any(op == 0x2A and len(cdb) > 2 and cdb[2] == 0x8F for op, cdb, _ in tm.cdbs)
            has_e0_d0 = any(op == 0xE0 and len(cdb) > 2 and cdb[2] == 0xD0 for op, cdb, _ in tm.cdbs)
            self.assertFalse(has_e0_b4)
            self.assertFalse(has_2a_88)
            self.assertFalse(has_2a_8f)
            self.assertFalse(has_e0_d0)

        # 4) Verify LS-4000 and LS-9000 remain unaffected
        sc_4000 = CoolscanScanner(transport=_Ma21MockTransport("LS-4000 ED", adapter_vpd_code=b"6Strip"))
        sc_4000.get_adapter_info()
        self.assertFalse(sc_4000.is_single_slide_adapter)
        self.assertAlmostEqual(sc_4000.default_y_offset_mm(), 3.80, places=4)
        self.assertAlmostEqual(sc_4000.y_scale(), 1.0, places=4)

        sc_9000 = CoolscanScanner(transport=_Ma21MockTransport("LS-9000 ED", adapter_vpd_code=b"Mount"))
        sc_9000.profile = ScannerProfile.for_model("LS-9000 ED")
        sc_9000._profile_loaded = True
        sc_9000._adapter = AdapterInfo(raw_code="Mount", model="MA-21", description_ko="test")
        self.assertFalse(sc_9000.is_single_slide_adapter)

    def test_ma21_simulator_overview_scan_calibrate_and_eject(self) -> None:
        sim = SimulatedCoolscanScanner(adapter_model="MA-21")
        self.assertTrue(sim.is_single_slide_adapter)
        info = sim.get_adapter_info()
        self.assertEqual(info.model, "MA-21")
        self.assertEqual(info.raw_code, "Mount")
        self.assertAlmostEqual(sim.y_scale(), 1.0, places=4)
        self.assertAlmostEqual(sim.default_y_offset_mm(), 0.0, places=4)
        self.assertAlmostEqual(sim.strip_length_mm, sim.max_single_pass_mm, places=2)
        self.assertFalse(sim.supports_panorama_tiling)

        ov = sim.scan_strip_overview()
        self.assertEqual(ov.dpi, 400)
        self.assertAlmostEqual(ov.h_mm, sim.max_single_pass_mm, delta=0.5)
        self.assertEqual(ov.rgb.ndim, 3)

        res = sim.scan_window(0.53, 0.92, 24.0, 36.0, dpi=400, include_ir=True)
        self.assertEqual(res.tile_count, 1)
        self.assertGreater(res.height_px, 0)
        self.assertIsNotNone(res.ir)

        self.assertEqual(sim.calibrate_strip_y_offset(ov), (None, 0.0, 1))
        sim.eject_film()  # manual no-op, must not raise

    def test_ma21_headless_gui_workflow_and_sa21_qsettings_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "ma21_settings.ini")
            seed = QSettings(ini_path, QSettings.IniFormat)
            seed.setValue("strip/panorama_mode", True)
            seed.setValue("strip/frame_count", 3)
            seed.setValue("strip/offset", 2.0)
            seed.setValue("strip/pitch", 66.5)
            seed.setValue("strip/flen", 65.0)
            seed.setValue("strip/y_offset_LS-5000", 2.35)
            seed.setValue("strip/y_offset_schema_version", 2)
            seed.sync()

            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                _wait_window_ready(win)
                # Verify SA-21 settings loaded and strip controls enabled when idle before switching to MA-21
                self.assertTrue(win._chk_auto_y_cal.isEnabled())
                self.assertTrue(win._chk_panorama_mode.isEnabled())
                self.assertTrue(win._chk_panorama_mode.isChecked())
                self.assertAlmostEqual(win._spin_pitch.value(), 66.5, places=2)
                self.assertAlmostEqual(win._spin_flen.value(), 65.0, places=2)
                self.assertAlmostEqual(win._saved_y_offsets["LS-5000"], 2.35, places=2)

                # Switch active simulator to MA-21 and sync UI
                win.sim_scanner = SimulatedCoolscanScanner(adapter_model="MA-21")
                win._sync_ma21_ui(auto_apply_preset=True)

                self.assertEqual(win._btn_scan_strip.text(), "슬라이드 프리뷰 스캔")
                self.assertEqual(win._btn_diag.text(), "MA-21 진단")
                self.assertLessEqual(win.minimumSizeHint().width(), 1340)
                self.assertFalse(win._is_panorama_mode_enabled())
                self.assertFalse(win._is_strip_color_locked())

                for attr in (
                    "_chk_auto_y_cal",
                    "_chk_prepend_lead",
                    "_chk_lock_strip_color",
                    "_chk_lock_strip_color_dev",
                    "_chk_panorama_mode",
                    "_btn_preset_xpan",
                    "_btn_auto_align",
                    "_btn_add_cut",
                    "_btn_del_cut",
                    "_btn_relayout",
                    "_spin_pitch",
                    "_btn_all_l",
                    "_btn_all_r",
                ):
                    w = getattr(win, attr, None)
                    self.assertIsNotNone(w, f"Missing widget {attr}")
                    self.assertFalse(w.isEnabled(), f"{attr} should be disabled on MA-21")
                for pbtn in getattr(win, "_preset_btns", []):
                    self.assertFalse(pbtn.isEnabled())

                # Centered 36.0 x 24.0 mm single-slide box inside 37.84 x 25.06 mm cavity
                self.assertEqual(len(win._strip_canvas.frames), 1)
                box = win._strip_canvas.frames[0]
                self.assertAlmostEqual(box.length_mm, 36.0, places=2)
                self.assertAlmostEqual(box.height_mm, 24.0, places=2)
                self.assertAlmostEqual(box.y_mm, 0.92, places=2)
                self.assertAlmostEqual(box.x_mm, 0.53, places=2)

                # _on_strip_ready must NOT trim trailing dark borders on MA-21
                ov_h_mm = win.sim_scanner.max_single_pass_mm
                n_y, n_x = 300, 200
                slide_rgb = np.zeros((n_y, n_x, 3), dtype=np.uint8)
                slide_rgb[:170] = 140  # trailing ~16mm dark edge would trigger SA-21 trim if not bypassed
                slide_res = ScanResult(
                    rgb=slide_rgb,
                    ir=None,
                    dpi=400,
                    bit_depth=8,
                    width_px=n_x,
                    height_px=n_y,
                    x_mm=0.0,
                    y_mm=0.0,
                    w_mm=25.06,
                    h_mm=ov_h_mm,
                )
                win._on_strip_ready(slide_res)
                assert win._raw_strip_result is not None
                self.assertEqual(win._raw_strip_result.height_px, n_y)
                self.assertAlmostEqual(win._strip_len_mm, round(ov_h_mm, 2), places=2)
                self.assertEqual(len(win._strip_canvas.frames), 1)

                # ScanWorker "eject" returns manual-remove guidance without failing
                task_results: list[tuple[str, bool, str]] = []
                worker = ScanWorker(win.sim_scanner, "eject")
                worker.finishedTask.connect(
                    lambda t, ok, msg, _p: task_results.append((str(t), bool(ok), str(msg)))
                )
                worker.start()
                self.assertTrue(worker.wait(5000))
                QCoreApplication.processEvents()
                self.assertEqual(len(task_results), 1)
                self.assertEqual(task_results[0][0], "eject")
                self.assertTrue(task_results[0][1])
                self.assertIn("MA-21", task_results[0][2])
                self.assertIn("수동 배출", task_results[0][2])

                # Save settings while MA-21 is active -> SA-21 strip/* QSettings must remain untouched
                win._save_settings()
                s_mid = QSettings(ini_path, QSettings.IniFormat)
                self.assertEqual(s_mid.value("strip/frame_count", type=int), 3)
                self.assertAlmostEqual(float(s_mid.value("strip/pitch", type=float)), 66.5, places=2)
                self.assertAlmostEqual(float(s_mid.value("strip/flen", type=float)), 65.0, places=2)
            finally:
                _close_window_cleanly(win)

            # Reopen on same INI in SA-21 mode -> all SA-21 QSettings preserved across MA-21 close
            win2 = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                _wait_window_ready(win2)
                self.assertTrue(win2._chk_panorama_mode.isChecked())
                self.assertEqual(len(win2._strip_canvas.frames), 3)
                self.assertAlmostEqual(win2._spin_offset.value(), 2.0, places=2)
                self.assertAlmostEqual(win2._spin_pitch.value(), 66.5, places=2)
                self.assertAlmostEqual(win2._spin_flen.value(), 65.0, places=2)
                self.assertAlmostEqual(win2._saved_y_offsets["LS-5000"], 2.35, places=2)

                # In-session switch MA-21 -> SA-21 re-enables strip-only controls and restores labels
                self.assertTrue(win2._chk_auto_y_cal.isEnabled())
                win2.sim_scanner = SimulatedCoolscanScanner(adapter_model="MA-21")
                win2._sync_ma21_ui(auto_apply_preset=True)
                self.assertFalse(win2._chk_auto_y_cal.isEnabled())
                win2.sim_scanner = SimulatedCoolscanScanner(adapter_model="SA-21")
                win2._sync_ma21_ui(auto_apply_preset=False)
                self.assertEqual(win2._btn_scan_strip.text(), "통스트립 프리뷰 스캔 (100 DPI)")
                self.assertEqual(win2._btn_diag.text(), "SA-21 진단")
                self.assertTrue(win2._chk_auto_y_cal.isEnabled())
                self.assertTrue(win2._chk_panorama_mode.isEnabled())
            finally:
                _close_window_cleanly(win2)


class TestDualExposurePhase2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_hdr_synthetic_alignment_merge_clamping_and_fallback(self) -> None:
        # 1) compute_high_pass_exposures ratio-preserving max clamp
        base_exp = {1: 100_000, 2: 200_000, 3: 300_000}
        clamped_600 = compute_high_pass_exposures(base_exp, ev_offset=1.5, max_exposure=600_000)
        self.assertEqual(clamped_600[3], 600_000)
        self.assertEqual(clamped_600[2], 400_000)
        self.assertEqual(clamped_600[1], 200_000)
        clamped_420 = compute_high_pass_exposures(base_exp, ev_offset=1.5, max_exposure=420_000)
        self.assertEqual(clamped_420[3], 420_000)
        self.assertEqual(clamped_420[2], 280_000)
        self.assertEqual(clamped_420[1], 140_000)

        # 2) Synthetic 16-bit scene with broadband 2D midtone texture, deep shadows, saturated highlights & C1 ramp
        h, w = 240, 280
        rng = np.random.default_rng(2026)
        raw_blob = rng.uniform(0.0, 1.0, size=(h, w)).astype(np.float32)
        blob_mid = cv2.GaussianBlur(raw_blob, (0, 0), 3.0)
        blob_fine = cv2.GaussianBlur(raw_blob, (0, 0), 1.2)
        tex = np.clip(0.5 + 1.8 * (blob_mid - 0.5) + 0.9 * (blob_fine - 0.5), 0.05, 0.95)

        clean = np.zeros((h, w, 3), dtype=np.float32)
        # Top band: deep shadows (0.012 .. 0.055)
        clean[:64, :, 0] = 0.015 + 0.036 * tex[:64]
        clean[:64, :, 1] = 0.013 + 0.032 * tex[:64]
        clean[:64, :, 2] = 0.011 + 0.028 * tex[:64]
        # Middle band: broadband textured midtones (0.08 .. 0.27) for sub-pixel alignment & OLS gain fit
        clean[64:164, :, 0] = 0.09 + 0.17 * tex[64:164]
        clean[64:164, :, 1] = 0.08 + 0.16 * tex[64:164]
        clean[64:164, :, 2] = 0.07 + 0.15 * tex[64:164]
        # Ramp band (164:194): smooth horizontal gradient crossing high_max in [0.78, 0.92]
        ramp = np.linspace(0.20, 0.44, w, dtype=np.float32)[None, :]
        clean[164:194, :, 0] = ramp
        clean[164:194, :, 1] = ramp * 0.96
        clean[164:194, :, 2] = ramp * 0.92
        # Bottom band: bright highlights (0.58 .. 0.90 -> saturates to 1.0 on Pass 2!)
        clean[194:, :, 0] = 0.60 + 0.28 * tex[194:]
        clean[194:, :, 1] = 0.58 + 0.26 * tex[194:]
        clean[194:, :, 2] = 0.56 + 0.25 * tex[194:]

        k_true = np.array([2.82, 2.75, 2.90], dtype=np.float32)
        b_true = np.array([0.004, 0.003, 0.005], dtype=np.float32)

        base_noisy = np.clip(clean + rng.normal(0.0, 0.006, size=clean.shape).astype(np.float32), 0.0, 1.0)
        high_unshifted = np.clip(
            clean * k_true[None, None, :] + b_true[None, None, :] + rng.normal(0.0, 0.006, size=clean.shape).astype(np.float32),
            0.0,
            1.0,
        )
        # Warp Pass 2 by (+1.7, -2.3 px)
        dx_true, dy_true = 1.7, -2.3
        M_shift = np.array([[1.0, 0.0, dx_true], [0.0, 1.0, dy_true]], dtype=np.float32)
        high_shifted = cv2.warpAffine(
            high_unshifted, M_shift, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT101
        )

        base_u16 = np.clip(np.rint(base_noisy * 65535.0), 0, 65535).astype(np.uint16)
        high_u16 = np.clip(np.rint(high_shifted * 65535.0), 0, 65535).astype(np.uint16)

        merged, diag = merge_dual_exposure(base_u16, high_u16, ev_offset=1.5)
        self.assertEqual(merged.dtype, np.uint16)
        self.assertEqual(merged.shape, base_u16.shape)
        self.assertFalse(diag.align_fallback)
        self.assertFalse(diag.merge_fallback)
        self.assertGreaterEqual(diag.align_corr, 0.90)
        self.assertAlmostEqual(diag.dx_px, dx_true, delta=0.25)
        self.assertAlmostEqual(diag.dy_px, dy_true, delta=0.25)
        for ch in range(3):
            self.assertAlmostEqual(diag.k_eff[ch], float(k_true[ch]), delta=0.10)
            self.assertAlmostEqual(diag.black_offset[ch], float(b_true[ch]), delta=0.012)

        merged_f = merged.astype(np.float32) / 65535.0
        base_f = base_u16.astype(np.float32) / 65535.0

        # Shadow noise significantly reduced vs Pass 1 (crop border margin affected by shift)
        sh_clean = clean[8:56, 8:-8]
        rmse_sh_base = float(np.sqrt(np.mean((base_f[8:56, 8:-8] - sh_clean) ** 2)))
        rmse_sh_merged = float(np.sqrt(np.mean((merged_f[8:56, 8:-8] - sh_clean) ** 2)))
        self.assertLess(rmse_sh_merged, rmse_sh_base * 0.65)

        # Highlights preserved unclipped (matches clean closely)
        hi_clean = clean[200:232, 8:-8]
        rmse_hi_merged = float(np.sqrt(np.mean((merged_f[200:232, 8:-8] - hi_clean) ** 2)))
        self.assertLess(rmse_hi_merged, 0.015)

        # C1 ramp continuity across [0.78, 0.92] transition (no sharp step/banding)
        ramp_profile = merged_f[170:188, 10:-10, 0].mean(axis=0)
        max_step = float(np.max(np.abs(np.diff(ramp_profile))))
        self.assertLess(max_step, 0.015)

        # 3) Excessive shift (> max_shift_px) triggers align_fallback and returns base_rgb safely
        M_huge = np.array([[1.0, 0.0, 40.0], [0.0, 1.0, -35.0]], dtype=np.float32)
        high_huge = cv2.warpAffine(
            high_unshifted, M_huge, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT101
        )
        high_huge_u16 = np.clip(np.rint(high_huge * 65535.0), 0, 65535).astype(np.uint16)
        merged_fb, diag_fb = merge_dual_exposure(
            base_u16, high_huge_u16, config=DualExposureConfig(ev_offset=1.5, max_shift_px=15.0)
        )
        self.assertTrue(diag_fb.align_fallback)
        self.assertTrue(diag_fb.merge_fallback)
        self.assertTrue(np.array_equal(merged_fb, base_u16))

    def test_dual_exposure_mocked_hardware_protocol_and_simulator(self) -> None:
        # 1) LS-5000 single-frame 2-Pass HDR: AF once, Pass 1 RGB+IR, Pass 2 RGB-only boosted at identical hw_y
        tm = _Ma21MockTransport("LS-5000 ED", adapter_vpd_code=b"6Strip")
        sc = CoolscanScanner(transport=tm)
        sc.get_adapter_info()
        res = sc.scan_window(
            0.0, 2.5, 25.06, 20.0, dpi=400, include_ir=True, autofocus_first=True,
            dual_exposure=True, dual_exposure_ev=1.5,
        )
        self.assertEqual(tm.af_calls, 1)
        self.assertEqual(len(tm.scan_passes), 2)
        p1, p2 = tm.scan_passes
        self.assertIn(9, p1["window_ids"])
        self.assertNotIn(9, p2["window_ids"])
        self.assertEqual(p1["y_off"], p2["y_off"])
        exp_boosted = compute_high_pass_exposures(p1["exposures"], 1.5, max_exposure=600_000)
        self.assertEqual(p2["exposures"], exp_boosted)
        self.assertIsNotNone(res.ir)
        self.assertTrue(res.dual_exposure)
        self.assertAlmostEqual(res.dual_exposure_ev, 1.5, places=2)
        self.assertIsNotNone(res.dual_exposure_info)

        # 2) LS-5000 2-tile XPan (65mm): AF once, 2 tiles x 2 passes (RGB+IR then RGB-only boosted per tile)
        tm.af_calls = 0
        tm.scan_passes.clear()
        res_pano = sc.scan_window(
            0.0, 2.5, 25.06, 65.0, dpi=400, include_ir=True, autofocus_first=True,
            dual_exposure=True, dual_exposure_ev=1.5,
        )
        self.assertEqual(res_pano.tile_count, 2)
        self.assertEqual(tm.af_calls, 1)
        self.assertEqual(len(tm.scan_passes), 4)
        for ti in range(2):
            tp1, tp2 = tm.scan_passes[ti * 2], tm.scan_passes[ti * 2 + 1]
            self.assertIn(9, tp1["window_ids"])
            self.assertNotIn(9, tp2["window_ids"])
            self.assertEqual(tp1["y_off"], tp2["y_off"])
            self.assertGreater(tp2["exposures"][1], tp1["exposures"][1])
        self.assertIsNotNone(res_pano.ir)
        self.assertTrue(res_pano.dual_exposure)
        self.assertAlmostEqual(res_pano.dual_exposure_ev, 1.5, places=2)
        self.assertIsNotNone(res_pano.dual_exposure_info)

        # 3) LS-9000 dual exposure uses LS9000_MAX_DUAL_EXPOSURE (4,000,000) and skips Pass 2 at ceiling
        tm9 = _Ma21MockTransport("LS-9000 ED", adapter_vpd_code=b"Mount")
        sc9 = CoolscanScanner(transport=tm9)
        sc9.profile = ScannerProfile.for_model("LS-9000 ED")
        sc9._profile_loaded = True
        sc9._cached_exposures = {1: 520_000, 2: 1_220_000, 3: 1_380_000}
        res9 = sc9.scan_window(
            0.0, 2.0, 25.0, 20.0, dpi=666, include_ir=True, skip_ae=True,
            dual_exposure=True, dual_exposure_ev=1.5,
        )
        self.assertEqual(len(tm9.scan_passes), 2)
        self.assertIn(9, tm9.scan_passes[0]["window_ids"])
        self.assertNotIn(9, tm9.scan_passes[1]["window_ids"])
        expected_9_hi = compute_high_pass_exposures(
            {1: 520_000, 2: 1_220_000, 3: 1_380_000}, 1.5, max_exposure=CoolscanScanner.LS9000_MAX_DUAL_EXPOSURE
        )
        self.assertEqual(tm9.scan_passes[1]["exposures"], expected_9_hi)
        self.assertGreater(tm9.scan_passes[1]["exposures"][3], 3_800_000)
        self.assertTrue(res9.dual_exposure)
        self.assertAlmostEqual(res9.dual_exposure_ev, 1.5, places=2)
        self.assertIsNotNone(res9.ir)

        # LS-9000 ceiling guard: if base exposures are already at LS9000_MAX_DUAL_EXPOSURE, skip Pass 2 cleanly
        tm9.scan_passes.clear()
        sc9._cached_exposures = {
            1: CoolscanScanner.LS9000_MAX_DUAL_EXPOSURE,
            2: CoolscanScanner.LS9000_MAX_DUAL_EXPOSURE,
            3: CoolscanScanner.LS9000_MAX_DUAL_EXPOSURE,
        }
        res9_ceil = sc9.scan_window(
            0.0, 2.0, 25.0, 20.0, dpi=666, include_ir=True, skip_ae=True,
            dual_exposure=True, dual_exposure_ev=1.5,
        )
        self.assertEqual(len(tm9.scan_passes), 1)
        self.assertFalse(res9_ceil.dual_exposure)
        self.assertAlmostEqual(res9_ceil.dual_exposure_ev, 0.0, places=2)

        # 4) SimulatedCoolscanScanner(adapter_model="MA-21") end-to-end Dual Exposure
        sim = SimulatedCoolscanScanner(adapter_model="MA-21")
        res_sim = sim.scan_window(
            0.53, 0.92, 24.0, 36.0, dpi=400, include_ir=True,
            dual_exposure=True, dual_exposure_ev=1.5,
        )
        self.assertTrue(res_sim.dual_exposure)
        self.assertAlmostEqual(res_sim.dual_exposure_ev, 1.5, places=2)
        self.assertIsNotNone(res_sim.dual_exposure_info)
        assert res_sim.dual_exposure_info is not None
        self.assertFalse(res_sim.dual_exposure_info["align_fallback"])
        self.assertIsNotNone(res_sim.ir)

    def test_dual_exposure_headless_gui_workflow_and_trademark_check(self) -> None:
        # 1) Trademark hygiene: zero "Multi-Exposure" strings in new UI / HDR module
        for rel_path in ("coolscan/hdr_exposure.py", "coolscan/gui/main_window.py"):
            src = (ROOT / rel_path).read_text(encoding="utf-8").lower()
            self.assertNotIn("multi-exposure", src, f"Trademark string found in {rel_path}")

        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "dual_exp.ini")
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                _wait_window_ready(win)
                self.assertLessEqual(win.minimumSizeHint().width(), 1340)
                self.assertFalse(win._chk_dual_exposure.isChecked())
                self.assertFalse(win._combo_dual_ev.isEnabled())
                self.assertFalse(win._gather_scan_cfg()["dual_exposure"])

                # Enable Dual Exposure + select +2.0 EV
                win._chk_dual_exposure.setChecked(True)
                self.assertTrue(win._combo_dual_ev.isEnabled())
                idx_20 = win._combo_dual_ev.findData(2.0)
                self.assertGreaterEqual(idx_20, 0)
                win._combo_dual_ev.setCurrentIndex(idx_20)
                cfg = win._gather_scan_cfg()
                self.assertTrue(cfg["dual_exposure"])
                self.assertAlmostEqual(float(cfg["dual_exposure_ev"]), 2.0, places=2)

                # Remains enabled on MA-21 too
                win.sim_scanner = SimulatedCoolscanScanner(adapter_model="MA-21")
                win._sync_ma21_ui(auto_apply_preset=True)
                self.assertTrue(win._chk_dual_exposure.isEnabled())
                self.assertTrue(win._combo_dual_ev.isEnabled())

                # Tab 2 metadata badge shows "듀얼 노출 (+2.0 EV)" (disable auto-save to avoid disk I/O)
                win._chk_auto_save.setChecked(False)
                rendered_gens: list[int] = []
                win._preview_worker.previewReady.connect(lambda g, _r: rendered_gens.append(int(g)))
                dummy_rgb = np.full((80, 120, 3), 24000, dtype=np.uint16)
                res_hdr = ScanResult(
                    rgb=dummy_rgb,
                    ir=None,
                    dpi=400,
                    bit_depth=16,
                    width_px=120,
                    height_px=80,
                    x_mm=0.53,
                    y_mm=0.92,
                    w_mm=24.0,
                    h_mm=36.0,
                    dual_exposure=True,
                    dual_exposure_ev=2.0,
                    dual_exposure_info={"dx_px": 1.2, "dy_px": -1.5, "k_eff": (3.9, 3.8, 4.0)},
                )
                win._on_frame_scanned(1, res_hdr, req_length_mm=36.0)
                target_gen = win._preview_gen
                deadline = time.monotonic() + 5.0
                while target_gen not in rendered_gens and time.monotonic() < deadline:
                    QCoreApplication.processEvents()
                    time.sleep(0.005)
                QCoreApplication.processEvents()
                self.assertIn("듀얼 노출", win._lbl_dev_meta.text())
                self.assertIn("+2.0 EV", win._lbl_dev_meta.text())

                win._save_settings()
            finally:
                _close_window_cleanly(win)

            # QSettings round-trip
            s_chk = QSettings(ini_path, QSettings.IniFormat)
            self.assertTrue(s_chk.value("scan/dual_exposure", False, type=bool))
            self.assertAlmostEqual(float(s_chk.value("scan/dual_exposure_ev", 0.0, type=float)), 2.0, places=2)

            win2 = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                _wait_window_ready(win2)
                self.assertTrue(win2._chk_dual_exposure.isChecked())
                self.assertTrue(win2._combo_dual_ev.isEnabled())
                self.assertAlmostEqual(float(win2._combo_dual_ev.currentData()), 2.0, places=2)
            finally:
                _close_window_cleanly(win2)

    def test_slide_ui_labels_frame_ae_stale_latch_and_ma21_eject_visibility(self) -> None:
        from unittest import mock

        # 1) Mocked LS-5000 + MA-21: SLIDE_FIXED_EXPOSURES + stale 0x40 AE latch retry & fallback
        tm = _Ma21MockTransport("LS-5000 ED", adapter_vpd_code=b"Mount")
        sc = CoolscanScanner(transport=tm)
        sc.get_adapter_info()

        tm.scan_passes.clear()
        sc.scan_strip_overview(skip_ae=True, film_type="slide_positive")
        self.assertEqual(len(tm.scan_passes), 1)
        self.assertEqual(tm.scan_passes[0]["exposures"], CoolscanScanner.SLIDE_FIXED_EXPOSURES)

        tm.scan_passes.clear()
        sc.scan_window(
            0.53, 0.92, 24.0, 36.0, dpi=400, include_ir=False, skip_ae=True,
            film_type="slide_positive", dual_exposure=True, dual_exposure_ev=1.5,
        )
        self.assertEqual(sc._last_dual_base_exposures, CoolscanScanner.SLIDE_FIXED_EXPOSURES)
        expected_high = compute_high_pass_exposures(CoolscanScanner.SLIDE_FIXED_EXPOSURES, 1.5, max_exposure=600_000)
        self.assertEqual(sc._last_dual_high_exposures, expected_high)
        self.assertEqual(tm.scan_passes[0]["exposures"], CoolscanScanner.SLIDE_FIXED_EXPOSURES)
        self.assertEqual(tm.scan_passes[1]["exposures"], expected_high)

        # Simulate LS-5000 firmware latching Pass-2 high exposures on subsequent 0x40 AE
        tm.ae_exposures = dict(expected_high)
        tm.cdbs.clear()
        ae_res = sc.measure_auto_exposure(0, 0, 2000, 2000, 400)
        ae_set_exps = [
            struct.unpack_from(">I", data_out[8:58], 46)[0]
            for op, _cdb, data_out in tm.cdbs
            if op == 0x24 and len(data_out) >= 58 and data_out[8:58][0] == 1 and data_out[8:58][42] == 0x40
        ]
        # Must try initial 50000 then retry with exposure=0 when stale latch detected
        self.assertIn(50000, ae_set_exps)
        self.assertIn(0, ae_set_exps)
        # Still stale after retry -> falls back safely to _last_dual_base_exposures
        self.assertEqual(ae_res, CoolscanScanner.SLIDE_FIXED_EXPOSURES)

        # 2) Headless GUI: slide/negative dynamic labels, _chk_frame_ae defaults, MA-21 eject visibility & guard
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "slide_ui_ae.ini")
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                _wait_window_ready(win)
                win._chk_auto_save.setChecked(False)

                # Switch to slide_positive
                idx_slide = win._combo_film_type.findData("slide_positive")
                self.assertGreaterEqual(idx_slide, 0)
                win._combo_film_type.setCurrentIndex(idx_slide)

                self.assertEqual(win._combo_view_mode.itemText(0), "결과 (IR 보정)")
                self.assertEqual(win._combo_view_mode.itemText(1), "원본 포지티브")
                self.assertTrue(win._btn_toggle_strip_inv.isHidden())
                win._strip_show_positive = False
                self.assertTrue(win._effective_strip_show_positive())
                self.assertFalse(win._chk_frame_ae.isChecked())
                cfg_slide = win._gather_scan_cfg()
                self.assertFalse(cfg_slide["use_frame_ae"])
                self.assertEqual(cfg_slide["film_type"], "slide_positive")

                # Mode 1 raw preview label says "원본 포지티브" on slide_positive
                dummy_rgb = np.full((60, 90, 3), 24000, dtype=np.uint16)
                dummy_res = ScanResult(
                    rgb=dummy_rgb, ir=None, dpi=400, bit_depth=16,
                    width_px=90, height_px=60, x_mm=0.0, y_mm=0.0, w_mm=24.0, h_mm=36.0,
                )
                win._on_frame_previewed(1, dummy_res, req_length_mm=36.0)
                win._combo_view_mode.setCurrentIndex(1)
                QCoreApplication.processEvents()
                self.assertIn("원본 포지티브", win._lbl_dev_meta.text())

                # Switch back to color_negative
                idx_neg = win._combo_film_type.findData("color_negative")
                self.assertGreaterEqual(idx_neg, 0)
                win._combo_film_type.setCurrentIndex(idx_neg)
                QCoreApplication.processEvents()

                self.assertEqual(win._combo_view_mode.itemText(0), "결과 (반전 + IR 보정)")
                self.assertEqual(win._combo_view_mode.itemText(1), "원본 네거티브")
                self.assertFalse(win._btn_toggle_strip_inv.isHidden())
                win._strip_show_positive = False
                self.assertFalse(win._effective_strip_show_positive())
                self.assertTrue(win._chk_frame_ae.isChecked())
                self.assertIn("원본 네거티브", win._lbl_dev_meta.text())

                # MA-21 hides eject controls and suppresses post-batch auto-eject even when checked
                self.assertFalse(win._btn_eject.isHidden())
                self.assertFalse(win._chk_auto_eject.isHidden())
                win.sim_scanner = SimulatedCoolscanScanner(adapter_model="MA-21")
                win._sync_ma21_ui(auto_apply_preset=True)
                self.assertTrue(win._btn_eject.isHidden())
                self.assertTrue(win._chk_auto_eject.isHidden())

                win._chk_auto_eject.setChecked(True)
                win._last_task_is_batch = True
                win._batch_scanned_indices = [1]
                started_tasks: list[str] = []
                with mock.patch.object(
                    win, "_start_worker", side_effect=lambda task, *a, **kw: started_tasks.append(str(task))
                ):
                    win._on_worker_finished("scan_frames", True, "done", None)
                self.assertNotIn("eject", started_tasks)

                # Switching back to SA-21 restores eject controls visible
                win.sim_scanner = SimulatedCoolscanScanner(adapter_model="SA-21")
                win._sync_ma21_ui(auto_apply_preset=False)
                self.assertFalse(win._btn_eject.isHidden())
                self.assertFalse(win._chk_auto_eject.isHidden())
            finally:
                _close_window_cleanly(win)

    def test_dual_exposure_disables_multisampling_ui_worker_and_backend(self) -> None:
        from types import SimpleNamespace

        expected_tip = "듀얼 노출 사용 중에는 멀티샘플링이 비활성화(1x 고정)됩니다."

        # 1) Headless MainWindow: Dual Exposure ON/OFF mutual exclusion, tooltip, busy/idle, QSettings restore
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "de_ms_ui.ini")
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                _wait_window_ready(win)
                self.assertTrue(getattr(win._active_scanner(), "supports_multisampling", False))
                idx_4x = win._combo_multisampling.findData(4)
                self.assertGreaterEqual(idx_4x, 0)
                win._combo_multisampling.setCurrentIndex(idx_4x)
                self.assertEqual(win._saved_multisampling, 4)
                self.assertEqual(win._gather_scan_cfg()["multisampling"], 4)

                # Toggle Dual Exposure ON -> 1x (끔), disabled, tooltip, _saved_multisampling preserved
                win._chk_dual_exposure.setChecked(True)
                self.assertEqual(win._combo_multisampling.currentData(), 1)
                self.assertIn("1x", win._combo_multisampling.currentText())
                self.assertFalse(win._combo_multisampling.isEnabled())
                self.assertEqual(win._combo_multisampling.toolTip(), expected_tip)
                self.assertEqual(win._saved_multisampling, 4)
                self.assertEqual(win._gather_scan_cfg()["multisampling"], 1)

                # Busy -> Idle transition must NOT re-enable multisampling while Dual Exposure is checked
                win._set_busy(True)
                win._set_busy(False)
                self.assertFalse(win._combo_multisampling.isEnabled())
                self.assertEqual(win._combo_multisampling.currentData(), 1)
                self.assertEqual(win._saved_multisampling, 4)

                # Toggle Dual Exposure OFF -> re-enables and restores 4x
                win._chk_dual_exposure.setChecked(False)
                self.assertTrue(win._combo_multisampling.isEnabled())
                self.assertEqual(win._combo_multisampling.currentData(), 4)
                self.assertEqual(win._gather_scan_cfg()["multisampling"], 4)
                self.assertNotEqual(win._combo_multisampling.toolTip(), expected_tip)

                # Re-enable Dual Exposure and save QSettings with saved_multisampling=4 + dual_exposure=True
                win._chk_dual_exposure.setChecked(True)
                win._save_settings()
            finally:
                _close_window_cleanly(win)

            s_chk = QSettings(ini_path, QSettings.IniFormat)
            self.assertTrue(s_chk.value("scan/dual_exposure", False, type=bool))
            self.assertEqual(int(s_chk.value("scan/multisampling", 1, type=int)), 4)

            win2 = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                _wait_window_ready(win2)
                self.assertTrue(win2._chk_dual_exposure.isChecked())
                self.assertFalse(win2._combo_multisampling.isEnabled())
                self.assertEqual(win2._combo_multisampling.currentData(), 1)
                self.assertEqual(win2._combo_multisampling.toolTip(), expected_tip)
                self.assertEqual(win2._saved_multisampling, 4)
                self.assertEqual(win2._gather_scan_cfg()["multisampling"], 1)
            finally:
                _close_window_cleanly(win2)

        # 2) ScanWorker scan_frames path forces multisampling=1 when dual_exposure=True
        seen_worker_ms: list[int] = []

        class _SpyScanner:
            supports_multisampling = True
            max_x_mm = 25.06
            strip_length_mm = 232.0
            profile = SimpleNamespace(model_key="LS-5000", max_bits=16)

            def display_adapter_name(self) -> str:
                return "SA-21"

            def scan_window(self, x_mm, y_mm, w_mm, h_mm, **kw):
                seen_worker_ms.append(int(kw.get("multisampling", 1)))
                return ScanResult(
                    rgb=np.full((20, 20, 3), 16000, dtype=np.uint16),
                    ir=None, dpi=400, bit_depth=16, width_px=20, height_px=20,
                    x_mm=x_mm, y_mm=y_mm, w_mm=w_mm, h_mm=h_mm,
                    multisampling=int(kw.get("multisampling", 1)),
                    dual_exposure=bool(kw.get("dual_exposure", False)),
                )

        fr = SimpleNamespace(index=1, x_mm=0.53, y_mm=2.0, height_mm=24.0, length_mm=36.0)
        worker = ScanWorker(
            _SpyScanner(),
            "scan_frames",
            frames=[fr],
            scan_cfg={
                "dpi": 400,
                "include_ir": False,
                "bit_depth": 16,
                "film_type": "slide_positive",
                "multisampling": 4,
                "dual_exposure": True,
                "dual_exposure_ev": 1.5,
                "autofocus": False,
                "lock_strip_color": False,
                "skip_ae": True,
                "is_preview": False,
                "y_offset_mm": 0.0,
            },
        )
        worker.run()
        self.assertEqual(seen_worker_ms, [1])

        # 3) Backend CoolscanScanner (LS-5000 & LS-9000): scan_window + _scan_panorama_tiled force ms=1
        for product, vpd in (("LS-5000 ED", b"6Strip"), ("LS-9000 ED", b"120Strip")):
            tm = _Ma21MockTransport(product, adapter_vpd_code=vpd)
            sc = CoolscanScanner(transport=tm)
            sc.get_adapter_info()

            tm.scan_passes.clear()
            res_de = sc.scan_window(
                0.53, 2.0, 24.0, 36.0, dpi=400, include_ir=False, skip_ae=True,
                film_type="slide_positive", multisampling=4, dual_exposure=True, dual_exposure_ev=1.5,
            )
            self.assertEqual(res_de.multisampling, 1, product)
            self.assertTrue(res_de.dual_exposure, product)
            self.assertEqual(len(tm.scan_passes), 2, f"{product} DE+4x must run 2 passes (base+high)")

            tm.scan_passes.clear()
            res_ms = sc.scan_window(
                0.53, 2.0, 24.0, 36.0, dpi=400, include_ir=False, skip_ae=True,
                film_type="slide_positive", multisampling=4, dual_exposure=False,
            )
            self.assertEqual(res_ms.multisampling, 4, product)
            self.assertFalse(res_ms.dual_exposure, product)
            self.assertEqual(len(tm.scan_passes), 4, f"{product} DE=False+4x must run 4 passes")

        # Panorama tiled scan with dual_exposure=True, multisampling=4 -> 2 passes/tile, multisampling==1
        tm_pano = _Ma21MockTransport("LS-5000 ED", adapter_vpd_code=b"6Strip")
        sc_pano = CoolscanScanner(transport=tm_pano)
        sc_pano.get_adapter_info()
        tm_pano.scan_passes.clear()
        res_pano = sc_pano._scan_panorama_tiled(
            0.53, 2.0, 24.0, 65.0, dpi=400, include_ir=False, skip_ae=True,
            film_type="slide_positive", multisampling=4, dual_exposure=True, dual_exposure_ev=1.5,
        )
        self.assertEqual(res_pano.multisampling, 1)
        self.assertTrue(res_pano.dual_exposure)
        # 65 mm XPan splits into 2 tiles -> 2 * 2 = 4 passes (never 2 * 4 = 8 passes)
        self.assertEqual(len(tm_pano.scan_passes), 4)

        # 4) SimulatedCoolscanScanner parity
        sim = SimulatedCoolscanScanner(adapter_model="SA-21")
        sim_de = sim.scan_window(
            0.53, 2.0, 24.0, 36.0, dpi=400, include_ir=False, skip_ae=True,
            film_type="slide_positive", multisampling=4, dual_exposure=True, dual_exposure_ev=1.5,
        )
        self.assertEqual(sim_de.multisampling, 1)
        self.assertTrue(sim_de.dual_exposure)
        sim_ms = sim.scan_window(
            0.53, 2.0, 24.0, 36.0, dpi=400, include_ir=False, skip_ae=True,
            film_type="slide_positive", multisampling=4, dual_exposure=False,
        )
        self.assertEqual(sim_ms.multisampling, 4)


# ---------------------------------------------------------------------------
# Phase 3: IT8.7/1 calibration, ICC v2 matrix+shaper, 16-bit ICC transform & embedding
# ---------------------------------------------------------------------------
_SRGB_D50_M = np.array(
    [[0.4360747, 0.3850649, 0.1430804], [0.2225045, 0.7168786, 0.0606169], [0.0139322, 0.0971045, 0.7141733]],
    dtype=np.float64,
)
_IT8_GAMMAS = (1.80, 1.85, 1.90)
_IT8_TARGET_CODE = "E150208"


def _it8_patch_ids() -> list[str]:
    return [f"{r}{c:02d}" for r in it8.IT8_ROW_LETTERS for c in range(1, it8.IT8_MAIN_COLS + 1)] + [
        f"GS{g}" for g in range(it8.IT8_GRAY_CELLS)
    ]


def _it8_synthetic_patches() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return (linear RGB per patch, device RGB per patch encoded with per-channel gamma)."""
    rng = np.random.default_rng(87)
    lin: dict[str, np.ndarray] = {}
    for r in it8.IT8_ROW_LETTERS:
        for c in range(1, it8.IT8_MAIN_COLS + 1):
            lin[f"{r}{c:02d}"] = rng.uniform(0.03, 0.88, size=3)
    for g, y in enumerate(np.geomspace(1.0, 0.015, it8.IT8_GRAY_CELLS)):
        lin[f"GS{g}"] = np.array([y, y, y], dtype=np.float64)
    dev = {pid: np.power(v, 1.0 / np.array(_IT8_GAMMAS)) for pid, v in lin.items()}
    return lin, dev


def _it8_reference_text(lin: dict[str, np.ndarray], mode: str = "xyz") -> str:
    lines = [
        "CGATS.17",
        'ORIGINATOR "Coolscan unit test"',
        'CREATED "2026-12-15"',
        f'DESCRIPTOR "Synthetic IT8.7/1 {_IT8_TARGET_CODE}"',
        'KEYWORD "SAMPLE_ID"',
        "NUMBER_OF_FIELDS 4",
        "BEGIN_DATA_FORMAT",
        "SAMPLE_ID XYZ_X XYZ_Y XYZ_Z" if mode == "xyz" else "SAMPLE_ID LAB_L LAB_A LAB_B",
        "END_DATA_FORMAT",
        f"NUMBER_OF_SETS {len(lin)}",
        "BEGIN_DATA",
    ]
    for pid, v in lin.items():
        xyz = _SRGB_D50_M @ v
        sid = pid
        if pid.startswith("GS"):
            sid = f"GS{int(pid[2:]):02d}"  # SilverFast style GS00..GS23
        elif mode == "lab":
            sid = f"{pid[0]}{int(pid[1:])}"  # A1 style
        if mode == "xyz":
            lines.append(f"{sid} {xyz[0] * 100:.4f} {xyz[1] * 100:.4f} {xyz[2] * 100:.4f}")
        else:
            lab = it8.xyz_to_lab(xyz)
            lines.append(f"{sid} {lab[0]:.4f} {lab[1]:.4f} {lab[2]:.4f}")
    lines.append("END_DATA")
    return "\n".join(lines) + "\n"


def _it8_advanced_reference_text(lin: dict[str, np.ndarray], target_code: str = _IT8_TARGET_CODE) -> str:
    """SilverFast Advanced-style CGATS with extra header keys, extra columns, quoted fields, and non-core patches."""
    extras = {
        "M01": np.array([0.42, 0.25, 0.61], dtype=np.float64),
        "S01": np.array([0.81, 0.58, 0.14], dtype=np.float64),
        "EXT_01": np.array([0.19, 0.72, 0.44], dtype=np.float64),
        "GS24": np.array([0.008, 0.008, 0.008], dtype=np.float64),
    }
    all_items = list(lin.items()) + list(extras.items())
    lines = [
        "IT8.7/1",
        'ORIGINATOR "LaserSoft Imaging SilverFast Advanced"',
        f'DESCRIPTOR "SilverFast IT8 Advanced Target {target_code}"',
        'CREATED "2026-12-15"',
        'MANUFACTURER "LaserSoft Imaging AG"',
        'PROD_DATE "2025:02"',
        'INSTRUMENTATION "Spectrolino D50/2deg"',
        'MEASUREMENT_SOURCE "Transmissive D50"',
        "NUMBER_OF_FIELDS 9",
        "BEGIN_DATA_FORMAT",
        "PATCH_NOTE SAMPLE_ID XYZ_X XYZ_Y",
        "XYZ_Z LAB_L LAB_A LAB_B STD_DE",
        "END_DATA_FORMAT",
        f"NUMBER_OF_SETS {len(all_items)}",
        "BEGIN_DATA",
    ]
    for idx, (pid, v) in enumerate(all_items):
        xyz = _SRGB_D50_M @ v
        lab = it8.xyz_to_lab(xyz)
        sid = f"GS{int(pid[2:]):02d}" if pid.startswith("GS") and pid[2:].isdigit() else pid
        note = f'"SilverFast patch {idx:03d}"'
        lines.append(
            f"{note} {sid} {xyz[0] * 100:.4f} {xyz[1] * 100:.4f} {xyz[2] * 100:.4f} "
            f"{lab[0]:.4f} {lab[1]:.4f} {lab[2]:.4f} 0.12"
        )
    lines.append("END_DATA")
    return "\n".join(lines) + "\n"


def _barcode_strip(runs: list[int], height: int = 50, quiet: int = 30) -> np.ndarray:
    """Low-contrast label barcode (like real film labels; high-contrast bars would dominate corner detection)."""
    total = sum(runs) + 2 * quiet
    strip = np.full((height, total), 0.45, dtype=np.float32)
    x = quiet
    for k, w in enumerate(runs):
        if k % 2 == 0:  # bar
            strip[:, x : x + w] = 0.12
        x += w
    return strip


def _it8_synthetic_scene(
    dev: dict[str, np.ndarray],
    rotate_180: bool = False,
    code_symbology: str = "code39",
    gap_row_units: float = it8.IT8_GAP_ROW_UNITS,
    gs_row_units: float = it8.IT8_GS_ROW_UNITS,
) -> tuple[np.ndarray, np.ndarray]:
    """Render a 16-bit ISO 12641 / ANSI IT8.7/1-1993 dark-mounted slide scene with perspective tilt.

    Geometry: 22×12 colour grid (A01..L22) + ``gap_row_units`` column-number strip + 24×``gs_row_units``
    grayscale wedge (GS0..GS23 overhanging 1 column left and 1 column right of A01..L22).
    Returns ``(rgb16, true_corners)`` where ``true_corners`` are ``[A01, A22, L22, L01]`` in ORIGINAL image coords.
    """
    ppu = 44.0
    ml, mr, mt, mb = 1.6, 1.6, 0.8, 0.8
    grid_w, grid_h = it8.IT8_MAIN_COLS * ppu, it8.IT8_MAIN_ROWS * ppu
    total_rows = it8.IT8_MAIN_ROWS + gap_row_units + gs_row_units
    cw = int(round((ml + it8.IT8_MAIN_COLS + mr) * ppu))
    ch = int(round((mt + total_rows + mb) * ppu))
    ox, oy = ml * ppu, mt * ppu
    canon = np.full((ch, cw, 3), 0.015, dtype=np.float32)
    for pid, (u0, v0, u1, v1) in it8.get_it8_patch_boxes_norm(
        gap_row_units=gap_row_units, gs_row_units=gs_row_units
    ).items():
        x0, x1 = int(round(ox + u0 * grid_w)), int(round(ox + u1 * grid_w))
        y0, y1 = int(round(oy + v0 * grid_h)), int(round(oy + v1 * grid_h))
        canon[y0:y1, x0:x1] = dev[pid]
    if gap_row_units >= 0.6:
        lbl_mask = np.zeros((ch, cw), dtype=np.uint8)
        y_txt = int(round(oy + (it8.IT8_MAIN_ROWS + 0.68 * gap_row_units) * ppu))
        for c in range(1, it8.IT8_MAIN_COLS + 1):
            x_txt = int(round(ox + (c - 0.82) * ppu))
            cv2.putText(lbl_mask, str(c), (x_txt, y_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 255, 2, cv2.LINE_AA)
        canon[lbl_mask > 0] = 0.72
    W, H = 1900, 1400
    quad = np.array([[140, 200], [1760, 180], [1782, 1280], [128, 1262]], dtype=np.float32)
    src = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], dtype=np.float32)
    Hm = cv2.getPerspectiveTransform(src, quad)
    scene = cv2.warpPerspective(
        canon,
        Hm,
        (W, H),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.015, 0.015, 0.015),
    )
    if code_symbology == "code39":
        runs = it8._encode_code39_runs(_IT8_TARGET_CODE, narrow=3, wide=7)
    else:
        runs = it8._encode_code128_runs(_IT8_TARGET_CODE, module=3)
    strip = _barcode_strip(runs)
    sh, sw = strip.shape
    scene[30 : 30 + sh, 300 : 300 + sw, :] = strip[..., None]
    rgb16 = np.clip(np.rint(scene * 65535.0), 0, 65535).astype(np.uint16)
    grid_pts = np.array([[ox, oy], [ox + grid_w, oy], [ox + grid_w, oy + grid_h], [ox, oy + grid_h]], dtype=np.float32)
    corners = cv2.perspectiveTransform(grid_pts.reshape(-1, 1, 2), Hm).reshape(4, 2).astype(np.float64)
    if rotate_180:
        rgb16 = np.ascontiguousarray(np.rot90(rgb16, k=2))
        corners = np.stack([W - 1 - corners[:, 0], H - 1 - corners[:, 1]], axis=1)
    return rgb16, corners


def _it8_advanced_scene(
    dev: dict[str, np.ndarray],
    gap_row_units: float = it8.IT8_GAP_ROW_UNITS,
    gs_row_units: float = it8.IT8_GS_ROW_UNITS,
    rotate_180: bool = False,
    mirror: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """SilverFast *Advanced*-style ISO 12641 target: header text, high-contrast Code 39, 4 alignment marks,
    extra patch row above A, extra column right of A..L, 1..22 gap numbers, overhanging 24×2 GS0..GS23 wedge,
    white film border, slight perspective, and sensor noise.

    Returns ``(rgb16, true_grid_corners)`` (22×12 ``[A01, A22, L22, L01]`` corners in original image coords).
    """
    ppu = 40.0
    margin_l, margin_r, head, margin_b = 2.6, 2.6, 3.6, 1.6
    total_rows = it8.IT8_MAIN_ROWS + gap_row_units + gs_row_units
    cwu = margin_l + it8.IT8_MAIN_COLS + margin_r
    chu = head + 1.0 + total_rows + margin_b
    cw, ch = int(round(cwu * ppu)), int(round(chu * ppu))
    canvas = np.full((ch, cw, 3), 0.88, dtype=np.float32)  # bright film border
    ox, oy = margin_l * ppu, (head + 1.0) * ppu
    grid_w, grid_h = it8.IT8_MAIN_COLS * ppu, it8.IT8_MAIN_ROWS * ppu
    # Dark framing band behind gap + patches like real film slides
    canvas[int(round(oy + grid_h)) : int(round(oy + (it8.IT8_MAIN_ROWS + gap_row_units) * ppu)),
           int(round(ox - ppu)) : int(round(ox + grid_w + ppu))] = 0.04
    for pid, (u0, v0, u1, v1) in it8.get_it8_patch_boxes_norm(
        gap_row_units=gap_row_units, gs_row_units=gs_row_units
    ).items():
        x0, x1 = int(round(ox + u0 * grid_w)), int(round(ox + u1 * grid_w))
        y0, y1 = int(round(oy + v0 * grid_h)), int(round(oy + v1 * grid_h))
        canvas[y0:y1, x0:x1] = dev[pid]
    rng = np.random.default_rng(1203)
    # Extra patch row above A (23 cells) and extra column right of A..L (12 cells): non-core colours
    for c in range(it8.IT8_MAIN_COLS + 1):
        canvas[int(round(head * ppu)) : int(round(oy)),
               int(round(ox + c * ppu)) : int(round(ox + (c + 1) * ppu))] = rng.uniform(0.05, 0.9, 3)
    for r in range(it8.IT8_MAIN_ROWS):
        canvas[int(round(oy + r * ppu)) : int(round(oy + (r + 1) * ppu)),
               int(round(ox + grid_w)) : int(round(ox + grid_w + ppu))] = rng.uniform(0.05, 0.9, 3)
    # Column numbers 1..22 in the gap row + header text (rendered onto CV_8U masks for OpenCV 5+)
    if gap_row_units >= 0.6:
        lbl_mask = np.zeros((ch, cw), dtype=np.uint8)
        y_txt = int(round(oy + (it8.IT8_MAIN_ROWS + 0.68 * gap_row_units) * ppu))
        for c in range(1, it8.IT8_MAIN_COLS + 1):
            x_txt = int(round(ox + (c - 0.82) * ppu))
            cv2.putText(lbl_mask, str(c), (x_txt, y_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 2, cv2.LINE_AA)
        canvas[lbl_mask > 0] = 0.78
    text_mask = np.zeros((ch, cw), dtype=np.uint8)
    cv2.putText(text_mask, "SILVERFAST IT8.7/1 ADVANCED", (int(margin_l * ppu), int(1.2 * ppu)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, 255, 3, cv2.LINE_AA)
    canvas[text_mask > 0] = 0.05
    strip = _barcode_strip(it8._encode_code39_runs(_IT8_TARGET_CODE, narrow=3, wide=7), height=int(1.2 * ppu))
    strip = np.where(strip < 0.3, 0.04, 0.88).astype(np.float32)
    sh, sw = strip.shape
    canvas[int(1.8 * ppu) : int(1.8 * ppu) + sh, int(margin_l * ppu) : int(margin_l * ppu) + sw] = strip[..., None]
    for mx, my in ((0.55, 0.55), (cwu - 0.55, 0.55), (cwu - 0.55, chu - 0.55), (0.55, chu - 0.55)):
        c0 = (int(mx * ppu), int(my * ppu))
        cv2.circle(canvas, c0, int(0.28 * ppu), (0.02, 0.02, 0.02), -1, cv2.LINE_AA)
        cv2.line(canvas, (c0[0] - int(0.45 * ppu), c0[1]), (c0[0] + int(0.45 * ppu), c0[1]), (0.02, 0.02, 0.02), 2)
        cv2.line(canvas, (c0[0], c0[1] - int(0.45 * ppu)), (c0[0], c0[1] + int(0.45 * ppu)), (0.02, 0.02, 0.02), 2)

    W, H = 1900, 1400
    quad = np.array([[150, 100], [1750, 82], [1768, 1308], [138, 1290]], dtype=np.float32)
    src = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], dtype=np.float32)
    Hm = cv2.getPerspectiveTransform(src, quad)
    scene = cv2.warpPerspective(canvas, Hm, (W, H), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=(0.015, 0.015, 0.015))
    scene = np.clip(scene + rng.normal(0.0, 0.004, size=scene.shape).astype(np.float32), 0.0, 1.0)
    grid_pts = np.array([[ox, oy], [ox + grid_w, oy], [ox + grid_w, oy + grid_h], [ox, oy + grid_h]], dtype=np.float32)
    corners = cv2.perspectiveTransform(grid_pts.reshape(-1, 1, 2), Hm).reshape(4, 2).astype(np.float64)
    rgb16 = np.clip(np.rint(scene * 65535.0), 0, 65535).astype(np.uint16)
    if rotate_180:
        rgb16 = np.ascontiguousarray(np.rot90(rgb16, k=2))
        corners = np.stack([W - 1 - corners[:, 0], H - 1 - corners[:, 1]], axis=1)
    if mirror:
        rgb16 = np.ascontiguousarray(rgb16[:, ::-1])
        corners = np.stack([W - 1 - corners[:, 0], corners[:, 1]], axis=1)
    return rgb16, corners


class TestIt8CalibrationPhase3(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])
        cls._lin, cls._dev = _it8_synthetic_patches()
        cls._ref_text = _it8_reference_text(cls._lin, "xyz")
        cls._ref = it8.parse_cgats_reference(cls._ref_text)
        cls._scene16, cls._corners = _it8_synthetic_scene(cls._dev, rotate_180=False)
        cls._tmp = tempfile.TemporaryDirectory()
        cls._ref_path = Path(cls._tmp.name) / f"{_IT8_TARGET_CODE}.txt"
        cls._ref_path.write_text(cls._ref_text, encoding="utf-8")
        ps = it8.extract_it8_patches(cls._scene16, cls._corners, inner_margin=0.30)
        cls._result = it8.BuiltinMatrixShaperGenerator().generate(ps, cls._ref, profile_name="Unit IT8")
        cls._icc_path = Path(cls._tmp.name) / "unit_it8.icc"
        cls._icc_path.write_bytes(cls._result.icc_bytes)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    # -- CGATS --------------------------------------------------------------
    def test_cgats_parser_xyz_lab_and_id_normalization(self) -> None:
        ref_xyz = self._ref
        self.assertEqual(ref_xyz.target_id, _IT8_TARGET_CODE)
        self.assertEqual(ref_xyz.originator, "Coolscan unit test")
        self.assertEqual(len(ref_xyz.patches_xyz_d50), 264 + 24)
        self.assertIn("GS0", ref_xyz.patches_xyz_d50)  # GS00 -> GS0
        self.assertIn("GS23", ref_xyz.patches_xyz_d50)
        self.assertIn("A01", ref_xyz.patches_xyz_d50)
        # XYZ 0..100 scaled to 0..1 (GS0 is white -> D50)
        for got, exp in zip(ref_xyz.patches_xyz_d50["GS0"], it8.D50_XYZ):
            self.assertAlmostEqual(got, exp, delta=2e-3)

        ref_lab = it8.parse_cgats_reference(_it8_reference_text(self._lin, "lab"))
        self.assertIn("A01", ref_lab.patches_xyz_d50)  # A1 -> A01
        self.assertIn("GS12", ref_lab.patches_xyz_d50)
        for pid in ("A01", "F11", "L22", "GS7", "GS23"):
            np.testing.assert_allclose(
                ref_lab.patches_xyz_d50[pid], ref_xyz.patches_xyz_d50[pid], atol=2e-3
            )

        # Path input + DMIN/DMAX aliases
        dm = it8.parse_cgats_reference(
            "BEGIN_DATA_FORMAT\nSAMPLE_ID XYZ_X XYZ_Y XYZ_Z\nEND_DATA_FORMAT\nBEGIN_DATA\n"
            "Dmin 90.0 93.0 76.0\nDmax 1.0 1.1 0.9\nEND_DATA\n"
        )
        self.assertIn("DMIN", dm.patches_xyz_d50)
        self.assertEqual(dm.patches_xyz_d50["GS0"], dm.patches_xyz_d50["DMIN"])
        self.assertEqual(dm.patches_xyz_d50["GS23"], dm.patches_xyz_d50["DMAX"])
        from_path = it8.parse_cgats_reference(self._ref_path)
        self.assertEqual(len(from_path.patches_xyz_d50), len(ref_xyz.patches_xyz_d50))
        self.assertEqual(from_path.source_path, str(self._ref_path))
        with self.assertRaises(ValueError):
            it8.parse_cgats_reference("not a cgats file\n")

    # -- end-to-end calibration ----------------------------------------------
    def test_synthetic_it8_end_to_end_calibration_and_icc_validity(self) -> None:
        from PIL import ImageCms

        # explicit upright corners
        rep = self._result.report
        self.assertEqual(rep.n_patches, 264 + 24)
        self.assertLess(rep.mean_de2000, 1.0)
        self.assertLess(rep.max_de2000, 2.0)
        self.assertLess(rep.gray_mean_de2000, 1.0)
        ok, msg = it8.validate_icc_profile(self._result.icc_bytes)
        self.assertTrue(ok, msg)
        prof = ImageCms.getOpenProfile(io.BytesIO(self._result.icc_bytes))
        self.assertIn("Unit IT8", ImageCms.getProfileDescription(prof))
        self.assertEqual(self._result.icc_bytes[16:20], b"RGB ")
        self.assertEqual(self._result.icc_bytes[12:16], b"scnr")
        ok_p, _ = it8.validate_icc_profile(self._icc_path)
        self.assertTrue(ok_p)
        # per-channel gamma estimates reflect the synthetic 1.80/1.85/1.90 encode (linearising exponent)
        for g_est, g_true in zip(rep.trc_gamma_est, _IT8_GAMMAS):
            self.assertAlmostEqual(g_est, g_true, delta=0.15)
        self.assertEqual(self._result.generator_name, "builtin-matrix-shaper")

        # auto-detected corners on a perspective-tilted scene with dark mount, upright and 180° rotated
        for rotate in (False, True):
            scene, true_c = _it8_synthetic_scene(self._dev, rotate_180=rotate)
            det_c, det_rot = it8.detect_it8_corners(scene)
            diag = float(np.hypot(*scene.shape[:2]))
            err = float(np.max(np.linalg.norm(det_c - true_c, axis=1))) / diag
            self.assertLess(err, 0.03, f"rotate={rotate} corner error {err:.4f}")
            self.assertEqual(det_rot, 180 if rotate else 0)
            ps = it8.extract_it8_patches(scene, det_c, inner_margin=0.30)
            self.assertEqual(ps.rotation_applied_deg, 180 if rotate else 0)
            self.assertEqual(ps.warped_preview_u8.ndim, 3)
            res = it8.BuiltinMatrixShaperGenerator().generate(ps, self._ref)
            self.assertLess(res.report.mean_de2000, 1.0, f"rotate={rotate}")
            self.assertLess(res.report.max_de2000, 2.0, f"rotate={rotate}")
            self.assertTrue(it8.validate_icc_profile(res.icc_bytes)[0])

        # Missing patches -> clear error (never silent garbage)
        ps_few = it8.IT8PatchSet(
            corners_xy=self._corners, patches_rgb={"GS0": np.ones(3), "GS1": np.ones(3) * 0.5},
            warped_preview_u8=np.zeros((4, 4, 3), np.uint8),
        )
        with self.assertRaises(ValueError):
            it8.BuiltinMatrixShaperGenerator().generate(ps_few, self._ref)

    def test_builtin_output_icc_and_float_transform_matches_littlecms(self) -> None:
        from PIL import Image, ImageCms

        for space in it8.OUTPUT_COLOR_SPACES:
            icc = it8.build_builtin_output_icc(space)
            ok, msg = it8.validate_icc_profile(icc)
            self.assertTrue(ok, f"{space}: {msg}")
        # float32 matrix+shaper path agrees with LittleCMS on a ramp (sRGB output)
        ramp = np.linspace(0.02, 0.98, 64, dtype=np.float32)
        img = np.stack(
            [np.tile(ramp, (4, 1)), np.tile(ramp[::-1], (4, 1)), np.tile(np.roll(ramp, 9), (4, 1))], axis=-1
        )
        got = it8.apply_icc_profile_f32(img, self._icc_path, "sRGB")
        src_p = ImageCms.ImageCmsProfile(io.BytesIO(self._result.icc_bytes))
        dst_p = ImageCms.ImageCmsProfile(io.BytesIO(it8.build_builtin_output_icc("sRGB")))
        xf = ImageCms.buildTransform(src_p, dst_p, "RGB", "RGB", renderingIntent=1)
        img8 = np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)
        ref8 = np.asarray(ImageCms.applyTransform(Image.fromarray(img8, "RGB"), xf), dtype=np.float32) / 255.0
        got8 = it8.apply_icc_profile_f32(img8.astype(np.float32) / 255.0, self._icc_path, "sRGB")
        self.assertLess(float(np.max(np.abs(got8 - ref8))), 0.02)
        self.assertEqual(got.shape, img.shape)
        self.assertEqual(got.dtype, np.float32)

    # -- barcode & reference fetch --------------------------------------------
    def test_target_code_barcodes_and_reference_fetch_cache_and_offline(self) -> None:
        for symbology in ("code39", "code128"):
            for rotate in (False, True):
                scene, corners = _it8_synthetic_scene(self._dev, rotate_180=rotate, code_symbology=symbology)
                code = it8.detect_it8_target_code(scene, corners)
                self.assertEqual(code, _IT8_TARGET_CODE, f"{symbology} rotate={rotate}")
        self.assertIsNone(it8.detect_it8_target_code(np.full((200, 300, 3), 20000, dtype=np.uint16)))

        # cache hit: no network involved
        with tempfile.TemporaryDirectory() as cache:
            shutil.copy(self._ref_path, Path(cache) / f"{_IT8_TARGET_CODE}.txt")
            p, msg = it8.fetch_it8_reference(_IT8_TARGET_CODE, cache_dir=cache, index_urls=["file:///nonexistent"])
            self.assertIsNotNone(p)
            self.assertEqual(Path(p).name, f"{_IT8_TARGET_CODE}.txt")
            self.assertTrue(msg)

        # offline / missing: never raises, returns (None, message)
        with tempfile.TemporaryDirectory() as cache:
            missing_index = (Path(cache) / "no_such_index.html").as_uri()
            p2, msg2 = it8.fetch_it8_reference("Z999999", cache_dir=cache, index_urls=[missing_index])
            self.assertIsNone(p2)
            self.assertTrue(isinstance(msg2, str) and len(msg2) > 5)
            p3, msg3 = it8.fetch_it8_reference("", cache_dir=cache)
            self.assertIsNone(p3)
            self.assertTrue(msg3)
            # index page with a matching link -> downloaded, parsed, cached
            idx = Path(cache) / "index.html"
            idx.write_text(f'<a href="{self._ref_path.as_uri()}">ref</a>', encoding="utf-8")
            p4, msg4 = it8.fetch_it8_reference(_IT8_TARGET_CODE, cache_dir=cache, index_urls=[idx.as_uri()])
            self.assertIsNotNone(p4, msg4)
            self.assertTrue(Path(p4).is_file())

    # -- processing: ICC transform, slide auto-levels bypass, embedding ---------
    @staticmethod
    def _slide_frame(border: int, seed: int = 5) -> np.ndarray:
        rng = np.random.default_rng(seed)
        img = np.empty((120, 160, 3), dtype=np.uint16)
        img[:] = (rng.uniform(0.2, 0.6, size=(1, 1, 3)) * 65535.0).astype(np.uint16)
        img[30:90, 40:120] = np.array([30000, 21000, 12000], dtype=np.uint16)  # interior patch
        img[:12] = border
        img[-12:] = border
        img[:, :12] = border
        img[:, -12:] = border
        return img

    def _develop16(self, raw: np.ndarray, **kw) -> np.ndarray:
        params = RenderParams(film_type="slide_positive", ir_dust_removal=False, sharpness=0.0, **kw)
        return develop_film_frame(raw, params, output_16bit=True)

    def test_icc_transform_bypasses_slide_auto_levels_and_saturation(self) -> None:
        bright, dark = self._slide_frame(64000), self._slide_frame(1500)
        interior = (slice(30, 90), slice(40, 120))
        for space in it8.OUTPUT_COLOR_SPACES:
            kw = dict(icc_profile_path=str(self._icc_path), icc_output_space=space)
            out_b, out_d = self._develop16(bright, **kw), self._develop16(dark, **kw)
            self.assertEqual(out_b.dtype, np.uint16)
            self.assertTrue(
                np.array_equal(out_b[interior], out_d[interior]),
                f"{space}: interior must be independent of border (auto-levels bypassed)",
            )
            # equals the direct float ICC transform (no 1/2.2 gamma, default saturation 1.0 neutral)
            expected = it8.apply_icc_profile_f32(bright.astype(np.float32) / 65535.0, self._icc_path, space)
            expected16 = np.clip(expected * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
            diff = np.abs(out_b[interior].astype(np.int32) - expected16[interior].astype(np.int32))
            self.assertLessEqual(int(diff.max()), 3, f"{space} max diff {int(diff.max())}")
        # output color spaces really differ
        srgb = self._develop16(bright, icc_profile_path=str(self._icc_path), icc_output_space="sRGB")
        adobe = self._develop16(bright, icc_profile_path=str(self._icc_path), icc_output_space="AdobeRGB")
        self.assertGreater(int(np.abs(srgb[interior].astype(np.int32) - adobe[interior].astype(np.int32)).max()), 500)

        # Baseline: without ICC, default slide auto-levels makes the interior depend on the border
        base_b, base_d = self._develop16(bright), self._develop16(dark)
        self.assertFalse(np.array_equal(base_b[interior], base_d[interior]))
        # slide_auto_levels=False (no ICC): exposure invariant across borders, fixed lo/hi
        fix_b = self._develop16(bright, slide_auto_levels=False)
        fix_d = self._develop16(dark, slide_auto_levels=False)
        self.assertTrue(np.array_equal(fix_b[interior], fix_d[interior]))
        # linear_raw_mode: pure linear values (orientation only)
        lin_out = self._develop16(bright, linear_raw_mode=True)
        self.assertLessEqual(int(np.abs(lin_out.astype(np.int32) - bright.astype(np.int32)).max()), 1)
        lin_rot = self._develop16(bright, linear_raw_mode=True, rotation_deg=90)
        self.assertEqual(lin_rot.shape, (160, 120, 3))
        # missing ICC path silently falls back to the non-ICC pipeline
        fb = self._develop16(bright, icc_profile_path=str(Path(self._tmp.name) / "missing.icc"))
        self.assertTrue(np.array_equal(fb, base_b))
        # negative film pipeline untouched by ICC fields
        neg = develop_film_frame(
            bright, RenderParams(film_type="color_negative", ir_dust_removal=False, sharpness=0.0), output_16bit=True
        )
        neg_icc = develop_film_frame(
            bright,
            RenderParams(
                film_type="color_negative", ir_dust_removal=False, sharpness=0.0,
                icc_profile_path=str(self._icc_path),
            ),
            output_16bit=True,
        )
        self.assertTrue(np.array_equal(neg, neg_icc))

    def test_save_image_embeds_icc_in_16bit_tiff_and_jpeg(self) -> None:
        from PIL import Image

        icc = it8.build_builtin_output_icc("Display P3")
        rng = np.random.default_rng(3)
        img16 = rng.integers(0, 65535, size=(40, 56, 3), dtype=np.uint16)
        with tempfile.TemporaryDirectory() as tmp:
            tif = Path(tmp) / "한글_슬라이드_ICC.tif"
            jpg = Path(tmp) / "한글_슬라이드_ICC.jpg"
            save_image(img16, str(tif), dpi=4000, icc_profile=icc)
            save_image(img16, str(jpg), dpi=4000, jpeg_quality=95, icc_profile=icc)
            with Image.open(jpg) as im:
                self.assertEqual(im.info.get("icc_profile"), icc)
                self.assertEqual(round(im.info["dpi"][0]), 4000)
            # 16-bit TIFF: pixels bit-exact, ICC tag (34675) + DPI preserved
            data = np.fromfile(str(tif), dtype=np.uint8)
            dec = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
            self.assertEqual(dec.dtype, np.uint16)
            self.assertTrue(np.array_equal(cv2.cvtColor(dec, cv2.COLOR_BGR2RGB), img16))
            raw = tif.read_bytes()
            self.assertIn(icc, raw)
            try:
                with Image.open(tif) as im:
                    self.assertEqual(im.info.get("icc_profile"), icc)
                    self.assertEqual(round(im.info["dpi"][0]), 4000)
            except Exception:  # Pillow cannot open 16-bit RGB TIFF on some versions: verify via raw IFD
                endian = "<" if raw[:2] == b"II" else ">"
                ifd = struct.unpack(endian + "I", raw[4:8])[0]
                n = struct.unpack(endian + "H", raw[ifd : ifd + 2])[0]
                tags = {
                    struct.unpack(endian + "H", raw[ifd + 2 + 12 * i : ifd + 4 + 12 * i])[0]
                    for i in range(n)
                }
                self.assertIn(34675, tags)
        # 8-bit TIFF with ICC
        with tempfile.TemporaryDirectory() as tmp:
            tif8 = Path(tmp) / "eight.tif"
            save_image((img16 >> 8).astype(np.uint8), str(tif8), dpi=300, icc_profile=icc)
            dec8 = cv2.imdecode(np.fromfile(str(tif8), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            self.assertEqual(dec8.dtype, np.uint8)
            self.assertTrue(np.array_equal(cv2.cvtColor(dec8, cv2.COLOR_BGR2RGB), (img16 >> 8).astype(np.uint8)))
            with Image.open(tif8) as im:
                self.assertEqual(im.info.get("icc_profile"), icc)
        # No-ICC path unchanged (no profile tag)
        with tempfile.TemporaryDirectory() as tmp:
            plain = Path(tmp) / "plain.tif"
            save_image(img16, str(plain), dpi=4000)
            self.assertNotIn(icc, plain.read_bytes())

    # -- headless GUI ----------------------------------------------------------
    def test_it8_dialog_headless_workflow(self) -> None:
        from unittest import mock

        from coolscan.gui import it8_dialog as dlg_mod

        scene, true_c = _it8_synthetic_scene(self._dev, rotate_180=True)
        with tempfile.TemporaryDirectory() as tmp:
            dlg = dlg_mod.IT8CalibrationDialog(None, rgb=scene, default_dir=tmp, dpi=4000)
            try:
                # auto corners: 180° scan is rotated upright in the dialog, corners carried along
                c = dlg._canvas.corners()
                upright_true = self._corners
                diag = float(np.hypot(*scene.shape[:2]))
                self.assertLess(float(np.max(np.linalg.norm(c - upright_true, axis=1))) / diag, 0.03)
                self.assertEqual(dlg._rgb.shape, scene.shape)
                self.assertTrue(np.array_equal(dlg._rgb, np.rot90(scene, 2)))
                self.assertEqual(dlg._edit_code.text(), _IT8_TARGET_CODE)
                self.assertFalse(dlg._btn_save.isEnabled())

                # rotate/flip transforms carry the corners; double application restores the original
                base_rgb, base_c = dlg._rgb.copy(), dlg._canvas.corners().copy()
                for kind, times in (("180", 2), ("flip", 2), ("cw90", 4)):
                    for _ in range(times):
                        dlg._apply_transform(kind)
                    self.assertTrue(np.array_equal(dlg._rgb, base_rgb), kind)
                    np.testing.assert_allclose(dlg._canvas.corners(), base_c, atol=1.5, err_msg=kind)
                dlg._apply_transform("cw90")
                self.assertEqual(dlg._rgb.shape[:2], (base_rgb.shape[1], base_rgb.shape[0]))
                for _ in range(3):
                    dlg._apply_transform("cw90")

                # generating before a reference is loaded shows an info box instead of crashing
                with mock.patch.object(dlg_mod, "QMessageBox") as mb:
                    dlg._on_generate()
                    self.assertTrue(mb.information.called)
                self.assertIsNone(dlg._result)

                # load reference, generate, report text
                dlg._load_reference(str(self._ref_path), "")
                self.assertIn(_IT8_TARGET_CODE, dlg._lbl_ref.text())
                dlg._on_generate()
                self.assertIsNotNone(dlg._result)
                report_txt = dlg._txt_report.toPlainText()
                self.assertIn("패치 수: 288", report_txt)
                self.assertIn("ΔE2000", report_txt)
                self.assertTrue(dlg._btn_save.isEnabled())
                self.assertTrue(dlg._btn_apply.isEnabled())
                self.assertLess(dlg._result.report.mean_de2000, 1.0)

                # moving a corner invalidates the result
                dlg._canvas.set_corners(dlg._canvas.corners() + 3.0)
                dlg._canvas.cornersChanged.emit()
                self.assertFalse(dlg._btn_save.isEnabled())
                dlg._canvas.set_corners(base_c)
                dlg._on_generate()
                self.assertTrue(dlg._btn_save.isEnabled())

                # save + apply -> iccApplied(path) emitted with a valid .icc file
                applied: list[str] = []
                dlg.iccApplied.connect(applied.append)
                out_icc = str(Path(tmp) / "dialog_out.icc")
                with mock.patch.object(dlg_mod.QFileDialog, "getSaveFileName", return_value=(out_icc, "")), \
                        mock.patch.object(dlg_mod, "QMessageBox"):
                    dlg._on_save_icc(True)
                self.assertEqual(applied, [out_icc])
                self.assertEqual(dlg.saved_icc_path, out_icc)
                self.assertTrue(it8.validate_icc_profile(out_icc)[0])
            finally:
                dlg.close()

    def test_main_window_icc_controls_settings_and_meta_badge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "icc_ui.ini")
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                _wait_window_ready(win)
                win._chk_auto_save.setChecked(False)
                self.assertLessEqual(win.minimumSizeHint().width(), 1340)

                # default OFF; hidden for negative film
                self.assertFalse(win._chk_slide_auto_levels.isChecked())
                self.assertTrue(win._chk_slide_auto_levels.isHidden())
                idx_slide = win._combo_film_type.findData("slide_positive")
                win._combo_film_type.setCurrentIndex(idx_slide)
                self.assertFalse(win._chk_slide_auto_levels.isHidden())
                self.assertTrue(win._chk_slide_auto_levels.isEnabled())
                self.assertFalse(win._chk_slide_auto_levels.isChecked())

                # params injection: auto-levels follows the checkbox, ICC fields default off
                p0 = win._effective_frame_params(RenderParams(film_type="slide_positive"))
                self.assertFalse(p0.slide_auto_levels)
                self.assertIsNone(p0.icc_profile_path)
                win._chk_slide_auto_levels.setChecked(True)
                self.assertTrue(win._effective_frame_params(RenderParams(film_type="slide_positive")).slide_auto_levels)

                # load ICC (valid) -> disables auto-levels checkbox, label & clear button
                win._set_icc_profile(str(self._icc_path), refresh=False)
                self.assertFalse(win._chk_slide_auto_levels.isEnabled())
                self.assertTrue(win._btn_icc_clear.isEnabled())
                self.assertIn(self._icc_path.name, win._lbl_icc_profile.text())
                win._combo_icc_space.setCurrentIndex(win._combo_icc_space.findData("AdobeRGB"))
                win._chk_icc_embed.setChecked(False)
                p1 = win._effective_frame_params(RenderParams(film_type="slide_positive"))
                self.assertEqual(p1.icc_profile_path, str(self._icc_path))
                self.assertEqual(p1.icc_output_space, "AdobeRGB")
                self.assertFalse(p1.icc_embed_profile)
                self.assertFalse(p1.slide_auto_levels)  # bypassed while ICC active even if checked

                # Tab 2 live preview meta badge shows ICC (name -> space)
                win._chk_icc_embed.setChecked(True)
                rendered: list[int] = []
                win._preview_worker.previewReady.connect(lambda g, _r: rendered.append(int(g)))
                dummy = ScanResult(
                    rgb=self._slide_frame(30000), ir=None, dpi=400, bit_depth=16,
                    width_px=160, height_px=120, x_mm=0.0, y_mm=0.0, w_mm=24.0, h_mm=36.0,
                )
                win._on_frame_previewed(1, dummy, req_length_mm=36.0)
                deadline = time.monotonic() + 8.0
                while time.monotonic() < deadline and win._preview_gen not in rendered:
                    QCoreApplication.processEvents()
                    time.sleep(0.005)
                QCoreApplication.processEvents()
                self.assertIn("ICC (", win._lbl_dev_meta.text())
                self.assertIn(self._icc_path.name, win._lbl_dev_meta.text())
                self.assertIn("AdobeRGB", win._lbl_dev_meta.text())
                win._save_settings()
            finally:
                _close_window_cleanly(win)

            s = QSettings(ini_path, QSettings.IniFormat)
            self.assertEqual(s.value("develop/icc_profile_path", type=str), str(self._icc_path))
            self.assertEqual(s.value("develop/icc_output_space", type=str), "AdobeRGB")
            self.assertTrue(s.value("develop/icc_embed_profile", False, type=bool))
            self.assertTrue(s.value("develop/slide_auto_levels", False, type=bool))

            win2 = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                _wait_window_ready(win2)
                self.assertEqual(win2._icc_profile_path, str(self._icc_path))
                self.assertEqual(win2._combo_icc_space.currentData(), "AdobeRGB")
                self.assertTrue(win2._chk_icc_embed.isChecked())
                self.assertTrue(win2._chk_slide_auto_levels.isChecked())
                self.assertFalse(win2._chk_slide_auto_levels.isEnabled())  # ICC active
                # clear ICC -> auto-levels checkbox re-enabled, label reset
                win2._on_icc_clear_clicked()
                self.assertIsNone(win2._icc_profile_path)
                self.assertTrue(win2._chk_slide_auto_levels.isEnabled())
                self.assertFalse(win2._btn_icc_clear.isEnabled())
                self.assertIn("없음", win2._lbl_icc_profile.text())
                # a missing profile path in settings is ignored on load
                self.assertLessEqual(win2.minimumSizeHint().width(), 1340)
            finally:
                _close_window_cleanly(win2)

            # stale settings path pointing at a deleted file is dropped
            QSettings(ini_path, QSettings.IniFormat).setValue("develop/icc_profile_path", str(Path(tmp) / "gone.icc"))
            win3 = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                _wait_window_ready(win3)
                self.assertIsNone(win3._icc_profile_path)
            finally:
                _close_window_cleanly(win3)

    # -- SilverFast Standard & Advanced IT8 enhancements (ISO 12641 geometry) --
    def test_silverfast_advanced_core288_corner_detection_and_calibration(self) -> None:
        g0 = it8.IT8_GAP_ROW_UNITS
        cases = [
            (g0, False, False, 0),
            (g0, True, False, 180),
            (g0, False, True, 180),
        ]
        for gap, rotate, mirror, exp_rot in cases:
            with self.subTest(gap=gap, rotate=rotate, mirror=mirror):
                scene, true_c = _it8_advanced_scene(
                    self._dev, gap_row_units=gap, rotate_180=rotate, mirror=mirror
                )
                det_c, det_rot = it8.detect_it8_corners(scene, gap_row_units=gap)
                diag = float(np.hypot(*scene.shape[:2]))
                err = float(np.max(np.linalg.norm(det_c - true_c, axis=1))) / diag
                self.assertLess(err, 0.03, f"core-288 A01..L22 corner error {err:.4f} (rot={rotate}, mirror={mirror})")
                self.assertEqual(det_rot, exp_rot)
                x, y = det_c[:, 0], det_c[:, 1]
                signed = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
                if mirror:
                    self.assertLess(signed, 0.0, "mirrored target must produce counter-clockwise canonical order")
                else:
                    self.assertGreater(signed, 0.0)
                ps = it8.extract_it8_patches(scene, det_c, inner_margin=0.30, gap_row_units=gap)
                res = it8.BuiltinMatrixShaperGenerator().generate(ps, self._ref)
                self.assertEqual(res.report.n_patches, 288)
                self.assertLess(res.report.mean_de2000, 1.0)
                self.assertLess(res.report.max_de2000, 2.0)
                self.assertTrue(it8.validate_icc_profile(res.icc_bytes)[0])

    def test_gap_row_units_boxes_clamping_and_extraction(self) -> None:
        self.assertAlmostEqual(it8.IT8_GAP_ROW_UNITS, 1.10, places=6)
        self.assertAlmostEqual(it8.IT8_GS_ROW_UNITS, 2.0, places=6)

        default_boxes = it8.get_it8_patch_boxes_norm()
        explicit_default = it8.get_it8_patch_boxes_norm(gap_row_units=1.10, gs_row_units=2.0)
        self.assertEqual(len(default_boxes), 288)
        self.assertEqual(default_boxes, explicit_default)

        # Clamped to [0.0, 2.0]
        self.assertEqual(it8.get_it8_patch_boxes_norm(-0.75), it8.get_it8_patch_boxes_norm(0.0))
        self.assertEqual(it8.get_it8_patch_boxes_norm(3.25), it8.get_it8_patch_boxes_norm(2.0))

        # ISO 12641 horizontal overhangs: A01..L22 in [0,1]x[0,1]; GS0 at [-1/22, 0], GS1..GS22 aligned, GS23 at [1, 23/22]
        self.assertAlmostEqual(default_boxes["A01"][0], 0.0, places=9)
        self.assertAlmostEqual(default_boxes["A01"][1], 0.0, places=9)
        self.assertAlmostEqual(default_boxes["L22"][2], 1.0, places=9)
        self.assertAlmostEqual(default_boxes["L22"][3], 1.0, places=9)
        self.assertAlmostEqual(default_boxes["GS0"][0], -1.0 / 22.0, places=9)
        self.assertAlmostEqual(default_boxes["GS0"][2], 0.0, places=9)
        self.assertAlmostEqual(default_boxes["GS1"][0], 0.0, places=9)
        self.assertAlmostEqual(default_boxes["GS1"][2], 1.0 / 22.0, places=9)
        self.assertAlmostEqual(default_boxes["GS22"][0], 21.0 / 22.0, places=9)
        self.assertAlmostEqual(default_boxes["GS22"][2], 1.0, places=9)
        self.assertAlmostEqual(default_boxes["GS23"][0], 1.0, places=9)
        self.assertAlmostEqual(default_boxes["GS23"][2], 23.0 / 22.0, places=9)

        # GS boxes shift proportionally with gap: v0 = (12 + g) / 12, v1 = (12 + g + 2.0) / 12
        prev_v0 = -1.0
        for g in (0.0, 0.5, 1.10, 1.5, 2.0):
            boxes = it8.get_it8_patch_boxes_norm(gap_row_units=g)
            self.assertEqual(len(boxes), 288)
            _, gs_v0, _, gs_v1 = boxes["GS0"]
            _, l_v0, _, l_v1 = boxes["L22"]
            self.assertAlmostEqual(l_v1, 1.0, places=9)
            self.assertAlmostEqual(gs_v0, (12.0 + g) / 12.0, places=9)
            self.assertAlmostEqual(gs_v1, (12.0 + g + 2.0) / 12.0, places=9)
            self.assertGreater(gs_v0, prev_v0)
            prev_v0 = gs_v0

        # Extraction on a gap=1.60 synthetic ISO target: matched gap < 1.0 ΔE2000, mismatched degrades accuracy
        scene_g, corners_g = _it8_synthetic_scene(self._dev, gap_row_units=1.60)
        ps_ok = it8.extract_it8_patches(scene_g, corners_g, inner_margin=0.30, gap_row_units=1.60)
        res_ok = it8.BuiltinMatrixShaperGenerator().generate(ps_ok, self._ref)
        self.assertLess(res_ok.report.mean_de2000, 1.0)
        self.assertLess(res_ok.report.max_de2000, 2.0)
        self.assertLess(res_ok.report.gray_mean_de2000, 1.0)

        ps_bad = it8.extract_it8_patches(scene_g, corners_g, inner_margin=0.30, gap_row_units=0.5)
        res_bad = it8.BuiltinMatrixShaperGenerator().generate(ps_bad, self._ref)
        self.assertGreater(res_bad.report.mean_de2000, res_ok.report.mean_de2000 + 2.0)
        self.assertGreater(res_bad.report.gray_mean_de2000, res_ok.report.gray_mean_de2000 + 0.5)

    def test_silverfast_advanced_cgats_reference_and_core_matching(self) -> None:
        adv_text = _it8_advanced_reference_text(self._lin, target_code="FA210415")
        ref = it8.parse_cgats_reference(adv_text)
        self.assertEqual(ref.target_id, "FA210415")
        self.assertEqual(len(ref.patches_xyz_d50), 292)
        for extra_id in ("M01", "S01", "EXT_01", "GS24"):
            self.assertIn(extra_id, ref.patches_xyz_d50)
        self.assertEqual(it8.count_core_patches(ref), (292, 288))

        ps = it8.extract_it8_patches(self._scene16, self._corners, inner_margin=0.30)
        res = it8.BuiltinMatrixShaperGenerator().generate(ps, ref, profile_name="Advanced IT8")
        self.assertEqual(res.report.n_patches, 288)
        self.assertLess(res.report.mean_de2000, 1.0)
        self.assertLess(res.report.max_de2000, 2.0)
        self.assertTrue(it8.validate_icc_profile(res.icc_bytes)[0])

    def test_silverfast_target_code_regex_and_ranked_local_lookup(self) -> None:
        valid_codes = (
            "E150208",
            "E150208A",
            "E150208-1",
            "F3100405",
            "K3061212",
            "A210415",
            "FA210415",
            "R210113",
            "T210111",
        )
        for code in valid_codes:
            m = it8._TARGET_CODE_RE.search(f"SilverFast Target {code} (IT8.7/1)")
            self.assertIsNotNone(m, f"should match {code}")
            self.assertEqual(m.group(1), code)

        invalid_tokens = ("2015:02", "2015:02:08", "20150208", "ABC150208", "E12345", "12345678")
        for tok in invalid_tokens:
            self.assertIsNone(it8._TARGET_CODE_RE.search(tok), f"must not match {tok}")

        # Case-insensitive ranked local lookup: exact stem > delimited > substring
        with tempfile.TemporaryDirectory() as cache:
            cdir = Path(cache)
            exact = cdir / "e150208.it8"
            delimited = cdir / "sf_e150208_ref.txt"
            substr_a = cdir / "E150208A.it8"
            substr_b = cdir / "myE150208ref.txt"
            for p in (exact, delimited, substr_a, substr_b):
                shutil.copy(self._ref_path, p)

            p1, _ = it8.fetch_it8_reference("E150208", cache_dir=cdir, index_urls=["file:///nonexistent"])
            self.assertEqual(Path(p1).name, "e150208.it8")

            exact.unlink()
            p2, _ = it8.fetch_it8_reference("e150208", cache_dir=cdir, index_urls=["file:///nonexistent"])
            self.assertEqual(Path(p2).name, "sf_e150208_ref.txt")

            delimited.unlink()
            p3, _ = it8.fetch_it8_reference("E150208", cache_dir=cdir, index_urls=["file:///nonexistent"])
            self.assertIn(Path(p3).name, {"E150208A.it8", "myE150208ref.txt"})

            p4, _ = it8.fetch_it8_reference("e150208a", cache_dir=cdir, index_urls=["file:///nonexistent"])
            self.assertEqual(Path(p4).name, "E150208A.it8")

    def test_it8_dialog_advanced_ui_gap_sync_and_core_match_status(self) -> None:
        from unittest import mock

        from PyQt5.QtWidgets import QLabel
        from coolscan.gui import it8_dialog as dlg_mod

        self.assertEqual(dlg_mod._HANDLE_LABELS, ("A01", "A22", "L22", "L01"))

        with tempfile.TemporaryDirectory() as tmp:
            adv_ref_path = Path(tmp) / "FA210415.txt"
            adv_ref_path.write_text(_it8_advanced_reference_text(self._lin, target_code="FA210415"), encoding="utf-8")

            detect_calls: list[float] = []

            def _fake_detect(_rgb: np.ndarray, gap_row_units: float = it8.IT8_GAP_ROW_UNITS) -> tuple[np.ndarray, int]:
                detect_calls.append(float(gap_row_units))
                return self._corners.copy(), 0

            with mock.patch.object(it8, "detect_it8_corners", side_effect=_fake_detect), \
                    mock.patch.object(it8, "detect_it8_target_code", return_value="FA210415"):
                dlg = dlg_mod.IT8CalibrationDialog(None, rgb=self._scene16, default_dir=tmp, dpi=4000)
                try:
                    # ISO 12641 22x12 color-grid guidance text present
                    label_texts = " ".join(lbl.text() for lbl in dlg.findChildren(QLabel))
                    self.assertIn("A01·A22·L22·L01", label_texts)
                    self.assertIn("22×12 컬러 패치 그리드", label_texts)
                    self.assertIn("GS0~GS23", label_texts)

                    # Initial gap = 1.10, range 0.00..2.00 forwarded to detect_it8_corners; WaitCursor restored
                    self.assertAlmostEqual(dlg.gap_row_units(), 1.10, places=6)
                    self.assertEqual(dlg._slider_gs_gap.minimum(), 0)
                    self.assertEqual(dlg._slider_gs_gap.maximum(), 200)
                    self.assertEqual(dlg._slider_gs_gap.value(), 110)
                    self.assertAlmostEqual(dlg._spin_gs_gap.minimum(), 0.0, places=6)
                    self.assertAlmostEqual(dlg._spin_gs_gap.maximum(), 2.0, places=6)
                    self.assertEqual(detect_calls, [1.10])
                    self.assertIsNone(QApplication.overrideCursor())

                    # Load 292-patch Advanced reference -> core-match status shown in label & report
                    dlg._load_reference(str(adv_ref_path), "")
                    self.assertIn("레퍼런스 총 292개 패치 중 코어 288개 매칭", dlg._lbl_ref.text())
                    dlg._on_generate()
                    self.assertIsNotNone(dlg._result)
                    self.assertTrue(dlg._btn_save.isEnabled())
                    self.assertTrue(dlg._btn_apply.isEnabled())
                    rep_txt = dlg._txt_report.toPlainText()
                    self.assertIn("레퍼런스 총 292개 패치 중 코어 288개 매칭", rep_txt)
                    self.assertIn("그레이 웨지 간격 1.10", rep_txt)

                    # Slider <-> spinbox sync (0.00..2.00), live canvas overlay update, stale ICC invalidation
                    self.assertEqual(dlg._canvas._box_pts.shape, (288, 4, 2))
                    gs0_idx = dlg._canvas._box_ids.index("GS0")
                    gs23_idx = dlg._canvas._box_ids.index("GS23")
                    self.assertAlmostEqual(float(dlg._canvas._box_pts[gs0_idx, 0, 0]), -1.0 / 22.0, places=5)
                    self.assertAlmostEqual(float(dlg._canvas._box_pts[gs23_idx, 1, 0]), 23.0 / 22.0, places=5)
                    gs0_v0_before = float(dlg._canvas._box_pts[gs0_idx, 0, 1])
                    dlg._slider_gs_gap.setValue(165)
                    self.assertAlmostEqual(dlg._spin_gs_gap.value(), 1.65, places=6)
                    self.assertAlmostEqual(dlg.gap_row_units(), 1.65, places=6)
                    self.assertAlmostEqual(dlg._canvas.gap_row_units(), 1.65, places=6)
                    gs0_v0_after = float(dlg._canvas._box_pts[gs0_idx, 0, 1])
                    self.assertGreater(gs0_v0_after, gs0_v0_before)
                    self.assertIsNone(dlg._result)
                    self.assertFalse(dlg._btn_save.isEnabled())
                    self.assertFalse(dlg._btn_apply.isEnabled())

                    dlg._spin_gs_gap.setValue(1.95)
                    self.assertEqual(dlg._slider_gs_gap.value(), 195)
                    self.assertAlmostEqual(dlg._canvas.gap_row_units(), 1.95, places=6)

                    # Auto-corners forwards updated gap_row_units=1.95
                    dlg._on_auto_corners()
                    self.assertEqual(detect_calls, [1.10, 1.95])
                    self.assertIsNone(QApplication.overrideCursor())

                    # Mirrored corners (CCW canonical order) trigger auto-flip to upright clockwise order
                    w = self._scene16.shape[1]
                    mir_c = np.stack([w - 1 - self._corners[:, 0], self._corners[:, 1]], axis=1)
                    with mock.patch.object(it8, "detect_it8_corners", return_value=(mir_c, 180)):
                        dlg._on_auto_corners()
                    c = dlg._canvas.corners()
                    signed = float(np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1]))
                    self.assertGreater(signed, 0.0)
                    self.assertEqual(int(np.argmin(c[:, 0] + c[:, 1])), 0)
                finally:
                    dlg.close()

    def test_tilted_black_mount_it8_barcode_detection(self) -> None:
        """Tilted (~3 deg) black-mounted ISO 12641 targets with Code 39 & Code 128 barcodes at 0° and 180°."""

        def _make_tilted_mount_scene(code: str, symbology: str, rotate_180: bool, tilt_deg: float) -> tuple[np.ndarray, np.ndarray]:
            ppu = 44.0
            ml, mr, mt, mb = 2.0, 2.0, 1.4, 3.6
            gap_u, gs_u = it8.IT8_GAP_ROW_UNITS, it8.IT8_GS_ROW_UNITS
            grid_w, grid_h = it8.IT8_MAIN_COLS * ppu, it8.IT8_MAIN_ROWS * ppu
            total_rows = it8.IT8_MAIN_ROWS + gap_u + gs_u
            cw = int(round((ml + it8.IT8_MAIN_COLS + mr) * ppu))
            ch = int(round((mt + total_rows + mb) * ppu))
            ox, oy = ml * ppu, mt * ppu
            # Bright film window (0.86) inside black slide mount (0.015)
            canon = np.full((ch, cw, 3), 0.86, dtype=np.float32)
            for pid, (u0, v0, u1, v1) in it8.get_it8_patch_boxes_norm(gap_row_units=gap_u, gs_row_units=gs_u).items():
                x0, x1 = int(round(ox + u0 * grid_w)), int(round(ox + u1 * grid_w))
                y0, y1 = int(round(oy + v0 * grid_h)), int(round(oy + v1 * grid_h))
                canon[y0:y1, x0:x1] = self._dev[pid]
            runs = (
                it8._encode_code39_runs(code, narrow=3, wide=7)
                if symbology == "code39"
                else it8._encode_code128_runs(code, module=3)
            )
            strip = _barcode_strip(runs, height=int(round(1.4 * ppu)), quiet=32)
            strip = np.where(strip < 0.3, 0.04, 0.86).astype(np.float32)
            sh, sw = strip.shape
            by0 = int(round(oy + (total_rows + 0.7) * ppu))
            bx0 = int(round(ox + 0.5 * (grid_w - sw)))
            canon[by0 : by0 + sh, bx0 : bx0 + sw, :] = strip[..., None]

            W, H = 1900, 1450
            # Center inside a thick black slide mount and apply rotation tilt (~3 deg) + mild keystone
            cx, cy = W * 0.5, H * 0.5
            scale_f = min((W - 260.0) / cw, (H - 260.0) / ch)
            rad = np.deg2rad(tilt_deg)
            ca, sa = float(np.cos(rad)), float(np.sin(rad))
            src = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], dtype=np.float32)
            centered = (src - np.array([[cw * 0.5, ch * 0.5]], dtype=np.float32)) * scale_f
            rot_m = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
            quad = centered @ rot_m.T + np.array([[cx, cy]], dtype=np.float32)
            quad += np.array([[0.0, 0.0], [6.0, -5.0], [10.0, 6.0], [-4.0, 5.0]], dtype=np.float32)
            Hm = cv2.getPerspectiveTransform(src, quad)
            scene = cv2.warpPerspective(
                canon, Hm, (W, H), flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=(0.015, 0.015, 0.015),
            )
            grid_pts = np.array([[ox, oy], [ox + grid_w, oy], [ox + grid_w, oy + grid_h], [ox, oy + grid_h]], dtype=np.float32)
            corners = cv2.perspectiveTransform(grid_pts.reshape(-1, 1, 2), Hm).reshape(4, 2).astype(np.float64)
            rgb16 = np.clip(np.rint(scene * 65535.0), 0, 65535).astype(np.uint16)
            if rotate_180:
                rgb16 = np.ascontiguousarray(np.rot90(rgb16, k=2))
                corners = np.stack([W - 1 - corners[:, 0], H - 1 - corners[:, 1]], axis=1)
            return rgb16, corners

        cases = [
            ("E150208", "code39", False, 3.0),
            ("E150208", "code39", True, -3.0),
            ("E150208", "code128", False, 3.2),
            ("F3100405", "code39", False, -2.8),
            ("F3100405", "code128", True, 3.0),
        ]
        for code, sym, rot180, tilt in cases:
            with self.subTest(code=code, symbology=sym, rotate_180=rot180, tilt=tilt):
                img, corners = _make_tilted_mount_scene(code, sym, rot180, tilt)
                got_rect = it8.detect_it8_target_code(img, corners_xy=corners)
                self.assertEqual(got_rect, code, "rectified corner-assisted barcode decode failed")
                got_fb = it8.detect_it8_target_code(img)
                self.assertEqual(got_fb, code, "whole-image fallback barcode decode failed")

    def test_silverfast_url_html_anchor_query_zip_fetch_and_dialog_url(self) -> None:
        import ssl
        import urllib.error
        import zipfile
        from unittest import mock

        from coolscan.gui import it8_dialog as dlg_mod

        self.assertEqual(it8.SILVERFAST_IT8_DOWNLOAD_URL, "https://www.silverfast.com/it8calibration/en.html")

        # 1) HTML anchor text + extensionless query-param href (?group=E15 first, file:// ignored)
        ref_bytes = self._ref_text.encode("utf-8")
        requested_urls: list[str] = []

        def _fake_http_plain(url: str, timeout_s: float = 12.0, max_bytes: int = 25 * 1024 * 1024) -> bytes:
            requested_urls.append(url)
            if url == "https://www.silverfast.com/it8calibration/en.html?group=E15":
                return (
                    '<html><body>'
                    '<a href="file:///etc/passwd">E150208</a>'
                    '<a href="javascript:void(0)">E150208</a>'
                    '<a href="/download.php?id=99&amp;target=E150208">E150208.txt</a>'
                    '</body></html>'
                ).encode("utf-8")
            if url == "https://www.silverfast.com/download.php?id=99&target=E150208":
                return ref_bytes
            raise AssertionError(f"unexpected URL requested: {url}")

        with tempfile.TemporaryDirectory() as cache, mock.patch.object(it8, "_http_get", side_effect=_fake_http_plain):
            path, msg = it8.fetch_it8_reference("E150208", cache_dir=cache)
            self.assertIsNotNone(path, msg)
            self.assertTrue(Path(path).is_file())
            self.assertEqual(requested_urls[0], "https://www.silverfast.com/it8calibration/en.html?group=E15")
            self.assertNotIn("file:///etc/passwd", requested_urls)
            parsed = it8.parse_cgats_reference(path)
            self.assertEqual(len(parsed.patches_xyz_d50), 288)

        # 2) ZIP archive download matched via anchor inner text -> auto-extracts E150208.it8 & caches
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("README.md", "SilverFast IT8 archive")
            zf.writestr("E150208.it8", ref_bytes)
        zip_bytes = zip_buf.getvalue()
        zip_urls: list[str] = []

        def _fake_http_zip(url: str, timeout_s: float = 12.0, max_bytes: int = 25 * 1024 * 1024) -> bytes:
            zip_urls.append(url)
            if url == "https://www.silverfast.com/it8calibration/en.html?group=E15":
                return (
                    '<html><body>'
                    '<a href="/get_ref?file=42">Download E150208 Reference Archive</a>'
                    '</body></html>'
                ).encode("utf-8")
            if url == "https://www.silverfast.com/get_ref?file=42":
                return zip_bytes
            raise AssertionError(f"unexpected URL requested: {url}")

        with tempfile.TemporaryDirectory() as cache, mock.patch.object(it8, "_http_get", side_effect=_fake_http_zip):
            zpath, zmsg = it8.fetch_it8_reference("E150208", cache_dir=cache)
            self.assertIsNotNone(zpath, zmsg)
            self.assertTrue(Path(zpath).is_file())
            self.assertEqual(len(it8.parse_cgats_reference(zpath).patches_xyz_d50), 288)

        # 3) Concrete error diagnostics on HTTP 403 and SSL errors
        http_403 = urllib.error.HTTPError(
            "https://www.silverfast.com/it8calibration/en.html?group=E15", 403, "Forbidden", hdrs=None, fp=None
        )
        with tempfile.TemporaryDirectory() as cache, mock.patch.object(it8, "_http_get", side_effect=http_403):
            p_403, m_403 = it8.fetch_it8_reference("E150208", cache_dir=cache)
            self.assertIsNone(p_403)
            self.assertIn("HTTP 403", m_403)

        ssl_err = urllib.error.URLError(ssl.SSLError("CERTIFICATE_VERIFY_FAILED"))
        with tempfile.TemporaryDirectory() as cache, mock.patch.object(it8, "_http_get", side_effect=ssl_err):
            p_ssl, m_ssl = it8.fetch_it8_reference("E150208", cache_dir=cache)
            self.assertIsNone(p_ssl)
            self.assertIn("SSL", m_ssl)
            self.assertIn("CERTIFICATE_VERIFY_FAILED", m_ssl)

        # 4) IT8CalibrationDialog.download_page_url() appends ?group=<code[:3]>
        dlg = dlg_mod.IT8CalibrationDialog(None, rgb=None)
        try:
            dlg._edit_code.setText("")
            self.assertEqual(dlg.download_page_url(), "https://www.silverfast.com/it8calibration/en.html")
            dlg._edit_code.setText("E150208")
            self.assertEqual(dlg.download_page_url(), "https://www.silverfast.com/it8calibration/en.html?group=E15")
            dlg._edit_code.setText("fa210415")
            self.assertEqual(dlg.download_page_url(), "https://www.silverfast.com/it8calibration/en.html?group=FA2")
        finally:
            dlg.close()

    def test_saturation_default_1_0_and_slide_neutrality(self) -> None:
        from coolscan.processing import _develop_to_pos_f32

        self.assertEqual(RenderParams().saturation, 1.0)
        raw = self._slide_frame(28000)
        interior = (slice(30, 90), slice(40, 120))

        # 1) Slide positive (ICC OFF): saturation=1.0 is completely neutral (no 0.92 scaling); != 1.0 applies exact eff_sat
        p_off_def = RenderParams(film_type="slide_positive", ir_dust_removal=False, sharpness=0.0, slide_auto_levels=False)
        p_off_100 = RenderParams(
            film_type="slide_positive", ir_dust_removal=False, sharpness=0.0, slide_auto_levels=False, saturation=1.0
        )
        p_off_125 = RenderParams(
            film_type="slide_positive", ir_dust_removal=False, sharpness=0.0, slide_auto_levels=False, saturation=1.25
        )
        out_off_def = _develop_to_pos_f32(raw, p_off_def)
        out_off_100 = _develop_to_pos_f32(raw, p_off_100)
        out_off_125 = _develop_to_pos_f32(raw, p_off_125)
        assert out_off_def is not None and out_off_100 is not None and out_off_125 is not None
        np.testing.assert_array_equal(out_off_def, out_off_100)
        # Verify exact Rec.709 matrix for saturation=1.25 directly on out_off_100 (proves out_off_100 had eff_sat==1.0)
        s = 1.25
        inv_s = 1.0 - s
        m_sat = np.array(
            [
                [inv_s * 0.2126 + s, inv_s * 0.7152, inv_s * 0.0722],
                [inv_s * 0.2126, inv_s * 0.7152 + s, inv_s * 0.0722],
                [inv_s * 0.2126, inv_s * 0.7152, inv_s * 0.0722 + s],
            ],
            dtype=np.float32,
        )
        exp_off_125 = np.clip(cv2.transform(out_off_100, m_sat), 0.0, 1.0)
        self.assertTrue(np.allclose(out_off_125, exp_off_125, atol=1e-6))
        # Chromatic interior patch must be visibly more saturated at 1.25 than at 1.0
        chroma_100 = float(np.mean(out_off_100[interior].max(axis=-1) - out_off_100[interior].min(axis=-1)))
        chroma_125 = float(np.mean(out_off_125[interior].max(axis=-1) - out_off_125[interior].min(axis=-1)))
        self.assertGreater(chroma_125, chroma_100 * 1.15)

        # 2) Slide positive (ICC ON): default saturation=1.0 equals direct float ICC transform; 1.25 applies exact eff_sat=1.25
        p_icc_def = RenderParams(
            film_type="slide_positive", ir_dust_removal=False, sharpness=0.0,
            icc_profile_path=str(self._icc_path), icc_output_space="sRGB",
        )
        p_icc_125 = RenderParams(
            film_type="slide_positive", ir_dust_removal=False, sharpness=0.0,
            icc_profile_path=str(self._icc_path), icc_output_space="sRGB", saturation=1.25,
        )
        out_icc_def = _develop_to_pos_f32(raw, p_icc_def)
        out_icc_125 = _develop_to_pos_f32(raw, p_icc_125)
        assert out_icc_def is not None and out_icc_125 is not None
        direct_icc = it8.apply_icc_profile_f32(raw.astype(np.float32) / 65535.0, self._icc_path, "sRGB")
        self.assertTrue(np.allclose(out_icc_def[interior], direct_icc[interior], atol=1e-5))
        exp_icc_125 = np.clip(cv2.transform(out_icc_def, m_sat), 0.0, 1.0)
        self.assertTrue(np.allclose(out_icc_125, exp_icc_125, atol=1e-6))

    def test_color_negative_internal_0_92_saturation_damping_equivalence(self) -> None:
        from coolscan.processing import _develop_to_pos_f32

        # Synthetic chromatic color negative gradient (orange mask + distinct R/G/B channels)
        yy, xx = np.mgrid[0:64, 0:96].astype(np.float32)
        g_x = xx / 95.0
        g_y = yy / 63.0
        neg_u16 = np.clip(
            np.stack(
                [
                    0.18 + 0.55 * g_x,
                    0.12 + 0.35 * (1.0 - g_x) + 0.15 * g_y,
                    0.08 + 0.28 * g_y,
                ],
                axis=-1,
            )
            * 65535.0,
            500,
            65000,
        ).astype(np.uint16)

        p_default = RenderParams(film_type="color_negative", ir_dust_removal=False, sharpness=0.0)
        self.assertEqual(p_default.saturation, 1.0)
        p_undamped = RenderParams(
            film_type="color_negative", ir_dust_removal=False, sharpness=0.0, saturation=1.0 / 0.92
        )
        out_default = _develop_to_pos_f32(neg_u16, p_default)
        out_undamped = _develop_to_pos_f32(neg_u16, p_undamped)
        assert out_default is not None and out_undamped is not None

        s = 0.92
        inv_s = 1.0 - s
        m_sat = np.array(
            [
                [inv_s * 0.2126 + s, inv_s * 0.7152, inv_s * 0.0722],
                [inv_s * 0.2126, inv_s * 0.7152 + s, inv_s * 0.0722],
                [inv_s * 0.2126, inv_s * 0.7152, inv_s * 0.0722 + s],
            ],
            dtype=np.float32,
        )
        expected = np.clip(cv2.transform(out_undamped, m_sat), 0.0, 1.0)
        self.assertTrue(np.allclose(out_default, expected, atol=1e-6))

    def test_tab2_dev_meta_icc_visibility_and_default_saturation_ui(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "tab2_icc_meta.ini")
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                _wait_window_ready(win)
                win._chk_auto_save.setChecked(False)

                # Default saturation slider is 100 (1.00) and _has_slider_adjustments() is False
                self.assertEqual(win._sld_sat.value(), 100)
                self.assertFalse(win._has_slider_adjustments(win._read_params_from_controls()))

                # Switch to slide_positive + load valid ICC profile + feed a slide frame with IR channel
                win._combo_film_type.setCurrentIndex(win._combo_film_type.findData("slide_positive"))
                win._set_icc_profile(str(self._icc_path), refresh=False)

                rendered: list[int] = []
                win._preview_worker.previewReady.connect(lambda g, _r: rendered.append(int(g)))

                def _wait_preview_gen(target: int) -> None:
                    deadline = time.monotonic() + 8.0
                    while time.monotonic() < deadline and target not in rendered:
                        QCoreApplication.processEvents()
                        time.sleep(0.005)
                    QCoreApplication.processEvents()

                raw_rgb = self._slide_frame(30000)
                raw_ir = np.full((120, 160), 48000, dtype=np.uint16)
                dummy = ScanResult(
                    rgb=raw_rgb, ir=raw_ir, dpi=400, bit_depth=16,
                    width_px=160, height_px=120, x_mm=0.0, y_mm=0.0, w_mm=24.0, h_mm=36.0,
                )
                win._on_frame_previewed(1, dummy, req_length_mm=36.0)
                _wait_preview_gen(win._preview_gen)

                # Mode 0 (결과) + compare_orig=False -> MUST show ICC (...)
                self.assertEqual(win._combo_view_mode.currentIndex(), 0)
                self.assertFalse(win._btn_compare_orig.isChecked())
                self.assertIn("ICC (", win._lbl_dev_meta.text())

                # Mode 0 + compare_orig=True (원본 비교) -> MUST NOT show ICC (...)
                win._btn_compare_orig.setChecked(True)
                _wait_preview_gen(win._preview_gen)
                self.assertNotIn("ICC (", win._lbl_dev_meta.text())

                # Mode 1 (원본 포지티브) -> synchronous display, MUST NOT show ICC (...)
                win._btn_compare_orig.setChecked(False)
                _wait_preview_gen(win._preview_gen)
                self.assertIn("ICC (", win._lbl_dev_meta.text())

                win._combo_view_mode.setCurrentIndex(1)
                QCoreApplication.processEvents()
                self.assertNotIn("ICC (", win._lbl_dev_meta.text())

                # Mode 2 (IR 먼지 마스크) -> MUST NOT show ICC (...) on both sync (cached) and async paths
                win._combo_view_mode.setCurrentIndex(2)
                QCoreApplication.processEvents()
                self.assertNotIn("ICC (", win._lbl_dev_meta.text())

                win._ir_proxy_cache.clear()
                win._combo_view_mode.setCurrentIndex(1)
                win._combo_view_mode.setCurrentIndex(2)
                _wait_preview_gen(win._preview_gen)
                self.assertNotIn("ICC (", win._lbl_dev_meta.text())

                # Back to Mode 0 (결과, compare_orig=False) -> shows ICC (...) again
                win._combo_view_mode.setCurrentIndex(0)
                _wait_preview_gen(win._preview_gen)
                self.assertIn("ICC (", win._lbl_dev_meta.text())
            finally:
                _close_window_cleanly(win)

    def test_strip_color_lock_disables_frame_ae_and_restores_on_unlock(self) -> None:
        locked_tip = "스트립 컬러,노출 잠금이 켜져 있어 프레임 자동 AE가 비활성화됩니다 (통스트립 고정 노출 사용)."
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "lock_frame_ae.ini")
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                _wait_window_ready(win)
                # Ensure SA-21, color_negative, frame AE ON, strip lock OFF
                self.assertFalse(win._is_ma21_adapter())
                win._chk_lock_strip_color.setChecked(False)
                win._chk_frame_ae.setChecked(True)
                self.assertTrue(win._chk_frame_ae.isEnabled())
                self.assertTrue(win._chk_frame_ae.isChecked())
                self.assertTrue(win._saved_frame_ae)
                default_tip = win._chk_frame_ae.toolTip()
                self.assertNotEqual(default_tip, locked_tip)

                # Turn strip color/exposure lock ON -> disables & unchecks _chk_frame_ae with exact tooltip
                win._chk_lock_strip_color.setChecked(True)
                self.assertFalse(win._chk_frame_ae.isEnabled())
                self.assertFalse(win._chk_frame_ae.isChecked())
                self.assertEqual(win._chk_frame_ae.toolTip(), locked_tip)
                self.assertTrue(win._saved_frame_ae)

                # Busy -> Idle transition must keep _chk_frame_ae disabled and unchecked while locked
                win._set_busy(True)
                win._set_busy(False)
                self.assertFalse(win._chk_frame_ae.isEnabled())
                self.assertFalse(win._chk_frame_ae.isChecked())
                self.assertEqual(win._chk_frame_ae.toolTip(), locked_tip)
                self.assertTrue(win._saved_frame_ae)

                # Turn strip color/exposure lock OFF -> restores _saved_frame_ae, enabled state, and default tooltip
                win._chk_lock_strip_color.setChecked(False)
                self.assertTrue(win._chk_frame_ae.isEnabled())
                self.assertTrue(win._chk_frame_ae.isChecked())
                self.assertEqual(win._chk_frame_ae.toolTip(), default_tip)
            finally:
                _close_window_cleanly(win)

    def test_strip_color_lock_preserves_saved_frame_ae_across_qsettings_reload(self) -> None:
        locked_tip = "스트립 컬러,노출 잠금이 켜져 있어 프레임 자동 AE가 비활성화됩니다 (통스트립 고정 노출 사용)."
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "lock_frame_ae_qsettings.ini")
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                _wait_window_ready(win)
                win._chk_lock_strip_color.setChecked(False)
                win._chk_frame_ae.setChecked(True)
                self.assertTrue(win._saved_frame_ae)
                win._chk_lock_strip_color.setChecked(True)
                self.assertFalse(win._chk_frame_ae.isChecked())
                self.assertFalse(win._chk_frame_ae.isEnabled())
                win._save_settings()
            finally:
                _close_window_cleanly(win)

            # Saved QSettings must preserve scan/use_frame_ae == True (NOT overwritten with False)
            s_chk = QSettings(ini_path, QSettings.IniFormat)
            self.assertTrue(s_chk.value("scan/use_frame_ae", False, type=bool))
            self.assertTrue(s_chk.value("develop/lock_strip_color", False, type=bool))

            # Reloading into a fresh window restores locked disabled UI while keeping _saved_frame_ae == True
            win2 = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                _wait_window_ready(win2)
                self.assertTrue(win2._saved_frame_ae)
                self.assertTrue(win2._chk_lock_strip_color.isChecked())
                self.assertFalse(win2._chk_frame_ae.isEnabled())
                self.assertFalse(win2._chk_frame_ae.isChecked())
                self.assertEqual(win2._chk_frame_ae.toolTip(), locked_tip)

                # Unlocking restores the preserved True preference
                win2._chk_lock_strip_color.setChecked(False)
                self.assertTrue(win2._chk_frame_ae.isEnabled())
                self.assertTrue(win2._chk_frame_ae.isChecked())
            finally:
                _close_window_cleanly(win2)

    def test_ma21_frame_ae_unaffected_by_strip_color_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "ma21_frame_ae.ini")
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                _wait_window_ready(win)
                # Lock ON on SA-21 -> frame AE disabled
                win._chk_lock_strip_color.setChecked(False)
                win._chk_frame_ae.setChecked(True)
                win._chk_lock_strip_color.setChecked(True)
                self.assertFalse(win._chk_frame_ae.isEnabled())

                # Switch to MA-21 -> _is_strip_color_locked() is False, so _chk_frame_ae is enabled & editable
                win.sim_scanner = SimulatedCoolscanScanner(adapter_model="MA-21")
                win._sync_ma21_ui(auto_apply_preset=False)
                self.assertTrue(win._is_ma21_adapter())
                self.assertFalse(win._is_strip_color_locked())
                self.assertTrue(win._chk_frame_ae.isEnabled())
                self.assertTrue(win._chk_frame_ae.isChecked())

                # User can freely toggle _chk_frame_ae on MA-21 and it updates _saved_frame_ae
                win._chk_frame_ae.setChecked(False)
                self.assertFalse(win._chk_frame_ae.isChecked())
                self.assertFalse(win._saved_frame_ae)
                win._chk_frame_ae.setChecked(True)
                self.assertTrue(win._chk_frame_ae.isChecked())
                self.assertTrue(win._saved_frame_ae)

                # Busy -> Idle on MA-21 keeps _chk_frame_ae enabled
                win._set_busy(True)
                win._set_busy(False)
                self.assertTrue(win._chk_frame_ae.isEnabled())
            finally:
                _close_window_cleanly(win)

    def test_beginner_exposure_level_and_icc_tooltips(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "beginner_tooltips.ini")
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                _wait_window_ready(win)
                win._chk_lock_strip_color.setChecked(False)

                # 1) _chk_frame_ae default tooltip includes 30% center metering + non-IT8 & slide auto-levels guidance
                ae_tip = win._chk_frame_ae.toolTip()
                self.assertIn("프레임 중앙(30%)", ae_tip)
                self.assertIn("IT8 ICC 미사용", ae_tip)
                self.assertIn("슬라이드 자동 레벨", ae_tip)
                self.assertIn("네거티브", ae_tip)

                # 2) _chk_slide_auto_levels ICC-OFF tooltip includes non-IT8 & strip-lock guidance; switches when ICC applied
                win._combo_film_type.setCurrentIndex(win._combo_film_type.findData("slide_positive"))
                win._on_icc_clear_clicked()
                sal_off_tip = win._chk_slide_auto_levels.toolTip()
                self.assertIn("IT8 캘리브레이션(ICC)을 사용하지 않는 경우", sal_off_tip)
                self.assertIn("통스트립 전체 기준", sal_off_tip)
                self.assertIn("자동으로 비활성화", sal_off_tip)

                win._set_icc_profile(str(self._icc_path), refresh=False)
                self.assertEqual(
                    win._chk_slide_auto_levels.toolTip(),
                    "ICC 프로파일 적용 중에는 정확한 색·계조 유지를 위해 자동 레벨이 비활성화됩니다.",
                )

                # Clearing ICC restores the default non-IT8 guidance tooltip
                win._on_icc_clear_clicked()
                self.assertEqual(win._chk_slide_auto_levels.toolTip(), sal_off_tip)

                # 3) Both Tab 1 and Tab 2 strip color/exposure lock tooltips mention disabling 프레임 자동 AE 사용
                for chk in (win._chk_lock_strip_color, win._chk_lock_strip_color_dev):
                    tip = chk.toolTip()
                    self.assertIn("프레임 자동 AE 사용", tip)
                    self.assertIn("비활성화", tip)
            finally:
                _close_window_cleanly(win)

    def test_reset_sliders_resets_only_eight_sliders_and_preserves_other_settings(self) -> None:
        base = RenderParams()
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "reset_sliders.ini")
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                _wait_window_ready(win)
                win._chk_auto_save.setChecked(False)
                self.assertTrue(hasattr(win, "_btn_reset_sliders"))
                self.assertEqual(win._btn_reset_sliders.text(), "슬라이더 초기화")

                # Configure non-default non-slider settings (slide_positive, ICC, IR, rotation/flip, Noritsu CMY·D)
                win._combo_film_type.setCurrentIndex(win._combo_film_type.findData("slide_positive"))
                win._set_icc_profile(str(self._icc_path), refresh=False)
                win._combo_icc_space.setCurrentIndex(win._combo_icc_space.findData("AdobeRGB"))
                win._chk_icc_embed.setChecked(False)

                custom = RenderParams(
                    film_type="slide_positive",
                    exposure_ev=0.75,
                    contrast=1.35,
                    black_clip_pct=1.8,
                    white_clip_pct=2.2,
                    temperature=14.0,
                    tint=-9.5,
                    saturation=1.28,
                    sharpness=0.65,
                    ir_dust_removal=False,
                    ir_sensitivity=0.80,
                    rotation_deg=90,
                    flip_horizontal=True,
                    cmy_c=4,
                    cmy_m=-3,
                    cmy_y=5,
                    cmy_d=-2,
                    slide_auto_levels=True,
                )

                # Case A: No active frame selected -> resets ONLY the 8 sliders on _default_params
                self.assertIsNone(win._combo_dev_frame.currentData())
                win._default_params = custom
                win._sync_dev_controls_from_params(custom)
                win._on_reset_sliders()

                p_def = win._default_params
                self.assertAlmostEqual(p_def.exposure_ev, base.exposure_ev, places=6)
                self.assertAlmostEqual(p_def.contrast, base.contrast, places=6)
                self.assertAlmostEqual(p_def.black_clip_pct, base.black_clip_pct, places=6)
                self.assertAlmostEqual(p_def.white_clip_pct, base.white_clip_pct, places=6)
                self.assertAlmostEqual(p_def.temperature, base.temperature, places=6)
                self.assertAlmostEqual(p_def.tint, base.tint, places=6)
                self.assertAlmostEqual(p_def.saturation, base.saturation, places=6)
                self.assertAlmostEqual(p_def.sharpness, base.sharpness, places=6)
                # Slider widgets synced to RenderParams() defaults
                self.assertEqual(win._sld_ev.value(), int(round(base.exposure_ev * 100)))
                self.assertEqual(win._sld_con.value(), int(round(base.contrast * 100)))
                self.assertEqual(win._sld_bclip.value(), int(round(base.black_clip_pct * 10)))
                self.assertEqual(win._sld_wclip.value(), int(round(base.white_clip_pct * 10)))
                self.assertEqual(win._sld_temp.value(), int(round(base.temperature * 2.0)))
                self.assertEqual(win._sld_tint.value(), int(round(base.tint * 2.0)))
                self.assertEqual(win._sld_sat.value(), 100)
                self.assertEqual(win._sld_sharp.value(), int(round(base.sharpness * 100)))
                # All non-slider fields + ICC settings preserved
                self.assertEqual(p_def.film_type, "slide_positive")
                self.assertFalse(p_def.ir_dust_removal)
                self.assertAlmostEqual(p_def.ir_sensitivity, 0.80, places=6)
                self.assertEqual(p_def.rotation_deg, 90)
                self.assertTrue(p_def.flip_horizontal)
                self.assertEqual((p_def.cmy_c, p_def.cmy_m, p_def.cmy_y, p_def.cmy_d), (4, -3, 5, -2))
                self.assertTrue(p_def.slide_auto_levels)
                self.assertEqual(win._icc_profile_path, str(self._icc_path))
                self.assertEqual(win._combo_icc_space.currentData(), "AdobeRGB")
                self.assertFalse(win._chk_icc_embed.isChecked())

                # Case B: Active frame selected -> resets ONLY the 8 sliders on that frame
                dummy = ScanResult(
                    rgb=self._slide_frame(28000), ir=None, dpi=400, bit_depth=16,
                    width_px=160, height_px=120, x_mm=0.0, y_mm=0.0, w_mm=24.0, h_mm=36.0,
                )
                win._on_frame_previewed(1, dummy, req_length_mm=36.0)
                self.assertEqual(win._combo_dev_frame.currentData(), 1)
                win._frame_params[1] = custom
                win._sync_dev_controls_from_params(custom)
                win._btn_reset_sliders.click()
                QCoreApplication.processEvents()

                p_f1 = win._frame_params[1]
                self.assertAlmostEqual(p_f1.exposure_ev, base.exposure_ev, places=6)
                self.assertAlmostEqual(p_f1.contrast, base.contrast, places=6)
                self.assertAlmostEqual(p_f1.black_clip_pct, base.black_clip_pct, places=6)
                self.assertAlmostEqual(p_f1.white_clip_pct, base.white_clip_pct, places=6)
                self.assertAlmostEqual(p_f1.temperature, base.temperature, places=6)
                self.assertAlmostEqual(p_f1.tint, base.tint, places=6)
                self.assertAlmostEqual(p_f1.saturation, 1.0, places=6)
                self.assertAlmostEqual(p_f1.sharpness, base.sharpness, places=6)
                self.assertEqual(win._sld_sat.value(), 100)
                # Non-slider fields + ICC untouched
                self.assertEqual(p_f1.film_type, "slide_positive")
                self.assertFalse(p_f1.ir_dust_removal)
                self.assertAlmostEqual(p_f1.ir_sensitivity, 0.80, places=6)
                self.assertEqual(p_f1.rotation_deg, 90)
                self.assertTrue(p_f1.flip_horizontal)
                self.assertEqual((p_f1.cmy_c, p_f1.cmy_m, p_f1.cmy_y, p_f1.cmy_d), (4, -3, 5, -2))
                self.assertTrue(p_f1.slide_auto_levels)
                self.assertEqual(win._icc_profile_path, str(self._icc_path))
                self.assertEqual(win._combo_icc_space.currentData(), "AdobeRGB")
                self.assertFalse(win._chk_icc_embed.isChecked())
            finally:
                _close_window_cleanly(win)

    def test_reset_params_preserves_active_film_type_slide_and_bw(self) -> None:
        base = RenderParams()
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "reset_params_ft.ini")
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                _wait_window_ready(win)
                win._chk_auto_save.setChecked(False)
                win._chk_lock_strip_color.setChecked(False)

                # 1) slide_positive: _on_reset_params keeps slide_positive, resets sliders/rotation/CMY·D, _saved_frame_ae=False
                win._combo_film_type.setCurrentIndex(win._combo_film_type.findData("slide_positive"))
                win._set_icc_profile(str(self._icc_path), refresh=False)
                dummy = ScanResult(
                    rgb=self._slide_frame(28000), ir=None, dpi=400, bit_depth=16,
                    width_px=160, height_px=120, x_mm=0.0, y_mm=0.0, w_mm=24.0, h_mm=36.0,
                )
                win._on_frame_previewed(1, dummy, req_length_mm=36.0)
                win._frame_params[1] = RenderParams(
                    film_type="slide_positive",
                    exposure_ev=0.6, contrast=1.3, saturation=1.2, sharpness=0.5,
                    rotation_deg=180, flip_horizontal=True, cmy_c=5, cmy_m=-2, cmy_y=3, cmy_d=4,
                    slide_auto_levels=True,
                )
                win._chk_frame_ae.setChecked(True)  # override user toggle before reset
                self.assertTrue(win._saved_frame_ae)

                win._on_reset_params()
                self.assertEqual(win._combo_film_type.currentData(), "slide_positive")
                self.assertEqual(win._combo_film_type_main.currentData(), "slide_positive")
                p_slide = win._frame_params[1]
                self.assertEqual(p_slide.film_type, "slide_positive")
                self.assertEqual(win._default_params.film_type, "slide_positive")
                self.assertAlmostEqual(p_slide.exposure_ev, base.exposure_ev, places=6)
                self.assertAlmostEqual(p_slide.saturation, 1.0, places=6)
                self.assertEqual(p_slide.rotation_deg, 0)
                self.assertFalse(p_slide.flip_horizontal)
                self.assertEqual((p_slide.cmy_c, p_slide.cmy_m, p_slide.cmy_y, p_slide.cmy_d), (0, 0, 0, 0))
                self.assertFalse(p_slide.slide_auto_levels)
                self.assertTrue(p_slide.ir_dust_removal)
                self.assertTrue(win._chk_ir_scan.isChecked())
                self.assertFalse(win._saved_frame_ae)
                self.assertFalse(win._chk_frame_ae.isChecked())
                self.assertTrue(win._chk_frame_ae.isEnabled())
                self.assertEqual(win._icc_profile_path, str(self._icc_path))

                # 2) bw_negative: _on_reset_params preserves bw_negative + ir_dust_removal=False + _chk_ir_scan=False
                win._combo_film_type.setCurrentIndex(win._combo_film_type.findData("bw_negative"))
                win._frame_params[1] = RenderParams(
                    film_type="bw_negative",
                    exposure_ev=-0.5, contrast=1.4, rotation_deg=90, cmy_d=3, ir_dust_removal=True,
                )
                win._chk_ir_scan.setChecked(True)
                win._chk_lock_strip_color.setChecked(True)

                win._on_reset_params()
                self.assertEqual(win._combo_film_type.currentData(), "bw_negative")
                self.assertEqual(win._combo_film_type_main.currentData(), "bw_negative")
                p_bw = win._frame_params[1]
                self.assertEqual(p_bw.film_type, "bw_negative")
                self.assertEqual(win._default_params.film_type, "bw_negative")
                self.assertFalse(p_bw.ir_dust_removal)
                self.assertFalse(win._chk_ir_scan.isChecked())
                self.assertEqual(p_bw.rotation_deg, 0)
                self.assertEqual(p_bw.cmy_d, 0)
                # Strip lock still active -> _chk_frame_ae stays disabled while _saved_frame_ae == True (bw default)
                self.assertTrue(win._saved_frame_ae)
                self.assertFalse(win._chk_frame_ae.isEnabled())
                self.assertFalse(win._chk_frame_ae.isChecked())
            finally:
                _close_window_cleanly(win)

    def test_ls9000_slide_fixed_exposures_fh835m_geometry_and_trim_guard(self) -> None:
        # 1) LS-9000 + FH-835M uses centered X origin (984 MUD), 255mm span, and LS9000_SLIDE_FIXED_EXPOSURES
        tm9 = _Ma21MockTransport("LS-9000 ED", adapter_vpd_code=b"Mount")
        sc9 = CoolscanScanner(transport=tm9)
        sc9.profile = ScannerProfile.for_model("LS-9000 ED")
        sc9.profile.holder_vpd_page = 0x14
        sc9.profile.max_x_mud = 5905
        sc9.profile.max_y_mud = 40157
        sc9.profile.slot_max_h_mud = 4032
        sc9._profile_loaded = True
        sc9._adapter = AdapterInfo(raw_code="35mm Mount Film", model="FH-835M", description_ko="FH-835M", holder_vpd_page=0x14)

        self.assertEqual(sc9._ls9000_holder_x_origin_mud(), CoolscanScanner.LS9000_FH835M_X_ORIGIN_MUD)
        self.assertAlmostEqual(sc9.strip_length_mm, 255.0, places=1)
        self.assertAlmostEqual(sc9.max_x_mm, 37.50, delta=0.05)

        res_sl = sc9.scan_window(
            x_mm=0.5, y_mm=6.9, w_mm=36.5, h_mm=24.5, dpi=666, include_ir=True,
            skip_ae=True, film_type="slide_positive", dual_exposure=True, dual_exposure_ev=1.5,
        )
        self.assertEqual(len(tm9.scan_passes), 2)
        self.assertEqual(tm9.scan_passes[0]["exposures"], CoolscanScanner.LS9000_SLIDE_FIXED_EXPOSURES)
        expected_hi = compute_high_pass_exposures(
            CoolscanScanner.LS9000_SLIDE_FIXED_EXPOSURES, 1.5, max_exposure=CoolscanScanner.LS9000_MAX_DUAL_EXPOSURE
        )
        self.assertEqual(tm9.scan_passes[1]["exposures"], expected_hi)
        self.assertEqual(res_sl.exposures, CoolscanScanner.LS9000_SLIDE_FIXED_EXPOSURES)
        self.assertTrue(res_sl.dual_exposure)
        self.assertAlmostEqual(res_sl.dual_exposure_ev, 1.5, places=2)
        # Ensure X origin was applied in SET WINDOW (x_off >= 984 MUD)
        sw_cmds = [d for op, _c, d in tm9.cdbs if op == 0x24 and len(d) >= 58]
        self.assertGreaterEqual(len(sw_cmds), 3)
        x_off_sent = struct.unpack_from(">I", sw_cmds[0], 14)[0]
        self.assertGreaterEqual(x_off_sent, CoolscanScanner.LS9000_FH835M_X_ORIGIN_MUD)

        # 2) LS-9000 _on_strip_ready skips aggressive 3mm/1.5mm trailing trim so empty FH-835M slots stay intact
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "ls9000_fh835m.ini")
            win = CoolscanMainWindow(
                initial_simulation=False,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                _wait_window_ready(win)
                win.real_scanner = sc9
                win._connected_adapter = "FH-835M"
                win._strip_len_mm = 255.0
                win._strip_height_mm = 37.5
                win._sync_ls9000_ui(auto_apply_holder_preset=True)
                self.assertEqual(len(win._strip_canvas.frames), 5)
                self.assertAlmostEqual(win._strip_canvas.frames[0].y_mm, 6.9, places=1)
                self.assertAlmostEqual(win._strip_canvas.frames[1].y_mm - win._strip_canvas.frames[0].y_mm, 54.1, places=1)

                # Build synthetic 255mm FH-835M overview where only Slot 1 has content and Slots 2..5 are bright/empty
                ov_rgb = np.full((836, 122, 3), 65000, dtype=np.uint16)
                ov_rgb[25:105, 10:112, :] = 18000
                ov_res = ScanResult(
                    rgb=ov_rgb, ir=None, dpi=83, bit_depth=16,
                    width_px=122, height_px=836, x_mm=0.0, y_mm=0.0, w_mm=37.5, h_mm=255.0,
                    exposures=dict(CoolscanScanner.LS9000_SLIDE_FIXED_EXPOSURES),
                )
                win._on_strip_ready(ov_res)
                self.assertAlmostEqual(win._strip_len_mm, 255.0, places=1)
                self.assertEqual(len(win._strip_canvas.frames), 5)

                # 3) Swapping FH-835M -> FH-869G refreshes adapter badge, presets, and clamps overview X to 53.5mm
                sc9.profile = ScannerProfile.for_model("LS-9000 ED")
                sc9.profile.holder_vpd_page = 0x17
                sc9.profile.max_x_mud = 8964
                sc9.profile.max_y_mud = 33228
                sc9.profile.slot_max_h_mud = 13176
                sc9._profile_loaded = True
                sc9._adapter = AdapterInfo(
                    raw_code="Brownie Strip Film with G",
                    model="FH-869G",
                    description_ko="FH-869G",
                    holder_vpd_page=0x17,
                )
                # Even if a stale height_mm=56.92 is passed, FH-869G overview must clamp to 53.5mm (no lower rail)
                tm9.cdbs.clear()
                ov_mf = sc9.scan_strip_overview(length_mm=0.0, height_mm=56.92, skip_ae=True, film_type="slide_positive")
                self.assertAlmostEqual(ov_mf.w_mm, 53.64, delta=0.25)
                self.assertAlmostEqual(ov_mf.h_mm, 202.0, delta=2.5)
                ov83_sw = [
                    d for op, _c, d in tm9.cdbs
                    if op == 0x24 and len(d) >= 58 and d[8] == 1 and d[50] == 0x02 and struct.unpack_from(">I", d, 26)[0] > 2000
                ]
                self.assertEqual(len(ov83_sw), 1)
                ov_x_off = struct.unpack_from(">I", ov83_sw[0], 14)[0]
                ov_w_mud = struct.unpack_from(">I", ov83_sw[0], 22)[0]
                self.assertGreaterEqual(ov_x_off, 500)
                self.assertLessEqual(abs((ov_x_off + ov_w_mud) - 8964), 4)

                # Holder swap via _handle_film_state refreshes badge and switches away from 35mm FH-835M preset
                win._chk_auto_preview.setChecked(False)
                win._handle_film_state(film_ready=True, media_changed=True, from_diagnostics=False)
                self.assertEqual(win._connected_adapter, "FH-869G")
                self.assertIn("FH-869G", win._lbl_ls9000_holder.text())
                self.assertIn("53.5", win._lbl_ls9000_holder.text())
                self.assertEqual(len(win._strip_canvas.frames), 3)
                self.assertAlmostEqual(win._strip_canvas.frames[0].height_mm, 53.5, places=1)
            finally:
                _close_window_cleanly(win)


if __name__ == "__main__":
    unittest.main(verbosity=2)
