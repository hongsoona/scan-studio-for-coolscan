# SPDX-License-Identifier: GPL-3.0-or-later
"""Comprehensive unit, hardware-mock, E2E, and headless GUI tests for seamless panorama scanning."""
from __future__ import annotations

import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
from typing import Optional
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt5.QtCore import QCoreApplication, QEvent, QPoint, QSettings, Qt
from PyQt5.QtGui import QKeyEvent, QMouseEvent
from PyQt5.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coolscan import (
    CoolscanScanner,
    SimulatedCoolscanScanner,
    detect_frozen_scanlines,
    estimate_panorama_tile_count,
    plan_panorama_tiles_mm,
    prepare_ir_analysis,
    restore_from_ir_analysis,
    save_image,
    stitch_panorama_tiles,
)
from coolscan.panorama import register_and_blend_seam
from coolscan.gui.main_window import (
    CoolscanMainWindow,
    _export_scan_result,
    _orient_scan_landscape,
)
from coolscan.processing import (
    RenderParams,
    _compute_oriented_ridge_map,
    _develop_to_pos_f32,
    develop_film_frame,
    extract_strip_calibration,
    remove_dust_ir_density,
)
from coolscan.scanner import ScanResult
from coolscan.scsi_transport import (
    ERROR_IO_PENDING,
    ERROR_OPERATION_ABORTED,
    FILE_FLAG_OVERLAPPED,
    IOCTL_SCSISCAN_CMD,
    IOCTL_SCSISCAN_SET_TIMEOUT,
    SRB_STATUS_SUCCESS,
    ScsiScanTransport,
    ScsiTransportError,
)
from coolscan.sense_codes import SenseInfo, decode_sense
from coolscan.transport import DeviceSummary, ScannerTransport, TransportError


def _ok_sense() -> SenseInfo:
    return decode_sense(bytes(4))


class _MockCoolscanTransport(ScannerTransport):
    """Deterministic mock transport recording SCSI CDBs, validating slot boundaries, and returning synthetic scanlines."""

    def __init__(
        self,
        product: str,
        bcd_device: int = 0x0102,
        eof_on_scan_index: Optional[int] = None,
        eof_sense_bytes: bytes = b"\x02\x02\x3A\x00",
    ):
        self.product = product
        bus = "usb" if "LS-50" in product else "firewire"
        self.summary = DeviceSummary(
            device_path=f"mock://{product}",
            bus_type=bus,
            vendor_id=0x04B0,
            product_id=0x4001 if bus == "usb" else 0x4000,
            bcd_device=bcd_device,
            model_name=product,
            product_code=product,
            max_packet_size=512,
        )
        self._open = True
        self.cdbs: list[tuple[int, bytes, bytes]] = []
        self.set_window_calls: list[dict] = []
        self.boundary_calls: list[list[tuple[int, int]]] = []
        self.frame_table_8f_calls: list[list[int]] = []
        self.af_calls: list[tuple[int, int]] = []
        self.abort_calls: int = 0
        self.release_calls: int = 0
        self.ae_exposures = {1: 111111, 2: 222222, 3: 333333}
        self._active_windows: dict[int, dict] = {}
        self._read_cursor_y = 0
        self._last_scan_windows: list[int] = []
        self._is_ls50 = "LS-50" in product
        self._eof_on_scan_index = eof_on_scan_index
        self._eof_sense_bytes = bytes(eof_sense_bytes)
        self._tile_scan_count = 0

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

    def _validate_window_in_boundaries(self, y0: int, h_mud: int) -> None:
        if not self.boundary_calls:
            return
        ranges = self.boundary_calls[-1]
        y1 = y0 + max(1, h_mud) - 1
        for slot_y0, slot_y1 in ranges:
            if slot_y0 <= y0 and y1 <= slot_y1:
                return
        raise AssertionError(
            f"{self.product}: window [{y0}, {y1}] not contained in any boundary slot {ranges}"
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
        self.cdbs.append((op, cdb, data_out))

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
                    struct.pack_into(">I", buf, 36, 3946)
                    struct.pack_into(">I", buf, 58, 5959)
                    buf[74] = 6
                    buf[75] = 6
                    buf[82] = 14
                    return bytes(buf), _ok_sense()
                buf = bytearray(max(16, alloc_len))
                buf[5:11] = b"6Strip"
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

        if op == 0x15 or op == 0x16 or op == 0xC1:
            return b"", _ok_sense()

        if op == 0x17:
            self.release_calls += 1
            return b"", _ok_sense()

        if op == 0xC0:
            self.abort_calls += 1
            return b"", _ok_sense()

        if op == 0xE0:
            sub = cdb[2]
            if sub == 0xA0 and len(data_out) >= 9:
                x_mud, y_mud = struct.unpack(">II", data_out[1:9])
                self.af_calls.append((x_mud, y_mud))
            return b"", _ok_sense()

        if op == 0xE1:
            sub = cdb[2]
            buf = bytearray(max(13, alloc_len))
            if sub == 0xC1:
                struct.pack_into(">I", buf, 1, 1842)
            return bytes(buf[:alloc_len]), _ok_sense()

        if op == 0x2A:
            dtc = cdb[2]
            if dtc == 0x88:
                n_frames = data_out[2]
                ranges = []
                for i in range(n_frames):
                    y0, _, y1, _ = struct.unpack_from(">IIII", data_out, 4 + i * 16)
                    assert y1 >= y0, f"Invalid boundary slot ({y0}, {y1})"
                    assert (y1 - y0 + 1) <= 6000, f"Oversized boundary slot ({y0}, {y1}) width={y1 - y0 + 1}"
                    if ranges:
                        assert y0 > ranges[-1][1], f"Non-monotonic slots: {ranges[-1]} vs {(y0, y1)}"
                    ranges.append((y0, y1))
                self.boundary_calls.append(ranges)
            elif dtc == 0x8F:
                n_frames = data_out[2]
                starts = []
                for i in range(n_frames):
                    origin, _, _ = struct.unpack_from(">IHH", data_out, 4 + i * 8)
                    starts.append(origin)
                self.frame_table_8f_calls.append(starts)
            return b"", _ok_sense()

        if op == 0x24:
            w = data_out[8:58]
            wid = w[0]
            x_res, y_res = struct.unpack_from(">HH", w, 2)
            x_off, y_off, w_mud, h_mud = struct.unpack_from(">IIII", w, 6)
            bpp = w[26]
            scan_kind = w[42]
            exp = struct.unpack_from(">I", w, 46)[0]
            if wid == 1 and scan_kind in (0x01, 0x40):
                self._validate_window_in_boundaries(y_off, h_mud)
            info = {
                "wid": wid,
                "x_res": x_res,
                "y_res": y_res,
                "x_off": x_off,
                "y_off": y_off,
                "w_mud": w_mud,
                "h_mud": h_mud,
                "bpp": bpp,
                "scan_kind": scan_kind,
                "exp": exp,
            }
            self._active_windows[wid] = info
            self.set_window_calls.append(info)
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
                if self._eof_on_scan_index is not None and self._tile_scan_count >= self._eof_on_scan_index:
                    return b"", decode_sense(self._eof_sense_bytes)
                self._tile_scan_count += 1
            return b"", _ok_sense()

        if op == 0x28:
            w1 = self._active_windows.get(1, {})
            pitch = max(1, 4000 // max(100, int(w1.get("x_res", 400))))
            lw = max(2, (int(w1.get("w_mud", 4000)) // pitch))
            lh = max(2, (int(w1.get("h_mud", 4000)) // pitch))
            y_off = int(w1.get("y_off", 0))
            bpp = int(w1.get("bpp", 14))
            n_colors = max(1, len(self._last_scan_windows))
            bytes_per_px = 2 if bpp > 8 else 1
            line_bytes = n_colors * lw * bytes_per_px
            n_lines = max(1, min(lh - self._read_cursor_y, alloc_len // max(1, line_bytes)))

            phys_y_off = float(y_off) / 1.0195 if self._is_ls50 else float(y_off)
            ys = (phys_y_off + (self._read_cursor_y + np.arange(n_lines)) * pitch).astype(np.float32)[:, None]
            xs = (np.arange(lw, dtype=np.float32) * pitch)[None, :]
            base = 0.45 + 0.30 * np.sin(ys * 0.0021) * np.cos(xs * 0.0033) + 0.15 * np.sin((ys + xs) * 0.0014)
            self._read_cursor_y += n_lines

            if bytes_per_px == 2:
                vals = np.clip(base * 12000.0, 500, 15000).astype(">u2")
                if self._is_ls50:
                    block = np.zeros((n_colors, n_lines, lw), dtype=">u2")
                    for c in range(n_colors):
                        block[c] = vals
                else:
                    block = np.zeros((n_lines, n_colors, lw), dtype=">u2")
                    for c in range(n_colors):
                        block[:, c, :] = vals
                raw = block.tobytes()
            else:
                vals = np.clip(base * 220.0, 10, 245).astype(np.uint8)
                if self._is_ls50:
                    block = np.zeros((n_colors, n_lines, lw), dtype=np.uint8)
                    for c in range(n_colors):
                        block[c] = vals
                else:
                    block = np.zeros((n_lines, n_colors, lw), dtype=np.uint8)
                    for c in range(n_colors):
                        block[:, c, :] = vals
                raw = block.tobytes()

            if len(raw) < alloc_len:
                raw = raw + bytes(alloc_len - len(raw))
            return raw[:alloc_len], _ok_sense()

        return b"", _ok_sense()


class TestPanoramaPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_tile_planner_counts_and_overlaps(self) -> None:
        self.assertEqual(estimate_panorama_tile_count(36.0, 37.84), 1)
        self.assertEqual(estimate_panorama_tile_count(37.84, 37.84), 1)
        self.assertEqual(estimate_panorama_tile_count(65.0, 37.84), 2)
        self.assertEqual(estimate_panorama_tile_count(95.0, 37.84), 3)
        self.assertEqual(estimate_panorama_tile_count(100.0, 37.84), 3)

        for y0, length in [(2.5, 65.0), (10.0, 80.0), (2.5, 100.0)]:
            plans = plan_panorama_tiles_mm(y_mm=y0, h_mm=length, max_tile_h_mm=37.84)
            self.assertGreaterEqual(len(plans), 2)
            self.assertAlmostEqual(plans[0].req_y_mm, y0, places=3)
            self.assertAlmostEqual(plans[-1].req_y_mm + plans[-1].req_h_mm, y0 + length, places=3)
            for idx, p in enumerate(plans):
                self.assertLessEqual(p.req_h_mm, 37.84 + 1e-6)
                if idx > 0:
                    ov_ratio = p.expected_overlap_prev_mm / p.req_h_mm
                    self.assertGreaterEqual(ov_ratio, 0.149)
                    self.assertLessEqual(ov_ratio, 0.21)

    def test_exhaustive_ls4000_and_ls50_boundary_invariants(self) -> None:
        for h_mud in (3000, 4720, 5600, 5959):
            for y0 in range(0, 36000 - h_mud + 1, 137):
                ranges = CoolscanScanner._build_ls4000_tile_boundaries(y0, h_mud, 6, 6000)
                self.assertIsNotNone(ranges)
                assert ranges is not None
                self.assertEqual(len(ranges), 6)
                anchored = False
                for i, (s0, s1) in enumerate(ranges):
                    self.assertGreaterEqual(s1, s0)
                    self.assertLessEqual(s1 - s0 + 1, 6000)
                    self.assertLessEqual(s1, 35999)
                    if i > 0:
                        self.assertEqual(s0, ranges[i - 1][1] + 1)
                    if s0 == y0 and (y0 + h_mud - 1) <= s1:
                        anchored = True
                self.assertTrue(anchored, f"LS-4000 boundary failed anchored containment for y0={y0}, h={h_mud}")

        for h_mud in (3000, 4720, 5959):
            for y0 in range(0, 38500 - h_mud + 1, 211):
                ranges = CoolscanScanner._build_ls50_frame_table(y0, 6, 6000)
                self.assertEqual(len(ranges), 6)
                self.assertGreaterEqual(ranges[0][0], 0)
                self.assertLessEqual(ranges[0][0], CoolscanScanner.LS50_MAX_BASE_MUD)
                for i, (s0, s1) in enumerate(ranges):
                    self.assertGreaterEqual(s1, s0)
                    self.assertLessEqual(s1 - s0 + 1, 6000)
                    self.assertLessEqual(s1, 38499)
                    if i > 0:
                        self.assertEqual(s0, ranges[i - 1][1] + 1)
                self.assertTrue(any(s0 <= y0 and (y0 + h_mud - 1) <= s1 for s0, s1 in ranges))

    def test_stitcher_accuracy_symmetry_and_edge_cases(self) -> None:
        rng = np.random.default_rng(42)
        full_h, full_w = 2400, 800
        ys = np.linspace(0.0, 12.0, full_h, dtype=np.float32)[:, None]
        xs = np.linspace(0.0, 8.0, full_w, dtype=np.float32)[None, :]

        r = 0.50 + 0.28 * np.sin(ys * 1.9 + xs * 0.8) + 0.12 * np.cos(xs * 2.7)
        g = 0.42 + 0.25 * np.cos(ys * 1.4 - xs * 1.1)
        b = 0.36 + 0.22 * np.sin(ys * 2.3 + xs * 1.5)
        noise = rng.normal(0.0, 0.008, size=(full_h, full_w)).astype(np.float32)

        rgb_full = np.clip(np.stack([r + noise, g + noise, b + noise], axis=-1) * 65535.0, 0, 65535).astype(np.uint16)
        ir_full = np.full((full_h, full_w), 58000, dtype=np.uint16)
        ir_full[835:845, 395:405] = 8000
        rgb_full[835:845, 395:405, :] = 9000

        t0_rgb = rgb_full[:920].copy()
        t0_ir = ir_full[:920].copy()

        t1_rgb = np.roll(rgb_full[740:1660].copy(), shift=5, axis=1)
        t1_ir = np.roll(ir_full[740:1660].copy(), shift=5, axis=1)
        t0_rgb[:, :75, :] = 62000
        t0_rgb[:, -75:, :] = 62000
        t1_rgb[:, :75, :] = 4000
        t1_rgb[:, -75:, :] = 4000

        t2_rgb = np.roll(rgb_full[1495:2400].copy(), shift=-4, axis=1)
        t2_ir = np.roll(ir_full[1495:2400].copy(), shift=-4, axis=1)
        t2_rgb[:, :75, :] = 50000
        t2_rgb[:, -75:, :] = 50000

        out_rgb, out_ir, stats = stitch_panorama_tiles(
            tiles_rgb=[t0_rgb, t1_rgb, t2_rgb],
            tiles_ir=[t0_ir, t1_ir, t2_ir],
            expected_overlaps_px=[166, 170],
            dpi=1000,
        )
        self.assertEqual(len(stats), 2)
        self.assertFalse(stats[0].fallback)
        self.assertFalse(stats[1].fallback)
        self.assertEqual(stats[0].dy_px, 14)   # actual=180 vs exp=166
        self.assertEqual(stats[1].dy_px, -5)   # actual=165 vs exp=170
        self.assertEqual(stats[0].dx_px, -5)
        self.assertEqual(stats[1].dx_px, 4)
        self.assertEqual(out_rgb.shape[0], full_h)
        self.assertIsNotNone(out_ir)
        self.assertEqual(out_rgb.shape[:2], out_ir.shape[:2])
        self.assertLess(int(out_ir[840, 400]), 15000)

        # Symmetric search test: -2.23mm smaller & +4.0mm larger overlap at 1000 DPI (exp_ov=245 px)
        t_a = rgb_full[:1200].copy()
        t_b_small = rgb_full[1200 - 157 : 2200].copy()  # -2.23mm overlap
        out_s, _, st_s = stitch_panorama_tiles([t_a, t_b_small], None, [245], dpi=1000)
        self.assertFalse(st_s[0].fallback)
        self.assertEqual(st_s[0].actual_overlap_px, 157)
        self.assertEqual(out_s.shape[0], 2200)

        t_b_large = rgb_full[1200 - 403 : 2200].copy()  # +4.0mm overlap
        out_l, _, st_l = stitch_panorama_tiles([t_a, t_b_large], None, [245], dpi=1000)
        self.assertFalse(st_l[0].fallback)
        self.assertEqual(st_l[0].actual_overlap_px, 403)
        self.assertEqual(out_l.shape[0], 2200)

        # Stage 1/2 ds > 1 test (w=1972 -> ds=3) with 2D non-collinear texture
        wide_h, wide_w = 1200, 1972
        yw = np.linspace(0, 10, wide_h, dtype=np.float32)[:, None]
        xw = np.linspace(0, 16, wide_w, dtype=np.float32)[None, :]
        wide_pat = 0.5 + 0.25 * np.sin(yw * 2.1 + 0.35 * yw * yw + xw * 1.3) + 0.18 * np.cos(yw * 3.7 - xw * 2.3)
        wide_full = np.clip(wide_pat * 65535.0, 0, 65535).astype(np.uint16)
        wide_rgb = np.stack([wide_full, wide_full, wide_full], axis=-1)
        w0 = wide_rgb[:700].copy()
        w1 = np.roll(wide_rgb[510:1200].copy(), shift=7, axis=1)
        out_w, _, st_w = stitch_panorama_tiles([w0, w1], None, [175], dpi=2000)
        self.assertFalse(st_w[0].fallback)
        self.assertEqual(st_w[0].actual_overlap_px, 190)
        self.assertEqual(st_w[0].dx_px, -7)
        self.assertEqual(out_w.shape[0], wide_h)

        # Blank overlap fallback
        flat0 = np.full((300, 200, 3), 20000, dtype=np.uint16)
        flat1 = np.full((300, 200, 3), 20000, dtype=np.uint16)
        out_f, _, st_f = stitch_panorama_tiles([flat0, flat1], None, [60], dpi=400)
        self.assertTrue(st_f[0].fallback)
        self.assertEqual(st_f[0].dx_px, 0)
        self.assertEqual(st_f[0].actual_overlap_px, 60)
        self.assertEqual(out_f.shape[0], 540)

        # Dtype coercion (uint16 + uint8), 2D grayscale, orphan prev_ir, narrow w=10
        u8_tile = (t_b_small >> 8).astype(np.uint8)
        out_mix, _, _ = stitch_panorama_tiles([t_a, u8_tile], None, [157], dpi=1000)
        self.assertEqual(out_mix.dtype, np.uint16)
        self.assertGreater(float(np.mean(out_mix[1500:])), 10000.0)

        gray0 = t_a[..., 0]
        gray1 = t_b_small[..., 0]
        out_g, _, _ = stitch_panorama_tiles([gray0, gray1], None, [157], dpi=1000)
        self.assertEqual(out_g.ndim, 2)
        self.assertEqual(out_g.shape[0], 2200)

        out_orp_rgb, out_orp_ir, _ = stitch_panorama_tiles([t_a, t_b_small], [t0_ir, None], [157], dpi=1000)
        self.assertIsNone(out_orp_ir)
        self.assertEqual(out_orp_rgb.shape[0], 2200)

        narrow0 = t_a[:, :10, :]
        narrow1 = t_b_small[:, :10, :]
        out_n, _, _ = stitch_panorama_tiles([narrow0, narrow1], None, [157], dpi=1000)
        self.assertEqual(out_n.shape[1], 10)

        # P0-3: 1D flat horizon/sea boundary (both same-array and independent tile noise) must trigger fallback
        h_hz, w_hz = 1200, 800
        col_x = np.linspace(0.0, 1.0, w_hz, dtype=np.float32)[None, :]
        horizon_1d = np.where(col_x < 0.45, 0.78, 0.18).astype(np.float32)
        for seed in (11, 22, 33):
            rng_hz = np.random.default_rng(seed)
            hz_img = np.clip(
                (horizon_1d + rng_hz.normal(0.0, 0.008, size=(h_hz, w_hz)).astype(np.float32)) * 65535.0,
                0,
                65535,
            ).astype(np.uint16)
            hz_rgb = np.stack([hz_img, hz_img, hz_img], axis=-1)
            _, _, st_hz = stitch_panorama_tiles([hz_rgb[:700], hz_rgb[500:]], None, [200], dpi=1000)
            self.assertTrue(st_hz[0].fallback)
            self.assertEqual(st_hz[0].dy_px, 0)
            self.assertEqual(st_hz[0].dx_px, 0)

            hz_t0 = np.clip(
                (horizon_1d + rng_hz.normal(0.0, 0.008, size=(700, w_hz)).astype(np.float32)) * 65535.0,
                0,
                65535,
            ).astype(np.uint16)
            hz_t1 = np.clip(
                (horizon_1d + rng_hz.normal(0.0, 0.008, size=(700, w_hz)).astype(np.float32)) * 65535.0,
                0,
                65535,
            ).astype(np.uint16)
            _, _, st_hz_indep = stitch_panorama_tiles(
                [np.stack([hz_t0] * 3, -1), np.stack([hz_t1] * 3, -1)],
                None,
                [200],
                dpi=1000,
            )
            self.assertTrue(st_hz_indep[0].fallback)
            self.assertEqual(st_hz_indep[0].dy_px, 0)
            self.assertEqual(st_hz_indep[0].dx_px, 0)

        # P0-4: 4000 DPI high-grain film (ds=7) must NOT reject Stage 2 1:1 refinement
        hg_h, hg_w = 1800, 3946
        rng_hg = np.random.default_rng(77)
        y_hg = np.linspace(0.0, 16.0, hg_h, dtype=np.float32)[:, None]
        x_hg = np.linspace(0.0, 32.0, hg_w, dtype=np.float32)[None, :]
        clean_hg = 0.50 + 0.18 * np.sin(y_hg * 2.1 + 0.3 * y_hg * y_hg + x_hg * 1.3) + 0.14 * np.cos(y_hg * 3.4 - x_hg * 2.1)
        grain_hg = rng_hg.normal(0.0, 0.08, size=(hg_h, hg_w)).astype(np.float32)
        full_hg = np.clip((clean_hg + grain_hg) * 65535.0, 0, 65535).astype(np.uint16)
        rgb_hg = np.stack([full_hg, full_hg, full_hg], axis=-1)
        t0_hg = rgb_hg[:1000].copy()
        t1_hg = np.roll(rgb_hg[700:1800].copy(), shift=11, axis=1)  # actual_ov=300 vs exp_ov=283 -> dy=+17, dx=-11
        _, _, st_hg = stitch_panorama_tiles([t0_hg, t1_hg], None, [283], dpi=4000)
        self.assertFalse(st_hg[0].fallback)
        self.assertLessEqual(abs(st_hg[0].dx_px - (-11)), 1)
        self.assertLessEqual(abs(st_hg[0].dy_px - 17), 1)

    def test_processing_wide_panorama_ridge_proxy_and_tiff(self) -> None:
        # Corner scratch response at -10 deg must match center on 4:1 wide panorama
        H, W = 986, 3937
        res_D = np.zeros((H, W), dtype=np.float32)
        for k in range(-25, 26):
            res_D[120 + k, 80 + int(round(k * 0.176))] = 0.045
            res_D[H // 2 + k, W // 2 + int(round(k * 0.176))] = 0.045
        valid = np.ones((H, W), dtype=bool)
        damp = np.ones((H, W), dtype=np.float32)
        rmap, _ = _compute_oriented_ridge_map(res_D, valid, damp, dpi=1000)
        corner_peak = float(np.max(rmap[90:150, 50:110]))
        center_peak = float(np.max(rmap[H // 2 - 30 : H // 2 + 30, W // 2 - 30 : W // 2 + 30]))
        self.assertGreater(corner_peak, 0.85 * center_peak)

        # Narrow-height wide crop proxy shape mismatch fix (reconstruct_rgb=True)
        H_ex, W_ex = 180, 4000
        rgb_ex = np.full((H_ex, W_ex, 3), 42000, dtype=np.uint16)
        ir_ex = np.full((H_ex, W_ex), 52000, dtype=np.uint16)
        ir_ex[88:92, 2000:2010] = 9000
        ana = prepare_ir_analysis(rgb_ex, ir_ex, dpi=1000, film_type="slide_positive")
        proxy_rgb = np.full((64, 1400, 3), 42000, dtype=np.uint16)
        cleaned, mask, _ = restore_from_ir_analysis(
            proxy_rgb, ana, sensitivity=0.55, reconstruct_rgb=True, target_max_dim=1400
        )
        self.assertEqual(cleaned.shape[:2], mask.shape[:2])

        # P0-5: slide_positive reconstruct_rgb=True (mutate_d_rgb=True) + _export_scan_result preserves defect_mask
        rgb_sl = np.full((120, 400, 3), 40000, dtype=np.uint16)
        ir_sl = np.full((120, 400), 50000, dtype=np.uint16)
        ir_sl[55:60, 195:205] = 8000
        cleaned_sl, mask_sl, state_sl = remove_dust_ir_density(
            rgb_sl, ir_sl, dpi=1000, film_type="slide_positive", reconstruct_rgb=True
        )
        self.assertEqual(cleaned_sl.shape, rgb_sl.shape)
        self.assertGreater(int((mask_sl > 0).sum()), 0)
        self.assertIsNotNone(state_sl.get("defect_mask"))

        # Uncompressed TIFF + DPI check (actual IFD tag verification)
        with tempfile.TemporaryDirectory() as tmp:
            tif_p = Path(tmp) / "wide.tif"
            save_image(np.full((64, 128, 3), 30000, dtype=np.uint16), str(tif_p), dpi=2000)
            self.assertTrue(tif_p.exists())
            self.assertGreater(tif_p.stat().st_size, 40000)
            from PIL import Image
            with Image.open(tif_p) as im:
                dpi_tag = im.info.get("dpi")
                self.assertIsNotNone(dpi_tag)
                self.assertAlmostEqual(float(dpi_tag[0]), 2000.0, places=1)
                self.assertAlmostEqual(float(dpi_tag[1]), 2000.0, places=1)
                self.assertEqual(im.info.get("compression"), "raw")

    def test_mocked_hardware_ls50_and_ls4000_protocol(self) -> None:
        # Test both 2-tile (65mm) and 3-tile crossing slots 2->3->4 (y=70, h=95mm)
        for product, bcd, ms in [("LS-50 ED", 0x0102, 1), ("LS-4000 ED", 0x0110, 2)]:
            for y_req, h_req, exp_tiles in [(2.5, 65.0, 2), (70.0, 95.0, 3)]:
                transport = _MockCoolscanTransport(product=product, bcd_device=bcd)
                scanner = CoolscanScanner(transport=transport)
                res = scanner.scan_window(
                    x_mm=0.0,
                    y_mm=y_req,
                    w_mm=25.06,
                    h_mm=h_req,
                    dpi=400,
                    bit_depth=14,
                    include_ir=True,
                    autofocus_first=True,
                    multisampling=ms,
                    skip_ae=False,
                )
                self.assertEqual(res.tile_count, exp_tiles)
                self.assertEqual(res.multisampling, ms)
                self.assertIsNotNone(res.ir)
                self.assertEqual(len(transport.af_calls), 1)
                ae_calls = [c for c in transport.set_window_calls if c["scan_kind"] == 0x40]
                self.assertEqual(len(ae_calls), 3)

                tile_rgb_windows = [
                    c for c in transport.set_window_calls
                    if c["scan_kind"] == 0x01 and c["wid"] in (1, 2, 3)
                ]
                self.assertEqual(len(tile_rgb_windows), exp_tiles * ms * 3)
                for w in tile_rgb_windows:
                    self.assertLessEqual(w["h_mud"], 5959)
                    self.assertEqual(w["exp"], transport.ae_exposures[w["wid"]])

                seams = (res.stitch_info or {}).get("seams", [])
                self.assertEqual(len(seams), exp_tiles - 1)
                for s in seams:
                    self.assertFalse(s["fallback"])
                    # LS-50 LS50_Y_SCALE physical overlap accuracy check (dy_px within +/- 2 px at 400 DPI)
                    self.assertLessEqual(abs(s["dy_px"]), 2)

                self.assertGreaterEqual(len(transport.frame_table_8f_calls), exp_tiles)
                self.assertGreaterEqual(len(transport.boundary_calls), exp_tiles)

        # LS-4000 single-frame scan_window uses shifted 0x88 + 0x8F anchored at hw_y (consistent with panorama tiles)
        t_single = _MockCoolscanTransport(product="LS-4000 ED", bcd_device=0x0110)
        s_single = CoolscanScanner(transport=t_single)
        res_single = s_single.scan_window(0.0, 8.0, 25.06, 26.0, dpi=400, skip_ae=True)
        hw_y_single = int(round(res_single.y_mm * 4000 / 25.4))
        self.assertEqual(hw_y_single % 7, 0)
        self.assertGreaterEqual(len(t_single.frame_table_8f_calls), 1)
        expected_8f = [CoolscanScanner._encode_transport_origin(s0)[0] for s0, _ in t_single.boundary_calls[-1]]
        self.assertEqual(t_single.frame_table_8f_calls[-1], expected_8f)
        self.assertIn(hw_y_single, t_single.frame_table_8f_calls[-1])

        # LS-50 must clamp multisampling=4 to 1
        t_ls50 = _MockCoolscanTransport(product="LS-50 ED", bcd_device=0x0102)
        s_ls50 = CoolscanScanner(transport=t_ls50)
        res_ms = s_ls50.scan_window(0.0, 2.5, 25.06, 65.0, dpi=400, multisampling=4, skip_ae=True)
        self.assertEqual(res_ms.multisampling, 1)

        # Cancel mid-tile raises InterruptedError and calls abort() + release()
        cancel_ev = threading.Event()
        t_cancel = _MockCoolscanTransport(product="LS-4000 ED", bcd_device=0x0110)
        s_cancel = CoolscanScanner(transport=t_cancel)
        def _cancel_cb(frac: float, msg: str) -> None:
            if frac > 0.25:
                cancel_ev.set()
        with self.assertRaises(InterruptedError):
            s_cancel.scan_window(0.0, 2.5, 25.06, 65.0, dpi=400, cancel_event=cancel_ev, progress_cb=_cancel_cb, skip_ae=True)
        self.assertGreaterEqual(t_cancel.abort_calls, 1)
        self.assertGreaterEqual(t_cancel.release_calls, 1)

        # P0-1: End-of-film sense matrix + abort() cleanup on Tile 2 EOF
        self.assertTrue(CoolscanScanner._is_end_of_film_sense(decode_sense(b"\x02\x02\x3A\x00")))
        self.assertTrue(CoolscanScanner._is_end_of_film_sense(decode_sense(b"\x09\x09\x80\x01")))
        self.assertTrue(CoolscanScanner._is_end_of_film_sense(decode_sense(b"\x09\x09\x80\x02")))
        self.assertTrue(CoolscanScanner._is_end_of_film_sense(decode_sense(b"\x03\x03\x3B\x00")))
        self.assertTrue(CoolscanScanner._is_end_of_film_sense(decode_sense(b"\x03\x03\x3B\x0E")))
        self.assertFalse(CoolscanScanner._is_end_of_film_sense(decode_sense(b"\x05\x05\x26\x00")))

        for eof_bytes in (b"\x02\x02\x3A\x00", b"\x09\x09\x80\x02", b"\x03\x03\x3B\x00"):
            t_eof = _MockCoolscanTransport(
                product="LS-50 ED",
                bcd_device=0x0102,
                eof_on_scan_index=2,
                eof_sense_bytes=eof_bytes,
            )
            s_eof = CoolscanScanner(transport=t_eof)
            res_eof = s_eof.scan_window(0.0, 70.0, 25.06, 95.0, dpi=400, include_ir=True, skip_ae=True)
            self.assertEqual(res_eof.tile_count, 2)
            self.assertIsNotNone(res_eof.ir)
            self.assertGreaterEqual(t_eof.abort_calls, 1)

        # P0-2: LS-50 slot 5+ (y=155, h=65 and y=130, h=95) keeps base <= 2500 and end <= 38499
        for y_slot5, h_slot5 in ((155.0, 65.0), (130.0, 95.0)):
            t_s5 = _MockCoolscanTransport(product="LS-50 ED", bcd_device=0x0102)
            s_s5 = CoolscanScanner(transport=t_s5)
            res_s5 = s_s5.scan_window(0.0, y_slot5, 25.06, h_slot5, dpi=400, skip_ae=True)
            self.assertGreaterEqual(res_s5.tile_count, 2)
            for bd in t_s5.boundary_calls:
                self.assertLessEqual(bd[0][0], CoolscanScanner.LS50_MAX_BASE_MUD)
                self.assertLessEqual(bd[-1][1], 38499)

    def test_simulator_e2e_ir_and_export(self) -> None:
        sim = SimulatedCoolscanScanner()

        # Full-width (25.06mm) 65mm quick preview must exercise non-zero dx_px registration
        res_prev = sim.scan_window(
            x_mm=0.0,
            y_mm=2.5,
            w_mm=25.06,
            h_mm=65.0,
            dpi=400,
            bit_depth=14,
            include_ir=False,
            autofocus_first=False,
            skip_ae=True,
        )
        self.assertEqual(res_prev.tile_count, 2)
        self.assertIsNone(res_prev.ir)
        self.assertFalse(res_prev.stitch_info["seams"][0]["fallback"])
        self.assertNotEqual(res_prev.stitch_info["seams"][0]["dx_px"], 0)

        # End-of-strip clamping: y=200, h=65 collapses to 1 tile (~32mm)
        res_eof = sim.scan_window(x_mm=0.0, y_mm=200.0, w_mm=25.06, h_mm=65.0, dpi=400, skip_ae=True)
        self.assertEqual(res_eof.tile_count, 1)
        self.assertLessEqual(res_eof.h_mm, 33.0)

        # 8-bit panorama with 4x multisampling
        res_8 = sim.scan_window(
            x_mm=0.0, y_mm=2.5, w_mm=25.06, h_mm=65.0, dpi=400, bit_depth=8, include_ir=True, multisampling=4
        )
        self.assertEqual(res_8.bit_depth, 8)
        self.assertEqual(res_8.rgb.dtype, np.uint8)
        self.assertEqual(res_8.multisampling, 4)

        # Cancel mid-scan on simulator
        cancel_ev = threading.Event()
        def _sim_cancel(frac: float, msg: str) -> None:
            if frac > 0.60:
                cancel_ev.set()
        with self.assertRaises(InterruptedError):
            sim.scan_window(0.0, 2.5, 25.06, 65.0, dpi=400, cancel_event=cancel_ev, progress_cb=_sim_cancel)

        # Full 1000 DPI 95mm 3-tile panorama + IR v3 + Export
        res_full = sim.scan_window(
            x_mm=0.0, y_mm=2.5, w_mm=25.06, h_mm=95.0, dpi=1000, bit_depth=14,
            include_ir=True, autofocus_first=True, multisampling=2,
        )
        self.assertEqual(res_full.tile_count, 3)
        raw_rgb, raw_ir = _orient_scan_landscape(res_full)
        analysis = prepare_ir_analysis(raw_rgb, raw_ir, dpi=res_full.dpi, film_type="color_negative")
        cleaned, mask, state = restore_from_ir_analysis(
            raw_rgb, analysis, sensitivity=0.55, reconstruct_rgb=False, target_max_dim=1400
        )
        self.assertIsNotNone(mask)
        self.assertEqual(max(cleaned.shape[:2]), 1400)
        self.assertIsNotNone(state.get("cleaned_density_f32"))

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            saved = _export_scan_result(
                res=res_full,
                params=RenderParams(),
                out_dir=out_dir,
                prefix="xpan_test",
                fmt="both",
                start_num=1,
                prevent_overwrite=True,
                jpeg_quality=95,
                frame_index=1,
                dump_raw_ir=False,
            )
            self.assertEqual(len(saved), 2)
            for fname in saved:
                self.assertTrue((out_dir / fname).exists())
                self.assertGreater((out_dir / fname).stat().st_size, 10000)

    def test_headless_gui_panorama_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "settings.ini")
            settings = QSettings(ini_path, QSettings.IniFormat)
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=settings,
            )
            try:
                win._edit_out_dir.setText(tmp)
                win._chk_sound_alert.setChecked(False)

                # Window minimum size fits 1340x840 (both width and height)
                self.assertLessEqual(win.minimumSizeHint().width(), 1340)
                self.assertLessEqual(win.minimumSizeHint().height(), 840)
                self.assertFalse(win._chk_prepend_lead.isChecked())
                win._chk_prepend_lead.setChecked(True)

                # Normal mode enforces 37.84mm single-pass guard
                self.assertFalse(win._chk_panorama_mode.isChecked())
                self.assertAlmostEqual(win._active_max_frame_length_mm(), 37.84, places=2)

                # XPan preset turns on panorama mode and places 65mm frames
                win._apply_xpan_preset()
                self.assertTrue(win._chk_panorama_mode.isChecked())
                self.assertTrue(win._strip_canvas.panorama_mode)
                self.assertGreaterEqual(len(win._strip_canvas.frames), 2)
                self.assertAlmostEqual(win._strip_canvas.frames[0].length_mm, 65.0, places=2)

                # Right-edge drag near 232mm must NOT falsely emit maxLengthExceeded
                canvas = win._strip_canvas
                canvas.resize(800, 220)
                exceeded_signals: list[float] = []
                canvas.maxLengthExceeded.connect(exceeded_signals.append)
                last_idx = len(canvas.frames) - 1
                canvas.select_frame(last_idx)
                canvas.frames[last_idx].y_mm = 190.0
                canvas.frames[last_idx].length_mm = 30.0
                sr = canvas._strip_rect()
                r = canvas._box_to_rect(canvas.frames[last_idx], sr)
                press_pt = QPoint(int(round(r.right())), int(round(r.center().y())))
                canvas.mousePressEvent(QMouseEvent(QMouseEvent.MouseButtonPress, press_pt, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
                move_pt = QPoint(int(round(sr.right() + 30)), int(round(r.center().y())))
                canvas.mouseMoveEvent(QMouseEvent(QMouseEvent.MouseMove, move_pt, Qt.NoButton, Qt.LeftButton, Qt.NoModifier))
                canvas.mouseReleaseEvent(QMouseEvent(QMouseEvent.MouseButtonRelease, move_pt, Qt.LeftButton, Qt.NoButton, Qt.NoModifier))
                self.assertEqual(exceeded_signals, [])
                self.assertAlmostEqual(canvas.frames[last_idx].end_mm(), 232.0, delta=0.5)

                # Toggling panorama mode OFF restores _spin_pitch from 68.0 to 38.0 and clamps frames
                win._chk_panorama_mode.setChecked(False)
                self.assertAlmostEqual(win._spin_pitch.value(), 38.0, places=2)
                self.assertAlmostEqual(win._strip_canvas.frames[0].length_mm, 37.84, places=2)

                # Re-apply XPan preset, verify _on_strip_ready preserves 65mm length
                win._apply_xpan_preset()
                ov = win.sim_scanner.scan_strip_overview(dpi=100, length_mm=232.0)
                win._on_strip_ready(ov)
                self.assertAlmostEqual(win._strip_canvas.frames[0].length_mm, 65.0, places=2)

                # Quick preview on XPan frame (400 DPI, unsaved)
                win._strip_canvas.select_frame(0)
                win._on_preview_single_clicked()
                self.assertTrue(win._worker.wait(10000))
                QCoreApplication.processEvents()
                self.assertIn(1, win._scanned_frames)
                self.assertIn(1, win._preview_only_frames)
                self.assertEqual(win._scanned_frames[1].tile_count, 2)

                # Mixed batch scan: F1=36mm single-pass, F3=65mm 2-tile (F2 disabled -> non-contiguous)
                win._strip_canvas.frames[0].length_mm = 36.0
                win._strip_canvas.frames[1].enabled = False
                win._strip_canvas.frames[2].enabled = True
                idx_400 = win._combo_dpi.findData(400)
                win._combo_dpi.setCurrentIndex(idx_400)
                start_before = win._spin_start_num.value()
                win._on_scan_batch_clicked()
                self.assertTrue(win._worker.wait(15000))
                QCoreApplication.processEvents()
                self.assertEqual(win._scanned_frames[1].tile_count, 1)
                self.assertEqual(win._scanned_frames[3].tile_count, 2)
                # Non-contiguous F1 + F3 -> start_num advances past max index (1 + 3 = 4)
                self.assertEqual(win._spin_start_num.value(), start_before + 3)

                # P0-7: Tab 2 meta + long ETA progress label must not blow up window minimum width or height
                win._on_worker_progress(50, "파노라마 타일 2/3 스캔 중 | 경과 01:23 · 남음 약 02:45 (초과 테스트 문자열)")
                self.assertLessEqual(win.minimumSizeHint().width(), 1340)
                self.assertLessEqual(win.minimumSizeHint().height(), 840)

                # P0-5: Stale-gen _on_preview_ready still caches analysis_entry & injects into pending job
                stale_ana = {"D_rgb": np.zeros((4, 4, 3), dtype=np.float32), "meta": {"test": True}}
                stale_key = (3, win._frame_scan_gen[3], "color_negative")
                win._preview_gen += 1
                win._preview_worker.submit(
                    win._preview_gen,
                    {"fidx": 3, "analysis_key": stale_key, "cached_analysis": None},
                )
                win._on_preview_ready(
                    win._preview_gen - 1,
                    {
                        "fidx": 3,
                        "scan_gen": win._frame_scan_gen[3],
                        "analysis_key": stale_key,
                        "analysis_entry": stale_ana,
                        "params": RenderParams(),
                        "disp_u8": np.zeros((4, 4, 3), dtype=np.uint8),
                        "mask": None,
                        "ir_diag": {},
                    },
                )
                self.assertIn(stale_key, win._ir_analysis_cache)
                with win._preview_worker._cond:
                    pending = win._preview_worker._pending_job
                    if pending is not None and pending.get("analysis_key") == stale_key:
                        self.assertIs(pending.get("cached_analysis"), stale_ana)
                win._preview_worker.clear_pending()

                # Frame deletion shifts _scanned_frames keys cleanly
                win._strip_canvas.select_frame(0)
                win._on_del_frame_clicked()
                self.assertNotIn(1, win._scanned_frames)
                self.assertIn(2, win._scanned_frames)

                # Save settings and reload in a fresh window
                win._apply_xpan_preset()
                win._save_settings()
            finally:
                # P0-6: Verify safe closeEvent with active background workers completes without deadlock/crash
                win.close()
                deadline = time.monotonic() + 15.0
                while (win._export_worker.isRunning() or win._preview_worker.isRunning() or win._close_pending) and time.monotonic() < deadline:
                    QCoreApplication.processEvents()
                    time.sleep(0.02)
                self.assertFalse(win._export_worker.isRunning())
                self.assertFalse(win._preview_worker.isRunning())
                self.assertFalse(win._close_pending)

            # Verify ExportWorker actually wrote files
            tifs = list(Path(tmp).glob("*.tif"))
            jpgs = list(Path(tmp).glob("*.jpg"))
            self.assertGreaterEqual(len(tifs), 2)
            self.assertGreaterEqual(len(jpgs), 2)

            # Reload settings round-trip
            win2 = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                self.assertTrue(win2._chk_panorama_mode.isChecked())
                self.assertTrue(win2._chk_prepend_lead.isChecked())
                self.assertAlmostEqual(win2._spin_flen.value(), 65.0, places=2)
                self.assertAlmostEqual(win2._spin_pitch.value(), 66.5, places=2)
                self.assertEqual(len(win2._strip_canvas.frames), 3)
            finally:
                win2._export_worker.stop()
                win2._export_worker.wait(5000)
                win2._preview_worker.stop()
                win2._preview_worker.wait(5000)
                win2.close()

    def test_detect_frozen_scanlines_and_seam_guard(self) -> None:
        rng = np.random.default_rng(7)
        h, w = 240, 200
        xs = np.linspace(0.0, 4.0 * np.pi, w, dtype=np.float32)[None, :]
        ys = np.linspace(0.0, 5.5 * np.pi, 140, dtype=np.float32)[:, None]
        tex = np.clip((0.5 + 0.35 * np.sin(ys) * np.cos(xs)) * 255.0, 0, 255).astype(np.uint8)
        top = np.repeat(tex[:, :, None], 3, axis=2)
        frozen_line = top[-1:, :, :]
        streak = np.repeat(frozen_line, h - 140, axis=0)
        tile_frozen = np.concatenate([top, streak], axis=0)
        is_f, start_r, run_l = detect_frozen_scanlines(tile_frozen, min_run_rows=32)
        self.assertTrue(is_f)
        self.assertGreaterEqual(start_r, 138)
        self.assertGreaterEqual(run_l, 90)

        # Uniform flat sky / clear border must NOT trigger frozen-scanline detector
        flat_sky = np.full((h, w, 3), 210, dtype=np.uint8)
        flat_sky[:, :, 2] = 235
        noise = rng.integers(-1, 2, size=(h, w, 3), dtype=np.int16)
        flat_sky = np.clip(flat_sky.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        is_flat_f, _, _ = detect_frozen_scanlines(flat_sky, min_run_rows=32)
        self.assertFalse(is_flat_f)

        # Frozen streak tails in adjacent tiles must not produce false ncc=1.0 seam match
        prev_tile = np.repeat(frozen_line, 260, axis=0)
        prev_tile[:140] = top
        next_tile = np.repeat(frozen_line, 260, axis=0)
        _, _, stats = register_and_blend_seam(
            prev_rgb=prev_tile,
            next_rgb=next_tile,
            prev_ir=None,
            next_ir=None,
            expected_overlap_px=100,
            dpi=400,
        )
        self.assertTrue(stats.fallback)

    def test_scan_strip_overview_wait_ready_and_retry(self) -> None:
        class _ContRetryMock(_MockCoolscanTransport):
            def __init__(self) -> None:
                super().__init__(product="LS-4000 ED", bcd_device=0x0110)
                self._failed_first_kind2 = False

            def execute_cdb(
                self,
                cdb: bytes,
                direction: int = ScannerTransport.DIR_NONE,
                data_out: bytes = b"",
                alloc_len: int = 0,
                chunk_size: int = 65536,
            ) -> tuple[bytes, SenseInfo]:
                op = cdb[0]
                if op == 0x24:
                    w = data_out[8:58]
                    if w[42] == 0x02 and not self._failed_first_kind2:
                        self._failed_first_kind2 = True
                        self.cdbs.append((op, cdb, data_out))
                        return b"", decode_sense(b"\x05\x05\x26\x00")
                if op == 0x28:
                    if cdb[2] != 0x00:
                        self.cdbs.append((op, cdb, data_out))
                        return bytes(alloc_len), _ok_sense()
                    w1 = self._active_windows.get(1, {})
                    if w1.get("scan_kind") == 0x02:
                        self.cdbs.append((op, cdb, data_out))
                        cont_lw = 96
                        line_bytes = cont_lw * 3 * 2
                        n_lines = max(1, alloc_len // line_bytes)
                        vals = np.full((n_lines, 3, cont_lw), 12000, dtype=">u2")
                        raw = vals.tobytes()
                        if len(raw) < alloc_len:
                            raw = raw + bytes(alloc_len - len(raw))
                        return raw[:alloc_len], _ok_sense()
                return super().execute_cdb(
                    cdb, direction=direction, data_out=data_out, alloc_len=alloc_len, chunk_size=chunk_size
                )

        t = _ContRetryMock()
        scanner = CoolscanScanner(transport=t)
        res = scanner.scan_strip_overview()
        self.assertEqual(res.dpi, 97)
        self.assertGreaterEqual(t.abort_calls, 1)

        # Verify wait_ready (0x00) runs after final E0/B4(0) + C1 before RELEASE (0x17)
        b4_off_indices = [
            idx for idx, (op, cdb, data_out) in enumerate(t.cdbs)
            if op == 0xE0 and len(cdb) > 2 and cdb[2] == 0xB4 and data_out == bytes(9)
        ]
        self.assertGreaterEqual(len(b4_off_indices), 2)
        last_b4_off = b4_off_indices[-1]
        tail_ops = [op for op, _, _ in t.cdbs[last_b4_off:]]
        self.assertIn(0xC1, tail_ops)
        self.assertIn(0x00, tail_ops)
        self.assertIn(0x17, tail_ops)
        self.assertLess(tail_ops.index(0xC1), tail_ops.index(0x00))
        self.assertLess(tail_ops.index(0x00), tail_ops.index(0x17))

    @unittest.skipUnless(sys.platform == "win32", "Windows scsiscan.sys overlapped I/O test")
    def test_ls4000_overlapped_cancel_and_recover(self) -> None:
        import ctypes
        from unittest.mock import patch

        class _FakeKernel32:
            def __init__(self) -> None:
                self.create_calls: list[tuple[str, int, int]] = []
                self.closed_handles: list[int] = []
                self.cancel_calls: list[int] = []
                self.ioctl_calls: list[tuple[int, int, bool]] = []
                self._next_handle = 100
                self._next_event = 900
                self._last_error = 0
                self.fail_cmd_with_995 = False
                self.pending_once = True
                self._pending_in_buf = None

            def CreateFileW(self, path, access, share, sec, disp, flags, tmpl):
                self.create_calls.append((path, share, flags))
                self._next_handle += 1
                return self._next_handle

            def CloseHandle(self, h):
                val = int(h.value) if hasattr(h, "value") else int(h)
                self.closed_handles.append(val)
                return 1

            def CreateEventW(self, sec, manual_reset, initial_state, name):
                self._next_event += 1
                return self._next_event

            def CancelIoEx(self, handle, lp_overlapped):
                val = int(handle.value) if hasattr(handle, "value") else int(handle)
                self.cancel_calls.append(val)
                return 1

            def DeviceIoControl(self, handle, ioctl, in_buf, in_size, out_buf, out_size, ret_ptr, ov_ptr):
                val = int(handle.value) if hasattr(handle, "value") else int(handle)
                self.ioctl_calls.append((val, int(ioctl), ov_ptr is not None))
                if int(ioctl) == IOCTL_SCSISCAN_SET_TIMEOUT:
                    return 1
                if int(ioctl) == IOCTL_SCSISCAN_CMD:
                    if ov_ptr is not None and self.pending_once:
                        self.pending_once = False
                        self._pending_in_buf = in_buf
                        self._last_error = ERROR_IO_PENDING
                        return 0
                    if self.fail_cmd_with_995:
                        self._last_error = ERROR_OPERATION_ABORTED
                        return 0
                    from coolscan.scsi_transport import _SCSISCAN_CMD
                    cmd = ctypes.cast(in_buf, ctypes.POINTER(_SCSISCAN_CMD)).contents
                    cmd.pSrbStatus[0] = SRB_STATUS_SUCCESS
                    return 1
                return 1

            def GetOverlappedResult(self, handle, ov_ptr, ret_ptr, wait):
                if self.fail_cmd_with_995:
                    self._last_error = ERROR_OPERATION_ABORTED
                    return 0
                if self._pending_in_buf is not None:
                    from coolscan.scsi_transport import _SCSISCAN_CMD
                    cmd = ctypes.cast(self._pending_in_buf, ctypes.POINTER(_SCSISCAN_CMD)).contents
                    cmd.pSrbStatus[0] = SRB_STATUS_SUCCESS
                    self._pending_in_buf = None
                return 1

        fake_k32 = _FakeKernel32()
        summary = DeviceSummary(
            device_path=r"\\.\Scanner0",
            bus_type="firewire",
            model_name="Coolscan 4000 ED (LS-4000)",
            product_code="LS-4000",
        )
        tr = ScsiScanTransport(device_path=r"\\.\Scanner0")
        tr._k32 = fake_k32
        with (
            patch.object(ScsiScanTransport, "discover", return_value=[summary]),
            patch("coolscan.scsi_transport.ctypes.get_last_error", side_effect=lambda: fake_k32._last_error),
        ):
            tr.open()
            self.assertTrue(tr.is_open)
            self.assertEqual(fake_k32.create_calls[-1][2], FILE_FLAG_OVERLAPPED)
            self.assertTrue(any(c[1] == IOCTL_SCSISCAN_SET_TIMEOUT and c[2] for c in fake_k32.ioctl_calls))

            # ERROR_IO_PENDING -> GetOverlappedResult completes cleanly
            _, sense_ok = tr.execute_cdb(bytes(6), direction=ScannerTransport.DIR_NONE)
            self.assertTrue(sense_ok.is_ok)
            self.assertFalse(tr.needs_recovery)

            # ERROR_OPERATION_ABORTED (995) -> ScsiTransportError(aborted=True) and needs_recovery=True
            fake_k32.fail_cmd_with_995 = True
            fake_k32.pending_once = True
            with self.assertRaises(ScsiTransportError) as ctx:
                tr.execute_cdb(bytes(6), direction=ScannerTransport.DIR_NONE)
            self.assertTrue(ctx.exception.is_aborted)
            self.assertFalse(ctx.exception.is_disconnected)
            self.assertEqual(ctx.exception.winerror, ERROR_OPERATION_ABORTED)
            self.assertTrue(tr.needs_recovery)

            # recover() cancels, closes, reopens OVERLAPPED, resets timeouts, clears needs_recovery
            fake_k32.fail_cmd_with_995 = False
            prev_opens = len(fake_k32.create_calls)
            tr.recover()
            self.assertFalse(tr.needs_recovery)
            self.assertTrue(tr.is_open)
            self.assertGreaterEqual(len(fake_k32.cancel_calls), 1)
            self.assertEqual(len(fake_k32.create_calls), prev_opens + 1)
            self.assertEqual(fake_k32.create_calls[-1][2], FILE_FLAG_OVERLAPPED)

        # High-level CoolscanScanner abort/recover across both LS-4000 and LS-50
        class _AbortInjectMock(_MockCoolscanTransport):
            def __init__(self, product: str) -> None:
                super().__init__(product=product, bcd_device=0x0110)
                self.abort_on_op: Optional[int] = None
                self.inject_seq_err_op: Optional[int] = None
                self.needs_recovery: bool = False
                self.recover_calls: int = 0
                self._rd_hits = 0

            def recover(self) -> None:
                self.recover_calls += 1
                self.needs_recovery = False

            def execute_cdb(
                self,
                cdb: bytes,
                direction: int = ScannerTransport.DIR_NONE,
                data_out: bytes = b"",
                alloc_len: int = 0,
                chunk_size: int = 65536,
            ) -> tuple[bytes, SenseInfo]:
                op = cdb[0]
                if self.inject_seq_err_op is not None and op == self.inject_seq_err_op:
                    self.inject_seq_err_op = None
                    self.cdbs.append((op, cdb, data_out))
                    return b"", decode_sense(b"\x05\x05\x2C\x00")
                if self.abort_on_op is not None and op == self.abort_on_op:
                    if op != 0x28 or self._rd_hits >= 1:
                        self.abort_on_op = None
                        self.needs_recovery = True
                        raise ScsiTransportError("Injected WinError 995", winerror=995, aborted=True)
                    self._rd_hits += 1
                if op == 0x28 and self._active_windows.get(1, {}).get("scan_kind") == 0x02:
                    self.cdbs.append((op, cdb, data_out))
                    cont_lw = 96
                    n_lines = max(1, alloc_len // (cont_lw * 6))
                    raw = np.full((n_lines, 3, cont_lw), 12000, dtype=">u2").tobytes()
                    return raw[:alloc_len].ljust(alloc_len, b"\x00"), _ok_sense()
                return super().execute_cdb(
                    cdb, direction=direction, data_out=data_out, alloc_len=alloc_len, chunk_size=chunk_size
                )

        for product in ("LS-4000 ED", "LS-50 ED"):
            tm = _AbortInjectMock(product=product)
            sc = CoolscanScanner(transport=tm)

            # 1) Cancel via WinError 995 mid-scan_window -> InterruptedError + recover + abort(0xC0)
            tm.abort_on_op = 0x28
            with self.assertRaises(InterruptedError):
                sc.scan_window(0.0, 2.5, 25.06, 20.0, dpi=400, include_ir=False, skip_ae=True)
            self.assertGreaterEqual(tm.recover_calls, 1)
            self.assertGreaterEqual(tm.abort_calls, 1)
            self.assertFalse(tm.needs_recovery)

            # Subsequent scan recovers even if 0x05/2C/00 lingers on MODE SELECT
            tm.inject_seq_err_op = 0x15
            res_after = sc.scan_window(0.0, 2.5, 25.06, 20.0, dpi=400, include_ir=False, skip_ae=True)
            self.assertGreater(res_after.height_px, 0)

            # 2) Cancel via WinError 995 mid-panorama -> InterruptedError + recover + cleanup
            tm.abort_on_op = 0x28
            tm._rd_hits = 0
            with self.assertRaises(InterruptedError):
                sc.scan_window(0.0, 2.5, 25.06, 65.0, dpi=400, include_ir=False, skip_ae=True)
            self.assertFalse(tm.needs_recovery)

            # 3) Cancel via WinError 995 mid-97-DPI overview -> InterruptedError + recover + B4(0) cleanup
            tm.abort_on_op = 0x28
            tm._rd_hits = 0
            prev_rec = tm.recover_calls
            with self.assertRaises(InterruptedError):
                sc.scan_strip_overview()
            self.assertGreater(tm.recover_calls, prev_rec)
            self.assertFalse(tm.needs_recovery)
            res_ov = sc.scan_strip_overview()
            self.assertEqual(res_ov.dpi, 97)

            # 4) Cancel via WinError 995 in autofocus, measure_auto_exposure, eject_film
            for abort_op, fn in (
                (0xC1, lambda: sc.autofocus(12.0, 20.0)),
                (0x1B, lambda: sc.measure_auto_exposure(0, 0, 1000, 1000, 400)),
                (0xC1, lambda: sc.eject_film()),
            ):
                tm.abort_on_op = abort_op
                with self.assertRaises(InterruptedError):
                    fn()
                self.assertFalse(tm.needs_recovery)

        # Multisampling uint32 path in single-tile scan_window (LS-4000)
        tm_ms = _AbortInjectMock(product="LS-4000 ED")
        sc_ms = CoolscanScanner(transport=tm_ms)
        res_ms2 = sc_ms.scan_window(0.0, 2.5, 25.06, 20.0, dpi=400, include_ir=True, multisampling=2, skip_ae=True)
        self.assertEqual(res_ms2.multisampling, 2)
        self.assertEqual(res_ms2.rgb.dtype, np.uint16)
        self.assertIsNotNone(res_ms2.ir)
        self.assertEqual(res_ms2.ir.dtype, np.uint16)

    def test_qsettings_ls4000_y_offset_migration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "legacy_settings.ini")
            legacy = QSettings(ini_path, QSettings.IniFormat)
            legacy.setValue("strip/y_offset_LS-4000", -1.50)
            legacy.setValue("strip/y_offset_LS-50", 1.85)
            legacy.sync()

            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                self.assertAlmostEqual(
                    win._saved_y_offsets["LS-4000"],
                    float(CoolscanScanner.LS4000_Y_OFFSET_MM),
                    places=2,
                )
                self.assertAlmostEqual(win._saved_y_offsets["LS-50"], 1.85, places=2)
                self.assertNotIn("schema_version", win._saved_y_offsets)

                check_s = QSettings(ini_path, QSettings.IniFormat)
                self.assertEqual(check_s.value("strip/y_offset_schema_version", type=int), 2)
                self.assertAlmostEqual(
                    float(check_s.value("strip/y_offset_LS-4000", type=float)),
                    float(CoolscanScanner.LS4000_Y_OFFSET_MM),
                    places=2,
                )

                # User custom value after migration must be preserved across reloads
                win._saved_y_offsets["LS-4000"] = 4.25
                win._save_settings()
            finally:
                win._export_worker.stop()
                win._export_worker.wait(5000)
                win._preview_worker.stop()
                win._preview_worker.wait(5000)
                win.close()

            win2 = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                self.assertAlmostEqual(win2._saved_y_offsets["LS-4000"], 4.25, places=2)
                self.assertAlmostEqual(win2._saved_y_offsets["LS-50"], 1.85, places=2)
            finally:
                win2._export_worker.stop()
                win2._export_worker.wait(5000)
                win2._preview_worker.stop()
                win2._preview_worker.wait(5000)
                win2.close()

    def test_overview_leading_edge_prepend_ls4000_and_ls50(self) -> None:
        from coolscan.scanner import prepend_leading_edge_to_overview

        # 1) Pure function accuracy + tone/brightness match + blank leader skip
        ov_h_mm = 190.0
        probe_h_mm = 22.0
        w_ov = 96
        h_ov = 712
        mm_per_px = ov_h_mm / h_ov
        probe_h_px = int(round(probe_h_mm / (25.4 / 200.0)))
        probe_w_px = 196

        yp = np.linspace(0.0, probe_h_mm, probe_h_px, dtype=np.float32)[:, None]
        xp = np.linspace(0.0, 25.0, probe_w_px, dtype=np.float32)[None, :]
        tex_p = 0.45 + 0.25 * np.sin(yp * 0.85 + 0.04 * yp * yp) * np.cos(xp * 0.42) + 0.14 * np.sin((yp + xp) * 0.55)
        probe_u16 = np.clip(np.stack([tex_p * 1.12, tex_p * 0.92, tex_p * 0.85], axis=-1) * 42000.0 + 4000.0, 0, 65535).astype(np.uint16)

        lead_true_mm = 5.2
        yo = np.linspace(lead_true_mm, lead_true_mm + ov_h_mm, h_ov, dtype=np.float32)[:, None]
        xo = np.linspace(0.0, 25.0, w_ov, dtype=np.float32)[None, :]
        tex_o = 0.45 + 0.25 * np.sin(yo * 0.85 + 0.04 * yo * yo) * np.cos(xo * 0.42) + 0.14 * np.sin((yo + xo) * 0.55)
        ov_u8 = np.clip(np.stack([tex_o, tex_o, tex_o], axis=-1) * 210.0 + 15.0, 0, 255).astype(np.uint8)

        merged, prepended_mm, measured_off, conf = prepend_leading_edge_to_overview(
            overview_rgb=ov_u8,
            overview_h_mm=ov_h_mm,
            probe_rgb=probe_u16,
            probe_h_mm=probe_h_mm,
            y_scale=1.0,
        )
        self.assertIsNotNone(merged)
        assert merged is not None
        self.assertGreater(conf, 0.90)
        self.assertAlmostEqual(prepended_mm, lead_true_mm, delta=0.45)
        self.assertIsNotNone(measured_off)
        self.assertAlmostEqual(float(measured_off), lead_true_mm, delta=0.45)
        self.assertEqual(merged.shape[1:], ov_u8.shape[1:])
        self.assertGreater(merged.shape[0], ov_u8.shape[0])

        # Blank leader must safely skip without merging
        blank_ov = np.full_like(ov_u8, 200)
        m_b, p_b, off_b, _ = prepend_leading_edge_to_overview(blank_ov, ov_h_mm, probe_u16, probe_h_mm)
        self.assertIsNone(m_b)
        self.assertEqual(p_b, 0.0)
        self.assertIsNone(off_b)

        # 2) Mocked hardware E2E for both LS-4000 (lead=5.0mm) and LS-50 (lead=2.5mm)
        class _LeadMockTransport(_MockCoolscanTransport):
            def __init__(self, product: str, overview_start_mm: float) -> None:
                super().__init__(product=product, bcd_device=0x0110)
                self._overview_start_mm = float(overview_start_mm)

            def _pattern(self, phys_y_mud: np.ndarray, phys_x_mud: np.ndarray) -> np.ndarray:
                ym = phys_y_mud * (25.4 / 4000.0)
                xm = phys_x_mud * (25.4 / 4000.0)
                return (
                    0.45
                    + 0.28 * np.sin(ym * 0.72 + 0.025 * ym * ym) * np.cos(xm * 0.35)
                    + 0.14 * np.cos((ym - xm) * 0.50)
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
                if op == 0x28:
                    if cdb[2] != 0x00:
                        self.cdbs.append((op, cdb, data_out))
                        return bytes(alloc_len), _ok_sense()
                    w1 = self._active_windows.get(1, {})
                    if w1.get("scan_kind") == 0x02:
                        self.cdbs.append((op, cdb, data_out))
                        start_mud = self._overview_start_mm * 4000.0 / 25.4
                        if self._is_ls50:
                            line_bytes = 1024
                            n_lines = max(1, alloc_len // line_bytes)
                            pitch_mud = 4000.0 / 97.0
                            ys = (start_mud + (self._read_cursor_y + np.arange(n_lines)) * pitch_mud).astype(np.float32)[:, None]
                            # _decode_ved_overview_data extracts [6:6+96*3*2] -> (n,3,96) -> [:, -3::-1, :]
                            valid_w = 96
                            xs = np.linspace(0.0, 3946.0, valid_w, dtype=np.float32)[None, :]
                            vals = np.clip(self._pattern(ys, xs) * 12000.0, 400, 15000).astype(">u2")
                            rgb16 = np.zeros((n_lines, 3, valid_w), dtype=">u2")
                            for c in range(3):
                                rgb16[:, c, :] = vals
                            blocks = np.zeros((n_lines, line_bytes), dtype=np.uint8)
                            blocks[:, 6 : 6 + valid_w * 3 * 2] = np.frombuffer(rgb16.tobytes(), dtype=np.uint8).reshape(n_lines, valid_w * 3 * 2)
                            self._read_cursor_y += n_lines
                            raw = blocks.tobytes()
                            return raw[:alloc_len], _ok_sense()
                        else:
                            cont_lw = 96
                            line_bytes = cont_lw * 3 * 2
                            n_lines = max(1, alloc_len // line_bytes)
                            pitch_mud = 42.0
                            ys = (start_mud + (self._read_cursor_y + np.arange(n_lines)) * pitch_mud).astype(np.float32)[:, None]
                            xs = np.linspace(0.0, 3946.0, cont_lw, dtype=np.float32)[None, :]
                            vals = np.clip(self._pattern(ys, xs) * 12000.0, 400, 15000).astype(">u2")
                            block = np.zeros((n_lines, 3, cont_lw), dtype=">u2")
                            for c in range(3):
                                block[:, c, :] = vals
                            self._read_cursor_y += n_lines
                            raw = block.tobytes()
                            return raw[:alloc_len].ljust(alloc_len, b"\x00"), _ok_sense()

                    # scan_kind == 0x01: share exact same physical pattern function
                    pitch = max(1, 4000 // max(100, int(w1.get("x_res", 400))))
                    lw = max(2, int(w1.get("w_mud", 4000)) // pitch)
                    lh = max(2, int(w1.get("h_mud", 4000)) // pitch)
                    y_off = int(w1.get("y_off", 0))
                    bpp = int(w1.get("bpp", 14))
                    n_colors = max(1, len(self._last_scan_windows))
                    bytes_per_px = 2 if bpp > 8 else 1
                    line_bytes = n_colors * lw * bytes_per_px
                    n_lines = max(1, min(lh - self._read_cursor_y, alloc_len // max(1, line_bytes)))
                    phys_y_off = float(y_off) / 1.0195 if self._is_ls50 else float(y_off)
                    ys = (phys_y_off + (self._read_cursor_y + np.arange(n_lines)) * pitch).astype(np.float32)[:, None]
                    xs = np.linspace(0.0, 3946.0, lw, dtype=np.float32)[None, :]
                    vals = np.clip(self._pattern(ys, xs) * (12000.0 if bytes_per_px == 2 else 220.0), 400 if bytes_per_px == 2 else 10, 15000 if bytes_per_px == 2 else 245)
                    self._read_cursor_y += n_lines
                    if bytes_per_px == 2:
                        vals_q = vals.astype(">u2")
                        block = np.zeros((n_colors, n_lines, lw) if self._is_ls50 else (n_lines, n_colors, lw), dtype=">u2")
                        for c in range(n_colors):
                            if self._is_ls50:
                                block[c] = vals_q
                            else:
                                block[:, c, :] = vals_q
                    else:
                        vals_q = vals.astype(np.uint8)
                        block = np.zeros((n_colors, n_lines, lw) if self._is_ls50 else (n_lines, n_colors, lw), dtype=np.uint8)
                        for c in range(n_colors):
                            if self._is_ls50:
                                block[c] = vals_q
                            else:
                                block[:, c, :] = vals_q
                    raw = block.tobytes()
                    return raw[:alloc_len].ljust(alloc_len, b"\x00"), _ok_sense()
                return super().execute_cdb(
                    cdb, direction=direction, data_out=data_out, alloc_len=alloc_len, chunk_size=chunk_size
                )

        for product, true_lead_mm, y_scale in [("LS-4000 ED", 5.0, 1.0), ("LS-50 ED", 2.5, 1.0195)]:
            tm = _LeadMockTransport(product=product, overview_start_mm=true_lead_mm)
            sc = CoolscanScanner(transport=tm)
            default_off = sc.default_y_offset_mm()

            res_ov = sc.scan_strip_overview()
            self.assertGreater(res_ov.lead_prepended_mm, 0.5)
            self.assertAlmostEqual(res_ov.lead_prepended_mm, true_lead_mm, delta=0.55)
            # Leading-edge prepend must NOT overwrite user/default linear y_offset
            self.assertAlmostEqual(sc.get_y_offset_mm(), default_off, places=2)

            # calibrate_strip_y_offset accounts for overview_lead_mm and yields exact linear y_offset
            sw_before = len(tm.set_window_calls)
            cal_m, cal_c, cal_f = sc.calibrate_strip_y_offset(res_ov)
            self.assertGreater(len(tm.set_window_calls), sw_before)
            self.assertEqual(cal_f, 1)
            self.assertGreaterEqual(cal_c, 0.55)
            self.assertIsNotNone(cal_m)
            self.assertAlmostEqual(float(cal_m), true_lead_mm * y_scale, delta=0.55)
            self.assertAlmostEqual(sc.get_y_offset_mm(), float(cal_m), places=2)

            # Single frame at y=0.0 on merged overview must start right near hw_y=0mm
            res_f1 = sc.scan_window(0.0, 0.0, 25.06, 25.0, dpi=400, include_ir=False, skip_ae=True)
            self.assertLess(res_f1.y_mm, 0.6)

            # Downstream frame at y=60.0 must map cleanly to physical 60.0mm
            res_f2 = sc.scan_window(0.0, 60.0, 25.06, 25.0, dpi=400, include_ir=False, skip_ae=True)
            self.assertAlmostEqual(res_f2.y_mm / y_scale, 60.0, delta=0.6)

            # Panorama starting at y=0.0 must also anchor tile 0 near hw_y=0mm
            res_pano = sc.scan_window(0.0, 0.0, 25.06, 65.0, dpi=400, include_ir=False, skip_ae=True)
            self.assertEqual(res_pano.tile_count, 2)
            self.assertLess(res_pano.y_mm, 0.6)


    def test_ls5000_profile_16bit_and_multisampling(self) -> None:
        from coolscan.scanner import CoolscanScanner, ScannerProfile
        from coolscan.sense_codes import SenseInfo, decode_sense
        from coolscan.transport import ScannerTransport
        from coolscan.usb_transport import UsbDeviceSummary

        prof_code = ScannerProfile.for_model("LS-5000")
        prof_name = ScannerProfile.for_model("Super Coolscan 5000 ED")
        for prof in (prof_code, prof_name):
            self.assertEqual(prof.model_key, "LS-5000")
            self.assertEqual(prof.max_bits, 16)
            self.assertTrue(prof.supports_multisampling)
            self.assertTrue(prof.use_usb_512_block_padding)

        class _FakeLS5000Transport(ScannerTransport):
            def __init__(self) -> None:
                super().__init__()
                self.summary = UsbDeviceSummary(
                    device_path="libusb://001:002",
                    bus_type="usb",
                    model_name="Super Coolscan 5000 ED (LS-5000)",
                    product_code="LS-5000",
                    vendor_id=0x04B0,
                    product_id=0x4002,
                    max_packet_size=512,
                )
                self.read_alloc_lens: list[int] = []
                self.set_window_payloads: list[bytes] = []
                self._line_idx = 0

            @property
            def is_open(self) -> bool:
                return True

            def open(self):
                return self.summary

            def close(self) -> None:
                pass

            def set_timeouts(self, read_s: int, write_s: int, event_s: int = 5) -> None:
                pass

            def reset_pipes(self) -> None:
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
                ok = decode_sense(bytes(18))
                if op == 0x24:  # SET WINDOW
                    self.set_window_payloads.append(data_out)
                    return b"", ok
                if op == 0x25:  # GET WINDOW
                    buf = bytearray(max(alloc_len, 66))
                    # Report 4x2 window at 16-bit, 3 channels (offsets match _parse_get_window_reply)
                    # header 8B + descriptor
                    # width at desc+12..16, length at desc+16..20, bits at desc+25
                    struct.pack_into(">II", buf, 8 + 12, 4, 2)
                    buf[8 + 25] = 16
                    return bytes(buf[:alloc_len]), ok
                if op == 0x28:  # READ(10)
                    self.read_alloc_lens.append(alloc_len)
                    # Channel-planar 1 line: 4 pixels x 3 channels x 2 bytes (big-endian u16)
                    vals = [0xABCD, 0xABCD, 0xABCD, 0xABCD, 0x1234, 0x1234, 0x1234, 0x1234, 0xF00D, 0xF00D, 0xF00D, 0xF00D]
                    raw = struct.pack(">" + "H" * len(vals), *vals)
                    if len(raw) < alloc_len:
                        raw += bytes(alloc_len - len(raw))
                    self._line_idx += 1
                    return raw[:alloc_len], ok
                return bytes(alloc_len), ok

        tr = _FakeLS5000Transport()
        sc = CoolscanScanner(transport=tr)
        sc.profile = prof_code
        sc._profile_loaded = True
        self.assertAlmostEqual(CoolscanScanner.LS5000_Y_SCALE, 1.0195, places=4)
        self.assertAlmostEqual(CoolscanScanner.LS5000_Y_OFFSET_MM, 1.0, places=4)
        self.assertAlmostEqual(
            CoolscanScanner.LS5000_OVERVIEW_LINE_PITCH_MUD,
            (4000.0 / 97.0) * (1.0295 / 1.0195),
            places=4,
        )
        self.assertAlmostEqual(CoolscanScanner.LS50_OVERVIEW_LINE_PITCH_MUD, 4000.0 / 97.0, places=4)
        self.assertAlmostEqual(sc.y_scale(), 1.0195, places=4)
        self.assertAlmostEqual(sc.default_y_offset_mm(), 1.0, places=4)

        # Verify LS-50 and LS-4000 defaults remain intact (backward compatibility)
        sc_ls50 = CoolscanScanner(transport=_MockCoolscanTransport("LS-50 ED"))
        sc_ls50.profile = ScannerProfile.for_model("LS-50 ED")
        sc_ls50._profile_loaded = True
        self.assertAlmostEqual(CoolscanScanner.LS50_Y_SCALE, 1.0195, places=4)
        self.assertAlmostEqual(CoolscanScanner.LS50_Y_OFFSET_MM, 1.5, places=4)
        self.assertAlmostEqual(sc_ls50.y_scale(), 1.0195, places=4)
        self.assertAlmostEqual(sc_ls50.default_y_offset_mm(), 1.5, places=4)

        sc_ls4000 = CoolscanScanner(transport=_MockCoolscanTransport("LS-4000 ED"))
        sc_ls4000.profile = ScannerProfile.for_model("LS-4000 ED")
        sc_ls4000._profile_loaded = True
        self.assertAlmostEqual(sc_ls4000.y_scale(), 1.0, places=4)
        self.assertAlmostEqual(sc_ls4000.default_y_offset_mm(), 3.80, places=4)

        rgb, ir = sc._scan_single_tile(
            x_off_mud=0,
            y_off_mud=0,
            lw=4,
            lh=2,
            pitch=1,
            real_dpi=4000,
            bit_depth=14,
            include_ir=False,
            exposures={1: 60000, 2: 60000, 3: 60000},
        )
        self.assertIsNone(ir)
        self.assertEqual(rgb.shape, (2, 4, 3))
        self.assertEqual(rgb.dtype, np.uint16)
        # 16-bit LS-5000 must NOT shift bits (shift_bits == 0)
        self.assertEqual(int(rgb[0, 0, 0]), 0xABCD)
        self.assertEqual(int(rgb[0, 0, 1]), 0x1234)
        self.assertEqual(int(rgb[0, 0, 2]), 0xF00D)
        # Multi-line READ(0x28) on LS-5000 with per-line 512-byte USB stride (2 lines = 1024B in 1 READ)
        self.assertEqual(len(tr.read_alloc_lens), 1)
        self.assertTrue(all(n == 1024 for n in tr.read_alloc_lens))
        # SET WINDOW descriptor byte w[26] (offset 8+26=34) must carry max_bits=16
        self.assertEqual(len(tr.set_window_payloads), 3)
        self.assertTrue(all(p[8 + 26] == 16 for p in tr.set_window_payloads))

        # Verify scan_window enables multisampling=2 for LS-5000 (2 passes x 2 lines = 4 extra reads)
        prev_reads = len(tr.read_alloc_lens)
        tr.set_window_payloads.clear()
        res_ms = sc.scan_window(
            x_mm=0.0,
            y_mm=0.0,
            w_mm=1.0,
            h_mm=0.5,
            dpi=400,
            bit_depth=14,
            include_ir=False,
            multisampling=2,
            skip_ae=True,
        )
        self.assertEqual(res_ms.bit_depth, 16)
        self.assertEqual(res_ms.multisampling, 2)
        self.assertGreater(len(tr.read_alloc_lens), prev_reads)

    def test_libusb_transport_protocol_and_routing(self) -> None:
        from unittest import mock
        import coolscan.transport as transport_mod
        from coolscan.libusb_transport import LibUsbScanTransport, LibUsbTransportError
        from coolscan.transport import ScannerTransport
        from coolscan.usb_transport import UsbDeviceSummary

        class _FakeEndpoint:
            def __init__(self, reads: list[bytes]) -> None:
                self.bEndpointAddress = 0x81
                self.wMaxPacketSize = 512
                self.writes: list[bytes] = []
                self._reads = list(reads)

            def write(self, payload: bytes, timeout: int = 0) -> int:
                self.writes.append(bytes(payload))
                return len(payload)

            def read(self, size: int, timeout: int = 0) -> bytes:
                if not self._reads:
                    return b""
                return self._reads.pop(0)[:size]

        class _FakeDev:
            def clear_halt(self, _addr: int) -> None:
                pass

        ok_sense = bytes(18)

        # 1) DIR_IN with busy retry (0x00 -> 0x03 -> payload -> 0x06 sense)
        ep_in = _FakeEndpoint([b"\x00", b"\x03", b"HELLO", ok_sense])
        ep_out = _FakeEndpoint([])
        tr = LibUsbScanTransport()
        tr._dev = _FakeDev()
        tr._ep_in = ep_in
        tr._ep_out = ep_out
        tr.summary = UsbDeviceSummary(
            device_path="libusb://001:005",
            bus_type="usb",
            model_name="Super Coolscan 5000 ED (LS-5000)",
            product_code="LS-5000",
            vendor_id=0x04B0,
            product_id=0x4002,
            max_packet_size=512,
        )
        data, sense = tr.execute_cdb(b"\x12\x00\x00\x00\x05\x00", direction=ScannerTransport.DIR_IN, alloc_len=5)
        self.assertEqual(data, b"HELLO")
        self.assertEqual(sense.sense_key, 0)
        self.assertEqual(ep_out.writes, [b"\x12\x00\x00\x00\x05\x00", b"\xd0", b"\xd0", b"\x06"])

        # 2) DIR_OUT (0x02 -> payload -> 0x06 sense)
        tr._ep_in = _FakeEndpoint([b"\x02", ok_sense])
        tr._ep_out = _FakeEndpoint([])
        data_out_res, sense_out = tr.execute_cdb(
            b"\x24\x00\x00\x00\x00\x00\x00\x00\x04\x00",
            direction=ScannerTransport.DIR_OUT,
            data_out=b"\x01\x02\x03\x04",
        )
        self.assertEqual(data_out_res, b"")
        self.assertEqual(sense_out.sense_key, 0)
        self.assertEqual(tr._ep_out.writes[2], b"\x01\x02\x03\x04")

        # 3) DIR_NONE (0x01 -> 0x06 sense)
        tr._ep_in = _FakeEndpoint([b"\x01", ok_sense])
        tr._ep_out = _FakeEndpoint([])
        _, sense_none = tr.execute_cdb(b"\x00\x00\x00\x00\x00\x00", direction=ScannerTransport.DIR_NONE)
        self.assertEqual(sense_none.sense_key, 0)

        # 4) Cooperative cancel_io raises aborted LibUsbTransportError
        tr.cancel_io()
        with self.assertRaises(LibUsbTransportError) as ctx:
            tr._check_cancelled()
        self.assertTrue(ctx.exception.is_aborted)

        # 5) Platform routing in coolscan.transport
        fake_summary = tr.summary
        with mock.patch.object(sys, "platform", "darwin"), mock.patch.object(
            LibUsbScanTransport, "discover", return_value=[fake_summary]
        ):
            found = transport_mod.discover_all_scanners()
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0].product_code, "LS-5000")
            created = transport_mod.create_transport(fake_summary)
            self.assertIsInstance(created, LibUsbScanTransport)

    def test_strip_locked_calibration_and_exposure_consistency(self) -> None:
        # 1) Color negative strip-locked calibration: dark vs bright frames + identical reference patch
        base_true = np.array([0.86, 0.62, 0.42], dtype=np.float32)
        h_f, w_f = 96, 96
        yy, xx = np.mgrid[0:h_f, 0:w_f].astype(np.float32)
        grad = 0.5 + 0.5 * np.sin(yy * 0.11) * np.cos(xx * 0.13)

        # Thin negative frame (lower optical density -> darker positive scene)
        d_thin = np.stack([0.18 + 0.30 * grad, 0.16 + 0.28 * grad, 0.15 + 0.26 * grad], axis=-1)
        # Dense negative frame (higher optical density -> brighter positive scene)
        d_dense = np.stack([0.75 + 0.45 * grad, 0.72 + 0.42 * grad, 0.70 + 0.40 * grad], axis=-1)

        # Embed an identical mid-density reference patch into both frames
        ref_d = np.array([0.55, 0.50, 0.46], dtype=np.float32)
        d_thin[36:60, 36:60, :] = ref_d
        d_dense[36:60, 36:60, :] = ref_d

        def _d_to_u16(d_arr: np.ndarray) -> np.ndarray:
            trans = base_true[None, None, :] * np.power(10.0, -d_arr)
            return np.clip(np.round(trans * 65535.0), 1, 65535).astype(np.uint16)

        frame_thin_u16 = _d_to_u16(d_thin)
        frame_dense_u16 = _d_to_u16(d_dense)
        border_u16 = _d_to_u16(np.zeros((h_f, 24, 3), dtype=np.float32))
        strip_u16 = np.concatenate([border_u16, frame_thin_u16, border_u16, frame_dense_u16, border_u16], axis=1)

        cal = extract_strip_calibration(strip_u16, film_type="color_negative")
        self.assertEqual(cal["film_type"], "color_negative")
        for key in ("base_rgb_norm", "d_low", "d_high", "gamma_blend"):
            self.assertIn(key, cal)
            self.assertEqual(len(cal[key]), 3)
        self.assertTrue(np.allclose(cal["base_rgb_norm"], base_true, atol=0.02))

        p_unlock = RenderParams(film_type="color_negative", ir_dust_removal=False, sharpness=0.0)
        p_lock = RenderParams(film_type="color_negative", ir_dust_removal=False, sharpness=0.0, locked_calibration=cal)

        pos_thin_u = _develop_to_pos_f32(frame_thin_u16, p_unlock)
        pos_dense_u = _develop_to_pos_f32(frame_dense_u16, p_unlock)
        pos_thin_l = _develop_to_pos_f32(frame_thin_u16, p_lock)
        pos_dense_l = _develop_to_pos_f32(frame_dense_u16, p_lock)
        assert pos_thin_u is not None and pos_dense_u is not None
        assert pos_thin_l is not None and pos_dense_l is not None

        # Without lock, per-frame auto-exposure makes identical reference patches diverge strongly
        self.assertGreater(
            float(np.abs(pos_thin_u[36:60, 36:60].mean() - pos_dense_u[36:60, 36:60].mean())),
            0.10,
        )
        # With lock, identical reference patches match tightly and relative brightness is preserved
        self.assertLess(float(np.max(np.abs(pos_thin_l[36:60, 36:60] - pos_dense_l[36:60, 36:60]))), 1e-4)
        self.assertGreater(float(pos_dense_l.mean()) - float(pos_thin_l.mean()), 0.15)

        # Film-type mismatch in locked_calibration must be safely ignored (falls back to unlocked)
        p_mismatch = RenderParams(
            film_type="color_negative",
            ir_dust_removal=False,
            sharpness=0.0,
            locked_calibration={"film_type": "slide_positive", "pos_lo": 0.1, "pos_hi": 0.9},
        )
        pos_mismatch = _develop_to_pos_f32(frame_thin_u16, p_mismatch)
        assert pos_mismatch is not None
        self.assertTrue(np.allclose(pos_mismatch, pos_thin_u, atol=1e-5))

        # 2) IR-repaired density_f32 path with locked_calibration and shifted per-frame base_rgb_norm
        frame_base = np.array([0.54, 0.39, 0.27], dtype=np.float32)  # deliberately differs from lock base_true
        density_clean = (
            -np.log10(
                np.clip(
                    (frame_dense_u16.astype(np.float32) / np.float32(65535.0)) / frame_base[None, None, :],
                    1e-4,
                    1.0,
                )
            )
        ).astype(np.float32)
        raw_with_dust = frame_dense_u16.copy()
        raw_with_dust[10:13, 10:13, :] = 120  # opaque dark dust in raw negative
        defect_mask = np.zeros((h_f, w_f), dtype=np.uint8)
        defect_mask[10:13, 10:13] = 255

        pos_ir_direct = _develop_to_pos_f32(
            raw_with_dust,
            p_lock,
            density_f32=density_clean,
            base_rgb_norm=frame_base,
            defect_mask=defect_mask,
        )
        pos_ir_density_only = _develop_to_pos_f32(
            None,
            p_lock,
            density_f32=density_clean,
            base_rgb_norm=frame_base,
            defect_mask=None,
        )
        pos_unrepaired = _develop_to_pos_f32(raw_with_dust, p_lock)
        assert pos_ir_direct is not None and pos_ir_density_only is not None and pos_unrepaired is not None
        # Log-offset compensation (delta = log10(lock_base / frame_base)) matches clean direct locked output
        self.assertLess(float(np.max(np.abs(pos_ir_direct - pos_dense_l))), 2e-3)
        self.assertLess(float(np.max(np.abs(pos_ir_density_only - pos_dense_l))), 2e-3)
        # Unrepaired dust pixel deviates strongly, confirming defect_mask repair actually took effect
        self.assertGreater(float(np.mean(np.abs(pos_unrepaired[10:13, 10:13] - pos_dense_l[10:13, 10:13]))), 0.15)

        # 3) Slide positive strip-locked calibration
        slide_dark = np.clip((0.08 + 0.22 * grad)[..., None] * np.array([1.0, 0.95, 0.90]), 0.01, 0.99)
        slide_bright = np.clip((0.55 + 0.35 * grad)[..., None] * np.array([1.0, 0.95, 0.90]), 0.01, 0.99)
        ref_s = np.array([0.42, 0.38, 0.34], dtype=np.float32)
        slide_dark[36:60, 36:60, :] = ref_s
        slide_bright[36:60, 36:60, :] = ref_s
        slide_dark_u16 = np.round(slide_dark * 65535.0).astype(np.uint16)
        slide_bright_u16 = np.round(slide_bright * 65535.0).astype(np.uint16)
        slide_strip_u16 = np.concatenate([slide_dark_u16, slide_bright_u16], axis=1)

        slide_cal = extract_strip_calibration(slide_strip_u16, film_type="slide_positive")
        self.assertEqual(slide_cal["film_type"], "slide_positive")
        self.assertIn("pos_lo", slide_cal)
        self.assertIn("pos_hi", slide_cal)
        self.assertLess(slide_cal["pos_lo"], slide_cal["pos_hi"])

        ps_lock = RenderParams(
            film_type="slide_positive", ir_dust_removal=False, sharpness=0.0, locked_calibration=slide_cal
        )
        ps_dark = _develop_to_pos_f32(slide_dark_u16, ps_lock)
        ps_bright = _develop_to_pos_f32(slide_bright_u16, ps_lock)
        assert ps_dark is not None and ps_bright is not None
        self.assertLess(float(np.max(np.abs(ps_dark[36:60, 36:60] - ps_bright[36:60, 36:60]))), 1e-4)
        self.assertGreater(float(ps_bright.mean()) - float(ps_dark.mean()), 0.15)

        # 4) CoolscanScanner._strip_overview_exposures consistency across LS-50, LS-4000, LS-5000 when skip_ae=True
        class _OverviewExposureMock(_MockCoolscanTransport):
            def execute_cdb(
                self,
                cdb: bytes,
                direction: int = ScannerTransport.DIR_NONE,
                data_out: bytes = b"",
                alloc_len: int = 0,
                chunk_size: int = 65536,
            ) -> tuple[bytes, SenseInfo]:
                if cdb[0] == 0x28 and self._active_windows.get(1, {}).get("scan_kind") == 0x02:
                    self.cdbs.append((cdb[0], cdb, data_out))
                    if self._is_ls50:
                        n_lines = max(1, alloc_len // 1024)
                        raw = np.full((n_lines, 1024), 64, dtype=np.uint8).tobytes()
                        return raw[:alloc_len], _ok_sense()
                    n_lines = max(1, alloc_len // (96 * 6))
                    raw = np.full((n_lines, 3, 96), 12000, dtype=">u2").tobytes()
                    return raw[:alloc_len].ljust(alloc_len, b"\x00"), _ok_sense()
                return super().execute_cdb(
                    cdb, direction=direction, data_out=data_out, alloc_len=alloc_len, chunk_size=chunk_size
                )

        ov_exp = {1: 81000, 2: 115000, 3: 132000}
        for product in ("LS-50 ED", "LS-4000 ED", "LS-5000 ED"):
            tm = _OverviewExposureMock(product=product)
            sc = CoolscanScanner(transport=tm)
            sc._cached_exposures = dict(ov_exp)
            sc.scan_strip_overview(prepend_lead=False)
            self.assertEqual(sc._strip_overview_exposures, ov_exp)

            # A subsequent AE scan updates _cached_exposures but must NOT clobber _strip_overview_exposures
            sc.scan_window(0.0, 2.5, 25.06, 20.0, dpi=400, include_ir=False, skip_ae=False)
            self.assertEqual(sc._cached_exposures, tm.ae_exposures)
            self.assertEqual(sc._strip_overview_exposures, ov_exp)

            # Both single-tile and multi-tile skip_ae=True scans must lock to _strip_overview_exposures
            for h_mm in (20.0, 65.0):
                tm.set_window_calls.clear()
                sc.scan_window(0.0, 2.5, 25.06, h_mm, dpi=400, include_ir=False, skip_ae=True)
                scan_calls = [c for c in tm.set_window_calls if c["scan_kind"] == 0x01 and c["wid"] in (1, 2, 3)]
                self.assertGreaterEqual(len(scan_calls), 3)
                for c in scan_calls:
                    self.assertEqual(c["exp"], ov_exp[c["wid"]])

    def test_strip_trailing_empty_trim_film_end_and_auto_align(self) -> None:
        # 1) _trim_strip_trailing_empty: dark & white margins, uint8 & uint16, IR, y_mm=0 and px/mm invariants
        orig_h_mm = 232.0
        n_y, n_x = 928, 96  # exact 4.0 px/mm
        px_per_mm = n_y / orig_h_mm
        film_rows = int(round(150.0 * px_per_mm))  # 600 rows of film, 328 rows (82 mm) trailing empty
        rng = np.random.default_rng(1234)
        film_tex = rng.integers(50, 175, size=(film_rows, n_x, 3), dtype=np.uint8)

        for bg_val in (0, 255):
            rgb = np.full((n_y, n_x, 3), bg_val, dtype=np.uint8)
            rgb[:film_rows] = film_tex
            ir = np.full((n_y, n_x), 30000, dtype=np.uint16)
            res = ScanResult(
                rgb=rgb,
                ir=ir,
                dpi=97,
                bit_depth=8,
                width_px=n_x,
                height_px=n_y,
                x_mm=0.0,
                y_mm=0.0,
                w_mm=25.06,
                h_mm=orig_h_mm,
            )
            trimmed, trimmed_mm = CoolscanMainWindow._trim_strip_trailing_empty(res, pad_mm=4.0)
            self.assertGreater(trimmed_mm, 70.0)
            self.assertAlmostEqual(trimmed.y_mm, 0.0, places=6)
            self.assertEqual(trimmed.height_px, trimmed.rgb.shape[0])
            self.assertIsNotNone(trimmed.ir)
            assert trimmed.ir is not None
            self.assertEqual(trimmed.ir.shape[0], trimmed.height_px)
            self.assertTrue(np.array_equal(trimmed.rgb[:film_rows], rgb[:film_rows]))
            # px/mm scale invariant must remain unchanged
            self.assertAlmostEqual(trimmed.height_px / trimmed.h_mm, px_per_mm, places=3)
            self.assertAlmostEqual(trimmed.h_mm, 154.0, delta=0.5)

        # uint16 variant
        rgb16 = np.zeros((n_y, n_x, 3), dtype=np.uint16)
        rgb16[:film_rows] = film_tex.astype(np.uint16) << 8
        res16 = ScanResult(
            rgb=rgb16, ir=None, dpi=97, bit_depth=16, width_px=n_x, height_px=n_y,
            x_mm=0.0, y_mm=0.0, w_mm=25.06, h_mm=orig_h_mm,
        )
        t16, t16_mm = CoolscanMainWindow._trim_strip_trailing_empty(res16, pad_mm=4.0)
        self.assertGreater(t16_mm, 70.0)
        self.assertAlmostEqual(t16.height_px / t16.h_mm, px_per_mm, places=3)

        # Short trailing empty (< 3.0 mm) or all-empty strip must NOT be trimmed; >= 3.0 mm trims to pad_mm=1.5
        short_rgb = np.full((n_y, n_x, 3), 0, dtype=np.uint8)
        short_rgb[: n_y - int(round(2.0 * px_per_mm))] = 110
        res_short = ScanResult(
            rgb=short_rgb, ir=None, dpi=97, bit_depth=8, width_px=n_x, height_px=n_y,
            x_mm=0.0, y_mm=0.0, w_mm=25.06, h_mm=orig_h_mm,
        )
        unchanged, trim0 = CoolscanMainWindow._trim_strip_trailing_empty(res_short)
        self.assertEqual(trim0, 0.0)
        self.assertEqual(unchanged.height_px, n_y)

        # 6-cut full strip ending at ~227.5 mm (4.5 mm trailing empty >= 3.0 mm) trims to ~229.0 mm (pad_mm=1.5)
        full6_rgb = np.zeros((n_y, n_x, 3), dtype=np.uint8)
        full6_rows = int(round(227.5 * px_per_mm))
        full6_rgb[:full6_rows] = 110
        res_full6 = ScanResult(
            rgb=full6_rgb, ir=None, dpi=97, bit_depth=8, width_px=n_x, height_px=n_y,
            x_mm=0.0, y_mm=0.0, w_mm=25.06, h_mm=orig_h_mm,
        )
        trimmed6, trim6_mm = CoolscanMainWindow._trim_strip_trailing_empty(res_full6)
        self.assertGreater(trim6_mm, 2.0)
        self.assertAlmostEqual(trimmed6.y_mm, 0.0, places=6)
        self.assertAlmostEqual(trimmed6.h_mm, 229.0, delta=0.6)
        self.assertAlmostEqual(trimmed6.height_px / trimmed6.h_mm, px_per_mm, places=3)

        all_empty = ScanResult(
            rgb=np.zeros((n_y, n_x, 3), dtype=np.uint8), ir=None, dpi=97, bit_depth=8,
            width_px=n_x, height_px=n_y, x_mm=0.0, y_mm=0.0, w_mm=25.06, h_mm=orig_h_mm,
        )
        _, trim_empty = CoolscanMainWindow._trim_strip_trailing_empty(all_empty)
        self.assertEqual(trim_empty, 0.0)

        # 2) _detect_strip_film_end_mm & dark-border frame auto-alignment on a synthetic 6-frame strip
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "align_settings.ini")
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                # 2a) Film end detection on an untrimmed strip ending at 154 mm
                end_rows = int(round(154.0 * px_per_mm))
                partial_rgb = np.zeros((n_y, n_x, 3), dtype=np.uint8)
                partial_rgb[:end_rows] = rng.integers(60, 160, size=(end_rows, n_x, 3), dtype=np.uint8)
                partial_res = ScanResult(
                    rgb=partial_rgb, ir=None, dpi=97, bit_depth=8, width_px=n_x, height_px=n_y,
                    x_mm=0.0, y_mm=0.0, w_mm=25.06, h_mm=orig_h_mm,
                )
                win._raw_strip_result = partial_res
                win._strip_len_mm = orig_h_mm
                detected_end = win._detect_strip_film_end_mm()
                self.assertAlmostEqual(detected_end, 155.0, delta=1.5)

                # _on_strip_ready trims trailing empty while keeping y_mm=0, px/mm, and locked calibration
                win._on_strip_ready(partial_res)
                assert win._raw_strip_result is not None
                self.assertAlmostEqual(win._raw_strip_result.y_mm, 0.0, places=6)
                self.assertAlmostEqual(win._strip_len_mm, 155.5, delta=1.5)
                self.assertAlmostEqual(
                    win._raw_strip_result.height_px / win._raw_strip_result.h_mm, px_per_mm, places=3
                )
                self.assertIsNotNone(win._strip_locked_cal)

                # 6-cut full strip (ending at ~227.5 mm) trims to ~229.0 mm and _apply_preset places all 6 full 37.84mm cuts
                win._on_strip_ready(res_full6)
                self.assertAlmostEqual(win._strip_len_mm, 229.0, delta=0.6)
                win._apply_preset(6, reset_offset=False)
                self.assertEqual(len(win._strip_canvas.frames), 6)
                for fr in win._strip_canvas.frames:
                    self.assertAlmostEqual(fr.length_mm, CoolscanScanner.MAX_SINGLE_PASS_MM, places=2)
                self.assertLessEqual(
                    win._strip_canvas.frames[-1].y_mm + win._strip_canvas.frames[-1].length_mm,
                    win._strip_len_mm + 1e-6,
                )

                # 2b) Synthetic 6-frame color negative strip with realistic 1.6mm clear film base gaps (dark borders in positive)
                true_start = 3.6
                true_pitch = 37.6
                gap_half = 0.8
                clear_base = np.array([225, 175, 130], dtype=np.uint8)  # unexposed negative -> black border in positive
                strip6 = np.tile(clear_base[None, None, :], (n_y, n_x, 1))
                for i in range(6):
                    fy0_px = int(round((true_start + i * true_pitch + gap_half) * px_per_mm))
                    fy1_px = int(round((true_start + (i + 1) * true_pitch - gap_half) * px_per_mm))
                    fy0_px = max(0, min(n_y, fy0_px))
                    fy1_px = max(fy0_px + 1, min(n_y, fy1_px))
                    yy_f = np.linspace(0.0, 1.0, fy1_px - fy0_px, dtype=np.float32)[:, None]
                    xx_f = np.linspace(0.0, 1.0, n_x, dtype=np.float32)[None, :]
                    scene = 0.5 + 0.25 * np.sin((yy_f + i * 0.2) * 6.0) * np.cos(xx_f * 4.0)
                    # Exposed negative interior has lower raw transmission -> bright positive content
                    strip6[fy0_px:fy1_px, :, 0] = np.clip(65 + scene * 45, 35, 135).astype(np.uint8)
                    strip6[fy0_px:fy1_px, :, 1] = np.clip(50 + scene * 35, 25, 110).astype(np.uint8)
                    strip6[fy0_px:fy1_px, :, 2] = np.clip(38 + scene * 28, 18, 90).astype(np.uint8)

                res6 = ScanResult(
                    rgb=strip6, ir=None, dpi=97, bit_depth=8, width_px=n_x, height_px=n_y,
                    x_mm=0.0, y_mm=0.0, w_mm=25.06, h_mm=orig_h_mm,
                )
                win._on_strip_ready(res6)
                win._apply_preset(6, reset_offset=True)
                # Deliberately misalign offset and pitch before invoking auto-align
                win._spin_offset.setValue(0.4)
                win._spin_pitch.setValue(38.4)
                win._on_relayout_clicked(count_override=6)

                win._on_auto_align_frames_clicked()
                self.assertAlmostEqual(win._spin_offset.value(), true_start, delta=0.5)
                self.assertAlmostEqual(win._spin_pitch.value(), true_pitch, delta=0.3)
                self.assertEqual(len(win._strip_canvas.frames), 6)
                for i, box in enumerate(win._strip_canvas.frames):
                    self.assertAlmostEqual(box.y_mm, true_start + i * true_pitch, delta=0.8)
            finally:
                win._export_worker.stop()
                win._export_worker.wait(5000)
                win._preview_worker.stop()
                win._preview_worker.wait(5000)
                win.close()

    def test_noritsu_per_cut_cmyd_rotation_and_rendering(self) -> None:
        # 1) Processing-level CMY·D sign convention & 90/180/270 rotation geometry
        h, w = 24, 36
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        base_grad = 0.30 + 0.35 * (yy / float(h)) + 0.15 * (xx / float(w))
        neg_u16 = np.clip(
            np.stack([0.85 * np.power(10.0, -base_grad), 0.62 * np.power(10.0, -base_grad), 0.42 * np.power(10.0, -base_grad)], axis=-1)
            * 65535.0,
            100,
            65535,
        ).astype(np.uint16)
        slide_u16 = np.clip(
            np.stack([base_grad, base_grad * 0.95, base_grad * 0.90], axis=-1) * 65535.0,
            100,
            65535,
        ).astype(np.uint16)

        for ft, raw in (("color_negative", neg_u16), ("slide_positive", slide_u16)):
            # color_negative applies an internal 0.92 damping factor (eff_sat = saturation * 0.92);
            # choose sat_neutral so eff_sat == 1.0 to verify exact channel independence of CMY gains.
            sat_neutral = 1.0 / 0.92 if ft == "color_negative" else 1.0
            p0 = RenderParams(film_type=ft, ir_dust_removal=False, sharpness=0.0, saturation=sat_neutral)
            ref = _develop_to_pos_f32(raw, p0)
            assert ref is not None
            mid = ref[4:-4, 4:-4]

            p_c_pos = RenderParams(film_type=ft, ir_dust_removal=False, sharpness=0.0, saturation=sat_neutral, cmy_c=6)
            p_c_neg = RenderParams(film_type=ft, ir_dust_removal=False, sharpness=0.0, saturation=sat_neutral, cmy_c=-6)
            r_c_pos = _develop_to_pos_f32(raw, p_c_pos)
            r_c_neg = _develop_to_pos_f32(raw, p_c_neg)
            assert r_c_pos is not None and r_c_neg is not None
            # +C lowers Red, -C raises Red; G/B unchanged when eff_sat=1.0
            self.assertLess(float(r_c_pos[4:-4, 4:-4, 0].mean()), float(mid[..., 0].mean()) - 0.03)
            self.assertGreater(float(r_c_neg[4:-4, 4:-4, 0].mean()), float(mid[..., 0].mean()) + 0.03)
            self.assertTrue(np.allclose(r_c_pos[4:-4, 4:-4, 1:], mid[..., 1:], atol=1e-4))

            p_m_pos = RenderParams(film_type=ft, ir_dust_removal=False, sharpness=0.0, saturation=sat_neutral, cmy_m=6)
            r_m_pos = _develop_to_pos_f32(raw, p_m_pos)
            assert r_m_pos is not None
            self.assertLess(float(r_m_pos[4:-4, 4:-4, 1].mean()), float(mid[..., 1].mean()) - 0.03)
            self.assertTrue(np.allclose(r_m_pos[4:-4, 4:-4, [0, 2]], mid[..., [0, 2]], atol=1e-4))

            p_y_pos = RenderParams(film_type=ft, ir_dust_removal=False, sharpness=0.0, saturation=sat_neutral, cmy_y=6)
            r_y_pos = _develop_to_pos_f32(raw, p_y_pos)
            assert r_y_pos is not None
            self.assertLess(float(r_y_pos[4:-4, 4:-4, 2].mean()), float(mid[..., 2].mean()) - 0.03)
            self.assertTrue(np.allclose(r_y_pos[4:-4, 4:-4, :2], mid[..., :2], atol=1e-4))

            p_d_pos = RenderParams(film_type=ft, ir_dust_removal=False, sharpness=0.0, saturation=sat_neutral, cmy_d=6)
            p_d_neg = RenderParams(film_type=ft, ir_dust_removal=False, sharpness=0.0, saturation=sat_neutral, cmy_d=-6)
            r_d_pos = _develop_to_pos_f32(raw, p_d_pos)
            r_d_neg = _develop_to_pos_f32(raw, p_d_neg)
            assert r_d_pos is not None and r_d_neg is not None
            # +D darker, -D brighter across all channels
            self.assertLess(float(r_d_pos[4:-4, 4:-4].mean()), float(mid.mean()) - 0.05)
            self.assertGreater(float(r_d_neg[4:-4, 4:-4].mean()), float(mid.mean()) + 0.05)

        # Rotation geometry: bright top-left marker moves CW around corners
        rot_src = np.full((20, 30, 3), 18000, dtype=np.uint16)
        rot_src[0:2, 0:2, :] = 62000  # bright marker in slide_positive at top-left
        r0 = _develop_to_pos_f32(rot_src, RenderParams(film_type="slide_positive", ir_dust_removal=False, sharpness=0.0, rotation_deg=0))
        r90 = _develop_to_pos_f32(rot_src, RenderParams(film_type="slide_positive", ir_dust_removal=False, sharpness=0.0, rotation_deg=90))
        r180 = _develop_to_pos_f32(rot_src, RenderParams(film_type="slide_positive", ir_dust_removal=False, sharpness=0.0, rotation_deg=180))
        r270 = _develop_to_pos_f32(rot_src, RenderParams(film_type="slide_positive", ir_dust_removal=False, sharpness=0.0, rotation_deg=270))
        assert r0 is not None and r90 is not None and r180 is not None and r270 is not None
        self.assertEqual(r0.shape, (20, 30, 3))
        self.assertEqual(r90.shape, (30, 20, 3))
        self.assertEqual(r180.shape, (20, 30, 3))
        self.assertEqual(r270.shape, (30, 20, 3))
        self.assertGreater(float(r90[0, -1, 0]), float(r90[-1, 0, 0]) + 0.3)
        self.assertGreater(float(r180[-1, -1, 0]), float(r180[0, 0, 0]) + 0.3)
        self.assertGreater(float(r270[-1, 0, 0]), float(r270[0, -1, 0]) + 0.3)

        # 2) Headless GUI per-cut Noritsu CMY·D, rotation, keyboard shortcuts, strip overlay & lock injection
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "noritsu_settings.ini")
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                rng = np.random.default_rng(77)
                strip_rgb = rng.integers(60, 180, size=(464, 48, 3), dtype=np.uint8)
                res = ScanResult(
                    rgb=strip_rgb, ir=None, dpi=97, bit_depth=8, width_px=48, height_px=464,
                    x_mm=0.0, y_mm=0.0, w_mm=25.06, h_mm=232.0,
                )
                win._on_strip_ready(res)
                win._apply_preset(6, reset_offset=True)
                self.assertGreaterEqual(len(win._strip_canvas.frames), 2)

                def _pixmap_to_rgb(pm) -> np.ndarray:
                    img = pm.toImage().convertToFormat(4)  # QImage.Format_RGB32
                    ptr = img.bits()
                    ptr.setsize(img.byteCount())
                    arr = np.frombuffer(ptr, dtype=np.uint8).reshape(img.height(), img.width(), 4)
                    return arr[:, :, [2, 1, 0]].copy()

                base_img = _pixmap_to_rgb(win._strip_canvas._pixmap)

                # Adjust Frame 1 only (CMY·D + 90° CW)
                win._strip_canvas.select_frame(0)
                win._adjust_strip_frame_cmyd("c", 4)
                win._adjust_strip_frame_cmyd("m", -3)
                win._adjust_strip_frame_cmyd("d", -5)
                win._rotate_strip_frame(90)

                p1 = win._frame_params[1]
                self.assertEqual((p1.cmy_c, p1.cmy_m, p1.cmy_y, p1.cmy_d, p1.rotation_deg), (4, -3, 0, -5, 90))
                self.assertNotIn(2, win._frame_params)
                self.assertEqual(win._strip_cmy_readouts["c"].text(), "C +4")
                self.assertEqual(win._strip_cmy_readouts["m"].text(), "M -3")
                self.assertEqual(win._strip_cmy_readouts["d"].text(), "D -5")
                self.assertEqual(win._lbl_strip_rot.text(), "90°")
                self.assertEqual(win._strip_canvas._frame_annotations[1], (90, "C+4 M-3 D-5", False))
                self.assertEqual(win._strip_canvas._frame_annotations[2], (0, "", False))

                # Strip overlay rendering updates F1 pixel region without altering F2 pixel region
                graded_img = _pixmap_to_rgb(win._strip_canvas._pixmap)
                f1, f2 = win._strip_canvas.frames[0], win._strip_canvas.frames[1]
                w_px = graded_img.shape[1]
                f1_c0, f1_c1 = int(round(f1.y_mm / 232.0 * w_px)) + 2, int(round(f1.end_mm() / 232.0 * w_px)) - 2
                f2_c0, f2_c1 = int(round(f2.y_mm / 232.0 * w_px)) + 2, int(round(f2.end_mm() / 232.0 * w_px)) - 2
                self.assertGreater(float(np.abs(graded_img[:, f1_c0:f1_c1].astype(np.float32) - base_img[:, f1_c0:f1_c1].astype(np.float32)).mean()), 2.0)
                self.assertTrue(np.array_equal(graded_img[:, f2_c0:f2_c1], base_img[:, f2_c0:f2_c1]))

                # Keyboard shortcuts on Tab 0: 4 (+1C), Shift+4 (+5C), 3 (+1D), 2 (reset CMY·D, keep rotation)
                win._tabs.setCurrentIndex(0)
                win.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_4, Qt.NoModifier))
                self.assertEqual(win._frame_params[1].cmy_c, 5)
                win.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_4, Qt.ShiftModifier))
                self.assertEqual(win._frame_params[1].cmy_c, 10)
                win.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_3, Qt.NoModifier))
                self.assertEqual(win._frame_params[1].cmy_d, -4)
                # Clamping at ±50
                win._adjust_strip_frame_cmyd("c", 100)
                self.assertEqual(win._frame_params[1].cmy_c, 50)
                # Key 2 resets CMY·D to 0 while keeping rotation_deg=90
                win.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_2, Qt.NoModifier))
                p1_reset = win._frame_params[1]
                self.assertEqual((p1_reset.cmy_c, p1_reset.cmy_m, p1_reset.cmy_y, p1_reset.cmy_d), (0, 0, 0, 0))
                self.assertEqual(p1_reset.rotation_deg, 90)

                # Strip color lock toggle injects/clears locked_calibration while preserving per-cut grading
                win._adjust_strip_frame_cmyd("y", -2)
                win._chk_lock_strip_color.setChecked(True)
                eff_on = win._effective_frame_params(win._frame_params[1])
                self.assertIsNotNone(eff_on.locked_calibration)
                self.assertEqual(eff_on.cmy_y, -2)
                self.assertEqual(eff_on.rotation_deg, 90)
                win._chk_lock_strip_color.setChecked(False)
                eff_off = win._effective_frame_params(eff_on)
                self.assertIsNone(eff_off.locked_calibration)
                self.assertEqual(eff_off.cmy_y, -2)
            finally:
                win._export_worker.stop()
                win._export_worker.wait(5000)
                win._preview_worker.stop()
                win._preview_worker.wait(5000)
                win.close()

    def test_frozen_libusb_shifted_shortcuts_slide_align_and_single_overlay(self) -> None:
        from unittest import mock
        from coolscan import libusb_transport as lt

        # 1) Frozen macOS .app libusb-1.0.dylib discovery (_MEIPASS & Frameworks fallback)
        with mock.patch.object(sys, "frozen", False, create=True):
            self.assertEqual(lt._frozen_libusb_candidate_paths(), [])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            meipass_dir = tmp_path / "meipass"
            meipass_dir.mkdir()
            meipass_dylib = meipass_dir / "libusb-1.0.dylib"
            meipass_dylib.write_bytes(b"")

            app_contents = tmp_path / "App.app" / "Contents"
            macos_dir = app_contents / "MacOS"
            fw_dir = app_contents / "Frameworks"
            macos_dir.mkdir(parents=True)
            fw_dir.mkdir(parents=True)
            fake_exe = macos_dir / "ScanStudio"
            fake_exe.write_bytes(b"")
            fw_dylib = fw_dir / "libusb-1.0.dylib"
            fw_dylib.write_bytes(b"")

            calls: list[Optional[str]] = []

            class _FakeBackendMod:
                def get_backend(self, find_library=None):
                    resolved = find_library("usb-1.0") if find_library is not None else None
                    calls.append(resolved)
                    return ("backend", resolved) if resolved else None

            # 1a) _MEIPASS dylib takes priority over default/system search when frozen
            with (
                mock.patch.object(sys, "frozen", True, create=True),
                mock.patch.object(sys, "_MEIPASS", str(meipass_dir), create=True),
                mock.patch.object(sys, "executable", str(fake_exe)),
            ):
                backend = lt._get_libusb_backend(_FakeBackendMod())
                self.assertEqual(backend, ("backend", str(meipass_dylib)))
                self.assertEqual(calls, [str(meipass_dylib)])

            # 1b) Falls back to Contents/Frameworks/libusb-1.0.dylib when _MEIPASS has none
            meipass_dylib.unlink()
            calls.clear()
            with (
                mock.patch.object(sys, "frozen", True, create=True),
                mock.patch.object(sys, "_MEIPASS", str(meipass_dir), create=True),
                mock.patch.object(sys, "executable", str(fake_exe)),
            ):
                backend_fw = lt._get_libusb_backend(_FakeBackendMod())
                self.assertEqual(backend_fw, ("backend", str(fw_dylib)))
                self.assertEqual(calls, [str(fw_dylib)])

        # 2, 3, 4) Headless GUI checks: Shift+1..9 symbols, slide_positive Dmax auto-align, single overlay call
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "fixes_settings.ini")
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                # 2) slide_positive inter-frame opaque Dmax dark borders in _on_auto_align_frames_clicked
                orig_h_mm = 232.0
                n_y, n_x = 928, 96  # 4.0 px/mm
                px_per_mm = n_y / orig_h_mm
                true_start = 4.0
                true_pitch = 37.8
                gap_half = 0.8
                # Dmax opaque dark borders (raw_mean < 0.03, raw_std < 0.02)
                slide_strip = np.full((n_y, n_x, 3), 2, dtype=np.uint8)
                for i in range(6):
                    fy0_px = max(0, min(n_y, int(round((true_start + i * true_pitch + gap_half) * px_per_mm))))
                    fy1_px = max(fy0_px + 1, min(n_y, int(round((true_start + (i + 1) * true_pitch - gap_half) * px_per_mm))))
                    yy_f = np.linspace(0.0, 1.0, fy1_px - fy0_px, dtype=np.float32)[:, None]
                    xx_f = np.linspace(0.0, 1.0, n_x, dtype=np.float32)[None, :]
                    scene = 0.55 + 0.25 * np.sin((yy_f + i * 0.25) * 5.0) * np.cos(xx_f * 4.0)
                    slide_strip[fy0_px:fy1_px, :, 0] = np.clip(scene * 210, 60, 235).astype(np.uint8)
                    slide_strip[fy0_px:fy1_px, :, 1] = np.clip(scene * 195, 55, 225).astype(np.uint8)
                    slide_strip[fy0_px:fy1_px, :, 2] = np.clip(scene * 180, 50, 215).astype(np.uint8)

                slide_idx = win._combo_film_type.findData("slide_positive")
                self.assertGreaterEqual(slide_idx, 0)
                win._combo_film_type.setCurrentIndex(slide_idx)

                res_slide = ScanResult(
                    rgb=slide_strip, ir=None, dpi=97, bit_depth=8, width_px=n_x, height_px=n_y,
                    x_mm=0.0, y_mm=0.0, w_mm=25.06, h_mm=orig_h_mm,
                )
                win._on_strip_ready(res_slide)
                win._apply_preset(6, reset_offset=True)
                win._spin_offset.setValue(0.6)
                win._spin_pitch.setValue(38.4)
                win._on_relayout_clicked(count_override=6)

                win._on_auto_align_frames_clicked()
                self.assertAlmostEqual(win._spin_offset.value(), true_start, delta=0.5)
                self.assertAlmostEqual(win._spin_pitch.value(), true_pitch, delta=0.3)
                self.assertEqual(len(win._strip_canvas.frames), 6)

                # 3) Shift+1..9 shifted symbol keys on Tab 0 + Keypad '*' guard + Tab 1
                win._tabs.setCurrentIndex(0)
                win._strip_canvas.select_frame(0)
                win._reset_strip_frame_cmyd()

                shifted_cases = [
                    (Qt.Key_Dollar, "c", 5),       # Shift+4 -> +5C
                    (Qt.Key_Ampersand, "c", 0),    # Shift+7 -> -5C
                    (Qt.Key_Percent, "m", 5),      # Shift+5 -> +5M
                    (Qt.Key_Asterisk, "m", 0),     # Shift+8 -> -5M
                    (Qt.Key_AsciiCircum, "y", 5),  # Shift+6 -> +5Y
                    (Qt.Key_ParenLeft, "y", 0),    # Shift+9 -> -5Y
                    (Qt.Key_NumberSign, "d", 5),   # Shift+3 -> +5D
                    (Qt.Key_Exclam, "d", 0),       # Shift+1 -> -5D
                ]
                for qt_key, axis, expected in shifted_cases:
                    win.keyPressEvent(QKeyEvent(QEvent.KeyPress, qt_key, Qt.ShiftModifier))
                    self.assertEqual(getattr(win._frame_params[1], f"cmy_{axis}"), expected)

                # Shift+2 (Key_At) resets CMY·D to 0
                win.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Dollar, Qt.ShiftModifier))
                win.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_NumberSign, Qt.ShiftModifier))
                self.assertEqual((win._frame_params[1].cmy_c, win._frame_params[1].cmy_d), (5, 5))
                win.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_At, Qt.ShiftModifier))
                p_rst = win._frame_params[1]
                self.assertEqual((p_rst.cmy_c, p_rst.cmy_m, p_rst.cmy_y, p_rst.cmy_d), (0, 0, 0, 0))

                # Numpad '*' (KeypadModifier) must NOT trigger Shift+8 (-5M)
                win.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Asterisk, Qt.KeypadModifier))
                win.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Asterisk, Qt.ShiftModifier | Qt.KeypadModifier))
                self.assertEqual(win._frame_params[1].cmy_m, 0)

                # Tab 1 shifted shortcuts also fire 5-step Noritsu adjustments and reset
                win._tabs.setCurrentIndex(1)
                win.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Dollar, Qt.ShiftModifier))
                self.assertEqual(win._cmy_c, 5)
                win.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_At, Qt.ShiftModifier))
                self.assertEqual((win._cmy_c, win._cmy_m, win._cmy_y, win._cmy_d), (0, 0, 0, 0))

                # 4) Single-call _apply_strip_frame_overlays() and clean overlay reset
                win._tabs.setCurrentIndex(0)
                win._strip_canvas.select_frame(0)

                def _pixmap_bytes(pm) -> bytes:
                    img = pm.toImage().convertToFormat(4)
                    ptr = img.bits()
                    ptr.setsize(img.byteCount())
                    return bytes(ptr)

                base_bytes = _pixmap_bytes(win._strip_canvas._pixmap)
                with mock.patch.object(
                    win, "_apply_strip_frame_overlays", wraps=win._apply_strip_frame_overlays
                ) as spy_overlay:
                    win._adjust_strip_frame_cmyd("c", 4)
                    self.assertEqual(spy_overlay.call_count, 1)
                    self.assertTrue(win._strip_overlays_active)
                    self.assertNotEqual(_pixmap_bytes(win._strip_canvas._pixmap), base_bytes)

                    spy_overlay.reset_mock()
                    win._rotate_strip_frame(90)
                    self.assertEqual(spy_overlay.call_count, 0)
                    self.assertEqual(win._strip_canvas._frame_annotations[1][0], 90)

                    spy_overlay.reset_mock()
                    win._reset_strip_frame_cmyd()
                    self.assertEqual(spy_overlay.call_count, 1)
                    self.assertFalse(win._strip_overlays_active)
                    # Resetting the last graded frame cleanly restores the baseline strip pixmap
                    self.assertEqual(_pixmap_bytes(win._strip_canvas._pixmap), base_bytes)
            finally:
                win._export_worker.stop()
                win._export_worker.wait(5000)
                win._preview_worker.stop()
                win._preview_worker.wait(5000)
                win.close()

    def test_ls5000_overview_pitch_xpan_overlap_cal_and_auto_y_migration(self) -> None:
        # 1) Physics-accurate LS-5000 / LS-50 / LS-4000 mock for overview px/mm, 2-tile XPan overlap, and Y-cal (+4.5/+6.0mm)
        class _LS5000PhysicsMock(_MockCoolscanTransport):
            def __init__(self, product: str, overview_start_mm: float = 0.0) -> None:
                super().__init__(product=product, bcd_device=0x0110)
                self._is_ls5000 = "LS-5000" in product
                self._is_usb_ved = self._is_ls50 or self._is_ls5000
                self._overview_start_mm = float(overview_start_mm)

            def _pattern(self, phys_y_mud: np.ndarray, phys_x_mud: np.ndarray) -> np.ndarray:
                ym = phys_y_mud * (25.4 / 4000.0)
                xm = phys_x_mud * (25.4 / 4000.0)
                return (
                    0.46
                    + 0.26 * np.sin(ym * 0.71 + 0.018 * ym * ym) * np.cos(xm * 0.37)
                    + 0.16 * np.cos((ym - 0.7 * xm) * 0.53)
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
                if op == 0x12 and (cdb[1] & 0x01) and cdb[2] == 0xC1 and self._is_ls5000:
                    raw_c1, sr_c1 = super().execute_cdb(
                        cdb, direction=direction, data_out=data_out, alloc_len=alloc_len, chunk_size=chunk_size
                    )
                    buf = bytearray(raw_c1)
                    if len(buf) > 82:
                        buf[82] = 16  # real LS-5000 ED VPD 0xC1 reports 16-bit ADC
                    return bytes(buf), sr_c1
                if op == 0x28:
                    if cdb[2] != 0x00:
                        self.cdbs.append((op, cdb, data_out))
                        return bytes(alloc_len), _ok_sense()
                    w1 = self._active_windows.get(1, {})
                    if w1.get("scan_kind") == 0x02:
                        self.cdbs.append((op, cdb, data_out))
                        start_mud = self._overview_start_mm * 4000.0 / 25.4
                        if self._is_usb_ved:
                            line_bytes = 1024
                            n_lines = max(1, alloc_len // line_bytes)
                            pitch_mud = (
                                CoolscanScanner.LS5000_OVERVIEW_LINE_PITCH_MUD
                                if self._is_ls5000
                                else CoolscanScanner.LS50_OVERVIEW_LINE_PITCH_MUD
                            )
                            ys = (start_mud + (self._read_cursor_y + np.arange(n_lines)) * pitch_mud).astype(np.float32)[:, None]
                            valid_w = 96
                            # Match _decode_ved_overview_data reverse indexing ([:, -3::-1, :])
                            xs = np.linspace(3946.0, 0.0, valid_w, dtype=np.float32)[None, :]
                            full_scale = 52000.0 if self._is_ls5000 else 13000.0
                            max_val = 62000 if self._is_ls5000 else 15500
                            vals = np.clip(self._pattern(ys, xs) * full_scale, 400, max_val).astype(">u2")
                            rgb16 = np.zeros((n_lines, 3, valid_w), dtype=">u2")
                            for c in range(3):
                                rgb16[:, c, :] = vals
                            blocks = np.zeros((n_lines, line_bytes), dtype=np.uint8)
                            blocks[:, 6 : 6 + valid_w * 3 * 2] = np.frombuffer(rgb16.tobytes(), dtype=np.uint8).reshape(
                                n_lines, valid_w * 3 * 2
                            )
                            self._read_cursor_y += n_lines
                            return blocks.tobytes()[:alloc_len], _ok_sense()
                        cont_lw = 96
                        line_bytes = cont_lw * 3 * 2
                        n_lines = max(1, alloc_len // line_bytes)
                        pitch_mud = 42.0
                        ys = (start_mud + (self._read_cursor_y + np.arange(n_lines)) * pitch_mud).astype(np.float32)[:, None]
                        xs = np.linspace(3946.0, 0.0, cont_lw, dtype=np.float32)[None, :]
                        vals = np.clip(self._pattern(ys, xs) * 13000.0, 400, 15500).astype(">u2")
                        block = np.zeros((n_lines, 3, cont_lw), dtype=">u2")
                        for c in range(3):
                            block[:, c, :] = vals
                        self._read_cursor_y += n_lines
                        return block.tobytes()[:alloc_len].ljust(alloc_len, b"\x00"), _ok_sense()

                    # scan_kind == 0x01: exact padded-line layout matching _scan_single_tile
                    pitch = max(1, 4000 // max(100, int(w1.get("x_res", 400))))
                    lw = max(2, int(w1.get("w_mud", 4000)) // pitch)
                    lh = max(2, int(w1.get("h_mud", 4000)) // pitch)
                    y_off = int(w1.get("y_off", 0))
                    bpp = int(w1.get("bpp", 16 if self._is_ls5000 else 14))
                    n_colors = max(1, len(self._last_scan_windows))
                    bytes_per_px = 2 if bpp > 8 else 1
                    line_bytes = n_colors * lw * bytes_per_px
                    padded_line_bytes = ((line_bytes + 511) // 512) * 512 if self._is_usb_ved else line_bytes
                    n_lines = max(1, min(lh - self._read_cursor_y, alloc_len // max(1, padded_line_bytes)))
                    motor_scale = 1.0195 if self._is_usb_ved else 1.0
                    phys_y_off = float(y_off) / motor_scale
                    ys = (phys_y_off + (self._read_cursor_y + np.arange(n_lines)) * pitch).astype(np.float32)[:, None]
                    xs = np.linspace(3946.0, 0.0, lw, dtype=np.float32)[None, :]
                    if bytes_per_px == 2:
                        full_scale = 52000.0 if self._is_ls5000 else 13000.0
                        max_val = 62000 if self._is_ls5000 else 15500
                        vals = np.clip(self._pattern(ys, xs) * full_scale, 400, max_val).astype(">u2")
                        block = np.zeros((n_lines, n_colors, lw), dtype=">u2")
                        for c in range(n_colors):
                            block[:, c, :] = vals
                    else:
                        vals = np.clip(self._pattern(ys, xs) * 220.0, 10, 245).astype(np.uint8)
                        block = np.zeros((n_lines, n_colors, lw), dtype=np.uint8)
                        for c in range(n_colors):
                            block[:, c, :] = vals
                    self._read_cursor_y += n_lines
                    raw_lines = np.frombuffer(block.tobytes(), dtype=np.uint8).reshape(n_lines, line_bytes)
                    if padded_line_bytes > line_bytes:
                        out = np.zeros((n_lines, padded_line_bytes), dtype=np.uint8)
                        out[:, :line_bytes] = raw_lines
                        raw = out.tobytes()
                    else:
                        raw = raw_lines.tobytes()
                    return raw[:alloc_len].ljust(alloc_len, b"\x00"), _ok_sense()
                return super().execute_cdb(
                    cdb, direction=direction, data_out=data_out, alloc_len=alloc_len, chunk_size=chunk_size
                )

        # 1a) Overview px/mm invariance across LS-5000, LS-50, and LS-4000
        expected_pitches = [
            ("LS-5000 ED", CoolscanScanner.LS5000_OVERVIEW_LINE_PITCH_MUD),
            ("LS-50 ED", CoolscanScanner.LS50_OVERVIEW_LINE_PITCH_MUD),
            ("LS-4000 ED", 42.0),
        ]
        ov_results: dict[str, ScanResult] = {}
        for prod, exp_pitch_mud in expected_pitches:
            sc = CoolscanScanner(transport=_LS5000PhysicsMock(prod, overview_start_mm=1.0))
            ov = sc.scan_strip_overview(prepend_lead=False)
            ov_results[prod] = ov
            exp_px_per_mm = 4000.0 / (25.4 * exp_pitch_mud)
            self.assertAlmostEqual(ov.height_px / ov.h_mm, exp_px_per_mm, places=3)

        # LS-5000 overview h_mm is ~1.0295/1.0195x longer than LS-50 for the same scanline count
        self.assertEqual(ov_results["LS-5000 ED"].height_px, ov_results["LS-50 ED"].height_px)
        self.assertAlmostEqual(
            ov_results["LS-5000 ED"].h_mm / ov_results["LS-50 ED"].h_mm,
            1.0295 / 1.0195,
            places=3,
        )

        # 1b) LS-5000 2-tile XPan (65mm) overlap accuracy (dy_px ≈ 0)
        sc_xpan = CoolscanScanner(transport=_LS5000PhysicsMock("LS-5000 ED", overview_start_mm=0.0))
        res_xpan = sc_xpan.scan_window(0.0, 10.0, 25.06, 65.0, dpi=400, include_ir=False, skip_ae=True)
        self.assertEqual(res_xpan.tile_count, 2)
        self.assertIsNotNone(res_xpan.stitch_info)
        assert res_xpan.stitch_info is not None
        seams = res_xpan.stitch_info.get("seams", [])
        self.assertEqual(len(seams), 1)
        self.assertFalse(seams[0]["fallback"])
        self.assertGreater(seams[0]["ncc_score"], 0.90)
        self.assertLessEqual(abs(int(seams[0]["dy_px"])), 1)
        stitched_mm = res_xpan.height_px * (25.4 / 400.0)
        self.assertAlmostEqual(stitched_mm, 65.0, delta=0.35)

        # 1c) calibrate_strip_y_offset() convergence on LS-5000 (+4.5mm, +6.0mm) at 400 DPI
        for true_off_mm in (4.5, 6.0):
            tm_cal = _LS5000PhysicsMock("LS-5000 ED", overview_start_mm=true_off_mm / 1.0195)
            sc_cal = CoolscanScanner(transport=tm_cal)
            ov_cal = sc_cal.scan_strip_overview(prepend_lead=False)
            tm_cal.set_window_calls.clear()
            cal_off, cal_conf, _ = sc_cal.calibrate_strip_y_offset(ov_cal)
            self.assertIsNotNone(cal_off)
            self.assertGreaterEqual(cal_conf, 0.90)
            self.assertAlmostEqual(float(cal_off), true_off_mm, delta=0.35)
            self.assertAlmostEqual(sc_cal.get_y_offset_mm(), float(cal_off), places=2)
            probe_sw = [c for c in tm_cal.set_window_calls if c["scan_kind"] == 0x01 and c["wid"] == 1]
            self.assertGreaterEqual(len(probe_sw), 1)
            self.assertTrue(all(c["x_res"] == 400 and c["y_res"] == 400 for c in probe_sw))

        # 1d) Model-specific probe DPI branching: LS-5000 -> 400 DPI; LS-50 & LS-4000 -> 200 DPI
        for prod, expected_probe_dpi, off_mm in (
            ("LS-5000 ED", 400, 3.0),
            ("LS-50 ED", 200, 2.5),
            ("LS-4000 ED", 200, 4.0),
        ):
            y_sc = 1.0195 if "LS-50" in prod else 1.0
            tm_dpi = _LS5000PhysicsMock(prod, overview_start_mm=off_mm / y_sc)
            sc_dpi = CoolscanScanner(transport=tm_dpi)
            ov_lead = sc_dpi.scan_strip_overview(prepend_lead=True)
            lead_sw = [c for c in tm_dpi.set_window_calls if c["scan_kind"] == 0x01 and c["wid"] == 1]
            self.assertGreaterEqual(len(lead_sw), 1)
            self.assertTrue(all(c["x_res"] == expected_probe_dpi and c["y_res"] == expected_probe_dpi for c in lead_sw))
            tm_dpi.set_window_calls.clear()
            cal_m, cal_c, _ = sc_dpi.calibrate_strip_y_offset(ov_lead)
            self.assertIsNotNone(cal_m)
            self.assertGreaterEqual(cal_c, 0.85)
            cal_sw = [c for c in tm_dpi.set_window_calls if c["scan_kind"] == 0x01 and c["wid"] == 1]
            self.assertGreaterEqual(len(cal_sw), 1)
            self.assertTrue(all(c["x_res"] == expected_probe_dpi and c["y_res"] == expected_probe_dpi for c in cal_sw))

        # 1e) estimate_y_offset_from_probe() with y_scale=1.0195 on a full 37.84mm probe (s_line=1.0x, origin=1/y_scale)
        from coolscan.scanner import estimate_y_offset_from_probe

        y_scale_test = 1.0195
        true_off = 1.25
        ov_h_mm = 232.0
        ov_h_px, ov_w_px = 875, 94
        probe_h_mm = 37.84
        probe_hw_y_mm = 40.0
        probe_h_px, probe_w_px = 596, 196

        def _phys_pat(ym: np.ndarray, xm: np.ndarray) -> np.ndarray:
            return (
                0.46
                + 0.27 * np.sin(ym * 0.77 + 0.015 * ym * ym) * np.cos(xm * 0.39)
                + 0.17 * np.cos((ym - 0.65 * xm) * 0.58)
            )

        y_ov_phys = (true_off / y_scale_test) + np.linspace(0.0, ov_h_mm, ov_h_px, endpoint=False, dtype=np.float32)[:, None]
        x_ov_phys = np.linspace(0.0, 25.06, ov_w_px, dtype=np.float32)[None, :]
        ov_pat = np.clip(_phys_pat(y_ov_phys, x_ov_phys) * 210.0 + 18.0, 0, 255).astype(np.uint8)
        ov_rgb_u8 = np.repeat(ov_pat[:, :, None], 3, axis=2)

        # On LS-50/LS-5000 hardware, hw_y origin scales by 1/y_scale while intra-tile scanlines advance at 1.000x
        y_pr_phys = (probe_hw_y_mm / y_scale_test) + np.linspace(
            0.0, probe_h_mm, probe_h_px, endpoint=False, dtype=np.float32
        )[:, None]
        x_pr_phys = np.linspace(0.0, 25.06, probe_w_px, dtype=np.float32)[None, :]
        pr_pat = np.clip(_phys_pat(y_pr_phys, x_pr_phys) * 52000.0 + 4000.0, 0, 65535).astype(np.uint16)
        pr_rgb_u16 = np.repeat(pr_pat[:, :, None], 3, axis=2)

        est_off, est_conf = estimate_y_offset_from_probe(
            overview_rgb=ov_rgb_u8,
            overview_h_mm=ov_h_mm,
            probe_rgb=pr_rgb_u16,
            probe_h_mm=probe_h_mm,
            probe_hw_y_mm=probe_hw_y_mm,
            probe_req_y_mm=38.0,
            y_scale=y_scale_test,
        )
        self.assertIsNotNone(est_off)
        self.assertGreaterEqual(est_conf, 0.95)
        self.assertAlmostEqual(float(est_off), true_off, delta=0.15)

        # 2) app/auto_y_cal_default_v2 one-time QSettings migration (fresh, legacy False -> True once, manual False persisted)
        with tempfile.TemporaryDirectory() as tmp:
            # 2a) Fresh QSettings defaults to True
            fresh_ini = str(Path(tmp) / "fresh_auto_y.ini")
            w_fresh = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(fresh_ini, QSettings.IniFormat),
            )
            try:
                self.assertTrue(w_fresh._chk_auto_y_cal.isChecked())
            finally:
                w_fresh._export_worker.stop()
                w_fresh._export_worker.wait(5000)
                w_fresh._preview_worker.stop()
                w_fresh._preview_worker.wait(5000)
                w_fresh.close()

            # 2b) Legacy INI with strip/auto_y_calibrate=False (no v2 flag) migrates once to True
            mig_ini = str(Path(tmp) / "legacy_auto_y.ini")
            legacy_s = QSettings(mig_ini, QSettings.IniFormat)
            legacy_s.setValue("strip/auto_y_calibrate", False)
            legacy_s.sync()

            w_mig = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(mig_ini, QSettings.IniFormat),
            )
            try:
                self.assertTrue(w_mig._chk_auto_y_cal.isChecked())
                check_mig = QSettings(mig_ini, QSettings.IniFormat)
                self.assertTrue(check_mig.value("app/auto_y_cal_default_v2", False, type=bool))

                # User manually turns it OFF after migration -> must persist across reload
                w_mig._chk_auto_y_cal.setChecked(False)
                w_mig._save_settings()
            finally:
                w_mig._export_worker.stop()
                w_mig._export_worker.wait(5000)
                w_mig._preview_worker.stop()
                w_mig._preview_worker.wait(5000)
                w_mig.close()

            w_after = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(mig_ini, QSettings.IniFormat),
            )
            try:
                self.assertFalse(w_after._chk_auto_y_cal.isChecked())
            finally:
                w_after._export_worker.stop()
                w_after._export_worker.wait(5000)
                w_after._preview_worker.stop()
                w_after._preview_worker.wait(5000)
                w_after.close()

            # 3) XPan 3-cut preset (pitch=66.5, stale offset fit) & symmetric auto-align centering on synthetic 3-cut XPan strip
            xpan_ini = str(Path(tmp) / "xpan_align.ini")
            w_xpan = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(xpan_ini, QSettings.IniFormat),
            )
            try:
                orig_h_mm = 232.0
                n_y, n_x = 928, 96  # 4.0 px/mm
                px_per_mm = n_y / orig_h_mm
                true_gap0 = 2.0
                true_pitch = 66.5
                gap_half = 0.75
                film_end_mm = true_gap0 + 3.0 * true_pitch + 1.5  # 203.0 mm
                film_end_px = int(round(film_end_mm * px_per_mm))

                clear_base = np.array([225, 175, 130], dtype=np.uint8)
                xpan_strip = np.zeros((n_y, n_x, 3), dtype=np.uint8)
                xpan_strip[:film_end_px] = clear_base[None, None, :]
                for i in range(3):
                    fy0_px = max(0, min(film_end_px, int(round((true_gap0 + i * true_pitch + gap_half) * px_per_mm))))
                    fy1_px = max(fy0_px + 1, min(film_end_px, int(round((true_gap0 + (i + 1) * true_pitch - gap_half) * px_per_mm))))
                    yy_f = np.linspace(0.0, 1.0, fy1_px - fy0_px, dtype=np.float32)[:, None]
                    xx_f = np.linspace(0.0, 1.0, n_x, dtype=np.float32)[None, :]
                    scene = 0.5 + 0.25 * np.sin((yy_f + i * 0.3) * 7.0) * np.cos(xx_f * 4.0)
                    xpan_strip[fy0_px:fy1_px, :, 0] = np.clip(65 + scene * 45, 35, 135).astype(np.uint8)
                    xpan_strip[fy0_px:fy1_px, :, 1] = np.clip(50 + scene * 35, 25, 110).astype(np.uint8)
                    xpan_strip[fy0_px:fy1_px, :, 2] = np.clip(38 + scene * 28, 18, 90).astype(np.uint8)

                res_xpan_ov = ScanResult(
                    rgb=xpan_strip, ir=None, dpi=97, bit_depth=8, width_px=n_x, height_px=n_y,
                    x_mm=0.0, y_mm=0.0, w_mm=25.06, h_mm=orig_h_mm,
                )
                w_xpan._on_strip_ready(res_xpan_ov)

                # Stale large offset must be auto-fitted so all 3 XPan cuts remain placed
                w_xpan._spin_offset.setValue(12.0)
                w_xpan._apply_xpan_preset()
                self.assertAlmostEqual(w_xpan._spin_pitch.value(), 66.5, places=2)
                self.assertAlmostEqual(w_xpan._spin_flen.value(), 65.0, places=2)
                self.assertEqual(len(w_xpan._strip_canvas.frames), 3)
                self.assertLessEqual(w_xpan._spin_offset.value(), 6.0)

                # Misalign offset & pitch (68.0) and verify symmetric centering: box_start = gap0 + 0.5*(66.5 - 65.0) = 2.75
                w_xpan._spin_offset.setValue(0.4)
                w_xpan._spin_pitch.setValue(68.0)
                w_xpan._on_relayout_clicked(count_override=3)

                w_xpan._on_auto_align_frames_clicked()
                expected_box_start = true_gap0 + 0.5 * (true_pitch - 65.0)
                self.assertAlmostEqual(w_xpan._spin_pitch.value(), true_pitch, delta=0.3)
                self.assertAlmostEqual(w_xpan._spin_offset.value(), expected_box_start, delta=0.45)
                self.assertEqual(len(w_xpan._strip_canvas.frames), 3)
                for i, box in enumerate(w_xpan._strip_canvas.frames):
                    self.assertAlmostEqual(box.y_mm, expected_box_start + i * true_pitch, delta=0.6)
            finally:
                w_xpan._export_worker.stop()
                w_xpan._export_worker.wait(5000)
                w_xpan._preview_worker.stop()
                w_xpan._preview_worker.wait(5000)
                w_xpan.close()

    def test_strip_color_lock_dual_tab_sync_and_per_cut_strip_preview(self) -> None:
        from unittest import mock

        def _pm_to_rgb(pm) -> np.ndarray:
            img = pm.toImage().convertToFormat(4)  # QImage.Format_RGB32
            ptr = img.bits()
            ptr.setsize(img.byteCount())
            arr = np.frombuffer(ptr, dtype=np.uint8).reshape(img.height(), img.width(), 4)
            return arr[:, :, [2, 1, 0]].copy()

        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "lock_sync.ini")
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                # 1) Exact label on Tab 1 & Tab 2, minimum width <= 1340, zero-recursion two-way sync
                self.assertEqual(win._chk_lock_strip_color.text(), "스트립 컬러,노출 잠금")
                self.assertEqual(win._chk_lock_strip_color_dev.text(), "스트립 컬러,노출 잠금")
                self.assertLessEqual(win.minimumSizeHint().width(), 1340)
                self.assertFalse(win._chk_lock_strip_color.isChecked())
                self.assertFalse(win._chk_lock_strip_color_dev.isChecked())

                rendered_gens: list[int] = []
                win._preview_worker.previewReady.connect(lambda g, _res: rendered_gens.append(int(g)))

                def _wait_preview() -> None:
                    target_gen = win._preview_gen
                    deadline = time.monotonic() + 5.0
                    while target_gen not in rendered_gens and time.monotonic() < deadline:
                        QCoreApplication.processEvents()
                        time.sleep(0.005)
                    QCoreApplication.processEvents()
                    self.assertIn(target_gen, rendered_gens)

                t1_signals: list[bool] = []
                t2_signals: list[bool] = []
                win._chk_lock_strip_color.toggled.connect(t1_signals.append)
                win._chk_lock_strip_color_dev.toggled.connect(t2_signals.append)

                win._chk_lock_strip_color.setChecked(True)
                self.assertTrue(win._chk_lock_strip_color_dev.isChecked())
                self.assertEqual(t1_signals, [True])
                self.assertEqual(t2_signals, [])  # QSignalBlocker prevented recursive signal on Tab 2

                win._chk_lock_strip_color_dev.setChecked(False)
                self.assertFalse(win._chk_lock_strip_color.isChecked())
                self.assertEqual(t1_signals, [True])  # QSignalBlocker prevented recursive signal on Tab 1
                self.assertEqual(t2_signals, [False])

                # 2) Multi-exposure synthetic negative strip: F1 thin/dark negative vs F2..F6 dense/bright negative
                h_mm = 232.0
                n_y, n_x = 464, 48  # 2.0 px/mm
                px_per_mm = n_y / h_mm
                yy = np.linspace(0.0, 1.0, n_y, dtype=np.float32)[:, None]
                xx = np.linspace(0.0, 1.0, n_x, dtype=np.float32)[None, :]
                pat = 0.5 + 0.4 * np.sin(yy * 28.0) * np.cos(xx * 6.0)

                base_rgb = np.array([225.0, 165.0, 115.0], dtype=np.float32)
                strip_rgb = np.zeros((n_y, n_x, 3), dtype=np.uint8)
                f1_end_row = int(round(41.0 * px_per_mm))
                # F1: thin negative (high raw transmission near base -> dark positive under strip lock, bright under per-cut auto)
                d_f1 = 0.04 + 0.14 * pat[:f1_end_row]
                # F2..F6: dense negative (low raw transmission -> bright positive)
                d_rest = 0.55 + 0.55 * pat[f1_end_row:]
                for c in range(3):
                    strip_rgb[:f1_end_row, :, c] = np.clip(base_rgb[c] * np.power(10.0, -d_f1), 8, 250).astype(np.uint8)
                    strip_rgb[f1_end_row:, :, c] = np.clip(base_rgb[c] * np.power(10.0, -d_rest), 8, 250).astype(np.uint8)

                strip_res = ScanResult(
                    rgb=strip_rgb, ir=None, dpi=97, bit_depth=8, width_px=n_x, height_px=n_y,
                    x_mm=0.0, y_mm=0.0, w_mm=25.06, h_mm=h_mm,
                )
                win._on_strip_ready(strip_res)
                win._apply_preset(6, reset_offset=True)
                self.assertEqual(len(win._strip_canvas.frames), 6)

                f1_box = win._strip_canvas.frames[0]
                img_strip_off = _pm_to_rgb(win._strip_canvas._pixmap)
                w_px = img_strip_off.shape[1]
                f1_c0 = int(round(f1_box.y_mm / h_mm * w_px)) + 2
                f1_c1 = int(round(f1_box.end_mm() / h_mm * w_px)) - 2

                # Toggle ON from Tab 2: single _apply_strip_frame_overlays() call + F1 changes strongly vs per-cut auto
                with mock.patch.object(
                    win, "_apply_strip_frame_overlays", wraps=win._apply_strip_frame_overlays
                ) as spy_ov:
                    win._chk_lock_strip_color_dev.setChecked(True)
                    self.assertEqual(spy_ov.call_count, 1)

                img_strip_on = _pm_to_rgb(win._strip_canvas._pixmap)
                f1_diff_on_off = float(
                    np.abs(
                        img_strip_off[:, f1_c0:f1_c1].astype(np.float32)
                        - img_strip_on[:, f1_c0:f1_c1].astype(np.float32)
                    ).mean()
                )
                self.assertGreater(f1_diff_on_off, 15.0)

                # 3) Preview F1 with 90° rotation + slider adjustment, verify Tab 2 live re-render & metadata badge
                win._strip_canvas.select_frame(0)
                win._rotate_strip_frame(90)
                win._frame_params[1] = win._frame_params[1].__class__(
                    **{**win._frame_params[1].__dict__, "exposure_ev": 0.2, "ir_dust_removal": False}
                )
                win._apply_strip_frame_overlays()

                # Create a 16-bit F1 preview matching f1_box geometry with distinct left-vs-right polarity along Y
                f1_h_px, f1_w_px = 160, 100
                f1_raw = np.zeros((f1_h_px, f1_w_px, 3), dtype=np.uint16)
                # Left half (small y_mm): thin negative (high raw -> dark positive); Right half (large y_mm): denser (lower raw -> brighter positive)
                f1_d = np.zeros((f1_h_px, f1_w_px), dtype=np.float32)
                f1_d[: f1_h_px // 2, :] = 0.06
                f1_d[f1_h_px // 2 :, :] = 0.24
                for c in range(3):
                    f1_raw[:, :, c] = np.clip((base_rgb[c] / 255.0) * np.power(10.0, -f1_d) * 65535.0, 200, 65000).astype(
                        np.uint16
                    )
                f1_res = ScanResult(
                    rgb=f1_raw, ir=None, dpi=400, bit_depth=16,
                    width_px=f1_w_px, height_px=f1_h_px,
                    x_mm=f1_box.x_mm, y_mm=f1_box.y_mm, w_mm=f1_box.height_mm, h_mm=f1_box.length_mm,
                )
                win._on_frame_previewed(1, f1_res, req_length_mm=f1_box.length_mm)
                _wait_preview()
                self.assertIsNotNone(win._last_dev_pixmap)
                self.assertIn("스트립 컬러,노출 잠금", win._lbl_dev_meta.text())
                dev_on_rgb = _pm_to_rgb(win._last_dev_pixmap)
                strip_on_with_sld = _pm_to_rgb(win._strip_canvas._pixmap)

                # Toggle OFF from Tab 2: single overlay call, Tab 2 live preview + metadata badge update immediately
                with mock.patch.object(
                    win, "_apply_strip_frame_overlays", wraps=win._apply_strip_frame_overlays
                ) as spy_ov_off:
                    win._chk_lock_strip_color_dev.setChecked(False)
                    _wait_preview()
                    self.assertEqual(spy_ov_off.call_count, 1)

                self.assertNotIn("스트립 컬러,노출 잠금", win._lbl_dev_meta.text())
                dev_off_rgb = _pm_to_rgb(win._last_dev_pixmap)
                self.assertGreater(
                    float(np.abs(dev_off_rgb.astype(np.float32) - dev_on_rgb.astype(np.float32)).mean()),
                    15.0,
                )

                # Verify Tab 1 strip thumbnail used _scanned_frames[1] in UNROTATED strip orientation (left darker than right)
                # even though F1 has rotation_deg == 90, while preserving 90° and SLD annotations
                self.assertIn(1, win._strip_cut_raw_cache)
                ann1 = win._strip_canvas._frame_annotations[1]
                self.assertEqual(ann1[0], 90)
                self.assertTrue(ann1[2])  # SLD badge active due to exposure_ev=0.2

                strip_off_previewed = _pm_to_rgb(win._strip_canvas._pixmap)
                f1_mid = (f1_c0 + f1_c1) // 2
                left_mean = float(strip_off_previewed[:, f1_c0:f1_mid].mean())
                right_mean = float(strip_off_previewed[:, f1_mid:f1_c1].mean())
                self.assertGreater(right_mean - left_mean, 40.0)

                # Re-previewing F1 with inverted left/right polarity while lock is OFF immediately refreshes Tab 1 strip thumbnail
                f1_res_flipped = ScanResult(
                    rgb=np.ascontiguousarray(f1_raw[::-1]), ir=None, dpi=400, bit_depth=16,
                    width_px=f1_w_px, height_px=f1_h_px,
                    x_mm=f1_box.x_mm, y_mm=f1_box.y_mm, w_mm=f1_box.height_mm, h_mm=f1_box.length_mm,
                )
                win._on_frame_previewed(1, f1_res_flipped, req_length_mm=f1_box.length_mm)
                _wait_preview()
                strip_off_flipped = _pm_to_rgb(win._strip_canvas._pixmap)
                left_mean2 = float(strip_off_flipped[:, f1_c0:f1_mid].mean())
                right_mean2 = float(strip_off_flipped[:, f1_mid:f1_c1].mean())
                self.assertGreater(left_mean2 - right_mean2, 40.0)

                # Hardware-offset res.y_mm (e.g. LS-5000 F5 hw_y = y_mm * 1.0195 + 4.5) must still use _scanned_frames[5]
                # via _frame_scanned_geom, while moving the box >= 5 mm or truncating h_mm falls back to overview slice
                f5_box = win._strip_canvas.frames[4]
                f5_hw_y_mm = f5_box.y_mm * 1.0195 + 4.5
                f5_res = ScanResult(
                    rgb=f1_raw.copy(), ir=None, dpi=400, bit_depth=16,
                    width_px=f1_w_px, height_px=f1_h_px,
                    x_mm=f5_box.x_mm, y_mm=f5_hw_y_mm, w_mm=f5_box.height_mm, h_mm=f5_box.length_mm,
                )
                win._on_frame_previewed(5, f5_res, req_length_mm=f5_box.length_mm)
                _wait_preview()
                self.assertIn(5, win._frame_scanned_geom)
                self.assertIn(5, win._strip_cut_raw_cache)
                strip_f5 = _pm_to_rgb(win._strip_canvas._pixmap)
                f5_c0 = int(round(f5_box.y_mm / h_mm * w_px)) + 2
                f5_c1 = int(round(f5_box.end_mm() / h_mm * w_px)) - 2
                f5_mid = (f5_c0 + f5_c1) // 2
                self.assertGreater(
                    float(strip_f5[:, f5_mid:f5_c1].mean()) - float(strip_f5[:, f5_c0:f5_mid].mean()),
                    40.0,
                )
                # Moving F5 box by +5 mm falls back to overview slice (uint8 overview vs uint16 high-res)
                orig_f5_y = f5_box.y_mm
                try:
                    f5_box.y_mm = orig_f5_y + 5.0
                    assert win._strip_landscape_raw is not None
                    fb_patch = win._get_strip_cut_raw_patch(
                        f5_box, win._strip_landscape_raw, 0, win._strip_landscape_raw.shape[0], f5_c0, f5_c1
                    )
                    self.assertEqual(fb_patch.dtype, np.uint8)
                finally:
                    f5_box.y_mm = orig_f5_y

                # Truncated scan (h_mm 6mm shorter than box) also falls back to overview slice
                win._scanned_frames[5] = ScanResult(
                    rgb=f1_raw.copy(), ir=None, dpi=400, bit_depth=16,
                    width_px=f1_w_px, height_px=f1_h_px,
                    x_mm=f5_box.x_mm, y_mm=f5_hw_y_mm, w_mm=f5_box.height_mm, h_mm=f5_box.length_mm - 6.0,
                )
                assert win._strip_landscape_raw is not None
                trunc_patch = win._get_strip_cut_raw_patch(
                    f5_box, win._strip_landscape_raw, 0, win._strip_landscape_raw.shape[0], f5_c0, f5_c1
                )
                self.assertEqual(trunc_patch.dtype, np.uint8)

                # Toggling lock back ON snaps Tab 1 strip thumbnail back to unified strip-locked rendering
                win._chk_lock_strip_color_dev.setChecked(True)
                _wait_preview()
                strip_back_on = _pm_to_rgb(win._strip_canvas._pixmap)
                self.assertTrue(np.array_equal(strip_back_on[:, f1_c0:f1_c1], strip_on_with_sld[:, f1_c0:f1_c1]))

                # 4) preview_frame and scan_frames pass lock_exposure matching lock state
                recorded_starts: list[tuple[str, dict]] = []
                with mock.patch.object(
                    win,
                    "_start_worker",
                    side_effect=lambda task, frames=None, cfg=None: recorded_starts.append((task, dict(cfg or {}))),
                ):
                    win._chk_lock_strip_color_dev.setChecked(False)
                    win._on_preview_single_clicked()
                    self.assertFalse(win._gather_scan_cfg()["lock_exposure"])
                    win._chk_lock_strip_color_dev.setChecked(True)
                    win._on_preview_single_clicked()
                    self.assertTrue(win._gather_scan_cfg()["lock_exposure"])

                self.assertEqual(
                    recorded_starts,
                    [("preview_frame", {"lock_exposure": False}), ("preview_frame", {"lock_exposure": True})],
                )

                # 5) QSettings("develop/lock_strip_color") persistence across restart (currently True)
                win._save_settings()
            finally:
                win._export_worker.stop()
                win._export_worker.wait(5000)
                win._preview_worker.stop()
                win._preview_worker.wait(5000)
                win.close()

            s_check = QSettings(ini_path, QSettings.IniFormat)
            self.assertTrue(s_check.value("develop/lock_strip_color", False, type=bool))

            win2 = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                self.assertTrue(win2._chk_lock_strip_color.isChecked())
                self.assertTrue(win2._chk_lock_strip_color_dev.isChecked())
            finally:
                win2._export_worker.stop()
                win2._export_worker.wait(5000)
                win2._preview_worker.stop()
                win2._preview_worker.wait(5000)
                win2.close()

    def test_ls9000_stage1_discovery_vpd_and_holder_diagnostics(self) -> None:
        from coolscan.scanner import ScannerProfile, _decode_ls9000_holder
        from coolscan.scsi_transport import _is_supported_scsi_product, _map_scsi_model

        # 1. SCSI transport product matching preserves LS-4000 and accepts LS-9000
        self.assertTrue(_is_supported_scsi_product("LS-4000 ED"))
        self.assertTrue(_is_supported_scsi_product("LS-9000 ED"))
        self.assertFalse(_is_supported_scsi_product("Generic Scanner"))
        self.assertEqual(_map_scsi_model("LS-9000 ED")[0], "LS-9000")
        self.assertEqual(_map_scsi_model("LS-4000 ED")[0], "LS-4000")

        # 2. ScannerProfile defaults for LS-9000 (without affecting LS-50/4000/5000)
        p9000 = ScannerProfile.for_model("LS-9000 ED")
        self.assertEqual(p9000.model_key, "LS-9000")
        self.assertEqual(p9000.mud, 4000)
        self.assertEqual(p9000.max_bits, 16)
        self.assertEqual(p9000.max_x_mud, 8964)
        self.assertEqual(p9000.slot_max_h_mud, 13176)
        self.assertEqual(p9000.max_y_mud, 33228)
        self.assertTrue(p9000.supports_multisampling)
        self.assertFalse(p9000.use_usb_512_block_padding)
        self.assertEqual(p9000.ccd_lines, 3)
        self.assertEqual(p9000.focus_max, 450)

        # Verify existing model constants untouched
        self.assertAlmostEqual(CoolscanScanner.LS4000_Y_OFFSET_MM, 3.80, places=3)
        self.assertAlmostEqual(CoolscanScanner.LS50_Y_OFFSET_MM, 1.5, places=3)
        self.assertAlmostEqual(CoolscanScanner.LS5000_Y_OFFSET_MM, 1.0, places=3)
        self.assertAlmostEqual(CoolscanScanner.LS50_Y_SCALE, 1.0195, places=5)
        self.assertAlmostEqual(CoolscanScanner.LS5000_Y_SCALE, 1.0195, places=5)

        # 3. Holder string decoder coverage
        self.assertEqual(_decode_ls9000_holder(0x10, "Unknown")[0], "NONE")
        self.assertEqual(_decode_ls9000_holder(0x18, "Brownie Strip Film with G")[0], "FH-869G")
        self.assertEqual(_decode_ls9000_holder(0x14, "Brownie Strip Film")[0], "FH-869S")
        self.assertEqual(_decode_ls9000_holder(0x19, "Brownie Strip Film Rotatable")[0], "FH-869GR")
        self.assertEqual(_decode_ls9000_holder(0x12, "35mm Strip Film")[0], "FH-835S")
        self.assertEqual(_decode_ls9000_holder(0x11, "35mm Mount Film")[0], "FH-835M")
        self.assertEqual(_decode_ls9000_holder(0x15, "Medical Slide")[0], "FH-8G1")

        # 4. Real-captured LS-9000 VPD & Unit Attention diagnostic sequence (empty vs FH-869G)
        vpd_c1_fh869g = bytes.fromhex(
            "06 C1 00 57 01 00 3B 00 0F 00 00 01 00 01 01 18 42 12 0F A0 0F A0 02 9A "
            "00 00 23 03 00 00 00 00 00 00 00 00 00 00 23 04 0F A0 0F A0 01 4D 00 00 "
            "81 CB 00 00 00 00 00 00 00 00 00 00 33 78 00 00 00 00 00 00 00 00 00 53 "
            "00 53 01 01 00 00 01 C2 00 00 10 27 10 0C 03 00 53 00 1B"
        )
        vpd_c1_empty = bytes.fromhex(
            "06 C1 00 57 01 00 3B 00 0F 00 00 01 00 01 01 10 42 12 0F A0 0F A0 02 9A "
            "00 00 27 0F 00 00 00 00 00 00 00 00 00 00 27 10 0F A0 0F A0 01 4D 00 00 "
            "36 23 00 00 00 00 00 00 00 00 00 00 36 24 00 00 00 00 00 00 00 00 00 53 "
            "00 53 00 00 00 00 01 C2 00 00 10 27 10 0C 03 00 53 00 1B"
        )

        class _MockLS9000DiagTransport(ScannerTransport):
            def __init__(self, holder_inserted: bool) -> None:
                super().__init__()
                self.holder_inserted = holder_inserted
                self.summary = DeviceSummary(
                    device_path=r"\\.\Scanner0",
                    bus_type="firewire",
                    model_name="Super Coolscan 9000 ED (LS-9000)",
                    product_code="LS-9000",
                    revision="1.01",
                )
                self._open = True
                self.e1_requests: list[tuple[int, int]] = []
                self._tur_seq = (
                    [
                        SenseInfo(b"", 0x70, 0x06, 0x28, 0x00),
                        SenseInfo(b"", 0x70, 0x06, 0x3F, 0x03),
                        SenseInfo(b"", 0x00, 0x00, 0x00, 0x00),
                    ]
                    if holder_inserted
                    else [
                        SenseInfo(b"", 0x70, 0x06, 0x29, 0x00),
                        SenseInfo(b"", 0x70, 0x06, 0x3F, 0x04),
                        SenseInfo(b"", 0x70, 0x02, 0x3A, 0x00),
                    ]
                )

            @property
            def is_open(self) -> bool:
                return self._open

            def open(self) -> DeviceSummary:
                self._open = True
                return self.summary

            def close(self) -> None:
                self._open = False

            def set_timeouts(self, read_s: int, write_s: int, event_s: int = 5) -> None:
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
                if op == 0x00:
                    s = self._tur_seq.pop(0) if len(self._tur_seq) > 1 else self._tur_seq[0]
                    return b"", s
                if op == 0x12:
                    if cdb[1] & 0x01:
                        pg = cdb[2]
                        if pg == 0x00:
                            hp = 0x18 if self.holder_inserted else 0x10
                            return bytes([0x06, 0x00, 0x00, 0x04, 0x00, 0x01, hp, 0xC1]), _ok_sense()
                        if pg == 0x01:
                            return bytes([0x06, 0x01, 0x00, 0x06, 0x05]) + b"SL-1\x00", _ok_sense()
                        if pg == 0x18 and self.holder_inserted:
                            txt = b"Brownie Strip Film with G\x00"
                            return bytes([0x06, 0x18, 0x00, len(txt) + 1, len(txt)]) + txt, _ok_sense()
                        if pg == 0x10 and not self.holder_inserted:
                            txt = b"Unknown\x00"
                            return bytes([0x06, 0x10, 0x00, len(txt) + 1, len(txt)]) + txt, _ok_sense()
                        if pg == 0xC1:
                            return (vpd_c1_fh869g if self.holder_inserted else vpd_c1_empty)[:alloc_len], _ok_sense()
                        return b"", SenseInfo(b"", 0x70, 0x05, 0x24, 0x00)
                    inq = bytearray(96)
                    inq[0] = 0x06
                    inq[8:16] = b"Nikon   "
                    inq[16:32] = b"LS-9000 ED      "
                    inq[32:36] = b"1.01"
                    return bytes(inq[:alloc_len]), _ok_sense()
                if op == 0xE1:
                    sub = cdb[2]
                    self.e1_requests.append((sub, alloc_len))
                    if alloc_len != 13 or sub not in (0x80, 0x81, 0xC1):
                        return b"", SenseInfo(b"", 0x70, 0x05, 0x24, 0x00)
                    if sub == 0xC1:
                        return bytes.fromhex("00 00 00 00 E2 00 00 00 00 00 00 00 00"), _ok_sense()
                    return bytes(13), _ok_sense()
                return b"", _ok_sense()

        # Case A: FH-869G inserted
        tr_loaded = _MockLS9000DiagTransport(holder_inserted=True)
        sc_loaded = CoolscanScanner(transport=tr_loaded)
        snap_loaded = sc_loaded.collect_diagnostics()
        self.assertTrue(snap_loaded.ready_sense.is_ok)
        self.assertEqual(snap_loaded.identity.product, "LS-9000 ED")
        self.assertEqual(snap_loaded.adapter.model, "FH-869G")
        self.assertTrue(snap_loaded.adapter.is_present)
        self.assertEqual(snap_loaded.adapter.loader_model, "SL-1")
        self.assertEqual(snap_loaded.adapter.holder_vpd_page, 0x18)
        self.assertEqual(sc_loaded.profile.max_bits, 16)
        self.assertEqual(sc_loaded.profile.max_x_mud, 8964)
        self.assertEqual(sc_loaded.profile.slot_max_h_mud, 13176)
        self.assertEqual(sc_loaded.profile.max_y_mud, 33228)
        self.assertEqual(sc_loaded.profile.focus_max, 450)
        self.assertEqual(sc_loaded.profile.ccd_lines, 3)
        self.assertAlmostEqual(sc_loaded.max_x_mm, 56.9214, places=3)
        self.assertAlmostEqual(sc_loaded.max_single_pass_mm, 83.67, places=2)
        self.assertAlmostEqual(sc_loaded.max_panorama_mm, 180.0, places=2)
        self.assertEqual(tr_loaded.e1_requests, [(0x80, 13), (0x81, 13), (0xC1, 13)])
        self.assertTrue(all(s.is_ok for _, s in snap_loaded.vendor_e1_reads.values()))

        # Case B: No holder inserted
        tr_empty = _MockLS9000DiagTransport(holder_inserted=False)
        sc_empty = CoolscanScanner(transport=tr_empty)
        snap_empty = sc_empty.collect_diagnostics()
        self.assertFalse(snap_empty.ready_sense.is_ok)
        self.assertEqual((snap_empty.ready_sense.sense_key, snap_empty.ready_sense.asc), (0x02, 0x3A))
        self.assertEqual(snap_empty.adapter.model, "NONE")
        self.assertFalse(snap_empty.adapter.is_present)
        self.assertEqual(snap_empty.adapter.holder_vpd_page, 0x10)
        self.assertEqual(sc_empty.profile.max_x_mud, 10000)

    def test_ls9000_stage2_scan_ae_overview_and_holder_ui(self) -> None:
        from coolscan.scanner import AdapterInfo, DiagnosticSnapshot, ScannerIdentity

        vpd_c1_fh869g = bytes.fromhex(
            "06 C1 00 57 01 00 3B 00 0F 00 00 01 00 01 01 18 42 12 0F A0 0F A0 02 9A "
            "00 00 23 03 00 00 00 00 00 00 00 00 00 00 23 04 0F A0 0F A0 01 4D 00 00 "
            "81 CB 00 00 00 00 00 00 00 00 00 00 33 78 00 00 00 00 00 00 00 00 00 53 "
            "00 53 01 01 00 00 01 C2 00 00 10 27 10 0C 03 00 53 00 1B"
        )

        class _MockLS9000ScanTransport(ScannerTransport):
            def __init__(self, allow_83_overview: bool = True) -> None:
                super().__init__()
                self.allow_83_overview = allow_83_overview
                self.summary = DeviceSummary(
                    device_path=r"\\.\Scanner0",
                    bus_type="firewire",
                    model_name="Super Coolscan 9000 ED (LS-9000)",
                    product_code="LS-9000",
                    revision="1.01",
                )
                self._open = True
                self.send_2a_calls: list[int] = []
                self.set_window_calls: list[dict] = []
                self.af_calls: list[tuple[int, int]] = []
                self._windows: dict[int, dict] = {}
                self._scan_wids: list[int] = []
                self._cursor_y = 0

            @property
            def is_open(self) -> bool:
                return self._open

            def open(self) -> DeviceSummary:
                self._open = True
                return self.summary

            def close(self) -> None:
                self._open = False

            def set_timeouts(self, read_s: int, write_s: int, event_s: int = 5) -> None:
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
                if op == 0x00 or op in (0x15, 0x16, 0x17, 0xC0, 0xC1):
                    return b"", _ok_sense()
                if op == 0x12:
                    if cdb[1] & 0x01:
                        pg = cdb[2]
                        if pg == 0x00:
                            return bytes([0x06, 0x00, 0x00, 0x04, 0x00, 0x01, 0x18, 0xC1]), _ok_sense()
                        if pg == 0x01:
                            return bytes([0x06, 0x01, 0x00, 0x06, 0x05]) + b"SL-1\x00", _ok_sense()
                        if pg == 0x18:
                            txt = b"Brownie Strip Film with G\x00"
                            return bytes([0x06, 0x18, 0x00, len(txt) + 1, len(txt)]) + txt, _ok_sense()
                        if pg == 0xC1:
                            return vpd_c1_fh869g[:alloc_len], _ok_sense()
                        return b"", SenseInfo(b"", 0x70, 0x05, 0x24, 0x00)
                    inq = bytearray(96)
                    inq[0] = 0x06
                    inq[8:16] = b"Nikon   "
                    inq[16:32] = b"LS-9000 ED      "
                    inq[32:36] = b"1.01"
                    return bytes(inq[:alloc_len]), _ok_sense()
                if op == 0x2A:
                    self.send_2a_calls.append(cdb[2])
                    return b"", SenseInfo(b"", 0x70, 0x05, 0x24, 0x00)
                if op == 0xE0:
                    if cdb[2] == 0xA0 and len(data_out) >= 9:
                        self.af_calls.append(struct.unpack(">II", data_out[1:9]))
                    return b"", _ok_sense()
                if op == 0xE1:
                    if cdb[2] == 0xC1 and alloc_len == 13:
                        return bytes.fromhex("00 00 00 00 F2 00 00 00 00 00 00 00 00"), _ok_sense()
                    return bytes(alloc_len), _ok_sense()
                if op == 0x24:
                    w = data_out[8:58]
                    wid = int(w[0])
                    x_res, y_res = struct.unpack_from(">HH", w, 2)
                    x_off, y_off, w_mud, h_mud = struct.unpack_from(">IIII", w, 6)
                    bpp = int(w[26])
                    scan_kind = int(w[42])
                    exp = struct.unpack_from(">I", w, 46)[0]
                    # Enforce real LS-9000 firmware constraints!
                    is_native_83 = (
                        self.allow_83_overview
                        and scan_kind == 0x02
                        and x_res == 83
                        and y_res == 83
                        and bpp == 16
                    )
                    if is_native_83:
                        if (x_off + w_mud) > 8964 or (y_off + h_mud) > 33228:
                            return b"", SenseInfo(b"", 0x70, 0x05, 0x26, 0x00)
                    else:
                        if x_res < 666 or y_res < 333 or bpp != 16 or scan_kind != 0x01:
                            return b"", SenseInfo(b"", 0x70, 0x05, 0x26, 0x00)
                        if (x_off + w_mud) > 8964 or (y_off + h_mud) > 33228 or h_mud > 13176:
                            return b"", SenseInfo(b"", 0x70, 0x05, 0x26, 0x00)
                    rec = {
                        "wid": wid, "x_res": x_res, "y_res": y_res,
                        "x_off": x_off, "y_off": y_off, "w_mud": w_mud, "h_mud": h_mud,
                        "bpp": bpp, "exp": exp, "w43": int(w[43]), "scan_kind": scan_kind,
                    }
                    self._windows[wid] = rec
                    self.set_window_calls.append(rec)
                    return b"", _ok_sense()
                if op == 0x25:
                    wid = int(cdb[5])
                    if wid == 9:
                        return b"", SenseInfo(b"", 0x70, 0x05, 0x24, 0x00)
                    rec = self._windows.get(wid, {"x_res": 4000, "y_res": 4000, "x_off": 0, "y_off": 0, "w_mud": 8964, "h_mud": 13176, "exp": 60000})
                    gw = bytearray(58)
                    gw[7] = 0x32
                    gw[8] = wid
                    struct.pack_into(">HH", gw, 10, rec["x_res"], rec["y_res"])
                    struct.pack_into(">IIII", gw, 14, rec["x_off"], rec["y_off"], rec["w_mud"], rec["h_mud"])
                    gw[33] = 0x05
                    gw[34] = 16
                    struct.pack_into(">I", gw, 54, rec["exp"])
                    return bytes(gw[:alloc_len]), _ok_sense()
                if op == 0x1B:
                    self._scan_wids = list(data_out)
                    self._cursor_y = 0
                    return b"", _ok_sense()
                if op == 0x28:
                    w1 = self._windows[1]
                    px = max(1, 4000 // w1["x_res"])
                    py = max(1, 4000 // w1["y_res"])
                    lw = max(2, w1["w_mud"] // px)
                    lh = max(2, w1["h_mud"] // py)
                    n_c = len(self._scan_wids)
                    line_b = n_c * lw * 2
                    n_lines = max(1, min(lh - self._cursor_y, alloc_len // max(1, line_b)))
                    # Simulate C-41 orange mask transmittance proportional to exposure
                    trans = {1: 0.14, 2: 0.055, 3: 0.045, 9: 0.55}
                    block = np.zeros((n_lines, n_c, lw), dtype=">u2")
                    for ci, wid in enumerate(self._scan_wids):
                        exp = self._windows.get(wid, {}).get("exp", 60000)
                        dn = 42000 if wid == 9 else int(min(65535, max(100, round(exp * trans[wid]))))
                        block[:, ci, :] = dn
                    self._cursor_y += n_lines
                    return block.tobytes()[:alloc_len], _ok_sense()
                return b"", _ok_sense()

        tr = _MockLS9000ScanTransport(allow_83_overview=True)
        sc = CoolscanScanner(transport=tr)

        # 1a. Native LS-9000 83x83 (scan_kind=0x02) single-pass full-holder overview with real AE
        ov = sc.scan_strip_overview(length_mm=202.0)
        self.assertEqual(tr.send_2a_calls, [])  # Zero 0x2A LUT/0x88/0x8F sent!
        self.assertEqual(ov.bit_depth, 16)
        self.assertEqual(ov.rgb.dtype, np.uint16)
        self.assertAlmostEqual(ov.w_mm, 53.5, delta=0.6)
        self.assertAlmostEqual(ov.h_mm, 202.0, delta=1.5)
        self.assertEqual(ov.dpi, 83)
        self.assertIsNotNone(ov.exposures)
        self.assertIsNotNone(sc._strip_overview_exposures)
        ov83_recs = [
            rec for rec in tr.set_window_calls
            if rec["wid"] == 1 and rec["scan_kind"] == 0x02 and rec["h_mud"] > 2000
        ]
        self.assertEqual(len(ov83_recs), 1)
        self.assertEqual((ov83_recs[0]["x_res"], ov83_recs[0]["y_res"]), (83, 83))
        # Verify C-41 orange mask balanced hardware AE (B & G > 1.5x R) and 83 DPI 5.82x gain normalization
        exps = sc._strip_overview_exposures
        assert exps is not None
        self.assertGreater(exps[2], exps[1] * 1.5)
        self.assertGreater(exps[3], exps[1] * 1.5)
        self.assertAlmostEqual(
            ov83_recs[0]["exp"],
            int(round(exps[1] / CoolscanScanner.LS9000_OVERVIEW83_GAIN)),
            delta=2,
        )
        # Verify AE probe used calibrated w43=0x02 (not high-gain w43=0x04)
        ae_recs = [
            rec for rec in tr.set_window_calls
            if rec["wid"] == 1 and rec["scan_kind"] == 0x01 and rec["y_res"] == 333 and rec["h_mud"] < 1000
        ]
        self.assertTrue(len(ae_recs) >= 1 and all(r["w43"] == 0x02 for r in ae_recs))

        # 1b. Fallback 666x333 3-pass non-vignetting overview when 83x83 is unavailable
        tr_fb = _MockLS9000ScanTransport(allow_83_overview=False)
        sc_fb = CoolscanScanner(transport=tr_fb)
        ov_fb = sc_fb.scan_strip_overview(length_mm=202.0)
        self.assertEqual(ov_fb.dpi, 120)
        self.assertAlmostEqual(ov_fb.h_mm, 202.0, delta=1.5)
        ov_tile_recs = [
            rec for rec in tr_fb.set_window_calls
            if rec["wid"] == 1 and rec["h_mud"] > 1000
        ]
        self.assertEqual(len(ov_tile_recs), 3)
        h_mms = [rec["h_mud"] * 25.4 / 4000.0 for rec in ov_tile_recs]
        self.assertLessEqual(h_mms[0], 81.0)
        self.assertLessEqual(h_mms[1], 63.5)
        self.assertLessEqual(h_mms[2], 63.5)
        ov_12 = (ov_tile_recs[0]["y_off"] + ov_tile_recs[0]["h_mud"] - ov_tile_recs[1]["y_off"]) * 25.4 / 4000.0
        ov_23 = (ov_tile_recs[1]["y_off"] + ov_tile_recs[1]["h_mud"] - ov_tile_recs[2]["y_off"]) * 25.4 / 4000.0
        self.assertAlmostEqual(ov_12, 2.0, delta=0.3)
        self.assertAlmostEqual(ov_23, 2.0, delta=0.3)
        self.assertEqual(ov_tile_recs[0]["w43"], 0x02)
        self.assertEqual(ov_tile_recs[1]["w43"], 0x04)
        self.assertEqual(ov_tile_recs[2]["w43"], 0x04)
        self.assertEqual(ov_tile_recs[0]["exp"], ov_tile_recs[1]["exp"])
        self.assertEqual(ov_tile_recs[1]["exp"], ov_tile_recs[2]["exp"])

        # Verify _merge_ls9000_overview_parts trims dark tail vignette and absorbs handover shift
        yy = np.linspace(0, 18.0, 220, dtype=np.float32)[:, None]
        xx = np.linspace(0, 12.0, 120, dtype=np.float32)[None, :]
        synth = np.clip((0.45 + 0.25 * np.sin(yy * 1.7 + np.cos(xx)) + 0.15 * np.cos(yy * 4.1 - xx)) * 40000, 4000, 55000).astype(np.uint16)
        synth_rgb = np.stack([synth, synth, synth], axis=-1)
        p1 = synth_rgb[:120].copy()
        p1[-10:] = 120  # Inject 10 dark vignette lines at tail of Pass 1
        p2 = synth_rgb[96:200].copy()  # True overlap is 24 lines (120 - 96), with 10 dark lines at tail
        merged_ov = CoolscanScanner._merge_ls9000_overview_parts([p1, p2], [26])
        self.assertEqual(merged_ov.shape[0], 200)
        self.assertGreater(float(merged_ov[90:130].mean(axis=(1, 2)).min()), 4000.0)

        # 2. calibrate_strip_y_offset returns (0.0, 1.0, 1) immediately on LS-9000
        cal_off, cal_conf, cal_f = sc.calibrate_strip_y_offset(ov)
        self.assertEqual((cal_off, cal_conf, cal_f), (0.0, 1.0, 1))

        # 3. Single-pass 6x9 frame at y=95mm with AF + RGB+IR + dpi clamp (400 -> 666) + 8-bit host conversion
        res16 = sc.scan_window(
            x_mm=0.0, y_mm=95.0, w_mm=56.0, h_mm=83.6, dpi=400, bit_depth=16,
            include_ir=True, autofocus_first=True, skip_ae=False,
        )
        self.assertEqual(res16.dpi, 666)
        self.assertEqual(res16.bit_depth, 16)
        self.assertEqual(res16.rgb.dtype, np.uint16)
        self.assertIsNotNone(res16.ir)
        self.assertEqual(res16.focus_pos, 242)
        self.assertEqual(len(tr.af_calls), 1)
        self.assertLessEqual(tr.af_calls[0][1], 12776)  # LS-9000 0xE0(0xA0) AF safely clamped inside Zone 0 (< 13176)
        self.assertEqual(tr.send_2a_calls, [])

        # 8-bit request still uses 16-bit hardware window and converts cleanly on host
        res8 = sc.scan_window(
            x_mm=0.0, y_mm=10.0, w_mm=53.5, h_mm=20.0, dpi=666, bit_depth=8,
            include_ir=False, autofocus_first=False, skip_ae=True,
        )
        self.assertEqual(res8.rgb.dtype, np.uint8)
        self.assertEqual(res8.bit_depth, 8)

        # Fast preview uses asymmetric 666x333 hardware readout and returns square 333 DPI (~2x faster)
        res_fast = sc.scan_window(
            x_mm=0.0, y_mm=10.0, w_mm=53.5, h_mm=58.5, dpi=666, bit_depth=16,
            include_ir=False, autofocus_first=False, skip_ae=True, fast_preview=True,
        )
        self.assertEqual(res_fast.dpi, 333)
        self.assertEqual(res_fast.bit_depth, 16)
        self.assertAlmostEqual(res_fast.w_mm, 53.5, delta=0.5)
        self.assertAlmostEqual(res_fast.h_mm, 58.5, delta=0.5)
        self.assertLess(abs(res_fast.width_px / max(1.0, res_fast.w_mm) - res_fast.height_px / max(1.0, res_fast.h_mm)), 0.3)

        # 4. Headless GUI LS-9000 holder presets & medium-format integration
        QApplication.instance() or QApplication(sys.argv)
        with tempfile.TemporaryDirectory() as td:
            ini = str(Path(td) / "ls9000_ui.ini")
            win = CoolscanMainWindow(
                initial_simulation=False,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini, QSettings.IniFormat),
            )
            try:
                win.real_scanner = sc
                snap = DiagnosticSnapshot(
                    usb=tr.summary,
                    identity=ScannerIdentity("Nikon", "LS-9000 ED", "1.01", b""),
                    ready_sense=_ok_sense(),
                    adapter=AdapterInfo("Brownie Strip Film with G", "FH-869G", "FH-869G", {}, 0x18, "SL-1"),
                    vendor_e1_reads={},
                )
                win._on_diagnostics_ready(snap)
                self.assertFalse(win._ls9000_preset_bar.isHidden())
                self.assertIn("FH-869G", win._lbl_ls9000_holder.text())
                self.assertIn("FH-869G", win.windowTitle())
                self.assertNotIn("SA-21", win.windowTitle())
                # Auto-applied 6x6 (3 cuts) for FH-869G with trimmed 53.5mm clean film height
                self.assertEqual(len(win._strip_canvas.frames), 3)
                self.assertAlmostEqual(win._strip_canvas.frames[0].height_mm, 53.5, places=1)

                # Test exposure-ratio compensation when color/exposure lock is toggled ON for a differently-exposed frame
                win._raw_strip_result = ov
                win._strip_locked_cal = {
                    "film_type": "color_negative",
                    "base_rgb_norm": [0.20, 0.15, 0.10],
                    "d_low": [0.05, 0.05, 0.05],
                    "d_high": [1.20, 1.20, 1.20],
                    "gamma_blend": [1.0, 1.0, 1.0],
                }
                win._set_lock_strip_color_checked(True)
                ov_exp = ov.exposures or {1: 100000, 2: 200000, 3: 200000}
                res_3x = ScanResult(
                    rgb=res16.rgb,
                    ir=None,
                    dpi=666,
                    bit_depth=16,
                    width_px=res16.width_px,
                    height_px=res16.height_px,
                    x_mm=0.0,
                    y_mm=10.0,
                    w_mm=53.5,
                    h_mm=56.5,
                    exposures={1: ov_exp[1] * 3, 2: ov_exp[2] * 2, 3: ov_exp[3] * 2},
                )
                eff_p = win._effective_frame_params(RenderParams(film_type="color_negative"), res=res_3x)
                assert eff_p.locked_calibration is not None
                self.assertAlmostEqual(eff_p.locked_calibration["base_rgb_norm"][0], 0.60, places=3)
                self.assertAlmostEqual(eff_p.locked_calibration["base_rgb_norm"][1], 0.30, places=3)
                self.assertAlmostEqual(eff_p.locked_calibration["base_rgb_norm"][2], 0.20, places=3)
                win._set_lock_strip_color_checked(False)

                # Test all holder presets including Stage 3 612/617 medium-format panoramas
                win._apply_ls9000_preset("mf_645")
                self.assertEqual(len(win._strip_canvas.frames), 4)
                win._apply_ls9000_preset("mf_67")
                self.assertEqual(len(win._strip_canvas.frames), 2)
                self.assertAlmostEqual(win._strip_canvas.frames[0].length_mm, 71.0, places=1)
                win._apply_ls9000_preset("mf_68")
                self.assertEqual(len(win._strip_canvas.frames), 2)
                win._apply_ls9000_preset("mf_69")
                self.assertEqual(len(win._strip_canvas.frames), 2)
                self.assertAlmostEqual(win._strip_canvas.frames[0].length_mm, 83.6, places=1)

                # Hasselblad P27 preset (56x24, pitch 27.2mm, 7 cuts equally spaced on FH-869G/S)
                win._apply_ls9000_preset("mf_p27")
                self.assertFalse(win._chk_panorama_mode.isChecked())
                self.assertEqual(len(win._strip_canvas.frames), 7)
                self.assertAlmostEqual(win._strip_canvas.frames[0].length_mm, 24.0, places=1)
                self.assertAlmostEqual(win._strip_canvas.frames[0].height_mm, 53.5, places=1)
                p27_pitches = [
                    round(win._strip_canvas.frames[i + 1].y_mm - win._strip_canvas.frames[i].y_mm, 2)
                    for i in range(6)
                ]
                self.assertTrue(all(abs(p - 27.2) < 0.05 for p in p27_pitches))

                win._apply_ls9000_preset("mf_612")
                self.assertTrue(win._chk_panorama_mode.isChecked())
                self.assertEqual(len(win._strip_canvas.frames), 1)
                self.assertAlmostEqual(win._strip_canvas.frames[0].length_mm, 114.0, places=1)
                self.assertAlmostEqual(win._strip_canvas.frames[0].height_mm, 53.5, places=1)

                win._apply_ls9000_preset("mf_617")
                self.assertTrue(win._chk_panorama_mode.isChecked())
                self.assertEqual(len(win._strip_canvas.frames), 1)
                self.assertAlmostEqual(win._strip_canvas.frames[0].length_mm, 174.5, places=1)
                self.assertAlmostEqual(win._strip_canvas.frames[0].height_mm, 53.5, places=1)

                # FH-835S 35mm dual-row (up to 12 cuts, 2 rows across 56.9mm width)
                win._strip_len_mm = 232.0
                win._apply_ls9000_preset("fh835s_12")
                self.assertEqual(len(win._strip_canvas.frames), 12)
                row_xs = sorted({round(f.x_mm, 1) for f in win._strip_canvas.frames})
                self.assertEqual(len(row_xs), 2)

                # FH-835M 5 slides (real-hardware 255mm span, 54.1mm pitch)
                win._strip_len_mm = 255.0
                win._apply_ls9000_preset("fh835m_5")
                self.assertEqual(len(win._strip_canvas.frames), 5)

                # Switching to 35mm simulator cleanly hides LS-9000 preset bar
                win._chk_sim.setChecked(True)
                self.assertTrue(win._ls9000_preset_bar.isHidden())
            finally:
                win._export_worker.stop()
                win._export_worker.wait(5000)
                win._preview_worker.stop()
                win._preview_worker.wait(5000)
                win.close()

    def test_relayout_button_click_and_small_border_resize_stationary_overlay(self) -> None:
        def _pm_to_rgb(pm) -> np.ndarray:
            img = pm.toImage().convertToFormat(4)  # QImage.Format_RGB32
            ptr = img.bits()
            ptr.setsize(img.byteCount())
            arr = np.frombuffer(ptr, dtype=np.uint8).reshape(img.height(), img.width(), 4)
            return arr[:, :, [2, 1, 0]].copy()

        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "relayout_and_resize.ini")
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                # Wait for initial simulation strip overview worker to finish so controls are enabled
                deadline = time.monotonic() + 5.0
                while win._is_busy and time.monotonic() < deadline:
                    QCoreApplication.processEvents()
                    time.sleep(0.01)
                self.assertFalse(win._is_busy)
                self.assertTrue(win._btn_relayout.isEnabled())

                # 1) Relayout button click() must preserve frame count (not collapse to 1 via clicked(bool=False))
                win._apply_preset(6, reset_offset=True)
                self.assertEqual(len(win._strip_canvas.frames), 6)
                win._spin_offset.setValue(2.0)
                win._spin_pitch.setValue(37.5)
                win._spin_flen.setValue(36.0)
                win._btn_relayout.click()
                QCoreApplication.processEvents()

                self.assertEqual(len(win._strip_canvas.frames), 6)
                for i in range(5):
                    self.assertAlmostEqual(
                        win._strip_canvas.frames[i + 1].y_mm - win._strip_canvas.frames[i].y_mm,
                        37.5,
                        places=2,
                    )

                # Explicit count_override still works when passed as keyword argument
                win._on_relayout_clicked(count_override=4)
                self.assertEqual(len(win._strip_canvas.frames), 4)

                # 2) Small border resize / move on a previewed cut must NOT stretch the high-res preview
                win._chk_lock_strip_color.setChecked(False)
                h_mm = 232.0
                n_y, n_x = 464, 100  # 2.0 px/mm along Y, ~4.0 px/mm across strip height
                # Build synthetic overview with vertical gradient across film height (x_mm):
                # top (small x_mm) is dense (bright positive), bottom (large x_mm) is thin (dark positive)
                ov_rgb = np.zeros((n_y, n_x, 3), dtype=np.uint8)
                x_grad = np.linspace(0.32, 0.04, n_x, dtype=np.float32)[None, :]
                ov_val = np.clip(220.0 * np.power(10.0, -x_grad), 15.0, 240.0).astype(np.uint8)
                ov_rgb[:, :, :] = ov_val[:, :, None]
                ov_res = ScanResult(
                    rgb=ov_rgb, ir=None, dpi=100, bit_depth=8,
                    width_px=n_x, height_px=n_y, x_mm=0.0, y_mm=0.0, w_mm=25.06, h_mm=h_mm,
                )
                win._on_strip_ready(ov_res)

                f1_box = win._strip_canvas.frames[0]
                orig_geom = (f1_box.x_mm, f1_box.y_mm, f1_box.height_mm, f1_box.length_mm)
                f1_h_px, f1_w_px = 160, 100
                f1_raw = np.zeros((f1_h_px, f1_w_px, 3), dtype=np.uint16)
                x_grad_hi = np.linspace(0.32, 0.04, f1_w_px, dtype=np.float32)[None, :]
                hi_val = np.clip(60000.0 * np.power(10.0, -x_grad_hi), 2000.0, 64000.0).astype(np.uint16)
                f1_raw[:, :, :] = hi_val[:, :, None]
                f1_res = ScanResult(
                    rgb=f1_raw, ir=None, dpi=400, bit_depth=16,
                    width_px=f1_w_px, height_px=f1_h_px,
                    x_mm=f1_box.x_mm, y_mm=f1_box.y_mm, w_mm=f1_box.height_mm, h_mm=f1_box.length_mm,
                )
                win._on_frame_previewed(1, f1_res, req_length_mm=f1_box.length_mm)

                assert win._strip_landscape_raw is not None
                ls_h, ls_w = win._strip_landscape_raw.shape[:2]
                c0 = int(round(f1_box.y_mm / h_mm * ls_w))
                c1 = int(round(f1_box.end_mm() / h_mm * ls_w))

                # Exact match -> high-res uint16 patch
                exact_patch = win._get_strip_cut_raw_patch(
                    f1_box, win._strip_landscape_raw, 0, ls_h, c0, c1
                )
                self.assertEqual(exact_patch.dtype, np.uint16)

                # Small bottom-border drag up by 1.5 mm (within old 2.5 mm tolerance) -> stationary uint8 overview
                try:
                    f1_box.height_mm = round(orig_geom[2] - 1.5, 2)
                    r1_shrunk = int(round((f1_box.x_mm + f1_box.height_mm) / win._strip_height_mm * ls_h))
                    shrunk_patch = win._get_strip_cut_raw_patch(
                        f1_box, win._strip_landscape_raw, 0, r1_shrunk, c0, c1
                    )
                    self.assertEqual(shrunk_patch.dtype, np.uint8)

                    # Also verify rendered strip pixels inside the shrunk box match the stationary overview slice
                    # rather than pulling the darker bottom edge upward
                    win._apply_strip_frame_overlays()
                    rendered = _pm_to_rgb(win._strip_canvas._pixmap)
                    top_band_mean = float(rendered[: r1_shrunk // 3, c0 + 2 : c1 - 2].mean())
                    bot_band_mean = float(rendered[(2 * r1_shrunk) // 3 : r1_shrunk, c0 + 2 : c1 - 2].mean())
                    self.assertGreater(top_band_mean - bot_band_mean, 40.0)

                    # Small x_mm, y_mm, length_mm adjustments also fall back to uint8 overview
                    f1_box.height_mm = orig_geom[2]
                    f1_box.x_mm = round(orig_geom[0] + 0.5, 2)
                    self.assertEqual(
                        win._get_strip_cut_raw_patch(f1_box, win._strip_landscape_raw, 2, ls_h, c0, c1).dtype,
                        np.uint8,
                    )
                    f1_box.x_mm = orig_geom[0]
                    f1_box.y_mm = round(orig_geom[1] + 1.0, 2)
                    self.assertEqual(
                        win._get_strip_cut_raw_patch(f1_box, win._strip_landscape_raw, 0, ls_h, c0 + 2, c1 + 2).dtype,
                        np.uint8,
                    )
                    f1_box.y_mm = orig_geom[1]
                    f1_box.length_mm = round(orig_geom[3] - 1.2, 2)
                    self.assertEqual(
                        win._get_strip_cut_raw_patch(f1_box, win._strip_landscape_raw, 0, ls_h, c0, c1 - 2).dtype,
                        np.uint8,
                    )
                finally:
                    f1_box.x_mm, f1_box.y_mm, f1_box.height_mm, f1_box.length_mm = orig_geom

                # Restoring exact geometry resumes using high-res uint16 patch
                restored_patch = win._get_strip_cut_raw_patch(
                    f1_box, win._strip_landscape_raw, 0, ls_h, c0, c1
                )
                self.assertEqual(restored_patch.dtype, np.uint16)
            finally:
                win._export_worker.stop()
                win._export_worker.wait(5000)
                win._preview_worker.stop()
                win._preview_worker.wait(5000)
                win.close()

    def test_ls9000_stage3_medium_format_612_and_617_panorama(self) -> None:
        from coolscan.panorama import choose_panorama_overlap_ratios, plan_panorama_tiles_mm

        # 1. Tile planner invariants for 612 (2 tiles: 66~70mm, overlap 20~24mm) and 617 (3 tiles: 68~72mm, overlap 16~22mm)
        for length_612 in (112.0, 114.0):
            t_ov, m_ov = choose_panorama_overlap_ratios(length_612, 72.0)
            plans_612 = plan_panorama_tiles_mm(4.0, length_612, 72.0, target_overlap_ratio=t_ov, min_overlap_ratio=m_ov)
            self.assertEqual(len(plans_612), 2)
            self.assertTrue(all(65.0 <= p.req_h_mm <= 71.0 for p in plans_612))
            self.assertGreaterEqual(plans_612[1].expected_overlap_prev_mm, 20.0)
            self.assertLessEqual(plans_612[1].expected_overlap_prev_mm, 24.0)

        for length_617 in (168.0, 170.0, 172.0):
            t_ov, m_ov = choose_panorama_overlap_ratios(length_617, 72.0)
            plans_617 = plan_panorama_tiles_mm(6.0, length_617, 72.0, target_overlap_ratio=t_ov, min_overlap_ratio=m_ov)
            self.assertEqual(len(plans_617), 3)
            self.assertTrue(all(68.0 <= p.req_h_mm <= 72.0 for p in plans_617))
            for p in plans_617[1:]:
                self.assertGreaterEqual(p.expected_overlap_prev_mm, 16.0)
                self.assertLessEqual(p.expected_overlap_prev_mm, 22.0)

        # 2. Full CoolscanScanner._scan_panorama_tiled end-to-end 16-bit RGB+IR stitch with locked hardware AE
        vpd_c1_fh869g = bytes.fromhex(
            "06 C1 00 57 01 00 3B 00 0F 00 00 01 00 01 01 18 42 12 0F A0 0F A0 02 9A "
            "00 00 23 03 00 00 00 00 00 00 00 00 00 00 23 04 0F A0 0F A0 01 4D 00 00 "
            "81 CB 00 00 00 00 00 00 00 00 00 00 33 78 00 00 00 00 00 00 00 00 00 53 "
            "00 53 01 01 00 00 01 C2 00 00 10 27 10 0C 03 00 53 00 1B"
        )

        # Build a rich 666 DPI synthetic medium-format 185mm strip (56.92 x 185mm) for exact 2D registration check
        # px=6 -> real_dpi = 666; 185mm -> 4855 lines; width = 1494 px -> downsample test to 666 DPI
        # Use deterministic 2D multi-frequency texture + dust marks on IR
        strip_w = 1494
        strip_h = 4900
        rng = np.random.default_rng(9000)
        yy = np.linspace(0.0, 28.0, strip_h, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 14.0, strip_w, dtype=np.float32)[None, :]
        tex = (
            0.50
            + 0.18 * np.sin(yy * 1.9 + np.cos(xx * 1.3))
            + 0.14 * np.cos(yy * 3.7 - xx * 2.1)
            + 0.10 * np.sin(yy * 7.3 + xx * 5.9)
        )
        # Add fine textured patches so NCC has sharp unique peaks everywhere
        noise_low = rng.normal(0.0, 0.05, size=(strip_h // 8 + 1, strip_w // 8 + 1)).astype(np.float32)
        noise_up = np.repeat(np.repeat(noise_low, 8, axis=0), 8, axis=1)[:strip_h, :strip_w]
        tex = np.clip(tex + noise_up, 0.12, 0.88)

        synth_rgb = np.stack([
            np.clip(tex * 48000.0 + 4000.0, 1000, 62000),
            np.clip((tex * 0.82 + 0.08) * 44000.0 + 3000.0, 1000, 62000),
            np.clip((tex * 0.74 + 0.10) * 40000.0 + 2500.0, 1000, 62000),
        ], axis=-1).astype(np.uint16)
        synth_ir = np.clip((0.75 + 0.15 * np.sin(yy * 2.3 + xx * 1.7)) * 50000.0, 5000, 60000).astype(np.uint16)

        class _MockLS9000PanoTransport(ScannerTransport):
            def __init__(self) -> None:
                super().__init__()
                self.summary = DeviceSummary(
                    device_path=r"\\.\Scanner0",
                    bus_type="firewire",
                    model_name="Super Coolscan 9000 ED (LS-9000)",
                    product_code="LS-9000",
                    revision="1.01",
                )
                self._open = True
                self._windows: dict[int, dict] = {}
                self._scan_wids: list[int] = []
                self._cursor_y = 0
                self.tile_scans: list[dict] = []

            @property
            def is_open(self) -> bool:
                return self._open

            def open(self) -> DeviceSummary:
                self._open = True
                return self.summary

            def close(self) -> None:
                self._open = False

            def set_timeouts(self, read_s: int, write_s: int, event_s: int = 5) -> None:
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
                if op in (0x00, 0x15, 0x16, 0x17, 0xC0, 0xC1, 0xE0):
                    return b"", _ok_sense()
                if op == 0xE1:
                    return bytes(alloc_len), _ok_sense()
                if op == 0x2A:
                    return b"", SenseInfo(b"", 0x70, 0x05, 0x24, 0x00)
                if op == 0x12:
                    if cdb[1] & 0x01:
                        pg = cdb[2]
                        if pg == 0x00:
                            return bytes([0x06, 0x00, 0x00, 0x04, 0x00, 0x01, 0x18, 0xC1]), _ok_sense()
                        if pg == 0x01:
                            return bytes([0x06, 0x01, 0x00, 0x06, 0x05]) + b"SL-1\x00", _ok_sense()
                        if pg == 0x18:
                            txt = b"Brownie Strip Film with G\x00"
                            return bytes([0x06, 0x18, 0x00, len(txt) + 1, len(txt)]) + txt, _ok_sense()
                        if pg == 0xC1:
                            return vpd_c1_fh869g[:alloc_len], _ok_sense()
                        return b"", SenseInfo(b"", 0x70, 0x05, 0x24, 0x00)
                    inq = bytearray(96)
                    inq[0] = 0x06
                    inq[8:16] = b"Nikon   "
                    inq[16:32] = b"LS-9000 ED      "
                    inq[32:36] = b"1.01"
                    return bytes(inq[:alloc_len]), _ok_sense()
                if op == 0x24:
                    w = data_out[8:58]
                    wid = int(w[0])
                    x_res, y_res = struct.unpack_from(">HH", w, 2)
                    x_off, y_off, w_mud, h_mud = struct.unpack_from(">IIII", w, 6)
                    exp = struct.unpack_from(">I", w, 46)[0]
                    self._windows[wid] = {
                        "x_res": x_res, "y_res": y_res,
                        "x_off": x_off, "y_off": y_off, "w_mud": w_mud, "h_mud": h_mud, "exp": exp,
                    }
                    return b"", _ok_sense()
                if op == 0x25:
                    wid = int(cdb[5])
                    rec = self._windows.get(wid, {"x_res": 666, "y_res": 666, "x_off": 0, "y_off": 0, "w_mud": 8964, "h_mud": 1000, "exp": 60000})
                    gw = bytearray(58)
                    gw[7] = 0x32
                    gw[8] = wid
                    struct.pack_into(">HH", gw, 10, rec["x_res"], rec["y_res"])
                    struct.pack_into(">IIII", gw, 14, rec["x_off"], rec["y_off"], rec["w_mud"], rec["h_mud"])
                    gw[33] = 0x05
                    gw[34] = 16
                    struct.pack_into(">I", gw, 54, rec["exp"])
                    return bytes(gw[:alloc_len]), _ok_sense()
                if op == 0x1B:
                    self._scan_wids = list(data_out)
                    self._cursor_y = 0
                    w1 = self._windows[1]
                    if w1["h_mud"] > 2000:
                        self.tile_scans.append({
                            "y_off_mud": w1["y_off"],
                            "h_mud": w1["h_mud"],
                            "exps": {wid: self._windows[wid]["exp"] for wid in (1, 2, 3)},
                        })
                    return b"", _ok_sense()
                if op == 0x28:
                    w1 = self._windows[1]
                    px = max(1, 4000 // w1["x_res"])
                    py = max(1, 4000 // w1["y_res"])
                    lw = max(2, w1["w_mud"] // px)
                    lh = max(2, w1["h_mud"] // py)
                    n_c = len(self._scan_wids)
                    line_b = n_c * lw * 2
                    n_lines = max(1, min(lh - self._cursor_y, alloc_len // max(1, line_b)))
                    # Map MUD coordinates to synthetic 666 DPI strip (px_ref = 6)
                    y_ref0 = (w1["y_off"] + self._cursor_y * py) // 6
                    y_step = max(1, py // 6)
                    ys = np.clip(y_ref0 + np.arange(n_lines) * y_step, 0, strip_h - 1)
                    x_ref0 = w1["x_off"] // 6
                    xs = np.clip(x_ref0 + np.arange(lw), 0, strip_w - 1)
                    block = np.zeros((n_lines, n_c, lw), dtype=">u2")
                    # Notice scanner mirrors X on readout (scanner reverses axis=-1 when unpacking)
                    for ci, wid in enumerate(self._scan_wids):
                        if wid in (1, 2, 3):
                            patch = synth_rgb[np.ix_(ys, xs)][:, :, wid - 1]
                            block[:, ci, :] = patch[:, ::-1]
                        elif wid == 9:
                            block[:, ci, :] = synth_ir[np.ix_(ys, xs)][:, ::-1]
                    self._cursor_y += n_lines
                    return block.tobytes()[:alloc_len], _ok_sense()
                return b"", _ok_sense()

        # Test 612 (2 tiles, RGB+IR, locked AE)
        tr612 = _MockLS9000PanoTransport()
        sc612 = CoolscanScanner(transport=tr612)
        res612 = sc612.scan_window(
            x_mm=0.5, y_mm=6.0, w_mm=56.0, h_mm=114.0,
            dpi=666, bit_depth=16, include_ir=True, skip_ae=False,
        )
        self.assertEqual(len(tr612.tile_scans), 2)
        # Hardware AE locked identically across Tile 1 and Tile 2
        self.assertEqual(tr612.tile_scans[0]["exps"], tr612.tile_scans[1]["exps"])
        self.assertIsNotNone(res612.ir)
        self.assertEqual(res612.bit_depth, 16)
        self.assertAlmostEqual(res612.h_mm, 114.0, delta=1.5)
        self.assertAlmostEqual(res612.w_mm, 56.0, delta=0.5)

        # Test 617 (3 tiles, RGB+IR, strip-locked AE via skip_ae=True)
        tr617 = _MockLS9000PanoTransport()
        sc617 = CoolscanScanner(transport=tr617)
        sc617._strip_overview_exposures = {1: 180000, 2: 260000, 3: 290000}
        res617 = sc617.scan_window(
            x_mm=0.5, y_mm=6.0, w_mm=56.0, h_mm=170.0,
            dpi=666, bit_depth=16, include_ir=True, skip_ae=True,
        )
        self.assertEqual(len(tr617.tile_scans), 3)
        for ti, t in enumerate(tr617.tile_scans):
            self.assertEqual(t["exps"], {1: 180000, 2: 260000, 3: 290000})
            cap_mm = 74.5 if ti == 0 else 63.5
            self.assertLessEqual(t["h_mud"] * 25.4 / 4000.0, cap_mm)
        self.assertIsNotNone(res617.ir)
        self.assertEqual(res617.bit_depth, 16)
        self.assertAlmostEqual(res617.h_mm, 170.0, delta=2.0)
        self.assertAlmostEqual(res617.w_mm, 56.0, delta=0.5)

        # Test 617 fast_preview=True uses 666x333 hardware readout -> square 333 DPI (~2x faster)
        tr617_fast = _MockLS9000PanoTransport()
        sc617_fast = CoolscanScanner(transport=tr617_fast)
        sc617_fast._strip_overview_exposures = {1: 180000, 2: 260000, 3: 290000}
        res617_fast = sc617_fast.scan_window(
            x_mm=0.0, y_mm=6.0, w_mm=53.5, h_mm=174.5,
            dpi=666, bit_depth=16, include_ir=False, skip_ae=True, fast_preview=True,
        )
        self.assertEqual(res617_fast.dpi, 333)
        self.assertEqual(res617_fast.tile_count, 3)
        self.assertLessEqual(tr617_fast.tile_scans[0]["h_mud"] * 25.4 / 4000.0, 74.5)
        self.assertLessEqual(tr617_fast.tile_scans[1]["h_mud"] * 25.4 / 4000.0, 63.5)
        self.assertLessEqual(tr617_fast.tile_scans[2]["h_mud"] * 25.4 / 4000.0, 63.5)
        self.assertIsNone(res617_fast.ir)
        self.assertAlmostEqual(res617_fast.h_mm, 174.5, delta=2.0)
        self.assertAlmostEqual(res617_fast.w_mm, 53.5, delta=0.5)
        self.assertLess(abs(res617_fast.width_px / max(1.0, res617_fast.w_mm) - res617_fast.height_px / max(1.0, res617_fast.h_mm)), 0.3)

    def test_ir_global_noise_normalization_sharpness_default_and_shadow_toe(self) -> None:
        from coolscan.processing import _filmic_shadow_toe, apply_unsharp_mask

        # 1) IR global noise-floor normalization (LS-5000 elevated IR noise vs LS-50 low noise)
        H, W = 600, 900
        rng = np.random.default_rng(1234)
        rgb_base = np.full((H, W, 3), 26000, dtype=np.uint16)

        # High global IR noise (noise_base_abs ~ 0.0095) + real horizontal scratch + real dust blob
        noise_hi = rng.normal(0.0, 0.020, size=(H, W)).astype(np.float32)
        ir_d_hi = np.clip(0.015 + noise_hi, 0.0, 0.5)
        ir_d_hi[240:242, 180:400] += 0.14  # real horizontal scratch
        ir_d_hi[380:385, 520:525] += 0.30  # real dust blob
        ir_hi = np.clip(np.round(48000.0 * np.power(10.0, -ir_d_hi)), 100, 65000).astype(np.uint16)

        an_hi = prepare_ir_analysis(rgb_base, ir_hi, dpi=4000, film_type="color_negative")
        self.assertGreater(an_hi["meta"]["noise_global_damp"], 1.5)

        _, mask_55, st_55 = restore_from_ir_analysis(rgb_base, an_hi, sensitivity=0.55)
        _, mask_100, st_100 = restore_from_ir_analysis(rgb_base, an_hi, sensitivity=1.00)
        self.assertIsNone(st_55["diag"]["skipped_reason"])
        self.assertIsNone(st_100["diag"]["skipped_reason"])
        self.assertLess(st_55["diag"]["defect_ratio"], 0.02)
        self.assertLess(st_100["diag"]["defect_ratio"], 0.08)
        assert mask_55 is not None and mask_100 is not None
        self.assertTrue(np.any(mask_55[236:246, 220:360] > 0))
        self.assertTrue(np.any(mask_55[377:388, 517:528] > 0))
        self.assertTrue(np.any(mask_100[236:246, 220:360] > 0))
        self.assertTrue(np.any(mask_100[377:388, 517:528] > 0))

        # Low-noise LS-50-like IR frame keeps global_damp == 1.0
        noise_lo = rng.normal(0.0, 0.004, size=(H, W)).astype(np.float32)
        ir_lo = np.clip(np.round(30000.0 * np.power(10.0, -np.clip(0.01 + noise_lo, 0.0, 0.5))), 100, 65000).astype(
            np.uint16
        )
        an_lo = prepare_ir_analysis(rgb_base, ir_lo, dpi=4000, film_type="color_negative")
        self.assertEqual(an_lo["meta"]["noise_global_damp"], 1.0)

        # 2) Default sharpness == 0.0 and upgraded USM coring
        self.assertEqual(RenderParams().sharpness, 0.0)
        flat_noise = (0.5 + rng.uniform(-0.008, 0.008, size=(120, 120, 3))).astype(np.float32)
        flat_usm = apply_unsharp_mask(flat_noise, amount=0.40, in_place=False)
        self.assertLessEqual(float(np.max(np.abs(flat_usm - flat_noise))), 1e-5)

        step_edge = np.full((120, 120, 3), 0.25, dtype=np.float32)
        step_edge[:, 60:, :] = 0.75
        edge_usm = apply_unsharp_mask(step_edge, amount=0.40, in_place=False)
        self.assertGreater(float(np.max(np.abs(edge_usm - step_edge))), 0.05)

        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "sharp_default.ini")
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                self.assertEqual(win._sld_sharp.value(), 0)
                self.assertEqual(win._lbl_sharp.text(), "0.00")
            finally:
                win._export_worker.stop()
                win._export_worker.wait(5000)
                win._preview_worker.stop()
                win._preview_worker.wait(5000)
                win.close()

        # 3) Filmic shadow toe monotonicity & gap-excluded strip calibration
        grid = np.linspace(0.0, 1.0, 101, dtype=np.float32)
        toe_vals = _filmic_shadow_toe(grid, toe_knee=0.36, toe_strength=0.32)
        self.assertEqual(float(toe_vals[0]), 0.0)
        self.assertEqual(float(toe_vals[-1]), 1.0)
        self.assertTrue(np.all(np.diff(toe_vals) >= 0.0))
        self.assertLess(float(_filmic_shadow_toe(np.array([0.10], dtype=np.float32))[0]), 0.09)
        self.assertAlmostEqual(float(_filmic_shadow_toe(np.array([0.50], dtype=np.float32))[0]), 0.50, places=6)

        base_true = np.array([0.86, 0.62, 0.42], dtype=np.float32)
        yy, xx = np.mgrid[0:96, 0:96].astype(np.float32)
        grad = 0.5 + 0.5 * np.sin(yy * 0.11) * np.cos(xx * 0.13)
        d_frame = np.stack([0.18 + 0.45 * grad, 0.16 + 0.42 * grad, 0.15 + 0.40 * grad], axis=-1)
        frame_u16 = np.clip(np.round(base_true[None, None, :] * np.power(10.0, -d_frame) * 65535.0), 1, 65535).astype(
            np.uint16
        )
        border_u16 = np.clip(np.round(base_true[None, None, :] * np.ones((96, 36, 3)) * 65535.0), 1, 65535).astype(
            np.uint16
        )
        strip_with_gaps = np.concatenate([border_u16, frame_u16, border_u16, frame_u16, border_u16], axis=1)
        cal = extract_strip_calibration(strip_with_gaps, film_type="color_negative")
        self.assertTrue(np.allclose(cal["base_rgb_norm"], base_true, atol=0.02))
        self.assertGreater(min(cal["d_low"]), 0.12)

    def test_ls50_overview_d87_handshake_and_no_blind_retry_on_fatal_error(self) -> None:
        from coolscan.sense_codes import decode_sense

        class _D87HandshakeMock(_MockCoolscanTransport):
            def __init__(self, fail_sense: Optional[bytes] = None) -> None:
                super().__init__(product="LS-50 ED", bcd_device=0x0102)
                self._fail_sense = fail_sense
                self._kind2_scan_calls = 0

            def execute_cdb(
                self,
                cdb: bytes,
                direction: int = ScannerTransport.DIR_NONE,
                data_out: bytes = b"",
                alloc_len: int = 0,
                chunk_size: int = 65536,
            ) -> tuple[bytes, SenseInfo]:
                op = cdb[0]
                if op == 0x1B:
                    w1 = self._active_windows.get(1, {})
                    if w1.get("scan_kind") == 0x02:
                        self.cdbs.append((op, cdb, data_out))
                        self._kind2_scan_calls += 1
                        if self._fail_sense is not None:
                            return b"", decode_sense(self._fail_sense)
                        if self._kind2_scan_calls == 1:
                            return b"", decode_sense(b"\x00\x09\x80\x06")
                        if self._kind2_scan_calls == 2:
                            return b"", decode_sense(b"\x00\x09\x80\x01")
                        self._last_scan_windows = list(data_out)
                        self._read_cursor_y = 0
                        return b"", _ok_sense()
                if op == 0x28:
                    if cdb[2] == 0x87:
                        self.cdbs.append((op, cdb, data_out))
                        return bytes(alloc_len), _ok_sense()
                    w1 = self._active_windows.get(1, {})
                    if w1.get("scan_kind") == 0x02:
                        self.cdbs.append((op, cdb, data_out))
                        n_lines = max(1, alloc_len // 1024)
                        raw = bytearray(n_lines * 1024)
                        for r in range(n_lines):
                            vals = np.full((3, 96), 4000, dtype=">u2").tobytes()
                            raw[r * 1024 + 6 : r * 1024 + 6 + len(vals)] = vals
                        return bytes(raw[:alloc_len]), _ok_sense()
                return super().execute_cdb(
                    cdb, direction=direction, data_out=data_out, alloc_len=alloc_len, chunk_size=chunk_size
                )

        # 1) Normal LS-50 handshake: 0x09/80/06 -> 0x09/80/01 -> 0x28/0x87 -> 2nd SCAN OK
        t_ok = _D87HandshakeMock()
        sc_ok = CoolscanScanner(transport=t_ok)
        res = sc_ok.scan_strip_overview(prepend_lead=False)
        self.assertEqual(res.dpi, 97)
        self.assertFalse(res.film_ejected_after_overview)
        self.assertEqual(t_ok._kind2_scan_calls, 3)

        # 2) Fatal error (0x02/3A/00 or 0x03/53/00) must NOT trigger blind 2nd SCAN or 0x28/0x87
        for err_bytes in (b"\x00\x02\x3A\x00", b"\x00\x03\x53\x00"):
            t_err = _D87HandshakeMock(fail_sense=err_bytes)
            sc_err = CoolscanScanner(transport=t_err)
            # Slot fallback will also see 0x02/3A/00 or proceed on slot 0; override _scan_single_tile to stop cleanly
            with unittest.mock.patch.object(
                sc_err, "_scan_single_tile", side_effect=CoolscanScanner.ScannerSenseError(decode_sense(err_bytes), "err")
            ):
                with self.assertRaises(CoolscanScanner.ScannerSenseError):
                    sc_err.scan_strip_overview(prepend_lead=False)
            self.assertEqual(t_err._kind2_scan_calls, 1)
            d87_ops = [cdb for op, cdb, _ in t_err.cdbs if op == 0x28 and cdb[2] == 0x87]
            self.assertEqual(len(d87_ops), 0)

    def test_ls50_overview_b4_off_detects_self_eject_and_skips_lead_probe(self) -> None:
        from coolscan.sense_codes import decode_sense

        class _B4SelfEjectMock(_MockCoolscanTransport):
            def __init__(self) -> None:
                super().__init__(product="LS-50 ED", bcd_device=0x0102)
                self._b4_off_seen = False

            def execute_cdb(
                self,
                cdb: bytes,
                direction: int = ScannerTransport.DIR_NONE,
                data_out: bytes = b"",
                alloc_len: int = 0,
                chunk_size: int = 65536,
            ) -> tuple[bytes, SenseInfo]:
                op = cdb[0]
                if op == 0xE0 and len(cdb) > 2 and cdb[2] == 0xB4 and data_out == bytes(9):
                    self._b4_off_seen = True
                    return super().execute_cdb(cdb, direction=direction, data_out=data_out, alloc_len=alloc_len, chunk_size=chunk_size)
                if op == 0x00 and self._b4_off_seen:
                    self.cdbs.append((op, cdb, data_out))
                    return b"", decode_sense(b"\x00\x02\x3A\x00")
                if op == 0x28:
                    if cdb[2] == 0x87:
                        self.cdbs.append((op, cdb, data_out))
                        return bytes(alloc_len), _ok_sense()
                    w1 = self._active_windows.get(1, {})
                    if w1.get("scan_kind") == 0x02:
                        self.cdbs.append((op, cdb, data_out))
                        n_lines = max(1, alloc_len // 1024)
                        raw = bytearray(n_lines * 1024)
                        for r in range(n_lines):
                            vals = np.full((3, 96), 4500, dtype=">u2").tobytes()
                            raw[r * 1024 + 6 : r * 1024 + 6 + len(vals)] = vals
                        return bytes(raw[:alloc_len]), _ok_sense()
                return super().execute_cdb(
                    cdb, direction=direction, data_out=data_out, alloc_len=alloc_len, chunk_size=chunk_size
                )

        t = _B4SelfEjectMock()
        sc = CoolscanScanner(transport=t)
        prog_msgs: list[tuple[float, str]] = []
        debug_events: list[tuple[str, dict]] = []
        orig_log = sc._log_debug

        def _cap_log(func_name: str, details: dict) -> None:
            debug_events.append((func_name, dict(details)))
            orig_log(func_name, details)

        with unittest.mock.patch.object(sc, "_log_debug", side_effect=_cap_log), \
             unittest.mock.patch.object(sc, "_prepend_overview_leading_edge", wraps=sc._prepend_overview_leading_edge) as spy_lead:
            res = sc.scan_strip_overview(
                prepend_lead=True,
                progress_cb=lambda f, m: prog_msgs.append((f, m)),
            )

        self.assertTrue(res.film_ejected_after_overview)
        spy_lead.assert_not_called()
        self.assertTrue(any("필름 원점 복귀 대기 중..." in m for _, m in prog_msgs))
        b4_off_logs = [d for name, d in debug_events if name == "scan_strip_overview_b4_off"]
        self.assertEqual(len(b4_off_logs), 1)
        self.assertTrue(b4_off_logs[0]["ejected"])
        self.assertIn("0x02/3A/00", b4_off_logs[0]["post_tur"])

    def test_overview_use_continuous_false_uses_slot_fallback_all_models(self) -> None:
        for product in ("LS-50 ED", "LS-4000 ED", "LS-5000 ED"):
            t = _MockCoolscanTransport(product=product)
            sc = CoolscanScanner(transport=t)
            res = sc.scan_strip_overview(prepend_lead=False, use_continuous=False)
            self.assertGreater(res.height_px, 0)
            self.assertFalse(res.film_ejected_after_overview)
            b4_ops = [cdb for op, cdb, _ in t.cdbs if op == 0xE0 and len(cdb) > 2 and cdb[2] == 0xB4]
            self.assertEqual(len(b4_ops), 0, f"{product} should not issue 0xE0/0xB4 when use_continuous=False")
            kind1_wins = [w for w in t.set_window_calls if w["scan_kind"] == 0x01]
            self.assertGreaterEqual(len(kind1_wins), 3, f"{product} should run slot-based scan_kind=0x01 preview")

    def test_gui_strip_overview_never_calls_eject_and_handles_self_eject(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "self_eject.ini")
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                self.assertLessEqual(win.minimumSizeHint().width(), 1340)
                self.assertFalse(win._chk_safe_slot_preview.isChecked())
                win._chk_auto_eject.setChecked(True)
                win._chk_safe_slot_preview.setChecked(True)
                win._save_settings()

                with unittest.mock.patch.object(win, "_start_worker") as spy_worker:
                    win._on_worker_finished("strip_overview", True, "통스트립 프리뷰 완료", None)
                spy_worker.assert_not_called()

                win._last_film_ready = True
                fake_ov = ScanResult(
                    rgb=np.full((120, 96, 3), 120, dtype=np.uint8),
                    ir=None,
                    dpi=97,
                    bit_depth=8,
                    width_px=96,
                    height_px=120,
                    x_mm=0.0,
                    y_mm=0.0,
                    w_mm=24.0,
                    h_mm=195.0,
                    elapsed_s=13.7,
                    film_ejected_after_overview=True,
                )
                win._on_strip_ready(fake_ov)
                self.assertFalse(win._last_film_ready)
                self.assertIn("자체 배출", win._log_box.toPlainText())
            finally:
                win._export_worker.stop()
                win._export_worker.wait(5000)
                win._preview_worker.stop()
                win._preview_worker.wait(5000)
                win.close()

            win2 = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                self.assertTrue(win2._chk_safe_slot_preview.isChecked())
            finally:
                win2._export_worker.stop()
                win2._export_worker.wait(5000)
                win2._preview_worker.stop()
                win2._preview_worker.wait(5000)
                win2.close()

    def test_slot_overview_fallback_aligns_8f_origin_all_models(self) -> None:
        for product in ("LS-50 ED", "LS-4000 ED", "LS-5000 ED"):
            t = _MockCoolscanTransport(product=product)
            sc = CoolscanScanner(transport=t)
            res = sc.scan_strip_overview(prepend_lead=False, use_continuous=False)
            self.assertGreater(res.height_px, 0)
            kind1_wins = [w for w in t.set_window_calls if w["scan_kind"] == 0x01 and w["wid"] == 1]
            self.assertEqual(len(kind1_wins), 6, f"{product} should scan all 6 slots")
            y_offs = [w["y_off"] for w in kind1_wins]
            self.assertEqual(y_offs, [0, 5999, 11998, 17997, 24003, 30002])
            for y_off in y_offs:
                self.assertEqual(y_off % 7, 0)
            # Last 6 frame_table_8f_calls correspond to the 6 slots; each y_off must be in the 0x8F table
            for slot_idx, y_off in enumerate(y_offs):
                table_8f = t.frame_table_8f_calls[-6 + slot_idx]
                self.assertIn(y_off, table_8f, f"{product} slot {slot_idx}: {y_off} not in 0x8F {table_8f}")

    def test_develop_tone_stability_with_thick_unexposed_border_ir_and_no_ir(self) -> None:
        from coolscan.processing import (
            RenderParams,
            develop_film_frame,
            prepare_ir_analysis,
            restore_from_ir_analysis,
        )

        H, W = 720, 480
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        base_norm = np.array([0.85, 0.24, 0.14], dtype=np.float32)
        grad = 0.5 + 0.45 * np.sin(yy * 0.03) * np.cos(xx * 0.04)
        scene_d = np.stack(
            [0.25 + 0.55 * grad, 0.22 + 0.50 * grad, 0.20 + 0.48 * grad],
            axis=-1,
        )
        # Add realistic bright highlight and dark shadow patches inside the scene
        scene_d[180:260, 120:220, :] = 0.16
        scene_d[420:500, 220:320, :] = 0.85

        for max_dn in (16383.0, 65535.0):
            # 2% border (inside 4% margin) vs 6% border (exceeds 4% margin, like F19)
            b_thin = int(round(H * 0.02))
            b_thick = int(round(H * 0.06))
            d_thin = scene_d.copy()
            d_thin[:b_thin, :, :] = 0.005
            d_thick = scene_d.copy()
            d_thick[:b_thick, :, :] = 0.005

            raw_thin = np.clip(np.round(base_norm[None, None, :] * np.power(10.0, -d_thin) * max_dn), 1, max_dn).astype(
                np.uint16
            )
            raw_thick = np.clip(np.round(base_norm[None, None, :] * np.power(10.0, -d_thick) * max_dn), 1, max_dn).astype(
                np.uint16
            )
            ir_u16 = np.full((H, W), int(round(0.85 * max_dn)), dtype=np.uint16)

            params = RenderParams(film_type="color_negative", ir_dust_removal=False)
            out_thin = develop_film_frame(raw_thin, params)
            out_thick = develop_film_frame(raw_thick, params)
            roi_sl = (slice(b_thick + 20, H - 40), slice(40, W - 40))
            self.assertLess(
                abs(float(np.mean(out_thick[roi_sl])) - float(np.mean(out_thin[roi_sl]))),
                2.0,
            )
            self.assertLess(
                abs(float(np.percentile(out_thick[roi_sl], 5)) - float(np.percentile(out_thin[roi_sl], 5))),
                4.0,
            )

            # IR ON path (density_f32 + base_rgb_norm)
            an_thin = prepare_ir_analysis(raw_thin, ir_u16, dpi=2000, film_type="color_negative")
            an_thick = prepare_ir_analysis(raw_thick, ir_u16, dpi=2000, film_type="color_negative")
            _, _, info_thin = restore_from_ir_analysis(raw_thin, an_thin, sensitivity=0.55)
            _, _, info_thick = restore_from_ir_analysis(raw_thick, an_thick, sensitivity=0.55)
            params_ir = RenderParams(film_type="color_negative", ir_dust_removal=True)
            out_ir_thin = develop_film_frame(raw_thin, params_ir, ir_state=info_thin)
            out_ir_thick = develop_film_frame(raw_thick, params_ir, ir_state=info_thick)
            self.assertLess(
                abs(float(np.mean(out_ir_thick[roi_sl])) - float(np.mean(out_ir_thin[roi_sl]))),
                2.0,
            )
            self.assertLess(
                abs(float(np.percentile(out_ir_thick[roi_sl], 5)) - float(np.percentile(out_ir_thin[roi_sl], 5))),
                4.0,
            )

    def test_ls9000_overview83_dynamic_gain_calibration(self) -> None:
        # Build a synthetic physical strip at 83 DPI (pitch=48) and a matching 32-line 666x333 AE probe
        ov_x_off_mud, ov_y_off_mud = 612, 945
        ov_px, ov_py = 48, 48
        h_ov, w_ov = 200, 174
        yy, xx = np.mgrid[0:h_ov, 0:w_ov].astype(np.float32)
        # Smooth scene transmittance in [0.15, 0.75] (already X-mirrored as returned by _scan_single_tile)
        t_r = 0.20 + 0.40 * (0.5 + 0.5 * np.sin(yy * 0.08) * np.cos(xx * 0.05))
        t_g = 0.18 + 0.35 * (0.5 + 0.5 * np.cos(yy * 0.07) * np.sin(xx * 0.06))
        t_b = 0.16 + 0.30 * (0.5 + 0.5 * np.sin(yy * 0.05 + 0.4) * np.cos(xx * 0.04))
        scene_ref = np.stack([t_r * 42000.0, t_g * 40000.0, t_b * 38000.0], axis=-1).astype(np.float32)

        ref_exp = {1: 540000, 2: 1200000, 3: 1400000}
        tile_exp = {k: int(round(v / CoolscanScanner.LS9000_OVERVIEW83_GAIN)) for k, v in ref_exp.items()}
        probe_exp = {1: 70389, 2: 60614, 3: 51989}

        # AE probe covers rows r0..r1 in ov_rgb and central 70% X
        pr_x0 = ov_x_off_mud + int(w_ov * ov_px * 0.15)
        pr_w = int(w_ov * ov_px * 0.70)
        pr_y0 = ov_y_off_mud + 80 * ov_py
        pr_h = 8 * ov_py
        ov_hw_x_end = ov_x_off_mud + w_ov * ov_px
        c0 = int(round((ov_hw_x_end - (pr_x0 + pr_w)) / ov_px))
        c1 = int(round((ov_hw_x_end - pr_x0) / ov_px))
        probe_patch_ref = scene_ref[80:88, c0:c1, :]
        # Upsample 4x in Y and 8x in X to mimic 666x333 probe at probe_exp
        probe_up = np.repeat(np.repeat(probe_patch_ref, 4, axis=0), 8, axis=1)
        probe_rgb = np.empty_like(probe_up, dtype=np.uint16)
        for ci, wid in enumerate((1, 2, 3)):
            probe_rgb[..., ci] = np.clip(
                np.rint(probe_up[..., ci] * (probe_exp[wid] / ref_exp[wid])), 0, 65535
            ).astype(np.uint16)
        ae_probe = {
            "x_off_mud": pr_x0,
            "y_off_mud": pr_y0,
            "w_mud": pr_w,
            "h_mud": pr_h,
            "exposures": probe_exp,
            "rgb": probe_rgb,
        }

        # Case 1: Firmware runs 83x83 at 1.0x gain (6x6 roll) -> tile_exp = ref_exp/5.82 is 5.82x darker
        ov_1x = np.empty((h_ov, w_ov, 3), dtype=np.uint16)
        for ci, wid in enumerate((1, 2, 3)):
            ov_1x[..., ci] = np.clip(
                np.rint(scene_ref[..., ci] * (tile_exp[wid] / ref_exp[wid])), 0, 65535
            ).astype(np.uint16)
        cal_1x, eq_1x, g_1x = CoolscanScanner._calibrate_ls9000_overview_to_ref(
            ov_1x, ov_x_off_mud, ov_y_off_mud, ov_px, ov_py, tile_exp, ref_exp, ae_probe
        )
        self.assertEqual(eq_1x, ref_exp)
        for ci, wid in enumerate((1, 2, 3)):
            self.assertAlmostEqual(g_1x[wid], 1.0, delta=0.05)
            ratio = float(cal_1x[..., ci].mean()) / float(scene_ref[..., ci].mean())
            self.assertAlmostEqual(ratio, 1.0, delta=0.02)

        # Case 2: Firmware runs 83x83 at 5.82x gain (P27 roll) -> ov_rgb already matches scene_ref 1:1
        ov_582x = np.clip(np.rint(scene_ref), 0, 65535).astype(np.uint16)
        cal_582x, eq_582x, g_582x = CoolscanScanner._calibrate_ls9000_overview_to_ref(
            ov_582x, ov_x_off_mud, ov_y_off_mud, ov_px, ov_py, tile_exp, ref_exp, ae_probe
        )
        self.assertEqual(eq_582x, ref_exp)
        for ci, wid in enumerate((1, 2, 3)):
            self.assertAlmostEqual(g_582x[wid], CoolscanScanner.LS9000_OVERVIEW83_GAIN, delta=0.25)
            ratio = float(cal_582x[..., ci].mean()) / float(scene_ref[..., ci].mean())
            self.assertAlmostEqual(ratio, 1.0, delta=0.02)

        # Case 3: Asymmetric per-channel gain drift [1.10, 1.35, 0.90]
        ov_asym = np.empty((h_ov, w_ov, 3), dtype=np.uint16)
        asym_gains = {1: 1.10, 2: 1.35, 3: 0.90}
        for ci, wid in enumerate((1, 2, 3)):
            ov_asym[..., ci] = np.clip(
                np.rint(scene_ref[..., ci] * asym_gains[wid] * (tile_exp[wid] / ref_exp[wid])), 0, 65535
            ).astype(np.uint16)
        cal_asym, _, g_asym = CoolscanScanner._calibrate_ls9000_overview_to_ref(
            ov_asym, ov_x_off_mud, ov_y_off_mud, ov_px, ov_py, tile_exp, ref_exp, ae_probe
        )
        for ci, wid in enumerate((1, 2, 3)):
            self.assertAlmostEqual(g_asym[wid], asym_gains[wid], delta=0.06)
            ratio = float(cal_asym[..., ci].mean()) / float(scene_ref[..., ci].mean())
            self.assertAlmostEqual(ratio, 1.0, delta=0.02)

    def test_ls5000_f6_base_limit_fallback_ov_diag_and_ls50_unchanged(self) -> None:
        from unittest import mock

        # 1) Constants: LS-5000 cap at 854 (<=856) while LS-50 stays 2500 unchanged
        self.assertEqual(CoolscanScanner.LS5000_MAX_BASE_MUD, 854)
        self.assertEqual(CoolscanScanner.LS50_MAX_BASE_MUD, 2500)

        # 2) LS-5000 F6 (hw_y=30877): bd_starts[0] <= 856 (0), monotonic 7-MUD multiples, last slot covers 30877
        ranges_5000 = CoolscanScanner._build_ls50_frame_table(
            30877, 6, 6000, max_base_mud=CoolscanScanner.LS5000_MAX_BASE_MUD
        )
        starts_5000 = [a for a, _ in ranges_5000]
        self.assertEqual(len(ranges_5000), 6)
        self.assertEqual(starts_5000[0], 0)
        self.assertLessEqual(starts_5000[0], 856)
        for i in range(1, 5):
            self.assertEqual(starts_5000[i] % 7, 0)
            self.assertGreater(starts_5000[i], starts_5000[i - 1])
        self.assertGreater(starts_5000[5], starts_5000[4])
        self.assertEqual(starts_5000[5], 30877)
        self.assertLessEqual(ranges_5000[5][0], 30877)
        self.assertGreaterEqual(ranges_5000[5][1], 30877)

        # 3) LS-50 regression: hw_y=30877 keeps exact uniform table [877, 6877, 12877, 18877, 24877, 30877]
        ranges_50 = CoolscanScanner._build_ls50_frame_table(30877, 6, 6000)
        self.assertEqual([a for a, _ in ranges_50], [877, 6877, 12877, 18877, 24877, 30877])

        # 4) Mocked LS-5000 _apply_tile_transport_boundaries fallback when 0x88 or 0x8F rejects oversized non-uniform table
        class _RejectOversizedTransport(_MockCoolscanTransport):
            def __init__(self, reject_dtc: int) -> None:
                super().__init__("LS-5000 ED")
                self._reject_dtc = reject_dtc
                self._last_was_oversized = False

            def execute_cdb(
                self,
                cdb: bytes,
                direction: int = ScannerTransport.DIR_NONE,
                data_out: bytes = b"",
                alloc_len: int = 0,
                chunk_size: int = 65536,
            ) -> tuple[bytes, SenseInfo]:
                if cdb[0] == 0x2A and cdb[2] == 0x88 and len(data_out) >= 4:
                    n_f = data_out[2]
                    spans = []
                    for i in range(n_f):
                        off = 4 + i * 16
                        if off + 16 <= len(data_out):
                            _, _, y0, y1 = struct.unpack(">IIII", data_out[off : off + 16])
                            spans.append(y1 - y0 + 1)
                    self._last_was_oversized = any(sp > 6000 for sp in spans)
                    if self._reject_dtc == 0x88 and self._last_was_oversized:
                        return b"", decode_sense(b"\x02\x05\x24\x00")
                if cdb[0] == 0x2A and cdb[2] == 0x8F and self._reject_dtc == 0x8F and self._last_was_oversized:
                    return b"", decode_sense(b"\x02\x05\x24\x00")
                return super().execute_cdb(
                    cdb, direction=direction, data_out=data_out, alloc_len=alloc_len, chunk_size=chunk_size
                )

        expected_fb = [854, 6854, 12854, 18854, 24854, 30854]
        for reject_dtc in (0x88, 0x8F):
            tm_fb = _RejectOversizedTransport(reject_dtc=reject_dtc)
            sc_fb = CoolscanScanner(transport=tm_fb)
            starts_fb = sc_fb._apply_tile_transport_boundaries(30877, 5959)
            self.assertEqual(starts_fb, expected_fb, f"fallback failed for reject_dtc=0x{reject_dtc:02X}")
            self.assertLessEqual(starts_fb[0], 856)
            self.assertLessEqual(starts_fb[5], 30877)
            self.assertLess(30877 - starts_fb[5], 6000)

        # 5) ls5000_frame_ov_diag logs raw_delta_mm & bd_starts_0 even when estimate_y_offset_from_probe returns None
        tm_diag = _MockCoolscanTransport("LS-5000 ED")
        sc_diag = CoolscanScanner(transport=tm_diag)
        sc_diag._last_overview_result = ScanResult(
            rgb=np.full((400, 96, 3), 12000, dtype=np.uint16),
            ir=None, dpi=97, bit_depth=16, width_px=96, height_px=400,
            x_mm=0.0, y_mm=0.0, w_mm=25.06, h_mm=232.0,
        )
        debug_events: list[tuple[str, dict]] = []
        orig_log_debug = sc_diag._log_debug

        def _capture_debug(tag: str, payload: dict) -> None:
            debug_events.append((tag, dict(payload)))
            orig_log_debug(tag, payload)

        def _fake_est(**kw) -> tuple[Optional[float], float]:
            if float(kw.get("min_confidence", 0.55)) <= 0.0:
                return 1.35, 0.28
            return None, 0.28

        with mock.patch.object(sc_diag, "_log_debug", side_effect=_capture_debug), \
                mock.patch("coolscan.scanner.estimate_y_offset_from_probe", side_effect=_fake_est):
            sc_diag.scan_window(
                0.53, 190.0, 24.0, 36.0, dpi=400, include_ir=False, skip_ae=True,
                film_type="color_negative",
            )

        diag_payloads = [p for tag, p in debug_events if tag == "ls5000_frame_ov_diag"]
        self.assertEqual(len(diag_payloads), 1)
        dp = diag_payloads[0]
        self.assertEqual(dp["implied_offset_mm"], "None")
        self.assertEqual(dp["delta_mm"], "None")
        self.assertNotEqual(dp["raw_delta_mm"], "None")
        self.assertIsInstance(float(dp["raw_delta_mm"]), float)
        self.assertIn("bd_starts_0", dp)
        self.assertLessEqual(int(dp["bd_starts_0"]), 856)

    def test_ls5000_slot6_y_corr_and_model_adapter_isolation(self) -> None:
        import re
        from unittest import mock
        from coolscan.scanner import AdapterInfo

        self.assertAlmostEqual(CoolscanScanner.LS5000_SLOT6_Y_CORR_MM, -0.52, places=6)

        ma21_info = AdapterInfo(
            raw_code="Mount", model="MA-21", description_ko="MA-21 슬라이드 마운트 어댑터", vpd_pages=[0x00, 0xC1]
        )

        def _run_scan(
            product: str,
            y_mm: float,
            ma21: bool = False,
        ) -> tuple[dict, int, int, list[int]]:
            tm = _MockCoolscanTransport(product)
            if product == "LS-9000 ED":
                tm.summary = DeviceSummary(
                    device_path="mock://LS-9000 ED",
                    bus_type="firewire",
                    vendor_id=0x04B0,
                    product_id=0x4003,
                    bcd_device=0x0102,
                    model_name="LS-9000 ED",
                    product_code="LS-9000 ED",
                    max_packet_size=512,
                )
            sc = CoolscanScanner(transport=tm)
            if ma21:
                sc._adapter = ma21_info
                self.assertTrue(sc.is_single_slide_adapter)
            events: list[tuple[str, dict]] = []
            orig_log = sc._log_debug

            def _cap(tag: str, payload: dict) -> None:
                events.append((tag, dict(payload)))
                orig_log(tag, payload)

            with mock.patch.object(sc, "_log_debug", side_effect=_cap):
                sc.scan_window(
                    0.53, y_mm, 24.0, 36.0, dpi=400, include_ir=False, skip_ae=True,
                    film_type="color_negative",
                )
            sw_logs = [p for tag, p in events if tag == "scan_window"]
            self.assertEqual(len(sw_logs), 1, product)
            log_p = sw_logs[0]
            # Parse target_y / hw_y / bd_starts from target_vs_hw_mud
            m_t = re.search(r"target_y=(\d+),\s*hw_y=(\d+),.*bd_starts=(\[[^\]]+\])", log_p["target_vs_hw_mud"])
            assert m_t is not None, log_p["target_vs_hw_mud"]
            t_mud = int(m_t.group(1))
            hw_mud = int(m_t.group(2))
            bds = [int(v.strip()) for v in m_t.group(3).strip("[]").split(",") if v.strip()]
            return log_p, t_mud, hw_mud, bds

        def _uncorrected_target_mud(sc: CoolscanScanner, y_mm: float) -> int:
            cal = max(0.0, y_mm * sc.y_scale() + sc.get_y_offset_mm() + sc._ls9000_holder_y_origin_mm())
            return int(round(cal * sc.profile.mud / 25.4))

        sc5000_ref = CoolscanScanner(transport=_MockCoolscanTransport("LS-5000 ED"))

        # 1) LS-5000 + SA-21 F5 (y=151.95 mm, target_y < 30000): NOT applied
        log_f5, t_f5, hw_f5, _ = _run_scan("LS-5000 ED", 151.95)
        uncorr_f5 = _uncorrected_target_mud(sc5000_ref, 151.95)
        self.assertLess(uncorr_f5, 30000)
        self.assertEqual(log_f5["slot6_corr_mm"], "+0.00")
        self.assertEqual(t_f5, uncorr_f5)
        exp_hw_f5, _, _ = CoolscanScanner._encode_transport_origin(uncorr_f5)
        self.assertEqual(hw_f5, exp_hw_f5)

        # 2) LS-5000 + SA-21 F6 (y=189.85 mm, target_y >= 30000): -0.52 mm applied (~82 MUD reduction)
        log_f6, t_f6, hw_f6, bds_f6 = _run_scan("LS-5000 ED", 189.85)
        uncorr_f6 = _uncorrected_target_mud(sc5000_ref, 189.85)
        self.assertGreaterEqual(uncorr_f6, 30000)
        self.assertEqual(log_f6["slot6_corr_mm"], "-0.52")
        self.assertEqual(t_f6 - uncorr_f6, -82)
        uncorr_hw_f6, _, _ = CoolscanScanner._encode_transport_origin(uncorr_f6)
        self.assertGreaterEqual(uncorr_hw_f6 - hw_f6, 80)
        self.assertLessEqual(uncorr_hw_f6 - hw_f6, 84)
        self.assertLessEqual(bds_f6[0], 854)

        # 3) Boundary crossing: y=186.00 mm (uncorrected >= 30000 -> corrected < 30000) keeps valid 7-MUD aligned bd_starts
        log_cross, t_cross, hw_cross, bds_cross = _run_scan("LS-5000 ED", 186.00)
        uncorr_cross = _uncorrected_target_mud(sc5000_ref, 186.00)
        self.assertGreaterEqual(uncorr_cross, 30000)
        self.assertLess(t_cross, 30000)
        self.assertEqual(log_cross["slot6_corr_mm"], "-0.52")
        self.assertEqual(hw_cross % 7, 0)
        self.assertLessEqual(bds_cross[0], 854)
        for s in bds_cross[:-1]:
            self.assertEqual(s % 7, 0)
        self.assertEqual(bds_cross, sorted(bds_cross))
        self.assertIn(hw_cross, bds_cross)

        # 4) Model & adapter isolation: LS-50, LS-4000, LS-9000, and LS-5000 + MA-21 must NOT apply LS5000_SLOT6_Y_CORR_MM
        for product, ma21 in (
            ("LS-50 ED", False),
            ("LS-4000 ED", False),
            ("LS-9000 ED", False),
            ("LS-5000 ED", True),
        ):
            tm_ref = _MockCoolscanTransport(product)
            sc_ref = CoolscanScanner(transport=tm_ref)
            if ma21:
                sc_ref._adapter = ma21_info
            log_o, t_o, hw_o, _ = _run_scan(product, 189.85, ma21=ma21)
            self.assertEqual(log_o["slot6_corr_mm"], "+0.00", f"{product} ma21={ma21}")
            uncorr_o = _uncorrected_target_mud(sc_ref, 189.85)
            self.assertEqual(t_o, uncorr_o, f"{product} ma21={ma21}")

        # 5) _scan_panorama_tiled() on LS-5000 + SA-21: tile < 30000 untouched, tile >= 30000 corrected ONCE (never doubled)
        tm_pano = _MockCoolscanTransport("LS-5000 ED")
        sc_pano = CoolscanScanner(transport=tm_pano)
        sc_pano._scan_panorama_tiled(
            0.53, 160.0, 24.0, 65.0, dpi=400, include_ir=False, skip_ae=True,
            film_type="color_negative",
        )
        # Extract unique per-tile SET WINDOW y_off values (wid==1, scan_kind 0x01)
        tile_y_muds = [
            w["y_off"]
            for w in tm_pano.set_window_calls
            if w["wid"] == 1 and w["scan_kind"] == 0x01
        ]
        self.assertGreaterEqual(len(tile_y_muds), 2)
        from coolscan.panorama import choose_panorama_overlap_ratios, plan_panorama_tiles_mm

        max_tile_h_mm = sc_pano.max_single_pass_mm
        target_ov, min_ov = choose_panorama_overlap_ratios(65.0, max_tile_h_mm)
        plans = plan_panorama_tiles_mm(
            y_mm=160.0,
            h_mm=65.0,
            max_tile_h_mm=max_tile_h_mm,
            target_overlap_ratio=target_ov,
            min_overlap_ratio=min_ov,
        )
        # Ensure our 65mm strip spans both < 30000 and >= 30000 tiles!
        uncorr_tiles = [_uncorrected_target_mud(sc_pano, p.req_y_mm) for p in plans]
        self.assertTrue(any(u < 30000 for u in uncorr_tiles), uncorr_tiles)
        self.assertTrue(any(u >= 30000 for u in uncorr_tiles), uncorr_tiles)
        self.assertEqual(len(tile_y_muds), len(plans))
        for tile_idx, (uncorr_tile, actual_y) in enumerate(zip(uncorr_tiles, tile_y_muds)):
            uncorr_aligned = (uncorr_tile // 7) * 7
            if uncorr_tile < 30000:
                self.assertEqual(actual_y, uncorr_aligned, f"tile {tile_idx} <30000 must be uncorrected")
            else:
                delta = actual_y - uncorr_aligned
                self.assertLessEqual(delta, -77, f"tile {tile_idx} >=30000 must apply -0.52mm correction")
                self.assertGreaterEqual(delta, -91, f"tile {tile_idx} >=30000 must NOT double-apply correction")


if __name__ == "__main__":
    unittest.main(verbosity=2)
