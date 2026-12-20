# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit & mocked-hardware tests for LS-9000 3-line CCD, 3-mode AF, and panorama planner/align."""
from __future__ import annotations

import os
from pathlib import Path
import struct
import sys
import tempfile
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt5.QtCore import QCoreApplication, QSettings
from PyQt5.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coolscan import (
    AdapterInfo,
    CoolscanScanner,
    DiagnosticSnapshot,
    ScanResult,
    ScannerIdentity,
    ScannerProfile,
    ScanTruncationInfo,
    SimulatedCoolscanScanner,
    balance_ls9000_three_line_gains,
    compute_three_line_wire_geometry,
    estimate_ls9000_panorama_tile_count,
    ls9000_three_line_gap,
    plan_ls9000_panorama_tiles_mm,
    trim_three_line_buffers,
    unpack_read28_ls9000_three_line_steps_16,
    unpack_read28_ls9000_three_line_steps_into_16,
    use_ls9000_three_line,
)
from coolscan.gui.main_window import CoolscanMainWindow, ScanWorker
from coolscan.gui.strip_canvas import FrameBox
from coolscan.sense_codes import SenseInfo, decode_sense
from coolscan.transport import DeviceSummary, ScannerTransport


_QAPP_REF: QApplication | None = None


def _ensure_qapp() -> QApplication:
    global _QAPP_REF
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    _QAPP_REF = app  # type: ignore[assignment]
    return app  # type: ignore[return-value]


def _wait_window_ready(win: CoolscanMainWindow, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        if win._worker is not None and win._worker.isRunning():
            win._worker.wait(5000)
            QCoreApplication.processEvents()
            continue
        if win._is_busy:
            time.sleep(0.01)
            continue
        break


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
    win.close()
    win.deleteLater()
    QCoreApplication.processEvents()


def _ok_sense() -> SenseInfo:
    return decode_sense(bytes(18))


def _sense_key_asc(sk: int, asc: int, ascq: int = 0x00) -> SenseInfo:
    buf = bytearray(18)
    buf[0] = 0x70
    buf[2] = sk & 0x0F
    buf[12] = asc & 0xFF
    buf[13] = ascq & 0xFF
    return decode_sense(bytes(buf))


def _build_truncation_record(
    *,
    per_color_first: int = 0,
    per_color_last: int = 0,
    all_colors_first: int = 0,
    all_colors_last: int = 0,
    lines_first: int = 0,
    lines_last: int = 0,
    rec_type: int = 6,
) -> bytes:
    rec = bytearray(27)
    rec[0] = rec_type & 0xFF
    rec[5] = 0x03
    rec[6] = 0x01
    rec[7:9] = int(per_color_first).to_bytes(2, "big")
    rec[9:11] = int(per_color_last).to_bytes(2, "big")
    rec[11:13] = int(all_colors_first).to_bytes(2, "big")
    rec[13:15] = int(all_colors_last).to_bytes(2, "big")
    rec[19:21] = int(lines_first).to_bytes(2, "big")
    rec[21:23] = int(lines_last).to_bytes(2, "big")
    hdr = bytes([0x87, 0x00]) + len(rec).to_bytes(4, "big")
    return hdr + bytes(rec)


def _pack_three_line_steps(
    rgb_full: np.ndarray,
    ir_full: np.ndarray | None,
    *,
    gap: int,
    bytes_per_pixel: int = 2,
    shift_bits: int = 0,
    first_pad: int = 0,
    tail_pad: int = 0,
) -> bytes:
    """Encode `(n_bands * 3 * gap, wire_lw, 3)` [+ optional IR] into LS-9000 3-line READ(0x28) wire bytes."""
    total_rows, wire_lw = int(rgb_full.shape[0]), int(rgb_full.shape[1])
    band_rows = 3 * int(gap)
    assert total_rows % band_rows == 0
    n_bands = total_rows // band_rows
    n_steps = n_bands * int(gap)
    n_colors = 4 if ir_full is not None else 3
    lead_bytes = bytes([0xAA]) * first_pad
    end_bytes = bytes([0x55]) * tail_pad
    out = bytearray()
    for s in range(n_steps):
        band = s // gap
        rem = s % gap
        r0 = band * band_rows + 0 * gap + rem
        r1 = band * band_rows + 1 * gap + rem
        r2 = band * band_rows + 2 * gap + rem
        out.extend(lead_bytes)
        for c in range(n_colors):
            if c < 3:
                l0 = rgb_full[r0, ::-1, c]
                l1 = rgb_full[r1, ::-1, c]
                l2 = rgb_full[r2, ::-1, c]
            else:
                assert ir_full is not None
                l0 = ir_full[r0, ::-1]
                l1 = ir_full[r1, ::-1]
                l2 = ir_full[r2, ::-1]
            if bytes_per_pixel == 2:
                inter = np.empty(wire_lw * 3, dtype=">u2")
                inter[0::3] = (l0 >> shift_bits).astype(">u2")
                inter[1::3] = (l1 >> shift_bits).astype(">u2")
                inter[2::3] = (l2 >> shift_bits).astype(">u2")
                out.extend(inter.tobytes())
            else:
                inter = np.empty(wire_lw * 3, dtype=np.uint8)
                inter[0::3] = (l0 >> 8).astype(np.uint8)
                inter[1::3] = (l1 >> 8).astype(np.uint8)
                inter[2::3] = (l2 >> 8).astype(np.uint8)
                out.extend(inter.tobytes())
        out.extend(end_bytes)
    return bytes(out)


class _ThreeLineLS9000MockTransport(ScannerTransport):
    """Mock LS-9000 ED transport testing 3-line w[44]=0x40, Sense Key 0x01, GET WINDOW sync, and 6-stage 0x09/80."""

    def __init__(
        self,
        *,
        truncation: ScanTruncationInfo | None = None,
        coop_stages: int = 0,
        set_window_sense_01: bool = False,
        full_optical_width_on_suboptical: bool = True,
        expected_optical_rgb: np.ndarray | None = None,
        expected_optical_ir: np.ndarray | None = None,
    ) -> None:
        self.summary = DeviceSummary(
            device_path=r"\\.\Scanner0",
            bus_type="firewire",
            vendor_id=0x04B0,
            product_id=0x4003,
            bcd_device=0x0101,
            model_name="Super Coolscan 9000 ED (LS-9000)",
            product_code="LS-9000 ED",
            revision="1.01",
        )
        self._open = True
        self._truncation = truncation
        self._coop_stages = int(coop_stages)
        self._set_window_sense_01 = bool(set_window_sense_01)
        self._full_optical_width = bool(full_optical_width_on_suboptical)
        self._expected_optical_rgb = expected_optical_rgb
        self._expected_optical_ir = expected_optical_ir

        self.set_window_calls: list[dict] = []
        self.scan_passes: list[dict] = []
        self.read87_calls: list[int] = []
        self.af_calls: int = 0
        self._active_windows: dict[int, dict] = {}
        self._last_scan_windows: list[int] = []
        self._coop_remaining = 0
        self._wire_bytes = b""
        self._wire_cursor = 0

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

    def _prepare_wire(self) -> None:
        w1 = self._active_windows.get(1, {})
        x_res = int(w1.get("x_res", 4000))
        y_res = int(w1.get("y_res", 4000))
        pitch_x = max(1, 4000 // max(1, x_res))
        pitch_y = max(1, 4000 // max(1, y_res))
        out_lw = max(1, int(w1.get("w_mud", 16)) // pitch_x)
        lh = max(1, int(w1.get("h_mud", 16)) // pitch_y)
        n_colors = len(self._last_scan_windows) or 3
        bpp = int(w1.get("bpp", 16))
        bytes_per_pixel = 2 if bpp > 8 else 1
        is_3line = int(w1.get("w44", 0x02)) == 0x40
        if is_3line:
            gap = ls9000_three_line_gap(pitch_x) or 1
            wire_lw = out_lw * pitch_x if (self._full_optical_width and pitch_x > 1) else out_lw
            raw_1line = n_colors * wire_lw * bytes_per_pixel
            first_pad, wire_step_bytes, lines_first, lines_last, total_steps = compute_three_line_wire_geometry(
                raw_1line, lh, gap, self._truncation
            )
            payload_bytes = n_colors * wire_lw * 3 * bytes_per_pixel
            tail_pad = wire_step_bytes - first_pad - payload_bytes
            total_rows = (total_steps // gap) * (3 * gap)
            if self._expected_optical_rgb is not None and self._expected_optical_rgb.shape[:2] == (total_rows, wire_lw):
                rgb_full = self._expected_optical_rgb
                ir_full = self._expected_optical_ir if n_colors >= 4 else None
            else:
                rgb_full = np.full((total_rows, wire_lw, 3), 24000, dtype=np.uint16)
                ir_full = np.full((total_rows, wire_lw), 28000, dtype=np.uint16) if n_colors >= 4 else None
            self._wire_bytes = _pack_three_line_steps(
                rgb_full, ir_full, gap=gap, bytes_per_pixel=bytes_per_pixel, first_pad=first_pad, tail_pad=tail_pad
            )
        else:
            raw_1line = n_colors * out_lw * bytes_per_pixel
            self._wire_bytes = bytes([0x40]) * (raw_1line * lh)
        self._wire_cursor = 0

    def execute_cdb(
        self,
        cdb: bytes,
        direction: int = ScannerTransport.DIR_NONE,
        data_out: bytes = b"",
        alloc_len: int = 0,
        chunk_size: int = 65536,
    ) -> tuple[bytes, SenseInfo]:
        op = cdb[0]
        if op == 0xE0 and len(cdb) > 2 and cdb[2] == 0xA0:
            self.af_calls += 1
            return b"", _ok_sense()
        if op in (0x00, 0x15, 0x16, 0x17, 0xC0, 0xC1, 0xE0):
            return b"", _ok_sense()
        if op == 0xE1:
            buf = bytearray(max(13, alloc_len))
            struct.pack_into(">I", buf, 1, 215)
            return bytes(buf[:alloc_len]), _ok_sense()
        if op == 0x2A:
            return b"", _sense_key_asc(0x05, 0x24, 0x00)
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
                    vpd_c1 = bytes.fromhex(
                        "06 C1 00 57 01 00 3B 00 0F 00 00 01 00 01 01 18 42 12 0F A0 0F A0 02 9A "
                        "00 00 23 03 00 00 00 00 00 00 00 00 00 00 23 04 0F A0 0F A0 01 4D 00 00 "
                        "81 CB 00 00 00 00 00 00 00 00 00 00 33 78 00 00 00 00 00 00 00 00 00 53 "
                        "00 53 01 01 00 00 01 C2 00 00 10 27 10 0C 03 00 53 00 1B"
                    )
                    return vpd_c1[:alloc_len], _ok_sense()
                return b"", _sense_key_asc(0x05, 0x24, 0x00)
            inq = bytearray(96)
            inq[0] = 0x06
            inq[8:16] = b"Nikon   "
            inq[16:32] = b"LS-9000 ED      "
            inq[32:36] = b"1.01"
            return bytes(inq[:alloc_len]), _ok_sense()
        if op == 0x24:
            w = data_out[8:58]
            wid = w[0]
            x_res, y_res = struct.unpack_from(">HH", w, 2)
            x_off, y_off, w_mud, h_mud = struct.unpack_from(">IIII", w, 6)
            bpp = w[26]
            scan_kind = w[42]
            w44 = w[44]
            exp = struct.unpack_from(">I", w, 46)[0]
            info = {
                "wid": wid, "x_res": x_res, "y_res": y_res,
                "x_off": x_off, "y_off": y_off, "w_mud": w_mud, "h_mud": h_mud,
                "bpp": bpp, "scan_kind": scan_kind, "w44": w44, "exp": exp,
            }
            self._active_windows[wid] = info
            self.set_window_calls.append(info)
            if wid == 1:
                self._coop_remaining = self._coop_stages if w44 == 0x40 else 0
            if self._set_window_sense_01 and w44 == 0x40:
                return b"", _sense_key_asc(0x01, 0x37, 0x00)
            return b"", _ok_sense()
        if op == 0x25:
            wid = cdb[5]
            rec = self._active_windows.get(wid, {})
            buf = bytearray(58)
            buf[7] = 0x32
            buf[8] = wid
            is_3line = int(rec.get("w44", 0x02)) == 0x40
            # Real LS-9000 ED hardware keeps gx_res = requested sub-optical DPI (e.g. 2000)
            # while streaming full optical 4000 DPI width (w_mud pixels) on the wire,
            # and rounds h_mud down to a 36-MUD band multiple.
            x_res_out = int(rec.get("x_res", 4000))
            h_mud_in = int(rec.get("h_mud", 0))
            h_mud_out = (h_mud_in // 36) * 36 if is_3line else h_mud_in
            struct.pack_into(">HH", buf, 10, x_res_out, int(rec.get("y_res", 4000)))
            struct.pack_into(
                ">IIII", buf, 14,
                int(rec.get("x_off", 0)), int(rec.get("y_off", 0)),
                int(rec.get("w_mud", 0)), h_mud_out,
            )
            struct.pack_into(">I", buf, 54, int(rec.get("exp", 60000)))
            return bytes(buf[:alloc_len]), _ok_sense()
        if op == 0x1B:
            wids = list(data_out)
            if self._coop_remaining > 0 and 1 in wids:
                stage_idx = self._coop_stages - self._coop_remaining
                self._coop_remaining -= 1
                return b"", _sense_key_asc(0x09, 0x80, 0x01 + stage_idx)
            self._last_scan_windows = wids
            exps = {wid: int(self._active_windows[wid]["exp"]) for wid in (1, 2, 3) if wid in self._active_windows}
            w1 = self._active_windows.get(1, {})
            if w1.get("scan_kind") == 0x01:
                self.scan_passes.append({"wids": wids, "exposures": exps, "w44": w1.get("w44")})
                self._prepare_wire()
            return b"", _ok_sense()
        if op == 0x28:
            dtc = cdb[2]
            xfer_len = (cdb[6] << 16) | (cdb[7] << 8) | cdb[8]
            if dtc == 0x87:
                self.read87_calls.append(xfer_len)
                # Send non-type-6 handshake record on early stages and real type-6 truncation on last stage
                if self._coop_remaining > 0:
                    rec = _build_truncation_record(rec_type=2)
                else:
                    t = self._truncation or ScanTruncationInfo()
                    rec = _build_truncation_record(
                        per_color_first=t.per_color_first,
                        per_color_last=t.per_color_last,
                        all_colors_first=t.all_colors_first,
                        all_colors_last=t.all_colors_last,
                        lines_first=t.lines_first,
                        lines_last=t.lines_last,
                        rec_type=6,
                    )
                return rec[:xfer_len], _ok_sense()
            chunk = self._wire_bytes[self._wire_cursor : self._wire_cursor + xfer_len]
            self._wire_cursor += len(chunk)
            return chunk, _ok_sense()
        return b"", _ok_sense()


class TestLs9000ThreeLineAfAndPanorama(unittest.TestCase):
    # 1) Strict isolation for ls9000_three_line_gap & use_ls9000_three_line
    def test_ls9000_three_line_gap_and_predicate_isolation(self) -> None:
        expected_gaps = {1: 12, 2: 6, 3: 4, 4: 3, 6: 2}
        for pitch, gap in expected_gaps.items():
            self.assertEqual(ls9000_three_line_gap(pitch), gap)
            self.assertTrue(use_ls9000_three_line("LS-9000", pitch, True, is_it8=False))
            self.assertFalse(use_ls9000_three_line("LS-9000", pitch, False, is_it8=False))
            self.assertFalse(use_ls9000_three_line("LS-9000", pitch, True, is_it8=True))

        # Non-divisor pitches (800 DPI=5, 500 DPI=8, 400 DPI=10, etc.) -> None / False
        for bad_pitch in (-1, 0, 5, 7, 8, 9, 10, 12, 48):
            self.assertIsNone(ls9000_three_line_gap(bad_pitch), f"pitch={bad_pitch}")
            self.assertFalse(use_ls9000_three_line("LS-9000", bad_pitch, True, is_it8=False))

        # Every non-LS-9000 model -> False
        for model in ("LS-50", "LS-4000", "LS-5000", "LS-4000-SIM", ""):
            for pitch in (1, 2, 3, 4, 6):
                self.assertFalse(use_ls9000_three_line(model, pitch, True, is_it8=False))

    # 2) 3-line decoder (1x / 2x box averaging, X-mirror, lines_first/last trim) + 6-retry 0x09/80 handshake
    def test_three_line_decoder_box_averaging_and_six_retry_cooperation(self) -> None:
        rng = np.random.default_rng(9000)

        # 2a) Native 4000 DPI (pitch=1, gap=12, x_bin=1) RGB+IR with padding & trim
        gap1 = 12
        lw = 14
        lh = 29
        lines_first, lines_last = 4, 3  # total_rows = 36 -> 1 band -> 12 steps
        first_pad, tail_pad = 9, 15
        rgb_full = rng.integers(500, 62000, size=(36, lw, 3), dtype=np.uint16)
        ir_full = rng.integers(500, 62000, size=(36, lw), dtype=np.uint16)
        wire_step_bytes = first_pad + 4 * lw * 3 * 2 + tail_pad
        wire = _pack_three_line_steps(
            rgb_full, ir_full, gap=gap1, bytes_per_pixel=2, first_pad=first_pad, tail_pad=tail_pad
        )
        rgb_out = np.zeros((36, lw, 3), dtype=np.uint16)
        ir_out = np.zeros((36, lw), dtype=np.uint16)
        # Unpack in two chunks crossing mid-band
        unpack_read28_ls9000_three_line_steps_into_16(
            wire[: 5 * wire_step_bytes], lw, lw, 4, 2, 0, wire_step_bytes, first_pad, 5, gap1, rgb_out, 0, ir_out
        )
        unpack_read28_ls9000_three_line_steps_into_16(
            wire[5 * wire_step_bytes :], lw, lw, 4, 2, 0, wire_step_bytes, first_pad, 7, gap1, rgb_out, 5, ir_out
        )
        self.assertTrue(np.array_equal(rgb_out, rgb_full))
        self.assertTrue(np.array_equal(ir_out, ir_full))
        rgb_trim, ir_trim = trim_three_line_buffers(rgb_out, ir_out, lh=lh, lines_first=lines_first)
        self.assertEqual(rgb_trim.shape, (lh, lw, 3))
        assert ir_trim is not None
        self.assertTrue(np.array_equal(rgb_trim, rgb_full[lines_first : lines_first + lh]))
        self.assertTrue(np.array_equal(ir_trim, ir_full[lines_first : lines_first + lh]))

        # 2b) Sub-optical 2000 DPI (pitch=2, gap=6, x_bin=2 full optical 4000 DPI width box averaging)
        gap2 = 6
        out_lw = 12
        wire_lw = out_lw * 2  # full 4000 DPI optical width
        opt_rgb = rng.integers(1000, 60000, size=(36, wire_lw, 3), dtype=np.uint16)
        opt_ir = rng.integers(1000, 60000, size=(36, wire_lw), dtype=np.uint16)
        # Expected rounded 2x horizontal box average
        exp_rgb = ((opt_rgb.reshape(36, out_lw, 2, 3).astype(np.uint32).sum(axis=2) + 1) // 2).astype(np.uint16)
        exp_ir = ((opt_ir.reshape(36, out_lw, 2).astype(np.uint32).sum(axis=2) + 1) // 2).astype(np.uint16)
        wire2 = _pack_three_line_steps(opt_rgb, opt_ir, gap=gap2, bytes_per_pixel=2)
        got_rgb, got_ir = unpack_read28_ls9000_three_line_steps_16(
            wire2, wire_lw, out_lw, 4, 2, 0, 4 * wire_lw * 3 * 2, 0, 12, gap2
        )
        self.assertTrue(np.array_equal(got_rgb, exp_rgb))
        assert got_ir is not None
        self.assertTrue(np.array_equal(got_ir, exp_ir))

        # 2c) Full CoolscanScanner LS-9000 2000 DPI 3-line scan matching REAL hardware GET WINDOW(1):
        # gx_res stays 2000 while wire streams full optical 4000 DPI width (gw_mud = out_lw * 2),
        # h_mud is aligned to 36-MUD bands, 6-stage 0x09/80 cooperation, Sense Key 0x01, 100% exposure preserved
        trunc = ScanTruncationInfo(
            per_color_first=2, per_color_last=2, all_colors_first=2, all_colors_last=4, lines_first=3, lines_last=3
        )
        req_lh = 30  # 30*2=60 MUD -> rounded up to 72 MUD (36 wire lines); trimmed back to 30
        w_mm = out_lw * 2 * 25.4 / 4000.0
        h_mm = req_lh * 2 * 25.4 / 4000.0
        tm = _ThreeLineLS9000MockTransport(
            truncation=trunc,
            coop_stages=6,  # exercises full 6-retry cooperation loop
            set_window_sense_01=True,
            full_optical_width_on_suboptical=True,
        )
        sc = CoolscanScanner(transport=tm)
        locked_exp = {1: 277393, 2: 238481, 3: 206353}
        res = sc.scan_window(
            0.0, 10.0, w_mm, h_mm, dpi=2000, bit_depth=16, include_ir=True,
            skip_ae=True, film_type="slide_positive", fast_scan=True, locked_exposures=locked_exp,
        )
        self.assertEqual(len(tm.read87_calls), 12)  # 6 stages x (6B hdr + 33B full)
        self.assertEqual(tm.scan_passes[0]["w44"], 0x40)
        self.assertEqual(tm.set_window_calls[0]["h_mud"] % 36, 0)
        self.assertEqual(tm.scan_passes[0]["exposures"], locked_exp)  # 100% exposure preserved
        self.assertEqual(res.exposures, locked_exp)
        self.assertEqual(res.rgb.shape, (req_lh, out_lw, 3))
        assert res.ir is not None
        self.assertEqual(res.ir.shape, (req_lh, out_lw))

        # 2d) Verify exact channel separation & 2x optical box averaging when gx_res=2000 & truncation=None
        # (reproduces the real LS-9000 2000 DPI 4-channel wire format where RGB != IR)
        opt_rgb_sep = np.zeros((36, wire_lw, 3), dtype=np.uint16)
        opt_rgb_sep[:, :, 0] = 12000  # R
        opt_rgb_sep[:, :, 1] = 24000  # G
        opt_rgb_sep[:, :, 2] = 36000  # B
        opt_ir_sep = np.full((36, wire_lw), 52000, dtype=np.uint16)  # clean flat IR
        tm_sep = _ThreeLineLS9000MockTransport(
            truncation=None,
            coop_stages=4,
            set_window_sense_01=True,
            full_optical_width_on_suboptical=True,
            expected_optical_rgb=opt_rgb_sep,
            expected_optical_ir=opt_ir_sep,
        )
        sc_sep = CoolscanScanner(transport=tm_sep)
        res_sep = sc_sep.scan_window(
            0.0, 10.0, w_mm, h_mm, dpi=2000, bit_depth=16, include_ir=True,
            skip_ae=True, film_type="color_negative", fast_scan=True, locked_exposures=locked_exp,
        )
        self.assertEqual(res_sep.rgb.shape, (req_lh, out_lw, 3))
        assert res_sep.ir is not None
        self.assertEqual(res_sep.ir.shape, (req_lh, out_lw))
        self.assertAlmostEqual(float(res_sep.rgb[:, :, 0].mean()), 12000.0, delta=5.0)
        self.assertAlmostEqual(float(res_sep.rgb[:, :, 1].mean()), 24000.0, delta=5.0)
        self.assertAlmostEqual(float(res_sep.rgb[:, :, 2].mean()), 36000.0, delta=5.0)
        self.assertAlmostEqual(float(res_sep.ir.mean()), 52000.0, delta=5.0)
        self.assertLess(float(res_sep.ir.std()), 1.0)
        # Verify w[44]=0x02 for IT8, Super Fine (fast_scan=False), and non-divisor 800 DPI
        for dpi_c, fast_c, it8_c in ((2000, True, True), (2000, False, False), (800, True, False)):
            tm_off = _ThreeLineLS9000MockTransport(coop_stages=0)
            sc_off = CoolscanScanner(transport=tm_off)
            sc_off.scan_window(
                0.0, 10.0, 2.0, 2.0, dpi=dpi_c, bit_depth=16, include_ir=False,
                skip_ae=True, film_type="slide_positive", fast_scan=fast_c, is_it8=it8_c,
                locked_exposures=locked_exp,
            )
            self.assertEqual(tm_off.scan_passes[-1]["w44"], 0x02, f"dpi={dpi_c}, fast={fast_c}, it8={it8_c}")

    # 3) Closed-loop 3-CCD gain flattening: reduces banding, enforces +-1.5% bound, preserves gradients
    def test_balance_ls9000_three_line_gains_banding_clamp_and_gradient_preservation(self) -> None:
        gap = 6
        h, w = 180, 120
        lines_first = 2
        ccd_of_row = ((np.arange(h) + lines_first) // gap) % 3

        # 3a) Smooth vertical sky gradient + subtle periodic 3-CCD mismatch (+1.0%, -0.8%, -0.2%)
        y_grad = np.broadcast_to(np.linspace(18000.0, 44000.0, h, dtype=np.float32)[:, None], (h, w)).copy()
        true_rgb = np.stack([y_grad * 0.90, y_grad * 1.00, y_grad * 1.08], axis=-1)
        true_ir = (y_grad * 0.95).astype(np.float32)

        ccd_gains = np.array([1.010, 0.992, 0.998], dtype=np.float32)
        gain_map = ccd_gains[ccd_of_row][:, None, None]
        banded_rgb = np.clip(np.rint(true_rgb * gain_map), 0, 65535).astype(np.uint16)
        banded_ir = np.clip(np.rint(true_ir * ccd_gains[ccd_of_row][:, None]), 0, 65535).astype(np.uint16)

        bal_rgb, bal_ir, diag = balance_ls9000_three_line_gains(
            banded_rgb, gap=gap, ir=banded_ir, lines_first=lines_first
        )
        self.assertTrue(diag["applied"])
        assert bal_ir is not None

        err_before = float(np.mean(np.abs(banded_rgb.astype(np.float32) - true_rgb)))
        err_after = float(np.mean(np.abs(bal_rgb.astype(np.float32) - true_rgb)))
        self.assertLess(err_after, err_before * 0.15)
        ir_err_before = float(np.mean(np.abs(banded_ir.astype(np.float32) - true_ir)))
        ir_err_after = float(np.mean(np.abs(bal_ir.astype(np.float32) - true_ir)))
        self.assertLess(ir_err_after, ir_err_before * 0.15)

        # 3b) Extreme +-5% mismatch strictly clamped within +-1.5% ([0.985, 1.015])
        extreme_gains = np.array([1.05, 0.95, 1.00], dtype=np.float32)
        extreme_rgb = np.clip(np.rint(true_rgb * extreme_gains[ccd_of_row][:, None, None]), 0, 65535).astype(np.uint16)
        _, _, diag_ext = balance_ls9000_three_line_gains(extreme_rgb, gap=gap, lines_first=lines_first)
        for ch in ("R", "G", "B"):
            for sc_val in diag_ext["channels"][ch]["scales"]:
                self.assertGreaterEqual(sc_val, 0.985 - 1e-6)
                self.assertLessEqual(sc_val, 1.015 + 1e-6)

        # 3c) Pure vertical sky gradient (zero CCD mismatch) stays untouched (scales ~ 1.000)
        pure_rgb = np.clip(np.rint(true_rgb), 0, 65535).astype(np.uint16)
        pure_out, _, diag_pure = balance_ls9000_three_line_gains(pure_rgb, gap=gap, lines_first=lines_first)
        for ch in ("R", "G", "B"):
            for sc_val in diag_pure["channels"][ch]["scales"]:
                self.assertAlmostEqual(sc_val, 1.0, delta=0.001)
        self.assertLess(float(np.mean(np.abs(pure_out.astype(np.float32) - pure_rgb.astype(np.float32)))), 12.0)

    # 4) AF 3-mode (off / once_per_holder / every_cut), refocus, reset hooks, QSettings migration, & LS-9000 CCD UI
    def test_af_three_modes_refocus_resets_qsettings_and_ls9000_ccd_mode_ui(self) -> None:
        _ensure_qapp()
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "af_and_ls9000_ccd.ini")
            # Seed legacy scan/autofocus=False (with af_default_v2=True) to verify backward migration -> "off"
            s_legacy = QSettings(ini_path, QSettings.IniFormat)
            s_legacy.setValue("app/auto_preview", False)
            s_legacy.setValue("app/af_default_v2", True)
            s_legacy.setValue("scan/autofocus", False)
            s_legacy.setValue("scan/ls5000_fast_scan", False)
            s_legacy.sync()

            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                _wait_window_ready(win)
                # Windows Tab 1 minimum width invariant <= 1340px
                self.assertLessEqual(win.minimumSizeHint().width(), 1340)

                # Legacy bool False migrated to "off"
                self.assertEqual(win._af_mode(), "off")
                self.assertFalse(win._gather_scan_cfg()["autofocus"])
                self.assertFalse(win._btn_refocus.isEnabled())

                # Switch to "every_cut"
                win._combo_af_mode.setCurrentIndex(win._combo_af_mode.findData("every_cut"))
                self.assertEqual(win._af_mode(), "every_cut")
                self.assertTrue(win._gather_scan_cfg()["autofocus"])
                self.assertFalse(win._btn_refocus.isEnabled())

                # Switch to "once_per_holder"
                win._combo_af_mode.setCurrentIndex(win._combo_af_mode.findData("once_per_holder"))
                self.assertTrue(win._btn_refocus.isEnabled())
                self.assertFalse(win._holder_af_done)
                self.assertTrue(win._gather_scan_cfg()["autofocus"])

                # After first frame scan completes with focus_pos, subsequent scans skip AF
                dummy_res = ScanResult(
                    rgb=np.full((40, 60, 3), 24000, dtype=np.uint16), ir=None, dpi=666, bit_depth=16,
                    width_px=60, height_px=40, x_mm=0.0, y_mm=6.0, w_mm=53.5, h_mm=58.5, focus_pos=215,
                )
                win._chk_auto_save.setChecked(False)
                win._on_frame_scanned(1, dummy_res, req_length_mm=58.5)
                self.assertTrue(win._holder_af_done)
                self.assertFalse(win._gather_scan_cfg()["autofocus"])

                # Refocus button resets _holder_af_done -> True on next scan
                win._btn_refocus.click()
                self.assertFalse(win._holder_af_done)
                self.assertTrue(win._gather_scan_cfg()["autofocus"])

                # First preview in once_per_holder latches _holder_af_done; reset on overview, eject, reconnect
                win._on_frame_previewed(1, dummy_res, req_length_mm=58.5)
                self.assertTrue(win._holder_af_done)

                ov_dummy = ScanResult(
                    rgb=np.full((120, 40, 3), 24000, dtype=np.uint16), ir=None, dpi=83, bit_depth=16,
                    width_px=40, height_px=120, x_mm=0.0, y_mm=0.0, w_mm=53.5, h_mm=200.0,
                )
                win._on_strip_ready(ov_dummy)
                self.assertFalse(win._holder_af_done)

                win._holder_af_done = True
                win._clear_film_session_state()
                self.assertFalse(win._holder_af_done)

                # Batch ScanWorker in once_per_holder executes AF ONLY on cut 1 (skips cuts 2 & 3)
                tm_af = _ThreeLineLS9000MockTransport(coop_stages=0)
                sc_af = CoolscanScanner(transport=tm_af)
                boxes = [
                    FrameBox(index=1, y_mm=6.0, length_mm=10.0, x_mm=0.0, height_mm=10.0, enabled=True),
                    FrameBox(index=2, y_mm=20.0, length_mm=10.0, x_mm=0.0, height_mm=10.0, enabled=True),
                    FrameBox(index=3, y_mm=34.0, length_mm=10.0, x_mm=0.0, height_mm=10.0, enabled=True),
                ]
                import threading
                worker = ScanWorker(
                    scanner=sc_af,
                    usb_lock=threading.Lock(),
                    action="scan_frames",
                    frames=boxes,
                    scan_cfg={
                        "dpi": 800, "bit_depth": 16, "include_ir": False,
                        "autofocus": True, "af_mode": "once_per_holder",
                        "use_frame_ae": False, "film_type": "slide_positive", "fast_scan": False,
                    },
                )
                worker.run()
                self.assertEqual(tm_af.af_calls, 1)

                # LS-9000 1-cut preview uses 666x666 3-line (w[44]=0x40) when fast_scan=True,
                # and 666x333 1-line (w[44]=0x02) when Super Fine (fast_scan=False).
                tm_prev3 = _ThreeLineLS9000MockTransport(coop_stages=4, set_window_sense_01=True)
                sc_prev3 = CoolscanScanner(transport=tm_prev3)
                w_prev3 = ScanWorker(
                    scanner=sc_prev3,
                    usb_lock=threading.Lock(),
                    action="preview_frame",
                    frames=[boxes[0]],
                    scan_cfg={"lock_exposure": True, "fast_scan": True, "use_frame_ae": False},
                )
                w_prev3.run()
                self.assertEqual(tm_prev3.scan_passes[-1]["w44"], 0x40)
                self.assertEqual(tm_prev3.set_window_calls[0]["x_res"], 666)
                self.assertEqual(tm_prev3.set_window_calls[0]["y_res"], 666)

                tm_prev1 = _ThreeLineLS9000MockTransport(coop_stages=0)
                sc_prev1 = CoolscanScanner(transport=tm_prev1)
                w_prev1 = ScanWorker(
                    scanner=sc_prev1,
                    usb_lock=threading.Lock(),
                    action="preview_frame",
                    frames=[boxes[0]],
                    scan_cfg={"lock_exposure": True, "fast_scan": False, "use_frame_ae": False},
                )
                w_prev1.run()
                self.assertEqual(tm_prev1.scan_passes[-1]["w44"], 0x02)
                self.assertEqual(tm_prev1.set_window_calls[0]["x_res"], 666)
                self.assertEqual(tm_prev1.set_window_calls[0]["y_res"], 333)

                # LS-9000 CCD Scan Mode UI visibility & independent QSettings persistence
                self.assertTrue(win._combo_ls9000_ccd_mode.isHidden())
                win._simulation_mode = False
                win.real_scanner = sc_af
                snap9 = DiagnosticSnapshot(
                    usb=tm_af.summary,
                    identity=ScannerIdentity("Nikon", "LS-9000 ED", "1.01", b""),
                    ready_sense=_ok_sense(),
                    adapter=AdapterInfo("Brownie Strip Film with G", "FH-869G", "FH-869G", {}, 0x18, "SL-1"),
                    vendor_e1_reads={},
                )
                win._holder_af_done = True
                win._on_diagnostics_ready(snap9)
                self.assertFalse(win._holder_af_done)  # reset on reconnect/diagnostics
                self.assertFalse(win._combo_ls9000_ccd_mode.isHidden())
                self.assertTrue(win._combo_scan_speed.isHidden())  # LS-5000 widget stays hidden on LS-9000
                self.assertTrue(win._gather_scan_cfg()["fast_scan"])  # default True = 표준 (3-라인)
                # Switch to Super Fine (1-라인) and save
                win._combo_ls9000_ccd_mode.setCurrentIndex(win._combo_ls9000_ccd_mode.findData(False))
                self.assertFalse(win._gather_scan_cfg()["fast_scan"])

                # LS-9000 holder swap resets _holder_af_done
                win._holder_af_done = True
                win._chk_auto_preview.setChecked(False)
                win._handle_film_state(film_ready=True, media_changed=True, from_diagnostics=False)
                self.assertFalse(win._holder_af_done)

                win._save_settings()
            finally:
                _close_window_cleanly(win)

            # Verify independent QSettings round-trip for scan/af_mode and scan/ls9000_fast_scan
            s_chk = QSettings(ini_path, QSettings.IniFormat)
            self.assertEqual(s_chk.value("scan/af_mode", type=str), "once_per_holder")
            self.assertTrue(s_chk.value("scan/autofocus", False, type=bool))
            self.assertFalse(s_chk.value("scan/ls9000_fast_scan", True, type=bool))
            self.assertFalse(s_chk.value("scan/ls5000_fast_scan", True, type=bool))

    # 5) LS-9000 panorama tile planner (6x9 1T, 6x12 2T, 6x17 3T equal overlap) & auto-align format preservation
    def test_ls9000_panorama_tile_planner_and_auto_align_format_preservation(self) -> None:
        # 5a) 6x4.5 / 6x6 / 6x7 / 6x9 (83.5 mm) -> 1 tile
        for h_single in (43.5, 58.5, 71.0, 78.0, 83.5, 83.67):
            p1 = plan_ls9000_panorama_tiles_mm(6.0, h_single)
            self.assertEqual(len(p1), 1, f"h={h_single}")
            self.assertEqual(estimate_ls9000_panorama_tile_count(h_single), 1)

        # 5b) 6x12 (114.0 mm) -> 2 tiles (2T)
        p612 = plan_ls9000_panorama_tiles_mm(10.0, 114.0, hw_start_mm=16.0)
        self.assertEqual(len(p612), 2)
        self.assertEqual(estimate_ls9000_panorama_tile_count(114.0, y_mm=10.0, hw_start_mm=16.0), 2)
        self.assertLessEqual(p612[0].req_h_mm, 74.0 + 1e-6)
        self.assertLessEqual(p612[1].req_h_mm, 63.0 + 1e-6)
        self.assertGreaterEqual(p612[1].expected_overlap_prev_mm, 12.0 - 1e-6)
        self.assertAlmostEqual(p612[-1].req_y_mm + p612[-1].req_h_mm, 124.0, places=3)

        # 5c) 6x17 (168..176 mm, preset 174.5 mm) -> exactly 3 equal-overlap tiles (3T)
        for h_617 in (168.0, 170.0, 174.5, 176.0):
            p617 = plan_ls9000_panorama_tiles_mm(8.0, h_617, hw_start_mm=14.0)
            self.assertEqual(len(p617), 3, f"h_617={h_617}")
            self.assertEqual(estimate_ls9000_panorama_tile_count(h_617, y_mm=8.0, hw_start_mm=14.0), 3)
            self.assertLessEqual(p617[0].req_h_mm, 74.0 + 1e-6)
            self.assertLessEqual(p617[1].req_h_mm, 63.0 + 1e-6)
            self.assertLessEqual(p617[2].req_h_mm, 63.0 + 1e-6)
            self.assertAlmostEqual(p617[1].expected_overlap_prev_mm, p617[2].expected_overlap_prev_mm, places=4)
            self.assertGreaterEqual(p617[1].expected_overlap_prev_mm, 12.0 - 1e-6)
            self.assertAlmostEqual(p617[-1].req_y_mm + p617[-1].req_h_mm, 8.0 + h_617, places=3)

        # 5d) Headless GUI: auto-align preserves medium-format preset length/pitch & handles centered 6x12 (y=44mm)
        _ensure_qapp()
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "ls9000_align.ini")
            s_align = QSettings(ini_path, QSettings.IniFormat)
            s_align.setValue("app/auto_preview", False)
            win = CoolscanMainWindow(
                initial_simulation=False,
                auto_connect=False,
                enable_film_watch=False,
                settings=s_align,
            )
            try:
                _wait_window_ready(win)
                tm9 = _ThreeLineLS9000MockTransport()
                sc9 = CoolscanScanner(transport=tm9)
                sc9.profile = ScannerProfile.for_model("LS-9000 ED")
                sc9.profile.holder_vpd_page = 0x18
                sc9._profile_loaded = True
                sc9._adapter = AdapterInfo("Brownie Strip Film with G", "FH-869G", "FH-869G", {}, 0x18, "SL-1")
                win.real_scanner = sc9
                win._connected_adapter = "FH-869G"
                win._strip_len_mm = 202.0
                win._strip_height_mm = 53.5
                win._combo_film_type.setCurrentIndex(win._combo_film_type.findData("slide_positive"))
                win._sync_ls9000_ui(auto_apply_holder_preset=False)

                # Build synthetic 202mm slide strip overview (2 px/mm -> 404 rows x 107 cols)
                # Case A: 3 cuts of 6x6 (flen=58.5, pitch=62.5) starting at y=7.0mm
                n_y, n_x = 404, 107
                ov_66 = np.full((n_y, n_x, 3), 2600, dtype=np.uint16)  # dark slide Dmax film base / borders
                for i in range(3):
                    r0 = int(round((7.0 + i * 62.5) * 2.0))
                    r1 = int(round((7.0 + i * 62.5 + 58.5) * 2.0))
                    ov_66[r0:r1, 8 : n_x - 8, :] = 38000
                win._on_strip_ready(
                    ScanResult(
                        rgb=ov_66, ir=None, dpi=83, bit_depth=16,
                        width_px=n_x, height_px=n_y, x_mm=0.0, y_mm=0.0, w_mm=53.5, h_mm=202.0,
                    )
                )
                win._apply_ls9000_preset("mf_66")
                orig_flen = float(win._spin_flen.value())
                orig_pitch = float(win._spin_pitch.value())
                win._on_auto_align_frames_clicked()
                self.assertAlmostEqual(float(win._spin_flen.value()), orig_flen, places=2)
                self.assertAlmostEqual(float(win._spin_pitch.value()), orig_pitch, places=2)
                self.assertEqual(len(win._strip_canvas.frames), 3)
                self.assertAlmostEqual(win._strip_canvas.frames[0].y_mm, 7.0, delta=2.5)

                # Case B: Single-cut 6x12 panorama (114.0 mm) centered at y=44.0mm (past old 22mm cap!)
                ov_612 = np.full((n_y, n_x, 3), 2600, dtype=np.uint16)
                ov_612[int(round(44.0 * 2.0)) : int(round((44.0 + 114.0) * 2.0)), 8 : n_x - 8, :] = 38000
                win._on_strip_ready(
                    ScanResult(
                        rgb=ov_612, ir=None, dpi=83, bit_depth=16,
                        width_px=n_x, height_px=n_y, x_mm=0.0, y_mm=0.0, w_mm=53.5, h_mm=202.0,
                    )
                )
                win._apply_ls9000_preset("mf_612")
                win._spin_offset.setValue(4.0)  # intentionally misplace start far from 44.0mm
                win._on_relayout_clicked()
                win._on_auto_align_frames_clicked()
                self.assertEqual(len(win._strip_canvas.frames), 1)
                self.assertAlmostEqual(float(win._spin_flen.value()), 114.0, places=2)
                self.assertAlmostEqual(win._strip_canvas.frames[0].y_mm, 44.0, delta=3.0)
                self.assertIn("파노라마 2타일", win._frame_list.item(0).text())

                # Case C: 6x17 preset shows "파노라마 3타일" and 6x9 shows no panorama tag
                win._apply_ls9000_preset("mf_617")
                self.assertIn("파노라마 3타일", win._frame_list.item(0).text())
                win._apply_ls9000_preset("mf_69")
                self.assertNotIn("파노라마", win._frame_list.item(0).text())
            finally:
                _close_window_cleanly(win)


if __name__ == "__main__":
    unittest.main(verbosity=2)
