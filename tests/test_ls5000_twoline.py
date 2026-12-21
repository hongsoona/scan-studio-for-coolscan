# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit & mocked-hardware tests for LS-5000 4000 DPI 2-line fast-scan and locked exposures."""
from __future__ import annotations

from pathlib import Path
import struct
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coolscan import (
    CoolscanScanner,
    ScanTruncationInfo,
    SimulatedCoolscanScanner,
    compute_two_line_wire_geometry,
    parse_truncation_cooperation_record,
    trim_two_line_buffers,
    unpack_read28_two_line_pairs_16,
    unpack_read28_two_line_pairs_into_16,
    use_ls5000_two_line,
)
from coolscan.hdr_exposure import compute_high_pass_exposures
from coolscan.sense_codes import SenseInfo, decode_sense
from coolscan.transport import DeviceSummary, ScannerTransport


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
    with_87_header: bool = True,
    rec_type: int = 6,
    position_flags: int = 0x0103,
    per_color_first: int = 2,
    per_color_last: int = 4,
    all_colors_first: int = 6,
    all_colors_last: int = 8,
    lines_first: int = 3,
    lines_last: int = 2,
) -> bytes:
    """Construct a Table 2-11-5-3 (TRUNCATED BY DRIVER TYPE2) cooperation record."""
    rec = bytearray(27)
    rec[0] = rec_type & 0xFF
    rec[5] = position_flags & 0xFF
    rec[6] = (position_flags >> 8) & 0xFF
    rec[7:9] = int(per_color_first).to_bytes(2, "big")
    rec[9:11] = int(per_color_last).to_bytes(2, "big")
    rec[11:13] = int(all_colors_first).to_bytes(2, "big")
    rec[13:15] = int(all_colors_last).to_bytes(2, "big")
    rec[19:21] = int(lines_first).to_bytes(2, "big")
    rec[21:23] = int(lines_last).to_bytes(2, "big")
    if not with_87_header:
        return bytes(rec)
    hdr = bytes([0x87, 0x00]) + len(rec).to_bytes(4, "big")
    return hdr + bytes(rec)


def _pack_two_line_pairs(
    rgb_full: np.ndarray,
    ir_full: np.ndarray | None,
    *,
    bytes_per_pixel: int = 2,
    shift_bits: int = 0,
    first_pad: int = 0,
    tail_pad: int = 0,
) -> bytes:
    """Encode (total_pairs*2, lw, 3) [+ optional IR] into LS-5000 2-line READ(0x28) wire format."""
    total_rows, lw = int(rgb_full.shape[0]), int(rgb_full.shape[1])
    assert total_rows % 2 == 0
    n_pairs = total_rows // 2
    n_colors = 4 if ir_full is not None else 3
    lead_bytes = bytes([0xAA]) * first_pad
    end_bytes = bytes([0x55]) * tail_pad
    out = bytearray()
    for p in range(n_pairs):
        out.extend(lead_bytes)
        for c in range(n_colors):
            if c < 3:
                line_a = rgb_full[2 * p, ::-1, c]
                line_b = rgb_full[2 * p + 1, ::-1, c]
            else:
                assert ir_full is not None
                line_a = ir_full[2 * p, ::-1]
                line_b = ir_full[2 * p + 1, ::-1]
            if bytes_per_pixel == 2:
                va = (line_a >> shift_bits).astype(">u2")
                vb = (line_b >> shift_bits).astype(">u2")
                inter = np.empty(lw * 2, dtype=">u2")
                inter[0::2] = va
                inter[1::2] = vb
                out.extend(inter.tobytes())
            else:
                va = (line_a >> 8).astype(np.uint8)
                vb = (line_b >> 8).astype(np.uint8)
                inter = np.empty(lw * 2, dtype=np.uint8)
                inter[0::2] = va
                inter[1::2] = vb
                out.extend(inter.tobytes())
        out.extend(end_bytes)
    return bytes(out)


class _TwoLineMockTransport(ScannerTransport):
    """Mock Nikon Coolscan transport supporting 2-line 0x09/80 -> 0x87 cooperation & 0x05/24 halving."""

    def __init__(
        self,
        product: str,
        *,
        truncation: ScanTruncationInfo | None = None,
        emit_cooperation: bool = False,
        reject_first_read_0524: bool = False,
        expected_rgb_full: np.ndarray | None = None,
        expected_ir_full: np.ndarray | None = None,
    ) -> None:
        self.product = product
        self._is_ls5000 = "LS-5000" in product
        self._is_ls9000 = "LS-9000" in product
        self._is_ls50 = "LS-50" in product and not self._is_ls5000
        bus = "usb" if (self._is_ls50 or self._is_ls5000) else "firewire"
        pid = 0x4003 if self._is_ls9000 else (0x4002 if self._is_ls5000 else (0x4001 if self._is_ls50 else 0x4000))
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
        self._truncation = truncation
        self._emit_cooperation = emit_cooperation
        self._reject_first_read_0524 = reject_first_read_0524
        self._expected_rgb_full = expected_rgb_full
        self._expected_ir_full = expected_ir_full

        self.set_window_calls: list[dict] = []
        self.scan_passes: list[dict] = []
        self.read87_calls: list[int] = []
        self.read28_xfer_lens: list[int] = []
        self._active_windows: dict[int, dict] = {}
        self._last_scan_windows: list[int] = []
        self._coop_sent_for_pass = False
        self._rejected_0524_once = False
        self._wire_bytes: bytes = b""
        self._wire_cursor: int = 0
        self.ae_exposures = {1: 91000, 2: 123000, 3: 147000}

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

    def _prepare_pass_wire_stream(self) -> None:
        w1 = self._active_windows.get(1, {})
        lw = max(1, int(w1.get("w_mud", 16)) // max(1, 4000 // max(1, int(w1.get("x_res", 4000)))))
        lh = max(1, int(w1.get("h_mud", 16)) // max(1, 4000 // max(1, int(w1.get("y_res", 4000)))))
        n_colors = len(self._last_scan_windows) or 3
        bpp = int(w1.get("bpp", 16))
        bytes_per_pixel = 2 if bpp > 8 else 1
        two_line = int(w1.get("w44", 0x02)) == 0x40
        if two_line:
            raw_1line = n_colors * lw * bytes_per_pixel
            padded_1line = ((raw_1line + 511) // 512) * 512 if (self._is_ls50 or self._is_ls5000) else raw_1line
            first_pad, wire_pair_bytes, lines_first, _, total_pairs = compute_two_line_wire_geometry(
                raw_1line, padded_1line, lh, self._truncation
            )
            payload_bytes = n_colors * lw * 2 * bytes_per_pixel
            tail_pad = wire_pair_bytes - first_pad - payload_bytes
            total_rows = total_pairs * 2
            if self._expected_rgb_full is not None and self._expected_rgb_full.shape[:2] == (total_rows, lw):
                rgb_full = self._expected_rgb_full
                ir_full = self._expected_ir_full if n_colors >= 4 else None
            else:
                yy = np.arange(total_rows, dtype=np.uint16)[:, None]
                xx = np.arange(lw, dtype=np.uint16)[None, :]
                r = ((yy * 131 + xx * 17 + 1000) % 60000).astype(np.uint16)
                g = ((yy * 97 + xx * 29 + 2000) % 60000).astype(np.uint16)
                b = ((yy * 53 + xx * 41 + 3000) % 60000).astype(np.uint16)
                rgb_full = np.stack([r, g, b], axis=-1)
                ir_full = ((yy * 71 + xx * 13 + 4000) % 60000).astype(np.uint16) if n_colors >= 4 else None
            self._wire_bytes = _pack_two_line_pairs(
                rgb_full, ir_full,
                bytes_per_pixel=bytes_per_pixel,
                shift_bits=0,
                first_pad=first_pad,
                tail_pad=tail_pad,
            )
        else:
            raw_1line = n_colors * lw * bytes_per_pixel
            padded_1line = ((raw_1line + 511) // 512) * 512 if (self._is_ls50 or self._is_ls5000) else raw_1line
            self._wire_bytes = bytes([0x40]) * (padded_1line * lh)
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
        if op in (0x00, 0x15, 0x16, 0x17, 0xC0, 0xC1, 0xE0):
            return b"", _ok_sense()

        if op == 0xE1:
            return bytes(max(13, alloc_len))[:alloc_len], _ok_sense()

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
                code = b"120Strip" if self._is_ls9000 else b"6Strip"
                buf[5 : 5 + len(code)] = code
                return bytes(buf[:alloc_len]), _ok_sense()
            inq = bytearray(96)
            inq[8:16] = b"Nikon   "
            inq[16:32] = self.product.encode("ascii").ljust(16, b" ")[:16]
            inq[32:36] = b"1.02"
            return bytes(inq[:alloc_len]), _ok_sense()

        if op == 0x2A:
            return b"", _ok_sense()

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
                "wid": wid,
                "x_res": x_res,
                "y_res": y_res,
                "x_off": x_off,
                "y_off": y_off,
                "w_mud": w_mud,
                "h_mud": h_mud,
                "bpp": bpp,
                "scan_kind": scan_kind,
                "w44": w44,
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
            wids = list(data_out)
            if self._emit_cooperation and not self._coop_sent_for_pass and 1 in wids:
                self._coop_sent_for_pass = True
                return b"", _sense_key_asc(0x09, 0x80, 0x06)
            self._last_scan_windows = wids
            self._coop_sent_for_pass = False
            self._rejected_0524_once = False
            exps = {
                wid: int(self._active_windows[wid]["exp"])
                for wid in (1, 2, 3)
                if wid in self._active_windows
            }
            w1 = self._active_windows.get(1, {})
            if w1.get("scan_kind") == 0x01:
                self.scan_passes.append({"wids": wids, "exposures": exps, "w44": w1.get("w44")})
                self._prepare_pass_wire_stream()
            return b"", _ok_sense()

        if op == 0x28:
            dtc = cdb[2]
            xfer_len = (cdb[6] << 16) | (cdb[7] << 8) | cdb[8]
            if dtc == 0x87:
                self.read87_calls.append(xfer_len)
                t = self._truncation or ScanTruncationInfo()
                full_rec = _build_truncation_record(
                    with_87_header=True,
                    position_flags=t.position_flags,
                    per_color_first=t.per_color_first,
                    per_color_last=t.per_color_last,
                    all_colors_first=t.all_colors_first,
                    all_colors_last=t.all_colors_last,
                    lines_first=t.lines_first,
                    lines_last=t.lines_last,
                )
                return full_rec[:xfer_len], _ok_sense()
            self.read28_xfer_lens.append(xfer_len)
            if self._reject_first_read_0524 and not self._rejected_0524_once and self._wire_cursor == 0:
                self._rejected_0524_once = True
                return b"", _sense_key_asc(0x05, 0x24, 0x00)
            chunk = self._wire_bytes[self._wire_cursor : self._wire_cursor + xfer_len]
            self._wire_cursor += len(chunk)
            return chunk, _ok_sense()

        return b"", _ok_sense()


class TestLs5000TwoLine(unittest.TestCase):
    # 1) Activation predicate strict isolation
    def test_use_ls5000_two_line_predicate_isolation(self) -> None:
        self.assertTrue(use_ls5000_two_line("LS-5000", 1, 4000, 4000, True))
        # Must block every non-LS-5000 model
        for model in ("LS-50", "LS-4000", "LS-9000", "LS-4000-SIM", ""):
            self.assertFalse(use_ls5000_two_line(model, 1, 4000, 4000, True), model)
        # Must block pitch != 1, x_dpi != 4000, y_dpi != 4000, fast_scan=False
        self.assertFalse(use_ls5000_two_line("LS-5000", 2, 4000, 4000, True))
        self.assertFalse(use_ls5000_two_line("LS-5000", 1, 2000, 4000, True))
        self.assertFalse(use_ls5000_two_line("LS-5000", 1, 4000, 2000, True))
        self.assertFalse(use_ls5000_two_line("LS-5000", 1, 4000, 4000, False))

    # 2) Table 2-11-5-3 cooperation record parsing & wire geometry math
    def test_parse_truncation_cooperation_record_and_wire_geometry(self) -> None:
        for with_hdr in (True, False):
            raw = _build_truncation_record(
                with_87_header=with_hdr,
                position_flags=0x0205,
                per_color_first=2,
                per_color_last=4,
                all_colors_first=6,
                all_colors_last=10,
                lines_first=3,
                lines_last=1,
            )
            info = parse_truncation_cooperation_record(raw)
            self.assertIsNotNone(info)
            assert info is not None
            self.assertEqual(info.position_flags, 0x0205)
            self.assertEqual(info.per_color_first, 2)
            self.assertEqual(info.per_color_last, 4)
            self.assertEqual(info.all_colors_first, 6)
            self.assertEqual(info.all_colors_last, 10)
            self.assertEqual(info.lines_first, 3)
            self.assertEqual(info.lines_last, 1)
            self.assertEqual(info.row_first, 8)
            self.assertEqual(info.row_last, 14)
            self.assertEqual(info.first_pad, 16)
            self.assertEqual(info.wire_pair_bytes(100), (100 + 8 + 14) * 2)
            self.assertEqual(info.total_pairs(11), (11 + 3 + 1 + 1) // 2)
            geom = compute_two_line_wire_geometry(100, 512, 11, info)
            self.assertEqual(geom, (16, 244, 3, 1, 8))

        # Fallback geometry when truncation is None
        self.assertEqual(compute_two_line_wire_geometry(100, 512, 11, None), (0, 1024, 0, 0, 6))

        # Invalid records cleanly rejected
        self.assertIsNone(parse_truncation_cooperation_record(b""))
        self.assertIsNone(parse_truncation_cooperation_record(bytes(22)))
        self.assertIsNone(parse_truncation_cooperation_record(_build_truncation_record(with_87_header=True, rec_type=5)))
        self.assertIsNone(parse_truncation_cooperation_record(_build_truncation_record(with_87_header=False, rec_type=7)))
        self.assertIsNone(parse_truncation_cooperation_record(bytes([0x87]) + bytes(27)))  # < 29 bytes

    # 3) Unpack deinterleaving, X-mirroring, shift_bits, 8-bit promotion, padding, and trim
    def test_unpack_two_line_pairs_16bit_8bit_padding_and_trim(self) -> None:
        rng = np.random.default_rng(5000)
        lw = 19
        lh = 11
        lines_first, lines_last = 3, 2
        total_pairs = (lh + lines_first + lines_last + 1) // 2  # 8 pairs -> 16 rows
        total_rows = total_pairs * 2

        # 16-bit RGB+IR with shift_bits=2 (14-bit ADC -> 16-bit) and non-zero first_pad + tail_pad
        raw_14 = rng.integers(0, 16384, size=(total_rows, lw, 3), dtype=np.uint16)
        rgb_exp = (raw_14 << np.uint16(2)).astype(np.uint16)
        ir_exp = (rng.integers(0, 16384, size=(total_rows, lw), dtype=np.uint16) << np.uint16(2)).astype(np.uint16)
        first_pad, tail_pad = 12, 20
        wire_pair_bytes = first_pad + 4 * lw * 2 * 2 + tail_pad
        wire = _pack_two_line_pairs(
            rgb_exp, ir_exp, bytes_per_pixel=2, shift_bits=2, first_pad=first_pad, tail_pad=tail_pad
        )

        # Chunked unpacking via unpack_read28_two_line_pairs_into_16
        rgb_out = np.zeros((total_rows, lw, 3), dtype=np.uint16)
        ir_out = np.zeros((total_rows, lw), dtype=np.uint16)
        unpack_read28_two_line_pairs_into_16(
            wire[: 3 * wire_pair_bytes], lw, 4, 2, 2, wire_pair_bytes, first_pad, 3, rgb_out, pair_offset=0, ir_out=ir_out
        )
        unpack_read28_two_line_pairs_into_16(
            wire[3 * wire_pair_bytes :], lw, 4, 2, 2, wire_pair_bytes, first_pad, total_pairs - 3, rgb_out, pair_offset=3, ir_out=ir_out
        )
        self.assertTrue(np.array_equal(rgb_out, rgb_exp))
        self.assertTrue(np.array_equal(ir_out, ir_exp))

        # Trim lines_first + tail -> exact height lh
        rgb_trim, ir_trim = trim_two_line_buffers(rgb_out, ir_out, lh=lh, lines_first=lines_first)
        self.assertEqual(rgb_trim.shape, (lh, lw, 3))
        assert ir_trim is not None
        self.assertEqual(ir_trim.shape, (lh, lw))
        self.assertTrue(np.array_equal(rgb_trim, rgb_exp[lines_first : lines_first + lh]))
        self.assertTrue(np.array_equal(ir_trim, ir_exp[lines_first : lines_first + lh]))

        # 8-bit RGB promotion ((v << 8) | v) + X-mirroring via convenience wrapper
        u8_vals = rng.integers(0, 256, size=(6, lw, 3), dtype=np.uint8)
        rgb8_exp = (u8_vals.astype(np.uint16) << np.uint16(8)) | u8_vals.astype(np.uint16)
        wire8 = _pack_two_line_pairs(rgb8_exp, None, bytes_per_pixel=1, first_pad=4, tail_pad=8)
        got8, got8_ir = unpack_read28_two_line_pairs_16(
            wire8, lw, 3, 1, 0, 4 + 3 * lw * 2 + 8, 4, 3
        )
        self.assertIsNone(got8_ir)
        self.assertTrue(np.array_equal(got8, rgb8_exp))

    # 4) Mocked CoolscanScanner: w[44], 0x09/80 -> 0x87 cooperation, 0x05/24 halving, exposure preservation
    def test_mocked_ls5000_two_line_protocol_cooperation_halving_and_exposures(self) -> None:
        # 4a) w[44] == 0x40 ONLY for LS-5000 at 4000 DPI fast_scan=True; 0x02 everywhere else
        for product, dpi, fast_scan, exp_w44 in (
            ("LS-5000 ED", 4000, True, 0x40),
            ("LS-5000 ED", 4000, False, 0x02),
            ("LS-5000 ED", 2000, True, 0x02),
            ("LS-50 ED", 4000, True, 0x02),
            ("LS-4000 ED", 4000, True, 0x02),
            ("LS-9000 ED", 4000, False, 0x02),
            ("LS-9000 ED", 800, True, 0x02),
        ):
            tm = _TwoLineMockTransport(product)
            sc = CoolscanScanner(transport=tm)
            sc.scan_window(
                0.53, 2.0, 0.25, 0.25, dpi=dpi, include_ir=False, skip_ae=True,
                film_type="color_negative", fast_scan=fast_scan,
            )
            scan_w = [w for w in tm.set_window_calls if w["wid"] == 1 and w["scan_kind"] == 0x01]
            self.assertTrue(scan_w, f"{product} dpi={dpi} fast={fast_scan}")
            self.assertEqual(scan_w[-1]["w44"], exp_w44, f"{product} dpi={dpi} fast={fast_scan}")

        # 4b) Full LS-5000 4000 DPI 2-line scan with 0x09/80 -> 0x87 truncation + 0x05/24 chunk halving + exact pixels
        trunc = ScanTruncationInfo(
            position_flags=0x0101,
            per_color_first=2,
            per_color_last=2,
            all_colors_first=4,
            all_colors_last=6,
            lines_first=2,
            lines_last=1,
        )
        # Choose tiny 4000 DPI window -> ~16 px wide x 32 px tall (exact multiple of pitch=1, > 1 chunk so halving triggers)
        w_mm = 16 * 25.4 / 4000.0
        h_mm = 32 * 25.4 / 4000.0
        lw, lh = 16, 32
        total_pairs = trunc.total_pairs(lh)  # (32 + 2 + 1 + 1) // 2 = 18 pairs
        rng = np.random.default_rng(99)
        rgb_full = rng.integers(500, 62000, size=(total_pairs * 2, lw, 3), dtype=np.uint16)
        ir_full = rng.integers(500, 62000, size=(total_pairs * 2, lw), dtype=np.uint16)

        tm2 = _TwoLineMockTransport(
            "LS-5000 ED",
            truncation=trunc,
            emit_cooperation=True,
            reject_first_read_0524=True,
            expected_rgb_full=rgb_full,
            expected_ir_full=ir_full,
        )
        sc2 = CoolscanScanner(transport=tm2)
        locked_exp = {1: 111000, 2: 145000, 3: 173000}
        res2 = sc2.scan_window(
            0.53, 2.0, w_mm, h_mm, dpi=4000, include_ir=True, skip_ae=True,
            film_type="color_negative", fast_scan=True, locked_exposures=locked_exp,
        )
        # Verify 0x87 6-byte header + full (6 + 27 = 33B) read
        self.assertEqual(tm2.read87_calls, [6, 33])
        # Verify 0x05/24 halving occurred on first READ(0x28): second xfer_len == first // 2
        self.assertGreaterEqual(len(tm2.read28_xfer_lens), 2)
        self.assertEqual(tm2.read28_xfer_lens[1], tm2.read28_xfer_lens[0] // 2)
        # Verify exact trimmed RGB + IR pixels
        self.assertEqual(res2.rgb.shape, (lh, lw, 3))
        assert res2.ir is not None
        self.assertEqual(res2.ir.shape, (lh, lw))
        self.assertTrue(np.array_equal(res2.rgb, rgb_full[trunc.lines_first : trunc.lines_first + lh]))
        self.assertTrue(np.array_equal(res2.ir, ir_full[trunc.lines_first : trunc.lines_first + lh]))
        # Exposure preservation: 100% of locked_exp (NEVER halved!)
        self.assertEqual(tm2.scan_passes[0]["w44"], 0x40)
        self.assertEqual(tm2.scan_passes[0]["exposures"], locked_exp)
        self.assertEqual(res2.exposures, locked_exp)

        # 4c) Dual Exposure in LS-5000 2-line mode preserves 100% Pass 1 & exact Pass 2 exposures (never halved)
        tm_de = _TwoLineMockTransport("LS-5000 ED", emit_cooperation=False)
        sc_de = CoolscanScanner(transport=tm_de)
        res_de = sc_de.scan_window(
            0.53, 2.0, w_mm, h_mm, dpi=4000, include_ir=False, skip_ae=True,
            film_type="slide_positive", fast_scan=True, dual_exposure=True, dual_exposure_ev=1.5,
            locked_exposures=locked_exp,
        )
        self.assertEqual(len(tm_de.scan_passes), 2)
        self.assertEqual(tm_de.scan_passes[0]["w44"], 0x40)
        self.assertEqual(tm_de.scan_passes[1]["w44"], 0x40)
        self.assertEqual(tm_de.scan_passes[0]["exposures"], locked_exp)
        expected_high = compute_high_pass_exposures(locked_exp, 1.5, max_exposure=600_000)
        self.assertEqual(tm_de.scan_passes[1]["exposures"], expected_high)
        self.assertEqual(res_de.exposures, locked_exp)

        # 4d) SimulatedCoolscanScanner respects locked_exposures & fast_scan cleanly
        sim = SimulatedCoolscanScanner(adapter_model="SA-21")
        sim_res = sim.scan_window(
            0.53, 2.0, 24.0, 36.0, dpi=400, include_ir=False, skip_ae=True,
            fast_scan=True, locked_exposures=locked_exp,
        )
        self.assertEqual(sim_res.exposures, locked_exp)


if __name__ == "__main__":
    unittest.main(verbosity=2)
