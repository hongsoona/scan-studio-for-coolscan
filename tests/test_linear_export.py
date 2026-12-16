# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit and headless GUI tests for 16-bit Linear Raw TIFF export (linear_tif / linear_both)."""
from __future__ import annotations

import os
from pathlib import Path
import struct
import sys
import tempfile
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PIL import Image
from PyQt5.QtCore import QCoreApplication, QSettings
from PyQt5.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coolscan import (
    RenderParams,
    develop_film_frame,
    prepare_linear_raw_frame,
    remove_dust_ir_density,
)
from coolscan import it8_calibration as it8
from coolscan.gui import main_window as mw_mod
from coolscan.gui.main_window import CoolscanMainWindow, ExportWorker, _export_scan_result
from coolscan.scanner import ScanResult


def _parse_tiff_ifd(path: Path) -> dict[int, tuple[int, int, bytes]]:
    """Parse baseline TIFF IFD tags -> {tag_id: (field_type, count, raw_value_bytes)}."""
    raw = path.read_bytes()
    endian = "<" if raw[:2] == b"II" else ">"
    magic = struct.unpack(endian + "H", raw[2:4])[0]
    assert magic == 42, f"Not a valid classic TIFF: magic={magic}"
    ifd_off = struct.unpack(endian + "I", raw[4:8])[0]
    n_entries = struct.unpack(endian + "H", raw[ifd_off : ifd_off + 2])[0]
    type_sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1}
    tags: dict[int, tuple[int, int, bytes]] = {}
    for i in range(n_entries):
        entry = raw[ifd_off + 2 + 12 * i : ifd_off + 14 + 12 * i]
        tag, ftype, count = struct.unpack(endian + "HHI", entry[:8])
        val_field = entry[8:12]
        nbytes = type_sizes.get(ftype, 1) * count
        if nbytes <= 4:
            payload = val_field[:nbytes]
        else:
            off = struct.unpack(endian + "I", val_field)[0]
            payload = raw[off : off + nbytes]
        tags[tag] = (ftype, count, payload)
    return tags


def _tiff_endian(path: Path) -> str:
    return "<" if path.read_bytes()[:2] == b"II" else ">"


def _read_tiff_rgb_u16(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    assert bgr is not None, f"Failed to decode TIFF: {path}"
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _make_scan_result(
    landscape_rgb: np.ndarray,
    landscape_ir: np.ndarray | None = None,
    dpi: int = 4000,
    bit_depth: int = 16,
) -> ScanResult:
    """Wrap landscape (H, W, 3) array in scanner-native (Y=W, X=H, 3) layout for _orient_scan_landscape."""
    raw_rgb = np.ascontiguousarray(np.transpose(landscape_rgb, (1, 0, 2)))
    raw_ir = np.ascontiguousarray(np.transpose(landscape_ir, (1, 0))) if landscape_ir is not None else None
    return ScanResult(
        rgb=raw_rgb,
        ir=raw_ir,
        dpi=dpi,
        bit_depth=bit_depth,
        width_px=int(raw_rgb.shape[1]),
        height_px=int(raw_rgb.shape[0]),
        x_mm=0.53,
        y_mm=2.0,
        w_mm=24.0,
        h_mm=36.0,
    )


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
    if win._worker is not None and win._worker.isRunning():
        win._worker.wait(5000)
    win._export_worker.stop()
    win._export_worker.wait(5000)
    win._preview_worker.stop()
    win._preview_worker.wait(5000)
    win.close()
    QCoreApplication.processEvents()


class TestLinearRawTiffExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])
        cls._tmp = tempfile.TemporaryDirectory()
        # Build a valid ICC v2 profile once for ICC bypass / confirmation-JPG embedding tests
        cls._icc_bytes = it8.build_builtin_output_icc("Display P3")
        cls._icc_path = Path(cls._tmp.name) / "test_slide_it8.icc"
        cls._icc_path.write_bytes(cls._icc_bytes)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    # 1) linear_tif bit-identity, Gamma 1.0 purity, uncompressed 16-bit TIFF IFD, uint8 promotion
    def test_linear_tif_bit_identity_gamma1_purity_and_uint8_promotion(self) -> None:
        rng = np.random.default_rng(2026)
        raw16 = rng.integers(0, 65536, size=(96, 144, 3), dtype=np.uint16)

        # Direct helper checks: uint16 bit-identical, uint8 -> * 257, 2D / 1-ch / 4-ch safe handling
        prep16 = prepare_linear_raw_frame(raw16)
        self.assertEqual(prep16.dtype, np.uint16)
        self.assertEqual(prep16.shape, raw16.shape)
        self.assertTrue(prep16.flags["C_CONTIGUOUS"])
        self.assertTrue(np.array_equal(prep16, raw16))

        raw8 = rng.integers(0, 256, size=(48, 72, 3), dtype=np.uint8)
        prep8 = prepare_linear_raw_frame(raw8)
        self.assertEqual(prep8.dtype, np.uint16)
        self.assertTrue(np.array_equal(prep8, raw8.astype(np.uint16) * np.uint16(257)))

        gray2d = raw16[:, :, 0]
        self.assertEqual(prepare_linear_raw_frame(gray2d).shape, (96, 144, 3))
        self.assertTrue(np.array_equal(prepare_linear_raw_frame(gray2d)[..., 1], gray2d))
        gray1ch = gray2d[..., None]
        self.assertTrue(np.array_equal(prepare_linear_raw_frame(gray1ch)[..., 2], gray2d))
        rgba4 = np.concatenate([raw16, np.full((96, 144, 1), 12345, dtype=np.uint16)], axis=-1)
        self.assertTrue(np.array_equal(prepare_linear_raw_frame(rgba4), raw16))

        # Full _export_scan_result with extreme RenderParams + active ICC on both color_negative & slide_positive
        for film_type in ("color_negative", "slide_positive"):
            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp)
                res = _make_scan_result(raw16, landscape_ir=None, dpi=4000, bit_depth=16)
                extreme_params = RenderParams(
                    film_type=film_type,
                    exposure_ev=2.0,
                    contrast=1.5,
                    black_clip_pct=3.0,
                    white_clip_pct=3.0,
                    temperature=30.0,
                    tint=-20.0,
                    saturation=1.5,
                    sharpness=0.8,
                    ir_dust_removal=False,
                    cmy_c=6,
                    cmy_m=-4,
                    cmy_y=5,
                    cmy_d=-3,
                    slide_auto_levels=True,
                    icc_profile_path=str(self._icc_path),
                    icc_output_space="Display P3",
                    icc_embed_profile=True,
                )
                saved = _export_scan_result(
                    res=res,
                    params=extreme_params,
                    out_dir=out_dir,
                    prefix="scan",
                    fmt="linear_tif",
                    start_num=1,
                    prevent_overwrite=False,
                    jpeg_quality=95,
                    frame_index=1,
                )
                self.assertEqual(saved, ["scan_F01_linear.tif"])
                tif_path = out_dir / "scan_F01_linear.tif"
                self.assertTrue(tif_path.is_file())

                # Verify uncompressed 16-bit RGB TIFF IFD, DPI=4000, NO ICC tag (34675)
                tags = _parse_tiff_ifd(tif_path)
                endian = _tiff_endian(tif_path)
                self.assertEqual(struct.unpack(endian + "3H", tags[258][2]), (16, 16, 16))  # BitsPerSample
                self.assertEqual(struct.unpack(endian + "H", tags[259][2][:2])[0], 1)  # Compression = None
                self.assertEqual(struct.unpack(endian + "H", tags[262][2][:2])[0], 2)  # Photometric = RGB
                x_num, x_den = struct.unpack(endian + "II", tags[282][2])
                y_num, y_den = struct.unpack(endian + "II", tags[283][2])
                self.assertEqual(round(x_num / max(1, x_den)), 4000)
                self.assertEqual(round(y_num / max(1, y_den)), 4000)
                self.assertNotIn(34675, tags, f"{film_type}: _linear.tif must NEVER contain ICCProfile tag 34675")

                # Pixel values must be 100% bit-identical to raw16 (Gamma 1.0 purity)
                decoded = _read_tiff_rgb_u16(tif_path)
                self.assertEqual(decoded.dtype, np.uint16)
                self.assertTrue(np.array_equal(decoded, raw16), f"{film_type}: pixels mutated by RenderParams/ICC")

        # uint8 ScanResult exported via linear_tif -> full-scale 16-bit (arr * 257)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            res8 = _make_scan_result(raw8, landscape_ir=None, dpi=2000, bit_depth=8)
            _export_scan_result(
                res=res8,
                params=RenderParams(film_type="color_negative", ir_dust_removal=False),
                out_dir=out_dir,
                prefix="u8",
                fmt="linear_tif",
                start_num=1,
                prevent_overwrite=False,
                jpeg_quality=92,
                frame_index=1,
            )
            dec8 = _read_tiff_rgb_u16(out_dir / "u8_F01_linear.tif")
            self.assertEqual(dec8.dtype, np.uint16)
            self.assertTrue(np.array_equal(dec8, raw8.astype(np.uint16) * np.uint16(257)))

    # 2) IR dust removal (ICE) on BOTH color_negative and slide_positive
    @staticmethod
    def _synthetic_dust_pair(film_type: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build (clean_rgb16, dusty_rgb16, dusty_ir16) with a localized opaque dust speck in center."""
        h, w = 160, 220
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        gx, gy = xx / max(1, w - 1), yy / max(1, h - 1)
        if film_type == "color_negative":
            clean_f = np.stack(
                [0.42 + 0.14 * gx, 0.28 + 0.10 * gy, 0.19 + 0.08 * (1.0 - gx)],
                axis=-1,
            )
        else:
            clean_f = np.stack(
                [0.36 + 0.22 * gx, 0.44 + 0.16 * gy, 0.31 + 0.18 * (1.0 - gx)],
                axis=-1,
            )
        clean_u16 = np.clip(np.rint(clean_f * 65535.0), 1000, 64000).astype(np.uint16)
        dusty_u16 = clean_u16.copy()
        ir_u16 = np.full((h, w), 54000, dtype=np.uint16)

        # Localized opaque dust speck (radius ~3 px) in clean interior
        rr = np.hypot(yy - 80.0, xx - 110.0)
        speck = rr <= 3.2
        dusty_u16[speck] = (clean_u16[speck].astype(np.float32) * 0.18).astype(np.uint16)
        ir_u16[speck] = 9000
        return clean_u16, dusty_u16, ir_u16

    def test_linear_tif_ir_dust_removal_color_negative_and_slide_positive(self) -> None:
        for film_type in ("color_negative", "slide_positive"):
            clean_u16, dusty_u16, ir_u16 = self._synthetic_dust_pair(film_type)
            # Compute reference mask from remove_dust_ir_density with exact same params
            _, ref_mask, _ = remove_dust_ir_density(
                dusty_u16, ir_u16, dpi=2000, sensitivity=0.65, film_type=film_type, reconstruct_rgb=True
            )
            self.assertIsNotNone(ref_mask)
            assert ref_mask is not None
            n_def = int(np.count_nonzero(ref_mask > 0))
            self.assertGreater(n_def, 5, f"{film_type}: synthetic dust speck must be detected")

            for fmt in ("linear_tif", "linear_both"):
                with tempfile.TemporaryDirectory() as tmp:
                    out_dir = Path(tmp)
                    res = _make_scan_result(dusty_u16, landscape_ir=ir_u16, dpi=2000, bit_depth=16)
                    params = RenderParams(film_type=film_type, ir_dust_removal=True, ir_sensitivity=0.65)
                    _export_scan_result(
                        res=res,
                        params=params,
                        out_dir=out_dir,
                        prefix="ice",
                        fmt=fmt,
                        start_num=1,
                        prevent_overwrite=False,
                        jpeg_quality=92,
                        frame_index=1,
                    )
                    out_u16 = _read_tiff_rgb_u16(out_dir / "ice_F01_linear.tif")
                    self.assertEqual(out_u16.dtype, np.uint16)

                    # ALL normal pixels (mask == 0) must be 100% strictly bit-identical to original raw_rgb
                    normal = ref_mask == 0
                    self.assertTrue(
                        np.array_equal(out_u16[normal], dusty_u16[normal]),
                        f"{film_type}/{fmt}: normal pixels (mask==0) must be bit-identical",
                    )

                    # Repaired dust pixels (mask > 0) must move back toward clean underlying linear RGB
                    defect = ref_mask > 0
                    err_before = float(np.mean(np.abs(dusty_u16[defect].astype(np.float64) - clean_u16[defect].astype(np.float64))))
                    err_after = float(np.mean(np.abs(out_u16[defect].astype(np.float64) - clean_u16[defect].astype(np.float64))))
                    self.assertLess(
                        err_after,
                        err_before * 0.25,
                        f"{film_type}/{fmt}: IR repair failed (before={err_before:.1f}, after={err_after:.1f})",
                    )

    # 3) IR skip guards: bw_negative, ir_dust_removal=False, raw_ir=None
    def test_linear_tif_ir_skip_guards_bw_disabled_and_none(self) -> None:
        _, dusty_u16, ir_u16 = self._synthetic_dust_pair("color_negative")
        cases = [
            ("bw_negative", True, ir_u16),
            ("color_negative", False, ir_u16),
            ("slide_positive", True, None),
        ]
        for film_type, ir_enabled, ir_arr in cases:
            with self.subTest(film_type=film_type, ir_enabled=ir_enabled, has_ir=ir_arr is not None):
                with tempfile.TemporaryDirectory() as tmp:
                    out_dir = Path(tmp)
                    res = _make_scan_result(dusty_u16, landscape_ir=ir_arr, dpi=2000, bit_depth=16)
                    params = RenderParams(film_type=film_type, ir_dust_removal=ir_enabled, ir_sensitivity=0.65)
                    with mock.patch.object(mw_mod, "remove_dust_ir_density", wraps=remove_dust_ir_density) as spy_ir:
                        _export_scan_result(
                            res=res,
                            params=params,
                            out_dir=out_dir,
                            prefix="skip",
                            fmt="linear_tif",
                            start_num=1,
                            prevent_overwrite=False,
                            jpeg_quality=92,
                            frame_index=1,
                        )
                        self.assertFalse(spy_ir.called)
                    out_u16 = _read_tiff_rgb_u16(out_dir / "skip_F01_linear.tif")
                    self.assertTrue(np.array_equal(out_u16, dusty_u16))

    # 4) Geometry transforms: rotation_deg (0/90/180/270) & flip_horizontal match develop_film_frame()
    def test_linear_tif_geometry_rotation_and_flip_matches_develop(self) -> None:
        # Asymmetric non-square image with unique corner markers
        h, w = 64, 96
        img = np.full((h, w, 3), 12000, dtype=np.uint16)
        img[:12, :16] = (60000, 10000, 10000)   # TL red
        img[:12, -16:] = (10000, 55000, 10000)  # TR green
        img[-12:, :16] = (10000, 10000, 50000)  # BL blue
        img[-12:, -16:] = (45000, 45000, 10000)  # BR yellow

        for rot in (0, 90, 180, 270):
            for flip in (False, True):
                with self.subTest(rotation_deg=rot, flip_horizontal=flip):
                    prep = prepare_linear_raw_frame(img, rotation_deg=rot, flip_horizontal=flip)
                    dev_ref = develop_film_frame(
                        img,
                        RenderParams(
                            film_type="slide_positive",
                            ir_dust_removal=False,
                            sharpness=0.0,
                            linear_raw_mode=True,
                            rotation_deg=rot,
                            flip_horizontal=flip,
                        ),
                        output_16bit=True,
                    )
                    self.assertEqual(prep.shape, dev_ref.shape)
                    # Bit-exact geometry parity with develop_film_frame (tolerate <=1 LSB from float32 round-trip)
                    self.assertLessEqual(int(np.max(np.abs(prep.astype(np.int32) - dev_ref.astype(np.int32)))), 1)

                    # Also verify through _export_scan_result(..., fmt="linear_tif")
                    with tempfile.TemporaryDirectory() as tmp:
                        out_dir = Path(tmp)
                        res = _make_scan_result(img, landscape_ir=None, dpi=2000, bit_depth=16)
                        _export_scan_result(
                            res=res,
                            params=RenderParams(
                                film_type="color_negative",
                                ir_dust_removal=False,
                                rotation_deg=rot,
                                flip_horizontal=flip,
                            ),
                            out_dir=out_dir,
                            prefix="geo",
                            fmt="linear_tif",
                            start_num=1,
                            prevent_overwrite=False,
                            jpeg_quality=92,
                            frame_index=1,
                        )
                        disk_u16 = _read_tiff_rgb_u16(out_dir / "geo_F01_linear.tif")
                        self.assertTrue(np.array_equal(disk_u16, prep))

    # 5) linear_tif vs linear_both, ICC embedding rules, prevent_overwrite, and ExportWorker
    def test_export_linear_tif_vs_linear_both_icc_rules_prevent_overwrite_and_worker(self) -> None:
        rng = np.random.default_rng(77)
        raw16 = rng.integers(3000, 58000, size=(80, 120, 3), dtype=np.uint16)
        res = _make_scan_result(raw16, landscape_ir=None, dpi=4000, bit_depth=16)
        icc_params = RenderParams(
            film_type="slide_positive",
            ir_dust_removal=False,
            sharpness=0.0,
            icc_profile_path=str(self._icc_path),
            icc_output_space="Display P3",
            icc_embed_profile=True,
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)

            # 5a) linear_tif NEVER invokes develop_film_frame / develop_film_frame_pair; saves ONLY _linear.tif without ICC
            with mock.patch.object(mw_mod, "develop_film_frame", side_effect=AssertionError("must skip develop")), \
                    mock.patch.object(mw_mod, "develop_film_frame_pair", side_effect=AssertionError("must skip develop")):
                saved_tif = _export_scan_result(
                    res=res,
                    params=icc_params,
                    out_dir=out_dir,
                    prefix="slide",
                    fmt="linear_tif",
                    start_num=1,
                    prevent_overwrite=True,
                    jpeg_quality=95,
                    frame_index=1,
                )
            self.assertEqual(saved_tif, ["slide_F01_linear.tif"])
            self.assertFalse((out_dir / "slide_F01.jpg").exists())
            self.assertNotIn(34675, _parse_tiff_ifd(out_dir / "slide_F01_linear.tif"))
            self.assertTrue(np.array_equal(_read_tiff_rgb_u16(out_dir / "slide_F01_linear.tif"), raw16))

            # 5b) prevent_overwrite=True increments cleanly when _linear.tif already exists
            orig_bytes = (out_dir / "slide_F01_linear.tif").read_bytes()
            saved_dup = _export_scan_result(
                res=res,
                params=icc_params,
                out_dir=out_dir,
                prefix="slide",
                fmt="linear_tif",
                start_num=1,
                prevent_overwrite=True,
                jpeg_quality=95,
                frame_index=1,
            )
            self.assertEqual(saved_dup, ["slide_F01_2_linear.tif"])
            self.assertEqual((out_dir / "slide_F01_linear.tif").read_bytes(), orig_bytes)
            self.assertTrue((out_dir / "slide_F01_2_linear.tif").is_file())

            # 5c) linear_both saves BOTH _linear.tif (bit-identical, NO ICC) AND .jpg (developed, WITH ICC embedded)
            saved_both = _export_scan_result(
                res=res,
                params=icc_params,
                out_dir=out_dir,
                prefix="combo",
                fmt="linear_both",
                start_num=1,
                prevent_overwrite=True,
                jpeg_quality=95,
                frame_index=1,
            )
            self.assertEqual(saved_both, ["combo_F01_linear.tif", "combo_F01.jpg"])
            self.assertNotIn(34675, _parse_tiff_ifd(out_dir / "combo_F01_linear.tif"))
            self.assertTrue(np.array_equal(_read_tiff_rgb_u16(out_dir / "combo_F01_linear.tif"), raw16))
            with Image.open(out_dir / "combo_F01.jpg") as im:
                self.assertEqual(im.info.get("icc_profile"), self._icc_bytes)
                self.assertEqual(im.size, (120, 80))

            # 5d) prevent_overwrite=True on linear_both also detects pre-existing .jpg collision
            jpg_only_dir = out_dir / "jpg_collide"
            jpg_only_dir.mkdir()
            sentinel_jpg = jpg_only_dir / "dup_F01.jpg"
            sentinel_jpg.write_bytes(b"existing-jpg-sentinel")
            saved_collide = _export_scan_result(
                res=res,
                params=icc_params,
                out_dir=jpg_only_dir,
                prefix="dup",
                fmt="linear_both",
                start_num=1,
                prevent_overwrite=True,
                jpeg_quality=92,
                frame_index=1,
            )
            self.assertEqual(saved_collide, ["dup_F01_2_linear.tif", "dup_F01_2.jpg"])
            self.assertEqual(sentinel_jpg.read_bytes(), b"existing-jpg-sentinel")

            # 5e) ExportWorker queues & completes both linear_tif and linear_both cleanly
            w_dir = out_dir / "worker_out"
            worker = ExportWorker()
            exported_events: list[tuple[int, list[str]]] = []
            failed_events: list[tuple[int, str]] = []
            worker.frameExported.connect(lambda fidx, files: exported_events.append((int(fidx), list(files))))
            worker.exportFailed.connect(lambda fidx, msg: failed_events.append((int(fidx), str(msg))))
            worker.start()
            try:
                worker.enqueue({
                    "res": res,
                    "params": RenderParams(film_type="color_negative", ir_dust_removal=False),
                    "out_dir": w_dir,
                    "prefix": "wk",
                    "fmt": "linear_tif",
                    "start_num": 1,
                    "prevent_overwrite": True,
                    "jpeg_quality": 92,
                    "frame_index": 1,
                    "dump_raw_ir": False,
                })
                worker.enqueue({
                    "res": res,
                    "params": icc_params,
                    "out_dir": w_dir,
                    "prefix": "wk",
                    "fmt": "linear_both",
                    "start_num": 1,
                    "prevent_overwrite": True,
                    "jpeg_quality": 92,
                    "frame_index": 2,
                    "dump_raw_ir": False,
                })
                deadline = time.monotonic() + 10.0
                while (len(exported_events) + len(failed_events)) < 2 and time.monotonic() < deadline:
                    QCoreApplication.processEvents()
                    time.sleep(0.01)
                QCoreApplication.processEvents()
            finally:
                worker.stop()
                worker.wait(5000)
            self.assertEqual(failed_events, [])
            self.assertEqual(exported_events, [(1, ["wk_F01_linear.tif"]), (2, ["wk_F02_linear.tif", "wk_F02.jpg"])])
            self.assertTrue((w_dir / "wk_F01_linear.tif").is_file())
            self.assertFalse((w_dir / "wk_F01.jpg").exists())
            self.assertTrue((w_dir / "wk_F02_linear.tif").is_file())
            self.assertTrue((w_dir / "wk_F02.jpg").is_file())

    # 6) Headless GUI: _combo_format items/labels, _spin_jpg_quality enablement, QSettings round-trip, save slots
    def test_headless_gui_combo_format_jpg_quality_and_qsettings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ini_path = str(Path(tmp) / "linear_export_ui.ini")
            save_dir = Path(tmp) / "saved_frames"
            win = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                _wait_window_ready(win)
                # Minimum width invariant (<= 1340px) preserved despite longer Korean combo labels
                self.assertLessEqual(win.minimumSizeHint().width(), 1340)
                # Existing debug dump checkbox untouched
                self.assertTrue(hasattr(win, "_chk_dump_raw_ir"))

                # All 5 format items and exact Korean labels for the 2 new formats
                items = [
                    (win._combo_format.itemData(i), win._combo_format.itemText(i))
                    for i in range(win._combo_format.count())
                ]
                data_list = [d for d, _ in items]
                self.assertEqual(data_list, ["both", "tif", "jpg", "linear_tif", "linear_both"])
                label_map = dict(items)
                self.assertEqual(label_map["linear_tif"], "16-bit Linear Raw TIFF (NLP/외부 현상용)")
                self.assertEqual(label_map["linear_both"], "16-bit Linear Raw TIFF + 확인용 JPG")

                # _spin_jpg_quality enablement across all 5 formats
                expected_enabled = {
                    "both": True,
                    "tif": False,
                    "jpg": True,
                    "linear_tif": False,
                    "linear_both": True,
                }
                for fmt, exp in expected_enabled.items():
                    idx = win._combo_format.findData(fmt)
                    self.assertGreaterEqual(idx, 0)
                    win._combo_format.setCurrentIndex(idx)
                    self.assertEqual(win._spin_jpg_quality.isEnabled(), exp, f"fmt={fmt}")

                # Save current frame & save all frames with linear_tif
                win._chk_auto_save.setChecked(False)
                win._edit_out_dir.setText(str(save_dir))
                win._edit_prefix.setText("gui")
                win._combo_format.setCurrentIndex(win._combo_format.findData("linear_tif"))
                raw16 = np.full((60, 90, 3), 24680, dtype=np.uint16)
                win._scanned_frames[1] = _make_scan_result(raw16, dpi=2000, bit_depth=16)
                win._frame_params[1] = RenderParams(film_type="color_negative", ir_dust_removal=False)
                win._combo_dev_frame.clear()
                win._combo_dev_frame.addItem("F1", 1)
                win._combo_dev_frame.setCurrentIndex(0)
                with mock.patch.object(mw_mod, "QMessageBox"):
                    win._on_save_current_frame()
                self.assertTrue((save_dir / "gui_F01_linear.tif").is_file())
                self.assertTrue(np.array_equal(_read_tiff_rgb_u16(save_dir / "gui_F01_linear.tif"), raw16))

                with mock.patch.object(mw_mod, "QMessageBox"):
                    win._on_save_all_frames()
                self.assertTrue((save_dir / "gui_F01_2_linear.tif").is_file())

                # Persist "linear_tif" in QSettings
                win._save_settings()
                win._settings.sync()
            finally:
                _close_window_cleanly(win)

            self.assertEqual(QSettings(ini_path, QSettings.IniFormat).value("export/format", type=str), "linear_tif")

            # Reload 1: restores "linear_tif" with _spin_jpg_quality disabled
            win2 = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_path, QSettings.IniFormat),
            )
            try:
                _wait_window_ready(win2)
                self.assertEqual(win2._combo_format.currentData(), "linear_tif")
                self.assertFalse(win2._spin_jpg_quality.isEnabled())
            finally:
                _close_window_cleanly(win2)

            # Separate INI file for "linear_both" save & reload round-trip (avoids Qt same-second IniFormat cache)
            ini_both = str(Path(tmp) / "linear_both_ui.ini")
            win3 = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_both, QSettings.IniFormat),
            )
            try:
                _wait_window_ready(win3)
                win3._combo_format.setCurrentIndex(win3._combo_format.findData("linear_both"))
                self.assertTrue(win3._spin_jpg_quality.isEnabled())
                win3._save_settings()
                win3._settings.sync()
            finally:
                _close_window_cleanly(win3)

            self.assertEqual(QSettings(ini_both, QSettings.IniFormat).value("export/format", type=str), "linear_both")

            win4 = CoolscanMainWindow(
                initial_simulation=True,
                auto_connect=False,
                enable_film_watch=False,
                settings=QSettings(ini_both, QSettings.IniFormat),
            )
            try:
                _wait_window_ready(win4)
                self.assertEqual(win4._combo_format.currentData(), "linear_both")
                self.assertTrue(win4._spin_jpg_quality.isEnabled())
            finally:
                _close_window_cleanly(win4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
