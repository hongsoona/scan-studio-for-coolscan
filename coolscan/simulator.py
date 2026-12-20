# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic software simulator for Coolscan V ED (LS-50) + SA-21."""
from __future__ import annotations

from dataclasses import asdict
import threading
import time
from typing import Callable, Optional

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from .hdr_exposure import merge_dual_exposure
from .panorama import (
    DEFAULT_MAX_PANORAMA_MM,
    plan_panorama_tiles_mm,
    stitch_panorama_tiles,
)

from .scanner import (
    AdapterInfo,
    DiagnosticSnapshot,
    ScanResult,
    ScannerIdentity,
    ScannerProfile,
    _rgb_to_luma_01,
    estimate_y_offset_from_probe,
)
from .sense_codes import SenseInfo, decode_sense
from .usb_transport import UsbDeviceSummary


class SimulatedCoolscanScanner:
    """
    Drop-in simulator matching CoolscanScanner's public API.

    Generates a 232mm x 24mm 6-frame C-41 35mm strip (including a low-key night frame
    between dark rebates, realistic orange film mask, and synthetic dust/scratches in
    both RGB and IR channels) rendered analytically at arbitrary DPI & crop regions.
    """

    MUD = 4000
    MAX_X_MM = 25.06
    MAX_Y_MM = 232.0
    MAX_SINGLE_PASS_MM = 37.84
    MAX_PANORAMA_MM = DEFAULT_MAX_PANORAMA_MM

    def __init__(self, strip_length_mm: float = 232.0, adapter_model: str = "SA-21"):
        self._adapter_model = str(adapter_model or "SA-21").strip() or "SA-21"
        self.strip_length_mm = (
            min(float(strip_length_mm), self.MAX_SINGLE_PASS_MM)
            if self.is_single_slide_adapter
            else float(strip_length_mm)
        )
        self._opened = False
        self._lock = threading.Lock()
        self._ejected = False
        self._pending_media_change = False
        self._af_pos = 1820
        self.profile = ScannerProfile(model_key="LS-4000-SIM", supports_multisampling=True)
        self._y_offset_override_mm: Optional[float] = None
        self.simulated_strip_drift_mm: float = 0.0

        # Frame layout intentionally includes a slight offset (+2.5mm) so users can test
        # manual frame adjustment vs auto-presets, plus frame 4 is a dark night scene.
        if self.is_single_slide_adapter:
            self._frame_starts_mm = [round(max(0.0, (self.strip_length_mm - 36.0) * 0.5), 2)]
        else:
            self._frame_starts_mm = [2.5, 40.5, 78.5, 116.5, 154.5, 192.5]
        self._frame_width_mm = 36.0
        self._frame_height_mm = 24.0

        # Deterministic dust specks & hairline scratches in (y_mm, x_mm) strip coordinates
        rng = np.random.default_rng(20260501)
        self._dust_y = rng.uniform(3.0, max(4.0, self.strip_length_mm - 3.0), size=65)
        self._dust_x = rng.uniform(1.5, 22.5, size=65)
        self._dust_r = rng.uniform(0.08, 0.24, size=65)
        # 5 hairline scratches: (y0, x0, y1, x1, width_mm)
        self._scratches = [
            (18.0, 6.0, 26.5, 15.0, 0.06),
            (61.0, 18.0, 68.0, 10.5, 0.07),
            (131.0, 4.5, 141.0, 17.5, 0.07),
            (168.0, 14.0, 175.0, 19.5, 0.05),
            (208.0, 5.5, 214.0, 12.0, 0.06),
        ]

    def open(self) -> UsbDeviceSummary:
        self._opened = True
        self._ejected = False
        return UsbDeviceSummary(
            device_path="sim://coolscan-v-ed",
            vendor_id=0x04B0,
            product_id=0x4001,
            bcd_device=0x0102,
            model_name="Coolscan V ED (LS-50) [SIM]",
            max_packet_size=512,
        )

    def close(self) -> None:
        self._opened = False

    def __enter__(self) -> "SimulatedCoolscanScanner":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def test_unit_ready(self) -> SenseInfo:
        if self._ejected:
            return decode_sense(bytes([0x02, 0x02, 0x3A, 0x00]))
        return decode_sense(bytes([0x00, 0x00, 0x00, 0x00]))

    def reserve(self) -> SenseInfo:
        return decode_sense(bytes([0x00, 0x00, 0x00, 0x00]))

    def release(self) -> SenseInfo:
        return decode_sense(bytes([0x00, 0x00, 0x00, 0x00]))

    def abort(self) -> SenseInfo:
        return decode_sense(bytes([0x00, 0x00, 0x00, 0x00]))

    def cancel_pending_io(self) -> None:
        pass

    def wait_ready(self, timeout_s: float = 60.0, cancel_event: Optional[threading.Event] = None) -> SenseInfo:
        return self.test_unit_ready()

    def eject_film(self, cancel_event: Optional[threading.Event] = None) -> None:
        if self.is_single_slide_adapter:
            return
        time.sleep(0.15)
        self._ejected = True
        self._pending_media_change = False

    def insert_simulated_strip(self) -> None:
        self._ejected = False
        self._pending_media_change = True

    def clear_exposure_cache(self) -> None:
        pass

    @property
    def is_single_slide_adapter(self) -> bool:
        return self._adapter_model in ("MA-21", "Mount")

    @property
    def max_x_mm(self) -> float:
        return self.MAX_X_MM

    @property
    def max_single_pass_mm(self) -> float:
        return self.MAX_SINGLE_PASS_MM

    @property
    def max_panorama_mm(self) -> float:
        if self.is_single_slide_adapter:
            return self.MAX_SINGLE_PASS_MM
        return round(min(float(self.profile.max_panorama_mm), self.strip_length_mm), 2)

    @property
    def max_frame_length_mm(self) -> float:
        if self.is_single_slide_adapter:
            return self.MAX_SINGLE_PASS_MM
        return self.max_panorama_mm if self.supports_panorama_tiling else self.MAX_SINGLE_PASS_MM

    @property
    def supports_panorama_tiling(self) -> bool:
        if self.is_single_slide_adapter:
            return False
        return bool(self.profile.supports_panorama_tiling)

    @property
    def supports_multisampling(self) -> bool:
        return bool(self.profile.supports_multisampling)

    def default_y_offset_mm(self) -> float:
        return 0.0

    def get_y_offset_mm(self) -> float:
        if self._y_offset_override_mm is not None:
            return float(self._y_offset_override_mm)
        return self.default_y_offset_mm()

    def set_y_offset_mm(self, offset_mm: Optional[float]) -> None:
        self._y_offset_override_mm = None if offset_mm is None else float(offset_mm)

    def y_scale(self) -> float:
        return 1.0

    def display_model_name(self) -> str:
        return "LS-50 ED (SIM)"

    def display_adapter_name(self) -> str:
        return "MA-21" if self.is_single_slide_adapter else "SA-21"

    def poll_film_state(self) -> tuple[bool, bool, SenseInfo]:
        s = self.test_unit_ready()
        changed = self._pending_media_change
        self._pending_media_change = False
        return s.is_ok, changed, s

    def autofocus(
        self,
        x_mm: float = 12.0,
        y_mm: float = 20.0,
        cancel_event: Optional[threading.Event] = None,
    ) -> dict:
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("사용자 요청으로 스캔이 취소되었습니다.")
        time.sleep(0.08)
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("사용자 요청으로 스캔이 취소되었습니다.")
        self._af_pos = int(1800 + (y_mm % 40.0) * 3)
        return {"focus_pos": self._af_pos, "x_mm": x_mm, "y_mm": y_mm, "simulated": True}

    def get_adapter_info(self) -> AdapterInfo:
        if self.is_single_slide_adapter:
            return AdapterInfo(
                raw_code="Mount",
                model="MA-21",
                description_ko="MA-21 (35mm 슬라이드 마운트 어댑터 · 시뮬레이션)",
                vpd_pages={},
            )
        return AdapterInfo(
            raw_code="6Strip",
            model="SA-21",
            description_ko="SA-21 (35mm 스트립 자동 필름 급지기 · 시뮬레이션)",
            vpd_pages={},
        )

    def collect_diagnostics(self) -> DiagnosticSnapshot:
        usb = self.open()
        ident = ScannerIdentity(
            vendor="SIM",
            product="LS-50 ED (SIM)",
            revision="1.02",
            raw_inquiry=b"",
        )
        return DiagnosticSnapshot(
            usb=usb,
            identity=ident,
            ready_sense=self.test_unit_ready(),
            adapter=self.get_adapter_info(),
            vendor_e1_reads={
                0x80: (bytes([0x01, 0x00, 0x00, 0x00]), decode_sense(bytes(4))),
                0x44: (bytes([0x00, 0x07, 0x1C, 0x00]), decode_sense(bytes(4))),
                0xC0: (bytes([0x30, 0x36, 0x53, 0x74]), decode_sense(bytes(4))),
            },
        )

    def _render_region(
        self,
        x_mm: float,
        y_mm: float,
        w_mm: float,
        h_mm: float,
        dpi: int,
        include_ir: bool,
        grain_seed_offset: int = 0,
        progress_cb: Optional[Callable[[float, str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Render simulated C-41 strip pixels where axis-0 is width along short film axis (x_mm, ~24mm)
        and axis-1 is length along strip feed axis (y_mm, ~0..232mm), matching native scanner orientation
        before user rotation, OR wait: return (H_short, W_long) matching horizontal overview, or
        for LS-50 native coordinates:
          scanner X-axis = 25.06mm across film width (3946 px @ 4000 dpi)
          scanner Y-axis = up to ~300mm along strip travel
        Wait: in horizontal strip view we want width along strip = y_mm -> columns, height = x_mm -> rows,
        Wait: CoolscanWindow defines x_mm along 0..25mm (vertical strip width) and y_mm along 0..232mm (strip travel).
        To keep scanner.scan_window() and simulator.scan_window() consistent:
          width_px corresponds to w_mm (across X axis: film height ~24mm)
          height_px corresponds to h_mm (across Y axis: film frame advance ~36mm or strip 232mm)
        Returning shape (height_px, width_px, 3) means for a 24mm x 36mm scan:
          width_px = px(w_mm), height_px = px(h_mm) — vertical film strip orientation natively,
          or StripCanvasWidget can transpose/rotate seamlessly! Even simpler: let scan_window accept
          x_mm (across film 0..25.06mm), y_mm (along strip 0..232mm), w_mm, h_mm, returning (height_px, width_px, 3)
          where height_px = round(h_mm * dpi / 25.4) along Y (strip length) and width_px = round(w_mm * dpi / 25.4) along X!
        """
        px_per_mm = dpi / 25.4
        width_px = max(16, int(round(w_mm * px_per_mm)))
        height_px = max(16, int(round(h_mm * px_per_mm)))

        if progress_cb:
            progress_cb(0.15, "필름 신호 생성 중 (시뮬레이션)...")

        # Coordinates in mm: xs across short axis (0..24mm), ys along strip axis (0..232mm)
        xs = np.linspace(x_mm, x_mm + w_mm, width_px, dtype=np.float32)[None, :]   # (1, W)
        ys = np.linspace(y_mm, y_mm + h_mm, height_px, dtype=np.float32)[:, None] # (H, 1)

        # Positive-scene linear reflectance (0..1) inside each 36mm frame
        pos_r = np.full((height_px, width_px), 0.015, dtype=np.float32)
        pos_g = np.full((height_px, width_px), 0.015, dtype=np.float32)
        pos_b = np.full((height_px, width_px), 0.015, dtype=np.float32)

        for idx, fy0 in enumerate(self._frame_starts_mm):
            fy1 = fy0 + self._frame_width_mm
            in_y = (ys >= fy0) & (ys <= fy1)
            in_x = (xs >= 0.8) & (xs <= 23.2)
            mask = in_y & in_x
            if not np.any(mask):
                continue

            # Normalized local frame coords: u in [0,1] along 36mm frame length, v in [0,1] across 24mm height
            u = np.clip((ys - fy0) / self._frame_width_mm, 0.0, 1.0)
            v = np.clip((xs - 0.8) / 22.4, 0.0, 1.0)

            if idx == 0:
                # Frame 1: Sunset seascape
                sky = v < 0.56
                r = np.where(sky, 0.35 + 0.50 * np.exp(-((v - 0.52) * 5.0) ** 2), 0.14 + 0.12 * np.sin(u * 28.0) ** 2)
                g = np.where(sky, 0.42 + 0.24 * np.exp(-((v - 0.50) * 4.5) ** 2), 0.25 + 0.08 * np.cos(v * 35.0))
                b = np.where(sky, 0.72 - 0.35 * v, 0.44 + 0.10 * np.sin(u * 20.0))
                sun = ((u - 0.68) ** 2 + (v - 0.44) ** 2) < 0.008
                r = np.where(sun, 0.96, r)
                g = np.where(sun, 0.82, g)
                b = np.where(sun, 0.48, b)
            elif idx == 1:
                # Frame 2: Warm tungsten portrait / window
                bg_grad = 0.25 + 0.40 * (1.0 - u)
                r = 0.55 * bg_grad + 0.20
                g = 0.36 * bg_grad + 0.12
                b = 0.24 * bg_grad + 0.08
                subject = ((u - 0.48) ** 2 / 0.035 + (v - 0.55) ** 2 / 0.09) < 1.0
                r = np.where(subject, 0.78 - 0.15 * np.abs(u - 0.48), r)
                g = np.where(subject, 0.56 - 0.12 * np.abs(v - 0.55), g)
                b = np.where(subject, 0.42 - 0.08 * np.abs(v - 0.55), b)
            elif idx == 2:
                # Frame 3: Emerald mountain forest
                horizon = 0.46 + 0.09 * np.sin(u * 9.0) + 0.04 * np.cos(u * 19.0)
                is_sky = v < horizon
                r = np.where(is_sky, 0.42 + 0.18 * v, 0.14 + 0.12 * np.sin(u * 40.0 + v * 15.0))
                g = np.where(is_sky, 0.60 + 0.15 * v, 0.42 + 0.20 * (v - horizon))
                b = np.where(is_sky, 0.86 - 0.10 * v, 0.18 + 0.08 * np.cos(u * 22.0))
            elif idx == 3:
                # Frame 4: Dark night cityscape (challenges naive threshold detection!)
                r = 0.025 + 0.04 * (v > 0.65)
                g = 0.030 + 0.045 * (v > 0.65)
                b = 0.060 + 0.05 * (v > 0.65)
                # Neon street signs & reflections
                for lx, ly, col in [
                    (0.24, 0.56, (0.95, 0.28, 0.35)),
                    (0.45, 0.48, (0.30, 0.85, 0.92)),
                    (0.67, 0.52, (0.96, 0.76, 0.25)),
                    (0.81, 0.60, (0.85, 0.32, 0.88)),
                ]:
                    glow = np.exp(-(((u - lx) * 14.0) ** 2 + ((v - ly) * 10.0) ** 2))
                    refl = np.exp(-(((u - lx) * 16.0) ** 2)) * np.where(v > 0.68, np.exp(-((v - 0.68) * 4.5)), 0.0)
                    r = r + col[0] * (glow * 0.9 + refl * 0.45)
                    g = g + col[1] * (glow * 0.9 + refl * 0.45)
                    b = b + col[2] * (glow * 0.9 + refl * 0.45)
            elif idx == 4:
                # Frame 5: Autumn botanicals & sunlight
                r = 0.62 + 0.25 * np.sin(u * 6.0 + v * 4.0)
                g = 0.34 + 0.22 * np.cos(u * 5.0 - v * 3.0)
                b = 0.16 + 0.12 * (1.0 - v)
                bloom = ((u - 0.55) ** 2 + (v - 0.45) ** 2) < 0.028
                r = np.where(bloom, 0.92, r)
                g = np.where(bloom, 0.52, g)
                b = np.where(bloom, 0.22, b)
            else:
                # Frame 6: Crisp alpine snow & azure sky
                ridge = 0.52 - 0.14 * np.abs(u - 0.5) + 0.05 * np.sin(u * 14.0)
                is_sky = v < ridge
                r = np.where(is_sky, 0.28 + 0.18 * v, 0.80 + 0.12 * np.sin(u * 8.0))
                g = np.where(is_sky, 0.52 + 0.20 * v, 0.84 + 0.10 * np.sin(u * 8.0))
                b = np.where(is_sky, 0.88, 0.90 + 0.06 * np.cos(v * 10.0))

            # Subtle optical vignette inside each frame
            vig = 1.0 - 0.22 * (((u - 0.5) * 1.4) ** 2 + ((v - 0.5) * 1.4) ** 2)
            vig = np.clip(vig, 0.65, 1.0)
            pos_r = np.where(mask, np.clip(r * vig, 0.01, 0.98), pos_r)
            pos_g = np.where(mask, np.clip(g * vig, 0.01, 0.98), pos_g)
            pos_b = np.where(mask, np.clip(b * vig, 0.01, 0.98), pos_b)

        if cancel_event and cancel_event.is_set():
            raise InterruptedError("스캔이 취소되었습니다.")
        if progress_cb:
            progress_cb(0.55, "C-41 필름 특성 & IR 먼지 합성 중...")

        # Convert positive scene radiance into raw C-41 orange-masked negative transmittance
        # Clear film base transmittance ≈ (R=0.84, G=0.47, B=0.25); dense negative highlights drop lower
        gamma_neg = 0.62
        neg_r = 0.84 * np.power(np.clip(1.0 - 0.86 * pos_r, 0.05, 1.0), gamma_neg)
        neg_g = 0.47 * np.power(np.clip(1.0 - 0.86 * pos_g, 0.05, 1.0), gamma_neg)
        neg_b = 0.25 * np.power(np.clip(1.0 - 0.86 * pos_b, 0.05, 1.0), gamma_neg)

        # Sprocket band shading on far edges (x < 0.4mm or x > 23.6mm)
        rebate_dark = (xs < 0.35) | (xs > 23.65)
        neg_r = np.where(rebate_dark, neg_r * 0.85, neg_r)
        neg_g = np.where(rebate_dark, neg_g * 0.85, neg_g)
        neg_b = np.where(rebate_dark, neg_b * 0.85, neg_b)

        # Add subtle silver/dye grain
        grain_rng = np.random.default_rng((int(round(y_mm * 100 + dpi)) + int(grain_seed_offset) * 7919) & 0xFFFFFFFF)
        grain = grain_rng.normal(0.0, 0.010, size=(height_px, width_px)).astype(np.float32)
        neg_r = np.clip(neg_r + grain, 0.01, 0.99)
        neg_g = np.clip(neg_g + grain * 0.8, 0.01, 0.99)
        neg_b = np.clip(neg_b + grain * 0.7, 0.01, 0.99)

        # Build crisp-edged dust/scratch occlusion map (0 = clean, 1 = opaque defect)
        defect = np.zeros((height_px, width_px), dtype=np.float32)
        for dy, dx, dr in zip(self._dust_y, self._dust_x, self._dust_r):
            if dy + dr * 2 < y_mm or dy - dr * 2 > y_mm + h_mm:
                continue
            if dx + dr * 2 < x_mm or dx - dr * 2 > x_mm + w_mm:
                continue
            d2 = (ys - dy) ** 2 + (xs - dx) ** 2
            defect = np.maximum(defect, np.exp(-((d2 / (dr ** 2)) ** 3.0)))

        for y0, x0, y1, x1, sw in self._scratches:
            if max(y0, y1) + 0.5 < y_mm or min(y0, y1) - 0.5 > y_mm + h_mm:
                continue
            vy = y1 - y0
            vx = x1 - x0
            len2 = vy * vy + vx * vx + 1e-6
            t = np.clip(((ys - y0) * vy + (xs - x0) * vx) / len2, 0.0, 1.0)
            proj_y = y0 + t * vy
            proj_x = x0 + t * vx
            dist2 = (ys - proj_y) ** 2 + (xs - proj_x) ** 2
            defect = np.maximum(defect, 0.90 * np.exp(-((dist2 / (sw ** 2)) ** 3.0)))

        defect = np.clip(defect, 0.0, 0.95)
        # Dust blocks visible light and IR light
        neg_r = neg_r * (1.0 - 0.82 * defect)
        neg_g = neg_g * (1.0 - 0.82 * defect)
        neg_b = neg_b * (1.0 - 0.82 * defect)

        rgb_f = np.stack([neg_r, neg_g, neg_b], axis=-1)
        rgb_u16 = np.clip(rgb_f * 65535.0, 0, 65535).astype(np.uint16)

        ir_u16: Optional[np.ndarray] = None
        if include_ir:
            ir_f = 0.89 * (1.0 - 0.85 * defect) + grain * 0.25
            ir_u16 = np.clip(ir_f * 65535.0, 0, 65535).astype(np.uint16)

        if cancel_event and cancel_event.is_set():
            raise InterruptedError("스캔이 취소되었습니다.")

        if progress_cb:
            progress_cb(1.0, "완료")

        return rgb_u16, ir_u16

    def scan_window(
        self,
        x_mm: float,
        y_mm: float,
        w_mm: float,
        h_mm: float,
        dpi: int = 2000,
        bit_depth: int = 14,
        include_ir: bool = True,
        autofocus_first: bool = False,
        multisampling: int = 1,
        cancel_event: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
        skip_ae: bool = False,
        y_offset_mm: Optional[float] = None,
        fast_preview: bool = False,
        dual_exposure: bool = False,
        dual_exposure_ev: float = 1.5,
        film_type: str = "color_negative",
        fast_scan: bool = True,
        locked_exposures: Optional[dict[int, int]] = None,
        is_it8: bool = False,
    ) -> ScanResult:
        del skip_ae, film_type, fast_scan, is_it8
        valid_locked: Optional[dict[int, int]] = None
        if isinstance(locked_exposures, dict):
            parsed: dict[int, int] = {}
            ok = True
            for wid in (1, 2, 3):
                val = locked_exposures.get(wid)
                if val is None:
                    val = locked_exposures.get(str(wid))  # type: ignore[arg-type]
                if val is None or int(val) <= 0:
                    ok = False
                    break
                parsed[wid] = int(val)
            if ok:
                valid_locked = parsed
        t0 = time.perf_counter()
        eff_offset = float(y_offset_mm) if y_offset_mm is not None else self.get_y_offset_mm()
        hw_y_mm = max(0.0, y_mm + eff_offset)
        phys_y_mm = max(0.0, hw_y_mm - self.simulated_strip_drift_mm)
        avail_h_mm = max(1.0, self.strip_length_mm - phys_y_mm)
        eff_h_mm = min(float(h_mm), avail_h_mm)
        do_dual_exp = bool(dual_exposure and not fast_preview)
        eff_dual_ev = max(0.25, float(dual_exposure_ev)) if do_dual_exp else 0.0

        effective_samples = (
            1
            if do_dual_exp
            else (
                int(multisampling)
                if (self.supports_multisampling and int(multisampling) in (1, 2, 4, 8, 16))
                else 1
            )
        )

        if eff_h_mm > self.max_single_pass_mm + 1e-6 and self.supports_panorama_tiling:
            return self._scan_panorama_simulated(
                x_mm=x_mm,
                y_mm=phys_y_mm,
                hw_y_mm=hw_y_mm,
                w_mm=w_mm,
                h_mm=eff_h_mm,
                dpi=dpi,
                bit_depth=bit_depth,
                include_ir=include_ir,
                autofocus_first=autofocus_first,
                effective_samples=effective_samples,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
                dual_exposure=do_dual_exp,
                dual_exposure_ev=eff_dual_ev,
                locked_exposures=valid_locked,
                t0=t0,
            )

        focus_pos: Optional[int] = None
        if autofocus_first:
            af_info = self.autofocus(x_mm + w_mm * 0.5, phys_y_mm + eff_h_mm * 0.5, cancel_event=cancel_event)
            focus_pos = af_info.get("focus_pos")

        if effective_samples == 1:
            rgb_u16, ir_u16 = self._render_region(
                x_mm=x_mm,
                y_mm=phys_y_mm,
                w_mm=w_mm,
                h_mm=eff_h_mm,
                dpi=dpi,
                include_ir=include_ir,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
            )
        else:
            sum_rgb: Optional[np.ndarray] = None
            sum_ir: Optional[np.ndarray] = None
            for sample_idx in range(effective_samples):
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("사용자 요청으로 스캔이 취소되었습니다.")

                def pass_cb(frac: float, msg: str, s_idx: int = sample_idx) -> None:
                    if progress_cb:
                        overall = (s_idx + frac) / effective_samples
                        progress_cb(
                            overall,
                            f"샘플링 {s_idx + 1}/{effective_samples}회차 스캔 중... ({msg})",
                        )

                pass_rgb, pass_ir = self._render_region(
                    x_mm=x_mm,
                    y_mm=phys_y_mm,
                    w_mm=w_mm,
                    h_mm=eff_h_mm,
                    dpi=dpi,
                    include_ir=include_ir,
                    grain_seed_offset=sample_idx,
                    progress_cb=pass_cb,
                    cancel_event=cancel_event,
                )
                if sum_rgb is None:
                    sum_rgb = pass_rgb.astype(np.float64)
                else:
                    sum_rgb += pass_rgb
                if pass_ir is not None:
                    if sum_ir is None:
                        sum_ir = pass_ir.astype(np.float64)
                    else:
                        sum_ir += pass_ir
                if sample_idx + 1 < effective_samples:
                    time.sleep(0.04)

            assert sum_rgb is not None
            rgb_u16 = np.rint(sum_rgb / effective_samples).clip(0, 65535).astype(np.uint16)
            ir_u16 = (
                np.rint(sum_ir / effective_samples).clip(0, 65535).astype(np.uint16)
                if sum_ir is not None
                else None
            )

        if bit_depth <= 8:
            rgb_out = (rgb_u16 >> 8).astype(np.uint8)
            ir_out = (ir_u16 >> 8).astype(np.uint8) if ir_u16 is not None else None
        else:
            rgb_out = rgb_u16
            ir_out = ir_u16

        dual_info: Optional[dict] = None
        if do_dual_exp:
            high_u16, _ = self._render_region(
                x_mm=x_mm,
                y_mm=phys_y_mm,
                w_mm=w_mm,
                h_mm=eff_h_mm,
                dpi=dpi,
                include_ir=False,
                grain_seed_offset=907,
                progress_cb=None,
                cancel_event=cancel_event,
            )
            gain = float(2.0 ** eff_dual_ev)
            high_f = np.clip(
                high_u16.astype(np.float32) * np.float32(gain / 65535.0) + np.float32(0.004),
                0.0,
                1.0,
            )
            if cv2 is not None and high_f.shape[0] >= 32 and high_f.shape[1] >= 32:
                sh_m = np.array([[1.0, 0.0, 1.3], [0.0, 1.0, -1.8]], dtype=np.float32)
                high_f = cv2.warpAffine(
                    high_f,
                    sh_m,
                    (high_f.shape[1], high_f.shape[0]),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE,
                )
            if bit_depth <= 8:
                high_out = np.clip(np.rint(high_f * 255.0), 0.0, 255.0).astype(np.uint8)
            else:
                high_out = np.clip(np.rint(high_f * 65535.0), 0.0, 65535.0).astype(np.uint16)
            rgb_out, dual_diag = merge_dual_exposure(rgb_out, high_out, ev_offset=eff_dual_ev)
            dual_info = asdict(dual_diag)

        effective_bpp = self.profile.max_bits if bit_depth > 8 else 8
        return ScanResult(
            rgb=rgb_out,
            ir=ir_out,
            dpi=dpi,
            bit_depth=effective_bpp,
            width_px=rgb_out.shape[1],
            height_px=rgb_out.shape[0],
            x_mm=x_mm,
            y_mm=hw_y_mm,
            w_mm=w_mm,
            h_mm=eff_h_mm,
            elapsed_s=time.perf_counter() - t0,
            focus_pos=focus_pos,
            multisampling=effective_samples,
            exposures=dict(valid_locked) if valid_locked is not None else None,
            dual_exposure=do_dual_exp,
            dual_exposure_ev=eff_dual_ev,
            dual_exposure_info=dual_info,
        )

    def _scan_panorama_simulated(
        self,
        *,
        x_mm: float,
        y_mm: float,
        hw_y_mm: float,
        w_mm: float,
        h_mm: float,
        dpi: int,
        bit_depth: int,
        include_ir: bool,
        autofocus_first: bool,
        effective_samples: int,
        cancel_event: Optional[threading.Event],
        progress_cb: Optional[Callable[[float, str], None]],
        dual_exposure: bool = False,
        dual_exposure_ev: float = 1.5,
        locked_exposures: Optional[dict[int, int]] = None,
        t0: float,
    ) -> ScanResult:
        if dual_exposure:
            effective_samples = 1
        focus_pos: Optional[int] = None
        if autofocus_first:
            if progress_cb:
                progress_cb(0.04, "파노라마 중앙 오토포커스(AF) 수행 중 (시뮬레이션)...")
            af_info = self.autofocus(x_mm + w_mm * 0.5, y_mm + h_mm * 0.5, cancel_event=cancel_event)
            focus_pos = af_info.get("focus_pos")

        tile_plans = plan_panorama_tiles_mm(
            y_mm=y_mm,
            h_mm=h_mm,
            max_tile_h_mm=self.max_single_pass_mm,
        )
        n_tiles = len(tile_plans)
        total_units = n_tiles * effective_samples
        tiles_rgb: list[np.ndarray] = []
        tiles_ir: Optional[list[Optional[np.ndarray]]] = [] if include_ir else None

        for ti, plan in enumerate(tile_plans):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("사용자 요청으로 스캔이 취소되었습니다.")

            # Deterministic small mechanical jitter on tiles > 0 to exercise 2D registration
            jitter_y_mm = 0.0 if ti == 0 else (0.18 if ti % 2 == 1 else -0.14)
            jitter_x_mm = 0.0 if ti == 0 else (0.06 if ti % 2 == 1 else -0.05)
            sim_tile_x = max(-1.0, min(self.MAX_X_MM, x_mm + jitter_x_mm))
            sim_tile_y = max(0.0, plan.req_y_mm + jitter_y_mm)

            sum_rgb: Optional[np.ndarray] = None
            sum_ir: Optional[np.ndarray] = None
            for sample_idx in range(effective_samples):
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("사용자 요청으로 스캔이 취소되었습니다.")
                unit_idx = ti * effective_samples + sample_idx

                def pass_cb(frac: float, msg: str, u_idx: int = unit_idx, t_idx: int = ti, s_idx: int = sample_idx) -> None:
                    if progress_cb:
                        overall = 0.08 + 0.84 * ((u_idx + frac) / max(1, total_units))
                        if effective_samples > 1:
                            p_msg = f"파노라마 타일 {t_idx + 1}/{n_tiles} · 샘플링 {s_idx + 1}/{effective_samples} ({msg})"
                        else:
                            p_msg = f"파노라마 타일 {t_idx + 1}/{n_tiles} 스캔 중 ({msg})"
                        progress_cb(overall, p_msg)

                pass_rgb, pass_ir = self._render_region(
                    x_mm=sim_tile_x,
                    y_mm=sim_tile_y,
                    w_mm=w_mm,
                    h_mm=plan.req_h_mm,
                    dpi=dpi,
                    include_ir=include_ir,
                    grain_seed_offset=ti * 37 + sample_idx,
                    progress_cb=pass_cb,
                    cancel_event=cancel_event,
                )
                if effective_samples == 1:
                    sum_rgb = pass_rgb
                    sum_ir = pass_ir
                else:
                    sum_rgb = pass_rgb.astype(np.float64) if sum_rgb is None else (sum_rgb + pass_rgb)
                    if pass_ir is not None:
                        sum_ir = pass_ir.astype(np.float64) if sum_ir is None else (sum_ir + pass_ir)

            assert sum_rgb is not None
            if effective_samples > 1:
                tile_rgb = np.rint(sum_rgb / effective_samples).clip(0, 65535).astype(np.uint16)
                tile_ir = (
                    np.rint(sum_ir / effective_samples).clip(0, 65535).astype(np.uint16)
                    if sum_ir is not None
                    else None
                )
            else:
                tile_rgb = sum_rgb
                tile_ir = sum_ir

            if bit_depth <= 8:
                tile_rgb = (tile_rgb >> 8).astype(np.uint8)
                tile_ir = (tile_ir >> 8).astype(np.uint8) if tile_ir is not None else None

            tiles_rgb.append(tile_rgb)
            if tiles_ir is not None:
                tiles_ir.append(tile_ir)

        if cancel_event and cancel_event.is_set():
            raise InterruptedError("사용자 요청으로 스캔이 취소되었습니다.")

        if progress_cb:
            progress_cb(0.94, "파노라마 타일 2D 정합 및 무이음새 병합 중...")

        expected_overlaps_px = [
            int(round(p.expected_overlap_prev_mm * dpi / 25.4))
            for p in tile_plans[1:]
        ]
        full_rgb, full_ir, seam_stats = stitch_panorama_tiles(
            tiles_rgb=tiles_rgb,
            tiles_ir=tiles_ir,
            expected_overlaps_px=expected_overlaps_px,
            dpi=dpi,
        )

        if progress_cb:
            progress_cb(1.0, "파노라마 스캔 완료")

        pano_dual_info: Optional[dict] = None
        if dual_exposure:
            gain = float(2.0 ** max(0.25, float(dual_exposure_ev)))
            high_f = np.clip(
                full_rgb.astype(np.float32) * np.float32(gain / (65535.0 if full_rgb.dtype == np.uint16 else 255.0))
                + np.float32(0.004),
                0.0,
                1.0,
            )
            if full_rgb.dtype == np.uint16:
                high_p = np.clip(np.rint(high_f * 65535.0), 0.0, 65535.0).astype(np.uint16)
            else:
                high_p = np.clip(np.rint(high_f * 255.0), 0.0, 255.0).astype(np.uint8)
            full_rgb, p_diag = merge_dual_exposure(full_rgb, high_p, ev_offset=float(dual_exposure_ev))
            pano_dual_info = asdict(p_diag)

        effective_bpp = self.profile.max_bits if bit_depth > 8 else 8
        return ScanResult(
            rgb=full_rgb,
            ir=full_ir,
            dpi=dpi,
            bit_depth=effective_bpp,
            width_px=int(full_rgb.shape[1]),
            height_px=int(full_rgb.shape[0]),
            x_mm=x_mm,
            y_mm=hw_y_mm,
            w_mm=full_rgb.shape[1] * 25.4 / dpi,
            h_mm=full_rgb.shape[0] * 25.4 / dpi,
            elapsed_s=time.perf_counter() - t0,
            focus_pos=focus_pos,
            multisampling=effective_samples,
            tile_count=n_tiles,
            stitch_info={"seams": [asdict(s) for s in seam_stats]},
            exposures=dict(locked_exposures) if locked_exposures is not None else None,
            dual_exposure=bool(dual_exposure),
            dual_exposure_ev=float(dual_exposure_ev) if dual_exposure else 0.0,
            dual_exposure_info=pano_dual_info,
        )

    def calibrate_strip_y_offset(
        self,
        overview_result: ScanResult,
        cancel_event: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> tuple[Optional[float], float, int]:
        if self.is_single_slide_adapter:
            return None, 0.0, 1
        if (
            overview_result is None
            or overview_result.rgb is None
            or overview_result.rgb.size == 0
            or float(overview_result.h_mm) < 35.0
        ):
            return None, 0.0, 1

        candidates: list[tuple[int, float, float]] = [(1, 8.0, 26.0)]
        if float(overview_result.h_mm) >= 76.0:
            candidates.append((2, 46.0, 26.0))

        ov_gray = _rgb_to_luma_01(overview_result.rgb)
        h_ov, w_ov = ov_gray.shape[:2]
        mm_per_px = float(overview_result.h_mm) / max(1, h_ov)
        x0 = max(1, int(w_ov * 0.15))
        x1 = min(w_ov - 1, int(w_ov * 0.85))
        if len(candidates) == 2 and x1 > x0:
            def _slice_std(y0_mm: float, h_mm: float) -> float:
                r0 = max(0, min(h_ov - 1, int(round(y0_mm / mm_per_px))))
                r1 = max(r0 + 1, min(h_ov, int(round((y0_mm + h_mm) / mm_per_px))))
                return float(np.std(ov_gray[r0:r1, x0:x1]))

            std1 = _slice_std(8.0, 26.0)
            std2 = _slice_std(46.0, 26.0)
            if std1 < 0.008 and std2 > std1:
                candidates = [candidates[1], candidates[0]]

        best_conf = 0.0
        last_frame_idx = candidates[0][0]
        for idx, (frame_idx, probe_y_req, probe_h_mm) in enumerate(candidates):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("사용자 요청으로 작업이 중단되었습니다.")
            last_frame_idx = frame_idx

            def _probe_cb(frac: float, msg: str, c_idx: int = idx, f_num: int = frame_idx) -> None:
                if progress_cb:
                    base = c_idx / len(candidates)
                    progress_cb(base + frac / len(candidates), f"자동 Y보정 프로브 F{f_num} ({msg})")

            probe_res = self.scan_window(
                x_mm=0.0,
                y_mm=probe_y_req,
                w_mm=self.max_x_mm,
                h_mm=probe_h_mm,
                dpi=200,
                bit_depth=14,
                include_ir=False,
                autofocus_first=False,
                multisampling=1,
                cancel_event=cancel_event,
                progress_cb=_probe_cb,
                skip_ae=True,
                y_offset_mm=3.0,
            )
            measured, conf = estimate_y_offset_from_probe(
                overview_rgb=overview_result.rgb,
                overview_h_mm=float(overview_result.h_mm),
                probe_rgb=probe_res.rgb,
                probe_h_mm=float(probe_res.h_mm),
                probe_hw_y_mm=float(probe_res.y_mm),
                probe_req_y_mm=probe_y_req,
                y_scale=self.y_scale(),
            )
            best_conf = max(best_conf, conf)
            if measured is not None:
                self.set_y_offset_mm(measured)
                return measured, conf, frame_idx

        return None, best_conf, last_frame_idx

    def scan_strip_overview(
        self,
        dpi: int = 100,
        length_mm: float = 232.0,
        height_mm: float = 25.06,
        cancel_event: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
        prepend_lead: bool = False,
        skip_ae: bool = False,
        film_type: str = "color_negative",
        use_continuous: bool = True,
    ) -> ScanResult:
        del prepend_lead, skip_ae, film_type, use_continuous
        t0 = time.perf_counter()
        if self.is_single_slide_adapter:
            eff_len = min(float(length_mm), self.MAX_SINGLE_PASS_MM) if float(length_mm) > 0.0 else self.MAX_SINGLE_PASS_MM
            eff_h = min(float(height_mm), self.MAX_X_MM)
            eff_dpi = max(int(dpi), 400)
            rgb_u16, _ = self._render_region(
                x_mm=0.0,
                y_mm=0.0,
                w_mm=eff_h,
                h_mm=eff_len,
                dpi=eff_dpi,
                include_ir=False,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
            )
            return ScanResult(
                rgb=rgb_u16,
                ir=None,
                dpi=eff_dpi,
                bit_depth=self.profile.max_bits,
                width_px=rgb_u16.shape[1],
                height_px=rgb_u16.shape[0],
                x_mm=0.0,
                y_mm=0.0,
                w_mm=eff_h,
                h_mm=eff_len,
                elapsed_s=time.perf_counter() - t0,
            )
        rgb_u16, _ = self._render_region(
            x_mm=0.0,
            y_mm=0.0,
            w_mm=height_mm,
            h_mm=length_mm,
            dpi=dpi,
            include_ir=False,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )
        rgb_u8 = (rgb_u16 >> 8).astype(np.uint8)
        return ScanResult(
            rgb=rgb_u8,
            ir=None,
            dpi=dpi,
            bit_depth=8,
            width_px=rgb_u8.shape[1],
            height_px=rgb_u8.shape[0],
            x_mm=0.0,
            y_mm=0.0,
            w_mm=height_mm,
            h_mm=length_mm,
            elapsed_s=time.perf_counter() - t0,
        )
