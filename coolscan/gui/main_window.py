# SPDX-License-Identifier: GPL-3.0-or-later
"""Main PyQt5 Studio window for Scan Studio for coolscan (V ED / 5000 ED / 4000 ED / 9000 ED)."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import fields as dataclass_fields, replace
import inspect
import os
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np
from PyQt5.QtCore import QSettings, QSignalBlocker, Qt, QThread, QTimer, QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices, QFont, QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..panorama import estimate_ls9000_panorama_tile_count, estimate_panorama_tile_count
from ..processing import (
    RenderParams,
    _is_positive_film,
    append_scan_debug_log,
    compute_raw_ir_stats,
    develop_film_frame,
    develop_film_frame_pair,
    extract_strip_calibration,
    prepare_ir_analysis,
    remove_dust_ir,
    remove_dust_ir_density,
    restore_from_ir_analysis,
    save_image,
    save_raw_ir_dump,
)
from ..lab_look import DEFAULT_LAB_LOOK_STRENGTH, LAB_LOOK_OPTIONS, apply_lab_look
from ..scanner import CoolscanScanner, DiagnosticSnapshot, ScanResult
from ..simulator import SimulatedCoolscanScanner
from ..spectral import (
    adapt_locked_calibration_for_exposures,
    compute_clipped_ratio_rgb_rects,
    has_clipping_warning,
    resolve_spectral_preset,
    sample_circular_trimmed_mean,
)
from ..transport import DeviceSummary, TransportError, create_transport, discover_all_scanners
from .histogram_widget import HistogramWidget
from .strip_canvas import FrameBox, StripCanvasWidget


_UI_FONT = "Apple SD Gothic Neo" if sys.platform == "darwin" else "Malgun Gothic"
_MONO_FONT = "Menlo" if sys.platform == "darwin" else "Consolas"
_CSS_UI_FONT = (
    '"Apple SD Gothic Neo"'
    if sys.platform == "darwin"
    else '"Malgun Gothic", "Segoe UI", sans-serif'
)

DARK_STYLESHEET = (
    """
QMainWindow, QWidget {
    background-color: #161920;
    color: #e6ebf2;
    font-family: """
    + _CSS_UI_FONT
    + """;
    font-size: 12px;
}"""
    + """
QGroupBox {
    border: 1px solid #2b3240;
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 10px;
    font-weight: bold;
    color: #93c5fd;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
}
QPushButton {
    background-color: #262d3b;
    border: 1px solid #384254;
    border-radius: 5px;
    padding: 6px 12px;
    color: #eef2f8;
}
QPushButton:hover {
    background-color: #323c4e;
    border-color: #52617d;
}
QPushButton:pressed {
    background-color: #1f2531;
}
QPushButton:disabled {
    background-color: #1d2129;
    color: #656e7e;
    border-color: #252b36;
}
QPushButton#primaryBtn {
    background-color: #0284c7;
    border-color: #38bdf8;
    font-weight: bold;
}
QPushButton#primaryBtn:hover {
    background-color: #0369a1;
}
QPushButton#accentBtn {
    background-color: #d97706;
    border-color: #fbbf24;
    color: #0f172a;
    font-weight: bold;
}
QPushButton#accentBtn:hover {
    background-color: #b45309;
    color: #ffffff;
}
QPushButton#dangerBtn {
    background-color: #7f1d1d;
    border-color: #ef4444;
}
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QPlainTextEdit, QListWidget {
    background-color: #111419;
    border: 1px solid #2e3645;
    border-radius: 4px;
    padding: 4px 6px;
    color: #e6ebf2;
}
QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {
    color: #656e7e;
    background-color: #181c24;
    border-color: #232833;
}
QCheckBox {
    spacing: 6px;
}
QCheckBox:disabled {
    color: #656e7e;
}
QCheckBox::indicator {
    width: 14px;
    height: 14px;
    border-radius: 3px;
    border: 1.5px solid #64748b;
    background-color: #111419;
}
QCheckBox::indicator:hover {
    border-color: #93c5fd;
    background-color: #1b2230;
}
QCheckBox::indicator:checked {
    border: 1.5px solid #38bdf8;
    background-color: qradialgradient(
        cx:0.5, cy:0.5, radius:0.46, fx:0.5, fy:0.5,
        stop:0 #f0f9ff, stop:0.45 #f0f9ff,
        stop:0.54 #0284c7, stop:1 #0284c7
    );
}
QCheckBox::indicator:checked:hover {
    border-color: #7dd3fc;
    background-color: qradialgradient(
        cx:0.5, cy:0.5, radius:0.46, fx:0.5, fy:0.5,
        stop:0 #ffffff, stop:0.45 #ffffff,
        stop:0.54 #0369a1, stop:1 #0369a1
    );
}
QCheckBox::indicator:disabled {
    border-color: #2e3645;
    background-color: #181c23;
}
QCheckBox::indicator:checked:disabled {
    border-color: #334155;
    background-color: qradialgradient(
        cx:0.5, cy:0.5, radius:0.46, fx:0.5, fy:0.5,
        stop:0 #64748b, stop:0.42 #64748b,
        stop:0.52 #1e3a5f, stop:1 #1e3a5f
    );
}
QTabWidget::pane {
    border: 1px solid #2b3240;
    border-radius: 6px;
    background-color: #161920;
}
QTabBar::tab {
    background-color: #1e232d;
    border: 1px solid #2b3240;
    padding: 7px 16px;
    margin-right: 3px;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    color: #9ca7b8;
}
QTabBar::tab:selected {
    background-color: #283142;
    color: #ffffff;
    font-weight: bold;
    border-bottom-color: #283142;
}
QProgressBar {
    border: 1px solid #2e3645;
    border-radius: 4px;
    background-color: #111419;
    text-align: center;
    height: 18px;
}
QProgressBar::chunk {
    background-color: #0ea5e9;
    border-radius: 3px;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #272d3a;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #38bdf8;
    width: 14px;
    height: 14px;
    margin: -4px 0;
    border-radius: 7px;
}
"""
)


def _np_to_pixmap(rgb_u8: np.ndarray) -> QPixmap:
    arr = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    h, w, _ = arr.shape
    qimg = QImage(arr.data, w, h, w * 3, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def _orient_scan_landscape(result: ScanResult) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Orient scanner coordinates (Y-along-strip, X-across-film) into landscape (H=24mm, W=36mm)."""
    rgb = np.transpose(result.rgb, (1, 0, 2))
    ir = np.transpose(result.ir, (1, 0)) if result.ir is not None else None
    return rgb, ir


def _apply_orientation_u8(img: np.ndarray, rotation_deg: int, flip_horizontal: bool) -> np.ndarray:
    """Apply user rotation (CW steps matching processing.py) and horizontal flip to a uint8 image."""
    rot = (rotation_deg % 360) // 90
    if rot == 1:
        img = np.rot90(img, k=3)
    elif rot == 2:
        img = np.rot90(img, k=2)
    elif rot == 3:
        img = np.rot90(img, k=1)
    if flip_horizontal:
        img = np.fliplr(img)
    return np.ascontiguousarray(img)


def _format_duration(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    m, s = divmod(secs, 60)
    return f"{m:02d}:{s:02d}"


def _filter_supported_kwargs(fn: Any, extra: dict[str, Any]) -> dict[str, Any]:
    """Return subset of ``extra`` accepted by ``fn`` (safe with mocks, ``**kwargs``, and evolving signatures)."""
    if not extra:
        return {}
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(extra)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(extra)
    return {k: v for k, v in extra.items() if k in sig.parameters}


def _map_display_to_raw_xy(
    ix: int,
    iy: int,
    raw_h: int,
    raw_w: int,
    rotation_deg: int,
    flip_horizontal: bool,
) -> tuple[float, float]:
    """Map displayed Tab 2 coordinates ``(ix, iy)`` back to raw landscape buffer ``(rx, ry)``."""
    rot = int(rotation_deg) % 360
    rot_w, rot_h = (raw_h, raw_w) if rot in (90, 270) else (raw_w, raw_h)
    x1 = (rot_w - 1 - int(ix)) if flip_horizontal else int(ix)
    y1 = int(iy)
    if rot == 90:
        rx, ry = y1, raw_h - 1 - x1
    elif rot == 180:
        rx, ry = raw_w - 1 - x1, raw_h - 1 - y1
    elif rot == 270:
        rx, ry = raw_w - 1 - y1, x1
    else:
        rx, ry = x1, y1
    return (
        float(max(0, min(raw_w - 1, rx))),
        float(max(0, min(raw_h - 1, ry))),
    )


class ImagePreviewLabel(QLabel):
    """QLabel with mouse tracking that maps hover/click positions to original-image (x, y) coordinates."""

    mouseHovered = pyqtSignal(int, int)
    mouseLeft = pyqtSignal()
    mouseClicked = pyqtSignal(int, int)
    eyedropperCancelled = pyqtSignal()

    def __init__(self, text: str = "", parent: Optional[QWidget] = None):
        super().__init__(text, parent)
        self.setMouseTracking(True)
        self._source_w = 0
        self._source_h = 0
        self._eyedropper_mode = False

    def is_eyedropper_mode(self) -> bool:
        return bool(self._eyedropper_mode)

    def set_eyedropper_mode(self, enabled: bool) -> None:
        val = bool(enabled)
        if self._eyedropper_mode == val:
            return
        self._eyedropper_mode = val
        self.setCursor(Qt.CrossCursor if val else Qt.ArrowCursor)
        if val:
            self.setFocus()

    def set_source_size(self, width: int, height: int) -> None:
        self._source_w = max(0, int(width))
        self._source_h = max(0, int(height))

    def _map_pos_to_image(self, pos) -> Optional[tuple[int, int]]:
        pm = self.pixmap()
        if pm is None or pm.isNull() or self._source_w <= 0 or self._source_h <= 0:
            return None
        dpr = pm.devicePixelRatio() or 1.0
        pw = pm.width() / dpr
        ph = pm.height() / dpr
        if pw <= 0.0 or ph <= 0.0:
            return None
        cr = self.contentsRect()
        left = cr.left() + (cr.width() - pw) * 0.5
        top = cr.top() + (cr.height() - ph) * 0.5
        rx = pos.x() - left
        ry = pos.y() - top
        if 0.0 <= rx < pw and 0.0 <= ry < ph:
            ix = min(self._source_w - 1, max(0, int(rx * self._source_w / pw)))
            iy = min(self._source_h - 1, max(0, int(ry * self._source_h / ph)))
            return (ix, iy)
        return None

    def mouseMoveEvent(self, event) -> None:
        mapped = self._map_pos_to_image(event.pos())
        if mapped is not None:
            self.mouseHovered.emit(mapped[0], mapped[1])
        else:
            self.mouseLeft.emit()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event) -> None:
        if self._eyedropper_mode:
            if event.button() == Qt.RightButton:
                self.set_eyedropper_mode(False)
                self.eyedropperCancelled.emit()
                event.accept()
                return
            if event.button() == Qt.LeftButton:
                mapped = self._map_pos_to_image(event.pos())
                if mapped is not None:
                    self.set_eyedropper_mode(False)
                    self.mouseClicked.emit(mapped[0], mapped[1])
                    event.accept()
                    return
            return
        super().mousePressEvent(event)

    def keyPressEvent(self, event) -> None:
        if self._eyedropper_mode and event.key() == Qt.Key_Escape:
            self.set_eyedropper_mode(False)
            self.eyedropperCancelled.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def leaveEvent(self, event) -> None:
        self.mouseLeft.emit()
        super().leaveEvent(event)


class FilmPollWorker(QThread):
    """Lightweight non-blocking background poll for SA-21 film insertion/removal."""

    polled = pyqtSignal(bool, bool, object, object)
    cancelFailed = pyqtSignal(str)

    def __init__(self, scanner, usb_lock: threading.Lock, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.scanner = scanner
        self.usb_lock = usb_lock

    def cancel(self) -> None:
        try:
            self.scanner.cancel_pending_io()
        except Exception as exc:
            self.cancelFailed.emit(f"스캐너 I/O 취소 요청 실패: {exc}")

    def run(self) -> None:
        if not self.usb_lock.acquire(blocking=False):
            return
        try:
            ready, changed, sense = self.scanner.poll_film_state()
            self.polled.emit(bool(ready), bool(changed), sense, None)
        except Exception as exc:
            self.polled.emit(False, False, None, exc)
        finally:
            self.usb_lock.release()


class ScanWorker(QThread):
    """Background worker executing scanner I/O off the UI thread."""

    progressChanged = pyqtSignal(int, str)
    diagnosticsReady = pyqtSignal(object)
    stripReady = pyqtSignal(object)
    yOffsetCalibrated = pyqtSignal(object, float, int)
    frameScanned = pyqtSignal(int, object, float)
    framePreviewed = pyqtSignal(int, object, float)
    finishedTask = pyqtSignal(str, bool, str, object)
    cancelFailed = pyqtSignal(str)

    def __init__(
        self,
        scanner,
        action: str,
        frames: Optional[list[FrameBox]] = None,
        scan_cfg: Optional[dict] = None,
        usb_lock: Optional[threading.Lock] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.scanner = scanner
        self.action = action
        self.frames = frames or []
        self.scan_cfg = scan_cfg or {}
        self.usb_lock = usb_lock
        self.cancel_event = threading.Event()
        self.scanned_success_count: int = 0

    def cancel(self) -> None:
        self.cancel_event.set()
        try:
            self.scanner.cancel_pending_io()
        except Exception as exc:
            self.cancelFailed.emit(f"스캐너 I/O 취소 요청 실패: {exc}")

    def _emit_prog(self, frac: float, msg: str) -> None:
        self.progressChanged.emit(max(0, min(100, int(round(frac * 100)))), msg)

    def run(self) -> None:
        if self.usb_lock is not None:
            with self.usb_lock:
                self._run_locked()
        else:
            self._run_locked()

    def _run_locked(self) -> None:
        try:
            adapter_lbl = self.scanner.display_adapter_name()
            if self.action == "diagnostics":
                self._emit_prog(0.1, f"스캐너 & {adapter_lbl} 연결 확인 중...")
                snap = self.scanner.collect_diagnostics()
                self.diagnosticsReady.emit(snap)
                self._emit_prog(1.0, "진단 완료")
                self.finishedTask.emit(self.action, True, "스캐너 연결 및 상태 확인 완료", None)

            elif self.action == "eject":
                if bool(getattr(self.scanner, "is_single_slide_adapter", False)):
                    self.scanner.eject_film(cancel_event=self.cancel_event)
                    self._emit_prog(1.0, "수동 배출 안내")
                    self.finishedTask.emit(
                        self.action,
                        True,
                        "MA-21 슬라이드 마운트는 수동 배출 방식입니다. 마운트를 직접 꺼내 주세요.",
                        None,
                    )
                else:
                    self._emit_prog(0.2, f"{adapter_lbl} 필름 배출 중...")
                    self.scanner.eject_film(cancel_event=self.cancel_event)
                    self._emit_prog(1.0, "배출 완료")
                    self.finishedTask.emit(self.action, True, f"필름을 {adapter_lbl}에서 배출했습니다.", None)

            elif self.action == "strip_overview":
                dpi = int(self.scan_cfg.get("overview_dpi", 100))
                length_mm = float(self.scan_cfg.get("strip_length_mm", 232.0))
                height_mm = float(
                    self.scan_cfg.get(
                        "strip_height_mm",
                        getattr(self.scanner, "strip_height_mm", getattr(self.scanner, "max_x_mm", 25.06)),
                    )
                )
                auto_y_cal = bool(self.scan_cfg.get("auto_y_calibrate", False))
                prepend_lead = bool(self.scan_cfg.get("prepend_lead", False))
                use_frame_ae = bool(self.scan_cfg.get("use_frame_ae", True))
                film_type = str(self.scan_cfg.get("film_type", "color_negative"))
                is_ma21_scan = bool(getattr(self.scanner, "is_single_slide_adapter", False))
                is_ls9000_scan = getattr(getattr(self.scanner, "profile", None), "model_key", "") == "LS-9000"
                use_continuous = bool(self.scan_cfg.get("use_continuous", True))
                ov_extra = _filter_supported_kwargs(
                    self.scanner.scan_strip_overview,
                    {
                        "skip_ae": not use_frame_ae,
                        "film_type": film_type,
                        "roll_full_preview": bool(self.scan_cfg.get("roll_full_preview", False)),
                    },
                )
                if is_ls9000_scan:
                    # Always use the live holder's strip_length_mm / strip_height_mm probed inside scan_strip_overview
                    # so swapping FH-835M <-> FH-869* never carries stale dimensions from the previous holder.
                    length_mm = 0.0
                    height_mm = None
                if not auto_y_cal:
                    res = self.scanner.scan_strip_overview(
                        dpi=dpi,
                        length_mm=length_mm,
                        height_mm=height_mm,
                        cancel_event=self.cancel_event,
                        progress_cb=self._emit_prog,
                        prepend_lead=prepend_lead,
                        use_continuous=use_continuous,
                        **ov_extra,
                    )
                    self.stripReady.emit(res)
                    ejected = bool(getattr(res, "film_ejected_after_overview", False))
                    lead_mm = float(getattr(res, "lead_prepended_mm", 0.0) or 0.0)
                    lead_suffix = f", 선단 +{lead_mm:.1f} mm 복구" if lead_mm > 0.0 else ""
                    if ejected:
                        done_msg = f"통스트립 프리뷰 완료 (주의: SA-21이 복귀 중 필름을 자체 배출했습니다 · {res.elapsed_s:.2f}s)"
                    else:
                        done_msg = f"통스트립 프리뷰 완료 ({res.width_px}x{res.height_px}{lead_suffix}, {res.elapsed_s:.2f}s)"
                    self.finishedTask.emit(
                        self.action,
                        True,
                        done_msg,
                        None,
                    )
                else:
                    res = self.scanner.scan_strip_overview(
                        dpi=dpi,
                        length_mm=length_mm,
                        height_mm=height_mm,
                        cancel_event=self.cancel_event,
                        progress_cb=lambda frac, msg: self._emit_prog(0.65 * frac, msg),
                        prepend_lead=prepend_lead,
                        use_continuous=use_continuous,
                        **ov_extra,
                    )
                    self.stripReady.emit(res)
                    ejected = bool(getattr(res, "film_ejected_after_overview", False))
                    if ejected:
                        self._emit_prog(1.0, "통스트립 프리뷰 완료 (SA-21 필름 자체 배출 감지)")
                        self.finishedTask.emit(
                            self.action,
                            True,
                            f"통스트립 프리뷰 완료 (주의: SA-21 필름 자체 배출로 자동 Y보정 생략 · {res.elapsed_s:.2f}s)",
                            None,
                        )
                    else:
                        lead_mm = float(getattr(res, "lead_prepended_mm", 0.0) or 0.0)
                        measured, conf, used_frame = self.scanner.calibrate_strip_y_offset(
                            res,
                            cancel_event=self.cancel_event,
                            progress_cb=lambda frac, msg: self._emit_prog(0.65 + 0.35 * frac, msg),
                        )
                        self.yOffsetCalibrated.emit(measured, float(conf), int(used_frame))
                        lead_suffix = f" · 선단 +{lead_mm:.1f} mm 복구" if lead_mm > 0.0 else ""
                        if measured is not None:
                            done_msg = (
                                f"통스트립 프리뷰 및 자동 Y보정 완료 "
                                f"({measured:+.2f} mm, 신뢰도 {conf:.2f}, F{used_frame}{lead_suffix} · {res.elapsed_s:.2f}s)"
                            )
                        else:
                            done_msg = (
                                f"통스트립 프리뷰 완료 (자동 Y보정 신뢰도 낮음 {conf:.2f} — 기존 오프셋 유지{lead_suffix})"
                            )
                        self._emit_prog(1.0, "통스트립 프리뷰 완료")
                        self.finishedTask.emit(self.action, True, done_msg, None)

            elif self.action == "preview_frame":
                box = self.frames[0]
                lock_exposure = bool(self.scan_cfg.get("lock_exposure", False))
                use_frame_ae = bool(self.scan_cfg.get("use_frame_ae", True))
                film_type = str(self.scan_cfg.get("film_type", "color_negative"))
                effective_skip_ae = (not use_frame_ae) or lock_exposure
                is_ls9000 = getattr(getattr(self.scanner, "profile", None), "model_key", "") == "LS-9000"
                min_x_dpi = int(getattr(getattr(self.scanner, "profile", None), "min_x_dpi", 100) or 100)
                preview_dpi = max(400, min_x_dpi)
                preview_af = bool(self.scan_cfg.get("autofocus", False))
                scan_kwargs: dict[str, Any] = {
                    "x_mm": box.x_mm,
                    "y_mm": box.y_mm,
                    "w_mm": box.height_mm,
                    "h_mm": box.length_mm,
                    "dpi": preview_dpi,
                    "bit_depth": 14,
                    "include_ir": False,
                    "autofocus_first": preview_af,
                    "multisampling": 1,
                    "cancel_event": self.cancel_event,
                    "progress_cb": self._emit_prog,
                    "skip_ae": effective_skip_ae,
                    "film_type": film_type,
                }
                if is_ls9000:
                    ls9000_3line_preview = bool(self.scan_cfg.get("fast_scan", True))
                    if ls9000_3line_preview:
                        # 666x666 DPI 3-line CCD (gap=2, 512 steps vs 767 steps @ 666x333 1-line):
                        # ~35-40% faster AND 2x sharper with 6x optical horizontal box averaging.
                        scan_kwargs["fast_preview"] = False
                        scan_kwargs.update(
                            _filter_supported_kwargs(self.scanner.scan_window, {"fast_scan": True})
                        )
                    else:
                        scan_kwargs["fast_preview"] = True
                        scan_kwargs.update(
                            _filter_supported_kwargs(self.scanner.scan_window, {"fast_scan": False})
                        )
                locked_exposures = self.scan_cfg.get("locked_exposures")
                if isinstance(locked_exposures, dict) and lock_exposure:
                    scan_kwargs.update(
                        _filter_supported_kwargs(
                            self.scanner.scan_window,
                            {"locked_exposures": dict(locked_exposures)},
                        )
                    )
                res = self.scanner.scan_window(**scan_kwargs)
                self.framePreviewed.emit(box.index, res, float(box.length_mm))
                self._emit_prog(1.0, "빠른 프리뷰 완료")
                self.finishedTask.emit(
                    self.action,
                    True,
                    f"F{box.index} 빠른 프리뷰 완료 (미저장 · {res.elapsed_s:.2f}s)",
                    None,
                )

            elif self.action == "scan_frames":
                total = len(self.frames)
                dpi = int(self.scan_cfg.get("dpi", 2000))
                bit_depth = int(self.scan_cfg.get("bit_depth", 14))
                include_ir = bool(self.scan_cfg.get("include_ir", True))
                af_pending = bool(self.scan_cfg.get("autofocus", False))
                af_mode = str(self.scan_cfg.get("af_mode", "every_cut" if af_pending else "off"))
                lock_exposure = bool(self.scan_cfg.get("lock_exposure", False))
                use_frame_ae = bool(self.scan_cfg.get("use_frame_ae", True))
                film_type = str(self.scan_cfg.get("film_type", "color_negative"))
                effective_skip_ae = (not use_frame_ae) or lock_exposure
                dual_exposure = bool(self.scan_cfg.get("dual_exposure", False))
                dual_exposure_ev = float(self.scan_cfg.get("dual_exposure_ev", 1.5))
                multisampling = 1 if dual_exposure else int(self.scan_cfg.get("multisampling", 1))
                fast_scan = bool(self.scan_cfg.get("fast_scan", True))
                locked_exposures = self.scan_cfg.get("locked_exposures")
                opt_scan_kw: dict[str, Any] = {"fast_scan": fast_scan}
                if isinstance(locked_exposures, dict) and lock_exposure:
                    opt_scan_kw["locked_exposures"] = dict(locked_exposures)
                opt_scan_kw = _filter_supported_kwargs(self.scanner.scan_window, opt_scan_kw)

                for i, box in enumerate(self.frames):
                    if self.cancel_event.is_set():
                        raise InterruptedError("사용자 요청으로 스캔이 중단되었습니다.")

                    def sub_cb(frac: float, msg: str, idx: int = i, fnum: int = box.index) -> None:
                        overall = (idx + frac) / max(1, total)
                        self._emit_prog(overall, f"[F{fnum} ({idx + 1}/{total})] {msg}")

                    cut_af = af_pending if af_mode != "off" else False
                    res = self.scanner.scan_window(
                        x_mm=box.x_mm,
                        y_mm=box.y_mm,
                        w_mm=box.height_mm,
                        h_mm=box.length_mm,
                        dpi=dpi,
                        bit_depth=bit_depth,
                        include_ir=include_ir,
                        autofocus_first=cut_af,
                        multisampling=multisampling,
                        skip_ae=effective_skip_ae,
                        film_type=film_type,
                        dual_exposure=dual_exposure,
                        dual_exposure_ev=dual_exposure_ev,
                        cancel_event=self.cancel_event,
                        progress_cb=sub_cb,
                        **opt_scan_kw,
                    )
                    if cut_af and af_mode == "once_per_holder":
                        af_pending = False
                    if float(res.h_mm) < float(box.length_mm) - (2.5 if getattr(res, "tile_count", 1) > 1 else 0.5):
                        self._emit_prog(
                            (i + 1) / max(1, total),
                            f"[F{box.index}] 스캐너 이송 한계(약 227 mm) 초과 — 끝 {box.length_mm - res.h_mm:.1f} mm는 물리적으로 스캔 불가",
                        )
                    self.scanned_success_count += 1
                    self.frameScanned.emit(box.index, res, float(box.length_mm))

                self._emit_prog(1.0, "스캔 완료")
                self.finishedTask.emit(self.action, True, f"{total}개 프레임 스캔 완료", None)
        except InterruptedError as exc:
            self.finishedTask.emit(self.action, False, str(exc), exc)
        except Exception as exc:
            if self.cancel_event.is_set():
                self.finishedTask.emit(self.action, False, "사용자 요청으로 작업이 중단되었습니다.", exc)
            else:
                self.finishedTask.emit(self.action, False, f"오류: {exc}", exc)


def _output_icc_kwargs(params: RenderParams) -> dict[str, Any]:
    """Return save_image(icc_profile=...) kwargs when an ICC profile is active and embedding is enabled."""
    icc_path = getattr(params, "icc_profile_path", None)
    if (
        not icc_path
        or not getattr(params, "icc_embed_profile", True)
        or not _is_positive_film(params.film_type)
        or not os.path.isfile(str(icc_path))
    ):
        return {}
    try:
        from ..it8_calibration import build_builtin_output_icc

        return {"icc_profile": build_builtin_output_icc(str(getattr(params, "icc_output_space", "sRGB")))}
    except Exception:
        return {}


def _export_scan_result(
    *,
    res: ScanResult,
    params: RenderParams,
    out_dir: Path,
    prefix: str,
    fmt: str,
    start_num: int,
    prevent_overwrite: bool,
    jpeg_quality: int,
    frame_index: int,
    dump_raw_ir: bool = False,
) -> list[str]:
    """Run single-pass IR cleaning, develop & save outputs, log IR diagnostics, and optionally dump raw RGB+IR."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_rgb, raw_ir = _orient_scan_landscape(res)
    out_num = max(1, (start_num - 1) + frame_index)
    base_stem = f"{prefix}_F{out_num:02d}"

    def _candidate_names(s: str) -> list[str]:
        if fmt == "tif":
            return [f"{s}.tif"]
        if fmt == "jpg":
            return [f"{s}.jpg"]
        if fmt == "both":
            return [f"{s}.tif", f"{s}.jpg"]
        if fmt == "linear_tif":
            return [f"{s}_linear.tif"]
        if fmt == "linear_both":
            return [f"{s}_linear.tif", f"{s}.jpg"]
        return []

    stem = base_stem
    if prevent_overwrite:
        suffix = 2
        while any((out_dir / fname).exists() for fname in _candidate_names(stem)):
            stem = f"{base_stem}_{suffix}"
            suffix += 1

    ir_diag: dict = {}
    ir_mask: Optional[np.ndarray] = None
    ir_state: Optional[dict[str, Any]] = None
    lock = params.locked_calibration
    has_locked_neg = (
        params.film_type == "color_negative"
        and isinstance(lock, dict)
        and str(lock.get("film_type", "")) == "color_negative"
    )
    is_spectral_neg = (
        params.film_type == "color_negative"
        and getattr(params, "develop_engine", "classic") == "spectral"
    )
    if params.ir_dust_removal and raw_ir is not None and params.film_type != "bw_negative":
        need_rgb = (
            _is_positive_film(params.film_type)
            or fmt in ("linear_tif", "linear_both")
            or is_spectral_neg
            or has_locked_neg
        )
        work_rgb, ir_mask, ir_state = remove_dust_ir_density(
            raw_rgb,
            raw_ir,
            dpi=res.dpi,
            sensitivity=params.ir_sensitivity,
            film_type=params.film_type,
            diag=ir_diag,
            reconstruct_rgb=need_rgb,
            keep_ir_aligned=dump_raw_ir,
        )
    else:
        work_rgb = raw_rgb
        if params.film_type == "bw_negative":
            reason = "bw_negative"
        elif not params.ir_dust_removal:
            reason = "ir_disabled"
        else:
            reason = "raw_ir_none"
        ir_diag = {
            "skipped_reason": reason,
            "sensitivity": float(params.ir_sensitivity),
            "film_type": str(params.film_type),
            "dpi": int(res.dpi),
            "defect_px": 0,
            "defect_ratio": 0.0,
        }

    raw_ir_stats = compute_raw_ir_stats(raw_ir)
    append_scan_debug_log("export_ir_diag", {
        "stem": stem,
        "frame_index": frame_index,
        "dpi": res.dpi,
        "bit_depth": res.bit_depth,
        "film_type": params.film_type,
        "ir_dust_removal": params.ir_dust_removal,
        "ir_sensitivity": params.ir_sensitivity,
        "raw_ir_stats": raw_ir_stats,
        "ir_diag": ir_diag,
    })

    if ir_state is not None and not dump_raw_ir:
        ir_state.pop("ir_aligned", None)
        ir_state.pop("ir_aligned_u8", None)
        ir_state.pop("valid_film_mask", None)
        ir_state.pop("core_mask", None)

    saved_files: list[str] = []
    icc_kw = _output_icc_kwargs(params)
    dev_ir_state = (
        None
        if (_is_positive_film(params.film_type) or is_spectral_neg or has_locked_neg)
        else ir_state
    )
    if fmt == "both":
        img16, img8 = develop_film_frame_pair(
            work_rgb, params, raw_ir=None, dpi=res.dpi, ir_state=dev_ir_state
        )
        if not dump_raw_ir:
            ir_state = None
            ir_mask = None
        tif_path = out_dir / f"{stem}.tif"
        save_image(img16, str(tif_path), dpi=res.dpi, **icc_kw)
        del img16
        saved_files.append(tif_path.name)
        jpg_path = out_dir / f"{stem}.jpg"
        save_image(img8, str(jpg_path), dpi=res.dpi, jpeg_quality=jpeg_quality, **icc_kw)
        del img8
        saved_files.append(jpg_path.name)
    elif fmt == "tif":
        img16 = develop_film_frame(
            work_rgb, params, raw_ir=None, output_16bit=True, dpi=res.dpi, ir_state=dev_ir_state
        )
        if not dump_raw_ir:
            ir_state = None
            ir_mask = None
        tif_path = out_dir / f"{stem}.tif"
        save_image(img16, str(tif_path), dpi=res.dpi, **icc_kw)
        del img16
        saved_files.append(tif_path.name)
    elif fmt == "jpg":
        img8 = develop_film_frame(
            work_rgb, params, raw_ir=None, output_16bit=False, dpi=res.dpi, ir_state=dev_ir_state
        )
        if not dump_raw_ir:
            ir_state = None
            ir_mask = None
        jpg_path = out_dir / f"{stem}.jpg"
        save_image(img8, str(jpg_path), dpi=res.dpi, jpeg_quality=jpeg_quality, **icc_kw)
        del img8
        saved_files.append(jpg_path.name)
    elif fmt in ("linear_tif", "linear_both"):
        from ..processing import prepare_linear_raw_frame

        linear16 = prepare_linear_raw_frame(
            work_rgb,
            rotation_deg=params.rotation_deg,
            flip_horizontal=params.flip_horizontal,
        )
        lin_path = out_dir / f"{stem}_linear.tif"
        save_image(linear16, str(lin_path), dpi=res.dpi, icc_profile=None)
        del linear16
        saved_files.append(lin_path.name)
        if fmt == "linear_both":
            img8 = develop_film_frame(
                work_rgb, params, raw_ir=None, output_16bit=False, dpi=res.dpi, ir_state=dev_ir_state
            )
            if not dump_raw_ir:
                ir_state = None
                ir_mask = None
            jpg_path = out_dir / f"{stem}.jpg"
            save_image(img8, str(jpg_path), dpi=res.dpi, jpeg_quality=jpeg_quality, **icc_kw)
            del img8
            saved_files.append(jpg_path.name)
        elif not dump_raw_ir:
            ir_state = None
            ir_mask = None

    if dump_raw_ir:
        scan_meta = {
            "frame_index": int(frame_index),
            "dpi": int(res.dpi),
            "bit_depth": int(res.bit_depth),
            "width_px": int(res.width_px),
            "height_px": int(res.height_px),
            "x_mm": float(res.x_mm),
            "y_mm": float(res.y_mm),
            "w_mm": float(res.w_mm),
            "h_mm": float(res.h_mm),
            "elapsed_s": float(res.elapsed_s),
            "focus_pos": res.focus_pos,
            "multisampling": int(getattr(res, "multisampling", 1)),
            "tile_count": int(getattr(res, "tile_count", 1)),
            "stitch_info": getattr(res, "stitch_info", None),
            "oriented_shape": [int(raw_rgb.shape[0]), int(raw_rgb.shape[1]), int(raw_rgb.shape[2])],
        }
        dumped = save_raw_ir_dump(
            raw_rgb=raw_rgb,
            raw_ir=raw_ir,
            params=params,
            dump_dir=out_dir / "raw_ir_dump",
            stem=stem,
            scan_meta=scan_meta,
            ir_mask=ir_mask,
            ir_diag=ir_diag,
        )
        saved_files.append(f"raw_ir_dump/{stem} ({len(dumped)}개)")

    return saved_files


class ExportWorker(QThread):
    """Dedicated FIFO background worker for film developing & saving in parallel with scanning."""

    frameExported = pyqtSignal(int, list)
    exportFailed = pyqtSignal(int, str)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._queue: queue.Queue = queue.Queue()

    def enqueue(self, job: dict) -> None:
        self._queue.put(job)

    def stop(self) -> None:
        self._queue.put(None)

    def run(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                self._queue.task_done()
                break
            frame_index: int = job["frame_index"]
            try:
                saved = self._process_job(job)
                self.frameExported.emit(frame_index, saved)
            except Exception as exc:
                self.exportFailed.emit(frame_index, str(exc))
            finally:
                self._queue.task_done()

    @staticmethod
    def _process_job(job: dict) -> list[str]:
        return _export_scan_result(
            res=job["res"],
            params=job["params"],
            out_dir=Path(job["out_dir"]),
            prefix=job["prefix"],
            fmt=job["fmt"],
            start_num=job["start_num"],
            prevent_overwrite=job["prevent_overwrite"],
            jpeg_quality=job["jpeg_quality"],
            frame_index=job["frame_index"],
            dump_raw_ir=bool(job.get("dump_raw_ir", False)),
        )


def _ir_to_u8_gray(src_ir: np.ndarray, is_u16: bool) -> np.ndarray:
    """Convert float32 or integer IR array to uint8 grayscale using the source proxy dtype."""
    if is_u16:
        return (np.clip(src_ir, 0, 65535).astype(np.uint16) >> 8).astype(np.uint8)
    return np.clip(src_ir + 0.5, 0, 255).astype(np.uint8)


def _format_mode2_ir_label(mask: Optional[np.ndarray], diag: Optional[dict]) -> str:
    reason = (diag or {}).get("skipped_reason")
    if reason == "bw_negative":
        return "IR 마스크 (생략: bw_negative)"
    if reason == "dark_leader":
        return "IR 마스크 (생략: dark_leader)"
    if reason == "defect_ratio_gt_0.22":
        return "IR 마스크 (안전장치 생략: >22%)"
    if reason == "defect_ratio_zero":
        return "IR 마스크 (검출 픽셀: 0 · 결함 없음)"
    cnt = int((mask > 0).sum()) if mask is not None else 0
    return f"IR 마스크 (검출 픽셀: {cnt})"


def _render_mode2_overlay(
    ir_u8: np.ndarray,
    mask: Optional[np.ndarray],
    rotation_deg: int,
    flip_horizontal: bool,
) -> np.ndarray:
    vis = np.stack([ir_u8, ir_u8, ir_u8], axis=-1)
    if mask is not None:
        vis[mask > 0] = [255, 64, 64]
    return _apply_orientation_u8(vis, rotation_deg, flip_horizontal)


class PreviewWorker(QThread):
    """Single-slot latest-wins worker executing Tab 2 IR cleaning & developing off the GUI thread."""

    previewReady = pyqtSignal(int, object)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._cond = threading.Condition()
        self._pending_job: Optional[dict[str, Any]] = None
        self._stop_requested = False

    def submit(self, gen: int, job: dict[str, Any]) -> None:
        with self._cond:
            self._pending_job = {"gen": int(gen), **job}
            self._cond.notify()

    def clear_pending(self) -> None:
        with self._cond:
            self._pending_job = None

    def inject_cached_analysis(self, analysis_key: Any, analysis_entry: dict[str, Any]) -> bool:
        with self._cond:
            if (
                self._pending_job is not None
                and self._pending_job.get("analysis_key") == analysis_key
                and self._pending_job.get("cached_analysis") is None
            ):
                self._pending_job["cached_analysis"] = analysis_entry
                return True
            return False

    def stop(self) -> None:
        with self._cond:
            self._stop_requested = True
            self._pending_job = None
            self._cond.notify()

    def run(self) -> None:
        while True:
            with self._cond:
                while self._pending_job is None and not self._stop_requested:
                    self._cond.wait()
                if self._stop_requested:
                    return
                job = self._pending_job
                self._pending_job = None

            if job is None:
                continue
            gen = int(job["gen"])
            try:
                result = self._execute_job(job)
            except Exception as exc:
                result = {"fidx": job.get("fidx"), "scan_gen": job.get("scan_gen"), "error": str(exc)}
            self.previewReady.emit(gen, result)

    @staticmethod
    def _execute_job(job: dict[str, Any]) -> dict[str, Any]:
        fidx: int = job["fidx"]
        scan_gen: int = job["scan_gen"]
        mode: int = job["mode"]
        params: RenderParams = job["params"]
        proxy_rgb: np.ndarray = job["proxy_rgb"]
        proxy_ir: Optional[np.ndarray] = job["proxy_ir"]
        proxy_dpi: int = int(job["proxy_dpi"])
        compare_orig: bool = bool(job.get("compare_orig", False))
        cached_entry: Optional[dict[str, Any]] = job.get("cached_entry")
        cache_key = job.get("cache_key")

        new_cache_entry: Optional[dict[str, Any]] = None
        new_analysis_entry: Optional[dict[str, Any]] = None
        active_entry = cached_entry
        analysis_key = job.get("analysis_key")

        if job.get("need_ir_compute") and active_entry is None and proxy_ir is not None:
            analysis = job.get("cached_analysis")
            full_rgb = job.get("full_rgb")
            full_ir = job.get("full_ir")
            full_dpi = int(job.get("full_dpi", proxy_dpi))
            if analysis is None and full_rgb is not None and full_ir is not None:
                analysis = prepare_ir_analysis(
                    full_rgb,
                    full_ir,
                    dpi=full_dpi,
                    film_type=params.film_type,
                )
                new_analysis_entry = analysis

            ir_diag: dict[str, Any] = {}
            lock = params.locked_calibration
            has_locked_neg = (
                params.film_type == "color_negative"
                and isinstance(lock, dict)
                and str(lock.get("film_type", "")) == "color_negative"
            )
            is_spectral_neg = (
                params.film_type == "color_negative"
                and getattr(params, "develop_engine", "classic") == "spectral"
            )
            need_rgb = _is_positive_film(params.film_type) or is_spectral_neg or has_locked_neg
            if analysis is not None:
                src_rgb = full_rgb if (full_rgb is not None and need_rgb) else proxy_rgb
                work_rgb, ir_mask, ir_state = restore_from_ir_analysis(
                    src_rgb,
                    analysis,
                    sensitivity=params.ir_sensitivity,
                    diag=ir_diag,
                    reconstruct_rgb=need_rgb,
                    target_max_dim=1400,
                )
                ir_aligned_u8 = ir_state.get("ir_aligned_u8") if ir_state else None
                if ir_aligned_u8 is None:
                    ir_aligned_u8 = _ir_to_u8_gray(proxy_ir, proxy_ir.dtype == np.uint16)
            else:
                work_rgb, ir_mask, ir_state = remove_dust_ir_density(
                    proxy_rgb,
                    proxy_ir,
                    dpi=proxy_dpi,
                    sensitivity=params.ir_sensitivity,
                    film_type=params.film_type,
                    diag=ir_diag,
                    reconstruct_rgb=need_rgb,
                )
                src_ir = (
                    ir_state["ir_aligned"]
                    if (ir_state and ir_state.get("ir_aligned") is not None)
                    else proxy_ir
                )
                ir_aligned_u8 = _ir_to_u8_gray(src_ir, proxy_ir.dtype == np.uint16)
            trimmed_state = {
                "cleaned_density_f32": ir_state.get("cleaned_density_f32") if ir_state else None,
                "base_rgb_norm": ir_state.get("base_rgb_norm") if ir_state else None,
            }
            active_entry = {
                "cleaned_rgb": work_rgb,
                "defect_mask": ir_mask,
                "ir_state": trimmed_state,
                "ir_aligned_u8": ir_aligned_u8,
                "diag": ir_diag,
            }
            new_cache_entry = active_entry

        spectral_diag_box: dict[str, Any] = {}
        if mode == 0:
            if compare_orig:
                render_params = RenderParams(
                    film_type=params.film_type,
                    sharpness=0.0,
                    rotation_deg=params.rotation_deg,
                    flip_horizontal=params.flip_horizontal,
                    ir_dust_removal=False,
                )
                work_rgb = proxy_rgb
                dev_ir_state = None
                ir_label = "원본 비교 (보정 OFF)"
            else:
                render_params = replace(params, ir_dust_removal=False)
                if active_entry is not None and params.ir_dust_removal and proxy_ir is not None and params.film_type != "bw_negative":
                    work_rgb = active_entry["cleaned_rgb"]
                    lock = params.locked_calibration
                    has_locked_neg = (
                        params.film_type == "color_negative"
                        and isinstance(lock, dict)
                        and str(lock.get("film_type", "")) == "color_negative"
                    )
                    is_spectral_neg = (
                        params.film_type == "color_negative"
                        and getattr(params, "develop_engine", "classic") == "spectral"
                    )
                    dev_ir_state = (
                        None
                        if (_is_positive_film(params.film_type) or is_spectral_neg or has_locked_neg)
                        else active_entry["ir_state"]
                    )
                    reason = (active_entry.get("diag") or {}).get("skipped_reason")
                    if reason == "dark_leader":
                        ir_label = "IR 보정 생략 (dark_leader)"
                    elif reason == "defect_ratio_gt_0.22":
                        ir_label = "IR 보정 생략 (>22%)"
                    else:
                        ir_label = "IR 보정 ON"
                else:
                    work_rgb = proxy_rgb
                    dev_ir_state = None
                    ir_label = "IR 보정 OFF"

            dev_extra = _filter_supported_kwargs(
                develop_film_frame,
                {"spectral_diag_out": spectral_diag_box},
            )
            disp_u8 = develop_film_frame(
                work_rgb,
                render_params,
                raw_ir=None,
                output_16bit=False,
                dpi=proxy_dpi,
                ir_state=dev_ir_state,
                **dev_extra,
            )
            is_gray = params.film_type == "bw_negative"
        else:
            assert active_entry is not None
            ir_u8 = active_entry["ir_aligned_u8"]
            mask = active_entry["defect_mask"]
            disp_u8 = _render_mode2_overlay(ir_u8, mask, params.rotation_deg, params.flip_horizontal)
            ir_label = _format_mode2_ir_label(mask, active_entry.get("diag"))
            is_gray = True

        return {
            "fidx": fidx,
            "scan_gen": scan_gen,
            "mode": mode,
            "compare_orig": compare_orig,
            "params": params,
            "disp_u8": disp_u8,
            "ir_label": ir_label,
            "is_grayscale": is_gray,
            "cache_key": cache_key,
            "cache_entry": new_cache_entry,
            "analysis_key": analysis_key,
            "analysis_entry": new_analysis_entry,
            "spectral_diag": spectral_diag_box.get("diagnostics"),
        }


class CoolscanMainWindow(QMainWindow):
    """Scan Studio for coolscan main window with manual strip framing & C-41 develop."""

    _Y_OFFSET_SCHEMA_KEY = "strip/y_offset_schema_version"
    _Y_OFFSET_SCHEMA_VERSION = 2
    _FRAME_AE_LOCKED_TOOLTIP = (
        "스트립 컬러,노출 잠금이 켜져 있어 프레임 자동 AE가 비활성화됩니다 (통스트립 고정 노출 사용)."
    )
    _FRAME_AE_DEFAULT_TOOLTIP = (
        "스캔 직전 각 프레임 중앙(30%) 영역을 하드웨어 자동 노출(AE)로 측광합니다 (다음 스캔부터 적용).\n"
        "• 네거티브: 기본 ON 권장\n"
        "• 슬라이드 (IT8 ICC 사용 시): OFF 권장 (고정 노출로 정확한 색·계조 재현)\n"
        "• 슬라이드 (IT8 ICC 미사용 시): 기본 OFF 상태로 두고 Tab 2의 '슬라이드 자동 레벨'을 켜거나, "
        "노출이 크게 어긋난 컷만 ON으로 스캔 권장"
    )
    _SLIDE_AUTO_LEVELS_DEFAULT_TOOLTIP = (
        "슬라이드(포지티브) 스캔 결과의 암부·명부를 자동으로 펼쳐 줍니다 (화면 즉시 반영).\n"
        "• IT8 캘리브레이션(ICC)을 사용하지 않는 경우 켜 두면 빠르고 보기 좋게 보정됩니다.\n"
        "• 스트립 컬러,노출 잠금이 켜져 있으면 개별 컷 대신 통스트립 전체 기준으로 동일 적용됩니다.\n"
        "• IT8 ICC 프로파일 적용 시에는 정확한 색 변환을 위해 자동으로 비활성화됩니다."
    )
    _SLIDE_AUTO_LEVELS_ICC_TOOLTIP = (
        "ICC 프로파일 적용 중에는 정확한 색·계조 유지를 위해 자동 레벨이 비활성화됩니다."
    )
    _LOCK_STRIP_COLOR_TOOLTIP = (
        "선택 시 '프레임 자동 AE 사용'이 자동 비활성화되며, 통스트립 전체 기준 노출과 색"
        "(필름 베이스·농도·화이트밸런스)을 모든 컷에 동일하게 적용합니다. "
        "해제 시 각 컷마다 개별 노출·색보정을 계산합니다. "
        "(개별 컷 CMY·D 및 슬라이더 보정은 항상 추가 적용됩니다.)"
    )

    def __init__(
        self,
        initial_simulation: bool = False,
        auto_connect: bool = True,
        enable_film_watch: bool = True,
        settings: Optional[QSettings] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(f"Scan Studio for coolscan v{__version__} (V ED · 5000 ED · 4000 ED · 9000 ED)")
        self.resize(1340, 840)
        self.setStyleSheet(DARK_STYLESHEET)

        self.real_scanner = CoolscanScanner()
        self.sim_scanner = SimulatedCoolscanScanner()
        self._simulation_mode = initial_simulation
        self._auto_connect = auto_connect
        self._enable_film_watch = enable_film_watch
        self._settings = settings if settings is not None else QSettings("ScanStudioForCoolscan", "ScanStudioForCoolscan")

        self._usb_lock = threading.Lock()
        self._worker: Optional[ScanWorker] = None
        self._poll_worker: Optional[FilmPollWorker] = None
        self._close_pending = False
        self._export_stop_sent = False
        self._export_worker = ExportWorker(parent=self)
        self._export_worker.frameExported.connect(self._on_frame_exported)
        self._export_worker.exportFailed.connect(self._on_frame_export_failed)
        self._export_worker.start()
        self._last_film_ready: Optional[bool] = None
        self._pending_auto_preview = False
        self._silent_diag_failure = False
        self._connected_product: str = ""
        self._connected_adapter: str = "SA-21"
        self._task_start_t: float = 0.0
        self._last_task_is_batch: bool = False
        self._session_scan_success_count: int = 0
        self._current_batch_start_num: int = 1
        self._batch_scanned_indices: list[int] = []
        self._pending_export_count: int = 0
        self._frame_start_nums: dict[int, int] = {}

        self._raw_strip_result: Optional[ScanResult] = None
        self._strip_landscape_raw: Optional[np.ndarray] = None
        self._strip_base_disp_u8: Optional[np.ndarray] = None
        self._strip_overlays_active: bool = False
        self._strip_locked_cal: Optional[dict[str, Any]] = None
        self._persist_strip_lock: bool = False
        self._strip_locked_exposures: Optional[dict[int, int]] = None
        self._strip_locked_spectral_base_rgb: Optional[tuple[float, float, float]] = None
        self._cut_spectral_base_override: Optional[tuple[float, float, float]] = None
        self._icc_profile_path: Optional[str] = None
        self._strip_cut_raw_cache: dict[int, tuple[int, int, int, np.ndarray]] = {}
        self._frame_scanned_geom: dict[int, tuple[float, float, float, float]] = {}
        self._pending_scan_geom: dict[int, tuple[float, float, float, float]] = {}
        self._strip_show_positive = True
        self._strip_len_mm = 232.0
        self._strip_height_mm = 25.06
        self._active_ls9000_preset: Optional[str] = None

        # Per-frame cached raw scans, lightweight Tab 2 proxies, and render parameters
        self._scanned_frames: dict[int, ScanResult] = {}
        self._preview_only_frames: set[int] = set()
        self._saved_y_offsets: dict[str, float] = {}
        self._frame_scan_gen: dict[int, int] = {}
        self._preview_gen: int = 0
        self._preview_proxies: dict[int, tuple[np.ndarray, Optional[np.ndarray], int]] = {}
        self._ir_proxy_cache: OrderedDict[tuple[int, int, str, int], dict[str, Any]] = OrderedDict()
        self._ir_proxy_cache_max: int = 12
        self._ir_analysis_cache: OrderedDict[tuple[int, int, str], dict[str, Any]] = OrderedDict()
        self._ir_analysis_cache_max: int = 4
        self._preview_worker = PreviewWorker(parent=self)
        self._preview_worker.previewReady.connect(self._on_preview_ready)
        self._preview_worker.start()
        self._frame_params: dict[int, RenderParams] = {}
        self._default_params = RenderParams()
        self._last_film_type = self._default_params.film_type
        self._last_dev_pixmap: Optional[QPixmap] = None
        self._updating_controls = False
        self._cmy_c: int = 0
        self._cmy_m: int = 0
        self._cmy_y: int = 0
        self._cmy_d: int = 0
        self._saved_multisampling: int = 1
        self._saved_frame_ae: bool = True
        self._holder_af_done: bool = False
        self._worker_af_requested: bool = False
        self._is_busy: bool = False

        if getattr(sys, "frozen", False):
            if sys.platform == "darwin":
                default_out = str(Path.home() / "Pictures" / "ScanStudioForCoolscan")
            else:
                default_out = str(Path(sys.executable).resolve().parent / "scans")
        else:
            default_out = str(Path.cwd() / "scans")
        self._output_dir = default_out

        self._preview_debounce_timer = QTimer(self)
        self._preview_debounce_timer.setSingleShot(True)
        self._preview_debounce_timer.setInterval(45)
        self._preview_debounce_timer.timeout.connect(self._update_develop_preview)

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(2000)
        self._poll_timer.timeout.connect(self._on_poll_timer_tick)

        self._build_ui()
        self._refresh_scanner_list(preserve_selection=False, bind=not initial_simulation)
        self._apply_preset(6, reset_offset=True)
        self._load_settings()
        self._sync_y_offset_ui_for_scanner()
        self._sync_dev_controls_from_params(self._default_params)
        self._sync_film_type_ui(self._default_params.film_type)
        self._update_multisampling_ui()
        self._update_frame_ae_ui()
        self._sync_persist_strip_lock_ui()
        self._sync_spectral_ui()
        self._sync_ls9000_ui(auto_apply_holder_preset=False)
        self._sync_ma21_ui(auto_apply_preset=False)

        if initial_simulation:
            self._chk_sim.setChecked(True)
            self._on_connect_clicked()
        elif self._auto_connect:
            QTimer.singleShot(250, self._on_startup_auto_connect)

        if self._enable_film_watch:
            self._poll_timer.start()

    # --- UI Construction ---

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(10, 8, 10, 10)
        outer.setSpacing(8)

        # 1. Top Toolbar
        toolbar = QFrame()
        toolbar.setStyleSheet(
            "QFrame { background-color: #1c2029; border: 1px solid #2b3240; border-radius: 6px; }"
            "QPushButton { padding: 5px 8px; }"
        )
        tb_lay = QHBoxLayout(toolbar)
        tb_lay.setContentsMargins(6, 4, 6, 4)
        tb_lay.setSpacing(4)

        title_lbl = QLabel("Scan Studio for coolscan")
        title_lbl.setFont(QFont(_UI_FONT, 11, QFont.Bold))
        title_lbl.setStyleSheet("color: #f8fafc; border: none;")
        tb_lay.addWidget(title_lbl)

        self._status_badge = QLabel()
        self._status_badge.setTextFormat(Qt.RichText)
        self._status_badge.setStyleSheet(
            "background: transparent; border: none; color: #cbd5e1; padding: 0 4px; font-weight: 600;"
        )
        self._set_status_indicator("미연결", "#64748b")
        tb_lay.addWidget(self._status_badge)

        self._combo_scanner = QComboBox()
        self._combo_scanner.setMinimumWidth(110)
        self._combo_scanner.setMinimumContentsLength(4)
        self._combo_scanner.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self._combo_scanner.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._combo_scanner.setToolTip("연결된 Coolscan 스캐너(USB V ED · 5000 ED / FireWire 4000 ED · 9000 ED)를 선택합니다.")
        self._combo_scanner.currentIndexChanged.connect(self._on_scanner_selected)
        tb_lay.addWidget(self._combo_scanner, stretch=1)

        self._btn_refresh_devs = QPushButton("새로고침")
        self._btn_refresh_devs.setToolTip("USB 및 FireWire 스캐너 목록을 다시 검색합니다.")
        self._btn_refresh_devs.clicked.connect(lambda: self._refresh_scanner_list(preserve_selection=True))
        tb_lay.addWidget(self._btn_refresh_devs)

        self._chk_auto_preview = QCheckBox("자동 프리뷰")
        self._chk_auto_preview.setChecked(True)
        self._chk_auto_preview.setToolTip("필름 또는 홀더 삽입이 감지되면 자동으로 전체 프리뷰를 실행합니다.")
        tb_lay.addWidget(self._chk_auto_preview)

        self._chk_sim = QCheckBox("시뮬레이션")
        self._chk_sim.setToolTip("실기기/필름 없이 가상 6컷 필름으로 전체 기능을 테스트합니다.")
        self._chk_sim.toggled.connect(self._on_sim_toggled)
        tb_lay.addWidget(self._chk_sim)

        self._btn_connect = QPushButton("스캐너 연결")
        self._btn_connect.clicked.connect(self._on_connect_clicked)
        tb_lay.addWidget(self._btn_connect)

        self._btn_diag = QPushButton("SA-21 진단")
        self._btn_diag.clicked.connect(self._on_diag_clicked)
        tb_lay.addWidget(self._btn_diag)

        self._btn_eject = QPushButton("필름 배출")
        self._btn_eject.clicked.connect(self._on_eject_clicked)
        tb_lay.addWidget(self._btn_eject)

        self._btn_about = QPushButton("정보 / 라이선스")
        self._btn_about.setToolTip("애플리케이션 정보, 라이선스 및 오픈소스 고지를 확인합니다.")
        self._btn_about.clicked.connect(self._on_about_clicked)
        tb_lay.addWidget(self._btn_about)

        outer.addWidget(toolbar)

        # 2. Main Split Content (Left Tabs + Right Scan/Save Panel)
        splitter = QSplitter(Qt.Horizontal)
        outer.addWidget(splitter, stretch=1)

        self._tabs = QTabWidget()
        splitter.addWidget(self._tabs)
        splitter.addWidget(self._build_right_panel())
        splitter.setSizes([980, 330])

        self._tabs.addTab(self._build_strip_tab(), "1. 통스트립 파노라마 && 프레임 지정")
        self._tabs.addTab(self._build_develop_tab(), "2. 프레임 보정 && IR 먼지 확인")

    def _build_strip_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        # Action row 1a: Preview Scan, View, Auto-Align & Zoom
        row1a = QHBoxLayout()
        row1a.setSpacing(5)
        self._btn_scan_strip = QPushButton("통스트립 프리뷰 스캔 (100 DPI)")
        self._btn_scan_strip.setObjectName("primaryBtn")
        self._btn_scan_strip.clicked.connect(self._on_scan_strip_clicked)
        row1a.addWidget(self._btn_scan_strip)

        self._btn_toggle_strip_inv = QPushButton("보기: 반전 컬러")
        self._btn_toggle_strip_inv.clicked.connect(self._on_toggle_strip_view)
        row1a.addWidget(self._btn_toggle_strip_inv)

        self._btn_auto_align = QPushButton("자동 위치 맞춤")
        self._btn_auto_align.setToolTip("통스트립 프리뷰의 프레임 경계를 분석해 시작 오프셋과 피치를 자동 정렬합니다.")
        self._btn_auto_align.clicked.connect(self._on_auto_align_frames_clicked)
        row1a.addWidget(self._btn_auto_align)

        row1a.addStretch(1)
        for z_txt, z_tip, z_w, z_arg in [
            ("-", "스트립 축소", 30, 1.0 / 1.25),
            ("100%", "스트립 확대 초기화 (마우스 휠로도 확대/축소 가능)", 52, None),
            ("+", "스트립 확대", 30, 1.25),
        ]:
            btn_z = QPushButton(z_txt)
            btn_z.setFixedWidth(z_w)
            btn_z.setStyleSheet("padding: 5px 4px;")
            btn_z.setToolTip(z_tip)
            btn_z.clicked.connect(lambda _=False, arg=z_arg: self._adjust_strip_zoom(arg))
            if z_arg is None:
                self._btn_strip_zoom_reset = btn_z
            row1a.addWidget(btn_z)
        lay.addLayout(row1a)

        # Action row 1_opts: Auto-Y, Lead Prepend & Strip Color/Exposure Lock
        row1_opts = QHBoxLayout()
        row1_opts.setSpacing(10)
        self._chk_auto_y_cal = QCheckBox("프리뷰 시 자동 Y보정")
        self._chk_auto_y_cal.setChecked(True)
        self._chk_auto_y_cal.setToolTip(
            "선택 시(기본값) 통스트립 프리뷰 직후 저해상도 1패스 프로브로 현재 스트립의 실제 Y 오프셋(mm)을 자동 측정·적용합니다. "
            "해제 시 수동 Y 보정값만 사용하며 통스트립 프리뷰만 실행합니다."
        )
        row1_opts.addWidget(self._chk_auto_y_cal)

        self._chk_prepend_lead = QCheckBox("선단 보강")
        self._chk_prepend_lead.setChecked(False)
        self._chk_prepend_lead.setToolTip(
            "선택 시 97 DPI 통스트립 프리뷰 직후 필름 선단(hw_y=0)을 추가 스캔해 "
            "누락된 앞쪽 영역(약 1.3~3 mm)을 프리뷰 왼쪽에 자동 병합합니다. (약 15~18초 추가 소요)"
        )
        row1_opts.addWidget(self._chk_prepend_lead)

        self._chk_lock_strip_color = QCheckBox("스트립 컬러,노출 잠금")
        self._chk_lock_strip_color.setChecked(False)
        self._chk_lock_strip_color.setToolTip(self._LOCK_STRIP_COLOR_TOOLTIP)
        self._chk_lock_strip_color.toggled.connect(self._on_lock_strip_color_toggled)
        row1_opts.addWidget(self._chk_lock_strip_color)

        self._chk_persist_strip_lock = QCheckBox("현재 잠금 설정 유지")
        self._chk_persist_strip_lock.setChecked(False)
        self._chk_persist_strip_lock.setEnabled(False)
        self._chk_persist_strip_lock.setToolTip(
            "체크 시 필름 배출·다음 스트립 삽입 후에도 현재 롤의 컬러·노출·스펙트럼 베이스 잠금 기준을 "
            "그대로 유지합니다 (세션 전용 · 앱 재시작 시 자동 해제)."
        )
        self._chk_persist_strip_lock.toggled.connect(self._on_persist_strip_lock_toggled)
        row1_opts.addWidget(self._chk_persist_strip_lock)

        self._chk_safe_slot_preview = QCheckBox("슬롯 프리뷰")
        self._chk_safe_slot_preview.setChecked(False)
        self._chk_safe_slot_preview.setToolTip(
            "체크 시 고속 연속 프리뷰(97 DPI) 대신 슬롯별 분할 프리뷰(100 DPI)를 사용합니다. "
            "6컷 고밀도 필름 등에서 SA-21이 필름을 자체 배출하는 경우 우회용으로 사용하세요."
        )
        row1_opts.addWidget(self._chk_safe_slot_preview)

        row1_opts.addStretch(1)
        lay.addLayout(row1_opts)

        # Action row 1b: Presets, Panorama Mode, Cut Add/Del & Nudge
        row1b = QHBoxLayout()
        row1b.setSpacing(4)
        self._preset_btns: list[QPushButton] = []
        for label, count in [("35mm 6컷", 6), ("35mm 4컷", 4), ("하프 12컷", 12)]:
            btn = QPushButton(label)
            btn.setStyleSheet("padding: 4px 6px;")
            btn.clicked.connect(lambda _=False, c=count: self._apply_preset(c, reset_offset=False))
            row1b.addWidget(btn)
            self._preset_btns.append(btn)

        self._btn_preset_xpan = QPushButton("XPan (65mm)")
        self._btn_preset_xpan.setStyleSheet("padding: 4px 6px;")
        self._btn_preset_xpan.setToolTip("파노라마 모드를 켜고 24×65mm XPan 프레임 프리셋을 배치합니다.")
        self._btn_preset_xpan.clicked.connect(self._apply_xpan_preset)
        row1b.addWidget(self._btn_preset_xpan)

        self._chk_panorama_mode = QCheckBox("파노라마 모드")
        self._chk_panorama_mode.setChecked(False)
        self._chk_panorama_mode.setToolTip(
            "해제 시 일반 35mm 단일 패스 최대 길이(37.84mm)로 제한합니다. "
            "선택 시 XPan 65mm 및 최대 ~100mm 파노라마를 멀티타일 자동 분할·무이음새 병합 스캔합니다."
        )
        self._chk_panorama_mode.toggled.connect(self._on_panorama_mode_toggled)
        row1b.addWidget(self._chk_panorama_mode)

        row1b.addStretch(1)
        self._btn_add_cut = QPushButton("컷 추가")
        self._btn_add_cut.setStyleSheet("padding: 4px 6px;")
        self._btn_add_cut.setToolTip("새 프레임 컷을 추가합니다.")
        self._btn_add_cut.clicked.connect(self._on_add_frame_clicked)
        row1b.addWidget(self._btn_add_cut)

        self._btn_del_cut = QPushButton("컷 삭제")
        self._btn_del_cut.setStyleSheet("padding: 4px 6px;")
        self._btn_del_cut.setToolTip("선택한 프레임 컷을 삭제합니다 (Del).")
        self._btn_del_cut.clicked.connect(self._on_del_frame_clicked)
        row1b.addWidget(self._btn_del_cut)

        self._btn_nudge_l = QPushButton("◀ -0.5")
        self._btn_nudge_l.setStyleSheet("padding: 4px 5px;")
        self._btn_nudge_l.setToolTip("선택 컷을 왼쪽으로 0.5mm 이동 (키보드 ← / Shift+←)")
        self._btn_nudge_l.clicked.connect(lambda: self._nudge_selected(-0.5))
        row1b.addWidget(self._btn_nudge_l)

        self._btn_nudge_r = QPushButton("+0.5 ▶")
        self._btn_nudge_r.setStyleSheet("padding: 4px 5px;")
        self._btn_nudge_r.setToolTip("선택 컷을 오른쪽으로 0.5mm 이동 (키보드 → / Shift+→)")
        self._btn_nudge_r.clicked.connect(lambda: self._nudge_selected(0.5))
        row1b.addWidget(self._btn_nudge_r)

        self._btn_all_l = QPushButton("전체 ◀")
        self._btn_all_l.setStyleSheet("padding: 4px 5px;")
        self._btn_all_l.setToolTip("모든 프레임을 함께 왼쪽으로 0.5mm 이동")
        self._btn_all_l.clicked.connect(lambda: self._nudge_all(-0.5))
        row1b.addWidget(self._btn_all_l)

        self._btn_all_r = QPushButton("전체 ▶")
        self._btn_all_r.setStyleSheet("padding: 4px 5px;")
        self._btn_all_r.setToolTip("모든 프레임을 함께 오른쪽으로 0.5mm 이동")
        self._btn_all_r.clicked.connect(lambda: self._nudge_all(0.5))
        row1b.addWidget(self._btn_all_r)
        lay.addLayout(row1b)

        # Action row 1b-2: SA-30 roll film section stepper (visible only when the feeder reports > 6 frames)
        self._roll_section_idx = 0
        self._roll_bar = QWidget()
        row_roll = QHBoxLayout(self._roll_bar)
        row_roll.setContentsMargins(0, 0, 0, 0)
        row_roll.setSpacing(4)
        self._lbl_roll_section = QLabel("롤 필름 (SA-30): 1~6컷")
        self._lbl_roll_section.setStyleSheet(
            "color: #93c5fd; font-weight: bold; padding: 2px 6px; "
            "background-color: #162033; border: 1px solid #2b3d59; border-radius: 4px;"
        )
        row_roll.addWidget(self._lbl_roll_section)
        self._chk_roll_full = QCheckBox("롤 전체 고속 프리뷰")
        self._chk_roll_full.setChecked(True)
        self._chk_roll_full.setToolTip(
            "체크 시 통스트립 프리뷰가 롤 전체(최대 40컷)를 97 DPI 연속 스캔 한 번으로 읽습니다. "
            "해제하면 기존처럼 앞쪽 약 303 mm만 프리뷰하고 6컷 구간 이동 버튼으로 나머지를 봅니다. "
            "짧은 스트립을 넣었을 때는 해제를 권장합니다."
        )
        self._chk_roll_full.toggled.connect(self._on_roll_full_toggled)
        row_roll.addWidget(self._chk_roll_full)
        self._btn_roll_layout = QPushButton("롤 컷 자동 배치")
        self._btn_roll_layout.setStyleSheet("padding: 4px 6px;")
        self._btn_roll_layout.setToolTip("현재 시작 위치·간격·컷 길이로 필름 끝까지 프레임을 채웁니다 (최대 40컷).")
        self._btn_roll_layout.clicked.connect(self._apply_roll_preset)
        row_roll.addWidget(self._btn_roll_layout)
        self._btn_roll_prev = QPushButton("◀ 이전 6컷")
        self._btn_roll_prev.setStyleSheet("padding: 4px 6px;")
        self._btn_roll_prev.setToolTip("롤 필름의 이전 6컷 구간으로 이동해 프리뷰를 다시 스캔합니다.")
        self._btn_roll_prev.clicked.connect(lambda: self._shift_roll_section(-1))
        row_roll.addWidget(self._btn_roll_prev)
        self._btn_roll_next = QPushButton("다음 6컷 ▶")
        self._btn_roll_next.setStyleSheet("padding: 4px 6px;")
        self._btn_roll_next.setToolTip(
            "롤 필름을 6컷(228 mm)만큼 앞으로 옮긴 구간을 프리뷰합니다. "
            "프레임 배치는 그대로 유지되며, 2구간부터는 슬롯 분할 프리뷰(100 DPI)를 사용합니다."
        )
        self._btn_roll_next.clicked.connect(lambda: self._shift_roll_section(1))
        row_roll.addWidget(self._btn_roll_next)
        self._btn_roll_first = QPushButton("처음 구간")
        self._btn_roll_first.setStyleSheet("padding: 4px 6px;")
        self._btn_roll_first.clicked.connect(lambda: self._shift_roll_section(-self._roll_section_idx))
        row_roll.addWidget(self._btn_roll_first)
        row_roll.addStretch(1)
        self._roll_bar.setVisible(False)
        lay.addWidget(self._roll_bar)

        # Action row 1c: LS-9000 Medium-Format & Holder Layout Presets (visible when LS-9000 is active)
        self._ls9000_preset_bar = QWidget()
        row1c = QHBoxLayout(self._ls9000_preset_bar)
        row1c.setContentsMargins(0, 0, 0, 0)
        row1c.setSpacing(4)
        self._lbl_ls9000_holder = QLabel("LS-9000 홀더: SL-1")
        self._lbl_ls9000_holder.setStyleSheet(
            "color: #93c5fd; font-weight: bold; padding: 2px 6px; "
            "background-color: #162033; border: 1px solid #2b3d59; border-radius: 4px;"
        )
        row1c.addWidget(self._lbl_ls9000_holder)

        self._ls9000_preset_btns: list[QPushButton] = []
        ls9000_presets = [
            ("6×4.5 (4컷)", "mf_645", "FH-869S/G/GR 중형 6×4.5 (43.5×56mm · 4컷)"),
            ("6×6 (3컷)", "mf_66", "FH-869S/G/GR 중형 6×6 (58.5×56mm · 3컷)"),
            ("6×7 (2컷)", "mf_67", "FH-869S/G/GR 중형 6×7 (71×56mm · 2컷)"),
            ("6×8 (2컷)", "mf_68", "FH-869S/G/GR 중형 6×8 (78×56mm · 2컷)"),
            ("6×9 (2컷)", "mf_69", "FH-869S/G/GR 중형 6×9 (83.6×56mm · 2컷)"),
            ("P27 (56×24, 7컷)", "mf_p27", "핫셀블라드 P27 포맷 (FH-869S/G/GR · 56.9×24.0mm · 피치 25.7mm · 최대 7컷)"),
            ("612 (2타일)", "mf_612", "FH-869 중형 6×12 파노라마 (56×114mm · 2타일 자동 병합, 겹침 ~22mm)"),
            ("617 (3타일)", "mf_617", "FH-869 중형 6×17 파노라마 (56×170mm · 3타일 자동 병합, 겹침 ~20mm)"),
            ("FH-835S (12컷)", "fh835s_12", "FH-835S 35mm 스트립 6컷×2줄 = 12컷 (25.4×37.5mm)"),
            ("FH-835M (5컷)", "fh835m_5", "FH-835M 35mm 마운트 슬라이드 5컷"),
        ]
        for p_label, p_key, p_tip in ls9000_presets:
            pbtn = QPushButton(p_label)
            pbtn.setStyleSheet("padding: 4px 5px;")
            pbtn.setToolTip(p_tip)
            pbtn.clicked.connect(lambda _=False, k=p_key: self._apply_ls9000_preset(k))
            row1c.addWidget(pbtn)
            self._ls9000_preset_btns.append(pbtn)
        row1c.addStretch(1)
        self._ls9000_preset_bar.setVisible(False)
        lay.addWidget(self._ls9000_preset_bar)

        # Action row 2: Start Offset, Pitch, Frame Length, Y-Offset & Relayout
        row2 = QHBoxLayout()
        row2.setSpacing(6)
        row2.addWidget(QLabel("시작(mm):"))
        self._spin_offset = QDoubleSpinBox()
        self._spin_offset.setRange(0.0, 50.0)
        self._spin_offset.setSingleStep(0.5)
        self._spin_offset.setValue(2.5)
        row2.addWidget(self._spin_offset)

        row2.addWidget(QLabel("피치(mm):"))
        self._spin_pitch = QDoubleSpinBox()
        self._spin_pitch.setRange(15.0, 45.0)
        self._spin_pitch.setSingleStep(0.2)
        self._spin_pitch.setValue(38.0)
        row2.addWidget(self._spin_pitch)

        row2.addWidget(QLabel("길이(mm):"))
        self._spin_flen = QDoubleSpinBox()
        self._spin_flen.setKeyboardTracking(False)
        self._spin_flen.setRange(14.0, 50.0)
        self._spin_flen.setDecimals(2)
        self._spin_flen.setSingleStep(0.5)
        self._spin_flen.setValue(37.84)
        self._spin_flen.setToolTip(f"프레임 가로 길이 (단일 패스 최대 {CoolscanScanner.MAX_SINGLE_PASS_MM:.2f} mm)")
        self._spin_flen.valueChanged.connect(self._on_flen_changed)
        row2.addWidget(self._spin_flen)

        row2.addWidget(QLabel("Y보정(mm):"))
        self._spin_y_offset = QDoubleSpinBox()
        self._spin_y_offset.setRange(-15.0, 15.0)
        self._spin_y_offset.setDecimals(2)
        self._spin_y_offset.setSingleStep(0.2)
        self._spin_y_offset.setToolTip(
            "프리뷰 대비 본스캔 Y축 오프셋(mm). "
            "+ 값은 스캔 시작점을 오른쪽으로 옮겨 결과물을 왼쪽으로 당기고, "
            "- 값은 스캔 시작점을 왼쪽으로 옮겨 결과물을 오른쪽으로 밉니다."
        )
        self._spin_y_offset.valueChanged.connect(self._on_y_offset_changed)
        row2.addWidget(self._spin_y_offset)

        self._btn_relayout = QPushButton("재배치")
        self._btn_relayout.setStyleSheet("padding: 4px 10px;")
        self._btn_relayout.clicked.connect(lambda _=False: self._on_relayout_clicked())
        row2.addWidget(self._btn_relayout)

        row2.addStretch(1)
        lay.addLayout(row2)

        # Strip Canvas inside horizontal scroll area
        self._strip_canvas = StripCanvasWidget()
        self._strip_canvas.frameSelected.connect(self._on_canvas_frame_selected)
        self._strip_canvas.frameDoubleClicked.connect(self._on_canvas_frame_double_clicked)
        self._strip_canvas.framesChanged.connect(self._refresh_frame_list)
        self._strip_canvas.deleteRequested.connect(self._on_del_frame_clicked)
        self._strip_canvas.zoomChanged.connect(self._on_strip_zoom_changed)
        self._strip_canvas.maxLengthExceeded.connect(self._on_drag_length_exceeded)
        self._strip_canvas.eyedropper_clicked.connect(self._on_strip_eyedropper_clicked)
        self._strip_canvas.eyedropper_cancelled.connect(self._on_strip_eyedropper_cancelled)

        self._strip_scroll = QScrollArea()
        self._strip_scroll.setWidgetResizable(True)
        self._strip_scroll.setFrameShape(QFrame.NoFrame)
        self._strip_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._strip_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._strip_scroll.setWidget(self._strip_canvas)
        lay.addWidget(self._strip_scroll, stretch=3)

        # Compact per-frame Noritsu CMY·D & Rotation bar for selected strip cut
        self._strip_grade_bar = self._build_strip_grade_bar()
        lay.addWidget(self._strip_grade_bar)

        # Bottom Guide + Frame Checklist
        bottom_box = QGroupBox("프레임 목록 (클릭 선택 · 더블클릭 보정 탭 이동 · 우클릭/체크박스 스캔 포함/제외)")
        b_lay = QVBoxLayout(bottom_box)
        self._frame_list = QListWidget()
        self._frame_list.setMaximumHeight(160)
        self._frame_list.itemClicked.connect(self._on_list_item_clicked)
        self._frame_list.itemDoubleClicked.connect(self._on_list_item_double_clicked)
        self._frame_list.currentRowChanged.connect(self._on_list_row_changed)
        self._frame_list.itemChanged.connect(self._on_list_item_changed)
        b_lay.addWidget(self._frame_list)
        lay.addWidget(bottom_box, stretch=1)
        return tab

    def _build_develop_tab(self) -> QWidget:
        tab = QWidget()
        lay = QHBoxLayout(tab)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)

        # Left side: View controls + Preview image
        left_col = QVBoxLayout()
        top_bar = QHBoxLayout()
        top_bar.addWidget(QLabel("프레임:"))
        self._combo_dev_frame = QComboBox()
        self._combo_dev_frame.setMinimumWidth(95)
        self._combo_dev_frame.currentIndexChanged.connect(self._on_dev_frame_changed)
        top_bar.addWidget(self._combo_dev_frame)

        top_bar.addSpacing(4)
        top_bar.addWidget(QLabel("채널:"))
        self._combo_view_mode = QComboBox()
        self._combo_view_mode.setMinimumWidth(115)
        self._combo_view_mode.addItem("결과 (반전 + IR 보정)", "result")
        self._combo_view_mode.addItem("원본 네거티브", "negative")
        self._combo_view_mode.addItem("IR 먼지 마스크", "ir_mask")
        self._combo_view_mode.currentIndexChanged.connect(lambda _: self._update_develop_preview())
        top_bar.addWidget(self._combo_view_mode)

        self._btn_zoom_100 = QPushButton("100% 원본")
        self._btn_zoom_100.setCheckable(True)
        self._btn_zoom_100.setToolTip("1:1 픽셀 등배로 그레인 및 초점을 확인합니다.")
        self._btn_zoom_100.toggled.connect(lambda _: self._apply_dev_preview_pixmap())
        top_bar.addWidget(self._btn_zoom_100)

        self._btn_compare_orig = QPushButton("원본 비교")
        self._btn_compare_orig.setCheckable(True)
        self._btn_compare_orig.setToolTip("토글 시 기본 현상 상태(보정 OFF)와 비교합니다.")
        self._btn_compare_orig.toggled.connect(lambda _: self._update_develop_preview())
        top_bar.addWidget(self._btn_compare_orig)

        top_bar.addStretch(1)

        self._lbl_dev_cursor = QLabel("좌표: -")
        self._lbl_dev_cursor.setMinimumWidth(105)
        self._lbl_dev_cursor.setAlignment(Qt.AlignCenter)
        self._lbl_dev_cursor.setStyleSheet(
            f"color: #38bdf8; font-family: '{_MONO_FONT}'; padding: 2px 8px; "
            "background-color: #101318; border: 1px solid #2b3240; border-radius: 4px;"
        )
        top_bar.addWidget(self._lbl_dev_cursor)
        left_col.addLayout(top_bar)

        meta_bar = QHBoxLayout()
        meta_bar.setSpacing(8)
        self._chk_lock_strip_color_dev = QCheckBox("스트립 컬러,노출 잠금")
        self._chk_lock_strip_color_dev.setChecked(self._chk_lock_strip_color.isChecked())
        self._chk_lock_strip_color_dev.setToolTip(self._chk_lock_strip_color.toolTip())
        self._chk_lock_strip_color_dev.toggled.connect(self._on_lock_strip_color_toggled)
        meta_bar.addWidget(self._chk_lock_strip_color_dev)

        self._lbl_dev_meta = QLabel("스캔된 프레임이 없습니다.")
        self._lbl_dev_meta.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self._lbl_dev_meta.setStyleSheet("color: #94a3b8; padding: 1px 4px;")
        meta_bar.addWidget(self._lbl_dev_meta, stretch=1)
        left_col.addLayout(meta_bar)

        self._preview_scroll = QScrollArea()
        self._preview_scroll.setWidgetResizable(True)
        self._preview_label = ImagePreviewLabel(
            "Tab 1에서 프레임을 선택하고 '선택 프레임 스캔' 또는 '일괄 스캔'을 실행하세요."
        )
        self._preview_label.setAlignment(Qt.AlignCenter)
        self._preview_label.setStyleSheet("background-color: #101318; color: #7d8798; border-radius: 6px;")
        self._preview_label.mouseHovered.connect(self._on_dev_image_hovered)
        self._preview_label.mouseLeft.connect(self._on_dev_image_left)
        self._preview_label.mouseClicked.connect(self._on_cut_eyedropper_clicked)
        self._preview_label.eyedropperCancelled.connect(self._on_cut_eyedropper_cancelled)
        self._preview_scroll.setWidget(self._preview_label)
        left_col.addWidget(self._preview_scroll, stretch=1)
        lay.addLayout(left_col, stretch=1)

        # Right side: Develop Sliders (scrollable so Histogram stays unclipped)
        dev_box = QGroupBox("필름 현상 && IR 먼지 보정")
        dev_box.setFixedWidth(286)
        box_lay = QVBoxLayout(dev_box)
        box_lay.setContentsMargins(4, 6, 4, 6)

        dev_scroll = QScrollArea()
        dev_scroll.setWidgetResizable(True)
        dev_scroll.setFrameShape(QFrame.NoFrame)
        dev_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        dev_inner = QWidget()
        form = QVBoxLayout(dev_inner)
        form.setContentsMargins(4, 2, 4, 4)
        form.setSpacing(4)

        fl = QFormLayout()
        fl.setVerticalSpacing(4)
        self._combo_film_type = QComboBox()
        self._combo_film_type.addItem("컬러 네거티브 (C-41)", "color_negative")
        self._combo_film_type.addItem("흑백 네거티브 (B&W)", "bw_negative")
        self._combo_film_type.addItem("슬라이드 (Positive)", "slide_positive")
        self._combo_film_type.currentIndexChanged.connect(
            lambda _: self._on_film_type_changed(self._combo_film_type)
        )
        fl.addRow("필름 종류:", self._combo_film_type)

        self._sld_ev, self._lbl_ev = self._make_slider(-250, 250, 0, fl, "노출 (EV):", debounced=True)
        self._sld_con, self._lbl_con = self._make_slider(50, 180, 100, fl, "대비:", debounced=True)
        self._sld_bclip, self._lbl_bclip = self._make_slider(0, 30, 1, fl, "암부 클립:", debounced=True, label_text="0.1%")
        self._sld_wclip, self._lbl_wclip = self._make_slider(0, 30, 1, fl, "명부 클립:", debounced=True, label_text="0.1%")
        self._sld_temp, self._lbl_temp = self._make_slider(-100, 100, 0, fl, "색온도:", debounced=True)
        self._sld_tint, self._lbl_tint = self._make_slider(-100, 100, 0, fl, "틴트:", debounced=True)
        self._sld_sat, self._lbl_sat = self._make_slider(0, 180, 100, fl, "채도:", debounced=True)
        self._sld_sharp, self._lbl_sharp = self._make_slider(0, 150, 0, fl, "선명도:", debounced=True)

        self._btn_reset_sliders = QPushButton("슬라이더 초기화")
        self._btn_reset_sliders.setToolTip(
            "노출·대비·암부/명부 클립·색온도·틴트·채도·선명도 8개 슬라이더만 기본값으로 되돌립니다 "
            "(필름 종류·IR·회전·좌우 반전·노리츠 CMY·D·ICC 설정 유지)."
        )
        self._btn_reset_sliders.clicked.connect(self._on_reset_sliders)
        fl.addRow(self._btn_reset_sliders)

        self._chk_ir_remove = QCheckBox("IR 먼지/스크래치 자동 복구")
        self._chk_ir_remove.setChecked(True)
        self._chk_ir_remove.toggled.connect(self._on_dev_param_changed)
        fl.addRow(self._chk_ir_remove)

        self._sld_ir_sens, self._lbl_ir_sens = self._make_slider(10, 100, 55, fl, "IR 민감도:", debounced=True)

        self._combo_rot = QComboBox()
        for deg in (0, 90, 180, 270):
            self._combo_rot.addItem(f"{deg}°", deg)
        self._combo_rot.currentIndexChanged.connect(self._on_dev_param_changed)
        fl.addRow("회전:", self._combo_rot)

        self._chk_flip = QCheckBox("좌우 반전 (에멀젼 방향 교정)")
        self._chk_flip.toggled.connect(self._on_dev_param_changed)
        fl.addRow(self._chk_flip)

        form.addLayout(fl)
        form.addWidget(self._build_noritsu_keypad_box())
        self._spectral_group = self._build_spectral_box()
        form.addWidget(self._spectral_group)
        form.addWidget(self._build_icc_box())

        btn_apply_all = QPushButton("이 보정값을 모든 프레임에 적용")
        btn_apply_all.clicked.connect(self._on_apply_params_all)
        form.addWidget(btn_apply_all)

        btn_save_cur = QPushButton("현재 프레임 즉시 파일 저장")
        btn_save_cur.setObjectName("primaryBtn")
        btn_save_cur.clicked.connect(self._on_save_current_frame)
        form.addWidget(btn_save_cur)

        btn_save_all = QPushButton("스캔된 전체 프레임 일괄 저장")
        btn_save_all.clicked.connect(self._on_save_all_frames)
        form.addWidget(btn_save_all)

        btn_reset = QPushButton("보정값 초기화")
        btn_reset.clicked.connect(self._on_reset_params)
        form.addWidget(btn_reset)

        hist_lbl = QLabel("히스토그램")
        hist_lbl.setStyleSheet("color: #93c5fd; font-weight: bold; margin-top: 4px;")
        form.addWidget(hist_lbl)
        self._histogram = HistogramWidget()
        form.addWidget(self._histogram)
        form.addStretch(1)

        dev_scroll.setWidget(dev_inner)
        box_lay.addWidget(dev_scroll)
        lay.addWidget(dev_box)
        return tab

    def _make_slider(
        self,
        vmin: int,
        vmax: int,
        vdef: int,
        form: QFormLayout,
        title: str,
        debounced: bool = False,
        label_text: Optional[str] = None,
    ) -> tuple[QSlider, QLabel]:
        row = QHBoxLayout()
        sld = QSlider(Qt.Horizontal)
        sld.setRange(vmin, vmax)
        sld.setValue(vdef)
        init_txt = label_text if label_text is not None else (f"{vdef / 100.0:+.2f}" if vmin < 0 else f"{vdef / 100.0:.2f}")
        lbl = QLabel(init_txt)
        lbl.setFixedWidth(44)
        lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        if debounced:
            sld.valueChanged.connect(lambda _: self._on_dev_slider_moved())
        else:
            sld.valueChanged.connect(lambda _: self._on_dev_param_changed())
        row.addWidget(sld, stretch=1)
        row.addWidget(lbl)
        form.addRow(title, row)
        return sld, lbl

    def _build_spectral_box(self) -> QGroupBox:
        """Tab 2: C-41 Spectral LED dye-unmixing engine controls (visible for color_negative only)."""
        box = QGroupBox("현상 엔진 · Spectral (C-41)")
        v = QVBoxLayout(box)
        v.setContentsMargins(6, 6, 6, 6)
        v.setSpacing(5)

        eng_row = QHBoxLayout()
        eng_row.setSpacing(4)
        eng_row.addWidget(QLabel("현상 엔진:"))
        self._combo_develop_engine = QComboBox()
        self._combo_develop_engine.addItem("Classic", "classic")
        self._combo_develop_engine.addItem("Spectral (LED 역산)", "spectral")
        self._combo_develop_engine.setToolTip(
            "Classic: 기존 필름 농도 반전 엔진\n"
            "Spectral (LED 역산): Coolscan 협대역 RGB LED 스펙트럼 염료 분리 엔진 (C-41 전용)"
        )
        self._combo_develop_engine.currentIndexChanged.connect(self._on_develop_engine_changed)
        eng_row.addWidget(self._combo_develop_engine, stretch=1)
        v.addLayout(eng_row)

        look_row = QHBoxLayout()
        look_row.setSpacing(4)
        look_row.addWidget(QLabel("랩 룩:"))
        self._combo_lab_look = QComboBox()
        for key, label in LAB_LOOK_OPTIONS:
            self._combo_lab_look.addItem(label, key)
        self._combo_lab_look.setToolTip(
            "상용 미니랩(Noritsu / Frontier / Kodak) 컬러 룩 프리셋 (컬러 네거티브 Classic/Spectral 공용)"
        )
        self._combo_lab_look.currentIndexChanged.connect(self._on_lab_look_changed)
        look_row.addWidget(self._combo_lab_look, stretch=1)
        v.addLayout(look_row)

        look_str_row = QHBoxLayout()
        look_str_row.setSpacing(4)
        look_str_row.addWidget(QLabel("강도:"))
        self._sld_lab_look_strength = QSlider(Qt.Horizontal)
        self._sld_lab_look_strength.setRange(0, 100)
        self._sld_lab_look_strength.setValue(int(round(DEFAULT_LAB_LOOK_STRENGTH * 100)))
        self._sld_lab_look_strength.valueChanged.connect(self._on_dev_slider_moved)
        self._lbl_lab_look_strength = QLabel(f"{int(round(DEFAULT_LAB_LOOK_STRENGTH * 100))}%")
        self._lbl_lab_look_strength.setFixedWidth(36)
        self._lbl_lab_look_strength.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        look_str_row.addWidget(self._sld_lab_look_strength, stretch=1)
        look_str_row.addWidget(self._lbl_lab_look_strength)
        v.addLayout(look_str_row)

        self._spectral_params_widget = QWidget()
        sv = QVBoxLayout(self._spectral_params_widget)
        sv.setContentsMargins(0, 2, 0, 0)
        sv.setSpacing(4)

        sf = QFormLayout()
        sf.setVerticalSpacing(4)
        sf.setContentsMargins(0, 0, 0, 0)

        self._combo_spectral_preset = QComboBox()
        self._combo_spectral_preset.addItem("Generic C-41", "generic_c41")
        self._combo_spectral_preset.addItem("Portrait Neutral", "portra_neutral")
        self._combo_spectral_preset.addItem("Cool Daylight", "fuji_cool")
        self._combo_spectral_preset.currentIndexChanged.connect(self._on_spectral_preset_changed)
        sf.addRow("스톡 프리셋:", self._combo_spectral_preset)

        self._spin_spectral_unmix = QDoubleSpinBox()
        self._spin_spectral_unmix.setRange(0.0, 1.0)
        self._spin_spectral_unmix.setSingleStep(0.05)
        self._spin_spectral_unmix.setDecimals(2)
        self._spin_spectral_unmix.setValue(1.0)
        self._spin_spectral_unmix.valueChanged.connect(self._on_spectral_param_changed)
        sf.addRow("역산 강도:", self._spin_spectral_unmix)

        self._spin_spectral_preflash = QDoubleSpinBox()
        self._spin_spectral_preflash.setRange(0.0, 0.15)
        self._spin_spectral_preflash.setSingleStep(0.005)
        self._spin_spectral_preflash.setDecimals(3)
        self._spin_spectral_preflash.setValue(0.0)
        self._spin_spectral_preflash.valueChanged.connect(self._on_spectral_param_changed)
        sf.addRow("프리플래시:", self._spin_spectral_preflash)
        sv.addLayout(sf)

        g_lbl = QLabel("프린트 감마 (R / G / B):")
        sv.addWidget(g_lbl)
        g_row = QHBoxLayout()
        g_row.setSpacing(3)
        self._spin_spectral_gamma_r = QDoubleSpinBox()
        self._spin_spectral_gamma_g = QDoubleSpinBox()
        self._spin_spectral_gamma_b = QDoubleSpinBox()
        for sp_w, pfx in (
            (self._spin_spectral_gamma_r, "R "),
            (self._spin_spectral_gamma_g, "G "),
            (self._spin_spectral_gamma_b, "B "),
        ):
            sp_w.setRange(0.50, 2.00)
            sp_w.setSingleStep(0.02)
            sp_w.setDecimals(2)
            sp_w.setValue(1.00)
            sp_w.setPrefix(pfx)
            sp_w.valueChanged.connect(self._on_spectral_param_changed)
            g_row.addWidget(sp_w, stretch=1)
        sv.addLayout(g_row)

        eye_row = QHBoxLayout()
        eye_row.setSpacing(4)
        self._btn_cut_spectral_eyedropper = QPushButton("컷 스포이드")
        self._btn_cut_spectral_eyedropper.setCheckable(True)
        self._btn_cut_spectral_eyedropper.setToolTip(
            "Tab 2 프리뷰에서 필름 베이스(미노출 테두리)를 클릭해 이 컷의 Spectral 베이스 RGB를 샘플링합니다."
        )
        self._btn_cut_spectral_eyedropper.toggled.connect(self._on_cut_eyedropper_toggled)
        self._btn_cut_spectral_base_reset = QPushButton("베이스 초기화")
        self._btn_cut_spectral_base_reset.setToolTip("수동 샘플링한 필름 베이스를 지우고 자동(99.6%) 추정으로 되돌립니다.")
        self._btn_cut_spectral_base_reset.clicked.connect(self._on_spectral_base_reset_clicked)
        eye_row.addWidget(self._btn_cut_spectral_eyedropper, stretch=1)
        eye_row.addWidget(self._btn_cut_spectral_base_reset)
        sv.addLayout(eye_row)

        self._btn_strip_spectral_eyedropper = QPushButton("오버뷰 스포이드 (스트립 베이스)")
        self._btn_strip_spectral_eyedropper.setCheckable(True)
        self._btn_strip_spectral_eyedropper.setToolTip(
            "Tab 1 통스트립 오버뷰에서 컷 박스를 숨기고 필름 베이스를 클릭해 스트립 잠금 베이스 RGB를 샘플링합니다."
        )
        self._btn_strip_spectral_eyedropper.toggled.connect(self._on_strip_eyedropper_toggled)
        sv.addWidget(self._btn_strip_spectral_eyedropper)

        self._lbl_spectral_diag = QLabel("Spectral 진단: 대기 중")
        self._lbl_spectral_diag.setWordWrap(True)
        self._lbl_spectral_diag.setStyleSheet("color: #94a3b8; font-size: 11px;")
        sv.addWidget(self._lbl_spectral_diag)

        v.addWidget(self._spectral_params_widget)
        return box

    def _spectral_ui_fields(self, *, base_override: Optional[tuple[float, float, float]]) -> dict[str, Any]:
        """Collect Spectral RenderParams fields supported by the current RenderParams dataclass."""
        names = {f.name for f in dataclass_fields(RenderParams)}
        if not hasattr(self, "_combo_develop_engine"):
            return {}
        raw = {
            "develop_engine": str(self._combo_develop_engine.currentData() or "classic"),
            "spectral_preset": str(self._combo_spectral_preset.currentData() or "generic_c41"),
            "spectral_unmix_strength": float(self._spin_spectral_unmix.value()),
            "spectral_preflash": float(self._spin_spectral_preflash.value()),
            "spectral_print_gamma_rgb": (
                float(self._spin_spectral_gamma_r.value()),
                float(self._spin_spectral_gamma_g.value()),
                float(self._spin_spectral_gamma_b.value()),
            ),
            "spectral_base_rgb_override": base_override,
        }
        return {k: v for k, v in raw.items() if k in names}

    def _sync_spectral_ui(self) -> None:
        if not hasattr(self, "_spectral_group"):
            return
        is_c41 = self._active_film_type() == "color_negative"
        self._spectral_group.setVisible(is_c41)
        is_spec = is_c41 and str(self._combo_develop_engine.currentData() or "classic") == "spectral"
        self._spectral_params_widget.setVisible(is_spec)
        if hasattr(self, "_combo_lab_look") and hasattr(self, "_sld_lab_look_strength"):
            has_look = is_c41 and str(self._combo_lab_look.currentData() or "none") != "none"
            self._sld_lab_look_strength.setEnabled(has_look)
        locked = self._is_strip_color_locked()
        if hasattr(self, "_btn_cut_spectral_eyedropper"):
            self._btn_cut_spectral_eyedropper.setEnabled(is_spec and not locked)
            if locked:
                self._btn_cut_spectral_eyedropper.setToolTip(
                    "스트립 컬러,노출 잠금 중에는 '오버뷰 스포이드 (스트립 베이스)'를 사용해 주세요."
                )
                if self._btn_cut_spectral_eyedropper.isChecked():
                    with QSignalBlocker(self._btn_cut_spectral_eyedropper):
                        self._btn_cut_spectral_eyedropper.setChecked(False)
                    self._preview_label.set_eyedropper_mode(False)
            else:
                self._btn_cut_spectral_eyedropper.setToolTip(
                    "Tab 2 프리뷰에서 필름 베이스(미노출 테두리)를 클릭해 이 컷의 Spectral 베이스 RGB를 샘플링합니다."
                )
        if hasattr(self, "_btn_strip_spectral_eyedropper"):
            has_strip = self._strip_landscape_raw is not None
            self._btn_strip_spectral_eyedropper.setEnabled(is_spec and has_strip and not self._is_ma21_adapter())

    def _on_develop_engine_changed(self, *_args) -> None:
        self._sync_spectral_ui()
        if self._updating_controls:
            return
        self._on_dev_param_changed()
        if self._is_strip_color_locked() and self._raw_strip_result is not None:
            self._render_strip_overview()

    def _on_lab_look_changed(self, *_args) -> None:
        self._sync_spectral_ui()
        if self._updating_controls:
            return
        self._on_dev_param_changed()
        if self._is_strip_color_locked() and self._raw_strip_result is not None:
            self._render_strip_overview()

    def _on_spectral_param_changed(self, *_args) -> None:
        if self._updating_controls:
            return
        self._on_dev_param_changed()
        if self._is_strip_color_locked() and self._raw_strip_result is not None:
            self._render_strip_overview()

    def _on_spectral_preset_changed(self, *_args) -> None:
        if self._updating_controls:
            return
        key = str(self._combo_spectral_preset.currentData() or "generic_c41")
        preset = resolve_spectral_preset(key)
        self._updating_controls = True
        try:
            self._spin_spectral_unmix.setValue(float(preset.unmix_strength))
            self._spin_spectral_preflash.setValue(float(preset.preflash))
            self._spin_spectral_gamma_r.setValue(float(preset.print_gamma[0]))
            self._spin_spectral_gamma_g.setValue(float(preset.print_gamma[1]))
            self._spin_spectral_gamma_b.setValue(float(preset.print_gamma[2]))
        finally:
            self._updating_controls = False
        self._on_dev_param_changed()
        if self._is_strip_color_locked() and self._raw_strip_result is not None:
            self._render_strip_overview()

    def _on_cut_eyedropper_toggled(self, checked: bool) -> None:
        if checked:
            fidx = self._combo_dev_frame.currentData()
            if fidx is None or fidx not in self._scanned_frames or self._is_strip_color_locked():
                with QSignalBlocker(self._btn_cut_spectral_eyedropper):
                    self._btn_cut_spectral_eyedropper.setChecked(False)
                return
            self._preview_label.set_eyedropper_mode(True)
            self._lbl_progress.setText("컷 스포이드 모드: Tab 2 프리뷰에서 필름 베이스를 클릭하세요 (우클릭/ESC 취소).")
        else:
            self._preview_label.set_eyedropper_mode(False)

    def _on_cut_eyedropper_cancelled(self) -> None:
        if hasattr(self, "_btn_cut_spectral_eyedropper"):
            with QSignalBlocker(self._btn_cut_spectral_eyedropper):
                self._btn_cut_spectral_eyedropper.setChecked(False)
        self._lbl_progress.setText("컷 스포이드 모드가 취소되었습니다.")

    def _on_cut_eyedropper_clicked(self, ix: int, iy: int) -> None:
        if hasattr(self, "_btn_cut_spectral_eyedropper"):
            with QSignalBlocker(self._btn_cut_spectral_eyedropper):
                self._btn_cut_spectral_eyedropper.setChecked(False)
        fidx = self._combo_dev_frame.currentData()
        if fidx is None or fidx not in self._scanned_frames:
            return
        res = self._scanned_frames[fidx]
        raw_rgb, _ = _orient_scan_landscape(res)
        cur_p = self._frame_params.get(fidx, self._default_params)
        raw_h, raw_w = int(raw_rgb.shape[0]), int(raw_rgb.shape[1])
        rx, ry = _map_display_to_raw_xy(ix, iy, raw_h, raw_w, cur_p.rotation_deg, cur_p.flip_horizontal)
        sampled = sample_circular_trimmed_mean(raw_rgb, rx, ry, radius_px=6)
        self._cut_spectral_base_override = sampled
        names = {f.name for f in dataclass_fields(cur_p)}
        if "spectral_base_rgb_override" in names:
            self._frame_params[fidx] = replace(cur_p, spectral_base_rgb_override=sampled)
        self._log(
            f"[Spectral] F{fidx} 컷 베이스 샘플링: ({sampled[0]:.4f}, {sampled[1]:.4f}, {sampled[2]:.4f})"
        )
        self._update_develop_preview()

    def _on_strip_eyedropper_toggled(self, checked: bool) -> None:
        if checked:
            if self._strip_landscape_raw is None:
                with QSignalBlocker(self._btn_strip_spectral_eyedropper):
                    self._btn_strip_spectral_eyedropper.setChecked(False)
                return
            self._tabs.setCurrentIndex(0)
            self._strip_canvas.set_eyedropper_mode(True)
            self._lbl_progress.setText("오버뷰 스포이드 모드: 필름 베이스 영역을 클릭하세요 (우클릭/ESC 취소).")
        else:
            self._strip_canvas.set_eyedropper_mode(False)

    def _on_strip_eyedropper_cancelled(self) -> None:
        if hasattr(self, "_btn_strip_spectral_eyedropper"):
            with QSignalBlocker(self._btn_strip_spectral_eyedropper):
                self._btn_strip_spectral_eyedropper.setChecked(False)
        self._lbl_progress.setText("오버뷰 스포이드 모드가 취소되었습니다.")

    def _on_strip_eyedropper_clicked(self, nx: float, ny: float) -> None:
        if hasattr(self, "_btn_strip_spectral_eyedropper"):
            with QSignalBlocker(self._btn_strip_spectral_eyedropper):
                self._btn_strip_spectral_eyedropper.setChecked(False)
        if self._strip_landscape_raw is None:
            return
        h, w = int(self._strip_landscape_raw.shape[0]), int(self._strip_landscape_raw.shape[1])
        cx = float(nx) * max(0.0, float(w - 1))
        cy = float(ny) * max(0.0, float(h - 1))
        sampled = sample_circular_trimmed_mean(self._strip_landscape_raw, cx, cy, radius_px=6)
        self._strip_locked_spectral_base_rgb = sampled
        if self._strip_locked_exposures is None:
            self._strip_locked_exposures = self._capture_strip_lock_exposures()
        self._log(
            f"[Spectral] 스트립 오버뷰 베이스 샘플링: ({sampled[0]:.4f}, {sampled[1]:.4f}, {sampled[2]:.4f})"
        )
        self._render_strip_overview()
        if self._scanned_frames:
            self._update_develop_preview()

    def _on_spectral_base_reset_clicked(self) -> None:
        if self._is_strip_color_locked():
            self._strip_locked_spectral_base_rgb = None
            self._log("[Spectral] 스트립 잠금 베이스를 자동 추정(99.6%)으로 초기화했습니다.")
            if self._raw_strip_result is not None:
                self._render_strip_overview()
        else:
            self._cut_spectral_base_override = None
            fidx = self._combo_dev_frame.currentData()
            if fidx is not None and fidx in self._frame_params:
                p = self._frame_params[fidx]
                if "spectral_base_rgb_override" in {f.name for f in dataclass_fields(p)}:
                    self._frame_params[fidx] = replace(p, spectral_base_rgb_override=None)
            self._log("[Spectral] 현재 컷 베이스를 자동 추정(99.6%)으로 초기화했습니다.")
        self._update_develop_preview()

    def _update_spectral_diag_label(self, diag: Any) -> None:
        if not hasattr(self, "_lbl_spectral_diag"):
            return
        if diag is None:
            self._lbl_spectral_diag.setText("Spectral 진단: 대기 중")
            self._lbl_spectral_diag.setStyleSheet("color: #94a3b8; font-size: 11px;")
            return
        cond = float(getattr(diag, "condition_number", 0.0))
        base = getattr(diag, "effective_base_rgb", (0.0, 0.0, 0.0))
        warn = bool(getattr(diag, "clipping_warning", False))
        txt = f"κ₂={cond:.2f} · Base=({base[0]:.3f}, {base[1]:.3f}, {base[2]:.3f})"
        if warn:
            txt += " · 클리핑 경고 >0.1%"
            self._lbl_spectral_diag.setStyleSheet("color: #fbbf24; font-weight: bold; font-size: 11px;")
        else:
            self._lbl_spectral_diag.setStyleSheet("color: #86efac; font-size: 11px;")
        self._lbl_spectral_diag.setText(txt)

    def _build_icc_box(self) -> QGroupBox:
        """Tab 2: ICC 색 관리(입력 프로파일/IT8 캘리브레이션/출력 색공간) + 슬라이드 자동 레벨."""
        try:
            from ..it8_calibration import OUTPUT_COLOR_SPACES as _spaces
            space_names = [str(s) for s in _spaces]
        except Exception:
            space_names = ["sRGB", "AdobeRGB", "Display P3"]

        box = QGroupBox("ICC 색 관리")
        v = QVBoxLayout(box)
        v.setContentsMargins(6, 6, 6, 6)
        v.setSpacing(5)

        self._lbl_icc_profile = QLabel("입력 프로파일: 없음")
        self._lbl_icc_profile.setWordWrap(True)
        self._lbl_icc_profile.setStyleSheet("color: #94a3b8;")
        v.addWidget(self._lbl_icc_profile)

        row = QHBoxLayout()
        row.setSpacing(4)
        self._btn_icc_load = QPushButton("ICC 불러오기")
        self._btn_icc_load.setToolTip("스캐너 입력 ICC 프로파일(.icc/.icm)을 불러와 색 변환에 적용합니다.")
        self._btn_icc_load.clicked.connect(self._on_icc_load_clicked)
        self._btn_icc_clear = QPushButton("해제")
        self._btn_icc_clear.setToolTip("적용 중인 ICC 프로파일을 해제합니다.")
        self._btn_icc_clear.clicked.connect(self._on_icc_clear_clicked)
        self._btn_icc_clear.setEnabled(False)
        row.addWidget(self._btn_icc_load, stretch=1)
        row.addWidget(self._btn_icc_clear)
        v.addLayout(row)

        self._btn_it8_dialog = QPushButton("IT8 캘리브레이션...")
        self._btn_it8_dialog.setToolTip(
            "IT8 타깃 스캔(현재 프레임)으로 ICC v2 입력 프로파일을 생성·검증합니다."
        )
        self._btn_it8_dialog.clicked.connect(self._on_it8_dialog_clicked)
        v.addWidget(self._btn_it8_dialog)

        sp_row = QHBoxLayout()
        sp_row.setSpacing(4)
        sp_row.addWidget(QLabel("출력 색공간:"))
        self._combo_icc_space = QComboBox()
        for name in space_names:
            self._combo_icc_space.addItem(name, name)
        self._combo_icc_space.currentIndexChanged.connect(self._on_icc_option_changed)
        sp_row.addWidget(self._combo_icc_space, stretch=1)
        v.addLayout(sp_row)

        self._chk_icc_embed = QCheckBox("ICC 프로파일 파일 임베드")
        self._chk_icc_embed.setChecked(True)
        self._chk_icc_embed.setToolTip("저장하는 TIFF/JPEG에 출력 색공간 ICC 프로파일을 포함합니다.")
        self._chk_icc_embed.toggled.connect(self._on_icc_option_changed)
        v.addWidget(self._chk_icc_embed)

        self._chk_slide_auto_levels = QCheckBox("슬라이드 자동 레벨")
        self._chk_slide_auto_levels.setChecked(False)
        self._chk_slide_auto_levels.setToolTip(self._SLIDE_AUTO_LEVELS_DEFAULT_TOOLTIP)
        self._chk_slide_auto_levels.toggled.connect(self._on_dev_param_changed)
        self._chk_slide_auto_levels.setVisible(
            _is_positive_film(self._default_params.film_type)
        )
        v.addWidget(self._chk_slide_auto_levels)
        return box

    def _set_icc_profile(self, path: Optional[str], refresh: bool = True) -> None:
        """입력 ICC 프로파일 지정/해제 후 UI를 갱신하고 Tab 2를 다시 렌더링합니다."""
        p = str(path) if path else None
        self._icc_profile_path = p
        if hasattr(self, "_lbl_icc_profile"):
            if p:
                self._lbl_icc_profile.setText(f"입력 프로파일: {Path(p).name}")
                self._lbl_icc_profile.setToolTip(p)
                self._lbl_icc_profile.setStyleSheet("color: #86efac;")
            else:
                self._lbl_icc_profile.setText("입력 프로파일: 없음")
                self._lbl_icc_profile.setToolTip("")
                self._lbl_icc_profile.setStyleSheet("color: #94a3b8;")
            self._btn_icc_clear.setEnabled(bool(p))
        self._sync_slide_auto_levels_ui()
        if refresh and hasattr(self, "_combo_dev_frame") and not getattr(self, "_updating_controls", False):
            self._update_develop_preview()

    def _sync_slide_auto_levels_ui(self) -> None:
        chk = getattr(self, "_chk_slide_auto_levels", None)
        if chk is None:
            return
        if self._icc_profile_path:
            chk.setEnabled(False)
            chk.setToolTip(self._SLIDE_AUTO_LEVELS_ICC_TOOLTIP)
        else:
            chk.setEnabled(True)
            chk.setToolTip(self._SLIDE_AUTO_LEVELS_DEFAULT_TOOLTIP)

    def _on_icc_load_clicked(self) -> None:
        start_dir = ""
        if self._icc_profile_path:
            start_dir = str(Path(self._icc_profile_path).parent)
        fn, _ = QFileDialog.getOpenFileName(
            self, "ICC 프로파일 불러오기", start_dir, "ICC 프로파일 (*.icc *.icm);;모든 파일 (*)"
        )
        if not fn:
            return
        try:
            from ..it8_calibration import validate_icc_profile
            ok, msg = validate_icc_profile(fn)
        except Exception as exc:
            QMessageBox.warning(self, "ICC 프로파일", f"프로파일 검증 모듈을 사용할 수 없습니다.\n{exc}")
            return
        if not ok:
            QMessageBox.warning(self, "ICC 프로파일", f"유효하지 않은 ICC 프로파일입니다.\n{msg}")
            return
        self._log(f"ICC 프로파일 적용: {Path(fn).name} ({msg})")
        self._set_icc_profile(fn)

    def _on_icc_clear_clicked(self) -> None:
        self._set_icc_profile(None)

    def _on_icc_option_changed(self, *_args) -> None:
        if getattr(self, "_updating_controls", False):
            return
        if hasattr(self, "_combo_dev_frame"):
            self._update_develop_preview()

    def _on_it8_dialog_clicked(self) -> None:
        try:
            from .it8_dialog import IT8CalibrationDialog
        except Exception as exc:
            QMessageBox.warning(self, "IT8 캘리브레이션", f"IT8 캘리브레이션 모듈을 불러올 수 없습니다.\n{exc}")
            return
        rgb = None
        dpi = 4000
        fidx = self._combo_dev_frame.currentData() if hasattr(self, "_combo_dev_frame") else None
        if fidx is not None and fidx in self._scanned_frames:
            res = self._scanned_frames[fidx]
            try:
                rgb, _ir = _orient_scan_landscape(res)
                dpi = int(res.dpi)
            except Exception:
                rgb = None
        default_dir = ""
        try:
            default_dir = str(self._edit_out_dir.text()).strip()
        except Exception:
            default_dir = ""
        dlg = IT8CalibrationDialog(self, rgb=rgb, default_dir=default_dir, dpi=dpi)
        dlg.iccApplied.connect(self._set_icc_profile)
        dlg.exec_()

    def _build_noritsu_keypad_box(self) -> QGroupBox:
        box = QGroupBox("노리츠 컬러 키패드 (CMY · D)")
        v = QVBoxLayout(box)
        v.setContentsMargins(6, 6, 6, 6)
        v.setSpacing(6)

        readout_row = QHBoxLayout()
        readout_row.setSpacing(4)
        self._noritsu_readouts: dict[str, QLabel] = {}
        for key, title in (("c", "C 0"), ("m", "M 0"), ("y", "Y 0"), ("d", "D 0")):
            lbl = QLabel(title)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setFont(QFont(_MONO_FONT, 10, QFont.Bold))
            lbl.setMinimumHeight(24)
            readout_row.addWidget(lbl, stretch=1)
            self._noritsu_readouts[key] = lbl
        v.addLayout(readout_row)

        grid = QGridLayout()
        grid.setSpacing(4)
        keys = [
            # (row, col, text, bg, hover, fg, axis, delta, tooltip)
            (0, 0, "-C\n7", "#dc2626", "#ef4444", "#ffffff", "c", -1, "Cyan 감소 / Red 증가 (-C · 키 7)"),
            (0, 1, "-M\n8", "#16a34a", "#22c55e", "#ffffff", "m", -1, "Magenta 감소 / Green 증가 (-M · 키 8)"),
            (0, 2, "-Y\n9", "#2563eb", "#3b82f6", "#ffffff", "y", -1, "Yellow 감소 / Blue 증가 (-Y · 키 9)"),
            (1, 0, "+C\n4", "#0891b2", "#06b6d4", "#ffffff", "c", 1, "Cyan 증가 (+C · 키 4)"),
            (1, 1, "+M\n5", "#db2777", "#ec4899", "#ffffff", "m", 1, "Magenta 증가 (+M · 키 5)"),
            (1, 2, "+Y\n6", "#eab308", "#facc15", "#111827", "y", 1, "Yellow 증가 (+Y · 키 6)"),
            (2, 0, "-D\n1", "#475569", "#64748b", "#f8fafc", "d", -1, "농도 감소 / 밝게 (-D · 키 1)"),
            (2, 1, "N\n2", "#262d3b", "#384254", "#e2e8f0", "n", 0, "노리츠 CMY · D 초기화 (N · 키 2)"),
            (2, 2, "+D\n3", "#1e293b", "#334155", "#cbd5e1", "d", 1, "농도 증가 / 어둡게 (+D · 키 3)"),
        ]
        for r, c, label, bg, hover, fg, axis, delta, tip in keys:
            btn = QPushButton(label)
            btn.setFixedHeight(40)
            btn.setToolTip(tip)
            btn.setStyleSheet(
                f"QPushButton {{ background-color: {bg}; color: {fg}; "
                f"border: 1px solid rgba(255,255,255,0.18); border-radius: 5px; "
                f"font-weight: bold; font-size: 11px; padding: 2px; }}"
                f"QPushButton:hover {{ background-color: {hover}; }}"
                f"QPushButton:pressed {{ border: 2px solid #f8fafc; }}"
            )
            if axis == "n":
                btn.clicked.connect(self._reset_noritsu)
            else:
                btn.clicked.connect(lambda _=False, ax=axis, dl=delta: self._on_noritsu_button_clicked(ax, dl))
            grid.addWidget(btn, r, c)
        v.addLayout(grid)

        hint = QLabel("숫자키 1~9 보정 · Shift+클릭/키: 5스텝")
        hint.setAlignment(Qt.AlignCenter)
        hint.setStyleSheet("color: #94a3b8; font-size: 10px;")
        v.addWidget(hint)

        self._refresh_noritsu_readout()
        return box

    def _build_right_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(268)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(6, 0, 6, 0)
        lay.setSpacing(8)

        # Scan Options
        g_scan = QGroupBox("고해상도 스캔 설정")
        f_scan = QFormLayout(g_scan)
        self._combo_film_type_main = QComboBox()
        self._combo_film_type_main.addItem("컬러 네거티브 (C-41)", "color_negative")
        self._combo_film_type_main.addItem("흑백 네거티브 (B&W)", "bw_negative")
        self._combo_film_type_main.addItem("슬라이드 (Positive)", "slide_positive")
        self._combo_film_type_main.currentIndexChanged.connect(
            lambda _: self._on_film_type_changed(self._combo_film_type_main)
        )
        f_scan.addRow("필름 종류:", self._combo_film_type_main)

        self._combo_dpi = QComboBox()
        for dpi in (400, 500, 666, 800, 1000, 1333, 2000, 4000):
            tag = f"{dpi} DPI" + (" (최대 광학)" if dpi == 4000 else "")
            self._combo_dpi.addItem(tag, dpi)
        default_dpi_idx = self._combo_dpi.findData(2000)
        if default_dpi_idx >= 0:
            self._combo_dpi.setCurrentIndex(default_dpi_idx)
        f_scan.addRow("해상도:", self._combo_dpi)

        self._combo_depth = QComboBox()
        self._combo_depth.addItem("고비트 (14/16-bit · 16-bit 출력 권장)", 14)
        self._combo_depth.addItem("8-bit (빠른 저장)", 8)
        f_scan.addRow("색 깊이:", self._combo_depth)

        self._combo_multisampling = QComboBox()
        for ms_val, ms_label in [
            (1, "1x (끔)"),
            (2, "2x"),
            (4, "4x"),
            (8, "8x"),
            (16, "16x"),
        ]:
            self._combo_multisampling.addItem(ms_label, ms_val)
        self._combo_multisampling.currentIndexChanged.connect(self._on_multisampling_changed)
        f_scan.addRow("멀티샘플링:", self._combo_multisampling)

        self._lbl_scan_speed = QLabel("스캔 속도:")
        self._combo_scan_speed = QComboBox()
        self._combo_scan_speed.addItem("고속 (2-Line CCD)", True)
        self._combo_scan_speed.addItem("일반 (1-Line)", False)
        self._combo_scan_speed.setToolTip(
            "LS-5000 ED 4000 DPI 전용: 2-Line CCD 동시 리드아웃으로 스캔 속도를 높입니다. "
            "이상 발생 시 '일반 (1-Line)'으로 전환하세요."
        )
        f_scan.addRow(self._lbl_scan_speed, self._combo_scan_speed)

        self._lbl_ls9000_ccd_mode = QLabel("CCD 모드:")
        self._combo_ls9000_ccd_mode = QComboBox()
        self._combo_ls9000_ccd_mode.addItem("표준 (3-라인)", True)
        self._combo_ls9000_ccd_mode.addItem("Super Fine (1-라인)", False)
        self._combo_ls9000_ccd_mode.setToolTip(
            "LS-9000 ED 전용: '표준 (3-라인)'은 4000/2000/1333/1000/666 DPI에서 3-라인 동시 CCD 스캔과 "
            "폐루프 3-CCD 게인 평탄화를 사용합니다. 최고 균일도나 밴딩 방지 시 'Super Fine (1-라인)'을 선택하세요."
        )
        f_scan.addRow(self._lbl_ls9000_ccd_mode, self._combo_ls9000_ccd_mode)

        self._chk_ir_scan = QCheckBox("IR 적외선 동시 스캔 (컬러 전용)")
        self._chk_ir_scan.setToolTip("일반 은염 흑백(B&W) 필름은 적외선을 차단하므로 흑백 스캔 시에는 체크 해제를 권장합니다.")
        self._chk_ir_scan.setChecked(True)
        f_scan.addRow(self._chk_ir_scan)

        af_row = QHBoxLayout()
        af_row.setContentsMargins(0, 0, 0, 0)
        af_row.setSpacing(6)
        af_row.addWidget(QLabel("오토포커스 (AF):"))
        self._combo_af_mode = QComboBox()
        self._combo_af_mode.addItem("끄기", "off")
        self._combo_af_mode.addItem("홀더당 1회", "once_per_holder")
        self._combo_af_mode.addItem("컷마다", "every_cut")
        self._combo_af_mode.setCurrentIndex(2)
        self._combo_af_mode.setToolTip(
            "오토포커스(AF) 동작 모드:\n"
            "• 끄기: AF를 실행하지 않습니다.\n"
            "• 홀더당 1회: 홀더 장착·프리뷰 후 첫 컷에서만 AF를 1회 실행하고 이후 컷은 초점을 유지해 시간을 절약합니다.\n"
            "• 컷마다: 매 프레임 중앙에 AF를 수행합니다 (권장)."
        )
        self._combo_af_mode.currentIndexChanged.connect(self._on_af_mode_changed)
        af_row.addWidget(self._combo_af_mode, stretch=1)

        self._btn_refocus = QPushButton("재초점")
        self._btn_refocus.setFixedWidth(56)
        self._btn_refocus.setToolTip(
            "'홀더당 1회' AF 초점 캐시를 초기화해 다음 프리뷰/스캔에서 오토포커스(AF)를 다시 수행합니다."
        )
        self._btn_refocus.clicked.connect(lambda _=False: self._on_refocus_clicked())
        af_row.addWidget(self._btn_refocus)
        f_scan.addRow(af_row)

        self._chk_frame_ae = QCheckBox("프레임 자동 AE 사용")
        self._chk_frame_ae.setToolTip(self._FRAME_AE_DEFAULT_TOOLTIP)
        self._chk_frame_ae.setChecked(True)
        self._chk_frame_ae.toggled.connect(self._on_frame_ae_toggled)
        f_scan.addRow(self._chk_frame_ae)

        dual_row = QHBoxLayout()
        dual_row.setContentsMargins(0, 0, 0, 0)
        dual_row.setSpacing(6)
        self._chk_dual_exposure = QCheckBox("듀얼 노출")
        self._chk_dual_exposure.setChecked(False)
        self._chk_dual_exposure.setToolTip(
            "듀얼 노출 (Dual Exposure): 기준 노출(0 EV, IR 포함) + 고노출 2-Pass 스캔을 "
            "서브픽셀 정렬·병합해 암부 노이즈를 줄입니다."
        )
        self._chk_dual_exposure.toggled.connect(self._on_dual_exposure_toggled)
        dual_row.addWidget(self._chk_dual_exposure)

        self._combo_dual_ev = QComboBox()
        self._combo_dual_ev.addItem("+1.5 EV", 1.5)
        self._combo_dual_ev.addItem("+2.0 EV", 2.0)
        self._combo_dual_ev.setToolTip("듀얼 노출 (Dual Exposure) 2차 고노출 패스의 노출 증가량(+EV)을 선택합니다.")
        self._combo_dual_ev.setEnabled(False)
        dual_row.addWidget(self._combo_dual_ev, stretch=1)
        f_scan.addRow(dual_row)
        lay.addWidget(g_scan)

        # Export Options
        g_out = QGroupBox("자동 저장 설정")
        v_out = QVBoxLayout(g_out)
        dir_row = QHBoxLayout()
        self._edit_out_dir = QLineEdit(self._output_dir)
        dir_row.addWidget(self._edit_out_dir, stretch=1)
        btn_browse = QPushButton("폴더...")
        btn_browse.clicked.connect(self._on_browse_dir)
        dir_row.addWidget(btn_browse)
        btn_open_dir = QPushButton("열기")
        btn_open_dir.setToolTip(
            "저장 폴더를 Finder에서 엽니다." if sys.platform == "darwin" else "저장 폴더를 Windows 탐색기로 엽니다."
        )
        btn_open_dir.clicked.connect(self._on_open_output_dir)
        dir_row.addWidget(btn_open_dir)
        v_out.addLayout(dir_row)

        f_out = QFormLayout()
        self._edit_prefix = QLineEdit("film_roll")
        f_out.addRow("파일 접두사:", self._edit_prefix)

        self._spin_start_num = QSpinBox()
        self._spin_start_num.setRange(1, 99999)
        self._spin_start_num.setValue(1)
        self._spin_start_num.setToolTip("F1 저장 시 시작할 파일 번호 (예: 7 -> _F07부터 저장)")
        self._spin_start_num.valueChanged.connect(self._on_start_num_changed)
        f_out.addRow("시작 번호:", self._spin_start_num)

        self._combo_format = QComboBox()
        self._combo_format.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self._combo_format.setMinimumContentsLength(18)
        self._combo_format.addItem("16-bit TIFF + 고화질 JPG", "both")
        self._combo_format.addItem("16-bit TIFF (.tif)", "tif")
        self._combo_format.addItem("고화질 JPEG (.jpg)", "jpg")
        self._combo_format.addItem("16-bit Linear Raw TIFF (NLP/외부 현상용)", "linear_tif")
        self._combo_format.addItem("16-bit Linear Raw TIFF + 확인용 JPG", "linear_both")
        self._combo_format.currentIndexChanged.connect(self._update_jpg_quality_enabled)
        f_out.addRow("저장 포맷:", self._combo_format)

        self._spin_jpg_quality = QSpinBox()
        self._spin_jpg_quality.setRange(1, 100)
        self._spin_jpg_quality.setSingleStep(5)
        self._spin_jpg_quality.setValue(100)
        self._spin_jpg_quality.setSuffix("%")
        self._spin_jpg_quality.setToolTip("JPEG 저장 화질 (1~100%, 기본 100% · 높을수록 압축률이 낮고 원본에 가까움)")
        f_out.addRow("JPG 화질:", self._spin_jpg_quality)
        self._update_jpg_quality_enabled()
        v_out.addLayout(f_out)

        self._chk_auto_save = QCheckBox("스캔 완료 즉시 자동 파일 저장")
        self._chk_auto_save.setChecked(True)
        v_out.addWidget(self._chk_auto_save)

        self._chk_prevent_overwrite = QCheckBox("기존 파일 덮어쓰기 방지 (자동 번호)")
        self._chk_prevent_overwrite.setChecked(True)
        v_out.addWidget(self._chk_prevent_overwrite)

        self._chk_dump_raw_ir = QCheckBox("진단용 Raw RGB+IR 덤프 저장")
        self._chk_dump_raw_ir.setChecked(False)
        self._chk_dump_raw_ir.setToolTip(
            "체크 시 현상 전 16-bit Raw RGB/IR TIFF, 현재 IR 마스크 PNG, 메타데이터 JSON을 "
            "<저장폴더>/raw_ir_dump/에 함께 저장합니다 (오프라인 IR 복원 튜닝용)."
        )
        v_out.addWidget(self._chk_dump_raw_ir)
        lay.addWidget(g_out)

        # Run Buttons & Progress
        g_run = QGroupBox("작업 실행")
        v_run = QVBoxLayout(g_run)
        v_run.setSpacing(5)
        self._btn_preview_single = QPushButton("선택 프레임 빠른 프리뷰 (미저장)")
        self._btn_preview_single.setToolTip(
            "파일을 저장하지 않고 본스캔 좌표계(400 DPI · AF/AE/IR 생략)로 선택 컷의 실제 구도를 빠르게 확인합니다."
        )
        self._btn_preview_single.clicked.connect(self._on_preview_single_clicked)
        v_run.addWidget(self._btn_preview_single)

        self._btn_scan_single = QPushButton("선택한 프레임 1컷 스캔")
        self._btn_scan_single.clicked.connect(self._on_scan_single_clicked)
        v_run.addWidget(self._btn_scan_single)

        self._btn_scan_batch = QPushButton("체크된 전체 프레임 일괄 스캔")
        self._btn_scan_batch.setObjectName("accentBtn")
        self._btn_scan_batch.clicked.connect(self._on_scan_batch_clicked)
        v_run.addWidget(self._btn_scan_batch)

        self._btn_cancel = QPushButton("작업 중단")
        self._btn_cancel.setObjectName("dangerBtn")
        self._btn_cancel.setEnabled(False)
        self._btn_cancel.clicked.connect(self._on_cancel_clicked)
        v_run.addWidget(self._btn_cancel)

        self._chk_auto_eject = QCheckBox("일괄 스캔 완료 후 필름 자동 배출")
        self._chk_auto_eject.setChecked(False)
        v_run.addWidget(self._chk_auto_eject)

        self._chk_sound_alert = QCheckBox("작업 완료 알림음")
        self._chk_sound_alert.setChecked(True)
        v_run.addWidget(self._chk_sound_alert)

        self._progress = QProgressBar()
        self._progress.setValue(0)
        v_run.addWidget(self._progress)

        self._lbl_progress = QLabel("대기 중")
        self._lbl_progress.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self._lbl_progress.setWordWrap(False)
        self._lbl_progress.setStyleSheet("color: #93c5fd;")
        v_run.addWidget(self._lbl_progress)
        lay.addWidget(g_run)

        # Log Console
        g_log = QGroupBox("작업 로그")
        v_log = QVBoxLayout(g_log)
        self._log_box = QPlainTextEdit()
        self._log_box.setReadOnly(True)
        self._log_box.setMinimumHeight(90)
        self._log_box.setFont(QFont(_MONO_FONT, 9))
        v_log.addWidget(self._log_box)
        lay.addWidget(g_log, stretch=1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setMinimumWidth(290)
        scroll.setMinimumHeight(200)
        scroll.setWidget(panel)
        return scroll

    # --- Helpers & Logging ---

    def _active_scanner(self):
        return self.sim_scanner if self._simulation_mode else self.real_scanner

    def _log(self, msg: str) -> None:
        self._log_box.appendPlainText(msg)

    def _set_busy(self, busy: bool) -> None:
        self._is_busy = busy
        for w in (
            self._combo_scanner,
            self._btn_refresh_devs,
            self._btn_connect,
            self._btn_diag,
            self._btn_eject,
            self._btn_scan_strip,
            self._btn_auto_align,
            self._chk_auto_y_cal,
            self._chk_prepend_lead,
            self._chk_lock_strip_color,
            self._chk_safe_slot_preview,
            self._chk_lock_strip_color_dev,
            self._spin_offset,
            self._spin_pitch,
            self._spin_flen,
            self._spin_y_offset,
            self._btn_relayout,
            self._btn_add_cut,
            self._btn_del_cut,
            self._btn_nudge_l,
            self._btn_nudge_r,
            self._btn_all_l,
            self._btn_all_r,
            self._btn_preview_single,
            self._btn_scan_single,
            self._btn_scan_batch,
            self._chk_sim,
            self._chk_dual_exposure,
            self._chk_panorama_mode,
            self._btn_preset_xpan,
            self._strip_canvas,
            self._strip_grade_bar,
            self._frame_list,
            *self._preset_btns,
            *self._ls9000_preset_btns,
            self._roll_bar,
        ):
            w.setEnabled(not busy)
        self._btn_cancel.setEnabled(busy)
        if busy:
            self._combo_multisampling.setEnabled(False)
            self._combo_dual_ev.setEnabled(False)
            self._chk_frame_ae.setEnabled(False)
            if hasattr(self, "_combo_scan_speed"):
                self._combo_scan_speed.setEnabled(False)
            if hasattr(self, "_combo_ls9000_ccd_mode"):
                self._combo_ls9000_ccd_mode.setEnabled(False)
            if hasattr(self, "_combo_af_mode"):
                self._combo_af_mode.setEnabled(False)
            if hasattr(self, "_btn_refocus"):
                self._btn_refocus.setEnabled(False)
            if hasattr(self, "_chk_persist_strip_lock"):
                self._chk_persist_strip_lock.setEnabled(False)
        else:
            self._update_multisampling_ui()
            self._update_frame_ae_ui()
            self._update_af_ui()
            self._sync_persist_strip_lock_ui()
            self._combo_dual_ev.setEnabled(self._chk_dual_exposure.isChecked())
            self._sync_ma21_ui(auto_apply_preset=False)

    def _on_frame_ae_toggled(self, checked: bool) -> None:
        if (
            self._updating_controls
            or self._is_strip_color_locked()
            or not self._chk_frame_ae.isEnabled()
        ):
            return
        self._saved_frame_ae = bool(checked)

    def _update_frame_ae_ui(self) -> None:
        if not hasattr(self, "_chk_frame_ae"):
            return
        locked = self._is_strip_color_locked()
        with QSignalBlocker(self._chk_frame_ae):
            if locked:
                self._chk_frame_ae.setChecked(False)
                self._chk_frame_ae.setEnabled(False)
                self._chk_frame_ae.setToolTip(self._FRAME_AE_LOCKED_TOOLTIP)
            else:
                self._chk_frame_ae.setChecked(bool(self._saved_frame_ae))
                self._chk_frame_ae.setEnabled(not self._is_busy)
                self._chk_frame_ae.setToolTip(self._FRAME_AE_DEFAULT_TOOLTIP)

    def _on_dual_exposure_toggled(self, checked: bool) -> None:
        if hasattr(self, "_combo_dual_ev"):
            self._combo_dual_ev.setEnabled(bool(checked) and not self._is_busy)
        if hasattr(self, "_combo_multisampling"):
            self._update_multisampling_ui()

    def _on_multisampling_changed(self) -> None:
        if (
            self._updating_controls
            or not self._combo_multisampling.isEnabled()
            or (hasattr(self, "_chk_dual_exposure") and self._chk_dual_exposure.isChecked())
        ):
            return
        val = int(self._combo_multisampling.currentData() or 1)
        if val in (1, 2, 4, 8, 16):
            self._saved_multisampling = val

    def _update_multisampling_ui(self) -> None:
        supported = bool(getattr(self._active_scanner(), "supports_multisampling", False))
        dual_on = bool(hasattr(self, "_chk_dual_exposure") and self._chk_dual_exposure.isChecked())
        self._combo_multisampling.blockSignals(True)
        try:
            if dual_on:
                idx_1x = self._combo_multisampling.findData(1)
                if idx_1x >= 0:
                    self._combo_multisampling.setCurrentIndex(idx_1x)
                self._combo_multisampling.setEnabled(False)
                self._combo_multisampling.setToolTip(
                    "듀얼 노출 사용 중에는 멀티샘플링이 비활성화(1x 고정)됩니다."
                )
            elif supported:
                idx = self._combo_multisampling.findData(self._saved_multisampling)
                self._combo_multisampling.setCurrentIndex(idx if idx >= 0 else 0)
                self._combo_multisampling.setEnabled(not self._is_busy)
                self._combo_multisampling.setToolTip(
                    "동일 영역을 여러 번 스캔해 평균화하여 암부 노이즈를 줄입니다 (LS-9000 ED / LS-5000 ED / LS-4000 ED 지원 · 프리뷰는 1x 유지)."
                )
            else:
                idx_1x = self._combo_multisampling.findData(1)
                if idx_1x >= 0:
                    self._combo_multisampling.setCurrentIndex(idx_1x)
                self._combo_multisampling.setEnabled(False)
                self._combo_multisampling.setToolTip(
                    "LS-9000 ED / LS-5000 ED / LS-4000 ED 지원 기능입니다. 현재 장치에서는 1x로 고정됩니다."
                )
        finally:
            self._combo_multisampling.blockSignals(False)
        self._update_scan_speed_ui()

    def _is_ls5000_fast_scan_enabled(self) -> bool:
        if hasattr(self, "_combo_scan_speed"):
            return bool(self._combo_scan_speed.currentData())
        return True

    def _is_ls9000_fast_scan_enabled(self) -> bool:
        if hasattr(self, "_combo_ls9000_ccd_mode"):
            return bool(self._combo_ls9000_ccd_mode.currentData())
        return True

    def _update_scan_speed_ui(self) -> None:
        model_key = self._scanner_model_key(self._active_scanner())
        is_ls5000 = model_key == "LS-5000"
        is_ls9000 = model_key == "LS-9000"
        if hasattr(self, "_combo_scan_speed"):
            if hasattr(self, "_lbl_scan_speed"):
                self._lbl_scan_speed.setVisible(is_ls5000)
            self._combo_scan_speed.setVisible(is_ls5000)
            self._combo_scan_speed.setEnabled(is_ls5000 and not self._is_busy)
        if hasattr(self, "_combo_ls9000_ccd_mode"):
            if hasattr(self, "_lbl_ls9000_ccd_mode"):
                self._lbl_ls9000_ccd_mode.setVisible(is_ls9000)
            self._combo_ls9000_ccd_mode.setVisible(is_ls9000)
            self._combo_ls9000_ccd_mode.setEnabled(is_ls9000 and not self._is_busy)

    def _af_mode(self) -> str:
        if hasattr(self, "_combo_af_mode"):
            mode = str(self._combo_af_mode.currentData() or "every_cut")
            if mode in ("off", "once_per_holder", "every_cut"):
                return mode
        return "every_cut"

    def _reset_holder_af(self, log_msg: bool = False) -> None:
        self._holder_af_done = False
        self._worker_af_requested = False
        self._update_af_ui()
        if log_msg:
            self._log("[오토포커스] 재초점 예약 — 다음 프리뷰/스캔 시 오토포커스(AF)를 다시 수행합니다.")

    def _on_af_mode_changed(self) -> None:
        self._update_af_ui()

    def _on_refocus_clicked(self) -> None:
        self._reset_holder_af(log_msg=True)

    def _update_af_ui(self) -> None:
        if hasattr(self, "_combo_af_mode"):
            self._combo_af_mode.setEnabled(not self._is_busy)
        if hasattr(self, "_btn_refocus"):
            is_once = self._af_mode() == "once_per_holder"
            self._btn_refocus.setEnabled(is_once and not self._is_busy)
            if is_once and self._holder_af_done:
                self._btn_refocus.setToolTip("현재 홀더 초점 유지 중 — 클릭 시 다음 스캔에서 AF를 다시 실행합니다.")
            else:
                self._btn_refocus.setToolTip(
                    "'홀더당 1회' AF 초점 캐시를 초기화해 다음 프리뷰/스캔에서 오토포커스(AF)를 다시 수행합니다."
                )

    def _max_single_pass_mm(self) -> float:
        return float(
            getattr(self._active_scanner(), "max_single_pass_mm", CoolscanScanner.MAX_SINGLE_PASS_MM)
        )

    def _max_panorama_mm(self) -> float:
        return float(
            getattr(self._active_scanner(), "max_panorama_mm", CoolscanScanner.MAX_PANORAMA_MM)
        )

    def _is_panorama_mode_enabled(self) -> bool:
        if self._is_ma21_adapter():
            return False
        return bool(hasattr(self, "_chk_panorama_mode") and self._chk_panorama_mode.isChecked())

    def _active_max_frame_length_mm(self) -> float:
        if self._is_panorama_mode_enabled():
            return round(min(self._max_panorama_mm(), self._strip_len_mm), 2)
        return self._max_single_pass_mm()

    def _sync_panorama_limits(self) -> None:
        single_max = self._max_single_pass_mm()
        pano_max = self._max_panorama_mm()
        pano_on = self._is_panorama_mode_enabled()
        if hasattr(self, "_strip_canvas"):
            self._strip_canvas.set_max_length_mm(single_max)
            self._strip_canvas.set_panorama_mode(pano_on, max_panorama_mm=pano_max)
        if hasattr(self, "_spin_flen"):
            self._spin_flen.blockSignals(True)
            if pano_on:
                self._spin_flen.setRange(14.0, max(105.0, pano_max + 5.0))
                self._spin_flen.setToolTip(
                    f"파노라마 프레임 가로 길이 (단일 패스 {single_max:.2f} mm 초과 시 자동 멀티타일 병합 · 최대 {pano_max:.2f} mm)"
                )
            else:
                single_hi = max(50.0, single_max + 2.0) if single_max > 40.0 else 50.0
                self._spin_flen.setRange(14.0, single_hi)
                self._spin_flen.setToolTip(
                    f"프레임 가로 길이 (단일 패스 최대 {single_max:.2f} mm · 초과 지정은 '파노라마 모드' 체크)"
                )
            self._spin_flen.blockSignals(False)
        if hasattr(self, "_spin_pitch"):
            self._spin_pitch.blockSignals(True)
            if pano_on:
                pitch_hi = max(110.0, pano_max + 10.0)
            else:
                pitch_hi = max(45.0, single_max + 12.0) if single_max > 40.0 else 45.0
            self._spin_pitch.setRange(15.0, pitch_hi)
            self._spin_pitch.blockSignals(False)

    def _start_worker(self, action: str, frames: Optional[list[FrameBox]] = None, cfg: Optional[dict] = None) -> None:
        if self._close_pending:
            return
        if self._worker and self._worker.isRunning():
            QMessageBox.information(self, "작업 중", "현재 스캐너 작업이 진행 중입니다.")
            return
        self._poll_timer.stop()
        if self._poll_worker and self._poll_worker.isRunning():
            self._poll_worker.wait(1500)
        if action != "scan_frames":
            self._last_task_is_batch = False
        else:
            self._current_batch_start_num = int(self._spin_start_num.value())
            self._session_scan_success_count = 0
            self._batch_scanned_indices = []
        if frames is not None:
            frames = [replace(f) for f in frames]
            self._pending_scan_geom = {
                f.index: (float(f.x_mm), float(f.y_mm), float(f.height_mm), float(f.length_mm))
                for f in frames
            }
        else:
            self._pending_scan_geom.clear()
        self._task_start_t = time.monotonic()
        self._set_busy(True)
        self._progress.setValue(0)
        self._worker = ScanWorker(
            self._active_scanner(),
            action,
            frames=frames,
            scan_cfg=cfg,
            usb_lock=self._usb_lock,
            parent=self,
        )
        self._worker.progressChanged.connect(self._on_worker_progress)
        self._worker.diagnosticsReady.connect(self._on_diagnostics_ready)
        self._worker.stripReady.connect(self._on_strip_ready)
        self._worker.yOffsetCalibrated.connect(self._on_y_offset_calibrated)
        self._worker.frameScanned.connect(self._on_frame_scanned)
        self._worker.framePreviewed.connect(self._on_frame_previewed)
        self._worker.finishedTask.connect(self._on_worker_finished)
        self._worker.cancelFailed.connect(self._log)
        self._worker.start()

    # --- Toolbar & Connection Handlers ---

    def _refresh_scanner_list(self, preserve_selection: bool = True, bind: bool = True) -> None:
        prev_data = self._combo_scanner.currentData() if preserve_selection else None
        prev_path = prev_data.device_path if isinstance(prev_data, DeviceSummary) else None

        devices = discover_all_scanners()
        self._combo_scanner.blockSignals(True)
        self._combo_scanner.clear()
        if devices:
            for dev in devices:
                self._combo_scanner.addItem(dev.display_label(), dev)
            if prev_path:
                for i in range(self._combo_scanner.count()):
                    d = self._combo_scanner.itemData(i)
                    if isinstance(d, DeviceSummary) and d.device_path.lower() == prev_path.lower():
                        self._combo_scanner.setCurrentIndex(i)
                        break
        else:
            self._combo_scanner.addItem("연결된 스캐너 없음 (자동 탐색)", None)
        self._combo_scanner.blockSignals(False)

        if bind:
            cur_data = self._combo_scanner.currentData()
            cur_path = cur_data.device_path if isinstance(cur_data, DeviceSummary) else None
            if not preserve_selection or cur_path != prev_path:
                self._bind_selected_scanner()

    def _bind_selected_scanner(self) -> None:
        was_polling = self._poll_timer.isActive()
        self._poll_timer.stop()
        if self._poll_worker and self._poll_worker.isRunning():
            self._poll_worker.wait(1500)

        summary = self._combo_scanner.currentData()
        with self._usb_lock:
            try:
                self.real_scanner.close()
            except Exception:
                pass
            if isinstance(summary, DeviceSummary):
                self.real_scanner = CoolscanScanner(create_transport(summary=summary))
            else:
                self.real_scanner = CoolscanScanner()

        self._last_film_ready = None
        self._pending_auto_preview = False
        self._connected_product = ""
        self._connected_adapter = self._active_scanner().display_adapter_name()
        self._clear_film_session_state()
        self._sync_panorama_limits()
        self._sync_y_offset_ui_for_scanner()
        self._update_multisampling_ui()
        self._sync_ls9000_ui(auto_apply_holder_preset=False)
        self._sync_ma21_ui(auto_apply_preset=False)
        if was_polling and self._enable_film_watch:
            self._poll_timer.start()

    def _on_scanner_selected(self) -> None:
        if self._worker and self._worker.isRunning():
            return
        self._bind_selected_scanner()
        summary = self._combo_scanner.currentData()
        if isinstance(summary, DeviceSummary):
            self._log(f"[스캐너 선택] {summary.display_label()}")
        if not self._simulation_mode:
            self._on_connect_clicked()

    def _set_status_indicator(self, state_text: str, dot_color: str, tooltip: str = "") -> None:
        self._status_badge.setText(f"<span style='color:{dot_color};'>●</span> {state_text}")
        self._status_badge.setToolTip(tooltip)

    def _on_sim_toggled(self, checked: bool) -> None:
        self._simulation_mode = checked
        self._last_film_ready = None
        self._pending_auto_preview = False
        self._connected_product = ""
        self._connected_adapter = self._active_scanner().display_adapter_name()
        self._active_scanner().clear_exposure_cache()
        self._clear_film_session_state()
        self._sync_panorama_limits()
        self._sync_y_offset_ui_for_scanner()
        self._update_multisampling_ui()
        self._sync_ls9000_ui(auto_apply_holder_preset=False)
        self._sync_ma21_ui(auto_apply_preset=False)
        if checked:
            self._set_status_indicator("시뮬레이션", "#22c55e", "시뮬레이션 모드 준비됨 (6컷 C-41 가상 필름)")
            self._log("[모드 전환] 시뮬레이션 스캐너 활성화 (6컷 C-41 가상 필름)")
        else:
            self._set_status_indicator("미연결", "#64748b", "실기기 모드 (스캐너 미연결)")
            self._log("[모드 전환] 실기기 모드 (USB / FireWire)")

    def _on_startup_auto_connect(self) -> None:
        if self._simulation_mode or (self._worker and self._worker.isRunning()):
            return
        self._silent_diag_failure = True
        self._log("시작 시 스캐너 자동 연결 확인 중...")
        self._start_worker("diagnostics")

    def _on_connect_clicked(self) -> None:
        if not self._simulation_mode:
            self._refresh_scanner_list(preserve_selection=True, bind=True)
        self._reset_holder_af()
        self._silent_diag_failure = False
        self._log("스캐너 연결 및 상태 확인 시작...")
        self._start_worker("diagnostics")

    def _active_adapter_label(self) -> str:
        adapter = str(self._connected_adapter or "").strip()
        if adapter:
            return adapter
        return self._active_scanner().display_adapter_name()

    def _update_window_title(self) -> None:
        base = f"Scan Studio for coolscan v{__version__}"
        scanner = self._active_scanner()
        model_key = self._scanner_model_key(scanner)
        if self._simulation_mode:
            self.setWindowTitle(f"{base} (시뮬레이션 · {self._active_adapter_label()})")
            return
        if self._connected_product:
            adapter = self._active_adapter_label()
            self.setWindowTitle(f"{base} ({self._connected_product} · {adapter})")
            return
        if model_key == "LS-9000":
            self.setWindowTitle(f"{base} (LS-9000 ED · {self._active_adapter_label()})")
            return
        self.setWindowTitle(f"{base} (V ED · 5000 ED · 4000 ED · 9000 ED)")

    def _on_diag_clicked(self) -> None:
        self._silent_diag_failure = False
        self._log(f"{self._active_adapter_label()} 정밀 진단 실행...")
        self._start_worker("diagnostics")

    def _on_eject_clicked(self) -> None:
        self._log(f"{self._active_adapter_label()} 필름 배출 요청...")
        self._start_worker("eject")

    def _update_status_badge(self, product: str, adapter_model: str, ready_sense) -> None:
        film_txt = "필름 있음" if ready_sense.is_ok else "필름 없음"
        mode_txt = "시뮬레이션" if self._simulation_mode else "연결됨"
        dot_color = "#22c55e" if ready_sense.is_ok else "#f59e0b"
        detail = ready_sense.summary_ko() if not ready_sense.is_ok else "필름 준비됨"
        self._set_status_indicator(
            f"{mode_txt} · {film_txt}",
            dot_color,
            f"{product} · {adapter_model} ({detail})",
        )

    def _roll_sections_supported(self) -> bool:
        return bool(getattr(self._active_scanner(), "supports_roll_sections", False))

    def _roll_full_preview_enabled(self) -> bool:
        """Whole-roll continuous preview: roll feeder, option checked, first section, firmware not known to refuse."""
        if not self._roll_sections_supported() or not hasattr(self, "_chk_roll_full"):
            return False
        scanner = self._active_scanner()
        return bool(
            self._chk_roll_full.isChecked()
            and self._roll_section_idx == 0
            and not getattr(scanner, "_roll_full_preview_unsupported", False)
        )

    def _on_roll_full_toggled(self, checked: bool) -> None:
        if checked and self._roll_section_idx != 0 and not self._is_busy:
            self._shift_roll_section(-self._roll_section_idx)
        self._sync_roll_ui()

    def _apply_roll_preset(self) -> None:
        """Fill frames at the current start/pitch/length up to the detected film end (SA-30 rolls, max 40 cuts)."""
        pitch = max(10.0, float(self._spin_pitch.value()))
        flen = float(self._spin_flen.value())
        start = float(self._spin_offset.value())
        film_end_mm = min(float(self._strip_len_mm), self._detect_strip_film_end_mm())
        full_h = round(self._strip_height_mm, 2)
        boxes: list[FrameBox] = []
        while len(boxes) < 40:
            y0 = round(start + len(boxes) * pitch, 2)
            if y0 + flen > film_end_mm + 0.5:
                break
            boxes.append(
                FrameBox(index=len(boxes) + 1, y_mm=y0, length_mm=flen, x_mm=0.0, height_mm=full_h, enabled=True)
            )
        if not boxes:
            return
        self._strip_canvas.set_frames(boxes, select_idx=0)
        self._log(f"[롤 컷 자동 배치] {len(boxes)}컷 배치 (시작 {start:.1f} mm, 간격 {pitch:.1f} mm)")

    def _sync_roll_ui(self) -> None:
        """Show the SA-30 roll section stepper only for roll feeders; never affects SA-21/MA-21/LS-9000."""
        if not hasattr(self, "_roll_bar"):
            return
        scanner = self._active_scanner()
        supported = self._roll_sections_supported()
        if not supported:
            self._roll_section_idx = 0
        self._roll_bar.setVisible(supported)
        if not supported:
            return
        n = int(getattr(scanner, "ROLL_SECTION_FRAMES", 6))
        adv = float(getattr(scanner, "roll_section_advance_mm", 228.0))
        max_idx = int(float(getattr(scanner, "max_roll_base_mm", 0.0)) // adv)
        idx = self._roll_section_idx
        full_refused = bool(getattr(scanner, "_roll_full_preview_unsupported", False))
        full_mode = self._chk_roll_full.isChecked() and not full_refused
        if full_mode and idx == 0:
            self._lbl_roll_section.setText("롤 필름 (SA-30): 전체 프리뷰")
        else:
            self._lbl_roll_section.setText(
                f"롤 필름 (SA-30): {idx * n + 1}~{idx * n + n}컷 구간 (+{idx * adv:.0f} mm)"
            )
        for b in (self._btn_roll_prev, self._btn_roll_next, self._btn_roll_first):
            b.setVisible(not full_mode)
        self._btn_roll_prev.setEnabled(idx > 0)
        self._btn_roll_first.setEnabled(idx > 0)
        self._btn_roll_next.setEnabled(idx < max_idx)

    def _shift_roll_section(self, delta: int) -> None:
        if self._is_busy or not self._roll_sections_supported() or delta == 0:
            return
        scanner = self._active_scanner()
        adv = float(scanner.roll_section_advance_mm)
        max_idx = int(float(scanner.max_roll_base_mm) // adv)
        new_idx = min(max_idx, max(0, self._roll_section_idx + int(delta)))
        if new_idx == self._roll_section_idx:
            return
        self._roll_section_idx = new_idx
        scanner.set_roll_base_mm(new_idx * adv)
        # 이전 구간 프리뷰·컷 캐시는 새 구간 좌표와 맞지 않으므로 비우고 곧바로 새 구간을 프리뷰한다
        self._raw_strip_result = None
        self._strip_landscape_raw = None
        self._strip_base_disp_u8 = None
        self._strip_cut_raw_cache.clear()
        self._frame_scanned_geom.clear()
        self._pending_scan_geom.clear()
        self._strip_canvas.set_strip_image(None, length_mm=self._strip_len_mm, height_mm=self._strip_height_mm)
        self._sync_roll_ui()
        n = int(scanner.ROLL_SECTION_FRAMES)
        self._log(
            f"[롤 구간] {new_idx * n + 1}~{new_idx * n + n}컷 구간으로 이동 (+{new_idx * adv:.0f} mm) → 구간 프리뷰 시작"
        )
        self._on_scan_strip_clicked()

    def _clear_film_session_state(self) -> None:
        self._roll_section_idx = 0
        _sc = self._active_scanner()
        if hasattr(_sc, "set_roll_base_mm"):
            _sc.set_roll_base_mm(0.0)
        self._sync_roll_ui()
        keep_roll_lock = bool(self._persist_strip_lock and self._is_strip_color_locked())
        self._reset_holder_af()
        self._raw_strip_result = None
        self._strip_landscape_raw = None
        self._strip_base_disp_u8 = None
        self._strip_overlays_active = False
        if not keep_roll_lock:
            self._strip_locked_cal = None
            self._strip_locked_exposures = None
            self._strip_locked_spectral_base_rgb = None
        if hasattr(self, "_strip_canvas"):
            self._strip_canvas.set_eyedropper_mode(False)
        if hasattr(self, "_preview_label"):
            self._preview_label.set_eyedropper_mode(False)
        self._strip_cut_raw_cache.clear()
        self._frame_scanned_geom.clear()
        self._pending_scan_geom.clear()
        self._strip_len_mm = (
            round(self._max_single_pass_mm(), 2)
            if self._is_ma21_adapter()
            else float(getattr(self._active_scanner(), "strip_length_mm", 232.0))
        )
        self._strip_height_mm = round(
            float(getattr(self._active_scanner(), "strip_height_mm", getattr(self._active_scanner(), "max_x_mm", 25.06))),
            2,
        )
        self._strip_canvas.set_strip_image(
            None,
            length_mm=self._strip_len_mm,
            height_mm=self._strip_height_mm,
        )
        self._strip_canvas.set_frame_annotations({})
        self._scanned_frames.clear()
        self._preview_only_frames.clear()
        self._frame_scan_gen.clear()
        self._frame_start_nums.clear()
        self._session_scan_success_count = 0
        self._preview_gen += 1
        self._preview_worker.clear_pending()
        self._preview_proxies.clear()
        self._ir_proxy_cache.clear()
        self._ir_analysis_cache.clear()
        self._frame_params.clear()
        self._last_dev_pixmap = None
        self._preview_scroll.setWidgetResizable(True)
        self._preview_label.set_source_size(0, 0)
        self._preview_label.setPixmap(QPixmap())
        self._preview_label.setText("Tab 1에서 프레임을 선택하고 '선택 프레임 스캔' 또는 '일괄 스캔'을 실행하세요.")
        self._lbl_dev_meta.setText("스캔된 프레임이 없습니다.")
        self._lbl_dev_cursor.setText("좌표: -")
        self._histogram.set_image(None)
        self._refresh_dev_frame_combo()
        self._refresh_frame_list()

    def _handle_film_state(self, film_ready: bool, media_changed: bool, from_diagnostics: bool) -> None:
        prev_ready = self._last_film_ready
        if prev_ready is True and not film_ready:
            self._active_scanner().clear_exposure_cache()
            self._reset_holder_af()
            self._last_film_ready = False
            self._log(f"[상태 변경] {self._active_adapter_label()} 필름이 배출(제거)되었습니다.")
            return

        is_new_insert = film_ready and (
            (prev_ready is False) or media_changed or (prev_ready is None and self._raw_strip_result is None)
        )
        self._last_film_ready = film_ready

        if not is_new_insert:
            return

        if (prev_ready is False) or media_changed:
            scanner = self._active_scanner()
            scanner.clear_exposure_cache()
            prev_adapter = self._connected_adapter
            if self._scanner_model_key(scanner) == "LS-9000" and getattr(scanner, "_adapter", None) is not None:
                self._connected_adapter = scanner.display_adapter_name()
            self._clear_film_session_state()
            if self._scanner_model_key(scanner) == "LS-9000":
                self._sync_panorama_limits()
                self._sync_ls9000_ui(auto_apply_holder_preset=(self._connected_adapter != prev_adapter))

        if self._chk_auto_preview.isChecked():
            if from_diagnostics:
                self._pending_auto_preview = True
            elif not (self._worker and self._worker.isRunning()):
                is_ls9000 = self._scanner_model_key(self._active_scanner()) == "LS-9000"
                ov_desc = "홀더 전체 자동 프리뷰 시작" if is_ls9000 else "통스트립 자동 프리뷰 시작 (100 DPI)"
                self._log(f"[자동 감지] {self._active_adapter_label()} 필름 인식 → {ov_desc}")
                self._on_scan_strip_clicked()

    def _on_poll_timer_tick(self) -> None:
        if self._close_pending or not self._enable_film_watch:
            return
        if self._worker and self._worker.isRunning():
            return
        if self._poll_worker and self._poll_worker.isRunning():
            return
        self._poll_worker = FilmPollWorker(self._active_scanner(), self._usb_lock, parent=self)
        self._poll_worker.polled.connect(self._on_film_polled)
        self._poll_worker.cancelFailed.connect(self._log)
        self._poll_worker.start()

    def _on_film_polled(
        self, film_ready: bool, media_changed: bool, sense: object, error: object
    ) -> None:
        if self._worker and self._worker.isRunning():
            return
        if error is not None or sense is None:
            if isinstance(error, TransportError) and error.is_disconnected:
                was_disconnected = "미연결" in self._status_badge.text()
                self._last_film_ready = None
                self._connected_product = ""
                self._connected_adapter = ""
                self._active_scanner().clear_exposure_cache()
                self._sync_ma21_ui(auto_apply_preset=False)
                self._set_status_indicator("미연결", "#64748b", f"스캐너 분리됨: {error}")
                if not was_disconnected and not self._close_pending:
                    self._log(f"[스캐너 분리 확인] {error}")
            else:
                if not self._close_pending:
                    self._log(f"[상태 확인 오류] {error or '센스 응답이 없습니다.'}")
                    self._set_status_indicator(
                        "상태 오류",
                        "#f59e0b",
                        f"스캐너 상태 확인 오류 (연결 미확정): {error or '센스 응답이 없습니다.'}",
                    )
            return

        scanner = self._active_scanner()
        product = self._connected_product or scanner.display_model_name()
        adapter = (
            scanner.display_adapter_name()
            if (media_changed and self._scanner_model_key(scanner) == "LS-9000" and getattr(scanner, "_adapter", None) is not None)
            else (self._connected_adapter or scanner.display_adapter_name())
        )
        self._update_status_badge(product, adapter, sense)
        self._handle_film_state(film_ready=film_ready, media_changed=media_changed, from_diagnostics=False)

    def _on_diagnostics_ready(self, snap: DiagnosticSnapshot) -> None:
        self._silent_diag_failure = False
        self._reset_holder_af()
        scanner = self._active_scanner()
        self._connected_product = snap.identity.product or snap.usb.product_code or snap.usb.model_name
        self._connected_adapter = snap.adapter.model or scanner.display_adapter_name()
        self._strip_height_mm = round(
            float(getattr(scanner, "strip_height_mm", getattr(scanner, "max_x_mm", 25.06))),
            2,
        )
        if self._raw_strip_result is None:
            self._strip_len_mm = float(getattr(scanner, "strip_length_mm", 232.0))
            self._strip_canvas.set_strip_image(
                None,
                length_mm=self._strip_len_mm,
                height_mm=self._strip_height_mm,
            )
        self._sync_panorama_limits()
        tur_txt = "필름 준비됨" if snap.ready_sense.is_ok else snap.ready_sense.summary_ko()
        self._update_status_badge(self._connected_product, self._connected_adapter, snap.ready_sense)
        self._sync_y_offset_ui_for_scanner()
        self._update_multisampling_ui()
        self._sync_ls9000_ui(auto_apply_holder_preset=True)
        self._sync_ma21_ui(auto_apply_preset=True)
        self._log(
            f"[진단 결과] 버스={snap.usb.bus_type.upper()} ({snap.usb.device_path}) | "
            f"기기={snap.identity.product} fw={snap.identity.revision} | "
            f"어댑터={snap.adapter.description_ko} | 상태={tur_txt}"
        )
        self._handle_film_state(film_ready=snap.ready_sense.is_ok, media_changed=False, from_diagnostics=True)

    def _sync_ls9000_ui(self, auto_apply_holder_preset: bool = False) -> None:
        """Toggle LS-9000 medium-format/holder preset UI and DPI guard without affecting 35mm scanners."""
        scanner = self._active_scanner()
        is_ls9000 = self._scanner_model_key(scanner) == "LS-9000"
        if hasattr(self, "_ls9000_preset_bar"):
            self._ls9000_preset_bar.setVisible(is_ls9000)
        if hasattr(self, "_chk_safe_slot_preview"):
            self._chk_safe_slot_preview.setVisible(not is_ls9000)
        if hasattr(self, "_btn_scan_strip"):
            self._btn_scan_strip.setText(
                "홀더 전체 프리뷰 스캔 (LS-9000)" if is_ls9000 else "통스트립 프리뷰 스캔 (100 DPI)"
            )
        if hasattr(self, "_btn_diag"):
            self._btn_diag.setText("홀더/장치 진단" if is_ls9000 else "SA-21 진단")
        self._update_scan_speed_ui()
        self._update_window_title()
        if not is_ls9000:
            return

        holder = self._connected_adapter or scanner.display_adapter_name()
        single_max = self._max_single_pass_mm()
        max_w = round(float(getattr(scanner, "strip_height_mm", getattr(scanner, "max_x_mm", 56.92))), 1)
        if hasattr(self, "_lbl_ls9000_holder"):
            self._lbl_ls9000_holder.setText(f"LS-9000 · {holder} ({max_w:.1f}×{single_max:.1f}mm)")

        min_dpi = int(getattr(getattr(scanner, "profile", None), "min_x_dpi", 666) or 666)
        if hasattr(self, "_combo_dpi"):
            cur_dpi = int(self._combo_dpi.currentData() or 2000)
            if cur_dpi < min_dpi:
                idx_min = self._combo_dpi.findData(min_dpi)
                if idx_min >= 0:
                    self._combo_dpi.setCurrentIndex(idx_min)
            self._combo_dpi.setToolTip(
                f"LS-9000 ED 광학 최소 X 해상도는 {min_dpi} DPI입니다 (666~4000 DPI, 16-bit 네이티브)."
            )

        if auto_apply_holder_preset and self._raw_strip_result is None:
            cur_frames = self._strip_canvas.frames
            looks_like_35mm = (not cur_frames) or all(f.height_mm <= 38.0 for f in cur_frames)
            if holder in ("FH-869G", "FH-869S", "FH-869GR") and looks_like_35mm:
                self._apply_ls9000_preset("mf_66")
            elif holder == "FH-835S" and len(cur_frames) <= 6:
                self._apply_ls9000_preset("fh835s_12")
            elif holder == "FH-835M" and (not cur_frames or len(cur_frames) != 5):
                self._apply_ls9000_preset("fh835m_5")

    def _is_ma21_adapter(self) -> bool:
        if str(self._connected_adapter or "").strip().upper() == "MA-21":
            return True
        return bool(getattr(self._active_scanner(), "is_single_slide_adapter", False))

    def _apply_ma21_single_slide_preset(self) -> None:
        """MA-21 단일 슬라이드 마운트 캐비티(37.84×25.06mm) 중앙에 36.0×24.0mm 1컷을 배치합니다."""
        single_max = self._max_single_pass_mm()
        strip_len = round(float(self._strip_len_mm if self._raw_strip_result is not None else single_max), 2)
        strip_h = round(float(self._strip_height_mm), 2)
        flen = round(min(36.0, strip_len), 2)
        fh = round(min(24.0, strip_h), 2)
        y0 = round(max(0.0, (strip_len - flen) * 0.5), 2)
        x0 = round(max(0.0, (strip_h - fh) * 0.5), 2)
        self._strip_canvas.set_max_length_mm(single_max)
        self._strip_canvas.set_panorama_mode(False, max_panorama_mm=single_max)
        self._spin_offset.blockSignals(True)
        self._spin_offset.setValue(y0)
        self._spin_offset.blockSignals(False)
        self._spin_flen.blockSignals(True)
        self._spin_flen.setValue(flen)
        self._spin_flen.blockSignals(False)
        box = FrameBox(index=1, y_mm=y0, length_mm=flen, x_mm=x0, height_mm=fh, enabled=True)
        self._strip_canvas.set_frames([box], select_idx=0)

    def _sync_ma21_ui(self, auto_apply_preset: bool = False) -> None:
        """Toggle MA-21 single-slide mount UI cleanly without altering SA-21/LS-9000 behavior or QSettings."""
        scanner = self._active_scanner()
        is_ls9000 = self._scanner_model_key(scanner) == "LS-9000"
        is_ma21 = (not is_ls9000) and self._is_ma21_adapter()
        self._sync_roll_ui()

        if hasattr(self, "_btn_scan_strip"):
            if is_ma21:
                self._btn_scan_strip.setText("슬라이드 프리뷰 스캔")
            elif not is_ls9000:
                self._btn_scan_strip.setText("통스트립 프리뷰 스캔 (100 DPI)")
        if hasattr(self, "_btn_diag"):
            if is_ma21:
                self._btn_diag.setText("MA-21 진단")
            elif not is_ls9000:
                self._btn_diag.setText("SA-21 진단")
        if hasattr(self, "_btn_eject"):
            self._btn_eject.setVisible(not is_ma21)
            if is_ma21:
                self._btn_eject.setToolTip(
                    "MA-21 슬라이드 마운트는 수동 배출 방식입니다. 마운트를 직접 꺼내 주세요."
                )
            else:
                self._btn_eject.setToolTip("장착된 필름/홀더를 배출합니다.")
        if hasattr(self, "_chk_auto_eject"):
            self._chk_auto_eject.setVisible(not is_ma21)

        strip_only_widgets = [
            getattr(self, name, None)
            for name in (
                "_chk_auto_y_cal",
                "_chk_prepend_lead",
                "_chk_safe_slot_preview",
                "_chk_lock_strip_color",
                "_chk_lock_strip_color_dev",
                "_chk_persist_strip_lock",
                "_chk_panorama_mode",
                "_btn_preset_xpan",
                "_btn_auto_align",
                "_btn_add_cut",
                "_btn_del_cut",
                "_btn_relayout",
                "_spin_pitch",
                "_btn_all_l",
                "_btn_all_r",
            )
        ]
        strip_only_widgets.extend(getattr(self, "_preset_btns", []))
        if not self._is_busy:
            for w in strip_only_widgets:
                if w is not None:
                    w.setEnabled(not is_ma21)

        self._sync_y_offset_ui_for_scanner()
        self._update_frame_ae_ui()
        self._sync_persist_strip_lock_ui()
        self._sync_spectral_ui()
        self._update_window_title()

        if not is_ma21:
            return

        single_max = self._max_single_pass_mm()
        if hasattr(self, "_strip_canvas"):
            self._strip_canvas.set_max_length_mm(single_max)
            self._strip_canvas.set_panorama_mode(False, max_panorama_mm=single_max)
        if self._raw_strip_result is None:
            self._strip_len_mm = round(single_max, 2)
            self._strip_height_mm = round(
                float(getattr(scanner, "strip_height_mm", getattr(scanner, "max_x_mm", 25.06))),
                2,
            )
            if hasattr(self, "_strip_canvas"):
                self._strip_canvas.set_strip_image(
                    None,
                    length_mm=self._strip_len_mm,
                    height_mm=self._strip_height_mm,
                )
            if auto_apply_preset:
                self._apply_ma21_single_slide_preset()

    def _apply_ls9000_preset(self, preset_key: str) -> None:
        """Apply LS-9000 holder-specific frame layout preset (FH-869* medium format, P27, 612/617 pano, FH-835S/M)."""
        self._active_ls9000_preset = preset_key
        max_h = round(float(self._strip_height_mm), 2)
        strip_len = float(self._strip_len_mm)

        if preset_key in ("mf_612", "mf_617"):
            pano_specs = {
                "mf_612": ("612 파노라마", 114.0, 2, "~22mm"),
                "mf_617": ("617 파노라마", 174.5, 3, "~18mm"),
            }
            name, flen, n_tiles, ov_txt = pano_specs[preset_key]
            pano_cap = round(min(self._max_panorama_mm(), strip_len), 2)
            flen = min(flen, pano_cap)
            if hasattr(self, "_chk_panorama_mode") and not self._chk_panorama_mode.isChecked():
                self._chk_panorama_mode.blockSignals(True)
                self._chk_panorama_mode.setChecked(True)
                self._chk_panorama_mode.blockSignals(False)
            self._sync_panorama_limits()

            frame_h = min(56.0, max_h)
            x_off = round(max(0.0, (max_h - frame_h) * 0.5), 2)
            start = round(max(0.0, (strip_len - flen) * 0.5), 2)
            pitch = round(min(float(self._spin_pitch.maximum()), flen + 4.0), 2)

            self._spin_offset.setValue(start)
            self._spin_pitch.setValue(pitch)
            self._spin_flen.setValue(round(flen, 2))
            box = FrameBox(
                index=1,
                y_mm=start,
                length_mm=round(flen, 2),
                x_mm=x_off,
                height_mm=frame_h,
                enabled=True,
            )
            self._strip_canvas.set_frames([box], select_idx=0)
            self._log(
                f"[LS-9000 중형 파노라마] {name} ({frame_h:.1f}×{flen:.1f}mm · "
                f"{n_tiles}타일 자동 분할·병합, 겹침 {ov_txt}, 노출/색보정 고정) 배치 완료"
            )
            return

        if hasattr(self, "_chk_panorama_mode") and self._chk_panorama_mode.isChecked():
            self._chk_panorama_mode.blockSignals(True)
            self._chk_panorama_mode.setChecked(False)
            self._chk_panorama_mode.blockSignals(False)
        self._sync_panorama_limits()

        boxes: list[FrameBox] = []

        if preset_key == "fh835s_12":
            # FH-835S: 35mm strip dual-row (6 cuts x 2 rows = 12 cuts, 25.4 x 37.5 mm)
            flen, pitch = 37.5, 38.0
            row_h = min(25.4, round(max(10.0, (max_h - 4.0) * 0.5), 2))
            row1_x = round(max(0.0, (max_h - 2.0 * row_h) / 3.0), 2)
            row2_x = round(min(max(0.0, max_h - row_h), row1_x + row_h + row1_x), 2)
            start = 2.0
            for rx in (row1_x, row2_x):
                for col in range(6):
                    y0 = round(start + col * pitch, 2)
                    if y0 + flen > strip_len + 0.5:
                        break
                    boxes.append(
                        FrameBox(
                            index=len(boxes) + 1,
                            y_mm=y0,
                            length_mm=flen,
                            x_mm=rx,
                            height_mm=row_h,
                            enabled=True,
                        )
                    )
            self._spin_offset.setValue(start)
            self._spin_pitch.setValue(pitch)
            self._spin_flen.setValue(flen)
            self._strip_canvas.set_frames(boxes, select_idx=0 if boxes else -1)
            self._log(f"[LS-9000 프리셋] FH-835S 35mm 2줄 스트립 {len(boxes)}컷 배치 완료")
            return

        if preset_key == "fh835m_5":
            # FH-835M: 35mm mounted slides (real-hardware verified 5 slots across 255mm, pitch 54.1mm, 36.5 x 24.5 mm)
            flen, pitch = 24.5, 54.1
            slide_h = min(36.5, max_h)
            x_off = round(max(0.0, (max_h - slide_h) * 0.5), 2)
            start = 6.9
            for i in range(5):
                y0 = round(start + i * pitch, 2)
                if y0 + flen > strip_len + 0.5:
                    break
                boxes.append(
                    FrameBox(
                        index=len(boxes) + 1,
                        y_mm=y0,
                        length_mm=flen,
                        x_mm=x_off,
                        height_mm=slide_h,
                        enabled=True,
                    )
                )
            self._spin_offset.setValue(start)
            self._spin_pitch.setValue(pitch)
            self._spin_flen.setValue(flen)
            self._strip_canvas.set_frames(boxes, select_idx=0 if boxes else -1)
            self._log(f"[LS-9000 프리셋] FH-835M 35mm 슬라이드 {len(boxes)}컷 배치 완료")
            return

        mf_specs = {
            "mf_645": ("6×4.5", 4, 43.5, 45.5),
            "mf_66": ("6×6", 3, 58.5, 62.5),
            "mf_67": ("6×7", 2, 71.0, 74.5),
            "mf_68": ("6×8", 2, 78.0, 81.5),
            "mf_69": ("6×9", 2, 83.6, 88.0),
            "mf_p27": ("P27 (56×24)", 7, 24.0, 27.2),
        }
        name, count, flen, pitch = mf_specs.get(preset_key, ("6×6", 3, 58.5, 62.5))
        flen = min(flen, self._max_single_pass_mm())
        frame_h = min(56.9 if preset_key == "mf_p27" else 56.0, max_h)
        x_off = round(max(0.0, (max_h - frame_h) * 0.5), 2)
        total_span = (count - 1) * pitch + flen
        start = round(max(0.0, min(12.0, (strip_len - total_span) * 0.5)), 2)

        self._spin_offset.setValue(start)
        self._spin_pitch.setValue(pitch)
        self._spin_flen.setValue(round(flen, 2))
        for i in range(count):
            y0 = round(start + i * pitch, 2)
            if y0 + flen > strip_len + 0.5:
                break
            boxes.append(
                FrameBox(
                    index=len(boxes) + 1,
                    y_mm=y0,
                    length_mm=round(flen, 2),
                    x_mm=x_off,
                    height_mm=frame_h,
                    enabled=True,
                )
            )
        self._strip_canvas.set_frames(boxes, select_idx=0 if boxes else -1)
        self._log(f"[LS-9000 중형 프리셋] {name} ({flen:.1f}×{frame_h:.1f}mm) {len(boxes)}컷 배치 완료")

    # --- Strip Framing Controls ---

    def _detect_strip_film_end_mm(self) -> float:
        """통스트립 프리뷰에서 실제 필름이 끝나는 위치(mm)를 추정합니다(오른쪽 빈 여백 제외)."""
        strip_len = float(self._strip_len_mm)
        if self._raw_strip_result is None or strip_len <= 20.0:
            return strip_len
        landscape_rgb, _ = _orient_scan_landscape(self._raw_strip_result)
        arr = (
            (landscape_rgb >> 8).astype(np.float32)
            if landscape_rgb.dtype == np.uint16
            else landscape_rgb.astype(np.float32)
        )
        gray = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]) / 255.0
        h, w = gray.shape
        if w < 10 or h < 4:
            return strip_len
        y0, y1 = int(h * 0.15), max(int(h * 0.15) + 1, int(h * 0.85))
        band = gray[y0:y1, :]
        col_mean = band.mean(axis=0)
        col_std = band.std(axis=0)
        empty_col = ((col_mean < 0.03) | (col_mean > 0.97)) & (col_std < 0.02)
        px_per_mm = w / max(1.0, strip_len)
        last_film_px = w - 1
        while last_film_px > 0 and empty_col[last_film_px]:
            last_film_px -= 1
        trailing_empty_mm = (w - 1 - last_film_px) / max(1e-6, px_per_mm)
        if trailing_empty_mm < 5.0 or last_film_px < int(round(20.0 * px_per_mm)):
            return strip_len
        return round(min(strip_len, (last_film_px + 1) / px_per_mm + 1.0), 2)

    def _apply_preset(self, count: int, reset_offset: bool = False) -> None:
        if hasattr(self, "_chk_panorama_mode") and self._chk_panorama_mode.isChecked():
            self._chk_panorama_mode.blockSignals(True)
            self._chk_panorama_mode.setChecked(False)
            self._chk_panorama_mode.blockSignals(False)
        self._sync_panorama_limits()

        if count == 6:
            pitch, flen = 38.0, 37.84
        elif count == 4:
            pitch, flen = 38.0, 37.84
        else:
            pitch, flen = 19.0, 17.5

        default_start = 2.5 if count <= 6 else 2.0
        film_end_mm = self._detect_strip_film_end_mm()
        total_span = (count - 1) * pitch + flen
        max_fit_start = max(0.0, round(film_end_mm - total_span, 2))
        cur_start = float(self._spin_offset.value())
        if reset_offset or cur_start > max_fit_start or cur_start > 15.0:
            start = round(min(default_start, max_fit_start), 2)
            self._spin_offset.setValue(start)
        else:
            start = cur_start

        self._spin_pitch.setValue(pitch)
        self._spin_flen.setValue(flen)
        full_h = round(self._strip_height_mm, 2)
        boxes: list[FrameBox] = []
        for i in range(count):
            y0 = round(start + i * pitch, 2)
            if y0 + flen > self._strip_len_mm:
                break
            boxes.append(FrameBox(index=i + 1, y_mm=y0, length_mm=flen, x_mm=0.0, height_mm=full_h, enabled=True))
        self._strip_canvas.set_frames(boxes, select_idx=0 if boxes else -1)

    def _on_panorama_mode_toggled(self, checked: bool) -> None:
        prev_pitch = float(self._spin_pitch.value())
        self._sync_panorama_limits()
        if not checked:
            single_max = self._max_single_pass_mm()
            if self._spin_flen.value() > single_max:
                self._spin_flen.blockSignals(True)
                self._spin_flen.setValue(single_max)
                self._spin_flen.blockSignals(False)
            if prev_pitch > 45.0:
                self._spin_pitch.blockSignals(True)
                self._spin_pitch.setValue(38.0)
                self._spin_pitch.blockSignals(False)
            changed = False
            for f in self._strip_canvas.frames:
                if f.length_mm > single_max + 1e-6:
                    f.length_mm = single_max
                    changed = True
            if changed:
                self._strip_canvas.update()
                self._refresh_frame_list()
            self._log(f"[파노라마 모드 해제] 일반 35mm 단일 패스 제한({single_max:.2f} mm)이 복원되었습니다.")
        else:
            pano_max = self._max_panorama_mm()
            self._log(
                f"[파노라마 모드 활성] XPan 65mm 및 최대 {pano_max:.2f} mm 멀티타일 무이음새 스캔이 허용됩니다."
            )

    def _apply_xpan_preset(self) -> None:
        if self._strip_len_mm < 65.0:
            QMessageBox.information(
                self,
                "스트립 길이 부족",
                f"현재 스트립 길이({self._strip_len_mm:.1f} mm)가 XPan 65 mm 프레임보다 짧습니다.",
            )
            return
        if hasattr(self, "_chk_panorama_mode") and not self._chk_panorama_mode.isChecked():
            self._chk_panorama_mode.blockSignals(True)
            self._chk_panorama_mode.setChecked(True)
            self._chk_panorama_mode.blockSignals(False)
        self._sync_panorama_limits()

        pitch, flen = 66.5, 65.0
        default_start = 2.5
        film_end_mm = self._detect_strip_film_end_mm()
        total_span = 2 * pitch + flen
        max_fit_start = max(0.0, round(film_end_mm - total_span, 2))
        cur_start = float(self._spin_offset.value())
        if cur_start > max_fit_start + 2.0 or cur_start > 15.0:
            start = round(min(default_start, max_fit_start), 2)
        else:
            start = min(cur_start, max(0.0, self._strip_len_mm - flen))
        if abs(start - cur_start) > 1e-3:
            self._spin_offset.blockSignals(True)
            self._spin_offset.setValue(round(start, 2))
            self._spin_offset.blockSignals(False)
        self._spin_pitch.blockSignals(True)
        self._spin_pitch.setValue(pitch)
        self._spin_pitch.blockSignals(False)
        self._spin_flen.blockSignals(True)
        self._spin_flen.setValue(flen)
        self._spin_flen.blockSignals(False)
        full_h = round(self._strip_height_mm, 2)
        boxes: list[FrameBox] = []
        for i in range(3):
            y0 = round(start + i * pitch, 2)
            if y0 + flen > self._strip_len_mm:
                break
            boxes.append(FrameBox(index=i + 1, y_mm=y0, length_mm=flen, x_mm=0.0, height_mm=full_h, enabled=True))
        self._strip_canvas.set_frames(boxes, select_idx=0 if boxes else -1)
        self._log(f"[XPan 프리셋] 24×65mm 파노라마 {len(boxes)}컷 배치 완료")

    def _on_drag_length_exceeded(self, limit_mm: float) -> None:
        mode_txt = "파노라마" if self._is_panorama_mode_enabled() else "단일 패스"
        msg = f"[길이 제한] {mode_txt} 최대 스캔 길이는 {limit_mm:.2f} mm입니다."
        self._lbl_progress.setText(msg)
        self._log(msg)

    def _on_flen_changed(self, value: float) -> None:
        if self._updating_controls:
            return
        max_mm = self._active_max_frame_length_mm()
        if value > max_mm + 1e-6:
            self._spin_flen.blockSignals(True)
            self._spin_flen.setValue(max_mm)
            self._spin_flen.blockSignals(False)
            self._on_max_frame_length_exceeded(max_mm)

    def _on_max_frame_length_exceeded(self, limit_mm: float) -> None:
        is_ls9000 = self._scanner_model_key(self._active_scanner()) == "LS-9000"
        adapter_lbl = self._active_adapter_label()
        if self._is_panorama_mode_enabled():
            range_desc = f"{adapter_lbl} 홀더 범위 내" if is_ls9000 else "SA-21 6슬롯 범위 내"
            QMessageBox.warning(
                self,
                "파노라마 길이 제한",
                f"파노라마 최대 스캔 길이는 {limit_mm:.2f} mm입니다 ({range_desc}).\n"
                f"{limit_mm:.2f} mm 이하로 지정해 주세요.",
            )
            return
        wide_hint = (
            "612/617 등 중형 파노라마는 상단 '파노라마 모드' 또는 612/617 프리셋을 선택해 주세요."
            if is_ls9000
            else "65mm XPan 등 와이드 필름은 상단 '파노라마 모드' 또는 'XPan (65mm)'를 선택해 주세요."
        )
        QMessageBox.warning(
            self,
            "스캔 길이 제한",
            f"단일 패스 최대 스캔 길이는 {limit_mm:.2f} mm입니다.\n{wide_hint}",
        )

    def _on_relayout_clicked(
        self,
        _checked: bool = False,
        *,
        count_override: Optional[int] = None,
    ) -> None:
        start = self._spin_offset.value()
        pitch = self._spin_pitch.value()
        flen = min(self._spin_flen.value(), self._active_max_frame_length_mm())
        has_override = count_override is not None and not isinstance(count_override, bool)
        count = max(1, int(count_override) if has_override else len(self._strip_canvas.frames))
        full_h = round(self._strip_height_mm, 2)
        boxes: list[FrameBox] = []
        for i in range(count):
            y0 = round(start + i * pitch, 2)
            if y0 + flen > self._strip_len_mm:
                break
            enabled = self._strip_canvas.frames[i].enabled if i < len(self._strip_canvas.frames) else True
            boxes.append(FrameBox(index=i + 1, y_mm=y0, length_mm=flen, x_mm=0.0, height_mm=full_h, enabled=enabled))
        self._strip_canvas.set_frames(boxes, select_idx=0 if boxes else -1)

    def _on_add_frame_clicked(self) -> None:
        frames = list(self._strip_canvas.frames)
        flen = min(self._spin_flen.value(), self._active_max_frame_length_mm())
        max_y = max(0.0, self._strip_len_mm - flen)
        if frames:
            last = frames[-1]
            ny = min(max_y, last.y_mm + self._spin_pitch.value())
        else:
            ny = min(max_y, self._spin_offset.value())
        frames.append(
            FrameBox(
                index=len(frames) + 1,
                y_mm=round(max(0.0, ny), 2),
                length_mm=flen,
                x_mm=0.0,
                height_mm=round(self._strip_height_mm, 2),
                enabled=True,
            )
        )
        self._strip_canvas.set_frames(frames, select_idx=len(frames) - 1)

    def _on_del_frame_clicked(self) -> None:
        idx = self._strip_canvas.selected_idx
        frames = list(self._strip_canvas.frames)
        if not (0 <= idx < len(frames)):
            return
        removed_num = frames[idx].index
        frames.pop(idx)
        next_sel = min(idx, len(frames) - 1)

        def _remap_key(old_num: int) -> Optional[int]:
            if old_num == removed_num:
                return None
            return old_num - 1 if old_num > removed_num else old_num

        self._scanned_frames = {
            nk: v for k, v in self._scanned_frames.items()
            if (nk := _remap_key(k)) is not None
        }
        self._preview_only_frames = {
            nk for k in self._preview_only_frames
            if (nk := _remap_key(k)) is not None
        }
        self._frame_scan_gen = {
            nk: v for k, v in self._frame_scan_gen.items()
            if (nk := _remap_key(k)) is not None
        }
        self._frame_start_nums = {
            nk: v for k, v in self._frame_start_nums.items()
            if (nk := _remap_key(k)) is not None
        }
        self._frame_params = {
            nk: v for k, v in self._frame_params.items()
            if (nk := _remap_key(k)) is not None
        }
        self._preview_proxies = {
            nk: v for k, v in self._preview_proxies.items()
            if (nk := _remap_key(k)) is not None
        }
        self._strip_cut_raw_cache = {
            nk: v for k, v in self._strip_cut_raw_cache.items()
            if (nk := _remap_key(k)) is not None
        }
        self._frame_scanned_geom = {
            nk: v for k, v in self._frame_scanned_geom.items()
            if (nk := _remap_key(k)) is not None
        }
        new_ir_proxy: OrderedDict = OrderedDict()
        for (k_idx, s_gen, ft, sens), val in self._ir_proxy_cache.items():
            nk = _remap_key(k_idx)
            if nk is not None:
                new_ir_proxy[(nk, s_gen, ft, sens)] = val
        self._ir_proxy_cache = new_ir_proxy

        new_ir_ana: OrderedDict = OrderedDict()
        for (k_idx, s_gen, ft), val in self._ir_analysis_cache.items():
            nk = _remap_key(k_idx)
            if nk is not None:
                new_ir_ana[(nk, s_gen, ft)] = val
        self._ir_analysis_cache = new_ir_ana

        self._strip_canvas.set_frames(frames, select_idx=next_sel)
        self._refresh_dev_frame_combo()

    def _nudge_selected(self, delta_mm: float) -> None:
        idx = self._strip_canvas.selected_idx
        frames = list(self._strip_canvas.frames)
        if 0 <= idx < len(frames):
            f = frames[idx]
            f.y_mm = round(min(max(0.0, f.y_mm + delta_mm), self._strip_len_mm - f.length_mm), 2)
            self._strip_canvas.update()
            self._refresh_frame_list()

    def _nudge_all(self, delta_mm: float) -> None:
        frames = list(self._strip_canvas.frames)
        if not frames:
            return
        for f in frames:
            f.y_mm = round(min(max(0.0, f.y_mm + delta_mm), self._strip_len_mm - f.length_mm), 2)
        self._spin_offset.setValue(round(frames[0].y_mm, 2))
        self._strip_canvas.update()
        self._refresh_frame_list()

    def _adjust_strip_zoom(self, factor: Optional[float]) -> None:
        vw = self._strip_scroll.viewport().width()
        target = 1.0 if factor is None else (self._strip_canvas.zoom_level() * factor)
        self._strip_canvas.set_zoom(target, viewport_w=vw)

    def _on_strip_zoom_changed(self, zoom: float) -> None:
        btn = getattr(self, "_btn_strip_zoom_reset", None)
        if btn is not None:
            btn.setText(f"{int(round(zoom * 100))}%")

    def _on_auto_align_frames_clicked(self) -> None:
        if self._raw_strip_result is None:
            QMessageBox.information(self, "프리뷰 필요", "먼저 '통스트립 프리뷰 스캔'을 실행해 주세요.")
            return
        landscape_rgb, _ = _orient_scan_landscape(self._raw_strip_result)
        raw_arr = (
            (landscape_rgb >> 8).astype(np.float32)
            if landscape_rgb.dtype == np.uint16
            else landscape_rgb.astype(np.float32)
        )
        raw_gray = (0.299 * raw_arr[..., 0] + 0.587 * raw_arr[..., 1] + 0.114 * raw_arr[..., 2]) / 255.0
        film_type = str(self._combo_film_type.currentData())

        # 포지티브 현상 영상 기준으로 컷 간 검은 프레임 경계(어둡고 균일한 세로 띠) 검출
        if self._effective_strip_show_positive() and self._strip_base_disp_u8 is not None:
            pos_u8 = self._strip_base_disp_u8
        else:
            base_params = RenderParams(
                film_type=film_type,
                ir_dust_removal=False,
                locked_calibration=self._strip_locked_cal,
            )
            pos_u8 = develop_film_frame(landscape_rgb, base_params, output_16bit=False)
        pos_f = pos_u8.astype(np.float32) / 255.0
        pos_gray = 0.299 * pos_f[..., 0] + 0.587 * pos_f[..., 1] + 0.114 * pos_f[..., 2]

        h, w = pos_gray.shape
        y0, y1 = int(h * 0.12), max(int(h * 0.12) + 1, int(h * 0.88))
        band_raw = raw_gray[y0:y1, :]
        raw_mean = band_raw.mean(axis=0)
        raw_std = band_raw.std(axis=0)
        px_per_mm = w / max(1.0, float(self._strip_len_mm))
        film_end_mm = self._detect_strip_film_end_mm()
        film_end_px = max(0, min(w, int(round(film_end_mm * px_per_mm))))
        if _is_positive_film(film_type):
            # 슬라이드(포지티브) 필름의 컷 간 경계는 raw에서도 Dmax(완전 흑색)이므로
            # 필름 내부의 어두운 띠는 빈 여백으로 제외하지 않고,
            # 광원 직투과(백색) 또는 film_end_mm 이후의 후단 여백만 빈 영역으로 취급한다.
            empty_col = (raw_mean > 0.97) & (raw_std < 0.02)
            if film_end_px < w:
                trailing_dark = (raw_mean < 0.03) & (raw_std < 0.02)
                empty_col[film_end_px:] |= trailing_dark[film_end_px:]
        else:
            empty_col = ((raw_mean < 0.03) | (raw_mean > 0.97)) & (raw_std < 0.02)

        band_pos = pos_gray[y0:y1, :]
        pos_mean = band_pos.mean(axis=0)
        pos_p85 = np.percentile(band_pos, 85, axis=0).astype(np.float32)
        # 위아래 전체가 어두운 컷 간 검은 경계선일수록 gap_score가 1에 가까움
        darkness = 1.0 - np.clip(0.5 * pos_mean + 0.5 * pos_p85, 0.0, 1.0)
        gap_score = np.where(empty_col, 0.0, darkness * darkness).astype(np.float32)

        count = max(1, len(self._strip_canvas.frames))
        flen = float(self._spin_flen.value())
        base_pitch = float(self._spin_pitch.value())
        max_pitch_lim = float(self._spin_pitch.maximum())
        is_ls9000 = self._scanner_model_key(self._active_scanner()) == "LS-9000"
        preserve_mf_format = bool(
            is_ls9000
            and (
                self._active_ls9000_preset in ("mf_645", "mf_66", "mf_67", "mf_68", "mf_69", "mf_p27", "mf_612", "mf_617")
                or base_pitch >= 45.0
            )
        )
        is_single_pano = (count == 1) and (flen > 55.0)
        if preserve_mf_format or is_single_pano:
            pitch_candidates = [round(base_pitch, 2)]
        else:
            pitch_span = 2.5 if base_pitch >= 50.0 else 1.5
            pitch_candidates = [
                round(base_pitch + dp, 2)
                for dp in np.arange(-pitch_span, pitch_span + 0.01, 0.1)
                if 15.0 <= base_pitch + dp <= max_pitch_lim
            ]
            if not pitch_candidates:
                pitch_candidates = [base_pitch]

        best_score = -1e9
        best_start = float(self._spin_offset.value())
        best_pitch = base_pitch
        is_mf_pitch = (base_pitch >= 45.0) or preserve_mf_format
        margin_mm = 2.0 if is_mf_pitch else (2.5 if base_pitch >= 28.0 else 1.5)
        if is_single_pano:
            max_start_search = max(0.0, float(film_end_mm) - flen)
            gap_half_mm = 1.6
            for start in np.arange(0.0, max_start_search + 0.01, 0.2):
                box_y0 = float(start)
                box_y1 = min(box_y0 + flen, float(film_end_mm))
                i0 = max(0, min(w - 1, int(round((box_y0 + margin_mm) * px_per_mm))))
                i1 = max(i0 + 1, min(w, int(round((box_y1 - margin_mm) * px_per_mm))))
                if i1 <= i0:
                    continue
                empty_frac = float(empty_col[i0:i1].mean())
                empty_penalty = empty_frac * 2.0 if empty_frac > 0.15 else 0.0
                interior_val = float(1.0 - gap_score[i0:i1].mean())
                e_w = max(2, int(round(1.5 * px_per_mm)))
                b0 = max(0, min(w - 1, int(round(box_y0 * px_per_mm))))
                b1 = max(b0 + 1, min(w, int(round(box_y1 * px_per_mm))))
                if (b1 - b0) > 2 * e_w:
                    edge_dark = 0.5 * (
                        float(gap_score[b0 : b0 + e_w].mean())
                        + float(gap_score[b1 - e_w : b1].mean())
                    )
                    empty_penalty += 0.45 * edge_dark
                boundary_vals: list[float] = []
                if box_y0 >= 0.4:
                    g0 = max(0, min(w - 1, int(round((box_y0 - gap_half_mm) * px_per_mm))))
                    g1 = max(g0 + 1, min(w, int(round((box_y0 + gap_half_mm * 0.5) * px_per_mm))))
                    if g1 > g0:
                        boundary_vals.append(float(gap_score[g0:g1].mean()))
                if box_y1 <= float(film_end_mm) + 1.5:
                    g0 = max(0, min(w - 1, int(round((box_y1 - gap_half_mm * 0.5) * px_per_mm))))
                    g1 = max(g0 + 1, min(w, int(round((box_y1 + gap_half_mm) * px_per_mm))))
                    if g1 > g0:
                        boundary_vals.append(float(gap_score[g0:g1].mean()))
                if not boundary_vals:
                    continue
                score = 1.6 * float(np.mean(boundary_vals)) + 0.6 * interior_val - empty_penalty
                if score > best_score:
                    best_score = score
                    best_start = box_y0
                    best_pitch = base_pitch
        else:
            min_span = (count - 1) * min(pitch_candidates) + min(flen, min(pitch_candidates))
            start_search_cap = 22.0 if base_pitch >= 40.0 else 15.0
            max_start_search = min(
                min(start_search_cap, base_pitch * 0.5),
                max(4.0, film_end_mm - min_span + 4.0),
                max(0.0, film_end_mm - min(flen, base_pitch)),
            )

            for pitch in pitch_candidates:
                gap_half_mm = (
                    max(0.85, min(2.8, (pitch - flen) * 0.44))
                    if is_mf_pitch
                    else (0.85 if base_pitch >= 28.0 else 0.5)
                )
                box_pad_mm = max(0.0, 0.5 * (pitch - flen))
                for start in np.arange(0.0, max_start_search + 0.01, 0.2):
                    boundary_vals = []
                    interior_vals: list[float] = []
                    empty_penalty = 0.0
                    valid_frames = 0

                    for i in range(count):
                        fy0 = start + i * pitch
                        fy1 = fy0 + pitch
                        if fy0 >= film_end_mm - 5.0:
                            empty_penalty += 1.0
                            break
                        valid_frames += 1
                        # 프레임 내부(경계 제외) 콘텐츠 점수 및 빈 여백 페널티
                        box_y0 = fy0 + box_pad_mm
                        box_y1 = min(fy1 - box_pad_mm, film_end_mm)
                        i0 = max(0, min(w - 1, int(round((box_y0 + margin_mm) * px_per_mm))))
                        i1 = max(i0 + 1, min(w, int(round((box_y1 - margin_mm) * px_per_mm))))
                        if i1 > i0:
                            empty_frac = float(empty_col[i0:i1].mean())
                            if empty_frac > 0.15:
                                empty_penalty += empty_frac * 2.0
                            interior_vals.append(float(1.0 - gap_score[i0:i1].mean()))
                            if is_mf_pitch:
                                # Penalize dark inter-frame border bleeding into either left or right box edge
                                e_w = max(2, int(round(1.5 * px_per_mm)))
                                b0 = max(0, min(w - 1, int(round(box_y0 * px_per_mm))))
                                b1 = max(b0 + 1, min(w, int(round(box_y1 * px_per_mm))))
                                if (b1 - b0) > 2 * e_w:
                                    edge_dark = 0.5 * (
                                        float(gap_score[b0 : b0 + e_w].mean())
                                        + float(gap_score[b1 - e_w : b1].mean())
                                    )
                                    empty_penalty += 0.45 * edge_dark
                        if fy1 > film_end_mm + 2.5:
                            empty_penalty += 0.35 * ((fy1 - film_end_mm) / max(1.0, pitch))

                        # 컷 간 검은 경계선(start + (i+1)*pitch 중심 ±gap_half_mm)
                        if i < count - 1 or fy1 <= film_end_mm + 1.5:
                            b_mm = fy1
                            g0 = max(0, min(w - 1, int(round((b_mm - gap_half_mm) * px_per_mm))))
                            g1 = max(g0 + 1, min(w, int(round((b_mm + gap_half_mm) * px_per_mm))))
                            if g1 > g0:
                                boundary_vals.append(float(gap_score[g0:g1].mean()))

                    # 선두 왼쪽 검은 경계(start >= 0.4mm일 때 소폭 가산)
                    if start >= 0.4:
                        g0 = max(0, min(w - 1, int(round((start - gap_half_mm) * px_per_mm))))
                        g1 = max(g0 + 1, min(w, int(round((start + gap_half_mm) * px_per_mm))))
                        if g1 > g0:
                            boundary_vals.append(float(gap_score[g0:g1].mean()) * 0.8)

                    if valid_frames < max(1, min(count, 2)) or not boundary_vals or not interior_vals:
                        continue
                    score = 1.6 * float(np.mean(boundary_vals)) + 0.6 * float(np.mean(interior_vals)) - empty_penalty
                    if score > best_score:
                        best_score = score
                        best_start = float(start)
                        best_pitch = float(pitch)

        if best_score <= -1e8:
            self._log("[자동 위치 맞춤] 유효한 프레임 경계를 찾지 못했습니다. 피치/길이를 확인해 주세요.")
            return

        eff_flen = float(self._spin_flen.value())
        if not (preserve_mf_format or is_single_pano) and eff_flen > best_pitch - 0.15:
            eff_flen = round(max(14.0, best_pitch - 0.2), 2)
            self._spin_flen.blockSignals(True)
            self._spin_flen.setValue(eff_flen)
            self._spin_flen.blockSignals(False)
        if is_single_pano:
            box_start = best_start
        else:
            # 검출된 best_start는 컷 간 경계선 중심이므로, 프레임 길이(eff_flen)를 피치 구간 중앙에 대칭 배치
            box_start = best_start + max(0.0, 0.5 * (best_pitch - eff_flen))
        box_start = min(box_start, max(0.0, float(self._strip_len_mm) - eff_flen))
        self._spin_offset.setValue(round(box_start, 2))
        if not (preserve_mf_format or is_single_pano):
            self._spin_pitch.setValue(round(best_pitch, 2))
        self._on_relayout_clicked()
        self._log(
            f"[자동 위치 맞춤] 컷 간 경계 검출 완료 — 시작 {box_start:.2f} mm · 피치 {self._spin_pitch.value():.2f} mm · 길이 {self._spin_flen.value():.2f} mm"
        )

    def _build_strip_grade_bar(self) -> QFrame:
        bar = QFrame()
        bar.setStyleSheet(
            "QFrame { background-color: #1c2029; border: 1px solid #2b3240; border-radius: 6px; }"
        )
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(4)

        self._lbl_strip_sel_frame = QLabel("F1")
        self._lbl_strip_sel_frame.setMinimumWidth(34)
        self._lbl_strip_sel_frame.setAlignment(Qt.AlignCenter)
        self._lbl_strip_sel_frame.setFont(QFont(_MONO_FONT, 10, QFont.Bold))
        self._lbl_strip_sel_frame.setStyleSheet(
            "background-color: #ffb703; color: #0b0f14; border: none; "
            "border-radius: 4px; padding: 2px 6px; font-weight: bold;"
        )
        lay.addWidget(self._lbl_strip_sel_frame)

        self._strip_cmy_readouts: dict[str, QLabel] = {}
        for key, title in (("c", "C 0"), ("m", "M 0"), ("y", "Y 0"), ("d", "D 0")):
            lbl = QLabel(title)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setMinimumWidth(38)
            lbl.setFont(QFont(_MONO_FONT, 9, QFont.Bold))
            lay.addWidget(lbl)
            self._strip_cmy_readouts[key] = lbl

        lay.addSpacing(2)
        btn_specs = [
            ("-C", "#dc2626", "#ef4444", "#ffffff", "c", -1, "Cyan 감소 / Red 증가 (-C · 키 7 · Shift: 5스텝)"),
            ("+C", "#0891b2", "#06b6d4", "#ffffff", "c", 1, "Cyan 증가 (+C · 키 4 · Shift: 5스텝)"),
            ("-M", "#16a34a", "#22c55e", "#ffffff", "m", -1, "Magenta 감소 / Green 증가 (-M · 키 8 · Shift: 5스텝)"),
            ("+M", "#db2777", "#ec4899", "#ffffff", "m", 1, "Magenta 증가 (+M · 키 5 · Shift: 5스텝)"),
            ("-Y", "#2563eb", "#3b82f6", "#ffffff", "y", -1, "Yellow 감소 / Blue 증가 (-Y · 키 9 · Shift: 5스텝)"),
            ("+Y", "#eab308", "#facc15", "#111827", "y", 1, "Yellow 증가 (+Y · 키 6 · Shift: 5스텝)"),
            ("-D", "#475569", "#64748b", "#f8fafc", "d", -1, "농도 감소 / 밝게 (-D · 키 1 · Shift: 5스텝)"),
            ("+D", "#1e293b", "#334155", "#cbd5e1", "d", 1, "농도 증가 / 어둡게 (+D · 키 3 · Shift: 5스텝)"),
            ("N", "#262d3b", "#384254", "#e2e8f0", "n", 0, "선택 컷 CMY·D 초기화 (N · 키 2)"),
        ]
        for txt, bg, hover, fg, axis, delta, tip in btn_specs:
            btn = QPushButton(txt)
            btn.setToolTip(tip)
            btn.setStyleSheet(
                f"QPushButton {{ background-color: {bg}; color: {fg}; "
                f"border: 1px solid rgba(255,255,255,0.16); border-radius: 4px; "
                f"font-weight: bold; font-size: 11px; padding: 3px 6px; min-width: 22px; }}"
                f"QPushButton:hover {{ background-color: {hover}; }}"
                f"QPushButton:pressed {{ border: 1px solid #f8fafc; }}"
            )
            if axis == "n":
                btn.clicked.connect(self._reset_strip_frame_cmyd)
            else:
                btn.clicked.connect(lambda _=False, ax=axis, dl=delta: self._on_strip_cmyd_btn_clicked(ax, dl))
            lay.addWidget(btn)

        lay.addSpacing(4)
        for r_txt, r_deg, r_tip in (
            ("⟲ CCW", -90, "선택 컷 반시계 방향 90° 회전 (-90°)"),
            ("⟳ CW", 90, "선택 컷 시계 방향 90° 회전 (+90°)"),
            ("180°", 180, "선택 컷 180° 회전"),
        ):
            rbtn = QPushButton(r_txt)
            rbtn.setToolTip(r_tip)
            rbtn.setStyleSheet("padding: 3px 6px; font-size: 11px; font-weight: bold;")
            rbtn.clicked.connect(lambda _=False, dg=r_deg: self._rotate_strip_frame(dg))
            lay.addWidget(rbtn)

        self._lbl_strip_rot = QLabel("0°")
        self._lbl_strip_rot.setAlignment(Qt.AlignCenter)
        self._lbl_strip_rot.setMinimumWidth(42)
        self._lbl_strip_rot.setFont(QFont(_MONO_FONT, 9, QFont.Bold))
        lay.addWidget(self._lbl_strip_rot)

        self._lbl_strip_slider_badge = QLabel("SLD")
        self._lbl_strip_slider_badge.setAlignment(Qt.AlignCenter)
        self._lbl_strip_slider_badge.setMinimumWidth(36)
        self._lbl_strip_slider_badge.setFont(QFont(_MONO_FONT, 9, QFont.Bold))
        self._lbl_strip_slider_badge.setToolTip("Tab 2 슬라이더 보정 여부")
        lay.addWidget(self._lbl_strip_slider_badge)

        lay.addStretch(1)
        return bar

    @staticmethod
    def _format_cmyd_compact(p: RenderParams, include_zeros: bool = True) -> str:
        parts: list[str] = []
        for label, val in (("C", int(p.cmy_c)), ("M", int(p.cmy_m)), ("Y", int(p.cmy_y)), ("D", int(p.cmy_d))):
            if val != 0:
                parts.append(f"{label}{val:+d}")
            elif include_zeros:
                parts.append(f"{label}0")
        return " ".join(parts)

    @staticmethod
    def _has_slider_adjustments(p: RenderParams) -> bool:
        base = RenderParams(film_type=p.film_type)
        return (
            abs(float(p.exposure_ev) - base.exposure_ev) > 1e-3
            or abs(float(p.contrast) - base.contrast) > 1e-3
            or abs(float(p.temperature) - base.temperature) > 1e-2
            or abs(float(p.tint) - base.tint) > 1e-2
            or abs(float(p.black_clip_pct) - base.black_clip_pct) > 1e-2
            or abs(float(p.white_clip_pct) - base.white_clip_pct) > 1e-2
            or abs(float(p.saturation) - base.saturation) > 1e-3
            or abs(float(p.sharpness) - base.sharpness) > 1e-3
            or (
                str(p.film_type) == "color_negative"
                and str(getattr(p, "lab_look", "none") or "none").strip().lower() != "none"
                and float(getattr(p, "lab_look_strength", DEFAULT_LAB_LOOK_STRENGTH)) > 0.0
            )
            or bool(p.flip_horizontal)
        )

    @staticmethod
    def _slider_summary_tooltip(p: RenderParams) -> str:
        base = RenderParams(film_type=p.film_type)
        items: list[str] = []
        if abs(p.exposure_ev - base.exposure_ev) > 1e-3:
            items.append(f"노출 {p.exposure_ev:+.2f} EV")
        if abs(p.contrast - base.contrast) > 1e-3:
            items.append(f"대비 {p.contrast:.2f}")
        if abs(p.temperature - base.temperature) > 1e-2:
            items.append(f"색온도 {p.temperature:+.1f}")
        if abs(p.tint - base.tint) > 1e-2:
            items.append(f"틴트 {p.tint:+.1f}")
        if abs(p.black_clip_pct - base.black_clip_pct) > 1e-2:
            items.append(f"암부 {p.black_clip_pct:.1f}%")
        if abs(p.white_clip_pct - base.white_clip_pct) > 1e-2:
            items.append(f"명부 {p.white_clip_pct:.1f}%")
        if abs(p.saturation - base.saturation) > 1e-3:
            items.append(f"채도 {p.saturation:.2f}")
        if abs(p.sharpness - base.sharpness) > 1e-3:
            items.append(f"선명도 {p.sharpness:.2f}")
        look_k = str(getattr(p, "lab_look", "none") or "none").strip().lower()
        look_s = float(getattr(p, "lab_look_strength", DEFAULT_LAB_LOOK_STRENGTH))
        if str(p.film_type) == "color_negative" and look_k != "none" and look_s > 0.0:
            items.append(f"랩룩 {look_k.capitalize()} {int(round(look_s * 100))}%")
        if p.flip_horizontal:
            items.append("좌우반전")
        if not items:
            return "슬라이더 보정 없음 (기본값)"
        return "슬라이더 보정 적용됨: " + " · ".join(items)

    def _selected_strip_frame(self) -> Optional[FrameBox]:
        idx = self._strip_canvas.selected_idx
        if 0 <= idx < len(self._strip_canvas.frames):
            return self._strip_canvas.frames[idx]
        return None

    def _ensure_strip_frame_params(self, fidx: int) -> RenderParams:
        if fidx not in self._frame_params:
            self._frame_params[fidx] = replace(self._default_params)
        return self._frame_params[fidx]

    def _sync_strip_annotations(self) -> None:
        ann: dict[int, tuple[int, str, bool]] = {}
        for box in self._strip_canvas.frames:
            p = self._frame_params.get(box.index, self._default_params)
            ann[box.index] = (
                int(p.rotation_deg) % 360,
                self._format_cmyd_compact(p, include_zeros=False),
                self._has_slider_adjustments(p),
            )
        self._strip_canvas.set_frame_annotations(ann)

    def _refresh_strip_grade_bar(self) -> None:
        if not hasattr(self, "_strip_cmy_readouts"):
            return
        box = self._selected_strip_frame()
        if box is None:
            self._lbl_strip_sel_frame.setText("미선택")
            self._lbl_strip_sel_frame.setStyleSheet(
                "background-color: #334155; color: #94a3b8; border: none; "
                "border-radius: 4px; padding: 2px 6px; font-weight: bold;"
            )
            for key, lbl in self._strip_cmy_readouts.items():
                lbl.setText(f"{key.upper()} 0")
                lbl.setStyleSheet(
                    "background-color: #111419; border: 1px solid #2e3645; color: #64748b; "
                    "border-radius: 4px; padding: 2px 3px; font-weight: bold;"
                )
            self._lbl_strip_rot.setText("0°")
            self._lbl_strip_rot.setStyleSheet(
                "background-color: #111419; border: 1px solid #2e3645; color: #64748b; "
                "border-radius: 4px; padding: 2px 4px; font-weight: bold;"
            )
            self._lbl_strip_slider_badge.setText("SLD")
            self._lbl_strip_slider_badge.setToolTip("슬라이더 보정 없음")
            self._lbl_strip_slider_badge.setStyleSheet(
                "background-color: #111419; border: 1px solid #2e3645; color: #475569; "
                "border-radius: 4px; padding: 2px 4px; font-weight: bold;"
            )
            return

        self._lbl_strip_sel_frame.setText(box.label())
        self._lbl_strip_sel_frame.setStyleSheet(
            "background-color: #ffb703; color: #0b0f14; border: none; "
            "border-radius: 4px; padding: 2px 6px; font-weight: bold;"
        )
        p = self._frame_params.get(box.index, self._default_params)
        styles = {
            "c": (int(p.cmy_c), ("#083344", "#06b6d4", "#67e8f9"), ("#450a0a", "#ef4444", "#fca5a5")),
            "m": (int(p.cmy_m), ("#500724", "#ec4899", "#f9a8d4"), ("#052e16", "#22c55e", "#86efac")),
            "y": (int(p.cmy_y), ("#422006", "#eab308", "#fde047"), ("#172554", "#3b82f6", "#93c5fd")),
            "d": (int(p.cmy_d), ("#090b10", "#64748b", "#cbd5e1"), ("#334155", "#cbd5e1", "#f8fafc")),
        }
        for axis, (val, pos_pal, neg_pal) in styles.items():
            lbl = self._strip_cmy_readouts[axis]
            prefix = axis.upper()
            lbl.setText(f"{prefix} {val:+d}" if val != 0 else f"{prefix} 0")
            if val > 0:
                bg, bd, fg = pos_pal
            elif val < 0:
                bg, bd, fg = neg_pal
            else:
                bg, bd, fg = "#111419", "#2e3645", "#94a3b8"
            lbl.setStyleSheet(
                f"background-color: {bg}; border: 1px solid {bd}; color: {fg}; "
                f"border-radius: 4px; padding: 2px 3px; font-weight: bold;"
            )
        rot = int(p.rotation_deg) % 360
        self._lbl_strip_rot.setText(f"{rot}°")
        if rot != 0:
            self._lbl_strip_rot.setStyleSheet(
                "background-color: #0c4a6e; border: 1px solid #38bdf8; color: #e0f2fe; "
                "border-radius: 4px; padding: 2px 4px; font-weight: bold;"
            )
        else:
            self._lbl_strip_rot.setStyleSheet(
                "background-color: #111419; border: 1px solid #2e3645; color: #94a3b8; "
                "border-radius: 4px; padding: 2px 4px; font-weight: bold;"
            )
        has_sld = self._has_slider_adjustments(p)
        self._lbl_strip_slider_badge.setText("SLD●" if has_sld else "SLD")
        self._lbl_strip_slider_badge.setToolTip(self._slider_summary_tooltip(p))
        if has_sld:
            self._lbl_strip_slider_badge.setStyleSheet(
                "background-color: #0284c7; border: 1px solid #38bdf8; color: #f0f9ff; "
                "border-radius: 4px; padding: 2px 5px; font-weight: bold;"
            )
        else:
            self._lbl_strip_slider_badge.setStyleSheet(
                "background-color: #111419; border: 1px solid #2e3645; color: #475569; "
                "border-radius: 4px; padding: 2px 5px; font-weight: bold;"
            )

    def _on_strip_cmyd_btn_clicked(self, axis: str, delta: int) -> None:
        step = 5 if (QApplication.keyboardModifiers() & Qt.ShiftModifier) else 1
        self._adjust_strip_frame_cmyd(axis, delta * step)

    def _adjust_strip_frame_cmyd(self, axis: str, delta: int) -> None:
        box = self._selected_strip_frame()
        if box is None:
            return
        p = self._ensure_strip_frame_params(box.index)
        field = f"cmy_{axis}"
        cur = int(getattr(p, field, 0))
        nxt = max(-50, min(50, cur + int(delta)))
        if nxt == cur:
            return
        updated = replace(p, **{field: nxt})
        self._frame_params[box.index] = updated
        if self._combo_dev_frame.currentData() == box.index:
            self._sync_dev_controls_from_params(updated)
            self._preview_debounce_timer.start()
        self._refresh_frame_list(update_overlays=True)

    def _reset_strip_frame_cmyd(self) -> None:
        box = self._selected_strip_frame()
        if box is None:
            return
        p = self._ensure_strip_frame_params(box.index)
        if p.cmy_c == 0 and p.cmy_m == 0 and p.cmy_y == 0 and p.cmy_d == 0:
            return
        updated = replace(p, cmy_c=0, cmy_m=0, cmy_y=0, cmy_d=0)
        self._frame_params[box.index] = updated
        if self._combo_dev_frame.currentData() == box.index:
            self._sync_dev_controls_from_params(updated)
            self._update_develop_preview()
        self._refresh_frame_list(update_overlays=True)

    def _rotate_strip_frame(self, delta_deg: int) -> None:
        box = self._selected_strip_frame()
        if box is None:
            return
        p = self._ensure_strip_frame_params(box.index)
        new_rot = (int(p.rotation_deg) + int(delta_deg)) % 360
        updated = replace(p, rotation_deg=new_rot)
        self._frame_params[box.index] = updated
        if self._combo_dev_frame.currentData() == box.index:
            self._sync_dev_controls_from_params(updated)
            self._update_develop_preview()
        self._refresh_frame_list(update_overlays=False)

    def _open_frame_in_develop_tab(self, idx: int) -> None:
        if not (0 <= idx < len(self._strip_canvas.frames)):
            return
        fidx = self._strip_canvas.frames[idx].index
        if fidx not in self._scanned_frames:
            return
        pos = self._combo_dev_frame.findData(fidx)
        if pos < 0:
            self._refresh_dev_frame_combo(select_frame_index=fidx)
        elif self._combo_dev_frame.currentIndex() != pos:
            self._combo_dev_frame.setCurrentIndex(pos)
        else:
            self._on_dev_frame_changed()
        self._tabs.setCurrentIndex(1)

    def _on_canvas_frame_selected(self, idx: int) -> None:
        if 0 <= idx < self._frame_list.count():
            self._frame_list.setCurrentRow(idx)
        self._refresh_strip_grade_bar()

    def _on_canvas_frame_double_clicked(self, idx: int) -> None:
        self._open_frame_in_develop_tab(idx)

    def _on_list_item_clicked(self, item: QListWidgetItem) -> None:
        row = self._frame_list.row(item)
        self._strip_canvas.select_frame(row)

    def _on_list_item_double_clicked(self, item: QListWidgetItem) -> None:
        row = self._frame_list.row(item)
        self._open_frame_in_develop_tab(row)

    def _on_list_row_changed(self, row: int) -> None:
        if 0 <= row < len(self._strip_canvas.frames) and row != self._strip_canvas.selected_idx:
            self._strip_canvas.select_frame(row)
        self._refresh_strip_grade_bar()

    def _on_list_item_changed(self, item: QListWidgetItem) -> None:
        row = self._frame_list.row(item)
        if 0 <= row < len(self._strip_canvas.frames):
            self._strip_canvas.frames[row].enabled = item.checkState() == Qt.Checked
            self._strip_canvas.update()

    def _refresh_frame_list(self, *, update_overlays: Optional[bool] = None) -> None:
        self._frame_list.blockSignals(True)
        cur = self._strip_canvas.selected_idx
        self._frame_list.clear()
        single_max = self._max_single_pass_mm()
        has_any_grade = False
        for box in self._strip_canvas.frames:
            if box.index in self._preview_only_frames:
                status = "프리뷰"
            elif box.index in self._scanned_frames:
                status = "스캔됨"
            else:
                status = "미스캔"
            pano_suffix = ""
            if box.length_mm > single_max + 1e-6:
                if self._scanner_model_key(self._active_scanner()) == "LS-9000":
                    n_tiles = estimate_ls9000_panorama_tile_count(
                        box.length_mm,
                        single_max,
                        y_mm=box.y_mm,
                        hw_start_mm=box.y_mm + 6.0,
                    )
                else:
                    n_tiles = estimate_panorama_tile_count(box.length_mm, single_max)
                pano_suffix = f" · 파노라마 {n_tiles}타일"
            p = self._frame_params.get(box.index, self._default_params)
            has_sld = self._has_slider_adjustments(p)
            if p.cmy_c or p.cmy_m or p.cmy_y or p.cmy_d or has_sld:
                has_any_grade = True
            cmyd_txt = self._format_cmyd_compact(p, include_zeros=True)
            sld_tag = " · 슬라이더" if has_sld else ""
            rot_deg = int(p.rotation_deg) % 360
            rot_txt = {0: "0°", 90: "90°(CW)", 180: "180°", 270: "270°(CCW)"}.get(rot_deg, f"{rot_deg}°")
            txt = (
                f"{box.label()}  |  {box.y_mm:.1f}~{box.end_mm():.1f}mm "
                f"({box.length_mm:.1f}x{box.height_mm:.1f}{pano_suffix})  |  "
                f"{cmyd_txt}{sld_tag}  |  회전 {rot_txt}  [{status}]"
            )
            item = QListWidgetItem(txt)
            item.setToolTip(self._slider_summary_tooltip(p))
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if box.enabled else Qt.Unchecked)
            self._frame_list.addItem(item)
        if 0 <= cur < self._frame_list.count():
            self._frame_list.setCurrentRow(cur)
        self._frame_list.blockSignals(False)
        self._refresh_strip_grade_bar()
        show_pos = self._effective_strip_show_positive()
        per_cut_auto_active = (not self._is_strip_color_locked()) and show_pos
        should_apply = (
            bool(update_overlays)
            if update_overlays is not None
            else (((has_any_grade or per_cut_auto_active) and show_pos) or self._strip_overlays_active)
        )
        if should_apply and self._strip_base_disp_u8 is not None:
            self._apply_strip_frame_overlays()
        else:
            self._sync_strip_annotations()

    # --- Strip Overview Render ---

    def _scanner_model_key(self, scanner=None) -> str:
        sc = scanner if scanner is not None else self._active_scanner()
        prof = getattr(sc, "profile", None)
        return str(getattr(prof, "model_key", "") or "LS-50")

    def _sync_y_offset_ui_for_scanner(self) -> None:
        scanner = self._active_scanner()
        model_key = self._scanner_model_key(scanner)
        if self._is_ma21_adapter():
            val = (
                float(scanner.get_y_offset_mm())
                if getattr(scanner, "is_single_slide_adapter", False) and hasattr(scanner, "get_y_offset_mm")
                else 0.0
            )
        else:
            default_val = float(scanner.default_y_offset_mm()) if hasattr(scanner, "default_y_offset_mm") else 0.0
            val = float(self._saved_y_offsets.get(model_key, default_val))
        if hasattr(scanner, "set_y_offset_mm"):
            scanner.set_y_offset_mm(val)
        if hasattr(self, "_spin_y_offset"):
            self._spin_y_offset.blockSignals(True)
            self._spin_y_offset.setValue(val)
            self._spin_y_offset.blockSignals(False)

    def _on_y_offset_changed(self, value: float) -> None:
        if self._updating_controls:
            return
        scanner = self._active_scanner()
        model_key = self._scanner_model_key(scanner)
        val = float(value)
        if not self._is_ma21_adapter():
            self._saved_y_offsets[model_key] = val
        if hasattr(scanner, "set_y_offset_mm"):
            scanner.set_y_offset_mm(val)

    def _on_y_offset_calibrated(self, measured: object, conf: float, used_frame: int) -> None:
        if measured is None:
            self._log(
                f"[자동 Y보정] 매칭 신뢰도가 낮아({conf:.2f}, F{used_frame}) 기존 오프셋 "
                f"{self._spin_y_offset.value():+.2f} mm를 유지합니다."
            )
            return
        val = float(measured)
        scanner = self._active_scanner()
        model_key = self._scanner_model_key(scanner)
        self._saved_y_offsets[model_key] = val
        if hasattr(scanner, "set_y_offset_mm"):
            scanner.set_y_offset_mm(val)
        self._spin_y_offset.blockSignals(True)
        self._spin_y_offset.setValue(val)
        self._spin_y_offset.blockSignals(False)
        self._log(f"[자동 Y보정] {val:+.2f} mm 적용 (신뢰도 {conf:.2f}, F{used_frame} 기준)")
        roll_scale = getattr(scanner, "_roll_y_scale", None)
        if roll_scale is not None and self._roll_sections_supported():
            self._log(f"[롤 이송 배율] SA-30 모드 2점 프로브 실측 배율 {float(roll_scale):.4f} 적용")

    def _on_scan_strip_clicked(self) -> None:
        self._reset_holder_af()
        is_ma21 = self._is_ma21_adapter()
        if is_ma21:
            auto_cal = False
            prepend_lead = False
            safe_slot = False
            self._log("MA-21 슬라이드 프리뷰 스캔 시작...")
            full_strip_len = float(self._max_single_pass_mm())
        else:
            auto_cal = self._chk_auto_y_cal.isChecked() if hasattr(self, "_chk_auto_y_cal") else True
            prepend_lead = self._chk_prepend_lead.isChecked() if hasattr(self, "_chk_prepend_lead") else False
            safe_slot = self._chk_safe_slot_preview.isChecked() if hasattr(self, "_chk_safe_slot_preview") else False
            if float(getattr(self._active_scanner(), "roll_base_mm", 0.0) or 0.0) > 0.0:
                # SA-30 롤 2구간 이후(전체 프리뷰 해제·미지원 시): 1구간 Y보정·이송 배율을 쓰는 슬롯 분할 프리뷰
                auto_cal = False
                prepend_lead = False
                safe_slot = True
            mode_suffix = " (슬롯 분할 모드)" if safe_slot else ""
            if auto_cal and prepend_lead:
                self._log(f"통스트립 전체 프리뷰 + 선단 보강 + 자동 Y보정 시작 (100 DPI){mode_suffix}...")
            elif auto_cal:
                self._log(f"통스트립 전체 프리뷰 + 자동 Y보정 프로브 시작 (100 DPI){mode_suffix}...")
            elif prepend_lead:
                self._log(f"통스트립 전체 프리뷰 + 선단 보강 스캔 시작 (100 DPI){mode_suffix}...")
            else:
                self._log(f"통스트립 전체 프리뷰 스캔 시작 (100 DPI){mode_suffix}...")
            full_strip_len = float(
                getattr(self._active_scanner(), "strip_length_mm", 232.0)
            )
        self._start_worker(
            "strip_overview",
            cfg={
                "overview_dpi": 100,
                "strip_length_mm": full_strip_len,
                "strip_height_mm": self._strip_height_mm,
                "auto_y_calibrate": auto_cal,
                "prepend_lead": prepend_lead,
                "use_frame_ae": bool(self._chk_frame_ae.isChecked()) if hasattr(self, "_chk_frame_ae") else True,
                "film_type": self._active_film_type(),
                "use_continuous": not safe_slot,
                "roll_full_preview": (not is_ma21) and self._roll_full_preview_enabled(),
            },
        )

    @staticmethod
    def _trim_strip_trailing_empty(res: ScanResult, pad_mm: float = 1.5) -> tuple[ScanResult, float]:
        """통스트립 프리뷰 오른쪽 끝의 긴 빈 여백(필름 없음 구간)을 잘라내어 표시 영역을 최적화합니다."""
        rgb = res.rgb
        if rgb is None or rgb.ndim < 2 or rgb.shape[0] < 20 or float(res.h_mm) <= 30.0:
            return res, 0.0
        n_y, n_x = rgb.shape[0], rgb.shape[1]
        arr = (rgb >> 8).astype(np.float32) if rgb.dtype == np.uint16 else rgb.astype(np.float32)
        gray = (
            (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]) / 255.0
            if arr.ndim == 3
            else arr / 255.0
        )
        x0, x1 = int(n_x * 0.15), max(int(n_x * 0.15) + 1, int(n_x * 0.85))
        band = gray[:, x0:x1]
        row_mean = band.mean(axis=1)
        row_std = band.std(axis=1)
        empty_row = ((row_mean < 0.03) | (row_mean > 0.97)) & (row_std < 0.02)

        px_per_mm = n_y / max(1.0, float(res.h_mm))
        last_film_row = n_y - 1
        while last_film_row > 0 and empty_row[last_film_row]:
            last_film_row -= 1
        trailing_empty_mm = (n_y - 1 - last_film_row) / max(1e-6, px_per_mm)
        if trailing_empty_mm < 3.0 or last_film_row < int(round(30.0 * px_per_mm)):
            return res, 0.0
        keep_rows = min(n_y, last_film_row + 1 + int(round(pad_mm * px_per_mm)))
        if keep_rows >= n_y - 2:
            return res, 0.0
        new_h_mm = float(res.h_mm) * (keep_rows / float(n_y))
        trimmed_mm = float(res.h_mm) - new_h_mm
        new_rgb = np.ascontiguousarray(rgb[:keep_rows])
        new_ir = np.ascontiguousarray(res.ir[:keep_rows]) if res.ir is not None else None
        return (
            replace(
                res,
                rgb=new_rgb,
                ir=new_ir,
                height_px=int(keep_rows),
                h_mm=round(new_h_mm, 3),
            ),
            trimmed_mm,
        )

    def _on_strip_ready(self, res: ScanResult) -> None:
        self._reset_holder_af()
        is_ma21 = self._is_ma21_adapter()
        if (not is_ma21) and getattr(res, "film_ejected_after_overview", False):
            self._last_film_ready = False
            self._active_scanner().clear_exposure_cache()
            self._set_status_indicator(
                "필름 배출됨",
                "#f59e0b",
                "프리뷰 복귀 중 SA-21 자체 배출 감지 — 필름 재삽입 필요",
            )
            self._log(
                "[주의] 통스트립 프리뷰 원점 복귀 중 스캐너(SA-21)가 필름을 자체 배출했습니다. "
                "썸네일은 수신되었으나 본 스캔 전 필름을 다시 삽입해 주세요. "
                "반복 시 '슬롯 프리뷰' 체크 또는 '필름 삽입 시 자동 프리뷰' 해제를 시도해 주세요."
            )
        is_ls9000 = self._scanner_model_key(self._active_scanner()) == "LS-9000"
        if is_ls9000:
            scanner = self._active_scanner()
            if getattr(scanner, "_adapter", None) is not None:
                self._connected_adapter = scanner.display_adapter_name()
            self._sync_panorama_limits()
            self._sync_ls9000_ui(auto_apply_holder_preset=False)
        if is_ma21 or is_ls9000:
            # MA-21 single slide and LS-9000 fixed SL-1 holders (FH-869*, FH-835M/S) already have exact
            # holder-bounded lengths; skipping aggressive 3mm/1.5mm trailing trim preserves empty slide slots
            # and prevents slicing into dark slide borders or P27 F7 right edge.
            trimmed_mm = 0.0
        else:
            res, trimmed_mm = self._trim_strip_trailing_empty(res, pad_mm=1.5)
        self._raw_strip_result = res
        self._strip_landscape_raw = None
        self._strip_base_disp_u8 = None
        if trimmed_mm > 0.5:
            self._log(f"[스트립 정리] 오른쪽 빈 여백 {trimmed_mm:.1f} mm 자동 정리 (표시 길이 {res.h_mm:.1f} mm)")
        lead_mm = float(getattr(res, "lead_prepended_mm", 0.0) or 0.0)
        if lead_mm > 0.0:
            self._log(f"[선단 보강] 프리뷰 앞쪽 +{lead_mm:.1f} mm 자동 병합 완료")
        self._strip_len_mm = max(30.0, float(res.h_mm))
        if self._roll_sections_supported():
            self._sync_roll_ui()
            if getattr(self._active_scanner(), "_roll_full_preview_unsupported", False) and self._chk_roll_full.isChecked():
                self._log(
                    "[롤 프리뷰] 스캐너가 롤 전체 길이 연속 프리뷰를 거부해 표준 길이(~303 mm)로 프리뷰했습니다. "
                    "나머지는 '다음 6컷 ▶' 구간 이동으로 확인해 주세요."
                )
        self._strip_height_mm = round(
            float(
                getattr(
                    self._active_scanner(),
                    "strip_height_mm",
                    getattr(self._active_scanner(), "max_x_mm", 25.06),
                )
            ),
            2,
        )
        max_len_mm = self._active_max_frame_length_mm()
        if is_ma21:
            cur_frames = self._strip_canvas.frames
            valid_single = (
                len(cur_frames) == 1
                and cur_frames[0].y_mm >= 0.0
                and cur_frames[0].y_mm + cur_frames[0].length_mm <= self._strip_len_mm + 0.05
                and cur_frames[0].x_mm >= 0.0
                and cur_frames[0].x_mm + cur_frames[0].height_mm <= self._strip_height_mm + 0.05
                and cur_frames[0].length_mm >= 12.0
                and cur_frames[0].height_mm >= 10.0
            )
            if not valid_single:
                self._apply_ma21_single_slide_preset()
            self._render_strip_overview()
            return
        clamped: list[FrameBox] = []
        changed = False
        for f in self._strip_canvas.frames:
            if f.y_mm >= self._strip_len_mm - 12.0:
                changed = True
                continue
            new_len = min(f.length_mm, max_len_mm, round(self._strip_len_mm - f.y_mm, 2))
            new_x = round(min(max(0.0, f.x_mm), max(0.0, self._strip_height_mm - 10.0)), 2)
            new_h = round(min(max(10.0, f.height_mm), self._strip_height_mm - new_x), 2)
            if (
                abs(new_len - f.length_mm) > 1e-3
                or abs(new_x - f.x_mm) > 1e-3
                or abs(new_h - f.height_mm) > 1e-3
            ):
                changed = True
            if new_len >= 12.0:
                clamped.append(
                    FrameBox(
                        index=len(clamped) + 1,
                        y_mm=f.y_mm,
                        length_mm=new_len,
                        x_mm=new_x,
                        height_mm=new_h,
                        enabled=f.enabled,
                    )
                )
            else:
                changed = True
        if changed:
            sel = min(self._strip_canvas.selected_idx, len(clamped) - 1) if clamped else -1
            self._strip_canvas.set_frames(clamped, select_idx=sel)
        if (
            self._active_ls9000_preset == "mf_p27"
            and self._scanner_model_key(self._active_scanner()) == "LS-9000"
            and (changed or len(self._strip_canvas.frames) != 7)
        ):
            self._apply_ls9000_preset("mf_p27")
        self._render_strip_overview()
        if self._roll_sections_supported() and self._strip_len_mm > 400.0:
            # 롤 전체 프리뷰: 한 화면에 약 300mm가 보이도록 자동 확대 (가로 스크롤)
            want_zoom = self._strip_len_mm / 300.0
            if self._strip_canvas.zoom_level() < want_zoom:
                self._adjust_strip_zoom(want_zoom / max(1e-6, self._strip_canvas.zoom_level()))

    def _active_film_type(self) -> str:
        if hasattr(self, "_combo_film_type") and self._combo_film_type.currentData():
            return str(self._combo_film_type.currentData())
        return str(self._default_params.film_type)

    def _effective_strip_show_positive(self) -> bool:
        if _is_positive_film(self._default_params.film_type):
            return True
        return bool(self._strip_show_positive)

    def _sync_film_type_ui(self, film_type: Optional[str] = None) -> None:
        """Update Tab 1/Tab 2 labels and strip invert toggle visibility for positive vs negative film."""
        ft = str(film_type or self._active_film_type())
        is_pos = _is_positive_film(ft)
        if hasattr(self, "_combo_view_mode"):
            with QSignalBlocker(self._combo_view_mode):
                for idx in range(self._combo_view_mode.count()):
                    key = self._combo_view_mode.itemData(idx)
                    if key == "result" or (key is None and idx == 0):
                        self._combo_view_mode.setItemText(idx, "결과 (IR 보정)" if is_pos else "결과 (반전 + IR 보정)")
                    elif key == "negative" or (key is None and idx == 1):
                        self._combo_view_mode.setItemText(idx, "원본 포지티브" if is_pos else "원본 네거티브")
                    elif key == "ir_mask" or (key is None and idx == 2):
                        self._combo_view_mode.setItemText(idx, "IR 먼지 마스크")
        if hasattr(self, "_btn_toggle_strip_inv"):
            self._btn_toggle_strip_inv.setVisible(not is_pos)
        if hasattr(self, "_chk_slide_auto_levels"):
            self._chk_slide_auto_levels.setVisible(is_pos)
        self._sync_spectral_ui()

    def _on_toggle_strip_view(self) -> None:
        if _is_positive_film(self._default_params.film_type):
            return
        self._strip_show_positive = not self._strip_show_positive
        self._btn_toggle_strip_inv.setText(
            "보기: 반전 컬러" if self._strip_show_positive else "보기: 원본 네거티브"
        )
        self._render_strip_overview()

    def _is_strip_color_locked(self) -> bool:
        if self._is_ma21_adapter():
            return False
        return bool(hasattr(self, "_chk_lock_strip_color") and self._chk_lock_strip_color.isChecked())

    def _set_lock_strip_color_checked(self, checked: bool) -> None:
        """Tab 1 / Tab 2의 '스트립 컬러,노출 잠금' 체크박스를 재귀 신호 없이 동기화합니다."""
        val = bool(checked)
        for chk in (
            getattr(self, "_chk_lock_strip_color", None),
            getattr(self, "_chk_lock_strip_color_dev", None),
        ):
            if chk is not None and chk.isChecked() != val:
                with QSignalBlocker(chk):
                    chk.setChecked(val)

    def _effective_frame_params(
        self,
        params: RenderParams,
        res: Optional[ScanResult] = None,
    ) -> RenderParams:
        """잠금 기준 주입 + ICC 색 관리/슬라이드 자동 레벨 전역 설정을 렌더 파라미터에 반영합니다."""
        return self._inject_color_mgmt(self._effective_frame_params_lock(params, res))

    def _inject_color_mgmt(self, params: RenderParams) -> RenderParams:
        """ICC 프로파일/출력 색공간/슬라이드 자동 레벨(전역 설정)을 RenderParams에 주입합니다."""
        names = {f.name for f in dataclass_fields(params)}
        icc_path = self._icc_profile_path
        # ICC input profiles apply to slide (positive) film only, and only while the file exists.
        if not icc_path or not _is_positive_film(params.film_type) or not os.path.isfile(icc_path):
            icc_path = None
        updates: dict[str, Any] = {}
        if "icc_profile_path" in names:
            updates["icc_profile_path"] = icc_path
        if "icc_output_space" in names and hasattr(self, "_combo_icc_space"):
            updates["icc_output_space"] = str(self._combo_icc_space.currentData() or "sRGB")
        if "icc_embed_profile" in names and hasattr(self, "_chk_icc_embed"):
            updates["icc_embed_profile"] = bool(self._chk_icc_embed.isChecked())
        if "slide_auto_levels" in names and hasattr(self, "_chk_slide_auto_levels"):
            updates["slide_auto_levels"] = bool(
                self._chk_slide_auto_levels.isChecked() and not icc_path
            )
        return replace(params, **updates) if updates else params

    def _capture_strip_lock_exposures(self) -> Optional[dict[int, int]]:
        """Extract valid {1, 2, 3} strip/scanner hardware exposures for roll-lock persistence."""
        scanner = self._active_scanner()
        candidates = (
            getattr(self._raw_strip_result, "exposures", None) if self._raw_strip_result is not None else None,
            getattr(scanner, "_strip_overview_exposures", None),
            getattr(scanner, "_cached_exposures", None),
        )
        for cand in candidates:
            if isinstance(cand, dict) and all(int(cand.get(c, 0) or 0) > 0 for c in (1, 2, 3)):
                return {1: int(cand[1]), 2: int(cand[2]), 3: int(cand[3])}
        return None

    def _sync_persist_strip_lock_ui(self) -> None:
        chk = getattr(self, "_chk_persist_strip_lock", None)
        if chk is None:
            return
        locked = self._is_strip_color_locked()
        is_ma21 = self._is_ma21_adapter()
        if not locked or is_ma21:
            self._persist_strip_lock = False
            with QSignalBlocker(chk):
                chk.setChecked(False)
            chk.setEnabled(False)
        else:
            with QSignalBlocker(chk):
                chk.setChecked(bool(self._persist_strip_lock))
            chk.setEnabled(not self._is_busy)

    def _on_persist_strip_lock_toggled(self, checked: bool) -> None:
        if not self._is_strip_color_locked() or self._is_ma21_adapter():
            self._persist_strip_lock = False
            self._sync_persist_strip_lock_ui()
            return
        self._persist_strip_lock = bool(checked)
        if self._persist_strip_lock:
            if self._strip_locked_exposures is None:
                self._strip_locked_exposures = self._capture_strip_lock_exposures()
            if self._strip_locked_cal is None and self._raw_strip_result is not None:
                landscape_rgb = self._strip_landscape_raw
                if landscape_rgb is None:
                    landscape_rgb, _ = _orient_scan_landscape(self._raw_strip_result)
                    self._strip_landscape_raw = landscape_rgb
                self._strip_locked_cal = extract_strip_calibration(
                    landscape_rgb,
                    film_type=self._default_params.film_type,
                )
            self._log("[롤 잠금] 현재 잠금 설정 유지 ON — 다음 스트립에도 현재 컬러·노출·베이스 기준을 유지합니다.")
        else:
            self._log("[롤 잠금] 현재 잠금 설정 유지 OFF — 다음 스트립 삽입 시 잠금 기준이 초기화됩니다.")

    def _effective_frame_params_lock(
        self,
        params: RenderParams,
        res: Optional[ScanResult] = None,
    ) -> RenderParams:
        """스트립 컬러,노출 잠금이 활성화되어 있고 스트립 기준값이 있으면 잠금 기준(노출비 보정 포함)을 주입합니다."""
        if (
            self._is_strip_color_locked()
            and self._strip_locked_cal is not None
            and self._strip_locked_cal.get("film_type") == params.film_type
        ):
            cal = self._strip_locked_cal
            fr_exp = getattr(res, "exposures", None) if res is not None else None
            base_exp = (
                self._strip_locked_exposures
                if isinstance(self._strip_locked_exposures, dict)
                else (
                    getattr(self._raw_strip_result, "exposures", None)
                    if self._raw_strip_result is not None
                    else None
                )
            )
            adapted_cal, adapted_sb = adapt_locked_calibration_for_exposures(
                cal,
                self._strip_locked_spectral_base_rgb,
                base_exp,
                fr_exp,
            )
            cal_use = adapted_cal if adapted_cal is not None else dict(cal)
            # Also adapt slide pos_lo/pos_hi bounds if frame exposures differ from base_exp
            if (
                isinstance(fr_exp, dict)
                and isinstance(base_exp, dict)
                and "pos_lo" in cal_use
                and "pos_hi" in cal_use
            ):
                ratios: list[float] = []
                for wid in (1, 2, 3):
                    fe = float(fr_exp.get(wid, 0) or 0)
                    oe = float(base_exp.get(wid, 0) or 0)
                    ratios.append(fe / oe if (fe > 0.0 and oe > 0.0) else 1.0)
                if any(abs(r - 1.0) > 1e-3 for r in ratios):
                    mean_r = float(sum(ratios) / 3.0)
                    cal_use["pos_lo"] = float(cal_use["pos_lo"]) * mean_r
                    cal_use["pos_hi"] = float(cal_use["pos_hi"]) * mean_r
            updates: dict[str, Any] = {"locked_calibration": cal_use}
            if params.film_type == "color_negative":
                updates.update(self._spectral_ui_fields(base_override=adapted_sb))
            return replace(params, **updates)
        if params.locked_calibration is not None:
            return replace(params, locked_calibration=None)
        return params

    def _on_lock_strip_color_toggled(self, checked: bool) -> None:
        self._set_lock_strip_color_checked(checked)
        self._update_frame_ae_ui()
        if checked:
            if self._strip_locked_exposures is None:
                self._strip_locked_exposures = self._capture_strip_lock_exposures()
            if self._raw_strip_result is not None and self._strip_locked_cal is None:
                landscape_rgb = self._strip_landscape_raw
                if landscape_rgb is None:
                    landscape_rgb, _ = _orient_scan_landscape(self._raw_strip_result)
                    self._strip_landscape_raw = landscape_rgb
                self._strip_locked_cal = extract_strip_calibration(
                    landscape_rgb,
                    film_type=self._default_params.film_type,
                )
        else:
            self._persist_strip_lock = False
            self._strip_locked_exposures = None
            self._strip_locked_spectral_base_rgb = None
        self._sync_persist_strip_lock_ui()
        self._sync_spectral_ui()
        if self._raw_strip_result is not None and self._strip_base_disp_u8 is not None:
            self._apply_strip_frame_overlays()
        if self._scanned_frames:
            self._update_develop_preview()
        msg = (
            "스트립 컬러,노출 잠금 ON — 통스트립 프리뷰의 색·노출 기준을 개별 컷에 동일 적용합니다."
            if checked
            else "스트립 컬러,노출 잠금 OFF — 각 컷별로 자동 노출 및 개별 색보정을 계산합니다."
        )
        self._lbl_progress.setText(msg)
        self._log(f"[스트립 컬러,노출 잠금] {msg}")

    def _render_strip_overview(self) -> None:
        if self._raw_strip_result is None:
            return
        landscape_rgb, _ = _orient_scan_landscape(self._raw_strip_result)
        self._strip_landscape_raw = landscape_rgb
        keep_roll_lock = bool(
            self._persist_strip_lock
            and self._is_strip_color_locked()
            and self._strip_locked_cal is not None
            and self._strip_locked_cal.get("film_type") == self._default_params.film_type
        )
        if not keep_roll_lock:
            self._strip_locked_cal = extract_strip_calibration(
                landscape_rgb,
                film_type=self._default_params.film_type,
            )
            cap_exp = self._capture_strip_lock_exposures()
            if cap_exp is not None:
                self._strip_locked_exposures = cap_exp
        self._sync_spectral_ui()
        if self._effective_strip_show_positive():
            ov_cal = self._strip_locked_cal
            ov_sb = self._strip_locked_spectral_base_rgb
            if keep_roll_lock:
                ov_cal, ov_sb = adapt_locked_calibration_for_exposures(
                    ov_cal,
                    ov_sb,
                    self._strip_locked_exposures,
                    getattr(self._raw_strip_result, "exposures", None),
                )
            extra_sp: dict[str, Any] = {}
            if self._default_params.film_type == "color_negative":
                extra_sp = self._spectral_ui_fields(base_override=ov_sb)
            base_params = RenderParams(
                film_type=self._default_params.film_type,
                ir_dust_removal=False,
                locked_calibration=ov_cal,
                **extra_sp,
            )
            ov_spec_box: dict[str, Any] = {}
            dev_ov_extra = _filter_supported_kwargs(
                develop_film_frame,
                {"spectral_diag_out": ov_spec_box},
            )
            self._strip_base_disp_u8 = develop_film_frame(
                landscape_rgb, base_params, output_16bit=False, **dev_ov_extra
            )
            ov_diag = ov_spec_box.get("diagnostics")
            if ov_diag is not None:
                h_px, w_px = int(landscape_rgb.shape[0]), int(landscape_rgb.shape[1])
                strip_len = max(1.0, float(self._raw_strip_result.h_mm))
                strip_h = max(1.0, float(self._strip_height_mm))
                cut_rois: list[tuple[int, int, int, int]] = []
                if w_px > 4 and h_px > 4 and strip_len > 1.0 and strip_h > 1.0:
                    for box in self._strip_canvas.frames:
                        c0 = max(0, min(w_px - 1, int(round(box.y_mm / strip_len * w_px))))
                        c1 = max(c0 + 1, min(w_px, int(round(box.end_mm() / strip_len * w_px))))
                        r0 = max(0, min(h_px - 1, int(round(box.x_mm / strip_h * h_px))))
                        r1 = max(r0 + 1, min(h_px, int(round((box.x_mm + box.height_mm) / strip_h * h_px))))
                        if (c1 - c0) >= 4 and (r1 - r0) >= 4:
                            cut_rois.append((c0, r0, c1, r1))
                if cut_rois:
                    clipped = compute_clipped_ratio_rgb_rects(landscape_rgb, cut_rois, inset_frac=0.03)
                elif w_px > 20 and h_px > 20:
                    mx = max(1, int(round(w_px * 0.05)))
                    my = max(1, int(round(h_px * 0.05)))
                    clipped = compute_clipped_ratio_rgb_rects(
                        landscape_rgb, [(mx, my, w_px - mx, h_px - my)], inset_frac=0.0
                    )
                else:
                    clipped = getattr(ov_diag, "clipped_ratio_rgb", (0.0, 0.0, 0.0))
                ov_diag = replace(
                    ov_diag,
                    clipped_ratio_rgb=clipped,
                    clipping_warning=has_clipping_warning(clipped),
                )
                self._last_overview_spectral_diag = ov_diag
                if self._is_strip_color_locked() or not self._scanned_frames:
                    self._update_spectral_diag_label(ov_diag)
        else:
            self._strip_base_disp_u8 = (
                (landscape_rgb >> 8).astype(np.uint8) if landscape_rgb.dtype == np.uint16 else landscape_rgb.copy()
            )
        self._apply_strip_frame_overlays()
        if self._is_strip_color_locked() and self._scanned_frames:
            self._update_develop_preview()

    def _record_frame_scanned_geom(self, frame_index: int) -> None:
        """스캔/프리뷰 완료 시 오버뷰 좌표계 기준 프레임 박스 기하 정보를 기록합니다."""
        geom = self._pending_scan_geom.pop(frame_index, None)
        if geom is None:
            for b in self._strip_canvas.frames:
                if b.index == frame_index:
                    geom = (float(b.x_mm), float(b.y_mm), float(b.height_mm), float(b.length_mm))
                    break
        if geom is not None:
            self._frame_scanned_geom[frame_index] = geom
        else:
            self._frame_scanned_geom.pop(frame_index, None)

    def _get_strip_cut_raw_patch(
        self,
        box: FrameBox,
        landscape_rgb: np.ndarray,
        r0: int,
        r1: int,
        c0: int,
        c1: int,
    ) -> np.ndarray:
        """컷 박스에 대응하는 무회전 스트립 방향 원본 패치를 반환합니다."""
        box_h = r1 - r0
        box_w = c1 - c0
        res = self._scanned_frames.get(box.index)
        if res is not None and res.rgb is not None and res.rgb.size > 0:
            geom = self._frame_scanned_geom.get(box.index)
            if geom is not None:
                gx, gy, gw, gh = geom
                geom_ok = (
                    abs(gx - float(box.x_mm)) <= 0.02
                    and abs(gy - float(box.y_mm)) <= 0.02
                    and abs(gw - float(box.height_mm)) <= 0.02
                    and abs(gh - float(box.length_mm)) <= 0.02
                )
                size_ok = (
                    abs(float(res.w_mm) - gw) <= 2.5
                    and abs(float(res.h_mm) - gh) <= 3.0
                )
            else:
                geom_ok = (
                    abs(float(res.x_mm) - float(box.x_mm)) <= 0.02
                    and abs(float(res.y_mm) - float(box.y_mm)) <= 0.02
                )
                size_ok = (
                    abs(float(res.w_mm) - float(box.height_mm)) <= 0.25
                    and abs(float(res.h_mm) - float(box.length_mm)) <= 0.25
                )
            if geom_ok and size_ok:
                scan_gen = int(self._frame_scan_gen.get(box.index, 0))
                cached = self._strip_cut_raw_cache.get(box.index)
                if cached is not None and cached[0] == scan_gen and cached[1] == box_w and cached[2] == box_h:
                    return cached[3]
                frame_landscape, _ = _orient_scan_landscape(res)
                src = frame_landscape
                sh, sw = src.shape[:2]
                stride_y = max(1, sh // max(1, box_h * 4))
                stride_x = max(1, sw // max(1, box_w * 4))
                if stride_y > 1 or stride_x > 1:
                    src = src[::stride_y, ::stride_x]
                resized = cv2.resize(
                    np.ascontiguousarray(src),
                    (box_w, box_h),
                    interpolation=cv2.INTER_AREA,
                )
                self._strip_cut_raw_cache[box.index] = (scan_gen, box_w, box_h, resized)
                return resized
        return landscape_rgb[r0:r1, c0:c1]

    def _apply_strip_frame_overlays(self) -> None:
        if self._raw_strip_result is None or self._strip_base_disp_u8 is None:
            self._strip_overlays_active = False
            self._sync_strip_annotations()
            return
        disp = self._strip_base_disp_u8.copy()
        applied_any = False
        if self._effective_strip_show_positive():
            h_px, w_px = disp.shape[:2]
            strip_len = max(1.0, float(self._raw_strip_result.h_mm))
            strip_h = max(1.0, float(self._strip_height_mm))
            base_sat = RenderParams().saturation
            lock_active = self._is_strip_color_locked()
            landscape_rgb: Optional[np.ndarray] = None
            if not lock_active:
                landscape_rgb = self._strip_landscape_raw
                if landscape_rgb is None or landscape_rgb.shape[:2] != (h_px, w_px):
                    landscape_rgb, _ = _orient_scan_landscape(self._raw_strip_result)
                    self._strip_landscape_raw = landscape_rgb
            for box in self._strip_canvas.frames:
                p = self._frame_params.get(box.index, self._default_params)
                cmy_c, cmy_m, cmy_y, cmy_d = int(p.cmy_c), int(p.cmy_m), int(p.cmy_y), int(p.cmy_d)
                has_sld = self._has_slider_adjustments(p)
                has_grade = bool(cmy_c or cmy_m or cmy_y or cmy_d or has_sld)
                if has_grade:
                    applied_any = True
                is_slide_strip = _is_positive_film(self._default_params.film_type)
                if (lock_active or (is_slide_strip and box.index not in self._scanned_frames)) and not has_grade:
                    continue
                c0 = max(0, min(w_px - 1, int(round(box.y_mm / strip_len * w_px))))
                c1 = max(c0 + 1, min(w_px, int(round(box.end_mm() / strip_len * w_px))))
                r0 = max(0, min(h_px - 1, int(round(box.x_mm / strip_h * h_px))))
                r1 = max(r0 + 1, min(h_px, int(round((box.x_mm + box.height_mm) / strip_h * h_px))))
                if not lock_active and landscape_rgb is not None and (r1 - r0) >= 4 and (c1 - c0) >= 4:
                    cut_raw = self._get_strip_cut_raw_patch(box, landscape_rgb, r0, r1, c0, c1)
                    cut_params = replace(
                        p,
                        film_type=self._default_params.film_type,
                        ir_dust_removal=False,
                        locked_calibration=None,
                        rotation_deg=0,
                        flip_horizontal=False,
                        sharpness=0.0,
                    )
                    dev_patch = develop_film_frame(cut_raw, cut_params, output_16bit=False)
                    if dev_patch.shape[:2] == (r1 - r0, c1 - c0):
                        disp[r0:r1, c0:c1] = dev_patch
                    continue
                patch = disp[r0:r1, c0:c1].astype(np.float32) / np.float32(255.0)
                if abs(p.black_clip_pct - 0.1) > 1e-2 or abs(p.white_clip_pct - 0.1) > 1e-2:
                    lo_p = float(np.clip(p.black_clip_pct, 0.0, 10.0))
                    hi_p = float(np.clip(100.0 - p.white_clip_pct, 90.0, 100.0))
                    lo_v, hi_v = np.percentile(patch.reshape(-1, 3), [lo_p, hi_p], axis=0).astype(np.float32)
                    span = np.maximum(hi_v - lo_v, np.float32(0.05))
                    patch = np.clip((patch - lo_v[None, None, :]) / span[None, None, :], np.float32(0.0), np.float32(1.0))
                eff_ev = float(p.exposure_ev) - cmy_d * 0.05
                if abs(eff_ev) > 1e-3:
                    patch = np.clip(patch * np.float32(2.0 ** eff_ev), np.float32(0.0), np.float32(1.0))
                temp, tint = float(p.temperature), float(p.tint)
                if abs(temp) > 1e-2 or abs(tint) > 1e-2 or cmy_c or cmy_m or cmy_y:
                    wb = np.array(
                        [1.0 + temp * 0.004, 1.0 - tint * 0.003, 1.0 - temp * 0.004],
                        dtype=np.float32,
                    )
                    if cmy_c or cmy_m or cmy_y:
                        wb = wb * np.array(
                            [2.0 ** (-cmy_c * 0.03), 2.0 ** (-cmy_m * 0.03), 2.0 ** (-cmy_y * 0.03)],
                            dtype=np.float32,
                        )
                    patch = np.clip(patch * wb[None, None, :], np.float32(0.0), np.float32(1.0))
                con = float(p.contrast)
                if abs(con - 1.0) > 1e-3:
                    centered = patch - np.float32(0.5)
                    patch = np.clip(
                        np.float32(0.5)
                        + np.sign(centered) * np.power(np.abs(centered) * np.float32(2.0), np.float32(con)) * np.float32(0.5),
                        np.float32(0.0),
                        np.float32(1.0),
                    )
                if self._default_params.film_type == "color_negative":
                    look_k = str(getattr(p, "lab_look", "none") or "none").strip().lower()
                    look_s = float(getattr(p, "lab_look_strength", DEFAULT_LAB_LOOK_STRENGTH))
                    if look_k != "none" and look_s > 0.0:
                        patch = apply_lab_look(patch, look_k, look_s, in_place=True)
                if abs(float(p.saturation) - base_sat) > 1e-3 and p.film_type != "bw_negative":
                    s = float(p.saturation) / max(0.01, float(base_sat))
                    inv_s = 1.0 - s
                    m_sat = np.array(
                        [
                            [inv_s * 0.2126 + s, inv_s * 0.7152, inv_s * 0.0722],
                            [inv_s * 0.2126, inv_s * 0.7152 + s, inv_s * 0.0722],
                            [inv_s * 0.2126, inv_s * 0.7152, inv_s * 0.0722 + s],
                        ],
                        dtype=np.float32,
                    )
                    patch = np.clip(cv2.transform(patch, m_sat), np.float32(0.0), np.float32(1.0))
                disp[r0:r1, c0:c1] = np.clip(patch * np.float32(255.0) + np.float32(0.5), 0.0, 255.0).astype(np.uint8)
        self._strip_overlays_active = applied_any
        self._strip_canvas.set_strip_image(
            disp,
            length_mm=self._raw_strip_result.h_mm,
            height_mm=self._strip_height_mm,
        )
        self._sync_strip_annotations()

    # --- High-Res Frame Scanning ---

    def _gather_scan_cfg(self) -> dict:
        dual_exp = bool(self._chk_dual_exposure.isChecked())
        ms_val = (
            1
            if dual_exp
            else (int(self._combo_multisampling.currentData() or 1) if self._combo_multisampling.isEnabled() else 1)
        )
        lock_exp = bool(
            self._is_strip_color_locked()
            and (
                self._raw_strip_result is not None
                or (self._persist_strip_lock and self._strip_locked_cal is not None)
            )
        )
        af_mode = self._af_mode()
        do_af = (af_mode == "every_cut") or (af_mode == "once_per_holder" and not self._holder_af_done)
        self._worker_af_requested = bool(do_af)
        model_key = self._scanner_model_key(self._active_scanner())
        fast_scan_flag = (
            self._is_ls9000_fast_scan_enabled()
            if model_key == "LS-9000"
            else self._is_ls5000_fast_scan_enabled()
        )
        cfg: dict[str, Any] = {
            "dpi": int(self._combo_dpi.currentData()),
            "bit_depth": int(self._combo_depth.currentData()),
            "include_ir": self._chk_ir_scan.isChecked(),
            "autofocus": do_af,
            "af_mode": af_mode,
            "use_frame_ae": bool(self._chk_frame_ae.isChecked()),
            "film_type": self._active_film_type(),
            "multisampling": ms_val,
            "lock_exposure": lock_exp,
            "dual_exposure": dual_exp,
            "dual_exposure_ev": float(self._combo_dual_ev.currentData() or 1.5),
            "fast_scan": fast_scan_flag,
        }
        if self._persist_strip_lock and lock_exp and isinstance(self._strip_locked_exposures, dict):
            cfg["locked_exposures"] = dict(self._strip_locked_exposures)
        return cfg

    def _validate_frame_lengths(self, targets: list[FrameBox]) -> bool:
        max_mm = self._active_max_frame_length_mm()
        exceeded = False
        for box in targets:
            if box.length_mm > max_mm + 1e-6:
                box.length_mm = max_mm
                exceeded = True
            if box.y_mm + box.length_mm > self._strip_len_mm + 0.5:
                box.y_mm = round(max(0.0, self._strip_len_mm - box.length_mm), 2)
        if exceeded:
            self._strip_canvas.update()
            self._refresh_frame_list()
            self._on_max_frame_length_exceeded(max_mm)
            return False
        return True

    def _on_preview_single_clicked(self) -> None:
        idx = self._strip_canvas.selected_idx
        if not (0 <= idx < len(self._strip_canvas.frames)):
            QMessageBox.information(self, "프레임 선택", "Tab 1에서 프리뷰할 프레임을 먼저 선택하세요.")
            return
        box = self._strip_canvas.frames[idx]
        if not self._validate_frame_lengths([box]):
            return
        self._last_task_is_batch = False
        self._log(f"선택 프레임 F{box.index} 빠른 프리뷰 시작 (미저장 · {box.y_mm:.1f}~{box.end_mm():.1f}mm)...")
        lock_exp = bool(
            self._is_strip_color_locked()
            and (
                self._raw_strip_result is not None
                or (self._persist_strip_lock and self._strip_locked_cal is not None)
            )
        )
        prev_cfg: dict[str, Any] = {
            "lock_exposure": lock_exp,
        }
        if self._scanner_model_key(self._active_scanner()) == "LS-9000":
            prev_cfg["fast_scan"] = bool(self._is_ls9000_fast_scan_enabled())
        af_mode = self._af_mode()
        preview_af = (af_mode == "once_per_holder") and (not self._holder_af_done)
        self._worker_af_requested = bool(preview_af)
        if preview_af:
            prev_cfg["autofocus"] = True
            prev_cfg["af_mode"] = af_mode
        if self._persist_strip_lock and lock_exp and isinstance(self._strip_locked_exposures, dict):
            prev_cfg["locked_exposures"] = dict(self._strip_locked_exposures)
        use_frame_ae = bool(self._chk_frame_ae.isChecked()) if hasattr(self, "_chk_frame_ae") else True
        film_type = self._active_film_type()
        if not use_frame_ae and not prev_cfg["lock_exposure"]:
            prev_cfg["use_frame_ae"] = False
        if film_type != "color_negative":
            prev_cfg["film_type"] = film_type
        self._start_worker("preview_frame", frames=[box], cfg=prev_cfg)

    def _on_scan_single_clicked(self) -> None:
        idx = self._strip_canvas.selected_idx
        if not (0 <= idx < len(self._strip_canvas.frames)):
            QMessageBox.information(self, "프레임 선택", "Tab 1에서 스캔할 프레임을 먼저 선택하세요.")
            return
        box = self._strip_canvas.frames[idx]
        if not self._validate_frame_lengths([box]):
            return
        self._last_task_is_batch = False
        self._log(f"선택 프레임 F{box.index} 고해상도 스캔 시작 ({box.y_mm:.1f}~{box.end_mm():.1f}mm)...")
        self._start_worker("scan_frames", frames=[box], cfg=self._gather_scan_cfg())

    def _on_scan_batch_clicked(self) -> None:
        targets = [f for f in self._strip_canvas.frames if f.enabled]
        if not targets:
            QMessageBox.information(self, "프레임 없음", "체크된 프레임이 하나도 없습니다.")
            return
        if not self._validate_frame_lengths(targets):
            return
        self._last_task_is_batch = True
        self._log(f"일괄 스캔 시작: {len(targets)}컷 선택됨")
        self._start_worker("scan_frames", frames=targets, cfg=self._gather_scan_cfg())

    def _on_cancel_clicked(self) -> None:
        if self._worker and self._worker.isRunning():
            self._last_task_is_batch = False
            self._log("스캔 중단 요청 중...")
            self._worker.cancel()

    def _on_frame_previewed(self, frame_index: int, res: ScanResult, req_length_mm: float = 0.0) -> None:
        if self._af_mode() == "once_per_holder" and (res.focus_pos is not None or self._worker_af_requested):
            self._holder_af_done = True
            self._worker_af_requested = False
            self._update_af_ui()
        self._scanned_frames[frame_index] = res
        self._record_frame_scanned_geom(frame_index)
        self._preview_only_frames.add(frame_index)
        self._frame_scan_gen[frame_index] = self._frame_scan_gen.get(frame_index, 0) + 1
        self._preview_proxies.pop(frame_index, None)
        self._strip_cut_raw_cache.pop(frame_index, None)
        for k in [k for k in self._ir_proxy_cache if k[0] == frame_index]:
            self._ir_proxy_cache.pop(k, None)
        for k in [k for k in self._ir_analysis_cache if k[0] == frame_index]:
            self._ir_analysis_cache.pop(k, None)
        if frame_index not in self._frame_params:
            self._frame_params[frame_index] = replace(self._default_params)

        tol = 2.5 if getattr(res, "tile_count", 1) > 1 else 0.5
        if req_length_mm > 0.0 and float(res.h_mm) < float(req_length_mm) - tol:
            self._log(
                f"[주의] F{frame_index} 프리뷰 끝 {req_length_mm - res.h_mm:.1f} mm가 스캐너 이송 한계를 초과해 절단되었습니다."
            )

        self._refresh_dev_frame_combo(select_frame_index=frame_index)
        self._refresh_frame_list(update_overlays=not self._is_strip_color_locked())

    def _on_frame_scanned(self, frame_index: int, res: ScanResult, req_length_mm: float = 0.0) -> None:
        if self._af_mode() == "once_per_holder" and (res.focus_pos is not None or self._worker_af_requested):
            self._holder_af_done = True
            self._worker_af_requested = False
            self._update_af_ui()
        self._preview_only_frames.discard(frame_index)
        self._scanned_frames[frame_index] = res
        self._record_frame_scanned_geom(frame_index)
        self._frame_scan_gen[frame_index] = self._frame_scan_gen.get(frame_index, 0) + 1
        self._preview_proxies.pop(frame_index, None)
        self._strip_cut_raw_cache.pop(frame_index, None)
        for k in [k for k in self._ir_proxy_cache if k[0] == frame_index]:
            self._ir_proxy_cache.pop(k, None)
        for k in [k for k in self._ir_analysis_cache if k[0] == frame_index]:
            self._ir_analysis_cache.pop(k, None)
        if frame_index not in self._frame_params:
            self._frame_params[frame_index] = replace(self._default_params)
        self._frame_start_nums[frame_index] = self._current_batch_start_num
        self._session_scan_success_count += 1
        self._batch_scanned_indices.append(frame_index)

        if not (self._last_task_is_batch and self._tabs.currentIndex() == 0):
            self._refresh_dev_frame_combo(select_frame_index=frame_index)
        self._refresh_frame_list(update_overlays=not self._is_strip_color_locked())

        if res.focus_pos is not None:
            self._log(f"F{frame_index} 오토포커스 위치: {res.focus_pos}")
        tol = 2.5 if getattr(res, "tile_count", 1) > 1 else 0.5
        if req_length_mm > 0.0 and float(res.h_mm) < float(req_length_mm) - tol:
            self._log(
                f"[주의] F{frame_index} 끝 {req_length_mm - res.h_mm:.1f} mm가 스캐너 이송 한계를 초과해 물리적으로 절단되었습니다."
            )
        if getattr(res, "tile_count", 1) > 1:
            self._log(
                f"F{frame_index} 파노라마 병합 완료: {res.tile_count}타일 · 최종 {res.height_px}x{res.width_px} px"
            )
            seams = (getattr(res, "stitch_info", None) or {}).get("seams") or []
            if any(bool(s.get("fallback")) for s in seams):
                self._log(
                    f"[주의] F{frame_index} 파노라마 이음매 정합 신뢰도가 낮아 기계적 폴백 위치가 적용되었습니다."
                )
        if getattr(res, "dual_exposure", False):
            ev_val = float(getattr(res, "dual_exposure_ev", 0.0) or 0.0)
            de_info = getattr(res, "dual_exposure_info", None)
            detail = ""
            if isinstance(de_info, dict):
                parts: list[str] = []
                if any(k in de_info for k in ("dx_px", "dy_px", "dx", "dy")):
                    dx_v = float(de_info.get("dx_px", de_info.get("dx", 0.0)) or 0.0)
                    dy_v = float(de_info.get("dy_px", de_info.get("dy", 0.0)) or 0.0)
                    parts.append(f"정렬 dx={dx_v:+.2f}, dy={dy_v:+.2f} px")
                k_eff = de_info.get("k_eff")
                if isinstance(k_eff, (list, tuple)) and len(k_eff) >= 3:
                    parts.append(
                        f"게인 k_eff=({float(k_eff[0]):.2f}, {float(k_eff[1]):.2f}, {float(k_eff[2]):.2f})"
                    )
                elif isinstance(k_eff, (int, float)):
                    parts.append(f"게인 k_eff={float(k_eff):.2f}")
                if parts:
                    detail = f" ({' · '.join(parts)})"
            self._log(f"F{frame_index} 듀얼 노출 (+{ev_val:.1f} EV) 2-Pass 병합 완료{detail}")

        if self._chk_auto_save.isChecked() and not self._close_pending:
            if not self._export_worker.isRunning():
                self._export_worker.start()
            params = self._effective_frame_params(self._frame_params.get(frame_index, self._default_params), res=res)
            self._pending_export_count += 1
            self._export_worker.enqueue({
                "frame_index": frame_index,
                "res": res,
                "params": params,
                "out_dir": self._edit_out_dir.text().strip() or self._output_dir,
                "prefix": self._edit_prefix.text().strip() or "film_roll",
                "fmt": str(self._combo_format.currentData()),
                "start_num": self._current_batch_start_num,
                "prevent_overwrite": self._chk_prevent_overwrite.isChecked(),
                "jpeg_quality": int(self._spin_jpg_quality.value()),
                "dump_raw_ir": self._chk_dump_raw_ir.isChecked(),
            })
            self._log(f"F{frame_index} 백그라운드 현상·저장 대기열에 추가됨 (대기 {self._pending_export_count}건)")

    def _on_frame_exported(self, frame_index: int, saved: list) -> None:
        self._pending_export_count = max(0, self._pending_export_count - 1)
        rem_txt = f" · 남은 저장 대기 {self._pending_export_count}건" if self._pending_export_count > 0 else ""
        self._log(f"F{frame_index} 저장 완료: {', '.join(saved)}{rem_txt}")

    def _on_frame_export_failed(self, frame_index: int, err: str) -> None:
        self._pending_export_count = max(0, self._pending_export_count - 1)
        err_txt = f"F{frame_index} 자동 저장 실패: {err}"
        self._log(err_txt)
        QMessageBox.warning(self, "자동 저장 오류", err_txt)

    def _on_worker_progress(self, pct: int, msg: str) -> None:
        self._progress.setValue(pct)
        if pct >= 3 and self._task_start_t > 0.0:
            elapsed = max(0.0, time.monotonic() - self._task_start_t)
            if elapsed >= 2.0:
                eta = elapsed * (100 - pct) / max(1, pct)
                msg = f"{msg} | 경과 {_format_duration(elapsed)} · 남음 약 {_format_duration(eta)}"
        self._lbl_progress.setText(msg)
        self._lbl_progress.setToolTip(msg)

    def _on_worker_finished(self, action: str, ok: bool, msg: str, error: object) -> None:
        was_batch = self._last_task_is_batch
        self._last_task_is_batch = False
        self._set_busy(False)
        self._lbl_progress.setText(msg)
        self._lbl_progress.setToolTip(msg)
        self._log(msg)

        if action == "scan_frames":
            success_count = max(
                self._session_scan_success_count,
                getattr(self._worker, "scanned_success_count", 0),
            )
            scanned_indices = list(self._batch_scanned_indices)
            self._session_scan_success_count = 0
            self._batch_scanned_indices = []
            if success_count > 0 and self._chk_auto_save.isChecked():
                inc = max(scanned_indices) if scanned_indices else success_count
                self._increment_sequential_start_num(inc)

        if action == "eject" and ok:
            if not self._is_ma21_adapter():
                self._last_film_ready = False
                self._clear_film_session_state()

        if not self._close_pending and self._enable_film_watch and not self._poll_timer.isActive():
            self._poll_timer.start()

        if action == "diagnostics" and ok and self._pending_auto_preview:
            self._pending_auto_preview = False
            is_ls9000 = self._scanner_model_key(self._active_scanner()) == "LS-9000"
            if self._is_ma21_adapter():
                ov_desc = "MA-21 슬라이드 자동 프리뷰 시작"
            elif is_ls9000:
                ov_desc = "홀더 전체 자동 프리뷰 시작"
            else:
                ov_desc = "통스트립 자동 프리뷰 시작 (100 DPI)"
            self._log(f"[자동 감지] {self._active_adapter_label()} 필름 인식 → {ov_desc}")
            self._on_scan_strip_clicked()
            return

        if action == "diagnostics" and not ok and self._silent_diag_failure:
            self._silent_diag_failure = False
            if isinstance(error, TransportError) and error.is_disconnected:
                self._connected_product = ""
                self._connected_adapter = ""
                self._sync_ma21_ui(auto_apply_preset=False)
                self._set_status_indicator("미연결", "#64748b", "스캐너 대기 중")
                self._lbl_progress.setText("대기 중 (스캐너 미연결)")
            else:
                self._set_status_indicator(
                    "응답 오류",
                    "#f59e0b",
                    f"스캐너 응답 확인 필요: {error or msg}",
                )
                self._lbl_progress.setText("대기 중 (스캐너 응답 확인 필요)")
            return

        self._silent_diag_failure = False
        if not ok and "중단" not in msg and not self._close_pending:
            QMessageBox.warning(self, "작업 알림", msg)
            return

        if ok and action in ("strip_overview", "scan_frames", "preview_frame") and self._chk_sound_alert.isChecked():
            QApplication.beep()

        if action == "preview_frame" and ok and self._scanned_frames:
            self._tabs.setCurrentIndex(1)
            self._update_develop_preview()
        elif action == "scan_frames" and ok and self._scanned_frames:
            if was_batch or self._combo_dev_frame.count() != len(self._scanned_frames):
                self._refresh_dev_frame_combo()
            self._tabs.setCurrentIndex(1)
            if was_batch and self._chk_auto_eject.isChecked() and not self._is_ma21_adapter():
                self._log(f"[자동 배출] 일괄 스캔 완료 → {self._active_adapter_label()} 필름 배출 시작")
                self._start_worker("eject")

    # --- Develop & Export Handlers ---

    def _refresh_dev_frame_combo(self, select_frame_index: Optional[int] = None) -> None:
        self._combo_dev_frame.blockSignals(True)
        prev = select_frame_index if select_frame_index is not None else self._combo_dev_frame.currentData()
        self._combo_dev_frame.clear()
        for idx in sorted(self._scanned_frames):
            res = self._scanned_frames[idx]
            if idx in self._preview_only_frames:
                self._combo_dev_frame.addItem(f"F{idx} (프리뷰 · {res.dpi} DPI)", idx)
            else:
                self._combo_dev_frame.addItem(f"F{idx} ({res.dpi} DPI)", idx)
        if prev is not None:
            pos = self._combo_dev_frame.findData(prev)
            if pos >= 0:
                self._combo_dev_frame.setCurrentIndex(pos)
        self._combo_dev_frame.blockSignals(False)
        self._on_dev_frame_changed()

    def _on_dev_frame_changed(self) -> None:
        fidx = self._combo_dev_frame.currentData()
        if fidx is None or fidx not in self._scanned_frames:
            return
        params = self._frame_params.get(fidx, self._default_params)
        self._sync_dev_controls_from_params(params)
        self._update_develop_preview()

    def _sync_dev_controls_from_params(self, p: RenderParams) -> None:
        self._updating_controls = True
        try:
            for combo in (self._combo_film_type, self._combo_film_type_main):
                ci = combo.findData(p.film_type)
                if ci >= 0:
                    combo.setCurrentIndex(ci)
            self._sld_ev.setValue(int(round(p.exposure_ev * 100)))
            self._sld_con.setValue(int(round(p.contrast * 100)))
            self._sld_bclip.setValue(int(round(p.black_clip_pct * 10)))
            self._sld_wclip.setValue(int(round(p.white_clip_pct * 10)))
            self._sld_temp.setValue(int(round(p.temperature * 2.0)))
            self._sld_tint.setValue(int(round(p.tint * 2.0)))
            self._sld_sat.setValue(int(round(p.saturation * 100)))
            self._sld_sharp.setValue(int(round(p.sharpness * 100)))
            self._chk_ir_remove.setChecked(p.ir_dust_removal)
            self._sld_ir_sens.setValue(int(round(p.ir_sensitivity * 100)))
            ri = self._combo_rot.findData(p.rotation_deg)
            if ri >= 0:
                self._combo_rot.setCurrentIndex(ri)
            self._chk_flip.setChecked(p.flip_horizontal)
            self._cmy_c = int(p.cmy_c)
            self._cmy_m = int(p.cmy_m)
            self._cmy_y = int(p.cmy_y)
            self._cmy_d = int(p.cmy_d)
            if hasattr(self, "_combo_develop_engine"):
                eng = str(getattr(p, "develop_engine", "classic") or "classic")
                ei = self._combo_develop_engine.findData(eng)
                if ei >= 0:
                    self._combo_develop_engine.setCurrentIndex(ei)
                pk = str(getattr(p, "spectral_preset", "generic_c41") or "generic_c41")
                pi = self._combo_spectral_preset.findData(pk)
                if pi >= 0:
                    self._combo_spectral_preset.setCurrentIndex(pi)
                self._spin_spectral_unmix.setValue(float(getattr(p, "spectral_unmix_strength", 1.0)))
                self._spin_spectral_preflash.setValue(float(getattr(p, "spectral_preflash", 0.0)))
                pg = getattr(p, "spectral_print_gamma_rgb", (1.0, 1.0, 1.0)) or (1.0, 1.0, 1.0)
                if len(pg) == 3:
                    self._spin_spectral_gamma_r.setValue(float(pg[0]))
                    self._spin_spectral_gamma_g.setValue(float(pg[1]))
                    self._spin_spectral_gamma_b.setValue(float(pg[2]))
                ov = getattr(p, "spectral_base_rgb_override", None)
                self._cut_spectral_base_override = (
                    (float(ov[0]), float(ov[1]), float(ov[2])) if (ov is not None and len(ov) == 3) else None
                )
            if hasattr(self, "_combo_lab_look"):
                lk = str(getattr(p, "lab_look", "none") or "none").strip().lower()
                li = self._combo_lab_look.findData(lk)
                self._combo_lab_look.setCurrentIndex(li if li >= 0 else 0)
                ls_pct = int(round(max(0.0, min(1.0, float(getattr(p, "lab_look_strength", DEFAULT_LAB_LOOK_STRENGTH)))) * 100))
                self._sld_lab_look_strength.setValue(ls_pct)
            self._last_film_type = p.film_type
            self._sync_film_type_ui(p.film_type)
            self._refresh_slider_labels()
            self._refresh_noritsu_readout()
        finally:
            self._updating_controls = False

    def _refresh_noritsu_readout(self) -> None:
        if not hasattr(self, "_noritsu_readouts"):
            return
        styles = {
            "c": (self._cmy_c, ("#083344", "#06b6d4", "#67e8f9"), ("#450a0a", "#ef4444", "#fca5a5")),
            "m": (self._cmy_m, ("#500724", "#ec4899", "#f9a8d4"), ("#052e16", "#22c55e", "#86efac")),
            "y": (self._cmy_y, ("#422006", "#eab308", "#fde047"), ("#172554", "#3b82f6", "#93c5fd")),
            "d": (self._cmy_d, ("#090b10", "#64748b", "#cbd5e1"), ("#334155", "#cbd5e1", "#f8fafc")),
        }
        for axis, (val, pos_pal, neg_pal) in styles.items():
            lbl = self._noritsu_readouts[axis]
            prefix = axis.upper()
            lbl.setText(f"{prefix} {val:+d}" if val != 0 else f"{prefix} 0")
            if val > 0:
                bg, bd, fg = pos_pal
            elif val < 0:
                bg, bd, fg = neg_pal
            else:
                bg, bd, fg = "#111419", "#2e3645", "#94a3b8"
            lbl.setStyleSheet(
                f"background-color: {bg}; border: 1px solid {bd}; color: {fg}; "
                f"border-radius: 4px; padding: 2px 3px; font-weight: bold;"
            )

    def _on_noritsu_button_clicked(self, axis: str, delta: int) -> None:
        step = 5 if (QApplication.keyboardModifiers() & Qt.ShiftModifier) else 1
        self._adjust_noritsu(axis, delta * step)

    def _adjust_noritsu(self, axis: str, delta: int) -> None:
        if self._updating_controls:
            return
        attr = f"_cmy_{axis}"
        cur = int(getattr(self, attr, 0))
        nxt = max(-50, min(50, cur + int(delta)))
        if nxt == cur:
            return
        setattr(self, attr, nxt)
        self._refresh_noritsu_readout()
        self._on_dev_slider_moved()

    def _reset_noritsu(self) -> None:
        if self._updating_controls:
            return
        if self._cmy_c == 0 and self._cmy_m == 0 and self._cmy_y == 0 and self._cmy_d == 0:
            return
        self._cmy_c = 0
        self._cmy_m = 0
        self._cmy_y = 0
        self._cmy_d = 0
        self._refresh_noritsu_readout()
        self._on_dev_param_changed()

    def _refresh_slider_labels(self) -> None:
        self._lbl_ev.setText(f"{self._sld_ev.value() / 100.0:+.2f}")
        self._lbl_con.setText(f"{self._sld_con.value() / 100.0:.2f}")
        self._lbl_bclip.setText(f"{self._sld_bclip.value() / 10.0:.1f}%")
        self._lbl_wclip.setText(f"{self._sld_wclip.value() / 10.0:.1f}%")
        self._lbl_temp.setText(f"{self._sld_temp.value() / 2.0:+.1f}")
        self._lbl_tint.setText(f"{self._sld_tint.value() / 2.0:+.1f}")
        self._lbl_sat.setText(f"{self._sld_sat.value() / 100.0:.2f}")
        self._lbl_sharp.setText(f"{self._sld_sharp.value() / 100.0:.2f}")
        self._lbl_ir_sens.setText(f"{self._sld_ir_sens.value() / 100.0:.2f}")
        if hasattr(self, "_lbl_lab_look_strength") and hasattr(self, "_sld_lab_look_strength"):
            self._lbl_lab_look_strength.setText(f"{self._sld_lab_look_strength.value()}%")

    def _read_params_from_controls(self) -> RenderParams:
        extra_sp = self._spectral_ui_fields(base_override=self._cut_spectral_base_override)
        if hasattr(self, "_combo_lab_look") and hasattr(self, "_sld_lab_look_strength"):
            extra_sp["lab_look"] = str(self._combo_lab_look.currentData() or "none")
            extra_sp["lab_look_strength"] = self._sld_lab_look_strength.value() / 100.0
        return RenderParams(
            film_type=str(self._combo_film_type.currentData()),
            exposure_ev=self._sld_ev.value() / 100.0,
            contrast=self._sld_con.value() / 100.0,
            black_clip_pct=self._sld_bclip.value() / 10.0,
            white_clip_pct=self._sld_wclip.value() / 10.0,
            temperature=self._sld_temp.value() / 2.0,
            tint=self._sld_tint.value() / 2.0,
            saturation=self._sld_sat.value() / 100.0,
            sharpness=self._sld_sharp.value() / 100.0,
            ir_dust_removal=self._chk_ir_remove.isChecked(),
            ir_sensitivity=self._sld_ir_sens.value() / 100.0,
            rotation_deg=int(self._combo_rot.currentData()),
            flip_horizontal=self._chk_flip.isChecked(),
            cmy_c=self._cmy_c,
            cmy_m=self._cmy_m,
            cmy_y=self._cmy_y,
            cmy_d=self._cmy_d,
            **extra_sp,
        )

    def _on_film_type_changed(self, source_combo: Optional[QComboBox] = None) -> None:
        if self._updating_controls:
            return
        src = source_combo or self._combo_film_type
        new_type = str(src.currentData())

        self._updating_controls = True
        try:
            other = self._combo_film_type_main if src is self._combo_film_type else self._combo_film_type
            oi = other.findData(new_type)
            if oi >= 0:
                other.setCurrentIndex(oi)

            if new_type != self._last_film_type:
                prev_type = self._last_film_type
                self._last_film_type = new_type
                if new_type == "bw_negative":
                    self._chk_ir_remove.setChecked(False)
                    self._chk_ir_scan.setChecked(False)
                    self._log("[안내] 흑백(B&W) 선택 → 스캔 IR 채널 및 IR 먼지 복구를 자동으로 껐습니다.")
                elif prev_type == "bw_negative":
                    self._chk_ir_remove.setChecked(True)
                    self._chk_ir_scan.setChecked(True)
                    self._log("[안내] 컬러/슬라이드 선택 → 스캔 IR 채널 및 IR 먼지 복구를 자동으로 켰습니다.")
                if _is_positive_film(new_type):
                    self._saved_frame_ae = False
                elif _is_positive_film(prev_type):
                    self._saved_frame_ae = True
        finally:
            self._updating_controls = False

        self._update_frame_ae_ui()
        self._sync_film_type_ui(new_type)
        if _is_positive_film(new_type):
            # Ensure unvisited cuts on a slide strip never keep stale C-41 negative film_type.
            self._default_params = replace(self._default_params, film_type=new_type)
            for k, fp in list(self._frame_params.items()):
                if not _is_positive_film(fp.film_type):
                    self._frame_params[k] = replace(fp, film_type=new_type)
        self._on_dev_param_changed()
        self._render_strip_overview()

    def _commit_dev_controls(self) -> None:
        self._refresh_slider_labels()
        params = self._read_params_from_controls()
        fidx = self._combo_dev_frame.currentData()
        if fidx is not None:
            self._frame_params[fidx] = params
            self._default_params = replace(
                self._default_params,
                film_type=params.film_type,
                ir_dust_removal=params.ir_dust_removal,
                ir_sensitivity=params.ir_sensitivity,
            )
        else:
            self._default_params = params
        self._refresh_frame_list(update_overlays=True)

    def _on_dev_slider_moved(self) -> None:
        if self._updating_controls:
            return
        self._commit_dev_controls()
        self._preview_debounce_timer.start()

    def _on_dev_param_changed(self) -> None:
        if self._updating_controls:
            return
        self._preview_debounce_timer.stop()
        self._commit_dev_controls()
        self._update_develop_preview()

    def _get_preview_proxy(self, fidx: int, res: ScanResult) -> tuple[np.ndarray, Optional[np.ndarray], int]:
        cached = self._preview_proxies.get(fidx)
        if cached is not None:
            return cached
        raw_rgb, raw_ir = _orient_scan_landscape(res)
        h, w = raw_rgb.shape[:2]
        max_dim = max(h, w)
        if max_dim > 1400:
            scale = 1400.0 / float(max_dim)
            nw = max(1, int(round(w * scale)))
            nh = max(1, int(round(h * scale)))
            p_rgb = cv2.resize(raw_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
            p_ir = cv2.resize(raw_ir, (nw, nh), interpolation=cv2.INTER_AREA) if raw_ir is not None else None
            proxy_dpi = max(1, int(round(res.dpi * 1400.0 / float(max_dim))))
        else:
            p_rgb = raw_rgb
            p_ir = raw_ir
            proxy_dpi = int(res.dpi)
        self._preview_proxies[fidx] = (p_rgb, p_ir, proxy_dpi)
        return p_rgb, p_ir, proxy_dpi

    def _apply_dev_preview_pixmap(self) -> None:
        if self._last_dev_pixmap is None or self._last_dev_pixmap.isNull():
            return
        if self._btn_zoom_100.isChecked():
            self._preview_scroll.setWidgetResizable(False)
            self._preview_label.setPixmap(self._last_dev_pixmap)
            self._preview_label.resize(self._last_dev_pixmap.size())
            return
        self._preview_scroll.setWidgetResizable(True)
        target_w = max(420, self._preview_scroll.viewport().width() - 24)
        target_h = max(320, self._preview_scroll.viewport().height() - 24)
        self._preview_label.setPixmap(
            self._last_dev_pixmap.scaled(target_w, target_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )

    def _on_dev_image_hovered(self, x: int, y: int) -> None:
        self._lbl_dev_cursor.setText(f"X: {x}, Y: {y} px")

    def _on_dev_image_left(self) -> None:
        self._lbl_dev_cursor.setText("좌표: -")

    def _apply_preview_display(
        self,
        fidx: int,
        res: ScanResult,
        params: RenderParams,
        disp_u8: np.ndarray,
        ir_state_label: str,
        is_grayscale: bool,
        icc_applied: bool = True,
    ) -> None:
        self._histogram.set_image(disp_u8, is_grayscale=is_grayscale)
        orig_w, orig_h = res.height_px, res.width_px
        if (params.rotation_deg % 180) == 90:
            orig_w, orig_h = orig_h, orig_w
        self._preview_label.set_source_size(orig_w, orig_h)
        self._last_dev_pixmap = _np_to_pixmap(disp_u8)
        self._apply_dev_preview_pixmap()
        ms_tag = f" · {res.multisampling}x" if getattr(res, "multisampling", 1) > 1 else ""
        dual_tag = (
            f" · 듀얼 노출 (+{float(getattr(res, 'dual_exposure_ev', 0.0) or 0.0):.1f} EV)"
            if getattr(res, "dual_exposure", False)
            else ""
        )
        pano_tag = f" · 파노라마 {res.tile_count}타일" if getattr(res, "tile_count", 1) > 1 else ""
        lock_tag = " · 스트립 컬러,노출 잠금" if params.locked_calibration is not None else ""
        preview_tag = " · [빠른 프리뷰 · 미저장]" if fidx in self._preview_only_frames else ""
        icc_path = getattr(params, "icc_profile_path", None) if icc_applied else None
        icc_space = getattr(params, "icc_output_space", None) or "sRGB"
        icc_tag = f" · ICC ({Path(str(icc_path)).name} -> {icc_space})" if icc_path else ""
        self._lbl_dev_meta.setText(
            f"F{fidx} · {orig_w}x{orig_h} px · {res.dpi} DPI · {res.bit_depth}-bit{ms_tag}{dual_tag}{pano_tag} · {ir_state_label}{lock_tag}{icc_tag}{preview_tag}"
        )
        self._lbl_dev_meta.setToolTip(self._lbl_dev_meta.text())
        if ">22%" in ir_state_label:
            self._lbl_dev_meta.setStyleSheet("color: #fbbf24; font-weight: bold; padding: 1px 4px;")
            self._lbl_progress.setText(
                "IR 과검출(>22%)로 안전장치가 작동해 마스크가 생략되었습니다. IR 민감도를 낮춰 주세요."
            )
        else:
            self._lbl_dev_meta.setStyleSheet("color: #94a3b8; padding: 1px 4px;")

    def _on_preview_ready(self, gen: int, result: dict[str, Any]) -> None:
        if result.get("error"):
            if gen == self._preview_gen:
                self._log(f"[프리뷰 오류] {result['error']}")
            return
        fidx = result.get("fidx")
        if fidx is None or fidx not in self._scanned_frames:
            return
        if result.get("scan_gen") != self._frame_scan_gen.get(fidx, 0):
            return

        analysis_entry = result.get("analysis_entry")
        analysis_key = result.get("analysis_key")
        if analysis_entry is not None and analysis_key is not None:
            self._ir_analysis_cache[analysis_key] = analysis_entry
            self._ir_analysis_cache.move_to_end(analysis_key)
            def _est_bytes(entry: dict[str, Any]) -> int:
                d = entry.get("D_rgb")
                return int(getattr(d, "nbytes", 0)) * 22 // 10 if d is not None else 0
            max_cache_bytes = 1_800_000_000
            while (
                len(self._ir_analysis_cache) > self._ir_analysis_cache_max
                or (
                    len(self._ir_analysis_cache) > 1
                    and sum(_est_bytes(v) for v in self._ir_analysis_cache.values()) > max_cache_bytes
                )
            ):
                self._ir_analysis_cache.popitem(last=False)
            if gen != self._preview_gen:
                self._preview_worker.inject_cached_analysis(analysis_key, analysis_entry)

        cache_entry = result.get("cache_entry")
        cache_key = result.get("cache_key")
        if cache_entry is not None and cache_key is not None:
            self._ir_proxy_cache[cache_key] = cache_entry
            self._ir_proxy_cache.move_to_end(cache_key)
            while len(self._ir_proxy_cache) > self._ir_proxy_cache_max:
                self._ir_proxy_cache.popitem(last=False)

        if gen != self._preview_gen:
            return

        res = self._scanned_frames[fidx]
        icc_applied = (result.get("mode", 0) == 0) and (not bool(result.get("compare_orig", False)))
        self._update_spectral_diag_label(result.get("spectral_diag"))
        self._apply_preview_display(
            fidx=fidx,
            res=res,
            params=result["params"],
            disp_u8=result["disp_u8"],
            ir_state_label=result["ir_label"],
            is_grayscale=bool(result["is_grayscale"]),
            icc_applied=icc_applied,
        )

    def _update_develop_preview(self) -> None:
        self._preview_gen += 1
        gen = self._preview_gen
        fidx = self._combo_dev_frame.currentData()
        if fidx is None or fidx not in self._scanned_frames:
            self._preview_worker.clear_pending()
            self._last_dev_pixmap = None
            self._preview_scroll.setWidgetResizable(True)
            self._preview_label.set_source_size(0, 0)
            self._lbl_dev_cursor.setText("좌표: -")
            self._histogram.set_image(None)
            return
        res = self._scanned_frames[fidx]
        params = self._effective_frame_params(self._frame_params.get(fidx, self._default_params), res=res)
        proxy_rgb, proxy_ir, proxy_dpi = self._get_preview_proxy(fidx, res)
        scan_gen = self._frame_scan_gen.get(fidx, 0)
        analysis_key = (fidx, scan_gen, params.film_type)
        lock = params.locked_calibration
        has_locked_neg = (
            params.film_type == "color_negative"
            and isinstance(lock, dict)
            and str(lock.get("film_type", "")) == "color_negative"
        )
        is_spectral_neg = (
            params.film_type == "color_negative"
            and getattr(params, "develop_engine", "classic") == "spectral"
        )
        cache_key = (
            fidx,
            scan_gen,
            params.film_type,
            int(round(params.ir_sensitivity * 100)),
            1 if (is_spectral_neg or has_locked_neg) else 0,
        )

        mode = self._combo_view_mode.currentIndex()
        self._btn_compare_orig.setEnabled(mode == 0)
        if mode == 0:
            compare_orig = self._btn_compare_orig.isChecked()
            need_ir = (
                (not compare_orig)
                and params.ir_dust_removal
                and (proxy_ir is not None)
                and (params.film_type != "bw_negative")
            )
            cached_entry = None
            cached_analysis = None
            full_rgb = None
            full_ir = None
            if need_ir:
                cached_entry = self._ir_proxy_cache.get(cache_key)
                if cached_entry is not None:
                    self._ir_proxy_cache.move_to_end(cache_key)
                else:
                    cached_analysis = self._ir_analysis_cache.get(analysis_key)
                    if cached_analysis is not None:
                        self._ir_analysis_cache.move_to_end(analysis_key)
                    else:
                        full_rgb, full_ir = _orient_scan_landscape(res)
            self._preview_worker.submit(
                gen,
                {
                    "fidx": fidx,
                    "scan_gen": scan_gen,
                    "mode": 0,
                    "params": replace(params),
                    "proxy_rgb": proxy_rgb,
                    "proxy_ir": proxy_ir,
                    "proxy_dpi": proxy_dpi,
                    "compare_orig": compare_orig,
                    "need_ir_compute": need_ir and cached_entry is None,
                    "cached_entry": cached_entry,
                    "cache_key": cache_key,
                    "analysis_key": analysis_key,
                    "cached_analysis": cached_analysis,
                    "full_rgb": full_rgb,
                    "full_ir": full_ir,
                    "full_dpi": int(res.dpi),
                },
            )
            return

        if mode == 1:
            self._preview_worker.clear_pending()
            raw8 = (proxy_rgb >> 8).astype(np.uint8) if proxy_rgb.dtype == np.uint16 else proxy_rgb
            disp_u8 = _apply_orientation_u8(raw8, params.rotation_deg, params.flip_horizontal)
            self._apply_preview_display(
                fidx=fidx,
                res=res,
                params=params,
                disp_u8=disp_u8,
                ir_state_label="원본 포지티브" if _is_positive_film(params.film_type) else "원본 네거티브",
                is_grayscale=False,
                icc_applied=False,
            )
            return

        # Mode 2: IR dust mask
        if proxy_ir is None:
            self._preview_worker.clear_pending()
            self._last_dev_pixmap = None
            self._preview_scroll.setWidgetResizable(True)
            self._preview_label.set_source_size(0, 0)
            self._lbl_dev_cursor.setText("좌표: -")
            self._preview_label.setPixmap(QPixmap())
            self._preview_label.setText("이 스캔에는 적외선(IR) 채널 데이터가 없습니다.")
            self._lbl_dev_meta.setText(f"F{fidx} · IR 데이터 없음")
            self._histogram.set_image(None)
            return

        if not params.ir_dust_removal:
            self._preview_worker.clear_pending()
            ir_u8 = _ir_to_u8_gray(proxy_ir, proxy_ir.dtype == np.uint16)
            disp_u8 = _render_mode2_overlay(ir_u8, None, params.rotation_deg, params.flip_horizontal)
            self._apply_preview_display(
                fidx=fidx,
                res=res,
                params=params,
                disp_u8=disp_u8,
                ir_state_label="IR 보정 OFF (원본 IR)",
                is_grayscale=True,
                icc_applied=False,
            )
            return

        if params.film_type == "bw_negative":
            self._preview_worker.clear_pending()
            ir_u8 = _ir_to_u8_gray(proxy_ir, proxy_ir.dtype == np.uint16)
            disp_u8 = _render_mode2_overlay(ir_u8, None, params.rotation_deg, params.flip_horizontal)
            self._apply_preview_display(
                fidx=fidx,
                res=res,
                params=params,
                disp_u8=disp_u8,
                ir_state_label="IR 마스크 (생략: bw_negative)",
                is_grayscale=True,
                icc_applied=False,
            )
            return

        cached_entry = self._ir_proxy_cache.get(cache_key)
        if cached_entry is not None:
            self._preview_worker.clear_pending()
            self._ir_proxy_cache.move_to_end(cache_key)
            disp_u8 = _render_mode2_overlay(
                cached_entry["ir_aligned_u8"],
                cached_entry["defect_mask"],
                params.rotation_deg,
                params.flip_horizontal,
            )
            ir_label = _format_mode2_ir_label(cached_entry["defect_mask"], cached_entry.get("diag"))
            self._apply_preview_display(
                fidx=fidx,
                res=res,
                params=params,
                disp_u8=disp_u8,
                ir_state_label=ir_label,
                is_grayscale=True,
                icc_applied=False,
            )
            return

        cached_analysis = self._ir_analysis_cache.get(analysis_key)
        if cached_analysis is not None:
            self._ir_analysis_cache.move_to_end(analysis_key)
            full_rgb, full_ir = None, None
        else:
            full_rgb, full_ir = _orient_scan_landscape(res)

        self._preview_worker.submit(
            gen,
            {
                "fidx": fidx,
                "scan_gen": scan_gen,
                "mode": 2,
                "params": replace(params),
                "proxy_rgb": proxy_rgb,
                "proxy_ir": proxy_ir,
                "proxy_dpi": proxy_dpi,
                "compare_orig": False,
                "need_ir_compute": True,
                "cached_entry": None,
                "cache_key": cache_key,
                "analysis_key": analysis_key,
                "cached_analysis": cached_analysis,
                "full_rgb": full_rgb,
                "full_ir": full_ir,
                "full_dpi": int(res.dpi),
            },
        )

    def _on_apply_params_all(self) -> None:
        cur = self._read_params_from_controls()
        all_indices = set(self._scanned_frames.keys()) | {f.index for f in self._strip_canvas.frames}
        for fidx in all_indices:
            self._frame_params[fidx] = replace(cur)
        self._default_params = cur
        self._refresh_frame_list(update_overlays=True)
        self._log("현재 보정 파라미터를 모든 프레임에 일괄 적용했습니다.")

    def _on_reset_sliders(self) -> None:
        """Reset ONLY the 8 develop sliders on the active frame (or default params), preserving all other settings."""
        self._preview_debounce_timer.stop()
        base = RenderParams()
        fidx = self._combo_dev_frame.currentData()
        cur = self._frame_params.get(fidx, self._default_params) if fidx is not None else self._default_params
        updated = replace(
            cur,
            exposure_ev=base.exposure_ev,
            contrast=base.contrast,
            black_clip_pct=base.black_clip_pct,
            white_clip_pct=base.white_clip_pct,
            temperature=base.temperature,
            tint=base.tint,
            saturation=base.saturation,
            sharpness=base.sharpness,
        )
        if fidx is not None:
            self._frame_params[fidx] = updated
        else:
            self._default_params = updated
        self._updating_controls = True
        try:
            self._sld_ev.setValue(int(round(updated.exposure_ev * 100)))
            self._sld_con.setValue(int(round(updated.contrast * 100)))
            self._sld_bclip.setValue(int(round(updated.black_clip_pct * 10)))
            self._sld_wclip.setValue(int(round(updated.white_clip_pct * 10)))
            self._sld_temp.setValue(int(round(updated.temperature * 2.0)))
            self._sld_tint.setValue(int(round(updated.tint * 2.0)))
            self._sld_sat.setValue(int(round(updated.saturation * 100)))
            self._sld_sharp.setValue(int(round(updated.sharpness * 100)))
            self._refresh_slider_labels()
        finally:
            self._updating_controls = False
        self._update_develop_preview()
        self._refresh_frame_list(update_overlays=True)

    def _on_reset_params(self) -> None:
        self._preview_debounce_timer.stop()
        cur_ft = self._active_film_type()
        ir_default = cur_ft != "bw_negative"
        fresh = RenderParams(
            film_type=cur_ft,
            ir_dust_removal=ir_default,
            slide_auto_levels=(False if _is_positive_film(cur_ft) else RenderParams().slide_auto_levels),
        )
        fidx = self._combo_dev_frame.currentData()
        if fidx is not None:
            self._frame_params[fidx] = fresh
        self._default_params = fresh
        self._last_film_type = cur_ft
        self._chk_ir_scan.setChecked(ir_default)
        self._saved_frame_ae = not _is_positive_film(cur_ft)
        self._update_frame_ae_ui()
        self._sync_dev_controls_from_params(fresh)
        self._update_develop_preview()
        self._refresh_frame_list(update_overlays=False)
        self._render_strip_overview()

    def _on_browse_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "스캔 저장 폴더 선택", self._edit_out_dir.text())
        if chosen:
            self._edit_out_dir.setText(chosen)

    def _on_open_output_dir(self) -> None:
        out_dir = Path(self._edit_out_dir.text().strip() or self._output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(out_dir)))

    def _update_jpg_quality_enabled(self) -> None:
        fmt = str(self._combo_format.currentData())
        self._spin_jpg_quality.setEnabled(fmt in ("jpg", "both", "linear_both"))

    def _on_start_num_changed(self, val: int) -> None:
        self._settings.setValue("export/start_num", int(val))

    def _increment_sequential_start_num(self, count: int) -> int:
        """Increment the export start number setting by count of successfully scanned frames."""
        if count <= 0:
            return int(self._spin_start_num.value())
        curr = int(self._spin_start_num.value())
        new_val = min(self._spin_start_num.maximum(), curr + count)
        self._spin_start_num.setValue(new_val)
        self._settings.setValue("export/start_num", new_val)
        self._log(f"파일 시작 번호 자동 갱신: {curr} -> {new_val} (+{count})")
        return new_val

    def _export_frame(self, frame_index: int, res: ScanResult) -> list[str]:
        params = self._effective_frame_params(self._frame_params.get(frame_index, self._default_params), res=res)
        start_num = self._frame_start_nums.get(frame_index, int(self._spin_start_num.value()))
        return _export_scan_result(
            res=res,
            params=params,
            out_dir=Path(self._edit_out_dir.text().strip() or self._output_dir),
            prefix=self._edit_prefix.text().strip() or "film_roll",
            fmt=str(self._combo_format.currentData()),
            start_num=start_num,
            prevent_overwrite=self._chk_prevent_overwrite.isChecked(),
            jpeg_quality=int(self._spin_jpg_quality.value()),
            frame_index=frame_index,
            dump_raw_ir=self._chk_dump_raw_ir.isChecked(),
        )

    def _on_save_current_frame(self) -> None:
        fidx = self._combo_dev_frame.currentData()
        if fidx is None or fidx not in self._scanned_frames:
            QMessageBox.information(self, "저장 불가", "먼저 프레임을 스캔해 주세요.")
            return
        saved = self._export_frame(fidx, self._scanned_frames[fidx])
        self._log(f"F{fidx} 수동 저장 완료 -> {self._edit_out_dir.text()} ({', '.join(saved)})")
        QMessageBox.information(self, "저장 완료", f"저장 완료:\n" + "\n".join(saved))

    def _on_save_all_frames(self) -> None:
        if not self._scanned_frames:
            QMessageBox.information(self, "저장 불가", "먼저 프레임을 스캔해 주세요.")
            return
        exportable = [fidx for fidx in sorted(self._scanned_frames) if fidx not in self._preview_only_frames]
        if not exportable:
            QMessageBox.information(
                self,
                "저장 불가",
                "일괄 저장할 고해상도 스캔 프레임이 없습니다.\n(빠른 프리뷰 프레임은 일괄 저장에서 제외됩니다.)",
            )
            return
        all_saved: list[str] = []
        for fidx in exportable:
            saved = self._export_frame(fidx, self._scanned_frames[fidx])
            all_saved.extend(saved)
        self._log(f"스캔된 {len(exportable)}컷 일괄 저장 완료 -> {self._edit_out_dir.text()} ({len(all_saved)}개 파일)")
        QMessageBox.information(self, "일괄 저장 완료", f"{len(all_saved)}개 파일 저장 완료:\n" + "\n".join(all_saved))

    # --- Settings Persistence & Lifecycle ---

    def _load_settings(self) -> None:
        s = self._settings
        out_dir = s.value("export/output_dir", type=str)
        if out_dir:
            self._edit_out_dir.setText(out_dir)
        prefix = s.value("export/prefix", type=str)
        if prefix:
            self._edit_prefix.setText(prefix)
        fmt = s.value("export/format", type=str)
        if fmt:
            fi = self._combo_format.findData(fmt)
            if fi >= 0:
                self._combo_format.setCurrentIndex(fi)
        self._update_jpg_quality_enabled()
        if s.contains("export/jpeg_quality"):
            q = max(1, min(100, int(s.value("export/jpeg_quality", 100, type=int))))
            self._spin_jpg_quality.setValue(q)
        if s.contains("export/auto_save"):
            self._chk_auto_save.setChecked(s.value("export/auto_save", True, type=bool))
        if s.contains("export/start_num"):
            self._spin_start_num.setValue(max(1, int(s.value("export/start_num", 1, type=int))))
        if s.contains("export/prevent_overwrite"):
            self._chk_prevent_overwrite.setChecked(s.value("export/prevent_overwrite", True, type=bool))
        if s.contains("export/dump_raw_ir"):
            self._chk_dump_raw_ir.setChecked(s.value("export/dump_raw_ir", False, type=bool))

        if s.contains("scan/dpi"):
            di = self._combo_dpi.findData(int(s.value("scan/dpi", 2000, type=int)))
            if di >= 0:
                self._combo_dpi.setCurrentIndex(di)
        if s.contains("scan/bit_depth"):
            bi = self._combo_depth.findData(int(s.value("scan/bit_depth", 14, type=int)))
            if bi >= 0:
                self._combo_depth.setCurrentIndex(bi)
        if s.contains("scan/multisampling"):
            ms_saved = int(s.value("scan/multisampling", 1, type=int))
            if ms_saved in (1, 2, 4, 8, 16):
                self._saved_multisampling = ms_saved
        if hasattr(self, "_combo_scan_speed"):
            fast_saved = s.value("scan/ls5000_fast_scan", True, type=bool)
            si = self._combo_scan_speed.findData(bool(fast_saved))
            if si >= 0:
                with QSignalBlocker(self._combo_scan_speed):
                    self._combo_scan_speed.setCurrentIndex(si)
        if hasattr(self, "_combo_ls9000_ccd_mode"):
            ls9000_fast_saved = s.value("scan/ls9000_fast_scan", True, type=bool)
            si9 = self._combo_ls9000_ccd_mode.findData(bool(ls9000_fast_saved))
            if si9 >= 0:
                with QSignalBlocker(self._combo_ls9000_ccd_mode):
                    self._combo_ls9000_ccd_mode.setCurrentIndex(si9)
        if s.contains("scan/include_ir"):
            self._chk_ir_scan.setChecked(s.value("scan/include_ir", True, type=bool))
        af_mode_loaded = "every_cut"
        if s.contains("scan/af_mode"):
            raw_af = str(s.value("scan/af_mode", "every_cut", type=str) or "every_cut")
            if raw_af in ("off", "once_per_holder", "every_cut"):
                af_mode_loaded = raw_af
        elif not s.value("app/af_default_v2", False, type=bool):
            af_mode_loaded = "every_cut"
            s.setValue("app/af_default_v2", True)
        elif s.contains("scan/autofocus"):
            af_mode_loaded = "every_cut" if s.value("scan/autofocus", True, type=bool) else "off"
        af_idx = self._combo_af_mode.findData(af_mode_loaded)
        if af_idx >= 0:
            with QSignalBlocker(self._combo_af_mode):
                self._combo_af_mode.setCurrentIndex(af_idx)
        self._update_af_ui()
        if s.contains("scan/dual_exposure"):
            self._chk_dual_exposure.setChecked(s.value("scan/dual_exposure", False, type=bool))
        if s.contains("scan/dual_exposure_ev"):
            try:
                saved_ev = float(s.value("scan/dual_exposure_ev", 1.5, type=float))
            except Exception:
                saved_ev = 1.5
            ev_idx = next(
                (
                    i
                    for i in range(self._combo_dual_ev.count())
                    if abs(float(self._combo_dual_ev.itemData(i)) - saved_ev) < 1e-3
                ),
                0,
            )
            self._combo_dual_ev.setCurrentIndex(ev_idx)
        self._combo_dual_ev.setEnabled(self._chk_dual_exposure.isChecked() and not self._is_busy)
        self._update_multisampling_ui()
        if s.contains("app/auto_preview"):
            self._chk_auto_preview.setChecked(s.value("app/auto_preview", True, type=bool))
        if s.contains("app/auto_eject"):
            self._chk_auto_eject.setChecked(s.value("app/auto_eject", False, type=bool))
        if s.contains("app/sound_alert"):
            self._chk_sound_alert.setChecked(s.value("app/sound_alert", True, type=bool))

        film_type = s.value("develop/film_type", type=str)
        if film_type in ("color_negative", "bw_negative", "slide_positive"):
            default_ir_rm = False if film_type == "bw_negative" else True
            ir_rm = s.value("develop/ir_dust_removal", default_ir_rm, type=bool)
            self._default_params = replace(self._default_params, film_type=film_type, ir_dust_removal=ir_rm)
        default_frame_ae = not _is_positive_film(self._default_params.film_type)
        if s.contains("scan/use_frame_ae"):
            self._saved_frame_ae = bool(s.value("scan/use_frame_ae", default_frame_ae, type=bool))
        else:
            self._saved_frame_ae = bool(default_frame_ae)

        if not s.value("app/auto_y_cal_default_v2", False, type=bool):
            self._chk_auto_y_cal.setChecked(True)
            s.setValue("app/auto_y_cal_default_v2", True)
            s.setValue("strip/auto_y_calibrate", True)
        elif s.contains("strip/auto_y_calibrate"):
            self._chk_auto_y_cal.setChecked(s.value("strip/auto_y_calibrate", True, type=bool))
        if s.contains("strip/prepend_lead"):
            self._chk_prepend_lead.setChecked(s.value("strip/prepend_lead", False, type=bool))
        if s.contains("strip/safe_slot_preview"):
            self._chk_safe_slot_preview.setChecked(s.value("strip/safe_slot_preview", False, type=bool))
        if s.contains("develop/lock_strip_color"):
            self._set_lock_strip_color_checked(s.value("develop/lock_strip_color", False, type=bool))
        self._update_frame_ae_ui()
        self._sync_persist_strip_lock_ui()
        with QSignalBlocker(self._chk_slide_auto_levels):
            self._chk_slide_auto_levels.setChecked(s.value("develop/slide_auto_levels", False, type=bool))
        with QSignalBlocker(self._chk_icc_embed):
            self._chk_icc_embed.setChecked(s.value("develop/icc_embed_profile", True, type=bool))
        icc_space = s.value("develop/icc_output_space", type=str)
        if icc_space:
            si = self._combo_icc_space.findData(icc_space)
            if si >= 0:
                with QSignalBlocker(self._combo_icc_space):
                    self._combo_icc_space.setCurrentIndex(si)
        icc_path = s.value("develop/icc_profile_path", type=str)
        self._set_icc_profile(icc_path if icc_path and Path(icc_path).is_file() else None, refresh=False)
        for key in s.allKeys():
            if key == self._Y_OFFSET_SCHEMA_KEY:
                continue
            if key.startswith("strip/y_offset_"):
                model_key = key[len("strip/y_offset_") :]
                if model_key:
                    try:
                        self._saved_y_offsets[model_key] = float(s.value(key, 0.0, type=float))
                    except Exception:
                        pass
        try:
            schema_ver = int(s.value(self._Y_OFFSET_SCHEMA_KEY, 1, type=int))
        except Exception:
            schema_ver = 1
        if schema_ver < self._Y_OFFSET_SCHEMA_VERSION:
            if "LS-4000" in self._saved_y_offsets:
                new_ls4000_offset = float(CoolscanScanner.LS4000_Y_OFFSET_MM)
                self._saved_y_offsets["LS-4000"] = new_ls4000_offset
                s.setValue("strip/y_offset_LS-4000", new_ls4000_offset)
            s.setValue(self._Y_OFFSET_SCHEMA_KEY, self._Y_OFFSET_SCHEMA_VERSION)
            s.sync()

        if s.contains("strip/panorama_mode"):
            pano_saved = s.value("strip/panorama_mode", False, type=bool)
            self._chk_panorama_mode.blockSignals(True)
            self._chk_panorama_mode.setChecked(pano_saved)
            self._chk_panorama_mode.blockSignals(False)
        self._sync_panorama_limits()

        has_layout = any(s.contains(k) for k in ("strip/offset", "strip/pitch", "strip/flen", "strip/frame_count"))
        if has_layout:
            if s.contains("strip/offset"):
                self._spin_offset.setValue(float(s.value("strip/offset", 2.5, type=float)))
            if s.contains("strip/pitch"):
                self._spin_pitch.setValue(float(s.value("strip/pitch", 38.0, type=float)))
            if s.contains("strip/flen"):
                saved_flen = float(s.value("strip/flen", 37.84, type=float))
                if not s.value("app/flen_default_v2", False, type=bool):
                    if abs(saved_flen - 36.0) < 0.05:
                        saved_flen = 37.84
                    s.setValue("app/flen_default_v2", True)
                saved_flen = min(saved_flen, self._active_max_frame_length_mm())
                self._spin_flen.blockSignals(True)
                self._spin_flen.setValue(saved_flen)
                self._spin_flen.blockSignals(False)
            saved_count = int(s.value("strip/frame_count", 0, type=int)) if s.contains("strip/frame_count") else None
            self._on_relayout_clicked(count_override=saved_count if (saved_count and saved_count > 0) else None)

        geom = s.value("window/geometry")
        if geom is not None:
            self.restoreGeometry(geom)

    def _save_settings(self) -> None:
        s = self._settings
        s.setValue("export/output_dir", self._edit_out_dir.text().strip() or self._output_dir)
        s.setValue("export/prefix", self._edit_prefix.text().strip() or "film_roll")
        s.setValue("export/format", str(self._combo_format.currentData()))
        s.setValue("export/jpeg_quality", int(self._spin_jpg_quality.value()))
        s.setValue("export/auto_save", self._chk_auto_save.isChecked())
        s.setValue("export/start_num", int(self._spin_start_num.value()))
        s.setValue("export/prevent_overwrite", self._chk_prevent_overwrite.isChecked())
        s.setValue("export/dump_raw_ir", self._chk_dump_raw_ir.isChecked())

        s.setValue("scan/dpi", int(self._combo_dpi.currentData()))
        s.setValue("scan/bit_depth", int(self._combo_depth.currentData()))
        s.setValue("scan/multisampling", int(self._saved_multisampling))
        s.setValue("scan/ls5000_fast_scan", bool(self._is_ls5000_fast_scan_enabled()))
        s.setValue("scan/ls9000_fast_scan", bool(self._is_ls9000_fast_scan_enabled()))
        s.setValue("scan/include_ir", self._chk_ir_scan.isChecked())
        s.setValue("scan/af_mode", self._af_mode())
        s.setValue("scan/autofocus", self._af_mode() != "off")
        s.setValue("scan/use_frame_ae", bool(self._saved_frame_ae))
        s.setValue("scan/dual_exposure", self._chk_dual_exposure.isChecked())
        s.setValue("scan/dual_exposure_ev", float(self._combo_dual_ev.currentData() or 1.5))
        s.setValue("app/auto_preview", self._chk_auto_preview.isChecked())
        s.setValue("app/auto_eject", self._chk_auto_eject.isChecked())
        s.setValue("app/sound_alert", self._chk_sound_alert.isChecked())

        s.setValue("develop/film_type", str(self._combo_film_type.currentData()))
        s.setValue("develop/ir_dust_removal", self._chk_ir_remove.isChecked())
        s.setValue("develop/lock_strip_color", self._chk_lock_strip_color.isChecked())
        s.setValue("develop/slide_auto_levels", self._chk_slide_auto_levels.isChecked())
        s.setValue("develop/icc_profile_path", self._icc_profile_path or "")
        s.setValue("develop/icc_output_space", str(self._combo_icc_space.currentData() or "sRGB"))
        s.setValue("develop/icc_embed_profile", self._chk_icc_embed.isChecked())

        if not self._is_ma21_adapter():
            s.setValue("strip/panorama_mode", self._is_panorama_mode_enabled())
            s.setValue("strip/frame_count", len(self._strip_canvas.frames))
            s.setValue("strip/offset", float(self._spin_offset.value()))
            s.setValue("strip/pitch", float(self._spin_pitch.value()))
            s.setValue("strip/flen", float(self._spin_flen.value()))
        s.setValue("strip/auto_y_calibrate", self._chk_auto_y_cal.isChecked())
        s.setValue("strip/prepend_lead", self._chk_prepend_lead.isChecked())
        s.setValue("strip/safe_slot_preview", self._chk_safe_slot_preview.isChecked())
        s.setValue(self._Y_OFFSET_SCHEMA_KEY, self._Y_OFFSET_SCHEMA_VERSION)
        for model_key, val in self._saved_y_offsets.items():
            s.setValue(f"strip/y_offset_{model_key}", float(val))
        s.setValue("window/geometry", self.saveGeometry())
        s.sync()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Escape:
            if hasattr(self, "_preview_label") and self._preview_label.is_eyedropper_mode():
                self._preview_label.set_eyedropper_mode(False)
                self._on_cut_eyedropper_cancelled()
                event.accept()
                return
            if hasattr(self, "_strip_canvas") and self._strip_canvas.is_eyedropper_mode():
                self._strip_canvas.set_eyedropper_mode(False)
                self._on_strip_eyedropper_cancelled()
                event.accept()
                return
        tab_idx = self._tabs.currentIndex()
        if tab_idx in (0, 1):
            fw = QApplication.focusWidget()
            mods = event.modifiers()
            has_cmd = bool(mods & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier))
            if not has_cmd and not isinstance(fw, (QLineEdit, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QComboBox)):
                key_map = {
                    Qt.Key_7: ("c", -1),
                    Qt.Key_8: ("m", -1),
                    Qt.Key_9: ("y", -1),
                    Qt.Key_4: ("c", 1),
                    Qt.Key_5: ("m", 1),
                    Qt.Key_6: ("y", 1),
                    Qt.Key_1: ("d", -1),
                    Qt.Key_2: ("n", 0),
                    Qt.Key_3: ("d", 1),
                }
                shifted_key_map = {
                    Qt.Key_Ampersand: ("c", -1),     # Shift+7
                    Qt.Key_Asterisk: ("m", -1),      # Shift+8
                    Qt.Key_ParenLeft: ("y", -1),     # Shift+9
                    Qt.Key_Dollar: ("c", 1),         # Shift+4
                    Qt.Key_Percent: ("m", 1),        # Shift+5
                    Qt.Key_AsciiCircum: ("y", 1),    # Shift+6
                    Qt.Key_Exclam: ("d", -1),        # Shift+1
                    Qt.Key_At: ("n", 0),             # Shift+2
                    Qt.Key_NumberSign: ("d", 1),     # Shift+3
                }
                key = event.key()
                is_shift = bool(mods & Qt.ShiftModifier)
                is_keypad = bool(mods & Qt.KeypadModifier)
                hit = key_map.get(key)
                if hit is None and is_shift and not is_keypad:
                    hit = shifted_key_map.get(key)
                if hit is not None:
                    axis, delta = hit
                    step = 5 if is_shift else 1
                    if tab_idx == 0:
                        if axis == "n":
                            self._reset_strip_frame_cmyd()
                        else:
                            self._adjust_strip_frame_cmyd(axis, delta * step)
                    else:
                        if axis == "n":
                            self._reset_noritsu()
                        else:
                            self._adjust_noritsu(axis, delta * step)
                    event.accept()
                    return
        super().keyPressEvent(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._apply_dev_preview_pixmap()

    def closeEvent(self, event) -> None:
        if self._close_pending:
            event.ignore()
            return
        self._poll_timer.stop()
        self._preview_debounce_timer.stop()
        self._save_settings()
        scanner_threads = [
            thread
            for thread in (self._worker, self._poll_worker)
            if thread is not None and thread.isRunning()
        ]
        bg_threads = [
            thread
            for thread in (self._export_worker, self._preview_worker)
            if thread is not None and thread.isRunning()
        ]
        all_running = scanner_threads + bg_threads
        if all_running:
            event.ignore()
            self._close_pending = True
            self._set_busy(True)
            close_msg = "안전 종료 중: 진행 중인 스캔/저장을 마무리하고 있습니다..."
            self._lbl_progress.setText(close_msg)
            self._lbl_progress.setToolTip(close_msg)
            self._log(close_msg)
            for thread in all_running:
                try:
                    thread.finished.connect(self._finish_close_when_idle, Qt.UniqueConnection)
                except TypeError:
                    pass
            for thread in scanner_threads:
                thread.cancel()
            if self._preview_worker is not None and self._preview_worker.isRunning():
                self._preview_worker.stop()
            if not scanner_threads and self._export_worker is not None and self._export_worker.isRunning():
                if not self._export_stop_sent:
                    self._export_stop_sent = True
                    self._export_worker.stop()
            QTimer.singleShot(0, self._finish_close_when_idle)
            return
        try:
            self.real_scanner.close()
        except Exception:
            pass
        super().closeEvent(event)

    def _finish_close_when_idle(self) -> None:
        if not self._close_pending:
            return
        scanner_running = any(
            thread is not None and thread.isRunning()
            for thread in (self._worker, self._poll_worker)
        )
        if scanner_running:
            return
        if self._preview_worker is not None and self._preview_worker.isRunning():
            self._preview_worker.stop()
        if self._export_worker is not None and self._export_worker.isRunning():
            if not self._export_stop_sent:
                self._export_stop_sent = True
                self._export_worker.stop()
            return
        if self._preview_worker is not None and self._preview_worker.isRunning():
            return
        self._close_pending = False
        self._export_stop_sent = False
        QTimer.singleShot(0, self.close)

    def _on_about_clicked(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("정보 / 라이선스 — Scan Studio for coolscan")
        dlg.resize(640, 500)
        dlg.setStyleSheet(DARK_STYLESHEET)

        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)

        browser = QTextBrowser(dlg)
        browser.setOpenExternalLinks(True)
        browser.setStyleSheet(
            "QTextBrowser { background-color: #111419; border: 1px solid #2e3645; "
            "border-radius: 6px; padding: 12px; color: #e6ebf2; font-size: 12px; }"
        )
        browser.setHtml(
            f"""
            <h2 style="margin-top:0; color:#93c5fd;">Scan Studio for coolscan <span style="font-size:13px; color:#9ca7b8;">v{__version__}</span></h2>
            <p><b>Supported Verified Scanners:</b><br>
            • Coolscan V ED (LS-50 · USB)<br>
            • Super Coolscan 5000 ED (LS-5000 · USB)<br>
            • Coolscan 4000 ED (LS-4000 · FireWire)<br>
            • Super Coolscan 9000 ED (LS-9000 · FireWire)<br>
            • SA-21 / FH-869S · FH-869G · FH-869GR · FH-835S · FH-835M</p>

            <p><b>Copyright &amp; License:</b><br>
            Copyright (C) 2026 presstheshutter<br>
            License: GNU General Public License v3.0 or later (<code>GPL-3.0-or-later</code>)</p>

            <hr style="border: 0; border-top: 1px solid #2b3240;">
            <h3 style="color:#93c5fd;">Independent Project &amp; Trademark Disclaimer</h3>
            <p>This software is an independent open-source project and is not affiliated with,
            sponsored by, or endorsed by any scanner manufacturer. All product designations and
            model names belong to their respective owners and are used solely for hardware
            compatibility identification.</p>

            <hr style="border: 0; border-top: 1px solid #2b3240;">
            <h3 style="color:#93c5fd;">Third-Party Open-Source Notices</h3>
            <ul>
              <li><b>PyQt5 / Qt 5</b> — GPL v3 / LGPL v3</li>
              <li><b>NumPy</b> — BSD-3-Clause</li>
              <li><b>OpenCV (opencv-python)</b> — Apache 2.0</li>
              <li><b>Pillow</b> — MIT-CMU</li>
              <li><b>PyUSB / libusb</b> — BSD-3-Clause / LGPL-2.1 (macOS / Linux USB transport)</li>
              <li><b>SANE Project</b> — Protocol reference acknowledgement (GPL v2+ / SANE exception)</li>
            </ul>
            <p style="color:#9ca7b8;">전체 라이선스 및 고지 문서는 배포 패키지의 <code>LICENSE</code>, <code>NOTICE</code>, <code>THIRD_PARTY_LICENSES.md</code> 파일을 참고하세요.</p>

            <hr style="border: 0; border-top: 1px solid #2b3240;">
            <h3 style="color:#93c5fd;">Support &amp; Community</h3>
            <p>
              • <b>Repository &amp; Releases:</b> <a href="https://github.com/presstheshutter/scan-studio-for-coolscan" style="color:#93c5fd;">github.com/presstheshutter/scan-studio-for-coolscan</a><br>
              • <b>Bug Reports (GitHub Issues):</b> <a href="https://github.com/presstheshutter/scan-studio-for-coolscan/issues" style="color:#93c5fd;">github.com/presstheshutter/scan-studio-for-coolscan/issues</a><br>
              • <b>Voluntary Tip (Ko-fi):</b> <a href="https://ko-fi.com/presstheshutter" style="color:#93c5fd;">ko-fi.com/presstheshutter</a>
            </p>
            <p style="color:#9ca7b8;">
              This is a spare-time solo open-source project provided AS-IS under GPL-3.0 without warranty or 1:1 support.
              (여가 시간에 유지보수하는 1인 오픈소스 프로젝트이며 무보증·AS-IS로 제공됩니다.)
            </p>
            """
        )
        lay.addWidget(browser, stretch=1)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_close = QPushButton("닫기")
        btn_close.setMinimumWidth(90)
        btn_close.clicked.connect(dlg.accept)
        btn_row.addWidget(btn_close)
        lay.addLayout(btn_row)

        dlg.exec_()
