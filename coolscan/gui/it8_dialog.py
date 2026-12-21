# SPDX-License-Identifier: GPL-3.0-or-later
"""IT8.7/1 calibration dialog: interactive corner canvas, reference loading and ICC v2 generation.

Model- and adapter-agnostic (MA-21 slide mount today, reusable on any 35mm/medium-format holder).
All heavy lifting lives in :mod:`coolscan.it8_calibration`; this module only provides the UI.
"""
from __future__ import annotations

import inspect
import logging
import re
import urllib.parse
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, QThread, QUrl, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QDesktopServices, QFont, QImage, QPainter, QPen, QPixmap, QPolygonF
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from .. import it8_calibration as it8

logger = logging.getLogger(__name__)

_SAMPLE_MARGIN = 0.30
_PREVIEW_MAX_DIM = 1600
_HANDLE_COLORS = ("#ef4444", "#22c55e", "#3b82f6", "#f59e0b")
# Corner handles follow the 22×12 color-patch grid rectangle: A01 (TL), A22 (TR), L22 (BR), L01 (BL).
# The 24-step grayscale wedge (GS0..GS23, 2 rows tall, overhanging 1 col left/right) is projected below row L.
_HANDLE_LABELS = ("A01", "A22", "L22", "L01")
_DEFAULT_GAP = float(getattr(it8, "IT8_GAP_ROW_UNITS", 1.10))
_TARGET_CODE_EXAMPLES = "예: E150208, F3100405, K3061212, A210415"


def _default_gap() -> float:
    return float(getattr(it8, "IT8_GAP_ROW_UNITS", 1.10))


def _patch_boxes(gap_row_units: float) -> dict[str, tuple[float, float, float, float]]:
    return it8.get_it8_patch_boxes_norm(gap_row_units=gap_row_units)


def _call_detect_target_code(
    rgb: np.ndarray,
    corners_xy: Optional[np.ndarray],
    gap_row_units: float,
) -> Optional[str]:
    fn = it8.detect_it8_target_code
    try:
        sig = inspect.signature(fn)
        accepts_gap = "gap_row_units" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        accepts_gap = True
    if accepts_gap:
        return fn(rgb, corners_xy=corners_xy, gap_row_units=gap_row_units)
    return fn(rgb, corners_xy=corners_xy)


# Keep running reference-download threads alive after their dialog closed.
_ORPHAN_WORKERS: list[QThread] = []


def _to_preview_u8(rgb: np.ndarray, max_dim: int = _PREVIEW_MAX_DIM) -> np.ndarray:
    """Gamma-lifted 8-bit preview so dark IT8 patches stay visible on linear scans."""
    h, w = rgb.shape[:2]
    s = min(1.0, float(max_dim) / float(max(h, w)))
    small = rgb
    if s < 1.0:
        small = cv2.resize(rgb, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    if small.dtype == np.uint16:
        scale = 65535.0
    elif small.dtype == np.uint8:
        scale = 255.0
    else:
        scale = float(max(1.0, float(np.max(small)))) if small.size else 1.0
    f = np.clip(small.astype(np.float32) / np.float32(scale), 0.0, 1.0) ** np.float32(1.0 / 2.2)
    return np.ascontiguousarray((f * 255.0 + 0.5).astype(np.uint8))


def _read_image_rgb(path: str) -> Optional[np.ndarray]:
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.shape[2] == 4:
        img = img[..., :3]
    return np.ascontiguousarray(img[..., ::-1])


class IT8CornerCanvas(QWidget):
    """Gamma-lifted target preview with 4 draggable corner handles and projected patch sampling boxes."""

    cornersChanged = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(560, 400)
        self.setMouseTracking(True)
        self._pix: Optional[QPixmap] = None
        self._img_buf: Optional[np.ndarray] = None
        self._full_w = 0
        self._full_h = 0
        self._corners = np.zeros((4, 2), dtype=np.float64)
        self._drag = -1
        self._box_ids: list[str] = []
        self._box_pts = np.zeros((0, 4, 2), dtype=np.float32)
        self._show_boxes = True
        self._gap_row_units = _default_gap()

    # -- data --
    def has_image(self) -> bool:
        return self._pix is not None

    def set_image(self, rgb: Optional[np.ndarray]) -> None:
        if rgb is None or rgb.size == 0:
            self._pix = None
            self._img_buf = None
            self._full_w = self._full_h = 0
        else:
            self._full_h, self._full_w = int(rgb.shape[0]), int(rgb.shape[1])
            prev = _to_preview_u8(rgb)
            self._img_buf = prev
            ph, pw = prev.shape[:2]
            self._pix = QPixmap.fromImage(QImage(prev.data, pw, ph, pw * 3, QImage.Format_RGB888).copy())
        self.update()

    def set_corners(self, corners: np.ndarray) -> None:
        self._corners = np.asarray(corners, dtype=np.float64).reshape(4, 2).copy()
        self.update()

    def corners(self) -> np.ndarray:
        return self._corners.copy()

    def default_corners(self) -> np.ndarray:
        """Initial 22×12 color-grid rectangle [A01, A22, L22, L01], leaving margin for the GS0..GS23 wedge."""
        w, h = float(self._full_w), float(self._full_h)
        return np.array([[0.12 * w, 0.10 * h], [0.88 * w, 0.10 * h], [0.88 * w, 0.68 * h], [0.12 * w, 0.68 * h]])

    def set_boxes(self, boxes: dict[str, tuple[float, float, float, float]]) -> None:
        ids = list(boxes.keys())
        pts = np.zeros((len(ids), 4, 2), dtype=np.float32)
        for i, pid in enumerate(ids):
            u0, v0, u1, v1 = boxes[pid]
            pts[i] = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]]
        self._box_ids = ids
        self._box_pts = pts
        self.update()

    def gap_row_units(self) -> float:
        return float(self._gap_row_units)

    def set_gap_row_units(self, val: float) -> None:
        """Grayscale-wedge gap (in patch-row units): rebuild the projected sampling boxes live."""
        self._gap_row_units = max(0.0, min(2.0, float(val)))
        try:
            self.set_boxes(_patch_boxes(self._gap_row_units))
        except Exception:
            self.update()

    def set_show_boxes(self, show: bool) -> None:
        self._show_boxes = bool(show)
        self.update()

    # -- geometry --
    def _view_rect(self) -> QRectF:
        if self._pix is None or self._full_w <= 0:
            return QRectF(0, 0, 0, 0)
        avail_w, avail_h = max(1.0, self.width() - 16.0), max(1.0, self.height() - 16.0)
        s = min(avail_w / self._full_w, avail_h / self._full_h)
        w, h = self._full_w * s, self._full_h * s
        return QRectF((self.width() - w) / 2.0, (self.height() - h) / 2.0, w, h)

    def _to_widget(self, x: float, y: float) -> QPointF:
        r = self._view_rect()
        return QPointF(r.left() + x / max(1, self._full_w) * r.width(), r.top() + y / max(1, self._full_h) * r.height())

    def _to_image(self, pt: QPointF) -> tuple[float, float]:
        r = self._view_rect()
        x = (pt.x() - r.left()) / max(1e-6, r.width()) * self._full_w
        y = (pt.y() - r.top()) / max(1e-6, r.height()) * self._full_h
        return min(max(0.0, x), float(self._full_w)), min(max(0.0, y), float(self._full_h))

    # -- painting --
    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor("#101318"))
        if self._pix is None:
            p.setPen(QColor("#7d8798"))
            p.drawText(self.rect(), Qt.AlignCenter, "IT8 타겟 이미지를 불러오세요.")
            return
        r = self._view_rect()
        p.drawPixmap(r.toRect(), self._pix)

        c = self._corners
        if self._show_boxes and len(self._box_pts) > 0 and abs(float(np.linalg.det(c[1:3] - c[0]))) > 1e-3:
            try:
                # Map normalized [0,1]x[0,1] of the 22x12 color grid -> [A01, A22, L22, L01].
                # GS0..GS23 (u in [-1/22, 23/22], v > 1.0) project with the same homography.
                unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
                hmat = cv2.getPerspectiveTransform(unit, c.astype(np.float32))
                proj = cv2.perspectiveTransform(self._box_pts.reshape(-1, 1, 2), hmat).reshape(-1, 4, 2)
                p.setPen(QPen(QColor(56, 189, 248, 170), 1))
                p.setBrush(Qt.NoBrush)
                gs0_quad = None
                gs23_quad = None
                for idx, quad in enumerate(proj):
                    p.drawPolygon(QPolygonF([self._to_widget(float(x), float(y)) for x, y in quad]))
                    cx, cy = float(quad[:, 0].mean()), float(quad[:, 1].mean())
                    p.drawEllipse(self._to_widget(cx, cy), 1.5, 1.5)
                    if idx < len(self._box_ids):
                        pid = self._box_ids[idx]
                        if pid == "GS0":
                            gs0_quad = quad
                        elif pid == "GS23":
                            gs23_quad = quad
                if gs0_quad is not None or gs23_quad is not None:
                    p.setFont(QFont(self.font().family(), 8, QFont.Bold))
                    p.setPen(QColor(186, 230, 253, 215))
                    if gs0_quad is not None:
                        lx = float(0.5 * (gs0_quad[0, 0] + gs0_quad[3, 0]))
                        ly = float(0.5 * (gs0_quad[0, 1] + gs0_quad[3, 1]))
                        pt = self._to_widget(lx, ly)
                        p.drawText(QRectF(pt.x() - 36.0, pt.y() - 9.0, 32.0, 18.0), Qt.AlignRight | Qt.AlignVCenter, "GS0")
                    if gs23_quad is not None:
                        rx = float(0.5 * (gs23_quad[1, 0] + gs23_quad[2, 0]))
                        ry = float(0.5 * (gs23_quad[1, 1] + gs23_quad[2, 1]))
                        pt = self._to_widget(rx, ry)
                        p.drawText(QRectF(pt.x() + 4.0, pt.y() - 9.0, 40.0, 18.0), Qt.AlignLeft | Qt.AlignVCenter, "GS23")
            except cv2.error:
                pass

        poly = QPolygonF([self._to_widget(float(x), float(y)) for x, y in c])
        p.setPen(QPen(QColor("#fbbf24"), 2))
        p.setBrush(Qt.NoBrush)
        p.drawPolygon(poly)
        p.setFont(QFont(self.font().family(), 9, QFont.Bold))
        for i, (x, y) in enumerate(c):
            pt = self._to_widget(float(x), float(y))
            p.setPen(QPen(QColor("#0b0f14"), 1.5))
            p.setBrush(QBrush(QColor(_HANDLE_COLORS[i])))
            p.drawEllipse(pt, 7.0, 7.0)
            p.setPen(QColor("#f8fafc"))
            p.drawText(QPointF(pt.x() + 10.0, pt.y() - 8.0), _HANDLE_LABELS[i])

    # -- interaction --
    def _hit_handle(self, pt: QPointF) -> int:
        best, best_d = -1, 16.0
        for i, (x, y) in enumerate(self._corners):
            q = self._to_widget(float(x), float(y))
            d = ((q.x() - pt.x()) ** 2 + (q.y() - pt.y()) ** 2) ** 0.5
            if d < best_d:
                best, best_d = i, d
        return best

    def mousePressEvent(self, event) -> None:
        if self._pix is not None and event.button() == Qt.LeftButton:
            self._drag = self._hit_handle(QPointF(event.pos()))

    def mouseMoveEvent(self, event) -> None:
        if self._pix is None:
            return
        if self._drag >= 0:
            self._corners[self._drag] = self._to_image(QPointF(event.pos()))
            self.update()
            self.cornersChanged.emit()
        else:
            self.setCursor(Qt.OpenHandCursor if self._hit_handle(QPointF(event.pos())) >= 0 else Qt.ArrowCursor)

    def mouseReleaseEvent(self, _event) -> None:
        self._drag = -1


class _RefFetchWorker(QThread):
    done = pyqtSignal(object, str)

    def __init__(self, code: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._code = code

    def run(self) -> None:
        try:
            path, msg = it8.fetch_it8_reference(self._code)
        except Exception as exc:  # network / parse failures must never crash the GUI
            path, msg = None, f"다운로드 예외 ({type(exc).__name__}): {exc}"
        self.done.emit(path, str(msg))


class IT8CalibrationDialog(QDialog):
    """Build an IT8.7/1 based ICC v2 matrix/shaper profile from a linear scan of the target."""

    iccApplied = pyqtSignal(str)

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        rgb: Optional[np.ndarray] = None,
        default_dir: str = "",
        dpi: int = 4000,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("IT8.7/1 캘리브레이션 · ICC 프로파일 생성")
        self.resize(1040, 680)
        self._rgb: Optional[np.ndarray] = None
        self._ref: Optional[Any] = None
        self._result: Optional[Any] = None
        self._worker: Optional[_RefFetchWorker] = None
        self._default_dir = default_dir or str(Path.home())
        self._dpi = int(dpi)
        self.saved_icc_path: Optional[str] = None
        default_gap = _default_gap()
        try:
            self._boxes = _patch_boxes(default_gap)
        except Exception:
            self._boxes = {}

        root = QHBoxLayout(self)
        self._canvas = IT8CornerCanvas()
        self._canvas.set_boxes(self._boxes)
        self._canvas.cornersChanged.connect(self._invalidate_result)
        root.addWidget(self._canvas, stretch=1)

        side = QVBoxLayout()
        side.setSpacing(6)
        side_w = QWidget()
        side_w.setFixedWidth(340)
        side_w.setLayout(side)
        root.addWidget(side_w)

        g_img = QGroupBox("1. 타겟 이미지")
        v = QVBoxLayout(g_img)
        row = QHBoxLayout()
        btn_open = QPushButton("타겟 이미지 열기")
        btn_open.setToolTip("리니어(무보정) 16-bit TIFF 등 IT8 타겟 스캔 파일을 엽니다.")
        btn_open.clicked.connect(self._on_open_image)
        row.addWidget(btn_open)
        self._btn_save_raw = QPushButton("원본 TIFF 저장")
        self._btn_save_raw.setToolTip("현재 불러온 리니어 타겟 이미지를 16-bit TIFF로 저장합니다 (IT8 보관/재사용용).")
        self._btn_save_raw.clicked.connect(self._on_save_raw)
        row.addWidget(self._btn_save_raw)
        v.addLayout(row)
        self._lbl_image = QLabel("불러온 이미지 없음")
        self._lbl_image.setWordWrap(True)
        self._lbl_image.setStyleSheet("color: #94a3b8;")
        v.addWidget(self._lbl_image)
        side.addWidget(g_img)

        g_corner = QGroupBox("2. 코너 · 방향")
        v = QVBoxLayout(g_corner)
        btn_auto = QPushButton("자동 코너 검출")
        btn_auto.clicked.connect(self._on_auto_corners)
        v.addWidget(btn_auto)
        row = QHBoxLayout()
        for text, kind in (("90° 회전", "cw90"), ("180° 회전", "180"), ("좌우 반전", "flip")):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, k=kind: self._apply_transform(k))
            row.addWidget(b)
        v.addLayout(row)
        self._chk_boxes = QCheckBox("패치 샘플링 박스 표시")
        self._chk_boxes.setChecked(True)
        self._chk_boxes.toggled.connect(self._canvas.set_show_boxes)
        v.addWidget(self._chk_boxes)
        gap_row = QHBoxLayout()
        gap_row.setSpacing(4)
        gap_row.addWidget(QLabel("그레이 웨지 간격:"))
        self._slider_gs_gap = QSlider(Qt.Horizontal)
        self._slider_gs_gap.setRange(0, 200)
        self._slider_gs_gap.setValue(int(round(default_gap * 100)))
        gap_row.addWidget(self._slider_gs_gap, stretch=1)
        self._spin_gs_gap = QDoubleSpinBox()
        self._spin_gs_gap.setRange(0.0, 2.0)
        self._spin_gs_gap.setSingleStep(0.05)
        self._spin_gs_gap.setDecimals(2)
        self._spin_gs_gap.setValue(default_gap)
        self._spin_gs_gap.setFixedWidth(64)
        gap_row.addWidget(self._spin_gs_gap)
        tip = f"컬러 패치 격자(A~L)와 그레이스케일 웨지(GS0~GS23) 사이 간격(패치 행 단위, 기본 {default_gap:.2f})."
        for w_ in (self._slider_gs_gap, self._spin_gs_gap):
            w_.setToolTip(tip)
        self._slider_gs_gap.valueChanged.connect(self._on_gap_slider_changed)
        self._spin_gs_gap.valueChanged.connect(self._on_gap_spin_changed)
        v.addLayout(gap_row)
        hint = QLabel(
            "4개 코너(A01·A22·L22·L01)를 22×12 컬러 패치 그리드의 네 모서리에 맞추세요. "
            "하단 그레이 웨지(GS0~GS23, 좌우 1열 확장)는 자동 배치되며 아래 '그레이 웨지 간격'으로 미세 조정할 수 있습니다."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #7d8798;")
        v.addWidget(hint)
        side.addWidget(g_corner)

        g_ref = QGroupBox("3. 레퍼런스 데이터")
        v = QVBoxLayout(g_ref)
        row = QHBoxLayout()
        row.addWidget(QLabel("타겟 코드:"))
        self._edit_code = QLineEdit()
        self._edit_code.setPlaceholderText(_TARGET_CODE_EXAMPLES)
        self._edit_code.setToolTip(
            "SilverFast Standard/Advanced IT8 타겟 배치 코드 (" + _TARGET_CODE_EXAMPLES + ")"
        )
        row.addWidget(self._edit_code, stretch=1)
        btn_code = QPushButton("바코드 자동 인식")
        btn_code.clicked.connect(self._on_detect_code)
        row.addWidget(btn_code)
        v.addLayout(row)
        row = QHBoxLayout()
        self._btn_download = QPushButton("공식 레퍼런스 다운로드")
        self._btn_download.clicked.connect(self._on_download_reference)
        row.addWidget(self._btn_download)
        self._btn_download_page = QPushButton("다운로드 페이지 열기")
        self._btn_download_page.clicked.connect(self._on_open_download_page)
        row.addWidget(self._btn_download_page)
        v.addLayout(row)
        btn_file = QPushButton("레퍼런스 파일 (.txt/.it8) 열기")
        btn_file.clicked.connect(self._on_open_reference_file)
        v.addWidget(btn_file)
        self._lbl_ref = QLabel("레퍼런스 미설정")
        self._lbl_ref.setWordWrap(True)
        self._lbl_ref.setStyleSheet("color: #94a3b8;")
        v.addWidget(self._lbl_ref)
        side.addWidget(g_ref)

        g_cal = QGroupBox("4. 프로파일 생성 · 저장")
        v = QVBoxLayout(g_cal)
        row = QHBoxLayout()
        row.addWidget(QLabel("프로파일 이름:"))
        self._edit_name = QLineEdit("Coolscan IT8")
        row.addWidget(self._edit_name, stretch=1)
        v.addLayout(row)
        self._btn_generate = QPushButton("ICC v2 프로파일 생성 && 검증")
        self._btn_generate.setObjectName("primaryBtn")
        self._btn_generate.clicked.connect(self._on_generate)
        v.addWidget(self._btn_generate)
        self._txt_report = QPlainTextEdit()
        self._txt_report.setReadOnly(True)
        self._txt_report.setMinimumHeight(120)
        self._txt_report.setPlaceholderText("검증 리포트가 여기에 표시됩니다.")
        v.addWidget(self._txt_report)
        row = QHBoxLayout()
        self._btn_save = QPushButton("ICC 파일 저장 (.icc)")
        self._btn_save.clicked.connect(lambda: self._on_save_icc(apply=False))
        row.addWidget(self._btn_save)
        self._btn_apply = QPushButton("저장 후 바로 적용")
        self._btn_apply.setObjectName("accentBtn")
        self._btn_apply.clicked.connect(lambda: self._on_save_icc(apply=True))
        row.addWidget(self._btn_apply)
        v.addLayout(row)
        side.addWidget(g_cal)

        side.addStretch(1)
        btn_close = QPushButton("닫기")
        btn_close.clicked.connect(self.reject)
        side.addWidget(btn_close)

        self._invalidate_result()
        self._btn_save_raw.setEnabled(False)
        if rgb is not None:
            self.set_target_image(rgb, "현재 선택 프레임 (리니어 스캔)")

    # -- image / corners --
    def set_target_image(self, rgb: np.ndarray, label: str = "") -> None:
        arr, auto_rot = it8.orient_it8_target_landscape(rgb)
        self._rgb = arr
        h, w = self._rgb.shape[:2]
        bits = "16-bit" if self._rgb.dtype == np.uint16 else "8-bit"
        rot_note = " · 90° 자동 회전" if auto_rot else ""
        self._lbl_image.setText(f"{label or '타겟'} · {w}×{h}px · {bits}{rot_note}")
        self._btn_save_raw.setEnabled(True)
        self._canvas.set_image(self._rgb)
        self._canvas.set_corners(self._canvas.default_corners())
        self._invalidate_result()
        self._on_auto_corners(quiet=True, detect_code=False)
        self._on_detect_code(quiet=True)

    def gap_row_units(self) -> float:
        return float(self._spin_gs_gap.value())

    def _on_gap_slider_changed(self, v: int) -> None:
        val = round(int(v) / 100.0, 2)
        if abs(self._spin_gs_gap.value() - val) > 1e-9:
            self._spin_gs_gap.setValue(val)  # triggers _on_gap_spin_changed

    def _on_gap_spin_changed(self, val: float) -> None:
        iv = int(round(float(val) * 100))
        if self._slider_gs_gap.value() != iv:
            self._slider_gs_gap.blockSignals(True)
            self._slider_gs_gap.setValue(iv)
            self._slider_gs_gap.blockSignals(False)
        self._canvas.set_gap_row_units(float(val))
        self._invalidate_result()

    def _invalidate_result(self) -> None:
        self._result = None
        if hasattr(self, "_btn_save"):
            self._btn_save.setEnabled(False)
            self._btn_apply.setEnabled(False)

    def _on_open_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "IT8 타겟 이미지 열기", self._default_dir, "이미지 (*.tif *.tiff *.png *.jpg *.jpeg);;모든 파일 (*)"
        )
        if not path:
            return
        img = _read_image_rgb(path)
        if img is None:
            QMessageBox.warning(self, "이미지 열기 실패", f"이미지를 읽을 수 없습니다:\n{path}")
            return
        self._default_dir = str(Path(path).parent)
        self.set_target_image(img, Path(path).name)

    def _on_save_raw(self) -> None:
        if self._rgb is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "리니어 원본 TIFF 저장", str(Path(self._default_dir) / "IT8_target_linear.tif"), "TIFF (*.tif *.tiff)"
        )
        if not path:
            return
        try:
            from ..processing import save_image

            save_image(self._rgb, path, dpi=self._dpi)
        except Exception as exc:
            QMessageBox.warning(self, "저장 실패", str(exc))
            return
        self._lbl_image.setText(f"{self._lbl_image.text()}\n원본 저장: {Path(path).name}")

    def _on_auto_corners(self, _checked: bool = False, quiet: bool = False, detect_code: bool = True) -> None:
        if self._rgb is None:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)  # detection takes a few seconds
        try:
            corners, rot = it8.detect_it8_corners(self._rgb, gap_row_units=self.gap_row_units())
        except Exception as exc:
            if not quiet:
                QMessageBox.information(self, "자동 코너 검출", f"자동 검출에 실패해 기본 사각형을 사용합니다.\n({exc})")
            self._canvas.set_corners(self._canvas.default_corners())
            return
        finally:
            QApplication.restoreOverrideCursor()
        # The detector returns CANONICAL order (corner[0] = patch-A01 corner), which is not
        # necessarily TL,TR,BR,BL on the scan (180° scans, mirrored/emulsion-flipped targets).
        # Carry the points through image transforms WITHOUT re-ordering until they are upright
        # geometric order, so extract_it8_patches() keeps seeing the canonical order.
        self._canvas.set_corners(np.asarray(corners, dtype=np.float64).reshape(4, 2))
        c = self._canvas.corners()
        x, y = c[:, 0], c[:, 1]
        signed = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        if signed < 0.0:  # counter-clockwise on screen -> mirrored target: flip to make it clockwise
            self._apply_transform("flip", reorder=False)
        for _ in range(3):
            c = self._canvas.corners()
            if int(np.argmin(c[:, 0] + c[:, 1])) == 0:
                break
            self._apply_transform("cw90", reorder=False)
        self._invalidate_result()
        if detect_code and not self._edit_code.text().strip():
            self._on_detect_code(quiet=True)

    def _apply_transform(self, kind: str, reorder: bool = True) -> None:
        """Rotate/flip the target image and carry the 4 corners (TL,TR,BR,BL) along."""
        if self._rgb is None:
            return
        h, w = self._rgb.shape[:2]
        c = self._canvas.corners()
        if kind == "cw90":
            self._rgb = np.ascontiguousarray(np.rot90(self._rgb, k=-1))
            t = np.stack([h - 1 - c[:, 1], c[:, 0]], axis=1)
            order = [3, 0, 1, 2]
        elif kind == "180":
            self._rgb = np.ascontiguousarray(np.rot90(self._rgb, k=2))
            t = np.stack([w - 1 - c[:, 0], h - 1 - c[:, 1]], axis=1)
            order = [2, 3, 0, 1]
        else:  # "flip" (left-right)
            self._rgb = np.ascontiguousarray(self._rgb[:, ::-1])
            t = np.stack([w - 1 - c[:, 0], c[:, 1]], axis=1)
            order = [1, 0, 3, 2]
        self._canvas.set_image(self._rgb)
        self._canvas.set_corners(t[order] if reorder else t)
        self._invalidate_result()

    # -- reference --
    def download_page_url(self) -> str:
        """Build the official SilverFast IT8 download URL, appending ?group=<code[:3]> when valid."""
        base = str(
            getattr(it8, "SILVERFAST_IT8_DOWNLOAD_URL", "https://www.silverfast.com/it8calibration/en.html")
        )
        alnum = re.sub(r"[^A-Za-z0-9]", "", self._edit_code.text().strip()).upper()
        if len(alnum) >= 3:
            sep = "&" if "?" in base else "?"
            return f"{base}{sep}group={urllib.parse.quote(alnum[:3], safe='')}"
        return base

    def _on_open_download_page(self) -> None:
        QDesktopServices.openUrl(QUrl(self.download_page_url()))

    def _log_diag(self, message: str) -> None:
        logger.warning("%s", message)
        parent = self.parent()
        log_fn = getattr(parent, "_log", None) if parent is not None else None
        if callable(log_fn):
            try:
                log_fn(message)
            except Exception:
                pass

    def _on_detect_code(self, _checked: bool = False, quiet: bool = False) -> None:
        if self._rgb is None:
            return
        try:
            corners = self._canvas.corners() if self._canvas.has_image() else None
            code = _call_detect_target_code(self._rgb, corners, self.gap_row_units())
        except Exception as exc:
            self._log_diag(f"[IT8] 바코드 인식 예외: {exc}")
            code = None
        if code:
            self._edit_code.setText(str(code))
        elif not quiet:
            QMessageBox.information(self, "바코드 인식", "타겟 코드를 인식하지 못했습니다. 직접 입력해 주세요.")

    def _on_download_reference(self) -> None:
        code = self._edit_code.text().strip().upper()
        if not code:
            QMessageBox.information(self, "타겟 코드 필요", "타겟 코드(예: E150208)를 입력하거나 바코드 자동 인식을 실행하세요.")
            return
        if self._worker is not None and self._worker.isRunning():
            return
        self._last_download_code = code
        self._btn_download.setEnabled(False)
        self._lbl_ref.setText(f"{code} 레퍼런스 다운로드 중...")
        self._worker = _RefFetchWorker(code)
        self._worker.done.connect(self._on_reference_downloaded)
        self._worker.start()

    def _on_reference_downloaded(self, path: object, msg: str) -> None:
        self._btn_download.setEnabled(True)
        if path:
            self._lbl_ref.setToolTip(str(path))
            self._load_reference(str(path), msg)
        else:
            code = getattr(self, "_last_download_code", "") or self._edit_code.text().strip().upper()
            detail = (msg or "원인을 알 수 없는 오류").strip()
            self._log_diag(f"[IT8] 레퍼런스 다운로드 실패 ({code or '-'}): {detail}")
            self._lbl_ref.setText(f"다운로드 실패: {detail}\n'다운로드 페이지 열기'로 받은 파일을 직접 불러오세요.")
            self._lbl_ref.setToolTip(detail)
            QMessageBox.warning(
                self,
                "레퍼런스 다운로드 실패",
                f"공식 레퍼런스 자동 다운로드에 실패했습니다.\n\n원인: {detail}\n\n"
                "'다운로드 페이지 열기'로 받은 파일을 직접 불러오세요.",
            )

    def _on_open_reference_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "IT8 레퍼런스 파일 열기", self._default_dir, "CGATS 레퍼런스 (*.txt *.it8 *.cgats);;모든 파일 (*)"
        )
        if path:
            self._default_dir = str(Path(path).parent)
            self._load_reference(path, "")

    def _load_reference(self, path: str, note: str) -> None:
        try:
            ref = it8.parse_cgats_reference(Path(path))
        except Exception as exc:
            QMessageBox.warning(self, "레퍼런스 오류", f"레퍼런스 파일을 해석하지 못했습니다:\n{exc}")
            return
        self._ref = ref
        total, core = self._count_core(ref)
        self._ref_match_text = f"레퍼런스 총 {total}개 패치 중 코어 {core}개 매칭"
        self._lbl_ref.setText(
            f"{Path(path).name} — {self._ref_match_text}\n"
            f"타겟 ID: {getattr(ref, 'target_id', '') or '-'}"
        )
        self._invalidate_result()

    @staticmethod
    def _count_core(ref: Any) -> tuple[int, int]:
        """(total reference patches, patches matching the standard 288-patch core)."""
        fn = getattr(it8, "count_core_patches", None)
        if fn is not None:
            try:
                total, core = fn(ref)
                return int(total), int(core)
            except Exception:
                pass
        ids = set((getattr(ref, "patches_xyz_d50", {}) or {}).keys())
        core_ids = getattr(it8, "IT8_CORE_PATCH_IDS", None)
        if core_ids is None:
            core_ids = {f"{chr(65 + c)}{r:02d}" for c in range(12) for r in range(1, 23)} | {
                f"GS{i}" for i in range(24)
            }
        return len(ids), len(ids & set(core_ids))

    # -- calibration --
    def _on_generate(self) -> None:
        if self._rgb is None:
            QMessageBox.information(self, "타겟 이미지 필요", "먼저 IT8 타겟 이미지를 불러오세요.")
            return
        if self._ref is None:
            QMessageBox.information(self, "레퍼런스 필요", "레퍼런스 데이터(.txt/.it8)를 다운로드하거나 불러오세요.")
            return
        name = self._edit_name.text().strip() or "Coolscan IT8"
        try:
            patch_set = it8.extract_it8_patches(
                self._rgb,
                self._canvas.corners(),
                inner_margin=_SAMPLE_MARGIN,
                gap_row_units=self.gap_row_units(),
            )
            result = it8.BuiltinMatrixShaperGenerator().generate(patch_set, self._ref, profile_name=name)
        except Exception as exc:
            QMessageBox.warning(self, "프로파일 생성 실패", str(exc))
            return
        self._result = result
        rep = result.report

        def _r(key: str, default: Any = 0.0) -> Any:
            if isinstance(rep, dict):
                return rep.get(key, default)
            return getattr(rep, key, default)

        match_text = getattr(self, "_ref_match_text", "")
        if not match_text and self._ref is not None:
            total, core = self._count_core(self._ref)
            match_text = f"레퍼런스 총 {total}개 패치 중 코어 {core}개 매칭"
        self._txt_report.setPlainText(
            "\n".join(
                [
                    f"프로파일: {result.profile_name} ({result.generator_name})",
                    f"패치 수: {_r('n_patches', 0)}",
                    f"{match_text} · 그레이 웨지 간격 {self.gap_row_units():.2f}",
                    f"ΔE2000 평균 / 최대: {float(_r('mean_de2000')):.2f} / {float(_r('max_de2000')):.2f}",
                    f"ΔE76 평균 / 최대: {float(_r('mean_de76')):.2f} / {float(_r('max_de76')):.2f}",
                    f"그레이스케일 ΔE2000 평균: {float(_r('gray_mean_de2000')):.2f}",
                    f"최대 오차 패치: {_r('worst_patch_id', '-')}",
                ]
            )
        )
        self._btn_save.setEnabled(True)
        self._btn_apply.setEnabled(True)

    def _on_save_icc(self, apply: bool) -> None:
        if self._result is None:
            return
        safe = re.sub(r"[^\w\-. ]+", "_", self._result.profile_name).strip() or "Coolscan_IT8"
        path, _ = QFileDialog.getSaveFileName(
            self, "ICC 프로파일 저장", str(Path(self._default_dir) / f"{safe}.icc"), "ICC 프로파일 (*.icc *.icm)"
        )
        if not path:
            return
        try:
            Path(path).write_bytes(self._result.icc_bytes)
            ok, msg = it8.validate_icc_profile(path)
        except Exception as exc:
            QMessageBox.warning(self, "저장 실패", str(exc))
            return
        if not ok:
            QMessageBox.warning(self, "프로파일 검증 실패", msg)
            return
        self._default_dir = str(Path(path).parent)
        self.saved_icc_path = path
        if apply:
            self.iccApplied.emit(path)
            self.accept()
        else:
            QMessageBox.information(self, "저장 완료", f"ICC 프로파일을 저장했습니다:\n{path}")

    def done(self, r: int) -> None:
        w = self._worker
        if w is not None and w.isRunning():
            try:
                w.done.disconnect()
            except TypeError:
                pass
            _ORPHAN_WORKERS.append(w)
            w.finished.connect(lambda ww=w: _ORPHAN_WORKERS.remove(ww) if ww in _ORPHAN_WORKERS else None)
        self._worker = None
        super().done(r)
