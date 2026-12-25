# SPDX-License-Identifier: GPL-3.0-or-later
"""Interactive horizontal 35mm film strip canvas with draggable/resizable frame boxes for Scan Studio for coolscan."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Optional

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QSizePolicy, QWidget

from ..panorama import (
    DEFAULT_MAX_PANORAMA_MM,
    estimate_panorama_tile_count,
    plan_ls9000_panorama_tiles_mm,
)

_UI_FONT = "Apple SD Gothic Neo" if sys.platform == "darwin" else "Malgun Gothic"
_MONO_FONT = "Menlo" if sys.platform == "darwin" else "Consolas"


@dataclass
class FrameBox:
    """Physical frame rectangle on the 35mm film strip (millimeters)."""

    index: int
    y_mm: float        # Start along strip length (left-to-right on horizontal panorama)
    length_mm: float   # Width along strip (36.0 mm standard full frame)
    x_mm: float        # Top margin across film width (0..24 mm)
    height_mm: float   # Height across film width (e.g. 22.4 mm)
    enabled: bool = True

    def label(self) -> str:
        return f"F{self.index}"

    def end_mm(self) -> float:
        return self.y_mm + self.length_mm

    def is_panorama(self, single_pass_limit_mm: float = 37.84) -> bool:
        return self.length_mm > float(single_pass_limit_mm) + 1e-6


class StripCanvasWidget(QWidget):
    """
    Displays a full horizontal 35mm film strip panorama and allows manual
    placement, dragging, edge resizing, and right-click toggling of frame crop boxes.
    """

    frameSelected = pyqtSignal(int)        # Emits 0-based index into self.frames (or -1)
    frameDoubleClicked = pyqtSignal(int)   # Emits 0-based index into self.frames
    framesChanged = pyqtSignal()
    deleteRequested = pyqtSignal()
    zoomChanged = pyqtSignal(float)
    maxLengthExceeded = pyqtSignal(float)
    eyedropper_clicked = pyqtSignal(float, float)  # Normalized (nx, ny) in [0.0, 1.0]
    eyedropper_cancelled = pyqtSignal()

    _HANDLE_PX = 8.0
    _MIN_LEN_MM = 12.0
    _MAX_LEN_MM = 37.84
    _MIN_HEIGHT_MM = 10.0

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.MinimumExpanding)
        self._base_min_w = 600
        self.setMinimumSize(self._base_min_w, 210)

        self.strip_length_mm: float = 232.0
        self.strip_height_mm: float = 25.06
        self.single_pass_max_mm: float = self._MAX_LEN_MM
        self.max_panorama_mm: float = DEFAULT_MAX_PANORAMA_MM
        self.panorama_mode: bool = False
        self.max_length_mm: float = self._MAX_LEN_MM
        self._pixmap: Optional[QPixmap] = None
        self.frames: list[FrameBox] = []
        self.selected_idx: int = -1
        self._frame_annotations: dict[int, tuple[int, str, bool]] = {}

        self._zoom: float = 1.0
        self._drag_mode: Optional[str] = None  # 'move', 'left', 'right', 'top', 'bottom'
        self._drag_start_px = QPointF()
        self._drag_orig_box: Optional[FrameBox] = None
        self._exceeded_warned_in_drag: bool = False
        self._eyedropper_mode: bool = False

    def is_eyedropper_mode(self) -> bool:
        return bool(self._eyedropper_mode)

    def set_eyedropper_mode(self, enabled: bool) -> None:
        val = bool(enabled)
        if self._eyedropper_mode == val:
            return
        self._eyedropper_mode = val
        if val:
            self._drag_mode = None
            self._drag_orig_box = None
            self._exceeded_warned_in_drag = False
            self.setCursor(Qt.CrossCursor)
            self.setFocus()
        else:
            self.setCursor(Qt.ArrowCursor)
        self.update()

    def set_max_length_mm(self, max_len_mm: float) -> None:
        self.single_pass_max_mm = max(self._MIN_LEN_MM, float(max_len_mm))
        if self.panorama_mode:
            self.max_length_mm = max(self.single_pass_max_mm, float(self.max_panorama_mm))
        else:
            self.max_length_mm = self.single_pass_max_mm
        self.update()

    def set_panorama_mode(self, enabled: bool, max_panorama_mm: Optional[float] = None) -> None:
        self.panorama_mode = bool(enabled)
        if max_panorama_mm is not None:
            self.max_panorama_mm = max(self.single_pass_max_mm, float(max_panorama_mm))
        self.max_length_mm = (
            max(self.single_pass_max_mm, self.max_panorama_mm)
            if self.panorama_mode
            else self.single_pass_max_mm
        )
        self.update()

    def set_frame_annotations(self, annotations: dict[int, tuple[int, str, bool]]) -> None:
        self._frame_annotations = dict(annotations)
        self.update()

    def zoom_level(self) -> float:
        return self._zoom

    def set_zoom(self, zoom: float, viewport_w: Optional[int] = None) -> None:
        # 긴 롤(SA-30 전체 프리뷰, ~1.5m)은 232mm 스트립과 같은 배율까지 확대할 수 있게 상한을 늘린다
        max_zoom = max(4.0, 4.0 * self.strip_length_mm / 232.0)
        self._zoom = max(1.0, min(max_zoom, float(zoom)))
        base_w = max(self._base_min_w, int(viewport_w or self._base_min_w))
        if self._zoom <= 1.001:
            self._zoom = 1.0
            self.setMinimumWidth(self._base_min_w)
        else:
            self.setMinimumWidth(max(self._base_min_w, int(round(base_w * self._zoom))))
        self.updateGeometry()
        self.update()
        self.zoomChanged.emit(self._zoom)

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            super().wheelEvent(event)
            return
        factor = 1.2 if delta > 0 else (1.0 / 1.2)
        vw = self.parentWidget().width() if self.parentWidget() is not None else self.width()
        self.set_zoom(self._zoom * factor, viewport_w=vw)
        event.accept()

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if self._eyedropper_mode:
            if key == Qt.Key_Escape:
                self.set_eyedropper_mode(False)
                self.eyedropper_cancelled.emit()
                event.accept()
                return
            super().keyPressEvent(event)
            return
        if key == Qt.Key_BracketLeft and self.frames:
            next_idx = (self.selected_idx - 1) if self.selected_idx > 0 else 0
            self.select_frame(next_idx)
            event.accept()
            return
        if key == Qt.Key_BracketRight and self.frames:
            next_idx = min(len(self.frames) - 1, max(0, self.selected_idx + 1))
            self.select_frame(next_idx)
            event.accept()
            return

        if not (0 <= self.selected_idx < len(self.frames)):
            super().keyPressEvent(event)
            return

        box = self.frames[self.selected_idx]
        step_y = 0.1 if (event.modifiers() & Qt.ShiftModifier) else 0.5
        step_x = 0.05 if (event.modifiers() & Qt.ShiftModifier) else 0.2
        if key == Qt.Key_Left:
            box.y_mm = round(max(0.0, box.y_mm - step_y), 2)
            self.update()
            self.framesChanged.emit()
            event.accept()
        elif key == Qt.Key_Right:
            box.y_mm = round(min(max(0.0, self.strip_length_mm - box.length_mm), box.y_mm + step_y), 2)
            self.update()
            self.framesChanged.emit()
            event.accept()
        elif key == Qt.Key_Up:
            box.x_mm = round(max(0.0, box.x_mm - step_x), 2)
            self.update()
            self.framesChanged.emit()
            event.accept()
        elif key == Qt.Key_Down:
            box.x_mm = round(min(max(0.0, self.strip_height_mm - box.height_mm), box.x_mm + step_x), 2)
            self.update()
            self.framesChanged.emit()
            event.accept()
        elif key == Qt.Key_Space:
            box.enabled = not box.enabled
            self.update()
            self.framesChanged.emit()
            event.accept()
        elif key in (Qt.Key_Delete, Qt.Key_Backspace):
            self.deleteRequested.emit()
            event.accept()
        else:
            super().keyPressEvent(event)

    def set_strip_image(
        self,
        rgb_u8_landscape: Optional[np.ndarray],
        length_mm: float = 232.0,
        height_mm: float = 25.06,
    ) -> None:
        """
        Accepts uint8 HxWx3 landscape array where width = length_mm and height = height_mm.
        """
        self.strip_length_mm = max(30.0, float(length_mm))
        self.strip_height_mm = max(10.0, float(height_mm))
        if rgb_u8_landscape is None or rgb_u8_landscape.size == 0:
            self._pixmap = None
        else:
            arr = np.ascontiguousarray(rgb_u8_landscape, dtype=np.uint8)
            h, w, _ = arr.shape
            qimg = QImage(arr.data, w, h, w * 3, QImage.Format_RGB888).copy()
            self._pixmap = QPixmap.fromImage(qimg)
        self.updateGeometry()
        self.update()

    def set_frames(self, frames: list[FrameBox], select_idx: Optional[int] = None) -> None:
        self.frames = [
            FrameBox(
                index=i + 1,
                y_mm=f.y_mm,
                length_mm=f.length_mm,
                x_mm=f.x_mm,
                height_mm=f.height_mm,
                enabled=f.enabled,
            )
            for i, f in enumerate(frames)
        ]
        if select_idx is not None:
            self.selected_idx = select_idx if 0 <= select_idx < len(self.frames) else -1
        elif self.selected_idx >= len(self.frames):
            self.selected_idx = len(self.frames) - 1
        self.update()
        self.framesChanged.emit()

    def select_frame(self, idx: int) -> None:
        if 0 <= idx < len(self.frames):
            self.selected_idx = idx
            self.update()
            self.frameSelected.emit(idx)

    def _strip_rect(self) -> QRectF:
        pad_x = 18.0
        pad_top = 24.0
        pad_bottom = 26.0
        avail_w = max(200.0, self.width() - 2 * pad_x)
        avail_h = max(80.0, self.height() - pad_top - pad_bottom)
        aspect = self.strip_length_mm / max(1.0, self.strip_height_mm)
        draw_w = avail_w
        draw_h = draw_w / aspect
        if draw_h > avail_h:
            draw_h = avail_h
            draw_w = draw_h * aspect
        left = (self.width() - draw_w) * 0.5
        top = pad_top + (avail_h - draw_h) * 0.5
        return QRectF(left, top, draw_w, draw_h)

    def _box_to_rect(self, box: FrameBox, sr: QRectF) -> QRectF:
        sx = sr.width() / self.strip_length_mm
        sy = sr.height() / self.strip_height_mm
        return QRectF(
            sr.left() + box.y_mm * sx,
            sr.top() + box.x_mm * sy,
            box.length_mm * sx,
            box.height_mm * sy,
        )

    def _hit_test(self, pos: QPointF) -> tuple[int, Optional[str]]:
        sr = self._strip_rect()
        order = []
        if 0 <= self.selected_idx < len(self.frames):
            order.append(self.selected_idx)
        for i in range(len(self.frames) - 1, -1, -1):
            if i != self.selected_idx:
                order.append(i)

        for idx in order:
            r = self._box_to_rect(self.frames[idx], sr)
            if not r.adjusted(-self._HANDLE_PX, -self._HANDLE_PX, self._HANDLE_PX, self._HANDLE_PX).contains(pos):
                continue
            if abs(pos.x() - r.left()) <= self._HANDLE_PX:
                return idx, "left"
            if abs(pos.x() - r.right()) <= self._HANDLE_PX:
                return idx, "right"
            if abs(pos.y() - r.top()) <= self._HANDLE_PX:
                return idx, "top"
            if abs(pos.y() - r.bottom()) <= self._HANDLE_PX:
                return idx, "bottom"
            if r.contains(pos):
                return idx, "move"
        return -1, None

    def mousePressEvent(self, event) -> None:
        pos = QPointF(event.pos())
        if self._eyedropper_mode:
            if event.button() == Qt.RightButton:
                self.set_eyedropper_mode(False)
                self.eyedropper_cancelled.emit()
                event.accept()
                return
            if event.button() == Qt.LeftButton:
                sr = self._strip_rect()
                if sr.width() > 1e-6 and sr.height() > 1e-6 and sr.contains(pos):
                    nx = float(np.clip((pos.x() - sr.left()) / sr.width(), 0.0, 1.0))
                    ny = float(np.clip((pos.y() - sr.top()) / sr.height(), 0.0, 1.0))
                    self.set_eyedropper_mode(False)
                    self.eyedropper_clicked.emit(nx, ny)
                    event.accept()
                    return
            return
        idx, mode = self._hit_test(pos)
        if event.button() == Qt.RightButton:
            if idx >= 0:
                self.frames[idx].enabled = not self.frames[idx].enabled
                self.selected_idx = idx
                self.update()
                self.frameSelected.emit(idx)
                self.framesChanged.emit()
            return

        if event.button() == Qt.LeftButton:
            if idx >= 0:
                self.selected_idx = idx
                self._drag_mode = mode
                self._drag_start_px = pos
                self._exceeded_warned_in_drag = False
                orig = self.frames[idx]
                self._drag_orig_box = FrameBox(
                    index=orig.index,
                    y_mm=orig.y_mm,
                    length_mm=orig.length_mm,
                    x_mm=orig.x_mm,
                    height_mm=orig.height_mm,
                    enabled=orig.enabled,
                )
                self.frameSelected.emit(idx)
                self.update()
            else:
                self.selected_idx = -1
                self.frameSelected.emit(-1)
                self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._eyedropper_mode:
            self.setCursor(Qt.CrossCursor)
            return
        pos = QPointF(event.pos())
        sr = self._strip_rect()
        if self._drag_mode and 0 <= self.selected_idx < len(self.frames) and self._drag_orig_box:
            if not (event.buttons() & Qt.LeftButton):
                self._drag_mode = None
                self._drag_orig_box = None
                self._exceeded_warned_in_drag = False
                self.framesChanged.emit()
                return
            dx_mm = (pos.x() - self._drag_start_px.x()) * (self.strip_length_mm / max(1.0, sr.width()))
            dy_mm = (pos.y() - self._drag_start_px.y()) * (self.strip_height_mm / max(1.0, sr.height()))
            orig = self._drag_orig_box
            box = self.frames[self.selected_idx]
            exceeded_limit: Optional[float] = None

            if self._drag_mode == "move":
                new_y = min(max(0.0, orig.y_mm + dx_mm), max(0.0, self.strip_length_mm - orig.length_mm))
                new_x = min(max(0.0, orig.x_mm + dy_mm), max(0.0, self.strip_height_mm - orig.height_mm))
                box.y_mm = round(new_y, 2)
                box.x_mm = round(new_x, 2)
            elif self._drag_mode == "left":
                right = orig.y_mm + orig.length_mm
                eff_max_len = min(self.max_length_mm, self.strip_length_mm)
                min_y_limit = max(0.0, right - eff_max_len)
                raw_y = orig.y_mm + dx_mm
                if raw_y < min_y_limit and (right - max(0.0, raw_y)) > eff_max_len + 1e-6:
                    exceeded_limit = eff_max_len
                new_y = min(max(min_y_limit, raw_y), right - self._MIN_LEN_MM)
                box.y_mm = round(new_y, 2)
                box.length_mm = round(right - box.y_mm, 2)
            elif self._drag_mode == "right":
                max_allowed = min(self.max_length_mm, self.strip_length_mm)
                eff_max_len = min(max_allowed, max(0.0, self.strip_length_mm - orig.y_mm))
                raw_len = orig.length_mm + dx_mm
                if raw_len > max_allowed + 1e-6:
                    exceeded_limit = max_allowed
                new_len = min(
                    eff_max_len,
                    max(self._MIN_LEN_MM, raw_len),
                )
                box.length_mm = round(new_len, 2)
            elif self._drag_mode == "top":
                bottom = orig.x_mm + orig.height_mm
                new_x = min(max(0.0, orig.x_mm + dy_mm), bottom - self._MIN_HEIGHT_MM)
                box.x_mm = round(new_x, 2)
                box.height_mm = round(bottom - new_x, 2)
            elif self._drag_mode == "bottom":
                new_h = min(
                    max(self._MIN_HEIGHT_MM, orig.height_mm + dy_mm),
                    self.strip_height_mm - orig.x_mm,
                )
                box.height_mm = round(new_h, 2)

            self.update()
            self.framesChanged.emit()
            if exceeded_limit is not None and not self._exceeded_warned_in_drag:
                self._exceeded_warned_in_drag = True
                self.maxLengthExceeded.emit(exceeded_limit)
            return

        _, hover_mode = self._hit_test(pos)
        if hover_mode in ("left", "right"):
            self.setCursor(Qt.SizeHorCursor)
        elif hover_mode in ("top", "bottom"):
            self.setCursor(Qt.SizeVerCursor)
        elif hover_mode == "move":
            self.setCursor(Qt.SizeAllCursor)
        else:
            self.setCursor(Qt.ArrowCursor)

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_mode:
            self._drag_mode = None
            self._drag_orig_box = None
            self._exceeded_warned_in_drag = False
            self.framesChanged.emit()

    def mouseDoubleClickEvent(self, event) -> None:
        if self._eyedropper_mode:
            event.accept()
            return
        if event.button() == Qt.LeftButton:
            idx, _ = self._hit_test(QPointF(event.pos()))
            if idx >= 0:
                self.selected_idx = idx
                self.frameSelected.emit(idx)
                self.update()
                self.frameDoubleClicked.emit(idx)
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#14171c"))

        sr = self._strip_rect()

        # Film strip tray shadow & backing
        p.setPen(QPen(QColor("#2c323d"), 1.2))
        p.setBrush(QColor("#1c2028"))
        p.drawRoundedRect(sr.adjusted(-4, -4, 4, 4), 4, 4)

        if self._pixmap is not None:
            p.drawPixmap(sr.toRect(), self._pixmap)
        else:
            p.setPen(QColor("#7d8798"))
            p.setFont(QFont(_UI_FONT, 10))
            p.drawText(
                sr,
                Qt.AlignCenter,
                "통스트립 미리보기가 없습니다.\n상단 '통스트립 프리뷰 스캔' 또는 '시뮬레이션 모드'로 필름을 불러오세요.",
            )

        # Ruler ticks in mm along bottom
        p.setPen(QPen(QColor("#4a5363"), 1))
        p.setFont(QFont(_MONO_FONT, 8))
        sx = sr.width() / self.strip_length_mm
        mm = 0
        while mm <= int(self.strip_length_mm):
            x = sr.left() + mm * sx
            tick_h = 6 if mm % 20 == 0 else 3
            p.drawLine(QPointF(x, sr.bottom() + 4), QPointF(x, sr.bottom() + 4 + tick_h))
            if mm % 20 == 0:
                p.setPen(QColor("#8e98aa"))
                p.drawText(QRectF(x - 16, sr.bottom() + 10, 32, 14), Qt.AlignCenter, f"{mm}")
                p.setPen(QPen(QColor("#4a5363"), 1))
            mm += 10

        if self._eyedropper_mode:
            p.setPen(QColor("#fbbf24"))
            p.setFont(QFont(_UI_FONT, 9, QFont.Bold))
            p.drawText(
                QRectF(sr.left(), 2.0, sr.width(), max(18.0, sr.top() - 4.0)),
                Qt.AlignCenter,
                "스포이드 모드: 필름 베이스 영역을 클릭하세요 (우클릭 / ESC 취소)",
            )
            return

        # Draw frame crop boxes
        tag_font = QFont(_UI_FONT, 8, QFont.Bold)
        tag_fm = QFontMetricsF(tag_font)
        for idx, box in enumerate(self.frames):
            r = self._box_to_rect(box, sr)
            is_sel = idx == self.selected_idx
            is_pano = box.is_panorama(self.single_pass_max_mm)
            ls9000_plans = None
            if is_pano and self.single_pass_max_mm >= 55.0:
                ls9000_plans = plan_ls9000_panorama_tiles_mm(
                    box.y_mm,
                    box.length_mm,
                    single_pass_max_mm=self.single_pass_max_mm,
                    hw_start_mm=box.y_mm + 6.0,
                )
                n_tiles = len(ls9000_plans)
            else:
                n_tiles = estimate_panorama_tile_count(box.length_mm, self.single_pass_max_mm) if is_pano else 1

            if not box.enabled:
                pen = QPen(QColor("#697282"), 1.5, Qt.DashLine)
                fill = QColor(40, 44, 52, 85)
                badge_bg = QColor("#454c59")
            elif is_sel:
                pen = QPen(QColor("#ffb703"), 2.4, Qt.SolidLine)
                fill = Qt.NoBrush
                badge_bg = QColor("#ffb703")
            elif is_pano:
                pen = QPen(QColor("#c084fc"), 2.0, Qt.SolidLine)
                fill = Qt.NoBrush
                badge_bg = QColor("#9333ea")
            else:
                pen = QPen(QColor("#38bdf8"), 1.8, Qt.SolidLine)
                fill = Qt.NoBrush
                badge_bg = QColor("#0284c7")

            p.setPen(pen)
            p.setBrush(fill)
            p.drawRect(r)

            # Subtle internal tile-split guide ticks for multi-tile panorama frames
            if is_pano and n_tiles > 1 and box.enabled:
                guide_pen = QPen(QColor("#e9d5ff" if is_sel else "#c084fc"), 1.0, Qt.DotLine)
                p.setPen(guide_pen)
                if ls9000_plans is not None and len(ls9000_plans) == n_tiles and box.length_mm > 1e-6:
                    for k in range(1, n_tiles):
                        prev_p = ls9000_plans[k - 1]
                        cur_p = ls9000_plans[k]
                        seam_mid_mm = 0.5 * ((prev_p.req_y_mm + prev_p.req_h_mm) + cur_p.req_y_mm)
                        frac = max(0.05, min(0.95, (seam_mid_mm - box.y_mm) / box.length_mm))
                        gx = r.left() + r.width() * frac
                        p.drawLine(QPointF(gx, r.top() + 2.0), QPointF(gx, r.bottom() - 2.0))
                else:
                    for k in range(1, n_tiles):
                        gx = r.left() + r.width() * (float(k) / float(n_tiles))
                        p.drawLine(QPointF(gx, r.top() + 2.0), QPointF(gx, r.bottom() - 2.0))

            # Edge drag handles on selected frame
            if is_sel:
                p.setBrush(QColor("#ffb703"))
                p.setPen(Qt.NoPen)
                for cx, cy in [
                    (r.left(), r.center().y()),
                    (r.right(), r.center().y()),
                    (r.center().x(), r.top()),
                    (r.center().x(), r.bottom()),
                ]:
                    p.drawEllipse(QPointF(cx, cy), 4.0, 4.0)

            ann = self._frame_annotations.get(box.index, (0, "", False))
            rot_deg = int(ann[0]) % 360
            cmyd_txt = str(ann[1])
            has_slider = bool(ann[2]) if len(ann) > 2 else False

            # Frame index pill tag above top-left corner
            base_tag = f"{box.label()} · {n_tiles}T" if is_pano else box.label()
            if rot_deg != 0:
                rot_short = {90: "⟳90°", 180: "180°", 270: "⟲270°"}.get(rot_deg, f"{rot_deg}°")
                base_tag = f"{base_tag} {rot_short}"
            tag = base_tag + ("" if box.enabled else " (제외)")
            tag_w = max(34.0, tag_fm.horizontalAdvance(tag) + 12.0)
            tag_x = min(r.left(), max(4.0, float(self.width()) - tag_w - 4.0))
            tag_rect = QRectF(tag_x, max(4.0, sr.top() - 20.0), tag_w, 17.0)
            p.setPen(Qt.NoPen)
            p.setBrush(badge_bg)
            p.drawRoundedRect(tag_rect, 3, 3)
            p.setPen(QColor("#0b0f14") if is_sel else QColor("#f8fafc"))
            p.setFont(tag_font)
            p.drawText(tag_rect, Qt.AlignCenter, tag)

            # Slider-adjusted indicator pill next to top tag when Tab 2 sliders are non-default
            if has_slider:
                sld_font = QFont(_MONO_FONT, 7, QFont.Bold)
                sld_fm = QFontMetricsF(sld_font)
                sld_txt = "SLD"
                sld_w = sld_fm.horizontalAdvance(sld_txt) + 10.0
                sld_x = tag_rect.right() + 3.0
                if sld_x + sld_w <= float(self.width()) - 4.0:
                    sld_rect = QRectF(sld_x, tag_rect.top(), sld_w, 17.0)
                    p.setPen(Qt.NoPen)
                    p.setBrush(QColor("#0284c7"))
                    p.drawRoundedRect(sld_rect, 3, 3)
                    p.setPen(QColor("#e0f2fe"))
                    p.setFont(sld_font)
                    p.drawText(sld_rect, Qt.AlignCenter, sld_txt)

            # Compact CMY·D overlay badge near bottom of frame box when adjusted
            if cmyd_txt and r.width() >= 44.0:
                cmy_font = QFont(_MONO_FONT, 7, QFont.Bold)
                cmy_fm = QFontMetricsF(cmy_font)
                cw = min(r.width() - 4.0, cmy_fm.horizontalAdvance(cmyd_txt) + 10.0)
                ch = 15.0
                crect = QRectF(r.center().x() - cw * 0.5, r.bottom() - ch - 3.0, cw, ch)
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(15, 23, 42, 200))
                p.drawRoundedRect(crect, 3, 3)
                p.setPen(QColor("#fde68a") if is_sel else QColor("#e2e8f0"))
                p.setFont(cmy_font)
                p.drawText(crect, Qt.AlignCenter, cmyd_txt)
