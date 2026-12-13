# SPDX-License-Identifier: GPL-3.0-or-later
"""Real-time RGB / Luminance Histogram widget for Scan Studio for coolscan."""
from __future__ import annotations

import sys
from typing import Optional

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import QSizePolicy, QWidget

_UI_FONT = "Apple SD Gothic Neo" if sys.platform == "darwin" else "Malgun Gothic"


class HistogramWidget(QWidget):
    """Displays 256-bin RGB or grayscale luminance histogram with clipping stats."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumHeight(130)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self._has_data = False
        self._is_grayscale = False
        self._hist_r: Optional[np.ndarray] = None
        self._hist_g: Optional[np.ndarray] = None
        self._hist_b: Optional[np.ndarray] = None
        self._hist_luma: Optional[np.ndarray] = None
        self._mean_val = 0.0
        self._shadow_pct = 0.0
        self._high_pct = 0.0

    def set_image(self, rgb_u8: Optional[np.ndarray], is_grayscale: bool = False) -> None:
        self._is_grayscale = bool(is_grayscale)
        if rgb_u8 is None or rgb_u8.size == 0:
            self._has_data = False
            self._hist_r = self._hist_g = self._hist_b = self._hist_luma = None
            self.update()
            return

        arr = np.asarray(rgb_u8, dtype=np.uint8)
        if arr.ndim == 2:
            luma = arr
            hr = hg = hb = hl = np.bincount(luma.ravel(), minlength=256).astype(np.float32)
            self._is_grayscale = True
        else:
            r = arr[..., 0]
            g = arr[..., 1]
            b = arr[..., 2]
            luma_f = 0.299 * r + 0.587 * g + 0.114 * b
            luma = np.clip(luma_f, 0, 255).astype(np.uint8)
            hr = np.bincount(r.ravel(), minlength=256).astype(np.float32)
            hg = np.bincount(g.ravel(), minlength=256).astype(np.float32)
            hb = np.bincount(b.ravel(), minlength=256).astype(np.float32)
            hl = np.bincount(luma.ravel(), minlength=256).astype(np.float32)

        # Normalize using midtone peak [2:254] so solid borders don't flatten tonal curves
        if self._is_grayscale:
            peak = float(hl[2:254].max())
            if peak <= 0.0:
                peak = float(hl.max())
        else:
            peak = max(float(hr[2:254].max()), float(hg[2:254].max()), float(hb[2:254].max()), float(hl[2:254].max()))
            if peak <= 0.0:
                peak = max(float(hr.max()), float(hg.max()), float(hb.max()), float(hl.max()))
        scale = max(1.0, peak)

        self._hist_r = np.clip(hr / scale, 0.0, 1.0)
        self._hist_g = np.clip(hg / scale, 0.0, 1.0)
        self._hist_b = np.clip(hb / scale, 0.0, 1.0)
        self._hist_luma = np.clip(hl / scale, 0.0, 1.0)

        total_px = float(max(1, luma.size))
        self._mean_val = float(luma.mean())
        self._shadow_pct = 100.0 * float((luma <= 1).sum()) / total_px
        self._high_pct = 100.0 * float((luma >= 254).sum()) / total_px
        self._has_data = True
        self.update()

    @staticmethod
    def _build_curve_path(hist: np.ndarray, plot_rect: QRectF, closed: bool = True) -> QPainterPath:
        path = QPainterPath()
        x0 = plot_rect.left()
        y_base = plot_rect.bottom()
        w = plot_rect.width()
        h = plot_rect.height()
        if closed:
            path.moveTo(x0, y_base)
            for i in range(256):
                px = x0 + (i / 255.0) * w
                py = y_base - float(hist[i]) * h
                path.lineTo(px, py)
            path.lineTo(plot_rect.right(), y_base)
            path.closeSubpath()
        else:
            path.moveTo(x0, y_base - float(hist[0]) * h)
            for i in range(1, 256):
                px = x0 + (i / 255.0) * w
                py = y_base - float(hist[i]) * h
                path.lineTo(px, py)
        return path

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        outer = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QPen(QColor("#2b3240"), 1.0))
        p.setBrush(QColor("#0e1116"))
        p.drawRoundedRect(outer, 5, 5)

        footer_h = 20.0
        plot = outer.adjusted(6.0, 6.0, -6.0, -(footer_h + 4.0))

        # Subtle zone guides at 25%, 50%, 75%
        p.setPen(QPen(QColor("#1e2532"), 1.0, Qt.DashLine))
        for frac in (0.25, 0.50, 0.75):
            gx = plot.left() + plot.width() * frac
            p.drawLine(QPointF(gx, plot.top()), QPointF(gx, plot.bottom()))

        if not self._has_data or self._hist_luma is None:
            p.setPen(QColor("#64748b"))
            p.setFont(QFont(_UI_FONT, 9))
            p.drawText(plot, Qt.AlignCenter, "히스토그램 데이터 없음")
            return

        if self._is_grayscale:
            fill_path = self._build_curve_path(self._hist_luma, plot, closed=True)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(226, 232, 240, 105))
            p.drawPath(fill_path)
            line_path = self._build_curve_path(self._hist_luma, plot, closed=False)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor("#e2e8f0"), 1.3))
            p.drawPath(line_path)
        else:
            channels = [
                (self._hist_r, QColor(239, 68, 68, 65), QColor(239, 68, 68, 175)),
                (self._hist_g, QColor(34, 197, 94, 65), QColor(34, 197, 94, 175)),
                (self._hist_b, QColor(59, 130, 246, 65), QColor(59, 130, 246, 175)),
            ]
            for h_arr, fill_col, stroke_col in channels:
                if h_arr is None:
                    continue
                p.setPen(Qt.NoPen)
                p.setBrush(fill_col)
                p.drawPath(self._build_curve_path(h_arr, plot, closed=True))
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(stroke_col, 1.0))
                p.drawPath(self._build_curve_path(h_arr, plot, closed=False))

            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(248, 250, 252, 165), 1.1))
            p.drawPath(self._build_curve_path(self._hist_luma, plot, closed=False))

        footer = QRectF(outer.left() + 6.0, outer.bottom() - footer_h - 1.0, outer.width() - 12.0, footer_h)
        p.setPen(QColor("#94a3b8"))
        p.setFont(QFont(_UI_FONT, 8))
        stats_txt = f"평균 {self._mean_val:.0f}  ·  암부 {self._shadow_pct:.1f}%  ·  명부 {self._high_pct:.1f}%"
        p.drawText(footer, Qt.AlignCenter, stats_txt)
