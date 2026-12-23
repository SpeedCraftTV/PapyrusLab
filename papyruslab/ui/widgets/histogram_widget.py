"""Interactive scientific histogram widget."""

from __future__ import annotations

import math
from typing import Optional, cast

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QMouseEvent, QPainter, QPaintEvent, QPen, QStandardItemModel
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from papyruslab.core.histogram import (
    HistogramError,
    HistogramResult,
    HistogramStatistics,
    calculate_histogram,
)
from papyruslab.core.processing import InvalidOperationError
from papyruslab.i18n.translator import Translator


def _log_tick_value(fraction: float, transformed_maximum: float) -> float:
    """Convert a normalized log1p axis position back to an effect count."""
    return float(np.expm1(fraction * transformed_maximum))


class HistogramWidget(QWidget):
    """Display a histogram calculated from the original scientific image."""

    def __init__(self, translator: Optional[Translator] = None):
        super().__init__()
        self.translator = translator or Translator()
        self.current_image: Optional[np.ndarray] = None
        self.original_image: Optional[np.ndarray] = None
        self.processed_image: Optional[np.ndarray] = None
        self.result: Optional[HistogramResult] = None
        self.analysis_error: Optional[str] = None
        self.no_finite_values = False
        self._statistics_cache_key: Optional[tuple[int, str]] = None
        self._statistics_cache: Optional[HistogramStatistics] = None
        self._hover_index: Optional[int] = None
        self._plot_rect = (0, 0, 0, 0)
        self._display_groups: list[tuple[int, int, int]] = []

        self.channel_combo = QComboBox()
        self.channel_combo.currentIndexChanged.connect(self._recalculate)
        self.source_combo = QComboBox()
        self.source_combo.addItem("", "original")
        self.source_combo.addItem("", "processed")
        self.source_combo.currentIndexChanged.connect(self._source_changed)
        self.bins_spinbox = QSpinBox()
        self.bins_spinbox.setRange(1, 4096)
        self.bins_spinbox.setValue(256)
        self.bins_spinbox.valueChanged.connect(lambda _: self._recalculate(reuse_statistics=True))
        self.scale_combo = QComboBox()
        self.scale_combo.currentIndexChanged.connect(self.plot_update)

        self.statistics_label = QLabel()
        self.statistics_label.setWordWrap(True)
        self.hover_label = QLabel()
        self.source_label = QLabel()
        self.source_label.setWordWrap(True)
        self.plot = _HistogramPlot(self)

        controls = QFormLayout()
        self.source_form_label = QLabel()
        self.channel_form_label = QLabel()
        self.bins_form_label = QLabel()
        self.scale_form_label = QLabel()
        controls.addRow(self.source_form_label, self.source_combo)
        controls.addRow(self.channel_form_label, self.channel_combo)
        controls.addRow(self.bins_form_label, self.bins_spinbox)
        controls.addRow(self.scale_form_label, self.scale_combo)

        self.controls_group = QGroupBox()
        self.controls_group.setLayout(controls)
        self.statistics_group = QGroupBox()
        statistics_layout = QVBoxLayout()
        statistics_layout.addWidget(self.statistics_label)
        statistics_layout.addWidget(self.hover_label)
        statistics_layout.addWidget(self.source_label)
        self.statistics_group.setLayout(statistics_layout)

        layout = QVBoxLayout()
        layout.addWidget(self.controls_group)
        layout.addWidget(self.plot, 1)
        layout.addWidget(self.statistics_group)
        self.setLayout(layout)
        self.setMinimumWidth(230)
        self.retranslate_ui()
        self.clear()

    def retranslate_ui(self) -> None:
        """Update labels and channel names without changing the data."""
        self.controls_group.setTitle(self.translator._("histogram_controls"))
        self.statistics_group.setTitle(self.translator._("histogram_statistics"))
        self.source_form_label.setText(self.translator._("histogram_source"))
        self.channel_form_label.setText(self.translator._("histogram_channel"))
        self.bins_form_label.setText(self.translator._("histogram_bins"))
        self.scale_form_label.setText(self.translator._("histogram_scale"))
        current_source = self.source_combo.currentData()
        self.source_combo.blockSignals(True)
        self.source_combo.setItemText(
            0,
            self.translator._("histogram_source_original"),
        )
        self.source_combo.setItemText(
            1,
            self.translator._("histogram_source_processed"),
        )
        if current_source is not None:
            index = self.source_combo.findData(current_source)
            if index >= 0:
                self.source_combo.setCurrentIndex(index)
        self.source_combo.blockSignals(False)
        self.scale_combo.blockSignals(True)
        current_scale = self.scale_combo.currentData()
        self.scale_combo.clear()
        self.scale_combo.addItem(self.translator._("histogram_linear"), "linear")
        self.scale_combo.addItem(self.translator._("histogram_log1p"), "log")
        if current_scale is not None:
            index = self.scale_combo.findData(current_scale)
            if index >= 0:
                self.scale_combo.setCurrentIndex(index)
        self.scale_combo.blockSignals(False)
        self._populate_channels(self.channel_combo.currentData())
        self._update_text()

    def _populate_channels(self, selected: Optional[str] = None) -> None:
        self.channel_combo.blockSignals(True)
        self.channel_combo.clear()
        channels = [
            ("all", self.translator._("histogram_channel_all")),
            ("gray", self.translator._("histogram_channel_gray")),
            ("red", self.translator._("histogram_channel_red")),
            ("green", self.translator._("histogram_channel_green")),
            ("blue", self.translator._("histogram_channel_blue")),
            ("alpha", self.translator._("histogram_channel_alpha")),
        ]
        for value, label in channels:
            self.channel_combo.addItem(label, value)
        default = (
            "gray" if self.current_image is not None and self.current_image.ndim == 2 else "all"
        )
        index = self.channel_combo.findData(selected or default)
        self.channel_combo.setCurrentIndex(index if index >= 0 else 0)
        self._update_channel_availability()
        if not self._channel_available(self.channel_combo.currentData()):
            fallback = (
                "gray" if self.current_image is not None and self.current_image.ndim == 2 else "all"
            )
            fallback_index = self.channel_combo.findData(fallback)
            self.channel_combo.setCurrentIndex(fallback_index if fallback_index >= 0 else 0)
        self.channel_combo.blockSignals(False)

    def _channel_available(self, value: Optional[str]) -> bool:
        if self.current_image is None:
            return False
        if self.current_image.ndim == 2:
            return value == "gray"
        if value == "alpha":
            return bool(self.current_image.shape[2] == 4)
        return value in ("all", "red", "green", "blue")

    def _update_channel_availability(self) -> None:
        for index in range(self.channel_combo.count()):
            value = self.channel_combo.itemData(index)
            enabled = self._channel_available(value)
            item = cast(QStandardItemModel, self.channel_combo.model()).item(index)
            if item is not None:
                item.setEnabled(enabled)

    def plot_update(self) -> None:
        """Refresh the plot after a display-only control changes."""
        self.plot.update()

    def set_image(self, image: Optional[np.ndarray]) -> None:
        """Set the scientific image reference and recalculate its histogram."""
        self.original_image = None if image is None else np.asarray(image)
        self._select_source_image()
        self._statistics_cache_key = None
        self._statistics_cache = None
        self._populate_channels(None)
        self._recalculate()

    def set_processed_image(self, image: Optional[np.ndarray]) -> None:
        """Set the processed scientific image used by the source selector."""
        self.processed_image = None if image is None else np.asarray(image)
        if self.source_combo.currentData() == "processed":
            self._select_source_image()
            self._statistics_cache_key = None
            self._statistics_cache = None
            self._populate_channels(None)
            self._recalculate()

    def _select_source_image(self) -> None:
        source = self.source_combo.currentData()
        if source == "processed":
            self.current_image = self.processed_image
        else:
            self.current_image = self.original_image

    def _source_changed(self) -> None:
        self._select_source_image()
        self._statistics_cache_key = None
        self._statistics_cache = None
        self._populate_channels(None)
        self._recalculate()

    def clear(self) -> None:
        """Remove the image and all calculated values."""
        self.current_image = None
        self.original_image = None
        self.processed_image = None
        self.result = None
        self.analysis_error = None
        self.no_finite_values = False
        self._statistics_cache_key = None
        self._statistics_cache = None
        self._hover_index = None
        self._display_groups = []
        self._populate_channels(None)
        self._update_text()
        self.plot.update()

    def _recalculate(self, reuse_statistics: bool = False) -> None:
        if self.current_image is None:
            self.result = None
            self.analysis_error = None
            self.no_finite_values = False
        else:
            channel = self.channel_combo.currentData() or "all"
            cache_key = (id(self.current_image), channel)
            statistics_override = (
                self._statistics_cache
                if reuse_statistics and cache_key == self._statistics_cache_key
                else None
            )
            try:
                if (
                    self.current_image.dtype.kind == "f"
                    and not np.isfinite(self.current_image).any()
                ):
                    self.result = None
                    self.no_finite_values = True
                    self.analysis_error = None
                    self._update_text()
                    self.plot.update()
                    return
                if self.current_image.dtype.kind == "f":
                    self.result = calculate_histogram(
                        self.current_image,
                        channel=channel,
                        bins=self.bins_spinbox.value(),
                        domain_mode="observed",
                        statistics_override=statistics_override,
                    )
                else:
                    self.result = calculate_histogram(
                        self.current_image,
                        channel=channel,
                        bins=self.bins_spinbox.value(),
                        statistics_override=statistics_override,
                    )
                if statistics_override is None:
                    self._statistics_cache_key = cache_key
                    self._statistics_cache = self.result.statistics
                self.analysis_error = None
                self.no_finite_values = False
            except (HistogramError, InvalidOperationError, TypeError) as exc:
                self.result = None
                self.analysis_error = str(exc)
                self.no_finite_values = False
        self._hover_index = None
        self._update_text()
        self.plot.update()

    def _update_text(self) -> None:
        if self.result is None:
            if self.no_finite_values:
                self.statistics_label.setText(self.translator._("histogram_no_finite_values"))
            elif self.analysis_error is not None:
                self.statistics_label.setText(
                    f"{self.translator._('histogram_error')}: {self.analysis_error}"
                )
            else:
                self.statistics_label.setText(self.translator._("histogram_no_data"))
            self.hover_label.clear()
            self.source_label.setText(
                f"{self.translator._('histogram_source')}: "
                f"{self.translator._('histogram_source_' + str(self.source_combo.currentData()))}"
            )
            return
        stats = self.result.statistics
        if stats.minimum is None:
            values = self.translator._("histogram_no_finite_values")
        else:
            excluded = (
                f"{self.translator._('histogram_underflow')}: {self.result.underflow_count}; "
                f"{self.translator._('histogram_overflow')}: {self.result.overflow_count}; "
                f"{self.translator._('histogram_nan')}: {self.result.nan_count}; "
                f"{self.translator._('histogram_pos_inf')}: "
                f"{self.result.positive_infinity_count}; "
                f"{self.translator._('histogram_neg_inf')}: "
                f"{self.result.negative_infinity_count}"
            )
            values = (
                f"{self.translator._('histogram_count')}: {stats.sample_count}\n"
                f"{self.translator._('histogram_finite')}: {stats.finite_count}\n"
                f"{self.translator._('histogram_min')}: {stats.minimum:.6g}\n"
                f"{self.translator._('histogram_max')}: {stats.maximum:.6g}\n"
                f"{self.translator._('histogram_mean')}: {stats.mean:.6g}\n"
                f"{self.translator._('histogram_std')}: {stats.standard_deviation:.6g}\n"
                f"{self.translator._('histogram_excluded')}: {excluded}\n"
                f"{self.translator._('histogram_classes')}: {self.result.counts.size}; "
                f"{self.translator._('histogram_bars')}: {len(self._display_groups)}"
            )
        self.statistics_label.setText(values)
        self.source_label.setText(
            f"{self.translator._('histogram_source')}: "
            f"{self.translator._('histogram_source_' + str(self.source_combo.currentData()))}; "
            f"{self.translator._('histogram_channel_value_' + self.result.channel)}; "
            f"{self.translator._('histogram_domain_' + self.result.domain_mode)}"
        )
        self._update_hover_text()

    def _update_hover_text(self) -> None:
        if self.result is None or self._hover_index is None:
            self.hover_label.clear()
            return
        if self._hover_index >= len(self._display_groups):
            self.hover_label.clear()
            return
        start, end, count = self._display_groups[self._hover_index]
        edges = self.result.bin_edges
        if end >= len(edges):
            self.hover_label.clear()
            return
        self.hover_label.setText(
            f"{self.translator._('histogram_bin')}: "
            f"{edges[start]:.6g} – {edges[end]:.6g}  "
            f"{self.translator._('histogram_effect_count')}: {count}"
        )

    def _grouped_bars(self, width: int) -> list[tuple[int, int, int]]:
        if self.result is None or self.result.counts.size == 0:
            return []
        class_count = self.result.counts.size
        bar_count = min(class_count, max(1, width))
        groups: list[tuple[int, int, int]] = []
        for index in range(bar_count):
            start = (index * class_count) // bar_count
            end = ((index + 1) * class_count) // bar_count
            if end <= start:
                continue
            groups.append((start, end, int(self.result.counts[start:end].sum())))
        return groups


class _HistogramPlot(QWidget):
    """Paint-only child so controls and plot remain independently resizable."""

    def __init__(self, owner: HistogramWidget):
        super().__init__(owner)
        self.owner = owner
        self.setMinimumHeight(140)
        self.setMouseTracking(True)

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        left, top, right, bottom = 60, 16, self.width() - 12, self.height() - 38
        self.owner._plot_rect = (left, top, right, bottom)
        painter.setPen(QPen(Qt.GlobalColor.gray, 1))
        painter.drawLine(left, bottom, right, bottom)
        painter.drawLine(left, top, left, bottom)
        result = self.owner.result
        if result is None or result.counts.size == 0:
            return
        groups = self.owner._grouped_bars(max(1, right - left))
        if groups != self.owner._display_groups:
            self.owner._display_groups = groups
            self.owner._update_text()
        counts = np.asarray([count for _, _, count in groups], dtype=np.float64)
        values = np.log1p(counts) if self.owner.scale_combo.currentData() == "log" else counts
        maximum = float(np.max(values))
        width = (right - left) / max(1, len(values))
        scale_maximum = max(maximum, 1.0)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(Qt.GlobalColor.cyan)
        for index, value in enumerate(values):
            height = (bottom - top) * float(value) / scale_maximum
            painter.drawRect(
                int(left + index * width),
                int(bottom - height),
                max(1, math.ceil(width)),
                int(height),
            )
        painter.setPen(QPen(Qt.GlobalColor.lightGray, 1))
        for fraction in (0.0, 0.5, 1.0):
            x = int(left + fraction * (right - left))
            value = result.lower + fraction * (result.upper - result.lower)
            painter.drawLine(x, bottom, x, bottom + 4)
            painter.drawText(
                x - 45, bottom + 6, 90, 18, Qt.AlignmentFlag.AlignCenter, f"{value:.5g}"
            )
        for fraction in (0.0, 0.5, 1.0):
            y = int(bottom - fraction * (bottom - top))
            if self.owner.scale_combo.currentData() == "log":
                value = _log_tick_value(fraction, maximum)
            else:
                value = fraction * scale_maximum
            painter.drawLine(left - 4, y, left, y)
            painter.drawText(0, y - 9, left - 8, 18, Qt.AlignmentFlag.AlignRight, f"{value:.5g}")
        painter.drawText(
            left,
            self.height() - 20,
            right - left,
            18,
            Qt.AlignmentFlag.AlignCenter,
            self.owner.translator._("histogram_intensity_axis"),
        )
        painter.save()
        painter.translate(12, bottom)
        painter.rotate(-90)
        painter.drawText(
            0,
            0,
            bottom - top,
            18,
            Qt.AlignmentFlag.AlignCenter,
            self.owner.translator._("histogram_count_axis"),
        )
        painter.restore()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        result = self.owner.result
        if result is None:
            return
        left, _, right, _ = self.owner._plot_rect
        x = event.position().x()
        groups = self.owner._display_groups
        if left <= x <= right and groups:
            group_index = min(
                len(groups) - 1,
                max(0, int((x - left) / max(1, right - left) * len(groups))),
            )
            self.owner._hover_index = group_index
            self.owner._update_hover_text()
        else:
            self.owner._hover_index = None
            self.owner._update_hover_text()

    def leaveEvent(self, event) -> None:
        self.owner._hover_index = None
        self.owner._update_hover_text()
        super().leaveEvent(event)
