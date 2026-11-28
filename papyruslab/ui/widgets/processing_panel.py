"""Processing panel widget for image operations."""

import logging
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from papyruslab.i18n.translator import Translator

logger = logging.getLogger(__name__)


class ProcessingPanel(QWidget):
    """
    Processing panel widget for image filters and restoration.

    Signals:
        brightness_changed: Emitted when brightness is adjusted
        contrast_changed: Emitted when contrast is adjusted
    """

    brightness_changed = Signal(int)
    contrast_changed = Signal(int)
    apply_requested = Signal(str, object)
    reset_requested = Signal()

    def __init__(self, translator: Optional[Translator] = None):
        """
        Initialize the processing panel.

        Args:
            translator: Translator instance for localization
        """
        super().__init__()
        self.translator = translator or Translator()

        # Store group boxes for retranslation
        self.filters_group: Optional[QGroupBox] = None
        self.brightness_group: Optional[QGroupBox] = None
        self.contrast_group: Optional[QGroupBox] = None
        self.btn_grayscale: Optional[QPushButton] = None
        self.btn_invert: Optional[QPushButton] = None
        self.btn_reset: Optional[QPushButton] = None
        self.btn_apply: Optional[QPushButton] = None

        self.setup_ui()

    def setup_ui(self):
        """Set up the UI."""
        layout = QVBoxLayout()
        layout.setSpacing(10)

        # Filters group
        self.filters_group = QGroupBox()
        filters_layout = QVBoxLayout()

        self.btn_grayscale = QPushButton()
        self.btn_grayscale.setEnabled(False)
        self.btn_grayscale.clicked.connect(self.on_grayscale)
        filters_layout.addWidget(self.btn_grayscale)

        self.btn_invert = QPushButton()
        self.btn_invert.clicked.connect(lambda: self._select_operation("invert"))
        filters_layout.addWidget(self.btn_invert)

        self.filters_group.setLayout(filters_layout)
        layout.addWidget(self.filters_group)

        # Brightness group
        self.brightness_group = QGroupBox()
        brightness_layout = QVBoxLayout()

        self.slider_brightness = QSlider(Qt.Orientation.Horizontal)
        self.slider_brightness.setMinimum(-100)
        self.slider_brightness.setMaximum(100)
        self.slider_brightness.setValue(0)
        self.slider_brightness.valueChanged.connect(self.on_brightness_changed)
        brightness_layout.addWidget(self.slider_brightness)

        self.label_brightness_value = QLabel("0")
        brightness_layout.addWidget(self.label_brightness_value)

        self.brightness_group.setLayout(brightness_layout)
        layout.addWidget(self.brightness_group)

        # Contrast group
        self.contrast_group = QGroupBox()
        contrast_layout = QVBoxLayout()

        self.slider_contrast = QSlider(Qt.Orientation.Horizontal)
        self.slider_contrast.setMinimum(-100)
        self.slider_contrast.setMaximum(100)
        self.slider_contrast.setValue(0)
        self.slider_contrast.valueChanged.connect(self.on_contrast_changed)
        contrast_layout.addWidget(self.slider_contrast)

        self.label_contrast_value = QLabel("0")
        contrast_layout.addWidget(self.label_contrast_value)

        self.contrast_group.setLayout(contrast_layout)
        layout.addWidget(self.contrast_group)

        self.operation_group = QGroupBox()
        operation_layout = QFormLayout()
        self.operation_combo = QComboBox()
        self.operation_combo.addItem("", "brightness")
        self.operation_combo.addItem("", "contrast")
        self.operation_combo.addItem("", "gamma")
        self.operation_combo.addItem("", "invert")
        self.operation_combo.addItem("", "clahe")
        self.operation_label = QLabel()
        operation_layout.addRow(self.operation_label, self.operation_combo)

        self.gamma_spinbox = QDoubleSpinBox()
        self.gamma_spinbox.setRange(0.01, 100.0)
        self.gamma_spinbox.setDecimals(2)
        self.gamma_spinbox.setValue(1.0)
        self.gamma_label = QLabel()
        operation_layout.addRow(self.gamma_label, self.gamma_spinbox)

        self.gamma_lower_spinbox = QDoubleSpinBox()
        self.gamma_lower_spinbox.setRange(-1e12, 1e12)
        self.gamma_lower_spinbox.setDecimals(6)
        self.gamma_lower_spinbox.setValue(0.0)
        self.gamma_lower_label = QLabel()
        operation_layout.addRow(self.gamma_lower_label, self.gamma_lower_spinbox)

        self.gamma_upper_spinbox = QDoubleSpinBox()
        self.gamma_upper_spinbox.setRange(-1e12, 1e12)
        self.gamma_upper_spinbox.setDecimals(6)
        self.gamma_upper_spinbox.setValue(1.0)
        self.gamma_upper_label = QLabel()
        operation_layout.addRow(self.gamma_upper_label, self.gamma_upper_spinbox)

        self.clahe_clip_spinbox = QDoubleSpinBox()
        self.clahe_clip_spinbox.setRange(0.01, 2_147_483_647.0)
        self.clahe_clip_spinbox.setDecimals(2)
        self.clahe_clip_spinbox.setValue(2.0)
        self.clahe_clip_label = QLabel()
        operation_layout.addRow(self.clahe_clip_label, self.clahe_clip_spinbox)

        grid_layout = QHBoxLayout()
        self.clahe_tiles_x_spinbox = QSpinBox()
        self.clahe_tiles_x_spinbox.setRange(1, 4096)
        self.clahe_tiles_x_spinbox.setValue(8)
        self.clahe_tiles_y_spinbox = QSpinBox()
        self.clahe_tiles_y_spinbox.setRange(1, 4096)
        self.clahe_tiles_y_spinbox.setValue(8)
        grid_layout.addWidget(self.clahe_tiles_x_spinbox)
        grid_layout.addWidget(self.clahe_tiles_y_spinbox)
        self.clahe_grid_label = QLabel()
        operation_layout.addRow(self.clahe_grid_label, grid_layout)
        self.operation_group.setLayout(operation_layout)
        layout.addWidget(self.operation_group)

        # Buttons
        self.btn_apply = QPushButton()
        self.btn_apply.clicked.connect(self.on_apply)
        layout.addWidget(self.btn_apply)

        self.btn_reset = QPushButton()
        self.btn_reset.clicked.connect(self.on_reset)
        layout.addWidget(self.btn_reset)

        self.processing_status = QLabel()
        self.processing_status.setWordWrap(True)
        layout.addWidget(self.processing_status)
        layout.addStretch()

        self.setLayout(layout)
        self.setStyleSheet("""
            QGroupBox {
                color: #E0E0E0;
                border: 1px solid #3C3C3C;
                border-radius: 4px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                left: 10px;
                padding: 0px 3px;
            }
            """)

        # Initialize texts
        self.retranslate_ui()

    def retranslate_ui(self):
        """Update all UI texts based on current language."""
        self.filters_group.setTitle(self.translator._("group_filters"))
        self.btn_grayscale.setText(self.translator._("button_grayscale"))
        self.btn_grayscale.setToolTip(self.translator._("processing_grayscale_unavailable"))
        self.btn_invert.setText(self.translator._("button_invert"))

        self.brightness_group.setTitle(self.translator._("group_brightness"))
        self.contrast_group.setTitle(self.translator._("group_contrast"))

        self.operation_group.setTitle(self.translator._("processing_operation"))
        labels = (
            "processing_brightness",
            "processing_contrast",
            "processing_gamma",
            "processing_invert",
            "processing_clahe",
        )
        current = self.operation_combo.currentData()
        self.operation_combo.blockSignals(True)
        for index, key in enumerate(labels):
            self.operation_combo.setItemText(index, self.translator._(key))
        if current is not None:
            selected = self.operation_combo.findData(current)
            if selected >= 0:
                self.operation_combo.setCurrentIndex(selected)
        self.operation_combo.blockSignals(False)
        self.operation_label.setText(self.translator._("processing_select"))
        self.gamma_label.setText(self.translator._("processing_gamma"))
        self.gamma_lower_label.setText(self.translator._("processing_domain_lower"))
        self.gamma_upper_label.setText(self.translator._("processing_domain_upper"))
        self.clahe_clip_label.setText(self.translator._("processing_clip_limit"))
        self.clahe_grid_label.setText(self.translator._("processing_tile_grid"))
        self.btn_apply.setText(self.translator._("button_apply"))
        self.btn_reset.setText(self.translator._("button_reset_all"))

    def on_grayscale(self):
        """Handle grayscale filter."""
        logger.info("Grayscale filter requested")

    def on_invert(self):
        """Handle invert filter."""
        self._select_operation("invert")

    def on_brightness_changed(self, value: int):
        """Handle brightness change."""
        self.label_brightness_value.setText(str(value))
        self.brightness_changed.emit(value)

    def on_contrast_changed(self, value: int):
        """Handle contrast change."""
        self.label_contrast_value.setText(str(value))
        self.contrast_changed.emit(value)

    def on_reset(self):
        """Reset all controls to default."""
        self.slider_brightness.setValue(0)
        self.slider_contrast.setValue(0)
        self.gamma_spinbox.setValue(1.0)
        self.gamma_lower_spinbox.setValue(0.0)
        self.gamma_upper_spinbox.setValue(1.0)
        self.clahe_clip_spinbox.setValue(2.0)
        self.clahe_tiles_x_spinbox.setValue(8)
        self.clahe_tiles_y_spinbox.setValue(8)
        self.processing_status.clear()
        self.reset_requested.emit()
        logger.info("Processing controls reset")

    def _select_operation(self, operation: str) -> None:
        index = self.operation_combo.findData(operation)
        if index >= 0:
            self.operation_combo.setCurrentIndex(index)

    def on_apply(self) -> None:
        """Emit the selected scientific operation and its current parameters."""
        operation = self.operation_combo.currentData()
        parameters = {
            "delta": self.slider_brightness.value(),
            "factor": 1.0 + self.slider_contrast.value() / 100.0,
            "gamma": self.gamma_spinbox.value(),
            "lower": self.gamma_lower_spinbox.value(),
            "upper": self.gamma_upper_spinbox.value(),
            "clip_limit": self.clahe_clip_spinbox.value(),
            "tile_grid_size": (
                self.clahe_tiles_x_spinbox.value(),
                self.clahe_tiles_y_spinbox.value(),
            ),
        }
        self.processing_status.setText(self.translator._("status_processing"))
        self.apply_requested.emit(str(operation), parameters)

    def set_status(self, message: str) -> None:
        """Display a translated processing message."""
        self.processing_status.setText(message)
