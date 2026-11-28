"""Processing panel widget for image operations."""

import logging
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QGroupBox,
    QLabel,
    QPushButton,
    QSlider,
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

        self.setup_ui()

    def setup_ui(self):
        """Set up the UI."""
        layout = QVBoxLayout()
        layout.setSpacing(10)

        # Filters group
        self.filters_group = QGroupBox()
        filters_layout = QVBoxLayout()

        self.btn_grayscale = QPushButton()
        self.btn_grayscale.clicked.connect(self.on_grayscale)
        filters_layout.addWidget(self.btn_grayscale)

        self.btn_invert = QPushButton()
        self.btn_invert.clicked.connect(self.on_invert)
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

        # Buttons
        self.btn_reset = QPushButton()
        self.btn_reset.clicked.connect(self.on_reset)
        layout.addWidget(self.btn_reset)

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
        self.btn_invert.setText(self.translator._("button_invert"))

        self.brightness_group.setTitle(self.translator._("group_brightness"))
        self.contrast_group.setTitle(self.translator._("group_contrast"))

        self.btn_reset.setText(self.translator._("button_reset_all"))

    def on_grayscale(self):
        """Handle grayscale filter."""
        logger.info("Grayscale filter requested")

    def on_invert(self):
        """Handle invert filter."""
        logger.info("Invert filter requested")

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
        logger.info("Processing controls reset")
