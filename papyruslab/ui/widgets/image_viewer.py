"""
Image viewer widget for displaying and interacting with images.

Provides zoom, pan, and basic navigation capabilities.
"""

import logging
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap, QWheelEvent
from PySide6.QtWidgets import QLabel, QScrollArea, QVBoxLayout, QWidget

logger = logging.getLogger(__name__)


class ImageViewer(QWidget):
    """
    Image viewer widget with zoom and pan capabilities.

    Signals:
        image_loaded: Emitted when image is loaded
        zoom_changed: Emitted when zoom level changes
    """

    image_loaded = Signal()
    zoom_changed = Signal(float)

    def __init__(self):
        """Initialize the image viewer."""
        super().__init__()

        self.current_image: Optional[np.ndarray] = None
        self.zoom_level = 1.0
        self.is_panning = False
        self.pan_start = (0, 0)
        self._space_pressed = False  # Track Space key state
        self._middle_button_pressed = False  # Track middle button state

        # Create scroll area and label for image display
        self.scroll_area = QScrollArea()
        self.scroll_area.setStyleSheet("QScrollArea { background-color: #1E1E1E; }")
        self.scroll_area.setWidgetResizable(True)

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("QLabel { background-color: #1E1E1E; }")

        self.scroll_area.setWidget(self.image_label)

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.scroll_area)
        self.setLayout(layout)

        # Set focus for keyboard events
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.pixmap: Optional[QPixmap] = None

    def set_image(self, image_array: np.ndarray) -> bool:
        """
        Set the image to display.

        Args:
            image_array: Numpy array (should be RGB for display)

        Returns:
            True if successful
        """
        try:
            if image_array is None or image_array.size == 0:
                logger.error("Invalid image array")
                return False

            self.current_image = image_array
            self.zoom_level = 1.0

            # Convert numpy array to QPixmap
            if len(image_array.shape) == 2:
                # Grayscale
                h, w = image_array.shape
                bytes_per_line = w
                q_img = QImage(
                    image_array.data, w, h, bytes_per_line, QImage.Format.Format_Grayscale8
                )
            elif image_array.shape[2] == 3:
                # RGB
                h, w, _ = image_array.shape
                bytes_per_line = 3 * w
                q_img = QImage(image_array.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            else:
                logger.error(f"Unsupported image shape: {image_array.shape}")
                return False

            self.pixmap = QPixmap.fromImage(q_img)
            self._update_display()
            self.fit_to_window()

            self.image_loaded.emit()
            logger.info(f"Image set: {image_array.shape}")
            return True

        except Exception as e:
            logger.error(f"Failed to set image: {e}")
            return False

    def zoom_in(self):
        """Increase zoom level."""
        self.set_zoom(self.zoom_level * 1.2)

    def zoom_out(self):
        """Decrease zoom level."""
        self.set_zoom(self.zoom_level / 1.2)

    def fit_to_window(self):
        """Fit image to window size."""
        if self.current_image is None:
            return

        # Get available space
        area_width = self.scroll_area.width() - 20
        area_height = self.scroll_area.height() - 20

        if area_width <= 0 or area_height <= 0:
            return

        h, w = self.current_image.shape[:2]

        zoom_x = area_width / w
        zoom_y = area_height / h

        self.set_zoom(min(zoom_x, zoom_y))

    def set_zoom(self, zoom: float):
        """
        Set zoom level.

        Args:
            zoom: Zoom factor (1.0 = 100%)
        """
        from papyruslab.core.constants import MAX_ZOOM, MIN_ZOOM

        zoom = max(MIN_ZOOM, min(MAX_ZOOM, zoom))

        if abs(zoom - self.zoom_level) > 0.001:
            self.zoom_level = zoom
            self._update_display()
            self.zoom_changed.emit(zoom)

    def get_zoom(self) -> float:
        """Get current zoom level."""
        return float(self.zoom_level)

    def clear(self):
        """Clear the displayed image."""
        self.current_image = None
        self.image_label.clear()
        self.zoom_level = 1.0
        self.pixmap = None

    def wheelEvent(self, event: QWheelEvent):
        """Handle mouse wheel for zooming."""
        if self.current_image is None:
            return

        delta = event.angleDelta().y()

        if delta > 0:
            self.zoom_in()
        else:
            self.zoom_out()

    def mousePressEvent(self, event):
        """Handle mouse press for panning.

        Pan modes:
        - Middle button click: instant pan mode
        - Space + left button: temporary pan mode while Space is held
        """
        if event.button() == Qt.MouseButton.MiddleButton:
            # Middle button always enables pan
            self.is_panning = True
            self._middle_button_pressed = True
            self.pan_start = (event.position().x(), event.position().y())
        elif event.button() == Qt.MouseButton.LeftButton and self._space_pressed:
            # Space + left click enables pan
            self.is_panning = True
            self.pan_start = (event.position().x(), event.position().y())

    def mouseMoveEvent(self, event):
        """Handle mouse move for panning."""
        if self.is_panning:
            current_pos = (event.position().x(), event.position().y())
            delta_x = int(current_pos[0] - self.pan_start[0])
            delta_y = int(current_pos[1] - self.pan_start[1])

            # Update scroll bars to implement panning
            h_scrollbar = self.scroll_area.horizontalScrollBar()
            v_scrollbar = self.scroll_area.verticalScrollBar()

            # Pan is opposite direction of scroll
            h_scrollbar.setValue(h_scrollbar.value() - delta_x)
            v_scrollbar.setValue(v_scrollbar.value() - delta_y)

            self.pan_start = current_pos

    def mouseReleaseEvent(self, event):
        """Handle mouse release."""
        if event.button() == Qt.MouseButton.MiddleButton:
            self.is_panning = False
            self._middle_button_pressed = False
        elif event.button() == Qt.MouseButton.LeftButton:
            # Only disable pan if Space is not pressed
            if not self._space_pressed:
                self.is_panning = False

    def keyPressEvent(self, event):
        """Handle keyboard shortcuts and Space for pan mode."""
        if event.key() == Qt.Key.Key_Space:
            if not event.isAutoRepeat():  # Avoid multiple triggers
                self._space_pressed = True
        elif event.key() == Qt.Key.Key_Plus or event.key() == Qt.Key.Key_Equal:
            self.zoom_in()
        elif event.key() == Qt.Key.Key_Minus:
            self.zoom_out()
        elif event.key() == Qt.Key.Key_0:
            self.fit_to_window()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        """Handle keyboard release."""
        if event.key() == Qt.Key.Key_Space:
            if not event.isAutoRepeat():
                self._space_pressed = False
                # Stop panning only if Space+click was used (not middle button)
                if not self._middle_button_pressed:
                    self.is_panning = False
        else:
            super().keyReleaseEvent(event)

    def focusOutEvent(self, event):
        """Handle focus loss - reset pan state."""
        self.is_panning = False
        self._space_pressed = False
        self._middle_button_pressed = False
        super().focusOutEvent(event)

    def _update_display(self):
        """Update the displayed image with current zoom."""
        if self.pixmap is None:
            return

        # Apply zoom
        scaled_pixmap = self.pixmap.scaledToWidth(
            int(self.pixmap.width() * self.zoom_level), Qt.TransformationMode.SmoothTransformation
        )

        self.image_label.setPixmap(scaled_pixmap)
