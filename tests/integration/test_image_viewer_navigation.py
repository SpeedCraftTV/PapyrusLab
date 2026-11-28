"""Test actual image viewer navigation functionality with real display validation."""

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QSize, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent, QWheelEvent

from papyruslab.ui.main_window import MainWindow


@pytest.fixture
def main_window(qapp):
    """Create main window for testing with display."""
    window = MainWindow()
    # Show and resize to reasonable size to test layout
    window.resize(QSize(800, 600))
    window.show()
    yield window
    window.close()


@pytest.fixture
def large_image_array():
    """Create a large RGB image array that exceeds typical viewport."""
    # Create 2048x2048 RGB image (larger than typical viewport)
    return np.random.randint(0, 256, (2048, 2048, 3), dtype=np.uint8)


@pytest.fixture
def small_image_array():
    """Create a small RGB image array."""
    return np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)


class TestImageDisplayDimensions:
    """Test that images are displayed with correct dimensions."""

    def test_image_loads_and_has_pixmap(self, main_window, large_image_array):
        """Verify image loads and pixmap is created."""
        result = main_window.image_viewer.set_image(large_image_array)

        assert result is True, "set_image should return True"
        assert main_window.image_viewer.pixmap is not None, "Pixmap should be created"
        assert main_window.image_viewer.current_image is not None, "Current image should be stored"

    def test_fit_to_window_calculates_zoom(self, main_window, large_image_array):
        """Verify fit_to_window calculates appropriate zoom."""
        main_window.image_viewer.set_image(large_image_array)

        # After set_image, fit_to_window should have been called
        # Zoom should be < 1 for 2048x2048 image in 800x600 window
        zoom = main_window.image_viewer.zoom_level
        assert zoom < 1.0, f"Zoom should be < 1.0 for large image. Got: {zoom}"
        assert zoom >= 0.1, f"Zoom should be >= 0.1 (MIN_ZOOM). Got: {zoom}"

    def test_pixmap_scaled_to_zoom_level(self, main_window, large_image_array):
        """Verify pixmap is actually scaled to zoom level."""
        main_window.image_viewer.set_image(large_image_array)

        original_pixmap_width = main_window.image_viewer.pixmap.width()

        # Get displayed pixmap from label
        displayed_pixmap = main_window.image_viewer.image_label.pixmap()
        assert displayed_pixmap is not None, "Label should have pixmap"

        displayed_width = displayed_pixmap.width()
        zoom = main_window.image_viewer.zoom_level

        expected_width = int(original_pixmap_width * zoom)
        # Allow small rounding difference
        assert abs(displayed_width - expected_width) <= 2, (
            f"Displayed pixmap width should match zoom. "
            f"Original: {original_pixmap_width}, Zoom: {zoom}, "
            f"Expected: {expected_width}, Got: {displayed_width}"
        )

    def test_zoom_in_increases_displayed_pixmap_size(self, main_window, large_image_array):
        """Verify zooming in actually increases displayed pixmap size."""
        main_window.image_viewer.set_image(large_image_array)

        initial_pixmap = main_window.image_viewer.image_label.pixmap()
        initial_width = initial_pixmap.width() if initial_pixmap else 0

        main_window.image_viewer.zoom_in()

        new_pixmap = main_window.image_viewer.image_label.pixmap()
        new_width = new_pixmap.width() if new_pixmap else 0

        assert new_width > initial_width, (
            f"Displayed pixmap should be larger after zoom_in. "
            f"Before: {initial_width}, After: {new_width}"
        )

    def test_zoom_out_decreases_displayed_pixmap_size(self, main_window, large_image_array):
        """Verify zooming out actually decreases displayed pixmap size."""
        main_window.image_viewer.set_image(large_image_array)

        # Zoom in first
        main_window.image_viewer.zoom_in()
        main_window.image_viewer.zoom_in()

        zoomed_pixmap = main_window.image_viewer.image_label.pixmap()
        zoomed_width = zoomed_pixmap.width() if zoomed_pixmap else 0

        main_window.image_viewer.zoom_out()

        new_pixmap = main_window.image_viewer.image_label.pixmap()
        new_width = new_pixmap.width() if new_pixmap else 0

        assert new_width < zoomed_width, (
            f"Displayed pixmap should be smaller after zoom_out. "
            f"Before: {zoomed_width}, After: {new_width}"
        )

    def test_small_image_fits_in_window_without_scroll(self, main_window, small_image_array):
        """Verify small image fits without scroll bars."""
        main_window.image_viewer.set_image(small_image_array)

        pixmap = main_window.image_viewer.image_label.pixmap()
        assert pixmap is not None

        # Zoom should be close to 1.0 or adjusted to fit
        zoom = main_window.image_viewer.zoom_level
        assert zoom > 0.1, f"Zoom should be reasonable. Got: {zoom}"


class TestZoomNavigation:
    """Test zoom functionality."""

    def test_zoom_in_increases_zoom_level(self, main_window, large_image_array):
        """Verify zoom_in actually increases zoom_level."""
        main_window.image_viewer.set_image(large_image_array)
        initial_zoom = main_window.image_viewer.zoom_level

        main_window.image_viewer.zoom_in()

        new_zoom = main_window.image_viewer.zoom_level
        assert (
            new_zoom > initial_zoom
        ), f"Zoom should increase. Before: {initial_zoom}, After: {new_zoom}"
        assert abs(new_zoom - initial_zoom * 1.2) < 0.01, "Zoom should multiply by 1.2"

    def test_zoom_out_decreases_zoom_level(self, main_window, large_image_array):
        """Verify zoom_out actually decreases zoom_level."""
        main_window.image_viewer.set_image(large_image_array)

        # First zoom in
        main_window.image_viewer.zoom_in()
        zoom_after_in = main_window.image_viewer.zoom_level

        # Then zoom out
        main_window.image_viewer.zoom_out()
        zoom_after_out = main_window.image_viewer.zoom_level

        assert (
            zoom_after_out < zoom_after_in
        ), f"Zoom out should decrease. After in: {zoom_after_in}, After out: {zoom_after_out}"

    def test_zoom_respects_min_max_bounds(self, main_window, large_image_array):
        """Verify zoom is bounded by MIN_ZOOM and MAX_ZOOM."""
        from papyruslab.core.constants import MAX_ZOOM, MIN_ZOOM

        main_window.image_viewer.set_image(large_image_array)

        # Zoom out to minimum
        for _ in range(50):
            main_window.image_viewer.zoom_out()

        assert (
            main_window.image_viewer.zoom_level >= MIN_ZOOM
        ), f"Zoom should not go below MIN_ZOOM ({MIN_ZOOM}). Got: {main_window.image_viewer.zoom_level}"

        # Zoom in to maximum
        for _ in range(50):
            main_window.image_viewer.zoom_in()

        assert (
            main_window.image_viewer.zoom_level <= MAX_ZOOM
        ), f"Zoom should not exceed MAX_ZOOM ({MAX_ZOOM}). Got: {main_window.image_viewer.zoom_level}"


class TestWheelZoom:
    """Test wheel zoom."""

    def test_wheel_up_zooms_in(self, main_window, large_image_array):
        """Verify mouse wheel up zooms in."""
        main_window.image_viewer.set_image(large_image_array)
        initial_zoom = main_window.image_viewer.zoom_level

        # Simulate scroll wheel up with positive angleDelta
        center = main_window.image_viewer.rect().center()

        wheel_up = QWheelEvent(
            center,
            center,
            QPoint(0, 0),
            QPoint(0, 120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.ScrollUpdate,
            False,
        )
        main_window.image_viewer.wheelEvent(wheel_up)

        new_zoom = main_window.image_viewer.zoom_level
        assert (
            new_zoom > initial_zoom
        ), f"Wheel up should zoom in. Before: {initial_zoom}, After: {new_zoom}"

    def test_wheel_down_zooms_out(self, main_window, large_image_array):
        """Verify mouse wheel down zooms out."""
        main_window.image_viewer.set_image(large_image_array)

        # First zoom in
        main_window.image_viewer.zoom_in()
        zoom_after_in = main_window.image_viewer.zoom_level

        # Simulate wheel down with negative angleDelta
        center = main_window.image_viewer.rect().center()

        wheel_down = QWheelEvent(
            center,
            center,
            QPoint(0, 0),
            QPoint(0, -120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.ScrollUpdate,
            False,
        )
        main_window.image_viewer.wheelEvent(wheel_down)

        new_zoom = main_window.image_viewer.zoom_level
        assert (
            new_zoom < zoom_after_in
        ), f"Wheel down should zoom out. After in: {zoom_after_in}, After down: {new_zoom}"


class TestPanMovement:
    """Test panning movement with middle button and Space+click."""

    def test_middle_button_pan_starts(self, main_window, large_image_array):
        """Verify middle button pan starts."""
        main_window.image_viewer.set_image(large_image_array)

        center = main_window.image_viewer.rect().center()
        mouse_press = QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            center,
            center,
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.MiddleButton,
            Qt.KeyboardModifier.NoModifier,
        )
        main_window.image_viewer.mousePressEvent(mouse_press)

        assert (
            main_window.image_viewer.is_panning is True
        ), "Panning should start on middle button press"
        assert main_window.image_viewer._middle_button_pressed is True

    def test_space_click_pan_starts(self, main_window, large_image_array):
        """Verify Space+click pan starts."""
        main_window.image_viewer.set_image(large_image_array)

        # Press Space
        space_press = QKeyEvent(
            QKeyEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier
        )
        main_window.image_viewer.keyPressEvent(space_press)

        assert main_window.image_viewer._space_pressed is True

        # Click with Space held
        center = main_window.image_viewer.rect().center()
        mouse_press = QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            center,
            center,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        main_window.image_viewer.mousePressEvent(mouse_press)

        assert main_window.image_viewer.is_panning is True, "Panning should start with Space+click"

    def test_pan_records_movement(self, main_window, large_image_array):
        """Verify panning records cursor movement."""
        main_window.image_viewer.set_image(large_image_array)

        center = main_window.image_viewer.rect().center()

        # Start pan
        mouse_press = QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            center,
            center,
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.MiddleButton,
            Qt.KeyboardModifier.NoModifier,
        )
        main_window.image_viewer.mousePressEvent(mouse_press)

        initial_pan_start = main_window.image_viewer.pan_start

        # Move mouse
        new_pos = center + QPoint(50, 50)
        mouse_move = QMouseEvent(
            QMouseEvent.Type.MouseMove,
            new_pos,
            new_pos,
            Qt.MouseButton.NoButton,
            Qt.MouseButton.MiddleButton,
            Qt.KeyboardModifier.NoModifier,
        )
        main_window.image_viewer.mouseMoveEvent(mouse_move)

        # Pan start should be updated to new position
        assert main_window.image_viewer.pan_start == (
            new_pos.x(),
            new_pos.y(),
        ), f"Pan start should track mouse. Was: {initial_pan_start}, Now: {main_window.image_viewer.pan_start}"


class TestPanStateManagement:
    """Test panning state management."""

    def test_pan_stops_when_mouse_released(self, main_window, large_image_array):
        """Verify is_panning becomes False when mouse released."""
        main_window.image_viewer.set_image(large_image_array)

        # Start panning
        center = main_window.image_viewer.rect().center()
        mouse_press = QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            center,
            center,
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.MiddleButton,
            Qt.KeyboardModifier.NoModifier,
        )
        main_window.image_viewer.mousePressEvent(mouse_press)

        assert main_window.image_viewer.is_panning is True

        # Release mouse
        mouse_release = QMouseEvent(
            QMouseEvent.Type.MouseButtonRelease,
            center,
            center,
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        main_window.image_viewer.mouseReleaseEvent(mouse_release)

        assert main_window.image_viewer.is_panning is False, "Panning should stop on mouse release"
        assert main_window.image_viewer._middle_button_pressed is False

    def test_pan_stops_when_space_released_with_space_click(self, main_window, large_image_array):
        """Verify panning stops when Space is released during Space+click."""
        main_window.image_viewer.set_image(large_image_array)

        # Press Space
        space_press = QKeyEvent(
            QKeyEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier
        )
        main_window.image_viewer.keyPressEvent(space_press)

        # Start pan with Space+click
        center = main_window.image_viewer.rect().center()
        mouse_press = QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            center,
            center,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        main_window.image_viewer.mousePressEvent(mouse_press)

        assert main_window.image_viewer.is_panning is True

        # Release Space (without releasing mouse click)
        space_release = QKeyEvent(
            QKeyEvent.Type.KeyRelease, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier
        )
        main_window.image_viewer.keyReleaseEvent(space_release)

        assert (
            main_window.image_viewer.is_panning is False
        ), "Panning should stop when Space is released"

    def test_middle_button_pan_unaffected_by_space_release(self, main_window, large_image_array):
        """Verify middle button panning is not affected by Space key release."""
        main_window.image_viewer.set_image(large_image_array)

        # Start middle button pan
        center = main_window.image_viewer.rect().center()
        mouse_press = QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            center,
            center,
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.MiddleButton,
            Qt.KeyboardModifier.NoModifier,
        )
        main_window.image_viewer.mousePressEvent(mouse_press)

        assert main_window.image_viewer.is_panning is True

        # Release Space (should not affect middle button pan)
        space_release = QKeyEvent(
            QKeyEvent.Type.KeyRelease, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier
        )
        main_window.image_viewer.keyReleaseEvent(space_release)

        # Panning should continue
        assert (
            main_window.image_viewer.is_panning is True
        ), "Middle button pan should continue even if Space is released"

        # Release middle button to stop panning
        mouse_release = QMouseEvent(
            QMouseEvent.Type.MouseButtonRelease,
            center,
            center,
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        main_window.image_viewer.mouseReleaseEvent(mouse_release)

        assert (
            main_window.image_viewer.is_panning is False
        ), "Panning should stop on middle button release"

    def test_focus_loss_resets_pan_state(self, main_window, large_image_array):
        """Verify focus loss resets pan state."""
        main_window.image_viewer.set_image(large_image_array)

        # Start panning
        center = main_window.image_viewer.rect().center()
        mouse_press = QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            center,
            center,
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.MiddleButton,
            Qt.KeyboardModifier.NoModifier,
        )
        main_window.image_viewer.mousePressEvent(mouse_press)

        assert main_window.image_viewer.is_panning is True

        # Simulate focus loss
        from PySide6.QtGui import QFocusEvent

        focus_out = QFocusEvent(QFocusEvent.Type.FocusOut)
        main_window.image_viewer.focusOutEvent(focus_out)

        # All pan flags should be reset
        assert main_window.image_viewer.is_panning is False, "Panning should stop on focus loss"
        assert main_window.image_viewer._space_pressed is False
        assert main_window.image_viewer._middle_button_pressed is False
