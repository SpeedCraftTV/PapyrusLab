"""Test pan movement functionality with Space+click."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent


class TestPanMovement:
    """Test pan movement with Space + left click."""

    def test_space_key_enables_pan_mode(self, main_window, test_large_image_path, qtbot):
        """Test that Space key sets _space_pressed flag."""
        main_window.load_image(test_large_image_path)
        image_viewer = main_window.image_viewer

        # Initially Space is not pressed
        assert image_viewer._space_pressed is False

        # Simulate Space press
        space_event = QKeyEvent(
            QKeyEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier
        )
        image_viewer.keyPressEvent(space_event)

        # Space should now be pressed
        assert image_viewer._space_pressed is True

    def test_space_release_disables_pan_mode(self, main_window, test_large_image_path, qtbot):
        """Test that releasing Space clears pan mode."""
        main_window.load_image(test_large_image_path)
        image_viewer = main_window.image_viewer

        # Press Space
        space_press = QKeyEvent(
            QKeyEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier
        )
        image_viewer.keyPressEvent(space_press)
        assert image_viewer._space_pressed is True

        # Release Space
        space_release = QKeyEvent(
            QKeyEvent.Type.KeyRelease, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier
        )
        image_viewer.keyReleaseEvent(space_release)

        # Space should be released
        assert image_viewer._space_pressed is False

    def test_space_click_enables_panning(self, main_window, test_large_image_path, qtbot):
        """Test that Space + left click enables panning."""
        main_window.load_image(test_large_image_path)
        image_viewer = main_window.image_viewer

        # Simulate Space press
        space_press = QKeyEvent(
            QKeyEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier
        )
        image_viewer.keyPressEvent(space_press)

        # Click while Space is pressed
        center = image_viewer.rect().center()
        mouse_down = QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            center,
            center,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        image_viewer.mousePressEvent(mouse_down)

        # Panning should be enabled
        assert image_viewer.is_panning is True

    def test_space_release_stops_panning(self, main_window, test_large_image_path, qtbot):
        """Test that releasing Space stops panning."""
        main_window.load_image(test_large_image_path)
        image_viewer = main_window.image_viewer

        # Start panning with Space + click
        space_press = QKeyEvent(
            QKeyEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier
        )
        image_viewer.keyPressEvent(space_press)

        center = image_viewer.rect().center()
        mouse_down = QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            center,
            center,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        image_viewer.mousePressEvent(mouse_down)

        assert image_viewer.is_panning is True

        # Release Space
        space_release = QKeyEvent(
            QKeyEvent.Type.KeyRelease, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier
        )
        image_viewer.keyReleaseEvent(space_release)

        # Panning should stop
        assert image_viewer.is_panning is False
        assert image_viewer._space_pressed is False

    def test_middle_button_still_pans(self, main_window, test_large_image_path, qtbot):
        """Test that middle button panning still works."""
        main_window.load_image(test_large_image_path)
        image_viewer = main_window.image_viewer

        # Middle button without Space should enable panning
        center = image_viewer.rect().center()
        mouse_down = QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            center,
            center,
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.MiddleButton,
            Qt.KeyboardModifier.NoModifier,
        )
        image_viewer.mousePressEvent(mouse_down)

        assert image_viewer.is_panning is True
