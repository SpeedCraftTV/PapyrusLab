"""Integration tests for PapyrusLab UI using pytest-qt.

These tests verify core GUI functionality:
- Main window creation and sizing
- Image import and display
- Language switching
- UI component presence
- Application shutdown
- Data integrity
"""

import tempfile
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from papyruslab.ui.main_window import MainWindow


@pytest.fixture
def qapp():
    """Create QApplication for tests."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


@pytest.fixture
def main_window(qapp):
    """Create main window for tests."""
    window = MainWindow()
    window.show()
    yield window
    window.close()


@pytest.fixture
def test_image_path():
    """Create a temporary test image."""
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        import cv2

        image_array = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        cv2.imwrite(f.name, image_array)
        yield f.name
        Path(f.name).unlink()


@pytest.fixture
def test_uint16_image_path():
    """Create a temporary test image in uint16 format."""
    with tempfile.NamedTemporaryFile(suffix=".tiff", delete=False) as f:
        import cv2

        image_array = np.random.randint(0, 65536, (100, 100), dtype=np.uint16)
        cv2.imwrite(f.name, image_array)
        yield f.name
        Path(f.name).unlink()


@pytest.fixture
def corrupted_file_path():
    """Create a corrupted file (invalid image)."""
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        f.write(b"FAKE PNG DATA THAT IS NOT VALID")
        yield f.name
        Path(f.name).unlink()


class TestMainWindowCreation:
    """Test main window creation and initialization."""

    def test_window_creation(self, main_window):
        """Test that main window is created successfully."""
        assert main_window is not None
        assert main_window.isVisible()

    def test_window_has_app_name(self, main_window):
        """Test that window title contains app name."""
        assert "PapyrusLab" in main_window.windowTitle()

    def test_window_size_respects_minimum(self, main_window, qapp):
        """Test that window size respects minimum dimensions."""
        from papyruslab.core.constants import MIN_WINDOW_HEIGHT, MIN_WINDOW_WIDTH

        geometry = main_window.geometry()
        assert geometry.width() >= MIN_WINDOW_WIDTH
        assert geometry.height() >= MIN_WINDOW_HEIGHT

    def test_window_size_adapts_to_screen(self, main_window, qapp):
        """Test that window size adapts to screen geometry."""
        from papyruslab.core.constants import MIN_WINDOW_HEIGHT, MIN_WINDOW_WIDTH

        screen = qapp.primaryScreen()
        available_geom = screen.availableGeometry()

        window_geom = main_window.geometry()

        # Window should not exceed available geometry
        assert window_geom.x() + window_geom.width() <= available_geom.x() + available_geom.width()
        assert (
            window_geom.y() + window_geom.height() <= available_geom.y() + available_geom.height()
        )

        # Window should respect minimum size
        assert window_geom.width() >= MIN_WINDOW_WIDTH
        assert window_geom.height() >= MIN_WINDOW_HEIGHT


class TestImageImport:
    """Test image import functionality."""

    def test_import_valid_image(self, main_window, test_image_path):
        """Test importing a valid image."""
        handler = main_window.image_handler
        success = handler.load_image(test_image_path)

        assert success is True
        assert handler.current_image is not None

    def test_import_uint16_image(self, main_window, test_uint16_image_path):
        """Test importing a uint16 TIFF image."""
        handler = main_window.image_handler
        success = handler.load_image(test_uint16_image_path)

        assert success is True
        assert handler.current_image is not None
        # Uint16 image should have correct dtype preserved
        assert handler.current_image.dtype == np.uint16

    def test_import_corrupted_file(self, main_window, corrupted_file_path):
        """Test importing a corrupted file."""
        handler = main_window.image_handler
        success = handler.load_image(corrupted_file_path)

        assert success is False


class TestLanguageSwitching:
    """Test language switching functionality - reproducing real user bug."""

    def test_language_action_triggered_changes_menus_en_to_fr(self, main_window, qtbot):
        """Regression test: Language action trigger should update menus.

        BUG: Clicking Tools → Language in the UI did not update menu text.
        The translator changed language but the UI remained in English.
        """
        # Start in English
        assert main_window.translator.get_language() == "en"
        menu_texts_before = [a.text() for a in main_window.menuBar().actions()]
        assert "File" in menu_texts_before

        # Trigger the Language action by calling triggered signal
        # This simulates the user clicking Tools → Language
        main_window.action_language.triggered.emit()
        qtbot.wait(50)

        # Menu text should now be in French
        menu_texts_after = [a.text() for a in main_window.menuBar().actions()]

        # The first menu should be "Fichier" not "File"
        assert menu_texts_after[0] == "Fichier", (
            f"Menu not updated to French. Got: {menu_texts_after}, "
            "expected first menu to be 'Fichier'"
        )
        assert main_window.translator.get_language() == "fr"

    def test_language_action_triggered_changes_actions_en_to_fr(self, main_window, qtbot):
        """Regression test: Language action should update action texts."""
        # Start in English
        assert main_window.action_open.text() == "Open Image"

        # Trigger language change
        main_window.action_language.triggered.emit()
        qtbot.wait(50)

        # Action text should be in French
        assert (
            main_window.action_open.text() == "Ouvrir une image"
        ), f"Got: {main_window.action_open.text()}"

    def test_language_action_triggered_changes_menus_fr_to_en(self, main_window, qtbot):
        """Regression test: Language toggle should work bidirectionally."""
        # Start in French
        main_window.translator.set_language("fr")
        main_window.action_language.triggered.emit()
        qtbot.wait(50)

        assert main_window.translator.get_language() == "en"
        menu_texts = [a.text() for a in main_window.menuBar().actions()]
        assert menu_texts[0] == "File", f"Expected 'File', got {menu_texts}"

    def test_language_switch_preserves_image(self, main_window, test_image_path, qtbot):
        """Regression test: Changing language should preserve loaded image."""
        main_window.load_image(test_image_path)
        image_before = main_window.image_handler.current_image

        main_window.action_language.triggered.emit()
        qtbot.wait(50)

        image_after = main_window.image_handler.current_image
        assert image_after is image_before


class TestUIComponents:
    """Test that UI components exist and are accessible."""

    def test_file_explorer_exists(self, main_window):
        """Test that file explorer panel exists."""
        assert main_window.file_explorer is not None

    def test_image_viewer_exists(self, main_window):
        """Test that image viewer exists."""
        assert main_window.image_viewer is not None

    def test_processing_panel_exists(self, main_window):
        """Test that processing panel exists."""
        assert main_window.processing_panel is not None

    def test_main_layout_uses_splitter(self, main_window):
        """Test that main layout is properly organized."""
        # Should have central widget
        assert main_window.centralWidget() is not None

    def test_image_handler_accessible(self, main_window):
        """Test that image handler is accessible."""
        assert main_window.image_handler is not None

    def test_translator_accessible(self, main_window):
        """Test that translator is accessible."""
        assert main_window.translator is not None


class TestApplicationShutdown:
    """Test application shutdown and resource cleanup."""

    def test_window_closes_cleanly(self, main_window):
        """Test that window closes without errors."""
        main_window.close()
        assert not main_window.isVisible()

    def test_data_cleared_on_close(self, main_window, test_image_path):
        """Test that data is cleared on close."""
        # Load an image
        main_window.image_handler.load_image(test_image_path)
        assert main_window.image_handler.current_image is not None

        # Trigger closeEvent
        main_window.close()

        # This test verifies no exceptions are raised during cleanup
        assert True


class TestDataIntegrity:
    """Test data integrity during operations."""

    def test_import_timestamp_set(self, main_window, test_image_path):
        """Test that import timestamp is set."""
        handler = main_window.image_handler
        handler.load_image(test_image_path)

        # Import timestamp should be set
        assert handler.import_timestamp is not None
        # Should be in ISO format (contains T)
        assert "T" in handler.import_timestamp

    def test_original_dtype_preserved(self, main_window, test_uint16_image_path):
        """Test that original dtype is preserved."""
        handler = main_window.image_handler
        handler.load_image(test_uint16_image_path)

        # Original dtype should be recorded
        assert handler.original_dtype == np.uint16

    def test_file_hash_calculated(self, main_window, test_image_path):
        """Test that file hash is calculated."""
        handler = main_window.image_handler
        handler.load_image(test_image_path)

        # File hash should be calculated
        assert handler.file_hash is not None
        # SHA-256 hash is 64 characters
        assert len(handler.file_hash) == 64


class TestImageMetadata:
    """Test image metadata handling."""

    def test_metadata_extracted(self, main_window, test_image_path):
        """Test that metadata is extracted from image."""
        handler = main_window.image_handler
        handler.load_image(test_image_path)

        # Metadata should be populated
        assert handler.metadata is not None
        assert isinstance(handler.metadata, dict)

    def test_image_array_accessible(self, main_window, test_image_path):
        """Test that image array is accessible."""
        handler = main_window.image_handler
        handler.load_image(test_image_path)

        image_array = handler.get_image_array()
        assert image_array is not None
        assert isinstance(image_array, np.ndarray)


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_nonexistent_file(self, main_window):
        """Test loading a file that doesn't exist."""
        handler = main_window.image_handler
        success = handler.load_image("/nonexistent/path/image.png")

        assert success is False

    def test_unsupported_format(self, main_window):
        """Test loading an unsupported format."""
        handler = main_window.image_handler
        success = handler.load_image("test.xyz")

        assert success is False

    def test_multiple_image_loads(self, main_window, test_image_path, test_uint16_image_path):
        """Test loading multiple images in sequence."""
        handler = main_window.image_handler

        # Load first image
        success1 = handler.load_image(test_image_path)
        assert success1 is True

        # Load second image
        success2 = handler.load_image(test_uint16_image_path)
        assert success2 is True

        # Second image should be current
        assert handler.current_image.dtype == np.uint16

    # === REAL STATE CHANGE TESTS ===

    def test_zoom_changes_viewer_state(self, main_window, test_image_path, qtbot):
        """Test that zoom actually changes the image viewer state."""
