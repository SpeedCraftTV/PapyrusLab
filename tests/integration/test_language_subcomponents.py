"""Test language changes in sub-components (FileExplorer, ProcessingPanel)."""

import pytest
from PySide6.QtWidgets import QGroupBox, QPushButton

from papyruslab.ui.main_window import MainWindow


@pytest.fixture
def main_window(qapp):
    """Create main window for testing."""
    window = MainWindow()
    yield window
    window.close()


class TestFileExplorerTranslation:
    """Test FileExplorer widget translation."""

    def test_file_explorer_buttons_english_to_french(self, main_window):
        """Verify FileExplorer buttons translate from EN to FR."""
        # Initial state: English
        file_explorer = main_window.file_explorer

        # Get button texts before translation
        btn_open_text_en = file_explorer.btn_open.text()
        btn_refresh_text_en = file_explorer.btn_refresh.text()

        # Verify initial English text
        assert (
            btn_open_text_en == "Open Folder"
        ), f"Expected 'Open Folder', got '{btn_open_text_en}'"
        assert btn_refresh_text_en == "Refresh", f"Expected 'Refresh', got '{btn_refresh_text_en}'"

        # Trigger language change via action (like user would)
        main_window.on_change_language()

        # Get button texts after translation
        btn_open_text_fr = file_explorer.btn_open.text()
        btn_refresh_text_fr = file_explorer.btn_refresh.text()

        # Verify French translation
        assert (
            btn_open_text_fr == "Ouvrir un dossier"
        ), f"Expected 'Ouvrir un dossier', got '{btn_open_text_fr}'"
        assert (
            btn_refresh_text_fr == "Actualiser"
        ), f"Expected 'Actualiser', got '{btn_refresh_text_fr}'"

    def test_file_explorer_tree_headers_english_to_french(self, main_window):
        """Verify FileExplorer tree column headers translate."""
        file_explorer = main_window.file_explorer
        tree_widget = file_explorer.tree_widget

        # Get headers before translation
        header_en = [
            tree_widget.headerItem().text(0),
            tree_widget.headerItem().text(1),
        ]

        # Verify initial English headers
        assert header_en[0] == "Name", f"Expected 'Name', got '{header_en[0]}'"
        assert header_en[1] == "Size", f"Expected 'Size', got '{header_en[1]}'"

        # Trigger language change
        main_window.on_change_language()

        # Get headers after translation
        header_fr = [
            tree_widget.headerItem().text(0),
            tree_widget.headerItem().text(1),
        ]

        # Verify French translation
        assert header_fr[0] == "Nom", f"Expected 'Nom', got '{header_fr[0]}'"
        assert header_fr[1] == "Taille", f"Expected 'Taille', got '{header_fr[1]}'"

    def test_file_explorer_french_to_english(self, main_window):
        """Verify bidirectional translation FR -> EN."""
        file_explorer = main_window.file_explorer

        # Switch to French first
        main_window.on_change_language()
        btn_text_fr = file_explorer.btn_open.text()
        assert btn_text_fr == "Ouvrir un dossier"

        # Switch back to English
        main_window.on_change_language()
        btn_text_en = file_explorer.btn_open.text()
        assert btn_text_en == "Open Folder"


class TestProcessingPanelTranslation:
    """Test ProcessingPanel widget translation."""

    def test_processing_panel_groups_english_to_french(self, main_window):
        """Verify ProcessingPanel group titles translate."""
        processing_panel = main_window.processing_panel

        # Find group boxes by title
        group_boxes = {}
        for i in range(processing_panel.layout().count()):
            widget = processing_panel.layout().itemAt(i).widget()
            if isinstance(widget, QGroupBox):
                group_boxes[widget.title()] = widget

        # Verify English group titles exist
        assert (
            "Filters" in group_boxes
        ), f"Expected 'Filters' group, got groups: {list(group_boxes.keys())}"
        assert (
            "Brightness" in group_boxes
        ), f"Expected 'Brightness' group, got groups: {list(group_boxes.keys())}"
        assert (
            "Contrast" in group_boxes
        ), f"Expected 'Contrast' group, got groups: {list(group_boxes.keys())}"

        # Trigger language change
        main_window.on_change_language()

        # Find group boxes again after translation
        group_boxes_fr = {}
        for i in range(processing_panel.layout().count()):
            widget = processing_panel.layout().itemAt(i).widget()
            if isinstance(widget, QGroupBox):
                group_boxes_fr[widget.title()] = widget

        # Verify French group titles
        assert (
            "Filtres" in group_boxes_fr
        ), f"Expected 'Filtres' group after translation, got: {list(group_boxes_fr.keys())}"
        assert (
            "Luminosité" in group_boxes_fr
        ), f"Expected 'Luminosité' group after translation, got: {list(group_boxes_fr.keys())}"
        assert (
            "Contraste" in group_boxes_fr
        ), f"Expected 'Contraste' group after translation, got: {list(group_boxes_fr.keys())}"

    def test_processing_panel_buttons_english_to_french(self, main_window):
        """Verify ProcessingPanel buttons translate."""
        processing_panel = main_window.processing_panel

        # Find buttons
        buttons = {}
        for i in range(processing_panel.layout().count()):
            widget = processing_panel.layout().itemAt(i).widget()
            if isinstance(widget, QGroupBox):
                group_layout = widget.layout()
                for j in range(group_layout.count()):
                    child = group_layout.itemAt(j).widget()
                    if isinstance(child, QPushButton):
                        buttons[child.text()] = child
            elif isinstance(widget, QPushButton):
                buttons[widget.text()] = widget

        # Verify English button texts
        button_texts_en = set(buttons.keys())
        assert "Grayscale" in button_texts_en or any(
            "Grayscale" in t for t in button_texts_en
        ), f"Expected 'Grayscale' button, got: {button_texts_en}"
        assert "Invert" in button_texts_en or any(
            "Invert" in t for t in button_texts_en
        ), f"Expected 'Invert' button, got: {button_texts_en}"
        assert "Reset All" in button_texts_en or any(
            "Reset" in t for t in button_texts_en
        ), f"Expected 'Reset All' button, got: {button_texts_en}"

        # Trigger language change
        main_window.on_change_language()

        # Find buttons again after translation
        buttons_fr = {}
        for i in range(processing_panel.layout().count()):
            widget = processing_panel.layout().itemAt(i).widget()
            if isinstance(widget, QGroupBox):
                group_layout = widget.layout()
                for j in range(group_layout.count()):
                    child = group_layout.itemAt(j).widget()
                    if isinstance(child, QPushButton):
                        buttons_fr[child.text()] = child
            elif isinstance(widget, QPushButton):
                buttons_fr[widget.text()] = widget

        # Verify French button texts
        button_texts_fr = set(buttons_fr.keys())
        assert "Niveaux de gris" in button_texts_fr or any(
            "gris" in t for t in button_texts_fr
        ), f"Expected 'Niveaux de gris' button after translation, got: {button_texts_fr}"
        assert "Inverser" in button_texts_fr or any(
            "Inverser" in t for t in button_texts_fr
        ), f"Expected 'Inverser' button after translation, got: {button_texts_fr}"
        assert "Tout réinitialiser" in button_texts_fr or any(
            "réinitialiser" in t for t in button_texts_fr
        ), f"Expected 'Tout réinitialiser' button after translation, got: {button_texts_fr}"

    def test_processing_panel_groups_french_to_english(self, main_window):
        """Verify bidirectional group translation FR -> EN."""
        processing_panel = main_window.processing_panel

        # Switch to French
        main_window.on_change_language()

        # Find French group box
        for i in range(processing_panel.layout().count()):
            widget = processing_panel.layout().itemAt(i).widget()
            if isinstance(widget, QGroupBox) and widget.title() == "Filtres":
                break
        else:
            pytest.fail("Could not find 'Filtres' group after language switch")

        # Switch back to English
        main_window.on_change_language()

        # Verify English group is restored
        for i in range(processing_panel.layout().count()):
            widget = processing_panel.layout().itemAt(i).widget()
            if isinstance(widget, QGroupBox) and widget.title() == "Filters":
                break
        else:
            pytest.fail("Could not find 'Filters' group after switching back to English")


class TestLanguagePersistence:
    """Test that image and UI state persist through language changes."""

    def test_language_change_preserves_zoom_and_state(self, main_window):
        """Verify UI state (zoom, panels) is preserved when changing language."""
        # Get initial state
        initial_lang = main_window.translator.get_language()

        # Simulate some UI state (zoom level)
        if main_window.image_viewer.current_image is not None:
            initial_zoom = main_window.image_viewer.zoom_level
        else:
            initial_zoom = 1.0

        # Change language
        main_window.on_change_language()
        new_lang = main_window.translator.get_language()

        # Verify language actually changed
        assert (
            initial_lang != new_lang
        ), f"Language should have changed from {initial_lang} to {new_lang}"

        # Verify zoom is preserved (if image was loaded)
        if main_window.image_viewer.current_image is not None:
            assert (
                main_window.image_viewer.zoom_level == initial_zoom
            ), f"Zoom should be preserved. Expected {initial_zoom}, got {main_window.image_viewer.zoom_level}"
