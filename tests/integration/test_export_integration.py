"""Integration tests for the scientific export UI."""

import numpy as np
import pytest

from papyruslab.i18n.translator import Translator
from papyruslab.ui import main_window as main_window_module
from papyruslab.ui.main_window import MainWindow
from papyruslab.ui.widgets import export_dialog as export_dialog_module
from papyruslab.ui.widgets.export_dialog import ExportDialog


@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


def _write_source(path):
    source = np.arange(64, dtype=np.uint8).reshape(8, 8)
    from PIL import Image

    Image.fromarray(source).save(path)
    return source


def test_export_dialog_defaults_and_translation(qapp):
    original = np.zeros((4, 4), dtype=np.uint16)
    processed = np.zeros((4, 4), dtype=np.uint16)
    translator = Translator("en")
    dialog = ExportDialog(original, processed, translator)

    assert dialog.include_metadata
    assert dialog.selected_source == "original"
    assert {
        dialog.format_combo.itemData(index) for index in range(dialog.format_combo.count())
    } == {"npy", "tiff", "png"}

    translator.set_language("fr")
    dialog.retranslate_ui()
    assert translator._("dialog_export") == "Export scientifique"
    assert dialog.windowTitle() == "Export scientifique"
    dialog.reject()


def test_export_action_is_disabled_without_image_and_enabled_after_load(qapp, tmp_path):
    path = tmp_path / "source.png"
    _write_source(path)
    window = MainWindow()

    assert not window.action_export.isEnabled()
    window.load_image(str(path))
    assert window.action_export.isEnabled()
    window.close()


def test_cancelled_export_preserves_scientific_state(qapp, tmp_path, monkeypatch):
    path = tmp_path / "source.png"
    source = _write_source(path)
    window = MainWindow()
    window.load_image(str(path))
    history_before = window.pipeline.history
    current_before = window.pipeline.current

    class CancelledDialog:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.DialogCode = type("DialogCode", (), {"Accepted": 1})

        def exec(self):
            return 0

    monkeypatch.setattr(main_window_module, "ExportDialog", CancelledDialog)
    window.on_export()

    np.testing.assert_array_equal(window.pipeline.current, current_before)
    assert window.pipeline.history == history_before
    np.testing.assert_array_equal(window.original_scientific, source)
    window.close()


def test_main_window_exports_selected_processed_step_without_mutating_history(
    qapp, tmp_path, monkeypatch
):
    path = tmp_path / "source.png"
    _write_source(path)
    destination = tmp_path / "processed"
    window = MainWindow()
    window.load_image(str(path))
    window.apply_processing("brightness", {"delta": 20})
    history_before = window.pipeline.history
    current_before = window.pipeline.current

    class AcceptedDialog:
        DialogCode = type("DialogCode", (), {"Accepted": 1})

        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.selected_source = "processed"
            self.selected_format = "npy"
            self.destination = destination
            self.include_metadata = True

        def exec(self):
            return self.DialogCode.Accepted

    monkeypatch.setattr(main_window_module, "ExportDialog", AcceptedDialog)
    window.on_export()

    loaded = np.load(destination.with_suffix(".npy"), allow_pickle=False)
    np.testing.assert_array_equal(loaded, current_before)
    assert window.pipeline.history == history_before
    np.testing.assert_array_equal(window.pipeline.current, current_before)
    window.close()


@pytest.mark.parametrize("destination", ["", "   "])
def test_empty_graphical_destination_is_rejected(qapp, tmp_path, monkeypatch, destination):
    path = tmp_path / "source.png"
    _write_source(path)
    window = MainWindow()
    window.load_image(str(path))

    class EmptyDialog:
        DialogCode = type("DialogCode", (), {"Accepted": 1})

        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.selected_source = "original"
            self.selected_format = "npy"
            self.destination = destination
            self.include_metadata = True

        def exec(self):
            return self.DialogCode.Accepted

    monkeypatch.setattr(main_window_module, "ExportDialog", EmptyDialog)
    window.on_export()

    assert "Export error" in window.status_label.currentMessage()
    assert list(tmp_path.glob("*.npy")) == []
    window.close()


def test_graphical_extension_mismatch_is_rejected(qapp, tmp_path, monkeypatch):
    path = tmp_path / "source.png"
    _write_source(path)
    window = MainWindow()
    window.load_image(str(path))

    class MismatchDialog:
        DialogCode = type("DialogCode", (), {"Accepted": 1})

        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.selected_source = "original"
            self.selected_format = "npy"
            self.destination = tmp_path / "wrong.png"
            self.include_metadata = True

        def exec(self):
            return self.DialogCode.Accepted

    monkeypatch.setattr(main_window_module, "ExportDialog", MismatchDialog)
    window.on_export()

    assert not (tmp_path / "wrong.png").exists()
    assert "Export error" in window.status_label.currentMessage()
    window.close()


def test_refusing_stale_json_removal_preserves_it(qapp, tmp_path, monkeypatch):
    path = tmp_path / "source.png"
    _write_source(path)
    destination = tmp_path / "result.npy"
    sidecar = destination.with_suffix(".npy.json")
    sidecar.write_text("old-json", encoding="utf-8")
    window = MainWindow()
    window.load_image(str(path))

    class NoMetadataDialog:
        DialogCode = type("DialogCode", (), {"Accepted": 1})

        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.selected_source = "original"
            self.selected_format = "npy"
            self.destination = destination
            self.include_metadata = False

        def exec(self):
            return self.DialogCode.Accepted

    monkeypatch.setattr(main_window_module, "ExportDialog", NoMetadataDialog)
    monkeypatch.setattr(
        main_window_module.QMessageBox,
        "question",
        staticmethod(lambda *args, **kwargs: main_window_module.QMessageBox.StandardButton.No),
    )
    window.on_export()

    assert sidecar.read_text(encoding="utf-8") == "old-json"
    assert not destination.exists()
    window.close()


def test_original_export_preserves_redo_history_and_writes_step_zero(qapp, tmp_path, monkeypatch):
    path = tmp_path / "source.png"
    source = _write_source(path)
    destination = tmp_path / "original.npy"
    window = MainWindow()
    window.load_image(str(path))
    window.apply_processing("brightness", {"delta": 10})
    window.apply_processing("invert", {})
    window.undo_processing()
    history_before = window.pipeline.history
    redo_before = window.pipeline.redo_history
    current_before = window.pipeline.current

    class OriginalDialog:
        DialogCode = type("DialogCode", (), {"Accepted": 1})

        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.selected_source = "original"
            self.selected_format = "npy"
            self.destination = destination
            self.include_metadata = True

        def exec(self):
            return self.DialogCode.Accepted

    monkeypatch.setattr(main_window_module, "ExportDialog", OriginalDialog)
    window.on_export()

    exported = np.load(destination, allow_pickle=False)
    metadata = __import__("json").loads(
        destination.with_suffix(".npy.json").read_text(encoding="utf-8")
    )
    np.testing.assert_array_equal(exported, source)
    assert metadata["exported_history_step"] == 0
    assert metadata["operations_applied"] == []
    assert len(metadata["operations_available_redo"]) == len(redo_before)
    assert window.pipeline.history == history_before
    assert window.pipeline.redo_history == redo_before
    np.testing.assert_array_equal(window.pipeline.current, current_before)
    window.close()


def test_stale_json_removal_authorization_does_not_overwrite_image(qapp, tmp_path, monkeypatch):
    path = tmp_path / "source.png"
    _write_source(path)
    destination = tmp_path / "result.npy"
    sidecar = destination.with_suffix(".npy.json")
    sidecar.write_text("old-json", encoding="utf-8")
    window = MainWindow()
    window.load_image(str(path))

    class NoMetadataDialog:
        DialogCode = type("DialogCode", (), {"Accepted": 1})

        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.selected_source = "original"
            self.selected_format = "npy"
            self.destination = destination
            self.include_metadata = False

        def exec(self):
            return self.DialogCode.Accepted

    monkeypatch.setattr(main_window_module, "ExportDialog", NoMetadataDialog)
    monkeypatch.setattr(
        main_window_module.QMessageBox,
        "question",
        staticmethod(lambda *args, **kwargs: main_window_module.QMessageBox.StandardButton.Yes),
    )
    window.on_export()

    assert destination.exists()
    assert not sidecar.exists()
    window.close()


def test_export_dialog_browse_disables_native_overwrite_confirmation(qapp, tmp_path, monkeypatch):
    dialog = ExportDialog(
        np.zeros((4, 4), dtype=np.uint8),
        np.zeros((4, 4), dtype=np.uint8),
        Translator("en"),
    )
    captured = {}

    def fake_save_file_name(*args, **kwargs):
        captured["options"] = kwargs["options"]
        return str(tmp_path / "selected.npy"), "NPY (*.npy)"

    monkeypatch.setattr(
        export_dialog_module.QFileDialog,
        "getSaveFileName",
        staticmethod(fake_save_file_name),
    )
    dialog._browse()

    assert captured["options"] == export_dialog_module.QFileDialog.Option.DontConfirmOverwrite
    assert dialog.destination == str(tmp_path / "selected.npy")
    dialog.reject()


def test_processed_intermediate_export_keeps_redo_and_scientific_state(qapp, tmp_path, monkeypatch):
    path = tmp_path / "source.png"
    _write_source(path)
    destination = tmp_path / "intermediate.npy"
    window = MainWindow()
    window.load_image(str(path))
    window.apply_processing("brightness", {"delta": 10})
    window.apply_processing("invert", {})
    window.undo_processing()
    current_before = window.pipeline.current
    history_before = window.pipeline.history
    redo_before = window.pipeline.redo_history

    class ProcessedDialog:
        DialogCode = type("DialogCode", (), {"Accepted": 1})

        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.selected_source = "processed"
            self.selected_format = "npy"
            self.destination = destination
            self.include_metadata = True

        def exec(self):
            return self.DialogCode.Accepted

    monkeypatch.setattr(main_window_module, "ExportDialog", ProcessedDialog)
    window.on_export()

    exported = np.load(destination, allow_pickle=False)
    metadata = __import__("json").loads(
        destination.with_suffix(".npy.json").read_text(encoding="utf-8")
    )
    np.testing.assert_array_equal(exported, current_before)
    assert metadata["exported_history_step"] == 1
    assert len(metadata["operations_applied"]) == 1
    assert len(metadata["operations_available_redo"]) == 1
    assert window.pipeline.history == history_before
    assert window.pipeline.redo_history == redo_before
    window.close()


def test_export_error_messages_are_available_in_english_and_french():
    english = Translator("en")
    french = Translator("fr")

    assert english._("export_failed") != french._("export_failed")
    assert english._("export_error") != french._("export_error")
