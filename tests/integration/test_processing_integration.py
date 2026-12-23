"""Integration tests for non-destructive processing and image comparison."""

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from papyruslab.ui.main_window import MainWindow


@pytest.fixture
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def _write_gray_image(path, dtype=np.uint8):
    image = np.arange(64, dtype=dtype).reshape(8, 8)
    assert cv2.imwrite(str(path), image)
    return image


def _select_operation(window, operation):
    index = window.processing_panel.operation_combo.findData(operation)
    window.processing_panel.operation_combo.setCurrentIndex(index)


def test_import_creates_pipeline_and_preserves_original(qapp, tmp_path):
    path = tmp_path / "source.png"
    source = _write_gray_image(path)
    window = MainWindow()

    window.load_image(str(path))

    assert window.pipeline is not None
    np.testing.assert_array_equal(window.original_scientific, source)
    np.testing.assert_array_equal(window.pipeline.original, source)
    np.testing.assert_array_equal(window.processed_scientific, source)
    window.close()


def test_processing_panel_applies_all_five_operations(qapp, tmp_path):
    path = tmp_path / "source.png"
    _write_gray_image(path)
    window = MainWindow()
    window.load_image(str(path))

    for operation in ("brightness", "contrast", "gamma", "invert", "clahe"):
        _select_operation(window, operation)
        window.processing_panel.btn_apply.click()

    assert window.pipeline is not None
    assert [record.spec.name for record in window.pipeline.history] == [
        "brightness",
        "contrast",
        "gamma",
        "invert",
        "clahe",
    ]
    assert window.processed_scientific.dtype == np.uint8
    window.close()


@pytest.mark.parametrize(
    ("operation", "configure"),
    [
        (
            "brightness",
            lambda panel: panel.slider_brightness.setValue(80),
        ),
        (
            "contrast",
            lambda panel: panel.slider_contrast.setValue(80),
        ),
        (
            "gamma",
            lambda panel: panel.gamma_spinbox.setValue(2.0),
        ),
        ("invert", lambda panel: None),
    ],
)
def test_applied_operation_updates_displayed_pixels(qapp, tmp_path, operation, configure):
    path = tmp_path / "source.jpg"
    source = np.tile(np.arange(32, dtype=np.uint8), (32, 1))
    assert cv2.imwrite(str(path), source, [cv2.IMWRITE_JPEG_QUALITY, 100])
    window = MainWindow()
    window.load_image(str(path))
    original_display = window.image_viewer.current_image.copy()

    _select_operation(window, operation)
    configure(window.processing_panel)
    window.processing_panel.btn_apply.click()

    assert window.comparison_mode_combo.currentData() == "processed"
    assert not np.array_equal(window.processed_image_viewer.current_image, original_display)
    np.testing.assert_array_equal(window.image_viewer.current_image, original_display)
    window.close()


def test_uint16_tiff_processing_updates_display_without_changing_original(qapp, tmp_path):
    path = tmp_path / "source.tiff"
    source = np.linspace(0, 65535, 1024, dtype=np.uint16).reshape(32, 32)
    assert cv2.imwrite(str(path), source)
    window = MainWindow()
    window.load_image(str(path))
    original_scientific = window.original_scientific.copy()
    original_display = window.image_viewer.current_image.copy()

    _select_operation(window, "brightness")
    window.processing_panel.slider_brightness.setValue(100)
    window.processing_panel.btn_apply.click()

    assert window.processed_scientific.dtype == np.uint16
    assert not np.array_equal(window.processed_scientific, original_scientific)
    assert not np.array_equal(window.processed_image_viewer.current_image, original_display)
    np.testing.assert_array_equal(window.original_scientific, original_scientific)
    np.testing.assert_array_equal(window.image_viewer.current_image, original_display)
    window.close()


def test_clahe_updates_display_and_histogram_source(qapp, tmp_path):
    path = tmp_path / "source.tiff"
    source = np.tile(np.arange(256, dtype=np.uint16), (32, 1))
    assert cv2.imwrite(str(path), source)
    window = MainWindow()
    window.load_image(str(path))
    original_mean = window.histogram_widget.result.statistics.mean

    _select_operation(window, "clahe")
    window.processing_panel.btn_apply.click()
    window.histogram_widget.source_combo.setCurrentIndex(
        window.histogram_widget.source_combo.findData("processed")
    )

    assert not np.array_equal(window.processed_scientific, window.original_scientific)
    assert not np.array_equal(
        window.processed_image_viewer.current_image,
        window.image_viewer.current_image,
    )
    assert window.histogram_widget.result.statistics.mean != original_mean
    window.close()


def test_processing_failure_is_atomic_and_reports_incompatibility(qapp, tmp_path):
    path = tmp_path / "color.png"
    source = np.arange(192, dtype=np.uint8).reshape(8, 8, 3)
    assert cv2.imwrite(str(path), source)
    window = MainWindow()
    window.load_image(str(path))
    before = window.pipeline.current
    history_before = window.pipeline.history

    _select_operation(window, "clahe")
    window.processing_panel.btn_apply.click()

    np.testing.assert_array_equal(window.pipeline.current, before)
    assert window.pipeline.history == history_before
    assert "CLAHE" in window.processing_panel.processing_status.text()
    window.close()


def test_reset_processing_restores_original_and_clears_history(qapp, tmp_path):
    path = tmp_path / "source.png"
    source = _write_gray_image(path)
    window = MainWindow()
    window.load_image(str(path))

    _select_operation(window, "brightness")
    window.processing_panel.slider_brightness.setValue(20)
    window.processing_panel.btn_apply.click()
    window.processing_panel.btn_reset.click()

    np.testing.assert_array_equal(window.processed_scientific, source)
    np.testing.assert_array_equal(
        window.processed_image_viewer.current_image,
        window.image_viewer.current_image,
    )
    assert window.pipeline.history == ()
    assert window.data_manager.get_processing_history(str(path)) == []
    window.close()


def test_replacing_image_recreates_pipeline(qapp, tmp_path):
    first_path = tmp_path / "first.png"
    second_path = tmp_path / "second.png"
    _write_gray_image(first_path)
    second = (np.arange(64, dtype=np.uint8).reshape(8, 8) + 100).astype(np.uint8)
    assert cv2.imwrite(str(second_path), second)
    window = MainWindow()

    window.load_image(str(first_path))
    _select_operation(window, "brightness")
    window.processing_panel.slider_brightness.setValue(5)
    window.processing_panel.btn_apply.click()
    window.load_image(str(second_path))

    np.testing.assert_array_equal(window.pipeline.original, second)
    assert window.pipeline.history == ()
    np.testing.assert_array_equal(window.processed_scientific, second)
    window.close()


def test_comparison_modes_and_synchronization(qapp, tmp_path):
    path = tmp_path / "source.png"
    _write_gray_image(path)
    window = MainWindow()
    window.load_image(str(path))

    window.comparison_mode_combo.setCurrentIndex(
        window.comparison_mode_combo.findData("side_by_side")
    )
    assert window.viewer_stack.currentIndex() == 2
    window.comparison_original_viewer.set_zoom(2.0)
    assert window.comparison_processed_viewer.get_zoom() == 2.0
    window.comparison_original_viewer.scroll_area.horizontalScrollBar().setValue(3)
    assert (
        window.comparison_processed_viewer.scroll_area.horizontalScrollBar().value()
        == window.comparison_original_viewer.scroll_area.horizontalScrollBar().value()
    )
    window.close()


def test_processing_preserves_selected_comparison_mode(qapp, tmp_path):
    path = tmp_path / "source.png"
    _write_gray_image(path)
    window = MainWindow()
    window.load_image(str(path))

    window.comparison_mode_combo.setCurrentIndex(
        window.comparison_mode_combo.findData("side_by_side")
    )
    _select_operation(window, "brightness")
    window.processing_panel.slider_brightness.setValue(20)
    window.processing_panel.btn_apply.click()
    assert window.comparison_mode_combo.currentData() == "side_by_side"

    window.comparison_mode_combo.setCurrentIndex(window.comparison_mode_combo.findData("processed"))
    window.processing_panel.slider_brightness.setValue(30)
    window.processing_panel.btn_apply.click()
    assert window.comparison_mode_combo.currentData() == "processed"
    window.close()


def test_processing_and_reset_preserve_viewer_navigation(qapp, tmp_path):
    path = tmp_path / "large.png"
    source = np.tile(np.arange(512, dtype=np.uint8), (512, 1))
    assert cv2.imwrite(str(path), source)
    window = MainWindow()
    window.resize(900, 700)
    window.show()
    qapp.processEvents()
    window.load_image(str(path))
    window.image_viewer.set_zoom(2.0)
    qapp.processEvents()
    horizontal = window.image_viewer.scroll_area.horizontalScrollBar()
    vertical = window.image_viewer.scroll_area.verticalScrollBar()
    horizontal.setValue(min(17, horizontal.maximum()))
    vertical.setValue(min(23, vertical.maximum()))
    expected_position = (horizontal.value(), vertical.value())

    _select_operation(window, "brightness")
    window.processing_panel.slider_brightness.setValue(20)
    window.processing_panel.btn_apply.click()
    assert window.image_viewer.get_zoom() == 2.0
    assert (horizontal.value(), vertical.value()) == expected_position

    window.processing_panel.btn_reset.click()
    assert window.image_viewer.get_zoom() == 2.0
    assert (horizontal.value(), vertical.value()) == expected_position
    window.close()


def test_float64_extreme_display_normalization_is_finite(qapp):
    limit = np.finfo(np.float64).max
    values = np.array([[-limit, 0.0, limit, np.nan, -np.inf, np.inf]], dtype=np.float64)

    display = MainWindow._normalize_display(values, -limit, limit)

    assert display.dtype == np.uint8
    assert np.isfinite(display).all()
    np.testing.assert_array_equal(display[0], [0, 128, 255, 0, 0, 255])


def test_processing_history_matches_pipeline_and_resets(qapp, tmp_path):
    path = tmp_path / "source.png"
    _write_gray_image(path)
    window = MainWindow()
    window.load_image(str(path))

    _select_operation(window, "brightness")
    window.processing_panel.slider_brightness.setValue(20)
    window.processing_panel.btn_apply.click()
    assert [
        (step["operation"], step["parameters"])
        for step in window.data_manager.get_processing_history(str(path))
    ] == [
        (record.spec.name, record.spec.to_dict()["parameters"])
        for record in window.pipeline.history
    ]

    window.processing_panel.btn_reset.click()
    assert window.pipeline.history == ()
    assert window.data_manager.get_processing_history(str(path)) == []
    window.close()


def test_histogram_can_switch_between_original_and_processed_sources(qapp, tmp_path):
    path = tmp_path / "source.png"
    _write_gray_image(path)
    window = MainWindow()
    window.load_image(str(path))
    original_mean = window.histogram_widget.result.statistics.mean

    _select_operation(window, "brightness")
    window.processing_panel.slider_brightness.setValue(20)
    window.processing_panel.btn_apply.click()
    window.histogram_widget.source_combo.setCurrentIndex(
        window.histogram_widget.source_combo.findData("processed")
    )

    assert window.histogram_widget.result is not None
    assert window.histogram_widget.result.statistics.mean != original_mean
    assert "Processed" in window.histogram_widget.source_label.text()
    window.close()


def test_processing_parameters_survive_language_switch(qapp):
    window = MainWindow()
    panel = window.processing_panel
    _select_operation(window, "clahe")
    panel.clahe_clip_spinbox.setValue(4.5)
    panel.clahe_tiles_x_spinbox.setValue(3)
    panel.clahe_tiles_y_spinbox.setValue(5)

    window.on_change_language()

    assert panel.operation_combo.currentData() == "clahe"
    assert panel.clahe_clip_spinbox.value() == 4.5
    assert panel.clahe_tiles_x_spinbox.value() == 3
    assert panel.clahe_tiles_y_spinbox.value() == 5
    assert window.comparison_mode_combo.itemText(2) == "Côte à côte"
    window.close()


def test_processing_without_image_is_explicitly_reported(qapp):
    window = MainWindow()
    _select_operation(window, "brightness")

    window.processing_panel.btn_apply.click()

    assert window.processing_panel.processing_status.text() == "No image is loaded."
    window.close()


def test_history_ui_undo_redo_updates_image_histogram_and_metadata(qapp, tmp_path):
    path = tmp_path / "source.png"
    source = _write_gray_image(path)
    window = MainWindow()
    window.load_image(str(path))

    assert window.history_widget.history_list.count() == 1
    assert not window.action_undo.isEnabled()
    assert not window.history_widget.redo_button.isEnabled()
    assert not window.history_widget.reset_button.isEnabled()

    _select_operation(window, "brightness")
    window.processing_panel.slider_brightness.setValue(20)
    window.processing_panel.btn_apply.click()
    after_brightness = window.processed_scientific.copy()
    _select_operation(window, "invert")
    window.processing_panel.btn_apply.click()
    after_invert = window.processed_scientific.copy()
    assert window.history_widget.history_list.count() == 3
    assert window.action_undo.isEnabled()
    assert len(window.data_manager.get_processing_history(str(path))) == 2

    window.comparison_mode_combo.setCurrentIndex(
        window.comparison_mode_combo.findData("side_by_side")
    )
    window.action_undo.trigger()
    np.testing.assert_array_equal(window.processed_scientific, after_brightness)
    np.testing.assert_array_equal(window.original_scientific, source)
    assert window.comparison_mode_combo.currentData() == "side_by_side"
    assert window.action_redo.isEnabled()

    window.action_redo.trigger()
    np.testing.assert_array_equal(window.processed_scientific, after_invert)
    assert not window.action_redo.isEnabled()
    window.close()


def test_history_stage_selection_and_branch_invalidation(qapp, tmp_path):
    path = tmp_path / "source.png"
    _write_gray_image(path)
    window = MainWindow()
    window.load_image(str(path))

    _select_operation(window, "brightness")
    window.processing_panel.slider_brightness.setValue(10)
    window.processing_panel.btn_apply.click()
    _select_operation(window, "contrast")
    window.processing_panel.slider_contrast.setValue(20)
    window.processing_panel.btn_apply.click()

    window.history_widget.history_list.setCurrentRow(1)
    assert window.pipeline.active_step == 1
    assert window.action_redo.isEnabled()

    _select_operation(window, "brightness")
    window.processing_panel.slider_brightness.setValue(5)
    window.processing_panel.btn_apply.click()
    assert window.pipeline.active_step == 2
    assert not window.action_redo.isEnabled()
    assert window.history_widget.history_list.count() == 3
    window.close()


def test_history_language_and_reimport_create_independent_state(qapp, tmp_path):
    first_path = tmp_path / "first.png"
    second_path = tmp_path / "second.png"
    _write_gray_image(first_path)
    _write_gray_image(second_path)
    window = MainWindow()
    window.load_image(str(first_path))
    _select_operation(window, "brightness")
    window.processing_panel.slider_brightness.setValue(10)
    window.processing_panel.btn_apply.click()

    window.on_change_language()
    assert window.tools_tabs.tabText(window.history_tab_index) == "Historique"
    assert window.history_widget.undo_button.text() == "Annuler"
    assert window.history_widget.history_list.count() == 2
    window.on_change_language()
    assert window.tools_tabs.tabText(window.history_tab_index) == "History"
    assert window.history_widget.undo_button.text() == "Undo"

    window.load_image(str(second_path))
    assert window.pipeline.active_step == 0
    assert window.history_widget.history_list.count() == 1
    assert not window.action_undo.isEnabled()
    assert window.data_manager.get_processing_history(str(second_path)) == []
    window.close()


def test_reopening_same_file_starts_a_new_active_history(qapp, tmp_path):
    path = tmp_path / "source.png"
    _write_gray_image(path)
    window = MainWindow()
    window.load_image(str(path))
    _select_operation(window, "brightness")
    window.processing_panel.slider_brightness.setValue(10)
    window.processing_panel.btn_apply.click()
    assert window.pipeline.active_step == 1

    window.load_image(str(path))

    assert window.pipeline.active_step == 0
    assert window.pipeline.history == ()
    assert window.data_manager.get_processing_history(str(path)) == []
    assert not window.action_undo.isEnabled()
    window.close()
