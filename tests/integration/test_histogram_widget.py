"""Focused integration tests for the histogram UI."""

import numpy as np
from PIL import Image
from PySide6.QtWidgets import QToolBar

from papyruslab.ui.main_window import MainWindow
from papyruslab.ui.widgets.histogram_widget import HistogramWidget, _log_tick_value


def test_histogram_widget_supports_rgba_without_alpha_by_default(qapp):
    widget = HistogramWidget()
    image = np.zeros((2, 2, 4), dtype=np.uint8)
    image[..., 0] = 10
    image[..., 1] = 20
    image[..., 2] = 30
    image[..., 3] = 255

    widget.set_image(image)

    assert widget.result is not None
    assert widget.result.channel == "all"
    assert widget.result.statistics.sample_count == 12
    assert widget.channel_combo.currentData() == "all"


def test_histogram_widget_controls_and_translation(qapp):
    widget = HistogramWidget()
    widget.set_image(np.arange(16, dtype=np.uint8).reshape(4, 4))

    widget.bins_spinbox.setValue(8)
    widget.scale_combo.setCurrentIndex(1)
    assert widget.result is not None
    assert widget.result.counts.size == 8

    widget.translator.set_language("fr")
    widget.retranslate_ui()
    assert widget.controls_group.title() == "Histogramme"
    assert widget.scale_combo.itemText(1) == "Logarithmique (log1p)"


def test_main_window_histogram_tracks_image_and_clear(qapp):
    window = MainWindow()
    image = np.zeros((4, 4), dtype=np.uint8)
    window.histogram_widget.set_image(image)
    assert window.histogram_widget.result is not None

    window.histogram_widget.clear()
    assert window.histogram_widget.result is None
    window.close()


def test_histogram_channels_follow_image_shape(qapp):
    widget = HistogramWidget()

    widget.set_image(np.zeros((2, 2), dtype=np.uint8))
    assert widget.channel_combo.currentData() == "gray"
    assert widget.channel_combo.findData("red") >= 0
    assert not widget.channel_combo.model().item(widget.channel_combo.findData("red")).isEnabled()

    widget.set_image(np.zeros((2, 2, 3), dtype=np.uint8))
    assert widget.channel_combo.currentData() == "all"
    assert (
        widget.channel_combo.model().item(widget.channel_combo.findData("alpha")).isEnabled()
        is False
    )

    widget.set_image(np.zeros((2, 2, 4), dtype=np.uint8))
    assert widget.channel_combo.model().item(widget.channel_combo.findData("alpha")).isEnabled()


def test_histogram_display_aggregation_preserves_effects_and_hover_range(qapp):
    widget = HistogramWidget()
    widget.set_image(np.arange(256, dtype=np.uint8).reshape(16, 16))

    groups = widget._grouped_bars(8)

    assert len(groups) == 8
    assert sum(count for _, _, count in groups) == 256
    widget._display_groups = groups
    widget._hover_index = 0
    widget._update_hover_text()
    assert "0" in widget.hover_label.text()


def test_toolbar_actions_survive_language_switch_and_histogram_toggle(qapp):
    window = MainWindow()
    window.show()
    qapp.processEvents()
    toolbar = window.findChild(QToolBar, "MainToolbar")
    assert toolbar is not None
    initial_count = len(toolbar.actions())

    window.on_change_language()

    assert len(toolbar.actions()) == initial_count
    assert all(action.text() for action in toolbar.actions() if not action.isSeparator())
    window.action_toggle_histogram.trigger()
    assert not window.histogram_widget.isVisible()
    window.action_toggle_histogram.trigger()
    assert window.histogram_widget.isVisible()
    window.close()


def test_main_window_tools_tabs_preserve_histogram_state_and_translate(qapp):
    window = MainWindow()
    image = np.arange(16, dtype=np.uint8).reshape(4, 4)
    window.histogram_widget.set_image(image)
    result = window.histogram_widget.result

    assert window.tools_tabs.count() == 3
    assert window.tools_tabs.tabText(window.histogram_tab_index) == "Histogram"
    assert window.tools_tabs.tabText(window.processing_tab_index) == "Filters"
    assert window.tools_tabs.tabText(window.history_tab_index) == "History"

    window.tools_tabs.setCurrentIndex(window.processing_tab_index)
    assert window.histogram_widget.result is result
    window.on_change_language()
    assert window.tools_tabs.tabText(window.histogram_tab_index) == "Histogramme"
    assert window.tools_tabs.tabText(window.processing_tab_index) == "Filtres"
    assert window.tools_tabs.tabText(window.history_tab_index) == "Historique"
    assert window.histogram_widget.result is result
    window.close()


def test_main_window_tools_tabs_keep_controls_accessible(qapp):
    window = MainWindow()
    window.show()
    qapp.processEvents()

    assert window.tools_tabs.minimumWidth() >= 260
    assert window.processing_panel.btn_grayscale.sizeHint().height() > 0
    assert window.processing_panel.btn_invert.sizeHint().height() > 0
    window.close()


def test_logarithmic_ticks_inverse_log1p_heights():
    transformed_maximum = np.log1p(99)

    assert _log_tick_value(0.0, transformed_maximum) == 0.0
    assert np.isclose(_log_tick_value(1.0, transformed_maximum), 99.0)
    assert np.isclose(
        _log_tick_value(0.5, transformed_maximum),
        np.expm1(0.5 * np.log1p(99)),
    )


def test_main_window_loads_real_image_and_updates_histogram(qapp, tmp_path):
    path = tmp_path / "synthetic.png"
    Image.fromarray(np.arange(16, dtype=np.uint8).reshape(4, 4)).save(path)
    window = MainWindow()

    window.load_image(str(path))

    assert window.histogram_widget.result is not None
    assert window.histogram_widget.result.statistics.sample_count == 16
    window.close()
