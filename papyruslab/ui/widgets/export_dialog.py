"""Compact export options dialog."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from papyruslab.core.export import ScientificExporter
from papyruslab.i18n.translator import Translator


class ExportDialog(QDialog):
    """Choose scientific export source, format, destination, and metadata."""

    def __init__(
        self,
        original: np.ndarray,
        processed: np.ndarray,
        translator: Translator,
        *,
        has_processed: bool = True,
    ) -> None:
        super().__init__()
        self.translator = translator
        self._arrays = {"original": original, "processed": processed}
        self.setWindowTitle(translator._("dialog_export"))

        self.source_combo = QComboBox()
        self.source_combo.addItem(translator._("export_original"), "original")
        if has_processed:
            self.source_combo.addItem(translator._("export_processed"), "processed")
        self.source_combo.currentIndexChanged.connect(self._update_formats)

        self.format_combo = QComboBox()
        self.destination_edit = QLineEdit()
        self.browse_button = QPushButton(translator._("button_browse"))
        self.browse_button.clicked.connect(self._browse)
        destination_row = QHBoxLayout()
        destination_row.addWidget(self.destination_edit)
        destination_row.addWidget(self.browse_button)

        self.metadata_check = QCheckBox(translator._("export_metadata"))
        self.metadata_check.setChecked(True)

        form = QFormLayout()
        self.source_label = QLabel(translator._("export_source"))
        self.format_label = QLabel(translator._("export_format"))
        self.destination_label = QLabel(translator._("export_destination"))
        form.addRow(self.source_label, self.source_combo)
        form.addRow(self.format_label, self.format_combo)
        form.addRow(self.destination_label, destination_row)
        form.addRow("", self.metadata_check)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(buttons)
        self._update_formats()

    def retranslate_ui(self) -> None:
        """Update dialog labels while preserving the selected values."""
        self.setWindowTitle(self.translator._("dialog_export"))
        self.source_combo.setItemText(0, self.translator._("export_original"))
        if self.source_combo.count() > 1:
            self.source_combo.setItemText(1, self.translator._("export_processed"))
        self.source_label.setText(self.translator._("export_source"))
        self.format_label.setText(self.translator._("export_format"))
        self.destination_label.setText(self.translator._("export_destination"))
        self.browse_button.setText(self.translator._("button_browse"))
        self.metadata_check.setText(self.translator._("export_metadata"))

    @property
    def selected_source(self) -> str:
        return str(self.source_combo.currentData())

    @property
    def selected_format(self) -> str:
        return str(self.format_combo.currentData())

    @property
    def destination(self) -> str:
        return self.destination_edit.text()

    @property
    def include_metadata(self) -> bool:
        return self.metadata_check.isChecked()

    def _update_formats(self) -> None:
        array = self._arrays[self.selected_source]
        formats = ScientificExporter.compatible_formats(array)
        current = self.selected_format if self.format_combo.count() else None
        self.format_combo.blockSignals(True)
        self.format_combo.clear()
        for export_format in formats:
            self.format_combo.addItem(export_format.upper(), export_format)
        if current in formats:
            self.format_combo.setCurrentIndex(formats.index(current))
        self.format_combo.blockSignals(False)

    def _browse(self) -> None:
        suffix = self.selected_format
        path, _ = QFileDialog.getSaveFileName(
            self,
            self.translator._("dialog_export"),
            str(Path.home() / f"export.{suffix}"),
            f"{suffix.upper()} (*.{suffix})",
            options=QFileDialog.Option.DontConfirmOverwrite,
        )
        if path:
            self.destination_edit.setText(path)
