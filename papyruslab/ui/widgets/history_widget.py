"""Scientific processing history controls."""

from __future__ import annotations

import json
from typing import Optional

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from papyruslab.i18n.translator import Translator


class HistoryWidget(QWidget):
    """Display the active processing branch and provide history navigation."""

    undo_requested = Signal()
    redo_requested = Signal()
    reset_requested = Signal()
    stage_selected = Signal(int)

    def __init__(self, translator: Optional[Translator] = None):
        super().__init__()
        self.translator = translator or Translator()
        self._records: list[dict] = []
        self._active_step = 0

        self.history_group = QGroupBox()
        self.history_list = QListWidget()
        self.history_list.currentItemChanged.connect(self._selection_changed)

        self.undo_button = QPushButton()
        self.undo_button.clicked.connect(self.undo_requested)
        self.redo_button = QPushButton()
        self.redo_button.clicked.connect(self.redo_requested)
        self.reset_button = QPushButton()
        self.reset_button.clicked.connect(self.reset_requested)

        buttons = QHBoxLayout()
        buttons.addWidget(self.undo_button)
        buttons.addWidget(self.redo_button)
        buttons.addWidget(self.reset_button)

        layout = QVBoxLayout()
        layout.addWidget(self.history_list)
        layout.addLayout(buttons)
        self.history_group.setLayout(layout)

        outer_layout = QVBoxLayout()
        outer_layout.addWidget(self.history_group)
        outer_layout.addStretch()
        self.setLayout(outer_layout)
        self.retranslate_ui()
        self.clear()

    def set_history(self, records: list[dict], active_step: int) -> None:
        """Replace displayed records while preserving the active step."""
        self._records = [json.loads(json.dumps(record, allow_nan=False)) for record in records]
        self._active_step = active_step
        self._rebuild()

    def set_command_state(self, can_undo: bool, can_redo: bool, has_image: bool) -> None:
        """Update command availability from the scientific pipeline."""
        self.undo_button.setEnabled(has_image and can_undo)
        self.redo_button.setEnabled(has_image and can_redo)
        self.reset_button.setEnabled(has_image and (can_undo or can_redo))

    def clear(self) -> None:
        """Clear the visible history and disable its commands."""
        self._records = []
        self._active_step = 0
        self._rebuild()
        self.set_command_state(False, False, False)

    def retranslate_ui(self) -> None:
        """Update labels without changing the selected step."""
        self.history_group.setTitle(self.translator._("history_title"))
        self.undo_button.setText(self.translator._("action_undo"))
        self.redo_button.setText(self.translator._("action_redo"))
        self.reset_button.setText(self.translator._("button_reset"))
        self._rebuild()

    def _rebuild(self) -> None:
        selected_step = self._active_step
        self.history_list.blockSignals(True)
        self.history_list.clear()
        original_item = QListWidgetItem(self.translator._("history_original"))
        original_item.setData(256, 0)
        self.history_list.addItem(original_item)
        for index, record in enumerate(self._records, start=1):
            operation = record.get("operation_id", record.get("name", ""))
            parameters = json.dumps(
                record.get("parameters", {}),
                ensure_ascii=False,
                sort_keys=True,
            )
            prefix = self.translator._("history_redo_prefix") if index > self._active_step else ""
            item = QListWidgetItem(
                f"{prefix}{index}. {operation} — {parameters}",
            )
            item.setData(256, index)
            self.history_list.addItem(item)
        if 0 <= selected_step < self.history_list.count():
            self.history_list.setCurrentRow(selected_step)
        self.history_list.blockSignals(False)

    def _selection_changed(self, current: QListWidgetItem, previous: QListWidgetItem) -> None:
        del previous
        if current is not None:
            self.stage_selected.emit(int(current.data(256)))
