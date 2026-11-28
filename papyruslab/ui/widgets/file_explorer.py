"""File explorer widget for browsing images."""

import logging
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from papyruslab.core.constants import SUPPORTED_FORMATS
from papyruslab.i18n.translator import Translator

logger = logging.getLogger(__name__)


class FileExplorer(QWidget):
    """
    File explorer widget for browsing and selecting image files.

    Signals:
        file_selected: Emitted when a file is selected
    """

    file_selected = Signal(str)

    def __init__(self, translator: Optional[Translator] = None):
        """
        Initialize the file explorer.

        Args:
            translator: Translator instance for localization
        """
        super().__init__()

        self.current_path: Optional[Path] = None
        self.translator = translator or Translator()
        self.setup_ui()

    def setup_ui(self):
        """Set up the UI."""
        layout = QVBoxLayout()

        # Buttons
        btn_layout = QHBoxLayout()

        self.btn_open = QPushButton()
        self.btn_open.clicked.connect(self.browse_folder)
        btn_layout.addWidget(self.btn_open)

        self.btn_refresh = QPushButton()
        self.btn_refresh.clicked.connect(self.refresh)
        btn_layout.addWidget(self.btn_refresh)

        layout.addLayout(btn_layout)

        # File tree
        self.tree_widget = QTreeWidget()
        self.tree_widget.setColumnCount(2)
        self.tree_widget.itemDoubleClicked.connect(self.on_item_double_clicked)

        # Set column widths
        header = self.tree_widget.header()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)

        layout.addWidget(self.tree_widget)

        self.setLayout(layout)
        self.setStyleSheet("""
            QTreeWidget {
                background-color: #2D2D2D;
                color: #E0E0E0;
                border: 1px solid #3C3C3C;
            }
            """)

        # Initialize texts
        self.retranslate_ui()

    def retranslate_ui(self):
        """Update all UI texts based on current language."""
        self.btn_open.setText(self.translator._("button_open_folder"))
        self.btn_refresh.setText(self.translator._("button_refresh"))

        # Update tree headers
        self.tree_widget.setHeaderLabels(
            [
                self.translator._("tree_column_name"),
                self.translator._("tree_column_size"),
            ]
        )

    def browse_folder(self):
        """Open folder dialog to select a directory."""
        folder = QFileDialog.getExistingDirectory(
            self, self.translator._("dialog_select_folder"), str(Path.home())
        )

        if folder:
            self.load_folder(folder)

    def load_folder(self, folder_path: str):
        """
        Load and display images from a folder.

        Args:
            folder_path: Path to the folder
        """
        try:
            path = Path(folder_path)

            if not path.is_dir():
                logger.error(f"Not a directory: {folder_path}")
                return

            self.current_path = path
            self.tree_widget.clear()

            # Add folder item
            root_item = QTreeWidgetItem()
            root_item.setText(0, path.name)
            root_item.setText(1, "")
            self.tree_widget.addTopLevelItem(root_item)

            # Add image files
            for file_path in sorted(path.glob("*")):
                if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_FORMATS:
                    item = QTreeWidgetItem()
                    item.setText(0, file_path.name)

                    size_mb = file_path.stat().st_size / (1024 * 1024)
                    item.setText(1, f"{size_mb:.2f} MB")

                    item.setData(0, Qt.ItemDataRole.UserRole, str(file_path))
                    root_item.addChild(item)

            root_item.setExpanded(True)
            logger.info(f"Loaded folder: {folder_path}")

        except Exception as e:
            logger.error(f"Failed to load folder: {e}")

    def refresh(self):
        """Refresh the current folder."""
        if self.current_path:
            self.load_folder(str(self.current_path))

    def on_item_double_clicked(self, item: QTreeWidgetItem, column: int):
        """Handle double-click on item."""
        file_path = item.data(0, Qt.ItemDataRole.UserRole)

        if file_path:
            self.file_selected.emit(file_path)
            logger.info(f"Selected file: {file_path}")
