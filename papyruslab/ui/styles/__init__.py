"""Dark theme stylesheet for PapyrusLab."""

DARK_THEME = """
/* Global styles */
* {
    color: #E0E0E0;
}

QMainWindow, QDialog {
    background-color: #1E1E1E;
}

/* Menu Bar */
QMenuBar {
    background-color: #252525;
    color: #E0E0E0;
    border-bottom: 1px solid #3C3C3C;
    padding: 2px;
}

QMenuBar::item:selected {
    background-color: #3C3C3C;
}

QMenu {
    background-color: #252525;
    color: #E0E0E0;
    border: 1px solid #3C3C3C;
}

QMenu::item:selected {
    background-color: #0D47A1;
}

/* Toolbar */
QToolBar {
    background-color: #252525;
    border: none;
    border-bottom: 1px solid #3C3C3C;
    spacing: 2px;
    padding: 4px;
}

QToolBar::handle {
    background-color: #3C3C3C;
}

QToolButton {
    background-color: #252525;
    color: #E0E0E0;
    border: 1px solid transparent;
    border-radius: 3px;
    padding: 4px;
}

QToolButton:hover {
    background-color: #3C3C3C;
    border: 1px solid #0D47A1;
}

QToolButton:pressed {
    background-color: #0D47A1;
}

/* Status Bar */
QStatusBar {
    background-color: #252525;
    color: #E0E0E0;
    border-top: 1px solid #3C3C3C;
}

QStatusBar::item {
    border: none;
}

/* Splitter */
QSplitter::handle {
    background-color: #3C3C3C;
    width: 1px;
}

QSplitter::handle:hover {
    background-color: #0D47A1;
}

/* Scroll Bar */
QScrollBar:vertical {
    background-color: #1E1E1E;
    width: 12px;
    border: none;
}

QScrollBar::handle:vertical {
    background-color: #404040;
    border-radius: 6px;
    min-height: 20px;
}

QScrollBar::handle:vertical:hover {
    background-color: #0D47A1;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    border: none;
    background: none;
}

QScrollBar:horizontal {
    background-color: #1E1E1E;
    height: 12px;
    border: none;
}

QScrollBar::handle:horizontal {
    background-color: #404040;
    border-radius: 6px;
    min-width: 20px;
}

QScrollBar::handle:horizontal:hover {
    background-color: #0D47A1;
}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    border: none;
    background: none;
}

/* Labels */
QLabel {
    color: #E0E0E0;
    background-color: transparent;
}

/* Buttons */
QPushButton {
    background-color: #0D47A1;
    color: #FFFFFF;
    border: none;
    border-radius: 4px;
    padding: 6px 12px;
    font-weight: bold;
}

QPushButton:hover {
    background-color: #1565C0;
}

QPushButton:pressed {
    background-color: #0D3B8C;
}

QPushButton:disabled {
    background-color: #404040;
    color: #808080;
}

/* Input fields */
QLineEdit, QTextEdit, QPlainTextEdit {
    background-color: #2D2D2D;
    color: #E0E0E0;
    border: 1px solid #3C3C3C;
    border-radius: 3px;
    padding: 4px;
    selection-background-color: #0D47A1;
}

QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus {
    border: 1px solid #0D47A1;
}

/* Combo Box */
QComboBox {
    background-color: #2D2D2D;
    color: #E0E0E0;
    border: 1px solid #3C3C3C;
    border-radius: 3px;
    padding: 4px;
}

QComboBox::drop-down {
    background-color: #2D2D2D;
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 20px;
    border-left: 1px solid #3C3C3C;
}

QComboBox::down-arrow {
    image: none;
}

QComboBox QAbstractItemView {
    background-color: #252525;
    color: #E0E0E0;
    selection-background-color: #0D47A1;
    border: 1px solid #3C3C3C;
}

/* Tree and Table Widgets */
QTreeWidget, QTableWidget, QListWidget {
    background-color: #2D2D2D;
    color: #E0E0E0;
    border: 1px solid #3C3C3C;
    gridline-color: #3C3C3C;
}

QTreeWidget::item:selected, QTableWidget::item:selected, QListWidget::item:selected {
    background-color: #0D47A1;
}

QTreeWidget::item:hover, QTableWidget::item:hover, QListWidget::item:hover {
    background-color: #3C3C3C;
}

QHeaderView::section {
    background-color: #252525;
    color: #E0E0E0;
    padding: 4px;
    border: 1px solid #3C3C3C;
}

/* Dialog */
QDialog {
    background-color: #1E1E1E;
}

/* Group Box */
QGroupBox {
    color: #E0E0E0;
    border: 1px solid #3C3C3C;
    border-radius: 4px;
    margin-top: 10px;
    padding-top: 10px;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0px 3px;
}

/* Spin Box and Double Spin Box */
QSpinBox, QDoubleSpinBox {
    background-color: #2D2D2D;
    color: #E0E0E0;
    border: 1px solid #3C3C3C;
    border-radius: 3px;
    padding: 4px;
}

QSpinBox::up-button, QDoubleSpinBox::up-button,
QSpinBox::down-button, QDoubleSpinBox::down-button {
    background-color: #252525;
    border: 1px solid #3C3C3C;
}

QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {
    background-color: #0D47A1;
}

/* Slider */
QSlider::groove:horizontal {
    background-color: #3C3C3C;
    border-radius: 4px;
    height: 8px;
}

QSlider::handle:horizontal {
    background-color: #0D47A1;
    border-radius: 4px;
    width: 18px;
    margin: -5px 0;
}

QSlider::handle:horizontal:hover {
    background-color: #1565C0;
}

/* Tab Widget */
QTabBar::tab {
    background-color: #252525;
    color: #E0E0E0;
    padding: 6px 20px;
    border: 1px solid #3C3C3C;
}

QTabBar::tab:selected {
    background-color: #0D47A1;
    color: #FFFFFF;
}

QTabBar::tab:hover {
    background-color: #3C3C3C;
}

QTabWidget::pane {
    border: 1px solid #3C3C3C;
}

/* Info panel styling */
#InfoPanel {
    background-color: #2D2D2D;
    border-left: 1px solid #3C3C3C;
}

#InfoPanelLabel {
    color: #90CAF9;
    font-weight: bold;
    padding: 8px 4px;
}

#InfoPanelValue {
    color: #E0E0E0;
    padding: 4px;
}
"""
