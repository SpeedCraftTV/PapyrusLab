"""
Main application window for PapyrusLab.

Integrates all UI components and manages the application workflow.
"""

import logging
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QIcon, QKeySequence, QScreen
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QMainWindow,
    QMessageBox,
    QScrollArea,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QWidget,
)

from papyruslab.core.constants import (
    APP_NAME,
    APP_SUBTITLE,
    APP_VERSION,
    DEFAULT_LANGUAGE,
    MIN_WINDOW_HEIGHT,
    MIN_WINDOW_WIDTH,
    SUPPORTED_FORMATS_FILTER,
)
from papyruslab.core.data_manager import DataManager
from papyruslab.core.image_handler import ImageHandler
from papyruslab.i18n.translator import Translator
from papyruslab.ui.styles import DARK_THEME
from papyruslab.ui.widgets.file_explorer import FileExplorer
from papyruslab.ui.widgets.histogram_widget import HistogramWidget
from papyruslab.ui.widgets.image_viewer import ImageViewer
from papyruslab.ui.widgets.processing_panel import ProcessingPanel

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """
    Main application window.

    Manages:
    - File operations (open, save, export)
    - Image visualization and interaction
    - Processing workflows
    - User interface and language
    """

    def __init__(self):
        """Initialize the main window."""
        super().__init__()

        # Initialize core components
        self.image_handler = ImageHandler()
        self.data_manager = DataManager()
        self.translator = Translator(DEFAULT_LANGUAGE)

        # Setup window
        self.setup_window()
        self.create_ui()
        self.create_menu_bar()
        self.create_toolbar()
        self.create_status_bar()
        self.connect_signals()

        # Apply theme
        self.setStyleSheet(DARK_THEME)

        logger.info(f"Application initialized: {APP_NAME} {APP_VERSION}")

    def setup_window(self):
        """Setup main window properties, adapting to screen size."""
        self.setWindowTitle(f"{APP_NAME} - {APP_SUBTITLE}")

        # Get screen geometry
        screen: QScreen = QApplication.primaryScreen()
        screen_geometry = screen.availableGeometry()

        # Calculate window size (use 80% of screen, but respect min/max)
        screen_width = screen_geometry.width()
        screen_height = screen_geometry.height()

        # Target 80% of screen
        window_width = int(screen_width * 0.8)
        window_height = int(screen_height * 0.8)

        # Respect minimum size
        window_width = max(window_width, MIN_WINDOW_WIDTH)
        window_height = max(window_height, MIN_WINDOW_HEIGHT)

        # Respect maximum (don't go beyond screen)
        window_width = min(window_width, screen_width - 50)
        window_height = min(window_height, screen_height - 50)

        # Center on screen
        x = (screen_width - window_width) // 2
        y = (screen_height - window_height) // 2

        self.setGeometry(x, y, window_width, window_height)
        self.setMinimumSize(MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT)

        # Set application icon (placeholder)
        self.setWindowIcon(QIcon())

    def create_ui(self):
        """Create the main UI layout."""
        # Central widget with splitters
        central_widget = QWidget()
        main_layout = QHBoxLayout()
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Primary horizontal layout: compact explorer, dominant viewer, right tools.
        main_splitter = QSplitter(Qt.Orientation.Horizontal)

        # File explorer (pass translator for localization)
        self.file_explorer = FileExplorer(self.translator)
        main_splitter.addWidget(self.file_explorer)

        # Image viewer
        self.image_viewer = ImageViewer()
        main_splitter.addWidget(self.image_viewer)

        self.histogram_widget = HistogramWidget(self.translator)
        self.processing_panel = ProcessingPanel(self.translator)
        self.tools_tabs = QTabWidget()
        self.histogram_tab_index = self.tools_tabs.addTab(
            self._scrollable_panel(self.histogram_widget),
            self.translator._("tab_histogram"),
        )
        self.processing_tab_index = self.tools_tabs.addTab(
            self._scrollable_panel(self.processing_panel),
            self.translator._("tab_filters"),
        )
        self.tools_tabs.setMinimumWidth(260)
        self.processing_panel.setMinimumWidth(self.histogram_widget.minimumWidth())
        main_splitter.addWidget(self.tools_tabs)

        main_splitter.setStretchFactor(0, 1)
        main_splitter.setStretchFactor(1, 4)
        main_splitter.setStretchFactor(2, 2)
        main_splitter.setSizes([180, 720, 360])

        main_layout.addWidget(main_splitter)
        central_widget.setLayout(main_layout)

        self.setCentralWidget(central_widget)

        logger.info("UI created successfully")

    @staticmethod
    def _scrollable_panel(widget: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(widget)
        return scroll

    def create_menu_bar(self):
        """Create the menu bar."""
        # File menu
        file_menu = self.menuBar().addMenu(self.tr(self.translator._("menu_file")))

        self.action_open = QAction(self.tr(self.translator._("action_open")))
        self.action_open.setShortcut(QKeySequence.StandardKey.Open)
        self.action_open.triggered.connect(self.on_open_file)
        file_menu.addAction(self.action_open)

        self.action_open_folder = QAction(self.tr(self.translator._("action_open_folder")))
        self.action_open_folder.triggered.connect(self.on_open_folder)
        file_menu.addAction(self.action_open_folder)

        file_menu.addSeparator()

        self.action_exit = QAction(self.tr(self.translator._("action_exit")))
        self.action_exit.setShortcut(QKeySequence.StandardKey.Quit)
        self.action_exit.triggered.connect(self.close)
        file_menu.addAction(self.action_exit)

        # View menu
        view_menu = self.menuBar().addMenu(self.tr(self.translator._("menu_view")))
        self.file_menu = file_menu
        self.view_menu = view_menu

        self.action_zoom_in = QAction(self.tr(self.translator._("action_zoom_in")))
        self.action_zoom_in.setShortcut(QKeySequence.StandardKey.ZoomIn)
        self.action_zoom_in.triggered.connect(self.image_viewer.zoom_in)
        view_menu.addAction(self.action_zoom_in)

        self.action_zoom_out = QAction(self.tr(self.translator._("action_zoom_out")))
        self.action_zoom_out.setShortcut(QKeySequence.StandardKey.ZoomOut)
        self.action_zoom_out.triggered.connect(self.image_viewer.zoom_out)
        view_menu.addAction(self.action_zoom_out)

        self.action_fit = QAction(self.tr(self.translator._("action_fit_window")))
        self.action_fit.setShortcut(Qt.Modifier.CTRL | Qt.Key.Key_0)
        self.action_fit.triggered.connect(self.image_viewer.fit_to_window)
        view_menu.addAction(self.action_fit)

        self.action_toggle_histogram = QAction(
            self.tr(self.translator._("action_toggle_histogram"))
        )
        self.action_toggle_histogram.setCheckable(True)
        self.action_toggle_histogram.setChecked(True)
        self.action_toggle_histogram.triggered.connect(self.toggle_histogram)
        view_menu.addAction(self.action_toggle_histogram)

        # Tools menu
        tools_menu = self.menuBar().addMenu(self.tr(self.translator._("menu_tools")))
        self.tools_menu = tools_menu

        self.action_language = QAction(self.tr(self.translator._("action_language")))
        self.action_language.triggered.connect(self.on_change_language)
        tools_menu.addAction(self.action_language)

        # Help menu
        help_menu = self.menuBar().addMenu(self.tr(self.translator._("menu_help")))
        self.help_menu = help_menu

        self.action_about = QAction(self.tr(self.translator._("action_about")))
        self.action_about.triggered.connect(self.on_about)
        help_menu.addAction(self.action_about)

        logger.info("Menu bar created")

    def create_toolbar(self):
        """Create the toolbar."""
        toolbar = self.addToolBar("Main Toolbar")
        toolbar.setObjectName("MainToolbar")

        # Open button
        toolbar.addAction(self.action_open)
        toolbar.addAction(self.action_open_folder)

        toolbar.addSeparator()

        # Zoom buttons
        toolbar.addAction(self.action_zoom_in)
        toolbar.addAction(self.action_zoom_out)
        toolbar.addAction(self.action_fit)

        logger.info("Toolbar created")

    def create_status_bar(self):
        """Create the status bar."""
        self.status_label = QStatusBar()
        self.setStatusBar(self.status_label)
        self.status_label.showMessage(self.translator._("status_ready"))
        logger.info("Status bar created")

    def connect_signals(self):
        """Connect signals and slots."""
        self.file_explorer.file_selected.connect(self.on_file_selected)
        self.image_viewer.zoom_changed.connect(self.on_zoom_changed)

    def toggle_histogram(self, visible: bool):
        """Show or hide the histogram without recalculating scientific data."""
        if visible:
            self.tools_tabs.tabBar().setTabVisible(self.histogram_tab_index, True)
            self.tools_tabs.setCurrentIndex(self.histogram_tab_index)
        else:
            if self.tools_tabs.currentIndex() == self.histogram_tab_index:
                self.tools_tabs.setCurrentIndex(self.processing_tab_index)
            self.tools_tabs.tabBar().setTabVisible(self.histogram_tab_index, False)

    def on_open_file(self):
        """Handle open file action."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, self.translator._("dialog_open_image"), str(Path.home()), SUPPORTED_FORMATS_FILTER
        )

        if file_path:
            self.load_image(file_path)

    def on_open_folder(self):
        """Handle open folder action."""
        folder_path = QFileDialog.getExistingDirectory(
            self, self.translator._("dialog_open_folder"), str(Path.home())
        )

        if folder_path:
            self.file_explorer.load_folder(folder_path)

    def on_file_selected(self, file_path: str):
        """Handle file selection from explorer."""
        self.load_image(file_path)

    def load_image(self, file_path: str):
        """
        Load and display an image.

        Args:
            file_path: Path to the image file
        """
        self.status_label.showMessage(self.translator._("status_loading"))

        if self.image_handler.load_image(file_path):
            # Register metadata
            img_array = self.image_handler.get_image_array()
            bit_depth = self.image_handler.get_image_info().get("bit_depth", 8)
            self.data_manager.register_image(file_path, img_array, bit_depth)

            # Convert to display format and show
            display_array = self.image_handler.convert_to_uint8_normalized()

            if display_array is not None:
                self.image_viewer.set_image(display_array)
                self.histogram_widget.set_image(img_array)

                # Update status
                info = self.image_handler.get_image_info()
                self.status_label.showMessage(
                    f"{self.translator._('msg_image_loaded')} - "
                    f"{info['filename']} - "
                    f"{info['shape'][0]}x{info['shape'][1]} - "
                    f"{info['bit_depth']}bit"
                )
                logger.info(f"Image displayed: {file_path}")
            else:
                self.histogram_widget.clear()
                self.show_error(self.translator._("msg_error_load"))
        else:
            self.histogram_widget.clear()
            self.show_error(self.translator._("msg_error_load"))
            self.status_label.showMessage(self.translator._("status_error"))

    def on_zoom_changed(self, zoom: float):
        """Handle zoom level change."""
        self.status_label.showMessage(f"{self.translator._('info_zoom')}: {zoom*100:.0f}%")

    def on_change_language(self):
        """Handle language change."""
        current_lang = self.translator.get_language()
        new_lang = "fr" if current_lang == "en" else "en"

        if self.translator.set_language(new_lang):
            # Retranslate all UI elements
            self.retranslate_ui()
            logger.info(f"Language changed to: {new_lang}")

    def retranslate_ui(self):
        """Retranslate all UI elements dynamically."""
        # Update all action texts
        self.action_open.setText(self.translator._("action_open"))
        self.action_open_folder.setText(self.translator._("action_open_folder"))
        self.action_exit.setText(self.translator._("action_exit"))

        self.action_zoom_in.setText(self.translator._("action_zoom_in"))
        self.action_zoom_out.setText(self.translator._("action_zoom_out"))
        self.action_fit.setText(self.translator._("action_fit_window"))
        self.action_toggle_histogram.setText(self.translator._("action_toggle_histogram"))

        self.action_language.setText(self.translator._("action_language"))
        self.action_about.setText(self.translator._("action_about"))

        # Update menu titles without recreating actions or toolbar bindings.
        self.file_menu.setTitle(self.translator._("menu_file"))
        self.view_menu.setTitle(self.translator._("menu_view"))
        self.tools_menu.setTitle(self.translator._("menu_tools"))
        self.help_menu.setTitle(self.translator._("menu_help"))
        self.tools_tabs.setTabText(
            self.histogram_tab_index,
            self.translator._("tab_histogram"),
        )
        self.tools_tabs.setTabText(
            self.processing_tab_index,
            self.translator._("tab_filters"),
        )

        # Update status bar
        if hasattr(self, "status_label"):
            self.status_label.showMessage(self.translator._("status_ready"))

        # Notify panels to retranslate if they have the method
        if hasattr(self.file_explorer, "retranslate_ui"):
            self.file_explorer.retranslate_ui()
        if hasattr(self.image_viewer, "retranslate_ui"):
            self.image_viewer.retranslate_ui()
        if hasattr(self.processing_panel, "retranslate_ui"):
            self.processing_panel.retranslate_ui()
        if hasattr(self.histogram_widget, "retranslate_ui"):
            self.histogram_widget.retranslate_ui()

    def on_about(self):
        """Show about dialog."""
        QMessageBox.about(
            self,
            self.translator._("about_title"),
            f"{APP_NAME} {APP_VERSION}\n\n"
            f"{self.translator._('about_description')}\n\n"
            f"{self.translator._('about_license')}: MIT",
        )

    def show_error(self, message: str):
        """Show error message in both languages."""
        error_title = self.translator._("title_error")
        QMessageBox.critical(self, error_title, message)

    def closeEvent(self, event):
        """Handle application close with proper resource cleanup."""
        logger.info("Application closing")
        # Cleanup resources
        self.image_handler.clear()
        self.data_manager.clear()
        logger.info("Resources cleaned up")
        event.accept()
