"""
Main application window for PapyrusLab.

Integrates all UI components and manages the application workflow.
"""

import logging
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QIcon, QKeySequence, QScreen
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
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
from papyruslab.core.export import (
    ExportContext,
    ScientificExporter,
    ScientificExportError,
)
from papyruslab.core.image_handler import ImageHandler
from papyruslab.core.operations import (
    BrightnessOperation,
    CLAHEOperation,
    ContrastOperation,
    GammaOperation,
    InvertOperation,
)
from papyruslab.core.processing import (
    InvalidOperationError,
    ProcessingError,
    ProcessingOperation,
    ProcessingPipeline,
)
from papyruslab.i18n.translator import Translator
from papyruslab.ui.styles import DARK_THEME
from papyruslab.ui.widgets.export_dialog import ExportDialog
from papyruslab.ui.widgets.file_explorer import FileExplorer
from papyruslab.ui.widgets.histogram_widget import HistogramWidget
from papyruslab.ui.widgets.history_widget import HistoryWidget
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
        self.pipeline: ProcessingPipeline | None = None
        self.original_scientific: np.ndarray | None = None
        self.processed_scientific: np.ndarray | None = None
        self.current_image_path: str | None = None
        self._viewer_sync_guard = False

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
        self.processed_image_viewer = ImageViewer()
        self.comparison_original_viewer = ImageViewer()
        self.comparison_processed_viewer = ImageViewer()

        self.comparison_mode_combo = QComboBox()
        self.comparison_mode_combo.addItem("", "original")
        self.comparison_mode_combo.addItem("", "processed")
        self.comparison_mode_combo.addItem("", "side_by_side")
        self.comparison_mode_label = QLabel(self.translator._("comparison_mode"))

        self.comparison_original_label = QLabel()
        self.comparison_processed_label = QLabel()
        comparison_widget = QWidget()
        comparison_layout = QHBoxLayout()
        original_column = QVBoxLayout()
        original_column.addWidget(self.comparison_original_label)
        original_column.addWidget(self.comparison_original_viewer, 1)
        processed_column = QVBoxLayout()
        processed_column.addWidget(self.comparison_processed_label)
        processed_column.addWidget(self.comparison_processed_viewer, 1)
        comparison_layout.addLayout(original_column)
        comparison_layout.addLayout(processed_column)
        comparison_widget.setLayout(comparison_layout)

        self.viewer_stack = QStackedWidget()
        self.viewer_stack.addWidget(self.image_viewer)
        self.viewer_stack.addWidget(self.processed_image_viewer)
        self.viewer_stack.addWidget(comparison_widget)
        self.comparison_mode_combo.currentIndexChanged.connect(self._update_comparison_mode)
        viewer_container = QWidget()
        viewer_layout = QVBoxLayout()
        viewer_layout.setContentsMargins(0, 0, 0, 0)
        mode_layout = QHBoxLayout()
        mode_layout.addWidget(self.comparison_mode_label)
        mode_layout.addWidget(self.comparison_mode_combo)
        mode_layout.addStretch()
        viewer_layout.addLayout(mode_layout)
        viewer_layout.addWidget(self.viewer_stack, 1)
        viewer_container.setLayout(viewer_layout)
        main_splitter.addWidget(viewer_container)
        self._connect_comparison_viewers()

        self.histogram_widget = HistogramWidget(self.translator)
        self.processing_panel = ProcessingPanel(self.translator)
        self.history_widget = HistoryWidget(self.translator)
        self.tools_tabs = QTabWidget()
        self.histogram_tab_index = self.tools_tabs.addTab(
            self._scrollable_panel(self.histogram_widget),
            self.translator._("tab_histogram"),
        )
        self.processing_tab_index = self.tools_tabs.addTab(
            self._scrollable_panel(self.processing_panel),
            self.translator._("tab_filters"),
        )
        self.history_tab_index = self.tools_tabs.addTab(
            self._scrollable_panel(self.history_widget),
            self.translator._("tab_history"),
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
        self._retranslate_comparison()

        logger.info("UI created successfully")

    def _connect_comparison_viewers(self) -> None:
        """Synchronize zoom and scroll positions for the side-by-side viewers."""
        self.comparison_original_viewer.zoom_changed.connect(
            lambda zoom: self._sync_zoom(self.comparison_processed_viewer, zoom)
        )
        self.comparison_processed_viewer.zoom_changed.connect(
            lambda zoom: self._sync_zoom(self.comparison_original_viewer, zoom)
        )
        for source, target in (
            (
                self.comparison_original_viewer.scroll_area.horizontalScrollBar(),
                self.comparison_processed_viewer.scroll_area.horizontalScrollBar(),
            ),
            (
                self.comparison_original_viewer.scroll_area.verticalScrollBar(),
                self.comparison_processed_viewer.scroll_area.verticalScrollBar(),
            ),
        ):
            source.valueChanged.connect(
                lambda value, target=target: self._sync_scroll(target, value)
            )
            target.valueChanged.connect(
                lambda value, target=source: self._sync_scroll(target, value)
            )

    def _sync_zoom(self, target: ImageViewer, zoom: float) -> None:
        if self._viewer_sync_guard:
            return
        self._viewer_sync_guard = True
        target.set_zoom(zoom)
        self._viewer_sync_guard = False

    def _sync_scroll(self, target, value: int) -> None:
        if self._viewer_sync_guard:
            return
        self._viewer_sync_guard = True
        target.setValue(value)
        self._viewer_sync_guard = False

    def _update_comparison_mode(self) -> None:
        mode = self.comparison_mode_combo.currentData()
        index = {"original": 0, "processed": 1, "side_by_side": 2}.get(mode, 0)
        self.viewer_stack.setCurrentIndex(index)
        if mode == "side_by_side":
            zoom = self.image_viewer.get_zoom()
            self.comparison_original_viewer.set_zoom(zoom)
            self.comparison_processed_viewer.set_zoom(zoom)

    def _retranslate_comparison(self) -> None:
        current = self.comparison_mode_combo.currentData()
        labels = (
            "comparison_original",
            "comparison_processed",
            "comparison_side_by_side",
        )
        self.comparison_mode_combo.blockSignals(True)
        for index, key in enumerate(labels):
            self.comparison_mode_combo.setItemText(index, self.translator._(key))
        if current is not None:
            index = self.comparison_mode_combo.findData(current)
            if index >= 0:
                self.comparison_mode_combo.setCurrentIndex(index)
        self.comparison_mode_combo.blockSignals(False)
        self.comparison_original_label.setText(self.translator._("comparison_original_label"))
        self.comparison_processed_label.setText(self.translator._("comparison_processed_label"))
        self.comparison_mode_label.setText(self.translator._("comparison_mode"))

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

        self.action_export = QAction(self.tr(self.translator._("action_export")))
        self.action_export.triggered.connect(self.on_export)
        self.action_export.setEnabled(False)
        file_menu.addAction(self.action_export)

        file_menu.addSeparator()

        self.action_exit = QAction(self.tr(self.translator._("action_exit")))
        self.action_exit.setShortcut(QKeySequence.StandardKey.Quit)
        self.action_exit.triggered.connect(self.close)
        file_menu.addAction(self.action_exit)

        edit_menu = self.menuBar().addMenu(self.tr(self.translator._("menu_edit")))
        self.edit_menu = edit_menu
        self.action_undo = QAction(self.tr(self.translator._("action_undo")))
        self.action_undo.setShortcut(QKeySequence.StandardKey.Undo)
        self.action_undo.triggered.connect(self.undo_processing)
        self.action_undo.setEnabled(False)
        edit_menu.addAction(self.action_undo)
        self.action_redo = QAction(self.tr(self.translator._("action_redo")))
        self.action_redo.setShortcut(QKeySequence.StandardKey.Redo)
        self.action_redo.triggered.connect(self.redo_processing)
        self.action_redo.setEnabled(False)
        edit_menu.addAction(self.action_redo)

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
        self.processing_panel.apply_requested.connect(self.apply_processing)
        self.processing_panel.reset_requested.connect(self.reset_processing)
        self.history_widget.undo_requested.connect(self.undo_processing)
        self.history_widget.redo_requested.connect(self.redo_processing)
        self.history_widget.reset_requested.connect(self.reset_processing)
        self.history_widget.stage_selected.connect(self.select_history_step)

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

    def on_export(self) -> None:
        """Export the original or active scientific image without changing state."""
        if self.pipeline is None or self.original_scientific is None:
            return
        dialog = ExportDialog(
            self.original_scientific,
            (
                self.processed_scientific
                if self.processed_scientific is not None
                else self.pipeline.current
            ),
            self.translator,
        )
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        try:
            destination = ScientificExporter.normalize_destination(
                dialog.destination, dialog.selected_format
            )
        except ScientificExportError:
            logger.exception("Could not normalize scientific export destination")
            self.status_label.showMessage(self.translator._("export_error"))
            return
        metadata_destination = destination.with_suffix(destination.suffix + ".json")
        image_exists = destination.exists()
        metadata_exists = metadata_destination.exists()
        overwrite_authorized = False
        remove_stale_metadata_authorized = False
        if dialog.include_metadata and (image_exists or metadata_exists):
            answer = QMessageBox.question(
                self,
                self.translator._("dialog_export"),
                self.translator._("export_overwrite_question"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            overwrite_authorized = True
        elif not dialog.include_metadata and image_exists and metadata_exists:
            answer = QMessageBox.question(
                self,
                self.translator._("dialog_export"),
                self.translator._("export_overwrite_and_remove_question"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            overwrite_authorized = True
            remove_stale_metadata_authorized = True
        elif not dialog.include_metadata and image_exists:
            answer = QMessageBox.question(
                self,
                self.translator._("dialog_export"),
                self.translator._("export_overwrite_question"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            overwrite_authorized = True
        elif not dialog.include_metadata and metadata_exists:
            answer = QMessageBox.question(
                self,
                self.translator._("dialog_export"),
                self.translator._("export_remove_stale_metadata_question"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            remove_stale_metadata_authorized = True
        array = (
            self.original_scientific
            if dialog.selected_source == "original"
            else self.processed_scientific
        )
        if array is None:
            return
        context = ExportContext(
            source_filename=self.current_image_path,
            source_sha256=self.pipeline.source_sha256,
            original_dimensions=tuple(self.pipeline.original.shape),
            original_dtype=str(self.pipeline.original.dtype),
            non_finite_policy=self.pipeline.non_finite_policy,
            active_history_step=self.pipeline.active_step,
            exported_history_step=(
                0 if dialog.selected_source == "original" else self.pipeline.active_step
            ),
            operations_applied=tuple(
                record.to_scientific_dict() for record in self.pipeline.history
            ),
            operations_redo=tuple(
                record.to_scientific_dict() for record in self.pipeline.redo_history
            ),
            source_kind=dialog.selected_source,
        )
        try:
            result = ScientificExporter().export(
                array,
                destination,
                dialog.selected_format,
                context=context,
                source_path=self.current_image_path,
                include_metadata=dialog.include_metadata,
                overwrite=overwrite_authorized,
                remove_stale_metadata=remove_stale_metadata_authorized,
            )
        except ScientificExportError:
            logger.exception("Scientific export failed")
            QMessageBox.critical(
                self,
                self.translator._("title_error"),
                self.translator._("export_failed"),
            )
            self.status_label.showMessage(self.translator._("status_error"))
            return
        self.status_label.showMessage(
            f"{self.translator._('export_complete')}: {result.image_path.name}"
        )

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
            if img_array is None:
                self.status_label.showMessage(self.translator._("status_error"))
                return
            bit_depth = self.image_handler.get_image_info().get("bit_depth", 8)
            self.data_manager.register_image(
                file_path,
                img_array,
                bit_depth,
                source_sha256=self.image_handler.file_hash,
            )
            self.pipeline = ProcessingPipeline(
                img_array,
                source_sha256=self.image_handler.file_hash,
            )
            self.original_scientific = self.pipeline.original
            self.processed_scientific = self.pipeline.current
            self.current_image_path = file_path
            self.histogram_widget.source_combo.setCurrentIndex(
                self.histogram_widget.source_combo.findData("original")
            )
            self.histogram_widget.set_image(self.original_scientific)
            self.histogram_widget.set_processed_image(self.processed_scientific)
            self._update_scientific_views()
            self._refresh_history_ui()

            info = self.image_handler.get_image_info()
            self.status_label.showMessage(
                f"{self.translator._('msg_image_loaded')} - "
                f"{info['filename']} - "
                f"{info['shape'][0]}x{info['shape'][1]} - "
                f"{info['bit_depth']}bit"
            )
            self.processing_panel.set_status("")
            logger.info(f"Image displayed: {file_path}")
        else:
            self.processing_panel.set_status(self.translator._("msg_error_load"))
            self.status_label.showMessage(self.translator._("status_error"))

    def _shared_display_bounds(self) -> tuple[float, float]:
        """Return one display range shared by original and processed images."""
        if self.original_scientific is None or self.processed_scientific is None:
            return 0.0, 1.0
        dtype = self.original_scientific.dtype
        if np.issubdtype(dtype, np.integer):
            limits = np.iinfo(dtype)
            return float(limits.min), float(limits.max)
        finite_min: float | None = None
        finite_max: float | None = None
        for image in (self.original_scientific, self.processed_scientific):
            finite = image[np.isfinite(image)]
            if finite.size == 0:
                continue
            image_min = float(np.min(finite))
            image_max = float(np.max(finite))
            finite_min = image_min if finite_min is None else min(finite_min, image_min)
            finite_max = image_max if finite_max is None else max(finite_max, image_max)
        if finite_min is None or finite_max is None:
            return 0.0, 1.0
        return finite_min, finite_max

    @staticmethod
    def _normalize_display(image: np.ndarray, lower: float, upper: float) -> np.ndarray:
        """Convert one RGB scientific array using a shared display range."""
        work = image.astype(np.float64, copy=False)
        if lower == upper:
            return np.full(image.shape, 128, dtype=np.uint8)
        work = np.nan_to_num(work, nan=lower, posinf=upper, neginf=lower)
        scale = max(abs(lower), abs(upper), 1.0)
        scaled_lower = lower / scale
        scaled_upper = upper / scale
        normalized = np.clip(
            (work / scale - scaled_lower) / (scaled_upper - scaled_lower),
            0.0,
            1.0,
        )
        return np.ascontiguousarray(np.rint(normalized * 255.0).astype(np.uint8))

    def _capture_viewer_navigation(self) -> list[tuple[ImageViewer, float, int, int]]:
        """Capture zoom and scroll positions before replacing viewer images."""
        viewers = (
            self.image_viewer,
            self.processed_image_viewer,
            self.comparison_original_viewer,
            self.comparison_processed_viewer,
        )
        return [
            (
                viewer,
                viewer.get_zoom(),
                viewer.scroll_area.horizontalScrollBar().value(),
                viewer.scroll_area.verticalScrollBar().value(),
            )
            for viewer in viewers
        ]

    def _restore_viewer_navigation(
        self,
        navigation: list[tuple[ImageViewer, float, int, int]],
    ) -> None:
        """Restore zoom and scroll positions after replacing viewer images."""
        self._viewer_sync_guard = True
        try:
            for viewer, zoom, horizontal, vertical in navigation:
                viewer.set_zoom(zoom)
                viewer.scroll_area.horizontalScrollBar().setValue(horizontal)
                viewer.scroll_area.verticalScrollBar().setValue(vertical)
        finally:
            self._viewer_sync_guard = False

    def _update_scientific_views(self, preserve_navigation: bool = False) -> None:
        """Refresh all display views from scientific original/current arrays."""
        navigation = self._capture_viewer_navigation() if preserve_navigation else None
        if self.original_scientific is None or self.processed_scientific is None:
            self.image_viewer.clear()
            self.processed_image_viewer.clear()
            self.comparison_original_viewer.clear()
            self.comparison_processed_viewer.clear()
            return
        lower, upper = self._shared_display_bounds()
        original_rgb = ImageHandler.array_to_rgb(self.original_scientific)
        processed_rgb = ImageHandler.array_to_rgb(self.processed_scientific)
        original_display = self._normalize_display(original_rgb, lower, upper)
        processed_display = self._normalize_display(processed_rgb, lower, upper)
        self.image_viewer.set_image(original_display)
        self.processed_image_viewer.set_image(processed_display)
        self.comparison_original_viewer.set_image(original_display)
        self.comparison_processed_viewer.set_image(processed_display)
        if navigation is not None:
            self._restore_viewer_navigation(navigation)

    def _contrast_pivot(self, image: np.ndarray) -> float:
        if np.issubdtype(image.dtype, np.integer):
            limits = np.iinfo(image.dtype)
            return float(limits.min) / 2.0 + float(limits.max) / 2.0
        finite = image[np.isfinite(image)]
        if finite.size == 0:
            return 0.0
        return float(np.min(finite)) / 2.0 + float(np.max(finite)) / 2.0

    def _make_operation(self, name: str, parameters: dict) -> ProcessingOperation:
        """Build one existing scientific operation from panel parameters."""
        if self.pipeline is None:
            raise InvalidOperationError(self.translator._("processing_no_image"))
        current = self.pipeline.current
        if name == "brightness":
            return BrightnessOperation(parameters["delta"])
        if name == "contrast":
            return ContrastOperation(
                parameters["factor"],
                pivot=self._contrast_pivot(current),
            )
        if name == "gamma":
            if np.issubdtype(current.dtype, np.floating):
                return GammaOperation(
                    parameters["gamma"],
                    lower=parameters["lower"],
                    upper=parameters["upper"],
                )
            return GammaOperation(parameters["gamma"])
        if name == "invert":
            if np.issubdtype(current.dtype, np.floating):
                return InvertOperation(
                    lower=parameters["lower"],
                    upper=parameters["upper"],
                )
            return InvertOperation()
        if name == "clahe":
            return CLAHEOperation(
                clip_limit=parameters["clip_limit"],
                tile_grid_size=parameters["tile_grid_size"],
            )
        raise InvalidOperationError(f"Unknown processing operation: {name}")

    def apply_processing(self, name: str, parameters: dict) -> None:
        """Apply one selected operation atomically to the current pipeline."""
        if self.pipeline is None:
            self.processing_panel.set_status(self.translator._("processing_no_image"))
            return
        comparison_mode = self.comparison_mode_combo.currentData()
        try:
            operation = self._make_operation(name, parameters)
            result = self.pipeline.apply(operation)
        except ProcessingError as exc:
            if name == "clahe" and (
                self.pipeline.current.ndim != 2
                or self.pipeline.current.dtype not in (np.dtype(np.uint8), np.dtype(np.uint16))
            ):
                message = self.translator._("processing_clahe_unsupported")
            else:
                message = f"{self.translator._('processing_error')}: {exc}"
            self.processing_panel.set_status(message)
            self.status_label.showMessage(message)
            return
        self.processed_scientific = result
        self.histogram_widget.set_processed_image(result)
        self._update_scientific_views(preserve_navigation=True)
        if comparison_mode == "original":
            processed_index = self.comparison_mode_combo.findData("processed")
            if processed_index >= 0:
                self.comparison_mode_combo.setCurrentIndex(processed_index)
        self._sync_history_to_data_manager()
        self._refresh_history_ui()
        self.processing_panel.set_status(self.translator._("status_ready"))

    def reset_processing(self) -> None:
        """Restore the pipeline and all views to the original scientific image."""
        if self.pipeline is None:
            self.processing_panel.set_status(self.translator._("processing_no_image"))
            return
        comparison_mode = self.comparison_mode_combo.currentData()
        self.processed_scientific = self.pipeline.reset()
        self.histogram_widget.set_processed_image(self.processed_scientific)
        self._update_scientific_views(preserve_navigation=True)
        self._sync_history_to_data_manager()
        self._refresh_history_ui()
        if comparison_mode == "original":
            self.comparison_mode_combo.setCurrentIndex(
                self.comparison_mode_combo.findData("original")
            )
        self.processing_panel.set_status(self.translator._("status_ready"))

    def undo_processing(self) -> None:
        """Undo one scientific operation and refresh every dependent view."""
        if self.pipeline is None:
            return
        try:
            self.processed_scientific = self.pipeline.undo()
        except ProcessingError as exc:
            self._report_history_error(exc)
            return
        self._refresh_after_history_transition()

    def redo_processing(self) -> None:
        """Redo one scientific operation and refresh every dependent view."""
        if self.pipeline is None:
            return
        try:
            self.processed_scientific = self.pipeline.redo()
        except ProcessingError as exc:
            self._report_history_error(exc)
            return
        self._refresh_after_history_transition()

    def select_history_step(self, step: int) -> None:
        """Activate a selected original, active, or redo history step."""
        if self.pipeline is None:
            return
        try:
            self.processed_scientific = self.pipeline.checkout(step)
        except ProcessingError as exc:
            self._report_history_error(exc)
            return
        self._refresh_after_history_transition()

    def _refresh_after_history_transition(self) -> None:
        """Refresh scientific data, displays, histogram, and history metadata."""
        self.histogram_widget.set_processed_image(self.processed_scientific)
        self._update_scientific_views(preserve_navigation=True)
        self._sync_history_to_data_manager()
        self._refresh_history_ui()
        self.processing_panel.set_status(self.translator._("status_ready"))

    def _report_history_error(self, error: ProcessingError) -> None:
        message = f"{self.translator._('processing_error')}: {error}"
        self.processing_panel.set_status(message)
        self.status_label.showMessage(message)

    def _sync_history_to_data_manager(self) -> None:
        if self.pipeline is None or self.current_image_path is None:
            return
        self.data_manager.set_processing_history(
            self.current_image_path,
            [record.to_scientific_dict() for record in self.pipeline.history],
        )

    def _refresh_history_ui(self) -> None:
        if self.pipeline is None:
            self.history_widget.clear()
            self.action_undo.setEnabled(False)
            self.action_redo.setEnabled(False)
            self.action_export.setEnabled(False)
            return
        self.history_widget.set_history(
            [record.to_scientific_dict() for record in self.pipeline.timeline],
            self.pipeline.active_step,
        )
        self.history_widget.set_command_state(
            self.pipeline.can_undo(),
            self.pipeline.can_redo(),
            True,
        )
        self.action_undo.setEnabled(self.pipeline.can_undo())
        self.action_redo.setEnabled(self.pipeline.can_redo())
        self.action_export.setEnabled(True)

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
        self.action_export.setText(self.translator._("action_export"))
        self.action_exit.setText(self.translator._("action_exit"))
        self.action_undo.setText(self.translator._("action_undo"))
        self.action_redo.setText(self.translator._("action_redo"))

        self.action_zoom_in.setText(self.translator._("action_zoom_in"))
        self.action_zoom_out.setText(self.translator._("action_zoom_out"))
        self.action_fit.setText(self.translator._("action_fit_window"))
        self.action_toggle_histogram.setText(self.translator._("action_toggle_histogram"))

        self.action_language.setText(self.translator._("action_language"))
        self.action_about.setText(self.translator._("action_about"))

        # Update menu titles without recreating actions or toolbar bindings.
        self.file_menu.setTitle(self.translator._("menu_file"))
        self.edit_menu.setTitle(self.translator._("menu_edit"))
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
        self.tools_tabs.setTabText(
            self.history_tab_index,
            self.translator._("tab_history"),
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
        if hasattr(self.history_widget, "retranslate_ui"):
            self.history_widget.retranslate_ui()
        self._retranslate_comparison()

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
        self.pipeline = None
        self.original_scientific = None
        self.processed_scientific = None
        self.current_image_path = None
        self.action_export.setEnabled(False)
        self.histogram_widget.clear()
        self.history_widget.clear()
        self._update_scientific_views()
        logger.info("Resources cleaned up")
        event.accept()
