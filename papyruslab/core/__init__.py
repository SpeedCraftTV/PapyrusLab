"""Core scientific and data management modules."""

from papyruslab.core.constants import (
    MAIN_WINDOW_HEIGHT,
    MAIN_WINDOW_WIDTH,
    MAX_ZOOM,
    MIN_WINDOW_HEIGHT,
    MIN_WINDOW_WIDTH,
    MIN_ZOOM,
    SUPPORTED_FORMATS,
    ZOOM_STEP,
)
from papyruslab.core.data_manager import DataManager
from papyruslab.core.export import (
    ExportContext,
    ExportFileError,
    ExportResult,
    ScientificExporter,
    ScientificExportError,
    UnsupportedExportError,
)
from papyruslab.core.histogram import (
    HistogramError,
    HistogramResult,
    HistogramStatistics,
    calculate_histogram,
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
    CallableOperation,
    InvalidImageError,
    InvalidOperationError,
    OperationExecutionError,
    OperationRecord,
    OperationSpec,
    ProcessingError,
    ProcessingOperation,
    ProcessingPipeline,
)

__all__ = [
    "DataManager",
    "ExportContext",
    "ExportFileError",
    "ExportResult",
    "ScientificExportError",
    "ScientificExporter",
    "UnsupportedExportError",
    "ImageHandler",
    "HistogramError",
    "HistogramResult",
    "HistogramStatistics",
    "calculate_histogram",
    "BrightnessOperation",
    "CLAHEOperation",
    "ContrastOperation",
    "GammaOperation",
    "InvertOperation",
    "ProcessingError",
    "InvalidImageError",
    "InvalidOperationError",
    "OperationExecutionError",
    "OperationSpec",
    "OperationRecord",
    "ProcessingOperation",
    "CallableOperation",
    "ProcessingPipeline",
    "SUPPORTED_FORMATS",
    "MIN_ZOOM",
    "MAX_ZOOM",
    "ZOOM_STEP",
    "MAIN_WINDOW_WIDTH",
    "MAIN_WINDOW_HEIGHT",
    "MIN_WINDOW_WIDTH",
    "MIN_WINDOW_HEIGHT",
]
