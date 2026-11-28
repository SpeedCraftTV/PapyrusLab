"""Global application constants."""

from pathlib import Path

# Application metadata
APP_NAME = "PapyrusLab"
APP_VERSION = "0.1.1"
APP_SUBTITLE = "Digital Papyrus Research Studio"

# Paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESOURCES_DIR = Path(__file__).parent.parent / "resources"
TESTS_DIR = PROJECT_ROOT / "tests"

# Supported image formats
SUPPORTED_FORMATS = {
    ".png": "PNG Image",
    ".jpg": "JPEG Image",
    ".jpeg": "JPEG Image",
    ".tif": "TIFF Image",
    ".tiff": "TIFF Image",
}

SUPPORTED_FORMATS_FILTER = "Images (*.png *.jpg *.jpeg *.tif *.tiff);;PNG (*.png);;JPEG (*.jpg *.jpeg);;TIFF (*.tif *.tiff)"

# Image processing
MAX_IMAGE_WIDTH = 32768
MAX_IMAGE_HEIGHT = 32768
MIN_ZOOM = 0.1
MAX_ZOOM = 5.0
ZOOM_STEP = 0.1

# UI dimensions
# Default sizes, will be adapted to screen in MainWindow
MAIN_WINDOW_WIDTH = 1400
MAIN_WINDOW_HEIGHT = 900
MIN_WINDOW_WIDTH = 1000
MIN_WINDOW_HEIGHT = 700
SIDEBAR_WIDTH = 250
STATUSBAR_HEIGHT = 25

# UI themes
DEFAULT_THEME = "dark"
AVAILABLE_THEMES = ["dark", "light"]

# Default language
DEFAULT_LANGUAGE = "en"
SUPPORTED_LANGUAGES = ["en", "fr"]

# Logging
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
