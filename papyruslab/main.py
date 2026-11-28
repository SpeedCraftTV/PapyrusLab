"""
Main entry point for PapyrusLab application.
"""

import logging
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from papyruslab.core.constants import APP_NAME, LOG_FORMAT, LOG_LEVEL
from papyruslab.ui.main_window import MainWindow


def setup_logging():
    """Setup application logging."""
    log_format = logging.Formatter(LOG_FORMAT)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(LOG_LEVEL)
    console_handler.setFormatter(log_format)

    # Root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(LOG_LEVEL)
    root_logger.addHandler(console_handler)

    # File handler (optional)
    log_dir = Path.home() / ".papyruslab" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / "papyruslab.log"
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(LOG_LEVEL)
    file_handler.setFormatter(log_format)
    root_logger.addHandler(file_handler)


def main():
    """Main entry point."""
    setup_logging()
    logger = logging.getLogger(__name__)

    logger.info(f"Starting {APP_NAME}")

    try:
        app = QApplication(sys.argv)
        window = MainWindow()
        window.show()

        logger.info("Application started successfully")
        sys.exit(app.exec())

    except Exception as e:
        logger.exception(f"Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
