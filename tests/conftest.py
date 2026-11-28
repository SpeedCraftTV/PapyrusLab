"""Pytest configuration and fixtures."""

from pathlib import Path

import numpy as np
import pytest

from papyruslab.core.data_manager import DataManager
from papyruslab.core.image_handler import ImageHandler
from papyruslab.i18n.translator import Translator


@pytest.fixture
def image_handler():
    """Fixture providing an ImageHandler instance."""
    return ImageHandler()


@pytest.fixture
def data_manager():
    """Fixture providing a DataManager instance."""
    return DataManager()


@pytest.fixture
def translator():
    """Fixture providing a Translator instance."""
    return Translator("en")


@pytest.fixture
def sample_image_array():
    """Fixture providing a sample image array."""
    return np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)


@pytest.fixture
def sample_grayscale_array():
    """Fixture providing a sample grayscale image array."""
    return np.random.randint(0, 256, (100, 100), dtype=np.uint8)


@pytest.fixture
def sample_16bit_array():
    """Fixture providing a sample 16-bit image array."""
    return np.random.randint(0, 65536, (100, 100), dtype=np.uint16)


@pytest.fixture
def test_data_dir():
    """Fixture providing the test data directory."""
    data_dir = Path(__file__).parent / "data"
    data_dir.mkdir(exist_ok=True)
    return data_dir


@pytest.fixture
def test_image_path(test_data_dir, sample_image_array):
    """Fixture providing a test image file path."""
    from PIL import Image

    img_path = test_data_dir / "test_image.png"
    Image.fromarray(sample_image_array).save(img_path)
    yield img_path
    # Cleanup
    img_path.unlink(missing_ok=True)


@pytest.fixture
def test_large_image_path(test_data_dir):
    """Fixture providing a large test image file path for pan testing."""
    from PIL import Image

    img_path = test_data_dir / "test_large_image.png"
    # Create a large image for testing pan
    large_array = np.random.randint(0, 256, (500, 500, 3), dtype=np.uint8)
    Image.fromarray(large_array).save(img_path)
    yield img_path
    # Cleanup
    img_path.unlink(missing_ok=True)


@pytest.fixture
def main_window(qapp):
    """Fixture providing a MainWindow instance for testing."""
    from papyruslab.ui.main_window import MainWindow

    window = MainWindow()
    yield window
    window.close()
