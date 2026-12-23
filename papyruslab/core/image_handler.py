"""
Image I/O and processing module.

Handles loading, validation, and processing of scientific images while
preserving numerical depth and ensuring non-destructive operations.
"""

import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from papyruslab.core.constants import SUPPORTED_FORMATS

logger = logging.getLogger(__name__)


class ImageHandler:
    """
    Manages image loading, validation, and basic operations.

    Preserves:
    - Original bit depth (16-bit TIFF, etc.)
    - Non-destructive processing
    - Scientific integrity of numerical data
    """

    def __init__(self):
        """Initialize the image handler."""
        self.current_image: Optional[np.ndarray] = None
        self.current_path: Optional[Path] = None
        self.original_dtype: Optional[np.dtype] = None
        self.metadata: dict = {}
        self.import_timestamp: Optional[str] = None
        self.file_hash: Optional[str] = None

    def load_image(self, file_path: str) -> bool:
        """
        Load an image from file.

        Args:
            file_path: Path to the image file

        Returns:
            True if successful, False otherwise
        """
        try:
            path = Path(file_path)

            if not path.exists():
                logger.error(f"File not found: {file_path}")
                return False

            if path.suffix.lower() not in SUPPORTED_FORMATS:
                logger.error(f"Unsupported format: {path.suffix}")
                return False

            # Calculate file hash before loading
            file_hash = self._calculate_file_hash(path)

            # Load image using OpenCV (preserves depth)
            img = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)

            if img is None:
                logger.error(f"Failed to load image: {file_path}")
                return False

            # Validate image data
            if not self._validate_image_data(img):
                logger.error(f"Invalid image data: {file_path}")
                return False

            self.current_image = img
            self.current_path = path
            self.original_dtype = img.dtype
            self.file_hash = file_hash
            self.import_timestamp = datetime.now(timezone.utc).isoformat()

            # Extract metadata
            self._extract_metadata(path)

            logger.info(
                f"Loaded image: {path.name} - "
                f"Shape: {img.shape}, Dtype: {img.dtype}, "
                f"Import: {self.import_timestamp}"
            )
            return True

        except Exception as e:
            logger.error(f"Error loading image: {e}")
            return False

    def get_image_array(self) -> Optional[np.ndarray]:
        """
        Get the current image as numpy array.

        Returns a copy to prevent accidental modification of internal data.

        Returns:
            Numpy array copy or None if no image loaded
        """
        if self.current_image is None:
            return None
        return self.current_image.copy()

    def get_image_shape(self) -> Optional[Tuple[int, int, int]]:
        """
        Get image dimensions.

        Returns:
            (height, width, channels) or None
        """
        if self.current_image is None:
            return None

        if len(self.current_image.shape) == 2:
            h, w = self.current_image.shape
            return (h, w, 1)

        return tuple(self.current_image.shape)

    def get_image_info(self) -> dict:
        """
        Get comprehensive image information.

        Returns:
            Dictionary with image metadata
        """
        if self.current_image is None:
            return {}

        shape = self.get_image_shape()
        return {
            "path": str(self.current_path),
            "filename": self.current_path.name if self.current_path else None,
            "shape": shape,
            "dtype": str(self.original_dtype),
            "bit_depth": self._calculate_bit_depth(),
            "size_mb": self.current_image.nbytes / (1024 * 1024),
            "metadata": self.metadata,
        }

    def convert_to_rgb(self) -> Optional[np.ndarray]:
        """
        Convert image to RGB for visualization while preserving original.

        Non-destructive operation: returns a copy.

        Returns:
            RGB array or None
        """
        if self.current_image is None:
            return None

        return self.array_to_rgb(self.current_image)

    @staticmethod
    def array_to_rgb(image: np.ndarray) -> np.ndarray:
        """Return an independent RGB representation of a scientific array."""
        img = np.array(image, copy=True, order="K")

        if len(img.shape) == 2:
            # Grayscale to RGB
            rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:
            # RGBA to RGB
            rgb = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        elif img.shape[2] == 3:
            # BGR to RGB (OpenCV loads as BGR)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            rgb = img

        return rgb

    def convert_to_uint8_normalized(self) -> Optional[np.ndarray]:
        """
        Convert image to uint8 for display (normalize if needed).

        Strategy for constant-value images:
        - For uint8 already: preserve directly (no data loss)
        - For other dtypes with min == max:
          Returns the constant value as full array (preserves the value)
          Scaled appropriately to 0-255 range if needed

        Returns:
            uint8 normalized array or None
        """
        rgb = self.convert_to_rgb()

        if rgb is None:
            return None

        # Already uint8, no normalization needed
        if rgb.dtype == np.uint8:
            return rgb

        # Normalize to 0-255 range
        rgb_min = np.nanmin(rgb)
        rgb_max = np.nanmax(rgb)

        # Check for NaN or Inf
        if np.isnan(rgb_min) or np.isnan(rgb_max):
            logger.warning("Image contains NaN values, replacing with zeros")
            rgb = np.nan_to_num(rgb, nan=0.0)
            rgb_min = np.nanmin(rgb)
            rgb_max = np.nanmax(rgb)

        if np.isinf(rgb_min) or np.isinf(rgb_max):
            logger.warning("Image contains Inf values, clipping to safe range")
            rgb = np.clip(rgb, -1e6, 1e6)
            rgb_min = rgb.min()
            rgb_max = rgb.max()

        # Handle constant images (min == max)
        if rgb_max == rgb_min:
            # For constant images, preserve the value scaled to uint8 range
            if rgb.dtype in [np.float32, np.float64]:
                # Float constant in [0,1] range -> scale to 0-255
                constant_val = float(rgb_min)
                if 0 <= constant_val <= 1:
                    display_val = int(constant_val * 255)
                # Float in [0, 255] -> use directly
                elif 0 <= constant_val <= 255:
                    display_val = int(constant_val)
                # Other ranges -> use 128 as neutral gray
                else:
                    display_val = 128
            else:
                # Integer types: scale to 0-255 if needed
                constant_val = int(rgb_min)
                if 0 <= constant_val <= 255:
                    display_val = constant_val
                else:
                    # Scale larger range (like uint16) to uint8
                    # Map from 0-65535 (uint16) or 0-max to 0-255
                    display_val = min(255, int((constant_val / 65535.0) * 255))

            # Create new array with uint8 dtype and constant value
            rgb = np.full(rgb.shape, display_val, dtype=np.uint8)
        elif rgb_max > rgb_min:
            # Normal normalization for non-constant images
            # Use float64 intermediate to prevent overflow
            rgb_normalized = (rgb.astype(np.float64) - rgb_min) / (rgb_max - rgb_min)
            rgb = (rgb_normalized * 255).astype(np.uint8)
        else:
            # Shouldn't happen, but handle gracefully
            rgb = np.zeros(rgb.shape, dtype=np.uint8)

        return rgb

    def clear(self):
        """Clear the current image and metadata."""
        self.current_image = None
        self.current_path = None
        self.original_dtype = None
        self.metadata = {}
        self.import_timestamp = None
        self.file_hash = None

    def _extract_metadata(self, path: Path):
        """
        Extract metadata from image file.

        Args:
            path: Path to image file
        """
        self.metadata = {
            "file_size": path.stat().st_size,
            "file_modified": path.stat().st_mtime,
            "file_created": path.stat().st_ctime,
            "import_timestamp": self.import_timestamp,
            "file_hash": self.file_hash,
        }

        # Additional metadata for specific formats
        try:
            if path.suffix.lower() in [".tif", ".tiff", ".png"]:
                with Image.open(path) as pil_img:
                    if hasattr(pil_img, "info"):
                        self.metadata["pil_info"] = dict(pil_img.info)
        except Exception as e:
            logger.debug(f"Could not extract additional metadata: {e}")

    def _calculate_bit_depth(self) -> int:
        """
        Calculate bit depth of current image.

        Returns:
            Bit depth (8, 16, 32, etc.)
        """
        if self.original_dtype is None:
            return 0

        dtype_str = str(self.original_dtype)

        if "uint8" in dtype_str or "int8" in dtype_str:
            return 8
        elif "uint16" in dtype_str or "int16" in dtype_str:
            return 16
        elif "uint32" in dtype_str or "int32" in dtype_str:
            return 32
        elif "float32" in dtype_str:
            return 32
        elif "float64" in dtype_str:
            return 64

        return int(self.original_dtype.itemsize * 8)

    def _calculate_file_hash(self, path: Path, algorithm: str = "sha256") -> str:
        """
        Calculate hash of file for integrity verification.

        Args:
            path: Path to file
            algorithm: Hash algorithm (default: sha256)

        Returns:
            Hex hash string
        """
        hash_obj = hashlib.new(algorithm)
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_obj.update(chunk)
        return hash_obj.hexdigest()

    def _validate_image_data(self, img: np.ndarray) -> bool:
        """
        Validate image array for scientific integrity.

        Checks:
        - Non-empty array
        - Valid dtype
        - Reasonable dimensions

        Args:
            img: Image array to validate

        Returns:
            True if valid, False otherwise
        """
        if img is None or img.size == 0:
            logger.error("Image array is empty")
            return False

        # Check dtype is a standard numpy numeric type
        if not np.issubdtype(img.dtype, np.number):
            logger.error(f"Invalid image dtype: {img.dtype}")
            return False

        # Check dimensions (2D for grayscale, 3D for color)
        if len(img.shape) not in [2, 3]:
            logger.error(f"Invalid image dimensions: {img.shape}")
            return False

        # Check image isn't too large (> 1 GB)
        if img.nbytes > 1e9:
            logger.warning(f"Large image detected: {img.nbytes / 1e9:.1f} GB")

        return True
