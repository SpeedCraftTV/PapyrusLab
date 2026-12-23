"""
Data management and scientific data preservation module.

Ensures separation between original scientific data and its visual representation.
Implements non-destructive processing and metadata preservation.
"""

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, cast

logger = logging.getLogger(__name__)


@dataclass
class ImageMetadata:
    """Scientific metadata for an image."""

    file_path: str
    file_name: str
    bit_depth: int
    width: int
    height: int
    channels: int
    dtype: str
    original_size: int
    load_timestamp: str
    processing_history: list[dict] = None  # type: ignore
    source_sha256: Optional[str] = None

    def __post_init__(self):
        """Initialize processing history if not provided."""
        if self.processing_history is None:
            self.processing_history = []

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)

    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=2)


class DataManager:
    """
    Manages scientific data integrity and preservation.

    Responsibilities:
    - Maintain separation between original and processed data
    - Track data provenance and processing history
    - Ensure non-destructive operations
    - Preserve numerical precision
    """

    def __init__(self):
        """Initialize the data manager."""
        self.metadata_registry: Dict[str, ImageMetadata] = {}
        self.project_root: Optional[Path] = None

    def register_image(
        self,
        file_path: str,
        image_array,
        bit_depth: int,
        source_sha256: Optional[str] = None,
    ) -> bool:
        """
        Register an image and its metadata.

        Args:
            file_path: Path to the original image file
            image_array: Numpy array of the image
            bit_depth: Bit depth of the image

        Returns:
            True if successful
        """
        try:
            path = Path(file_path)

            if len(image_array.shape) == 2:
                height, width = image_array.shape
                channels = 1
            else:
                height, width, channels = image_array.shape

            metadata = ImageMetadata(
                file_path=str(path),
                file_name=path.name,
                bit_depth=bit_depth,
                width=width,
                height=height,
                channels=channels,
                dtype=str(image_array.dtype),
                original_size=image_array.nbytes,
                load_timestamp=str(path.stat().st_mtime),
                source_sha256=source_sha256,
            )

            self.metadata_registry[str(path)] = metadata
            logger.info(f"Registered image metadata: {path.name}")
            return True

        except Exception as e:
            logger.error(f"Failed to register image: {e}")
            return False

    def get_metadata(self, file_path: str) -> Optional[ImageMetadata]:
        """
        Retrieve metadata for an image.

        Args:
            file_path: Path to the image file

        Returns:
            ImageMetadata or None
        """
        return self.metadata_registry.get(file_path)

    def add_processing_step(
        self,
        file_path: str,
        operation: str,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Record a processing step in the history.

        Args:
            file_path: Path to the image file
            operation: Name of the operation
            parameters: Operation parameters

        Returns:
            True if successful
        """
        metadata = self.metadata_registry.get(file_path)

        if metadata is None:
            logger.warning(f"No metadata found for {file_path}")
            return False

        step = {
            "operation": operation,
            "parameters": parameters or {},
            "timestamp": str(Path(file_path).stat().st_mtime),
        }

        metadata.processing_history.append(step)
        logger.info(f"Added processing step: {operation} to {Path(file_path).name}")
        return True

    def get_processing_history(self, file_path: str) -> list[dict]:
        """
        Get the processing history for an image.

        Args:
            file_path: Path to the image file

        Returns:
            List of processing steps
        """
        metadata = self.metadata_registry.get(file_path)

        if metadata is None:
            return []

        history = metadata.processing_history if metadata.processing_history is not None else []
        return cast(list[dict], json.loads(json.dumps(history, allow_nan=False)))

    def clear_processing_history(self, file_path: str) -> bool:
        """Clear the recorded processing history for one registered image."""
        metadata = self.metadata_registry.get(file_path)
        if metadata is None:
            logger.warning(f"No metadata found for {file_path}")
            return False
        metadata.processing_history.clear()
        logger.info(f"Cleared processing history for {Path(file_path).name}")
        return True

    def set_processing_history(self, file_path: str, history: list[dict]) -> bool:
        """Replace one image's mirrored history with an independent copy."""
        metadata = self.metadata_registry.get(file_path)
        if metadata is None:
            logger.warning(f"No metadata found for {file_path}")
            return False
        metadata.processing_history = cast(
            list[dict],
            json.loads(json.dumps(history, allow_nan=False)),
        )
        logger.info(f"Synchronized processing history for {Path(file_path).name}")
        return True

    def clear_registry(self):
        """Clear all registered metadata."""
        self.metadata_registry.clear()
        logger.info("Cleared metadata registry")

    def clear(self):
        """Clear all data (alias for clear_registry for consistency)."""
        self.clear_registry()
        logger.info("Cleared metadata registry")

    def export_metadata(self, file_path: str) -> Optional[str]:
        """
        Export metadata as JSON.

        Args:
            file_path: Path where to save the metadata

        Returns:
            JSON string or None
        """
        try:
            path = Path(file_path)
            metadata_dict = {k: v.to_dict() for k, v in self.metadata_registry.items()}

            json_data = json.dumps(metadata_dict, indent=2)

            with open(path, "w") as f:
                f.write(json_data)

            logger.info(f"Exported metadata to {file_path}")
            return json_data

        except Exception as e:
            logger.error(f"Failed to export metadata: {e}")
            return None
