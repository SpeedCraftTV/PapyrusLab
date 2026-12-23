"""Unit tests for data manager."""

import json

from papyruslab.core.data_manager import ImageMetadata


class TestImageMetadata:
    """Test suite for ImageMetadata class."""

    def test_init(self):
        """Test ImageMetadata initialization."""
        metadata = ImageMetadata(
            file_path="/path/to/image.png",
            file_name="image.png",
            bit_depth=8,
            width=100,
            height=100,
            channels=3,
            dtype="uint8",
            original_size=30000,
            load_timestamp="2024-01-01T00:00:00",
        )

        assert metadata.file_name == "image.png"
        assert metadata.bit_depth == 8
        assert metadata.processing_history == []

    def test_to_dict(self):
        """Test converting metadata to dictionary."""
        metadata = ImageMetadata(
            file_path="/path/to/image.png",
            file_name="image.png",
            bit_depth=8,
            width=100,
            height=100,
            channels=3,
            dtype="uint8",
            original_size=30000,
            load_timestamp="2024-01-01T00:00:00",
        )

        d = metadata.to_dict()
        assert d["file_name"] == "image.png"
        assert d["bit_depth"] == 8

    def test_to_json(self):
        """Test converting metadata to JSON."""
        metadata = ImageMetadata(
            file_path="/path/to/image.png",
            file_name="image.png",
            bit_depth=8,
            width=100,
            height=100,
            channels=3,
            dtype="uint8",
            original_size=30000,
            load_timestamp="2024-01-01T00:00:00",
        )

        json_str = metadata.to_json()
        parsed = json.loads(json_str)
        assert parsed["file_name"] == "image.png"


class TestDataManager:
    """Test suite for DataManager class."""

    def test_init(self, data_manager):
        """Test DataManager initialization."""
        assert data_manager.metadata_registry == {}
        assert data_manager.project_root is None

    def test_register_image_rgb(self, data_manager, sample_image_array, tmp_path):
        """Test registering an RGB image."""
        test_file = tmp_path / "test.png"
        test_file.touch()

        result = data_manager.register_image(str(test_file), sample_image_array, bit_depth=8)

        assert result is True
        assert str(test_file) in data_manager.metadata_registry

    def test_register_image_grayscale(self, data_manager, sample_grayscale_array, tmp_path):
        """Test registering a grayscale image."""
        test_file = tmp_path / "test.png"
        test_file.touch()

        result = data_manager.register_image(str(test_file), sample_grayscale_array, bit_depth=8)

        assert result is True
        metadata = data_manager.get_metadata(str(test_file))
        assert metadata.channels == 1

    def test_get_metadata(self, data_manager, sample_image_array, tmp_path):
        """Test retrieving metadata."""
        test_file = tmp_path / "test.png"
        test_file.touch()

        data_manager.register_image(str(test_file), sample_image_array, 8)
        metadata = data_manager.get_metadata(str(test_file))

        assert metadata is not None
        assert metadata.file_name == "test.png"

    def test_get_nonexistent_metadata(self, data_manager):
        """Test retrieving non-existent metadata."""
        metadata = data_manager.get_metadata("/nonexistent/path")
        assert metadata is None

    def test_add_processing_step(self, data_manager, sample_image_array, tmp_path):
        """Test adding a processing step."""
        test_file = tmp_path / "test.png"
        test_file.touch()

        data_manager.register_image(str(test_file), sample_image_array, 8)

        result = data_manager.add_processing_step(
            str(test_file), "brightness_adjustment", {"value": 50}
        )

        assert result is True
        history = data_manager.get_processing_history(str(test_file))
        assert len(history) == 1
        assert history[0]["operation"] == "brightness_adjustment"

    def test_get_processing_history(self, data_manager, sample_image_array, tmp_path):
        """Test getting processing history."""
        test_file = tmp_path / "test.png"
        test_file.touch()

        data_manager.register_image(str(test_file), sample_image_array, 8)
        data_manager.add_processing_step(str(test_file), "op1")
        data_manager.add_processing_step(str(test_file), "op2")

        history = data_manager.get_processing_history(str(test_file))
        assert len(history) == 2
        assert history[0]["operation"] == "op1"
        assert history[1]["operation"] == "op2"

    def test_source_identity_and_history_replacement_are_independent(
        self,
        data_manager,
        sample_image_array,
        tmp_path,
    ):
        """Test source identity and defensive history synchronization."""
        test_file = tmp_path / "test.png"
        test_file.touch()
        data_manager.register_image(
            str(test_file),
            sample_image_array,
            bit_depth=8,
            source_sha256="sha256-value",
        )

        metadata = data_manager.get_metadata(str(test_file))
        assert metadata is not None
        assert metadata.source_sha256 == "sha256-value"

        history = [{"operation": "brightness", "parameters": {"delta": 2}}]
        assert data_manager.set_processing_history(str(test_file), history)
        history[0]["parameters"]["delta"] = 99
        stored = data_manager.get_processing_history(str(test_file))
        assert stored == [{"operation": "brightness", "parameters": {"delta": 2}}]
        stored[0]["parameters"]["delta"] = 77
        assert data_manager.get_processing_history(str(test_file))[0]["parameters"]["delta"] == 2

    def test_clear_registry(self, data_manager, sample_image_array, tmp_path):
        """Test clearing the metadata registry."""
        test_file = tmp_path / "test.png"
        test_file.touch()

        data_manager.register_image(str(test_file), sample_image_array, 8)
        assert len(data_manager.metadata_registry) > 0

        data_manager.clear_registry()
        assert len(data_manager.metadata_registry) == 0

    def test_export_metadata(self, data_manager, sample_image_array, tmp_path):
        """Test exporting metadata to JSON."""
        test_file = tmp_path / "test.png"
        test_file.touch()

        data_manager.register_image(str(test_file), sample_image_array, 8)

        export_file = tmp_path / "metadata.json"
        json_str = data_manager.export_metadata(str(export_file))

        assert json_str is not None
        assert export_file.exists()

        # Verify the exported file is valid JSON
        with open(export_file) as f:
            parsed = json.load(f)
        assert str(test_file) in parsed
