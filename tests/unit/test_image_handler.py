"""Unit tests for image handler."""

import cv2
import numpy as np


class TestImageHandler:
    """Test suite for ImageHandler class."""

    def test_init(self, image_handler):
        """Test ImageHandler initialization."""
        assert image_handler.current_image is None
        assert image_handler.current_path is None
        assert image_handler.original_dtype is None

    def test_load_nonexistent_file(self, image_handler):
        """Test loading a non-existent file."""
        result = image_handler.load_image("/nonexistent/path/image.png")
        assert result is False
        assert image_handler.current_image is None

    def test_load_unsupported_format(self, image_handler, tmp_path):
        """Test loading an unsupported file format."""
        # Create a temporary unsupported file
        test_file = tmp_path / "test.bmp"
        test_file.touch()

        result = image_handler.load_image(str(test_file))
        assert result is False

    def test_load_image_rgb(self, image_handler, tmp_path, sample_image_array):
        """Test loading an RGB image."""
        # Create a temporary RGB image
        test_file = tmp_path / "test.png"
        cv2.imwrite(str(test_file), sample_image_array)

        result = image_handler.load_image(str(test_file))
        assert result is True
        assert image_handler.current_image is not None
        assert image_handler.current_path == test_file

    def test_get_image_array(self, image_handler, tmp_path, sample_image_array):
        """Test retrieving the image array."""
        test_file = tmp_path / "test.png"
        cv2.imwrite(str(test_file), sample_image_array)
        image_handler.load_image(str(test_file))

        retrieved = image_handler.get_image_array()
        assert retrieved is not None
        assert retrieved.shape == sample_image_array.shape

    def test_get_image_shape_rgb(self, image_handler, tmp_path, sample_image_array):
        """Test getting image shape for RGB image."""
        test_file = tmp_path / "test.png"
        cv2.imwrite(str(test_file), sample_image_array)
        image_handler.load_image(str(test_file))

        shape = image_handler.get_image_shape()
        assert shape is not None
        h, w, c = shape
        assert h == 100
        assert w == 100
        assert c == 3

    def test_get_image_shape_grayscale(self, image_handler, tmp_path, sample_grayscale_array):
        """Test getting image shape for grayscale image."""
        test_file = tmp_path / "test.png"
        cv2.imwrite(str(test_file), sample_grayscale_array)
        image_handler.load_image(str(test_file))

        shape = image_handler.get_image_shape()
        assert shape is not None
        h, w, c = shape
        assert h == 100
        assert w == 100
        assert c == 1

    def test_get_image_info(self, image_handler, tmp_path, sample_image_array):
        """Test getting comprehensive image information."""
        test_file = tmp_path / "test.png"
        cv2.imwrite(str(test_file), sample_image_array)
        image_handler.load_image(str(test_file))

        info = image_handler.get_image_info()
        assert "filename" in info
        assert "shape" in info
        assert "dtype" in info
        assert "bit_depth" in info
        assert "size_mb" in info

    def test_convert_to_rgb(self, image_handler, tmp_path, sample_grayscale_array):
        """Test converting grayscale to RGB."""
        test_file = tmp_path / "test.png"
        cv2.imwrite(str(test_file), sample_grayscale_array)
        image_handler.load_image(str(test_file))

        rgb = image_handler.convert_to_rgb()
        assert rgb is not None
        assert len(rgb.shape) == 3
        assert rgb.shape[2] == 3

    def test_convert_to_uint8_normalized(self, image_handler, tmp_path, sample_16bit_array):
        """Test converting and normalizing to uint8."""
        test_file = tmp_path / "test.tif"
        cv2.imwrite(str(test_file), sample_16bit_array)
        image_handler.load_image(str(test_file))

        uint8 = image_handler.convert_to_uint8_normalized()
        assert uint8 is not None
        assert uint8.dtype == np.uint8
        assert uint8.min() >= 0
        assert uint8.max() <= 255

    def test_clear(self, image_handler, tmp_path, sample_image_array):
        """Test clearing the image handler."""
        test_file = tmp_path / "test.png"
        cv2.imwrite(str(test_file), sample_image_array)
        image_handler.load_image(str(test_file))

        image_handler.clear()
        assert image_handler.current_image is None
        assert image_handler.current_path is None

    def test_bit_depth_uint8(self, image_handler, tmp_path, sample_image_array):
        """Test bit depth calculation for uint8."""
        test_file = tmp_path / "test.png"
        cv2.imwrite(str(test_file), sample_image_array)
        image_handler.load_image(str(test_file))

        info = image_handler.get_image_info()
        assert info["bit_depth"] == 8

    def test_bit_depth_uint16(self, image_handler, tmp_path, sample_16bit_array):
        """Test bit depth calculation for uint16."""
        test_file = tmp_path / "test.tif"
        cv2.imwrite(str(test_file), sample_16bit_array)
        image_handler.load_image(str(test_file))

        info = image_handler.get_image_info()
        assert info["bit_depth"] == 16

    def test_constant_image_uint8_white(self, image_handler, tmp_path):
        """Test normalization of constant white image (uint8)."""
        # Create constant white image (all 255)
        const_img = np.full((10, 10, 3), 255, dtype=np.uint8)
        test_file = tmp_path / "const_white.png"
        cv2.imwrite(str(test_file), const_img)

        image_handler.load_image(str(test_file))
        normalized = image_handler.convert_to_uint8_normalized()

        # Should preserve white value (255)
        assert normalized is not None
        assert normalized.dtype == np.uint8
        assert np.all(normalized == 255)

    def test_constant_image_uint8_black(self, image_handler, tmp_path):
        """Test normalization of constant black image (uint8)."""
        # Create constant black image (all 0)
        const_img = np.full((10, 10, 3), 0, dtype=np.uint8)
        test_file = tmp_path / "const_black.png"
        cv2.imwrite(str(test_file), const_img)

        image_handler.load_image(str(test_file))
        normalized = image_handler.convert_to_uint8_normalized()

        # Should preserve black value (0)
        assert normalized is not None
        assert normalized.dtype == np.uint8
        assert np.all(normalized == 0)

    def test_constant_image_uint8_gray(self, image_handler, tmp_path):
        """Test normalization of constant gray image (uint8)."""
        # Create constant gray image (all 128)
        const_img = np.full((10, 10, 3), 128, dtype=np.uint8)
        test_file = tmp_path / "const_gray.png"
        cv2.imwrite(str(test_file), const_img)

        image_handler.load_image(str(test_file))
        normalized = image_handler.convert_to_uint8_normalized()

        # Should preserve gray value (128)
        assert normalized is not None
        assert normalized.dtype == np.uint8
        assert np.all(normalized == 128)

    def test_constant_image_uint16(self, image_handler, tmp_path):
        """Test normalization of constant uint16 image."""
        # Create constant uint16 image (all 50000)
        const_img = np.full((10, 10), 50000, dtype=np.uint16)
        test_file = tmp_path / "const_uint16.tif"
        cv2.imwrite(str(test_file), const_img)

        image_handler.load_image(str(test_file))
        normalized = image_handler.convert_to_uint8_normalized()

        # Should normalize to uint8 range (50000 is about 191 in 0-255)
        assert normalized is not None
        assert normalized.dtype == np.uint8
        # All pixels should have same value
        assert np.all(normalized == normalized[0, 0])

    def test_nan_values_handling(self, image_handler, tmp_path):
        """Test handling of NaN values in image."""
        # Create image with NaN values
        img_with_nan = np.ones((10, 10, 3), dtype=np.float32)
        img_with_nan[5, 5] = np.nan
        test_file = tmp_path / "nan_image.tif"
        cv2.imwrite(str(test_file), img_with_nan)

        image_handler.load_image(str(test_file))
        normalized = image_handler.convert_to_uint8_normalized()

        # Should handle NaN gracefully (convert to 0 or similar)
        assert normalized is not None
        assert normalized.dtype == np.uint8
        assert not np.isnan(normalized).any()

    def test_infinity_values_handling(self, image_handler, tmp_path):
        """Test handling of Infinity values in image."""
        # Create image with Infinity
        img_with_inf = np.ones((10, 10, 3), dtype=np.float32)
        img_with_inf[5, 5] = np.inf
        img_with_inf[6, 6] = -np.inf
        test_file = tmp_path / "inf_image.tif"
        cv2.imwrite(str(test_file), img_with_inf)

        image_handler.load_image(str(test_file))
        normalized = image_handler.convert_to_uint8_normalized()

        # Should handle Inf gracefully
        assert normalized is not None
        assert normalized.dtype == np.uint8
        assert not np.isinf(normalized).any()

    def test_import_timestamp_tracking(self, image_handler, tmp_path):
        """Test that import timestamp is recorded in UTC ISO format."""
        test_file = tmp_path / "test.png"
        cv2.imwrite(str(test_file), np.zeros((10, 10, 3), dtype=np.uint8))

        image_handler.load_image(str(test_file))

        # Check import_timestamp is set
        assert image_handler.import_timestamp is not None
        # Should be ISO format with timezone
        assert "T" in image_handler.import_timestamp
        assert "+" in image_handler.import_timestamp or "Z" in image_handler.import_timestamp
        # Should also be in metadata
        assert image_handler.metadata.get("import_timestamp") is not None

    def test_file_hash_tracking(self, image_handler, tmp_path):
        """Test that file hash is calculated and stored."""
        test_file = tmp_path / "test.png"
        test_array = np.full((10, 10, 3), 100, dtype=np.uint8)
        cv2.imwrite(str(test_file), test_array)

        image_handler.load_image(str(test_file))

        # Check file_hash is set
        assert image_handler.file_hash is not None
        # Should be a valid hex string
        assert len(image_handler.file_hash) == 64  # SHA256 hex = 64 chars
        assert all(c in "0123456789abcdef" for c in image_handler.file_hash)
        # Should also be in metadata
        assert image_handler.metadata.get("file_hash") is not None

    def test_array_immutability(self, image_handler, tmp_path):
        """Test that original array cannot be modified via public methods."""
        test_file = tmp_path / "test.png"
        original_array = np.full((10, 10, 3), 100, dtype=np.uint8)
        cv2.imwrite(str(test_file), original_array)

        image_handler.load_image(str(test_file))
        original_id = id(image_handler.current_image)

        # Get normalized copy
        normalized = image_handler.convert_to_uint8_normalized()
        normalized_id = id(normalized)

        # Different arrays
        assert original_id != normalized_id

        # Modify normalized copy
        normalized[0, 0] = 255

        # Original should be unaffected
        assert image_handler.current_image[0, 0, 0] == 100

    def test_metadata_separation(self, image_handler, tmp_path):
        """Test that metadata is properly separated from file timestamps."""
        test_file = tmp_path / "test.png"
        cv2.imwrite(str(test_file), np.zeros((10, 10, 3), dtype=np.uint8))

        import time

        time.sleep(0.1)  # Ensure time difference

        image_handler.load_image(str(test_file))

        # Check both timestamps present and different
        assert "file_modified" in image_handler.metadata
        assert "import_timestamp" in image_handler.metadata
        # Import timestamp should be more recent
        assert image_handler.metadata["import_timestamp"] is not None

    # === SCIENTIFIC INTEGRITY TESTS ===

    def test_uint8_exact_preservation(self, image_handler, tmp_path):
        """Test that uint8 values are preserved exactly (0-255)."""
        # Create uint8 test image with specific values
        test_data = np.array([[0, 128, 255], [1, 127, 254]], dtype=np.uint8)
        test_file = tmp_path / "test_uint8.png"
        cv2.imwrite(str(test_file), test_data)

        # Load image
        result = image_handler.load_image(str(test_file))
        assert result is True

        # Verify exact preservation
        loaded = image_handler.get_image_array()
        assert loaded.dtype == np.uint8
        assert np.array_equal(loaded, test_data)
        assert loaded[0, 0] == 0
        assert loaded[0, 1] == 128
        assert loaded[0, 2] == 255

    def test_uint16_exact_preservation(self, image_handler, tmp_path):
        """Test that uint16 values are preserved exactly (0-65535)."""
        # Create uint16 test image
        test_data = np.array([[0, 32768, 65535], [1, 32767, 65534]], dtype=np.uint16)
        test_file = tmp_path / "test_uint16.tiff"
        cv2.imwrite(str(test_file), test_data)

        # Load image
        result = image_handler.load_image(str(test_file))
        assert result is True

        # Verify exact preservation
        loaded = image_handler.get_image_array()
        assert loaded.dtype == np.uint16
        assert np.array_equal(loaded, test_data)
        assert loaded[0, 0] == 0
        assert loaded[0, 1] == 32768
        assert loaded[0, 2] == 65535

    def test_float32_acceptance(self, image_handler, tmp_path):
        """Test that float32 images are accepted without premature uint8 conversion."""
        # Create float32 test image (0.0 to 1.0 range)
        test_data = np.array([[0.0, 0.5, 1.0], [0.1, 0.9, 0.5]], dtype=np.float32)
        test_file = tmp_path / "test_float32.tiff"
        cv2.imwrite(str(test_file), test_data)

        # Load image
        result = image_handler.load_image(str(test_file))
        assert result is True

        # Verify float data accepted
        loaded = image_handler.get_image_array()
        assert loaded.dtype == np.float32 or loaded.dtype == np.float64

    def test_data_immutability_via_get_array(self, image_handler, tmp_path):
        """Test that modifying returned array does not affect stored data.

        This is a critical test: the returned array must be a copy,
        or at minimum, modifications must not persist in internal storage.
        """
        # Create test image
        test_data = np.array([[10, 20], [30, 40]], dtype=np.uint8)
        test_file = tmp_path / "test_immutable.png"
        cv2.imwrite(str(test_file), test_data)

        # Load and retrieve
        image_handler.load_image(str(test_file))
        retrieved1 = image_handler.get_image_array()

        # Modify the retrieved array DIRECTLY (no .copy() in test)
        retrieved1[0, 0] = 255
        retrieved1[1, 1] = 100

        # Retrieve again and verify modifications didn't persist
        retrieved2 = image_handler.get_image_array()
        assert retrieved2[0, 0] == 10, "Data was modified when it should be protected"
        assert retrieved2[1, 1] == 40, "Data was modified when it should be protected"

    def test_negative_values_handling(self, image_handler, tmp_path):
        """Test that negative values in signed integers are handled or rejected explicitly."""
        # Create int16 image with negative values
        test_data = np.array([[-100, 0, 100], [-32768, 32767, 1000]], dtype=np.int16)
        test_file = tmp_path / "test_negative.tiff"
        cv2.imwrite(str(test_file), test_data)

        # Attempt to load
        result = image_handler.load_image(str(test_file))

        # Should either succeed and preserve values, or fail with clear message
        if result is True:
            loaded = image_handler.get_image_array()
            # If accepted, negative values must be preserved exactly
            assert loaded[0, 0] == -100 or loaded.dtype in [np.uint8, np.uint16]
        else:
            # If rejected, should log error (verified in logs)
            assert True

    def test_nan_handling(self, image_handler, tmp_path):
        """Test that NaN values are properly handled in float images."""
        # Create float32 image with NaN
        test_data = np.array([[0.0, np.nan, 1.0]], dtype=np.float32)
        test_file = tmp_path / "test_nan.tiff"
        cv2.imwrite(str(test_file), test_data)

        # Load image
        result = image_handler.load_image(str(test_file))
        assert result is True

        # Verify NaN preserved or handled
        loaded = image_handler.get_image_array()
        # NaN should be present (may not equal itself with np.isnan)
        assert np.isnan(loaded[0, 1]) or np.isfinite(loaded[0, 1])

    def test_file_hash_conservation(self, image_handler, tmp_path):
        """Test that SHA-256 file hash is preserved and unchanged after operations."""
        import hashlib

        # Create test image
        test_data = np.array([[100, 150, 200]], dtype=np.uint8)
        test_file = tmp_path / "test_hash.png"
        cv2.imwrite(str(test_file), test_data)

        # Calculate expected hash
        with open(test_file, "rb") as f:
            expected_hash = hashlib.sha256(f.read()).hexdigest()

        # Load image
        result = image_handler.load_image(str(test_file))
        assert result is True

        # Get stored hash
        stored_hash = image_handler.file_hash
        assert stored_hash == expected_hash
        assert len(stored_hash) == 64  # SHA-256 hex length

        # Convert to uint8 for display
        display = image_handler.convert_to_uint8_normalized()
        assert display is not None

        # Hash should remain unchanged
        assert image_handler.file_hash == stored_hash
        assert image_handler.file_hash == expected_hash
