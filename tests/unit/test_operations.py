"""Unit tests for concrete scientific brightness and contrast operations."""

import json
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from papyruslab.core.operations import (
    BrightnessOperation,
    CLAHEOperation,
    ContrastOperation,
    GammaOperation,
    InvertOperation,
)
from papyruslab.core.processing import (
    InvalidImageError,
    InvalidOperationError,
    OperationExecutionError,
    ProcessingPipeline,
)


@pytest.mark.parametrize(
    "dtype",
    [np.uint8, np.uint16, np.float32, np.float64],
)
def test_brightness_zero_is_exactly_neutral(dtype):
    image = np.array([[0, 1, 127, 255]], dtype=dtype)

    result = BrightnessOperation(0).apply(image)

    assert result.dtype == image.dtype
    assert np.array_equal(result, image)
    assert not np.shares_memory(result, image)


def test_brightness_uses_native_units_without_normalization():
    image = np.array([[-2.0, 0.5, 2.0]], dtype=np.float32)

    result = BrightnessOperation(1.5).apply(image)

    np.testing.assert_array_equal(result, np.array([[-0.5, 2.0, 3.5]], dtype=np.float32))


def test_brightness_saturates_uint8_and_rounds_half_to_even():
    image = np.array([[0, 1, 254, 255]], dtype=np.uint8)

    result = BrightnessOperation(0.5).apply(image)

    np.testing.assert_array_equal(result, np.array([[0, 2, 254, 255]], dtype=np.uint8))


def test_brightness_saturates_uint16_limits():
    image = np.array([[0, 65535]], dtype=np.uint16)

    positive = BrightnessOperation(1000).apply(image)
    negative = BrightnessOperation(-1000).apply(image)

    np.testing.assert_array_equal(positive, np.array([[1000, 65535]], dtype=np.uint16))
    np.testing.assert_array_equal(negative, np.array([[0, 64535]], dtype=np.uint16))


def test_contrast_factor_one_is_exactly_neutral():
    image = np.array([[-2.0, 0.5, 2.0]], dtype=np.float64)

    result = ContrastOperation(1, pivot=100).apply(image)

    assert np.array_equal(result, image)
    assert result.dtype == np.float64


def test_contrast_factor_zero_maps_to_explicit_pivot():
    image = np.array([[0, 100, 255]], dtype=np.uint8)

    result = ContrastOperation(0, pivot=100).apply(image)

    np.testing.assert_array_equal(result, np.full_like(image, 100))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32, np.float64])
def test_contrast_factor_one_is_neutral_for_all_supported_dtypes(dtype):
    image = np.array([[0, 1, 127, 255]], dtype=dtype)

    result = ContrastOperation(1, pivot=100).apply(image)

    assert result.dtype == image.dtype
    np.testing.assert_array_equal(result, image)


def test_contrast_uses_explicit_pivot_without_normalization():
    image = np.array([[-2.0, 2.0]], dtype=np.float32)

    result = ContrastOperation(0.5, pivot=10).apply(image)

    np.testing.assert_array_equal(result, np.array([[4.0, 6.0]], dtype=np.float32))


def test_contrast_half_factor_avoids_extreme_subtraction_overflow():
    image = np.array([[1e308]], dtype=np.float64)

    result = ContrastOperation(0.5, pivot=-1e308).apply(image)

    np.testing.assert_array_equal(result, np.array([[0.0]], dtype=np.float64))


def test_contrast_zero_preserves_non_finite_values_and_sets_finite_pivot():
    image = np.array([[1e308, np.nan, np.inf, -np.inf]], dtype=np.float64)

    result = ContrastOperation(0, pivot=-1e308).apply(image)

    assert result[0, 0] == -1e308
    assert np.isnan(result[0, 1])
    assert np.isposinf(result[0, 2])
    assert np.isneginf(result[0, 3])


def test_contrast_zero_rejects_unrepresentable_float32_pivot():
    image = np.array([[1.0]], dtype=np.float32)

    with pytest.raises(OperationExecutionError):
        ContrastOperation(0, pivot=-1e308).apply(image)


def test_contrast_saturates_uint8():
    image = np.array([[0, 128, 200]], dtype=np.uint8)

    result = ContrastOperation(2, pivot=128).apply(image)

    np.testing.assert_array_equal(result, np.array([[0, 128, 255]], dtype=np.uint8))


def test_contrast_saturates_uint16_limits():
    image = np.array([[0, 32768, 65535]], dtype=np.uint16)

    result = ContrastOperation(2, pivot=32768).apply(image)

    np.testing.assert_array_equal(result, np.array([[0, 32768, 65535]], dtype=np.uint16))


def test_rgba_alpha_channel_is_preserved_exactly():
    image = np.array(
        [
            [[10, 20, 30, 0], [100, 110, 120, 127]],
            [[200, 210, 220, 254], [250, 251, 252, 255]],
        ],
        dtype=np.uint8,
    )

    bright = BrightnessOperation(20).apply(image)
    contrast = ContrastOperation(2, pivot=128).apply(image)

    np.testing.assert_array_equal(bright[..., 3], image[..., 3])
    np.testing.assert_array_equal(contrast[..., 3], image[..., 3])
    assert bright.shape == image.shape
    assert contrast.shape == image.shape


@pytest.mark.parametrize("dtype", [np.uint16, np.float32, np.float64])
def test_rgba_alpha_is_preserved_for_additional_dtypes(dtype):
    image = np.zeros((1, 1, 4), dtype=dtype)
    image[..., :3] = 10
    image[..., 3] = 0.25 if np.issubdtype(image.dtype, np.floating) else 42

    bright = BrightnessOperation(5).apply(image)
    contrast = ContrastOperation(2, pivot=10).apply(image)

    np.testing.assert_array_equal(bright[..., 3], image[..., 3])
    np.testing.assert_array_equal(contrast[..., 3], image[..., 3])


def test_rgb_channels_are_processed_without_dimension_change():
    image = np.arange(24, dtype=np.uint16).reshape(2, 4, 3)

    result = BrightnessOperation(10).apply(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint16
    np.testing.assert_array_equal(result, image + 10)


@pytest.mark.parametrize("operation", [BrightnessOperation(1), ContrastOperation(2, pivot=10)])
def test_constant_images_follow_the_formula(operation):
    image = np.full((2, 2), 50, dtype=np.uint16)

    result = operation.apply(image)

    if isinstance(operation, BrightnessOperation):
        expected = np.full((2, 2), 51, dtype=np.uint16)
    else:
        expected = np.full((2, 2), 90, dtype=np.uint16)
    np.testing.assert_array_equal(result, expected)


def test_non_finite_values_are_preserved_when_pipeline_allows_them():
    image = np.array([[np.nan, np.inf, -np.inf, 2.0]], dtype=np.float32)
    pipeline = ProcessingPipeline(image, non_finite_policy="preserve")

    result = pipeline.apply(BrightnessOperation(1))

    assert np.isnan(result[0, 0])
    assert np.isposinf(result[0, 1])
    assert np.isneginf(result[0, 2])
    assert result[0, 3] == 3.0


def test_float_overflow_is_rejected_instead_of_introducing_infinity():
    image = np.array([[np.finfo(np.float32).max]], dtype=np.float32)

    with pytest.raises(OperationExecutionError):
        BrightnessOperation(float(np.finfo(np.float32).max)).apply(image)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: BrightnessOperation(10**1000),
        lambda: BrightnessOperation(-(10**1000)),
        lambda: ContrastOperation(10**1000, pivot=0),
        lambda: ContrastOperation(2, pivot=10**1000),
    ],
)
def test_excessively_large_integer_parameters_are_rejected(factory):
    with pytest.raises(InvalidOperationError):
        factory()


@pytest.mark.parametrize(
    "factory",
    [
        lambda: BrightnessOperation(np.nan),
        lambda: BrightnessOperation(np.inf),
        lambda: BrightnessOperation(-np.inf),
        lambda: ContrastOperation(np.nan, pivot=0),
        lambda: ContrastOperation(np.inf, pivot=0),
        lambda: ContrastOperation(1, pivot=np.inf),
        lambda: ContrastOperation(-1, pivot=0),
        lambda: BrightnessOperation(True),
        lambda: ContrastOperation(1, pivot=False),
    ],
)
def test_invalid_operation_parameters_are_rejected(factory):
    with pytest.raises(InvalidOperationError):
        factory()


@pytest.mark.parametrize(
    "image",
    [
        np.ones((2, 2), dtype=np.int16),
        np.ones((2, 2), dtype=np.float16),
        np.ones((2, 2, 2), dtype=np.uint8),
        np.ones((2, 2, 5), dtype=np.uint8),
        np.ones((2, 2, 3, 1), dtype=np.uint8),
    ],
)
def test_unsupported_dtypes_and_shapes_are_rejected(image):
    with pytest.raises(InvalidImageError):
        BrightnessOperation(1).validate_input(image)


def test_operations_are_reproducible_and_history_is_scientific():
    image = np.array([[50, 100]], dtype=np.uint16)
    first = ProcessingPipeline(image)
    second = ProcessingPipeline(image)
    operations = [BrightnessOperation(10), ContrastOperation(2, pivot=100)]

    first_result = first.apply_many(operations)
    second_result = second.apply_many([BrightnessOperation(10), ContrastOperation(2, pivot=100)])

    np.testing.assert_array_equal(first_result, np.array([[20, 120]], dtype=np.uint16))
    np.testing.assert_array_equal(first_result, second_result)
    assert first.history_as_dict() == [
        {
            "order": 1,
            "input_dtype": "uint16",
            "output_dtype": "uint16",
            "dtype_policy": "preserve",
            "name": "brightness",
            "parameters": {"delta": 10},
        },
        {
            "order": 2,
            "input_dtype": "uint16",
            "output_dtype": "uint16",
            "dtype_policy": "preserve",
            "name": "contrast",
            "parameters": {"factor": 2, "pivot": 100},
        },
    ]
    assert json.loads(first.history_as_json()) == first.history_as_dict()


def test_operation_order_is_not_commutative():
    image = np.array([[50]], dtype=np.uint8)

    brightness_then_contrast = ProcessingPipeline(image).apply_many(
        [BrightnessOperation(10), ContrastOperation(2, pivot=100)]
    )
    contrast_then_brightness = ProcessingPipeline(image).apply_many(
        [ContrastOperation(2, pivot=100), BrightnessOperation(10)]
    )

    np.testing.assert_array_equal(brightness_then_contrast, [[20]])
    np.testing.assert_array_equal(contrast_then_brightness, [[10]])


def test_apply_many_is_atomic_when_a_concrete_operation_fails():
    image = np.array([[1.0]], dtype=np.float32)
    pipeline = ProcessingPipeline(image)

    with pytest.raises(OperationExecutionError):
        pipeline.apply_many(
            [
                BrightnessOperation(1),
                ContrastOperation(float(np.finfo(np.float32).max), pivot=0),
            ]
        )

    np.testing.assert_array_equal(pipeline.current, image)
    assert pipeline.history == ()


def test_reset_restores_original_after_concrete_operations():
    image = np.array([[10, 20]], dtype=np.uint16)
    pipeline = ProcessingPipeline(image)
    pipeline.apply_many([BrightnessOperation(5), ContrastOperation(2, pivot=20)])

    reset = pipeline.reset()

    np.testing.assert_array_equal(reset, image)
    np.testing.assert_array_equal(pipeline.current, image)
    assert pipeline.history == ()


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_clahe_matches_opencv_and_preserves_dtype_and_shape(dtype):
    image = np.arange(77, dtype=dtype).reshape(7, 11)
    operation = CLAHEOperation(clip_limit=2.0, tile_grid_size=(3, 4))

    result = operation.apply(image)
    expected = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(3, 4)).apply(image)

    assert result.dtype == image.dtype
    assert result.shape == image.shape
    np.testing.assert_array_equal(result, expected)


def test_clahe_preserves_original_and_handles_non_contiguous_input():
    base = np.arange(96, dtype=np.uint16).reshape(8, 12)
    image = base[:, ::2]
    before = image.copy()

    result = CLAHEOperation().apply(image)

    np.testing.assert_array_equal(image, before)
    assert not np.shares_memory(result, image)
    assert result.flags.c_contiguous


@pytest.mark.parametrize(
    "image",
    [
        np.full((4, 5), 42, dtype=np.uint8),
        np.full((4, 5), 42000, dtype=np.uint16),
        np.array([[0, 255], [1, 254]], dtype=np.uint8),
        np.array([[0, 65535], [1, 65534]], dtype=np.uint16),
        np.arange(1, dtype=np.uint8).reshape(1, 1),
    ],
)
def test_clahe_handles_constant_extreme_and_small_images(image):
    result = CLAHEOperation().apply(image)

    assert result.dtype == image.dtype
    assert result.shape == image.shape
    assert np.isfinite(result).all()


@pytest.mark.parametrize(
    "factory",
    [
        lambda: CLAHEOperation(0),
        lambda: CLAHEOperation(-1),
        lambda: CLAHEOperation(np.nan),
        lambda: CLAHEOperation(np.inf),
        lambda: CLAHEOperation(True),
        lambda: CLAHEOperation(clip_limit=False),
        lambda: CLAHEOperation(tile_grid_size=(0, 8)),
        lambda: CLAHEOperation(tile_grid_size=(8, 0)),
        lambda: CLAHEOperation(tile_grid_size=(8,)),
        lambda: CLAHEOperation(tile_grid_size=(8.0, 8)),
        lambda: CLAHEOperation(tile_grid_size=(4097, 1)),
    ],
)
def test_clahe_rejects_invalid_parameters(factory):
    with pytest.raises(InvalidOperationError):
        factory()


@pytest.mark.parametrize(
    "image",
    [
        np.ones((2, 2), dtype=np.float32),
        np.ones((2, 2), dtype=np.float64),
        np.ones((2, 2, 3), dtype=np.uint8),
        np.ones((2, 2, 4), dtype=np.uint16),
    ],
)
def test_clahe_rejects_float_and_color_images(image):
    with pytest.raises(InvalidImageError):
        CLAHEOperation().validate_input(image)


def test_clahe_is_reproducible_and_recorded_in_history():
    image = np.arange(64, dtype=np.uint8).reshape(8, 8)
    first = ProcessingPipeline(image)
    second = ProcessingPipeline(image)

    first_result = first.apply(CLAHEOperation(clip_limit=3, tile_grid_size=(2, 3)))
    second_result = second.apply(CLAHEOperation(clip_limit=3, tile_grid_size=(2, 3)))

    np.testing.assert_array_equal(first_result, second_result)
    assert first.history_as_dict() == [
        {
            "order": 1,
            "input_dtype": "uint8",
            "output_dtype": "uint8",
            "dtype_policy": "preserve",
            "name": "clahe",
            "parameters": {"clip_limit": 3.0, "tile_grid_size": [2, 3]},
        }
    ]
    assert json.loads(first.history_as_json()) == first.history_as_dict()


def test_clahe_low_contrast_image_matches_opencv():
    image = np.array(
        [[1000, 1001, 1002, 1003], [1001, 1002, 1003, 1004]],
        dtype=np.uint16,
    )

    result = CLAHEOperation(clip_limit=2, tile_grid_size=(2, 2)).apply(image)
    expected = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(2, 2)).apply(image)

    np.testing.assert_array_equal(result, expected)


def test_clahe_rejects_dangerous_uint16_lut_before_opencv_allocation():
    operation = CLAHEOperation(tile_grid_size=(64, 64))
    image = np.zeros((64, 64), dtype=np.uint16)

    with patch("papyruslab.core.operations.cv2.createCLAHE") as create_clahe:
        with pytest.raises(InvalidOperationError, match="128 MiB"):
            operation.apply(image)

    create_clahe.assert_not_called()


def test_clahe_memory_budget_depends_on_dtype():
    image = np.zeros((64, 64), dtype=np.uint8)
    operation = CLAHEOperation(tile_grid_size=(64, 64))

    with patch(
        "papyruslab.core.operations.cv2.createCLAHE",
        wraps=cv2.createCLAHE,
    ) as create_clahe:
        result = operation.apply(image)

    assert result.dtype == np.uint8
    create_clahe.assert_called_once()


def test_clahe_rejects_excessive_padding_before_opencv_allocation():
    operation = CLAHEOperation(tile_grid_size=(4096, 1))
    image = np.zeros((1, 1), dtype=np.uint8)

    with patch("papyruslab.core.operations.cv2.createCLAHE") as create_clahe:
        with pytest.raises(InvalidOperationError, match="padding"):
            operation.apply(image)

    create_clahe.assert_not_called()


@pytest.mark.parametrize(
    "clip_limit",
    [10**1000, 2_147_483_648, 1e308],
)
def test_clahe_rejects_excessive_clip_limits(clip_limit):
    with pytest.raises(InvalidOperationError):
        CLAHEOperation(clip_limit=clip_limit)


def test_clahe_integrates_with_existing_operations_and_reset():
    image = np.arange(64, dtype=np.uint8).reshape(8, 8)
    pipeline = ProcessingPipeline(image)

    result = pipeline.apply_many([BrightnessOperation(1), CLAHEOperation()])

    assert result.dtype == image.dtype
    assert len(pipeline.history) == 2
    reset = pipeline.reset()
    np.testing.assert_array_equal(reset, image)
    assert pipeline.history == ()


def test_clahe_batch_failure_is_atomic():
    image = np.zeros((64, 64), dtype=np.uint16)
    pipeline = ProcessingPipeline(image)
    before = pipeline.current

    with pytest.raises(InvalidOperationError):
        pipeline.apply_many(
            [
                BrightnessOperation(1),
                CLAHEOperation(tile_grid_size=(64, 64)),
            ]
        )

    np.testing.assert_array_equal(pipeline.current, before)
    assert pipeline.history == ()


def test_original_data_is_not_modified():
    image = np.array([[0, 100, 255]], dtype=np.uint8)
    before = image.copy()
    pipeline = ProcessingPipeline(image)

    result = pipeline.apply(ContrastOperation(2, pivot=128))
    result[0, 0] = 123

    np.testing.assert_array_equal(image, before)
    np.testing.assert_array_equal(pipeline.original, before)
    np.testing.assert_array_equal(pipeline.current, [[0, 72, 255]])


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32, np.float64])
def test_gamma_one_is_neutral_for_all_supported_dtypes(dtype):
    image = np.array([[0, 1, 127, 255]], dtype=dtype)
    if np.issubdtype(image.dtype, np.floating):
        operation = GammaOperation(1, lower=0, upper=255)
    else:
        operation = GammaOperation(1)

    result = operation.apply(image)

    assert result.dtype == image.dtype
    np.testing.assert_array_equal(result, image)


def test_gamma_less_than_one_uses_direct_gamma_convention():
    image = np.array([[0.0, 0.25, 1.0]], dtype=np.float64)

    result = GammaOperation(0.5, lower=0, upper=1).apply(image)

    np.testing.assert_allclose(result, np.array([[0.0, 0.5, 1.0]]))


def test_gamma_greater_than_one_darkens_intermediate_values():
    image = np.array([[0.0, 0.5, 1.0]], dtype=np.float64)

    result = GammaOperation(2, lower=0, upper=1).apply(image)

    np.testing.assert_allclose(result, np.array([[0.0, 0.25, 1.0]]))


def test_gamma_uint8_default_domain_has_independent_expected_values():
    image = np.array([[0, 64, 255]], dtype=np.uint8)

    result = GammaOperation(2).apply(image)

    np.testing.assert_array_equal(result, np.array([[0, 16, 255]], dtype=np.uint8))


def test_gamma_uint16_preserves_depth_and_rounds_results():
    image = np.array([[0, 16384, 65535]], dtype=np.uint16)

    result = GammaOperation(0.5).apply(image)

    expected = np.array([[0, 32768, 65535]], dtype=np.uint16)
    np.testing.assert_array_equal(result, expected)


def test_gamma_preserves_bounds_and_is_monotone():
    image = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64).reshape(1, -1)

    result = GammaOperation(2, lower=0, upper=1).apply(image)

    assert result[0, 0] == 0
    assert result[0, -1] == 1
    assert np.all(np.diff(result[0]) >= 0)


def test_gamma_preserves_asymmetric_domain_endpoints_exactly():
    image = np.array([[-1e16, 1.0]], dtype=np.float64)

    result = GammaOperation(2, lower=-1e16, upper=1.0).apply(image)

    np.testing.assert_array_equal(result, image)


def test_gamma_preserves_both_endpoints_on_asymmetric_rgb_domain():
    image = np.array(
        [[[-1e16, 0.0, 1.0], [1.0, -1e16, 0.0]]],
        dtype=np.float64,
    )

    result = GammaOperation(0.5, lower=-1e16, upper=1.0).apply(image)

    np.testing.assert_array_equal(result[0, 0, 0], -1e16)
    np.testing.assert_array_equal(result[0, 0, 2], 1.0)
    np.testing.assert_array_equal(result[0, 1, 0], 1.0)
    np.testing.assert_array_equal(result[0, 1, 1], -1e16)


def test_gamma_accepts_representable_extreme_float_domain():
    image = np.array([[-1e300, 1e300]], dtype=np.float64)

    result = GammaOperation(2, lower=-1e300, upper=1e300).apply(image)

    np.testing.assert_array_equal(result, image)


def test_gamma_rejects_float_domain_with_unrepresentable_width():
    with pytest.raises(InvalidOperationError):
        GammaOperation(2, lower=-1e308, upper=1e308).apply(np.array([[0.0]], dtype=np.float64))


def test_gamma_with_small_positive_gamma_remains_finite_and_monotone():
    image = np.array([[0.0, 1e-300, 0.5, 1.0]], dtype=np.float64)

    result = GammaOperation(float(np.nextafter(0.0, 1.0)), lower=0, upper=1).apply(image)

    assert np.isfinite(result).all()
    assert result[0, 0] == 0.0
    assert result[0, -1] == 1.0
    assert np.all(np.diff(result[0]) >= 0)


def test_gamma_constant_rgb_image_preserves_shape_and_channels():
    image = np.full((2, 3, 3), 64, dtype=np.uint8)

    result = GammaOperation(2).apply(image)

    assert result.shape == image.shape
    np.testing.assert_array_equal(result, np.full_like(image, 16))


def test_gamma_requires_explicit_domain_for_float_images():
    with pytest.raises(InvalidOperationError):
        GammaOperation(2).apply(np.array([[0.0, 1.0]], dtype=np.float32))


def test_gamma_supports_explicit_negative_float_domain():
    image = np.array([[-2.0, -1.0, 0.0]], dtype=np.float64)

    result = GammaOperation(2, lower=-2, upper=0).apply(image)

    np.testing.assert_allclose(result, np.array([[-2.0, -1.5, 0.0]]))


def test_gamma_rejects_finite_pixels_outside_domain():
    image = np.array([[-0.1, 0.5, 1.0]], dtype=np.float64)

    with pytest.raises(InvalidImageError):
        GammaOperation(2, lower=0, upper=1).apply(image)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: GammaOperation(0),
        lambda: GammaOperation(-1),
        lambda: GammaOperation(np.nan),
        lambda: GammaOperation(np.inf),
        lambda: GammaOperation(10**1000),
        lambda: GammaOperation(2, lower=0),
        lambda: GammaOperation(2, lower=1, upper=1),
        lambda: GammaOperation(2, lower=np.nan, upper=1),
        lambda: GammaOperation(2, lower=0, upper=np.inf),
        lambda: GammaOperation(2, lower=1e308, upper=-1e308),
        lambda: GammaOperation(True),
    ],
)
def test_gamma_rejects_invalid_parameters(factory):
    with pytest.raises(InvalidOperationError):
        factory()


def test_gamma_rejects_float32_domain_outside_dtype_range():
    with pytest.raises(InvalidOperationError):
        GammaOperation(2, lower=-1e308, upper=1e308).apply(np.array([[0.0]], dtype=np.float32))


def test_gamma_preserves_non_finite_values_when_allowed():
    image = np.array([[np.nan, np.inf, -np.inf, 0.25]], dtype=np.float64)
    pipeline = ProcessingPipeline(image, non_finite_policy="preserve")

    result = pipeline.apply(GammaOperation(2, lower=0, upper=1))

    assert np.isnan(result[0, 0])
    assert np.isposinf(result[0, 1])
    assert np.isneginf(result[0, 2])
    assert result[0, 3] == 0.0625


@pytest.mark.parametrize("dtype", [np.uint16, np.float32, np.float64])
def test_gamma_preserves_rgba_alpha(dtype):
    image = np.zeros((1, 2, 4), dtype=dtype)
    image[..., :3] = 64
    image[..., 3] = 42 if np.issubdtype(image.dtype, np.integer) else 0.25
    operation = GammaOperation(2) if dtype == np.uint16 else GammaOperation(2, lower=0, upper=255)

    result = operation.apply(image)

    np.testing.assert_array_equal(result[..., 3], image[..., 3])
    assert result.shape == image.shape


def test_gamma_is_reproducible_and_recorded_in_history():
    image = np.array([[0, 64, 255]], dtype=np.uint8)
    first = ProcessingPipeline(image)
    second = ProcessingPipeline(image)

    first_result = first.apply(GammaOperation(2))
    second_result = second.apply(GammaOperation(2))

    np.testing.assert_array_equal(first_result, second_result)
    assert first.history_as_dict() == [
        {
            "order": 1,
            "input_dtype": "uint8",
            "output_dtype": "uint8",
            "dtype_policy": "preserve",
            "name": "gamma",
            "parameters": {
                "domain_mode": "dtype_fixed",
                "gamma": 2,
                "lower": None,
                "upper": None,
            },
        }
    ]
    assert json.loads(first.history_as_json()) == first.history_as_dict()


def test_gamma_combines_with_brightness_and_contrast_in_order():
    image = np.array([[64]], dtype=np.uint8)
    pipeline = ProcessingPipeline(image)

    result = pipeline.apply_many(
        [
            BrightnessOperation(64),
            ContrastOperation(0.5, pivot=128),
            GammaOperation(2),
        ]
    )

    np.testing.assert_array_equal(result, [[64]])


def test_gamma_apply_many_is_atomic_on_domain_error():
    image = np.array([[100]], dtype=np.float32)
    pipeline = ProcessingPipeline(image)

    with pytest.raises(InvalidImageError):
        pipeline.apply_many(
            [
                BrightnessOperation(1),
                GammaOperation(2, lower=0, upper=1),
            ]
        )

    np.testing.assert_array_equal(pipeline.current, image)
    assert pipeline.history == ()


def test_gamma_reset_restores_original():
    image = np.array([[64, 128]], dtype=np.uint8)
    pipeline = ProcessingPipeline(image)
    pipeline.apply(GammaOperation(2))

    reset = pipeline.reset()

    np.testing.assert_array_equal(reset, image)
    np.testing.assert_array_equal(pipeline.current, image)
    assert pipeline.history == ()


def test_invert_uint8_uses_full_dtype_domain():
    image = np.array([[0, 1, 128, 255]], dtype=np.uint8)

    result = InvertOperation().apply(image)

    np.testing.assert_array_equal(result, np.array([[255, 254, 127, 0]], dtype=np.uint8))


def test_invert_uint16_uses_full_dtype_domain():
    image = np.array([[0, 1, 32768, 65535]], dtype=np.uint16)

    result = InvertOperation().apply(image)

    np.testing.assert_array_equal(
        result,
        np.array([[65535, 65534, 32767, 0]], dtype=np.uint16),
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_invert_float_requires_explicit_domain_and_preserves_dtype(dtype):
    image = np.array([[0.0, 0.25, 1.0]], dtype=dtype)

    with pytest.raises(InvalidOperationError):
        InvertOperation().apply(image)

    result = InvertOperation(lower=0, upper=1).apply(image)

    assert result.dtype == image.dtype
    np.testing.assert_allclose(result, np.array([[1.0, 0.75, 0.0]], dtype=dtype))


def test_invert_exchanges_negative_asymmetric_domain_bounds():
    image = np.array([[-10.0, -2.0, 5.0]], dtype=np.float64)

    result = InvertOperation(lower=-10, upper=5).apply(image)

    np.testing.assert_array_equal(result, np.array([[5.0, -3.0, -10.0]]))


def test_invert_handles_extreme_opposite_float64_bounds_without_overflow():
    image = np.array([[-1e308, 0.0, 1e308]], dtype=np.float64)

    result = InvertOperation(lower=-1e308, upper=1e308).apply(image)

    np.testing.assert_array_equal(result, np.array([[1e308, 0.0, -1e308]]))
    assert np.isfinite(result).all()


def test_invert_preserves_extreme_same_sign_float64_bounds():
    lower = float(1e300)
    upper = float(np.nextafter(1e300, np.inf))
    image = np.array([[lower, upper]], dtype=np.float64)

    result = InvertOperation(lower=lower, upper=upper).apply(image)

    np.testing.assert_array_equal(result, np.array([[upper, lower]]))


def test_invert_preserves_bounds_on_strongly_asymmetric_domain():
    lower = -1e-300
    upper = 1e300
    image = np.array([[lower, 0.0, upper]], dtype=np.float64)

    result = InvertOperation(lower=lower, upper=upper).apply(image)

    np.testing.assert_array_equal(result, np.array([[upper, upper + lower, lower]]))


def test_invert_exchanges_explicit_domain_bounds_exactly():
    image = np.array([[3.0, 5.0, 7.0]], dtype=np.float64)

    result = InvertOperation(lower=3, upper=7).apply(image)

    np.testing.assert_array_equal(result, np.array([[7.0, 5.0, 3.0]]))


def test_double_invert_restores_all_uint16_intensities():
    image = np.arange(65536, dtype=np.uint16).reshape(256, 256)

    result = InvertOperation().apply(InvertOperation().apply(image))

    np.testing.assert_array_equal(result, image)


def test_double_invert_restores_explicit_integer_domain():
    image = np.arange(100, 201, dtype=np.uint16).reshape(1, -1)
    operation = InvertOperation(lower=100, upper=200)

    result = operation.apply(operation.apply(image))

    np.testing.assert_array_equal(result, image)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: InvertOperation(lower=0),
        lambda: InvertOperation(lower=1, upper=1),
        lambda: InvertOperation(lower=1, upper=0),
        lambda: InvertOperation(lower=np.nan, upper=1),
        lambda: InvertOperation(lower=True, upper=1),
    ],
)
def test_invert_rejects_invalid_domains(factory):
    with pytest.raises(InvalidOperationError):
        factory()


def test_invert_rejects_fractional_bounds_for_integer_images():
    image = np.array([[0, 128, 255]], dtype=np.uint8)

    with pytest.raises(InvalidOperationError):
        InvertOperation(lower=0.0, upper=255.0).apply(image)


def test_invert_rejects_domain_incompatible_with_dtype():
    with pytest.raises(InvalidOperationError):
        InvertOperation(lower=-1, upper=256).apply(np.array([[0]], dtype=np.uint8))


def test_invert_rejects_pixels_outside_domain():
    image = np.array([[-1.0, 0.5, 1.1]], dtype=np.float64)

    with pytest.raises(InvalidImageError):
        InvertOperation(lower=0, upper=1).apply(image)


def test_invert_preserves_constant_rgb_values_and_dimensions():
    image = np.full((2, 3, 3), 64, dtype=np.uint8)

    result = InvertOperation().apply(image)

    assert result.shape == image.shape
    np.testing.assert_array_equal(result, np.full_like(image, 191))


def test_invert_preserves_rgba_alpha_exactly():
    image = np.zeros((1, 2, 4), dtype=np.uint16)
    image[..., :3] = 100
    image[..., 3] = 54321

    result = InvertOperation().apply(image)

    np.testing.assert_array_equal(result[..., :3], np.full((1, 2, 3), 65435, dtype=np.uint16))
    np.testing.assert_array_equal(result[..., 3], image[..., 3])


def test_double_invert_restores_integer_and_float_images():
    integer_image = np.array([[0, 1, 127, 255]], dtype=np.uint8)
    float_image = np.array([[-10.0, -2.5, 5.0]], dtype=np.float64)

    integer_result = InvertOperation().apply(InvertOperation().apply(integer_image))
    float_result = InvertOperation(lower=-10, upper=5).apply(
        InvertOperation(lower=-10, upper=5).apply(float_image)
    )

    np.testing.assert_array_equal(integer_result, integer_image)
    np.testing.assert_allclose(float_result, float_image)


def test_invert_preserves_non_finite_values_when_pipeline_allows_them():
    image = np.array([[np.nan, np.inf, -np.inf, 0.25]], dtype=np.float64)
    pipeline = ProcessingPipeline(image, non_finite_policy="preserve")

    result = pipeline.apply(InvertOperation(lower=0, upper=1))

    assert np.isnan(result[0, 0])
    assert np.isposinf(result[0, 1])
    assert np.isneginf(result[0, 2])
    assert result[0, 3] == 0.75


def test_invert_does_not_modify_original_and_is_reproducible():
    image = np.array([[0, 64, 255]], dtype=np.uint8)
    before = image.copy()
    first = ProcessingPipeline(image)
    second = ProcessingPipeline(image)

    first_result = first.apply(InvertOperation())
    second_result = second.apply(InvertOperation())

    np.testing.assert_array_equal(first_result, second_result)
    np.testing.assert_array_equal(image, before)
    assert not np.shares_memory(first_result, image)


def test_invert_history_records_domain_mode_and_parameters():
    pipeline = ProcessingPipeline(np.array([[0.0, 1.0]], dtype=np.float64))

    pipeline.apply(InvertOperation(lower=-1, upper=2))

    assert pipeline.history_as_dict()[0]["name"] == "invert"
    assert pipeline.history_as_dict()[0]["parameters"] == {
        "lower": -1,
        "upper": 2,
        "domain_mode": "explicit",
    }
    assert json.loads(pipeline.history_as_json()) == pipeline.history_as_dict()


def test_invert_combines_with_existing_operations_in_order():
    image = np.array([[64]], dtype=np.uint8)
    pipeline = ProcessingPipeline(image)

    result = pipeline.apply_many([BrightnessOperation(64), InvertOperation()])

    np.testing.assert_array_equal(result, [[127]])


def test_invert_apply_many_is_atomic_on_domain_error():
    image = np.array([[0.5]], dtype=np.float64)
    pipeline = ProcessingPipeline(image)

    with pytest.raises(InvalidImageError):
        pipeline.apply_many(
            [
                BrightnessOperation(1),
                InvertOperation(lower=0, upper=1),
            ]
        )

    np.testing.assert_array_equal(pipeline.current, image)
    assert pipeline.history == ()


def test_invert_reset_restores_original():
    image = np.array([[0, 64, 255]], dtype=np.uint8)
    pipeline = ProcessingPipeline(image)
    pipeline.apply(InvertOperation())

    reset = pipeline.reset()

    np.testing.assert_array_equal(reset, image)
    np.testing.assert_array_equal(pipeline.current, image)
    assert pipeline.history == ()
