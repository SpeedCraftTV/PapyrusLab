"""Unit tests for concrete scientific brightness and contrast operations."""

import json

import numpy as np
import pytest

from papyruslab.core.operations import BrightnessOperation, ContrastOperation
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


def test_original_data_is_not_modified():
    image = np.array([[0, 100, 255]], dtype=np.uint8)
    before = image.copy()
    pipeline = ProcessingPipeline(image)

    result = pipeline.apply(ContrastOperation(2, pivot=128))
    result[0, 0] = 123

    np.testing.assert_array_equal(image, before)
    np.testing.assert_array_equal(pipeline.original, before)
    np.testing.assert_array_equal(pipeline.current, [[0, 72, 255]])
