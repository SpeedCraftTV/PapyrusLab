"""Concrete scientific image operations for the processing pipeline.

The operations in this module support only ``uint8``, ``uint16``, ``float32``
and ``float64`` arrays with two dimensions or three channels (RGB/RGBA).
Integer results use round-half-to-even followed by explicit saturation.
Floating-point results retain their dtype and reject newly non-finite values
from finite inputs. Existing NaN and Inf values are copied unchanged. All
intermediate calculations use float64 deliberately; np.longdouble is avoided
because its precision is platform-dependent.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Final

import numpy as np

from papyruslab.core.processing import (
    InvalidImageError,
    InvalidOperationError,
    OperationExecutionError,
    OperationSpec,
    ProcessingOperation,
)

SUPPORTED_OPERATION_DTYPES: Final = (
    np.dtype(np.uint8),
    np.dtype(np.uint16),
    np.dtype(np.float32),
    np.dtype(np.float64),
)
SUPPORTED_CHANNELS: Final = (3, 4)


def _validate_real_parameter(name: str, value: object) -> None:
    """Validate a finite built-in integer or floating-point parameter."""
    if type(value) is int:
        try:
            converted = float(value)
        except (OverflowError, ValueError) as exc:
            raise InvalidOperationError(
                f"{name} must be representable exactly as a finite float64 value"
            ) from exc
        if not math.isfinite(converted) or int(converted) != value:
            raise InvalidOperationError(
                f"{name} must be representable exactly as a finite float64 value"
            )
        return
    if type(value) is not float:
        raise InvalidOperationError(f"{name} must be a built-in int or float")
    if not math.isfinite(value):
        raise InvalidOperationError(f"{name} must be finite")


def _validate_image_for_operation(image: np.ndarray) -> None:
    """Validate the concrete operation image contract."""
    if image.dtype not in SUPPORTED_OPERATION_DTYPES:
        supported = ", ".join(str(dtype) for dtype in SUPPORTED_OPERATION_DTYPES)
        raise InvalidImageError(f"Unsupported dtype {image.dtype}; expected one of {supported}")
    if image.ndim == 3 and image.shape[2] not in SUPPORTED_CHANNELS:
        raise InvalidImageError("3D images must have exactly 3 RGB or 4 RGBA channels")


def _transform_channels(
    image: np.ndarray,
    transform: Callable[[np.ndarray], np.ndarray],
    operation_name: str,
) -> np.ndarray:
    """Transform RGB channels while preserving RGBA alpha exactly."""
    result = np.array(image, copy=True, order="K")
    channels = result if result.ndim == 2 else result[..., :3]
    finite_mask = np.isfinite(channels) if np.issubdtype(channels.dtype, np.inexact) else None
    work_dtype = np.float64
    work = channels.astype(work_dtype, copy=False)

    with np.errstate(over="ignore", invalid="ignore"):
        transformed = transform(work)

    if finite_mask is None:
        finite_mask = np.ones(channels.shape, dtype=bool)
    finite_result = transformed[finite_mask]

    if np.isnan(finite_result).any():
        raise OperationExecutionError(f"{operation_name} produced NaN from finite input values")

    if np.issubdtype(channels.dtype, np.integer):
        integer_info = np.iinfo(channels.dtype)
        positive_overflow = np.isposinf(finite_result)
        negative_overflow = np.isneginf(finite_result)
        if positive_overflow.any():
            transformed[finite_mask] = np.where(
                positive_overflow,
                np.longdouble(integer_info.max),
                finite_result,
            )
        if negative_overflow.any():
            finite_result = transformed[finite_mask]
            transformed[finite_mask] = np.where(
                negative_overflow,
                np.longdouble(integer_info.min),
                finite_result,
            )
        rounded = np.rint(transformed)
        clipped = np.clip(rounded, integer_info.min, integer_info.max)
        channels[...] = clipped.astype(channels.dtype)
    else:
        float_info = np.finfo(channels.dtype)
        if np.isposinf(finite_result).any() or np.isneginf(finite_result).any():
            raise OperationExecutionError(
                f"{operation_name} overflowed finite {channels.dtype} values"
            )
        if (finite_result > float_info.max).any() or (finite_result < float_info.min).any():
            raise OperationExecutionError(
                f"{operation_name} exceeded the range of {channels.dtype}"
            )
        cast_result = transformed.astype(channels.dtype)
        if not np.isfinite(cast_result[finite_mask]).all():
            raise OperationExecutionError(
                f"{operation_name} produced non-finite {channels.dtype} values"
            )
        channels[finite_mask] = cast_result[finite_mask]

    return result


class BrightnessOperation(ProcessingOperation):
    """Add a native-intensity offset without image-based normalization.

    ``delta`` is expressed in the input image's native intensity units. A
    value of zero is neutral. Integer images use round-half-to-even and
    saturate to the dtype limits. Floating-point images use the same units
    without assuming a ``[0, 1]`` range; finite overflow is rejected.
    """

    def __init__(self, delta: int | float) -> None:
        _validate_real_parameter("delta", delta)
        self._spec = OperationSpec("brightness", {"delta": delta})

    @property
    def spec(self) -> OperationSpec:
        """Return the serializable brightness specification."""
        return self._spec

    def validate_input(self, image: np.ndarray) -> None:
        """Validate supported dimensions, channels and dtypes."""
        super().validate_input(image)
        _validate_image_for_operation(image)

    def apply(self, image: np.ndarray) -> np.ndarray:
        """Apply additive brightness in native image units."""
        self.validate_input(image)
        delta = self._spec.parameters["delta"]
        if delta == 0:
            return np.array(image, copy=True, order="K")
        return _transform_channels(
            image,
            lambda values: values + delta,
            "BrightnessOperation",
        )


class ContrastOperation(ProcessingOperation):
    """Scale intensities around an explicit pivot without normalization.

    The formula is ``pivot + factor * (input - pivot)``. ``factor`` must be
    finite and non-negative; one is neutral and zero maps finite processed
    channels to the pivot. For factors between zero and one, the operation
    uses a convex combination to avoid avoidable subtraction overflow.
    Integer results use round-half-to-even and saturation. Floating-point
    values keep their native scale and reject finite overflow.
    """

    def __init__(self, factor: int | float, pivot: int | float) -> None:
        _validate_real_parameter("factor", factor)
        _validate_real_parameter("pivot", pivot)
        if factor < 0:
            raise InvalidOperationError("factor must be non-negative")
        self._spec = OperationSpec("contrast", {"factor": factor, "pivot": pivot})

    @property
    def spec(self) -> OperationSpec:
        """Return the serializable contrast specification."""
        return self._spec

    def validate_input(self, image: np.ndarray) -> None:
        """Validate supported dimensions, channels and dtypes."""
        super().validate_input(image)
        _validate_image_for_operation(image)

    def apply(self, image: np.ndarray) -> np.ndarray:
        """Apply linear contrast around the configured pivot."""
        self.validate_input(image)
        factor = self._spec.parameters["factor"]
        pivot = self._spec.parameters["pivot"]
        if factor == 1:
            return np.array(image, copy=True, order="K")
        if factor == 0:
            return _transform_channels(
                image,
                lambda values: np.full_like(values, pivot),
                "ContrastOperation",
            )
        if 0 < factor < 1:
            return _transform_channels(
                image,
                lambda values: factor * values + (1 - factor) * pivot,
                "ContrastOperation",
            )
        return _transform_channels(
            image,
            lambda values: pivot + factor * (values - pivot),
            "ContrastOperation",
        )
