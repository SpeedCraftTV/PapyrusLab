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

import cv2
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
CLAHE_MAX_TILE_DIMENSION: Final = 4096
CLAHE_MAX_LUT_BYTES: Final = 128 * 1024 * 1024
CLAHE_MAX_CLIP_LIMIT: Final = 2_147_483_647
CLAHE_PADDING_MULTIPLIER: Final = 16
CLAHE_MIN_PADDED_DIMENSION: Final = 256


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


class GammaOperation(ProcessingOperation):
    """Apply scientific gamma correction over an explicit intensity domain.

    The convention is ``normalized = (input - lower) / (upper - lower)``,
    ``corrected = normalized ** gamma``, then
    ``output = lower + corrected * (upper - lower)``. This implementation
    uses gamma directly, not ``1 / gamma``. Integer images use fixed domains
    based on their dtype by default; floating-point images require explicit
    finite bounds.
    """

    def __init__(
        self,
        gamma: int | float,
        *,
        lower: int | float | None = None,
        upper: int | float | None = None,
    ) -> None:
        _validate_real_parameter("gamma", gamma)
        if gamma <= 0:
            raise InvalidOperationError("gamma must be greater than zero")
        if (lower is None) != (upper is None):
            raise InvalidOperationError("lower and upper must be provided together")
        if lower is not None and upper is not None:
            _validate_real_parameter("lower", lower)
            _validate_real_parameter("upper", upper)
            self._validate_interval(lower, upper)
            domain_mode = "explicit"
        else:
            domain_mode = "dtype_fixed"
        self._spec = OperationSpec(
            "gamma",
            {
                "gamma": gamma,
                "lower": lower,
                "upper": upper,
                "domain_mode": domain_mode,
            },
        )

    @staticmethod
    def _validate_interval(lower: int | float, upper: int | float) -> None:
        """Validate that the interval is finite and representable in float64."""
        with np.errstate(over="ignore", invalid="ignore"):
            width = np.float64(upper) - np.float64(lower)
        if not np.isfinite(width) or width <= 0:
            raise InvalidOperationError(
                "The gamma domain must have a positive finite float64 width"
            )

    def _resolve_domain(self, dtype: np.dtype) -> tuple[float, float]:
        """Resolve and validate the domain for an image dtype."""
        parameters = self._spec.parameters
        lower = parameters["lower"]
        upper = parameters["upper"]
        if parameters["domain_mode"] == "dtype_fixed":
            if dtype == np.dtype(np.uint8):
                return 0.0, 255.0
            if dtype == np.dtype(np.uint16):
                return 0.0, 65535.0
            raise InvalidOperationError(
                "Floating-point gamma correction requires explicit lower and upper bounds"
            )

        if lower is None or upper is None:
            raise InvalidOperationError("An explicit gamma domain requires both bounds")
        lower_float = float(lower)
        upper_float = float(upper)
        if np.issubdtype(dtype, np.integer):
            integer_limits = np.iinfo(dtype)
            if lower_float < integer_limits.min or upper_float > integer_limits.max:
                raise InvalidOperationError(
                    f"Gamma domain must fit within the {dtype} intensity range"
                )
        else:
            float_limits = np.finfo(dtype)
            if lower_float < float_limits.min or upper_float > float_limits.max:
                raise InvalidOperationError(
                    f"Gamma domain must fit within the {dtype} intensity range"
                )
        return lower_float, upper_float

    @staticmethod
    def _validate_domain_pixels(
        image: np.ndarray,
        lower: float,
        upper: float,
    ) -> None:
        """Reject finite color pixels outside the declared domain."""
        channels = image if image.ndim == 2 else image[..., :3]
        finite_mask = np.isfinite(channels) if np.issubdtype(channels.dtype, np.inexact) else None
        if finite_mask is None:
            finite_mask = np.ones(channels.shape, dtype=bool)
        finite_values = channels[finite_mask].astype(np.float64, copy=False)
        if ((finite_values < lower) | (finite_values > upper)).any():
            raise InvalidImageError("Finite image values fall outside the gamma domain")

    @property
    def spec(self) -> OperationSpec:
        """Return the serializable gamma specification."""
        return self._spec

    def validate_input(self, image: np.ndarray) -> None:
        """Validate the image contract and every finite pixel against its domain."""
        super().validate_input(image)
        _validate_image_for_operation(image)
        lower, upper = self._resolve_domain(image.dtype)
        self._validate_domain_pixels(image, lower, upper)

    def apply(self, image: np.ndarray) -> np.ndarray:
        """Apply gamma correction using the declared intensity domain."""
        self.validate_input(image)
        gamma = self._spec.parameters["gamma"]
        if gamma == 1:
            return np.array(image, copy=True, order="K")
        lower, upper = self._resolve_domain(image.dtype)
        width = upper - lower

        def transform(values: np.ndarray) -> np.ndarray:
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                normalized = (values - lower) / width
                normalized = np.clip(normalized, 0.0, 1.0)
                corrected = np.power(normalized, gamma)
                transformed = (1.0 - corrected) * lower + corrected * upper
            transformed = np.where(values == lower, lower, transformed)
            return np.where(values == upper, upper, transformed)

        return _transform_channels(
            image,
            transform,
            "GammaOperation",
        )


class InvertOperation(ProcessingOperation):
    """Invert intensities within a fixed or explicitly declared domain.

    The mathematical operation is ``output = lower + upper - input``.
    Integer images use their complete dtype range by default and require
    integer explicit bounds. Floating-point images require explicit finite
    bounds. The calculation uses sign-aware equivalent forms to avoid
    overflowing ``lower + upper`` for finite float64 domains. Exact
    floating-point double inversion is guaranteed only where both inversions
    are exactly representable; otherwise the result can differ by rounding.
    """

    def __init__(
        self,
        *,
        lower: int | float | None = None,
        upper: int | float | None = None,
    ) -> None:
        if (lower is None) != (upper is None):
            raise InvalidOperationError("lower and upper must be provided together")
        if lower is not None and upper is not None:
            _validate_real_parameter("lower", lower)
            _validate_real_parameter("upper", upper)
            if lower >= upper:
                raise InvalidOperationError("lower must be less than upper")
            domain_mode = "explicit"
        else:
            domain_mode = "dtype_fixed"
        self._spec = OperationSpec(
            "invert",
            {
                "lower": lower,
                "upper": upper,
                "domain_mode": domain_mode,
            },
        )

    def _resolve_domain(self, dtype: np.dtype) -> tuple[float, float]:
        """Resolve and validate the inversion domain for an image dtype."""
        parameters = self._spec.parameters
        lower = parameters["lower"]
        upper = parameters["upper"]
        if parameters["domain_mode"] == "dtype_fixed":
            if dtype == np.dtype(np.uint8):
                return 0.0, 255.0
            if dtype == np.dtype(np.uint16):
                return 0.0, 65535.0
            raise InvalidOperationError(
                "Floating-point inversion requires explicit lower and upper bounds"
            )

        if lower is None or upper is None:
            raise InvalidOperationError("An explicit inversion domain requires both bounds")
        if np.issubdtype(dtype, np.integer):
            if type(lower) is not int or type(upper) is not int:
                raise InvalidOperationError(
                    "Explicit bounds for integer images must be built-in integers"
                )
            integer_limits = np.iinfo(dtype)
            if lower < integer_limits.min or upper > integer_limits.max:
                raise InvalidOperationError(
                    f"Inversion domain must fit within the {dtype} intensity range"
                )
        else:
            float_limits = np.finfo(dtype)
            if lower < float_limits.min or upper > float_limits.max:
                raise InvalidOperationError(
                    f"Inversion domain must fit within the {dtype} intensity range"
                )
        return float(lower), float(upper)

    @staticmethod
    def _validate_domain_pixels(
        image: np.ndarray,
        lower: float,
        upper: float,
    ) -> None:
        """Reject finite color pixels outside the declared domain."""
        channels = image if image.ndim == 2 else image[..., :3]
        finite_mask = np.isfinite(channels) if np.issubdtype(channels.dtype, np.inexact) else None
        if finite_mask is None:
            finite_mask = np.ones(channels.shape, dtype=bool)
        finite_values = channels[finite_mask].astype(np.float64, copy=False)
        if ((finite_values < lower) | (finite_values > upper)).any():
            raise InvalidImageError("Finite image values fall outside the inversion domain")

    @property
    def spec(self) -> OperationSpec:
        """Return the serializable inversion specification."""
        return self._spec

    def validate_input(self, image: np.ndarray) -> None:
        """Validate supported image data and the declared inversion domain."""
        super().validate_input(image)
        _validate_image_for_operation(image)
        lower, upper = self._resolve_domain(image.dtype)
        self._validate_domain_pixels(image, lower, upper)

    def apply(self, image: np.ndarray) -> np.ndarray:
        """Exchange the declared lower and upper intensity bounds."""
        self.validate_input(image)
        lower, upper = self._resolve_domain(image.dtype)

        def transform(values: np.ndarray) -> np.ndarray:
            with np.errstate(over="ignore", invalid="ignore"):
                if lower >= 0:
                    transformed = lower + (upper - values)
                elif upper <= 0:
                    transformed = upper - (values - lower)
                else:
                    transformed = np.where(
                        values >= 0,
                        lower + (upper - values),
                        (lower - values) + upper,
                    )
            transformed = np.where(values == lower, upper, transformed)
            return np.where(values == upper, lower, transformed)

        return _transform_channels(
            image,
            transform,
            "InvertOperation",
        )


class CLAHEOperation(ProcessingOperation):
    """Apply OpenCV CLAHE to a monochrome integer image.

    ``clip_limit`` is OpenCV's contrast limiting threshold. ``tile_grid_size``
    is ``(horizontal_tiles, vertical_tiles)`` and maps directly to OpenCV's
    ``tileGridSize`` argument. The defaults are conventional starting values,
    not scientifically optimal values for every papyrus.

    This first implementation deliberately accepts only 2D ``uint8`` and
    ``uint16`` images. Floating-point and color images are rejected rather
    than quantized or processed channel by channel. Reproducibility is
    expected for the same image, parameters, OpenCV version, and platform;
    cross-version or cross-platform bit identity is not assumed.

    A conservative 128 MiB estimate caps per-tile lookup tables. The grid is
    also limited relative to the image dimensions to bound OpenCV padding.
    ``clip_limit`` is capped at the largest signed 32-bit integer because
    OpenCV converts its effective per-tile limit to an integer internally.
    """

    def __init__(
        self,
        clip_limit: int | float = 2.0,
        tile_grid_size: tuple[int, int] | list[int] = (8, 8),
    ) -> None:
        self._validate_clip_limit(clip_limit)
        normalized_grid = self._validate_tile_grid_size(tile_grid_size)
        self._spec = OperationSpec(
            "clahe",
            {
                "clip_limit": float(clip_limit),
                "tile_grid_size": list(normalized_grid),
            },
        )

    @staticmethod
    def _validate_clip_limit(value: object) -> None:
        """Validate a finite, strictly positive OpenCV clip limit."""
        if type(value) is int or type(value) is float:
            numeric_value: int | float = value
        else:
            raise InvalidOperationError("clip_limit must be a built-in int or float")
        _validate_real_parameter("clip_limit", numeric_value)
        numeric_value = float(numeric_value)
        if numeric_value <= 0 or numeric_value > CLAHE_MAX_CLIP_LIMIT:
            raise InvalidOperationError(
                "clip_limit must be positive and within OpenCV's safe signed-32-bit limit"
            )

    @staticmethod
    def _validate_tile_grid_size(value: object) -> tuple[int, int]:
        """Validate and normalize the horizontal/vertical tile counts."""
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            raise InvalidOperationError("tile_grid_size must contain exactly two positive integers")
        if any(type(item) is not int for item in value):
            raise InvalidOperationError("tile_grid_size must contain exactly two positive integers")
        horizontal, vertical = value
        if horizontal <= 0 or vertical <= 0:
            raise InvalidOperationError("tile_grid_size values must be positive")
        if horizontal > CLAHE_MAX_TILE_DIMENSION or vertical > CLAHE_MAX_TILE_DIMENSION:
            raise InvalidOperationError("tile_grid_size is too large for safe memory usage")
        return horizontal, vertical

    def _validate_memory_budget(self, image: np.ndarray) -> tuple[int, int]:
        """Validate estimated LUT and OpenCV padding costs before allocation."""
        parameters = self._spec.parameters
        horizontal, vertical = parameters["tile_grid_size"]
        width, height = image.shape[1], image.shape[0]
        padded_width = ((width + horizontal - 1) // horizontal) * horizontal
        padded_height = ((height + vertical - 1) // vertical) * vertical

        max_padded_width = max(width * CLAHE_PADDING_MULTIPLIER, CLAHE_MIN_PADDED_DIMENSION)
        max_padded_height = max(
            height * CLAHE_PADDING_MULTIPLIER,
            CLAHE_MIN_PADDED_DIMENSION,
        )
        if padded_width > max_padded_width or padded_height > max_padded_height:
            raise InvalidOperationError("CLAHE tile grid would require excessive OpenCV padding")

        histogram_bins = 256 if image.dtype == np.dtype(np.uint8) else 65536
        tile_count = horizontal * vertical
        lut_bytes = tile_count * histogram_bins * image.dtype.itemsize
        if lut_bytes > CLAHE_MAX_LUT_BYTES:
            raise InvalidOperationError(
                "CLAHE lookup tables exceed the conservative 128 MiB memory budget"
            )

        tile_width = padded_width // horizontal
        tile_height = padded_height // vertical
        tile_area = tile_width * tile_height
        clip_limit = float(parameters["clip_limit"])
        if clip_limit * tile_area > float(CLAHE_MAX_CLIP_LIMIT * histogram_bins):
            raise InvalidOperationError(
                "clip_limit is too large for OpenCV's internal CLAHE calculation"
            )
        return padded_width, padded_height

    @property
    def spec(self) -> OperationSpec:
        """Return the serializable CLAHE specification."""
        return self._spec

    def validate_input(self, image: np.ndarray) -> None:
        """Validate the monochrome integer image contract."""
        super().validate_input(image)
        if image.ndim != 2:
            raise InvalidImageError("CLAHE supports only 2D monochrome images")
        if image.dtype not in (np.dtype(np.uint8), np.dtype(np.uint16)):
            raise InvalidImageError("CLAHE supports only uint8 and uint16 images")
        self._validate_memory_budget(image)

    def apply(self, image: np.ndarray) -> np.ndarray:
        """Apply CLAHE without normalizing or modifying the input image."""
        self.validate_input(image)
        parameters = self._spec.parameters
        clip_limit = float(parameters["clip_limit"])
        tile_grid_size = tuple(parameters["tile_grid_size"])
        source = np.ascontiguousarray(image)
        try:
            clahe = cv2.createCLAHE(
                clipLimit=clip_limit,
                tileGridSize=tile_grid_size,
            )
            result = clahe.apply(source)
        except cv2.error as exc:
            raise OperationExecutionError("OpenCV CLAHE execution failed") from exc
        if result.dtype != image.dtype or result.shape != image.shape:
            raise OperationExecutionError("OpenCV CLAHE changed the image contract")
        return np.array(result, copy=True, order="K")
