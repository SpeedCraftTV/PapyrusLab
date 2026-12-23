"""Scientific histogram calculation independent from the graphical interface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

from papyruslab.core.processing import InvalidImageError, InvalidOperationError

SUPPORTED_HISTOGRAM_DTYPES: Final = (
    np.dtype(np.uint8),
    np.dtype(np.uint16),
    np.dtype(np.float32),
    np.dtype(np.float64),
)
_CHANNEL_INDICES: Final = {"red": 0, "green": 1, "blue": 2, "alpha": 3}
MAX_HISTOGRAM_BINS: Final = 1_000_000


class HistogramError(ValueError):
    """Raised when an image cannot be analyzed under the requested contract."""


@dataclass(frozen=True)
class HistogramStatistics:
    """Statistics calculated from every finite selected sample."""

    sample_count: int
    finite_count: int
    minimum: float | None
    maximum: float | None
    mean: float | None
    standard_deviation: float | None


@dataclass(frozen=True)
class HistogramResult:
    """Immutable scientific histogram data and its classification metadata."""

    counts: np.ndarray
    bin_edges: np.ndarray
    lower: float
    upper: float
    channel: str
    domain_mode: str
    underflow_count: int
    overflow_count: int
    nan_count: int
    positive_infinity_count: int
    negative_infinity_count: int
    statistics: HistogramStatistics


def _readonly_copy(array: np.ndarray) -> np.ndarray:
    """Return an independent array backed by immutable bytes."""
    contiguous = np.ascontiguousarray(array)
    return np.frombuffer(contiguous.tobytes(), dtype=contiguous.dtype).reshape(contiguous.shape)


def _validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise InvalidImageError("Histogram input must be a NumPy array")
    if image.dtype not in SUPPORTED_HISTOGRAM_DTYPES:
        raise InvalidImageError(f"Unsupported histogram dtype: {image.dtype}")
    if image.ndim not in (2, 3):
        raise InvalidImageError("Histogram input must be a 2D or 3D image")
    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise InvalidImageError("3D histogram inputs must have RGB or RGBA channels")
    if image.size == 0:
        raise InvalidImageError("Histogram input cannot be empty")


def _select_samples(image: np.ndarray, channel: str | None) -> tuple[np.ndarray, str]:
    """Select grayscale, RGB aggregate, or one named channel without copying."""
    if image.ndim == 2:
        if channel not in (None, "gray", "all"):
            raise InvalidOperationError("A grayscale image has no named color channels")
        return image.reshape(-1), "gray"

    channels = image.shape[2]
    if channel is None or channel == "all":
        return image[..., :3].reshape(-1), "all"
    if channel not in _CHANNEL_INDICES:
        raise InvalidOperationError(f"Unknown histogram channel: {channel}")
    index = _CHANNEL_INDICES[channel]
    if index >= channels:
        raise InvalidOperationError(f"Channel {channel} is unavailable for this image")
    return image[..., index].reshape(-1), channel


def _resolve_domain(
    image: np.ndarray,
    finite_values: np.ndarray,
    *,
    lower: int | float | None,
    upper: int | float | None,
    domain_mode: str | None,
) -> tuple[float, float, str]:
    def validate_width(resolved_lower: float, resolved_upper: float) -> None:
        with np.errstate(over="ignore", invalid="ignore"):
            width = np.float64(resolved_upper) - np.float64(resolved_lower)
        if not np.isfinite(width) or width <= 0:
            raise InvalidOperationError("Histogram domain width is not representable in float64")

    dtype = image.dtype
    valid_modes = {"dtype_fixed", "explicit", "observed"}
    if domain_mode is not None and domain_mode not in valid_modes:
        raise InvalidOperationError(f"Unknown histogram domain mode: {domain_mode}")
    if domain_mode == "dtype_fixed" and (lower is not None or upper is not None):
        raise InvalidOperationError("dtype_fixed mode cannot provide explicit bounds")
    if domain_mode == "observed" and (lower is not None or upper is not None):
        raise InvalidOperationError("observed mode cannot provide explicit bounds")
    if np.issubdtype(dtype, np.integer):
        if domain_mode not in (None, "dtype_fixed", "explicit"):
            raise InvalidOperationError("Integer histograms support fixed or explicit domains")
        if lower is None and upper is None:
            limits = np.iinfo(dtype)
            return float(limits.min), float(limits.max), "dtype_fixed"
    elif domain_mode is None:
        raise InvalidOperationError(
            "Floating-point histograms require explicit or observed domain_mode"
        )

    if domain_mode == "observed":
        if lower is not None or upper is not None:
            raise InvalidOperationError("Observed domains cannot provide explicit bounds")
        if finite_values.size == 0:
            raise HistogramError("Cannot infer an observed domain without finite values")
        observed_lower = float(np.min(finite_values))
        observed_upper = float(np.max(finite_values))
        if observed_lower == observed_upper:
            spacing = abs(float(np.spacing(observed_lower)))
            if spacing == 0:
                spacing = float(np.nextafter(0.0, np.inf))
            padding = spacing * 1024.0
            observed_lower -= padding
            observed_upper += padding
        validate_width(observed_lower, observed_upper)
        return observed_lower, observed_upper, "observed"

    if (lower is None) != (upper is None):
        raise InvalidOperationError("Histogram lower and upper bounds must be provided together")
    if lower is None or upper is None:
        raise InvalidOperationError("An explicit histogram domain requires both bounds")
    if type(lower) not in (int, float) or type(upper) not in (int, float):
        raise InvalidOperationError("Histogram bounds must be built-in int or float values")
    if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
        raise InvalidOperationError("Histogram bounds must be finite and strictly ordered")
    if np.issubdtype(dtype, np.integer):
        if type(lower) is not int or type(upper) is not int:
            raise InvalidOperationError("Integer histogram bounds must be integers")
        integer_limits = np.iinfo(dtype)
        if lower < integer_limits.min or upper > integer_limits.max:
            raise InvalidOperationError("Histogram domain is incompatible with the image dtype")
    else:
        float_limits = np.finfo(dtype)
        if lower < float_limits.min or upper > float_limits.max:
            raise InvalidOperationError("Histogram domain is incompatible with the image dtype")
    resolved_lower = float(lower)
    resolved_upper = float(upper)
    validate_width(resolved_lower, resolved_upper)
    return resolved_lower, resolved_upper, "explicit"


def _make_bins(
    image: np.ndarray,
    *,
    lower: float,
    upper: float,
    bins: int | None,
) -> np.ndarray:
    """Build class edges; classes are half-open except the final upper edge."""
    if bins is not None and (type(bins) is not int or bins <= 0):
        raise InvalidOperationError("bins must be a positive built-in integer or None")
    if bins is not None and bins > MAX_HISTOGRAM_BINS:
        raise InvalidOperationError(f"bins must not exceed {MAX_HISTOGRAM_BINS:,} classes")
    if np.issubdtype(image.dtype, np.integer) and bins is None:
        start = int(lower)
        stop = int(upper)
        return np.arange(start, stop + 2, dtype=np.float64)
    effective_bins = bins if bins is not None else 256
    edges = np.linspace(lower, upper, effective_bins + 1, dtype=np.float64)
    if not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise HistogramError("Histogram domain cannot be represented by finite increasing bins")
    return edges


def _calculate_statistics(
    values: np.ndarray,
    finite_values: np.ndarray,
    sample_count: int,
) -> HistogramStatistics:
    finite_count = int(finite_values.size)
    if finite_count == 0:
        return HistogramStatistics(sample_count, 0, None, None, None, None)
    with np.errstate(over="ignore", invalid="ignore"):
        minimum = float(np.min(finite_values))
        maximum = float(np.max(finite_values))
        if np.issubdtype(values.dtype, np.integer):
            mean = float(np.mean(finite_values, dtype=np.float64))
            standard_deviation = float(np.std(finite_values, dtype=np.float64))
        else:
            finite_float = np.asarray(finite_values, dtype=np.float64)
            scale = max(abs(minimum), abs(maximum))
            if scale == 0:
                mean = 0.0
                standard_deviation = 0.0
            else:
                normalized = finite_float / scale
                normalized_mean = float(np.mean(normalized, dtype=np.float64))
                centered = normalized - normalized_mean
                variance = float(np.mean(centered * centered, dtype=np.float64))
                mean = scale * normalized_mean
                standard_deviation = scale * np.sqrt(max(variance, 0.0))
    if not all(np.isfinite(value) for value in (minimum, maximum, mean, standard_deviation)):
        raise HistogramError("Histogram statistics overflowed float64")
    return HistogramStatistics(
        sample_count,
        finite_count,
        minimum,
        maximum,
        mean,
        standard_deviation,
    )


def calculate_histogram(
    image: np.ndarray,
    *,
    channel: str | None = None,
    bins: int | None = None,
    lower: int | float | None = None,
    upper: int | float | None = None,
    domain_mode: str | None = None,
    statistics_override: HistogramStatistics | None = None,
) -> HistogramResult:
    """Calculate a reproducible histogram from scientific image samples.

    Integer images default to an exact per-intensity histogram over their
    complete dtype range. Floating-point images require ``domain_mode`` set
    to ``"explicit"`` with bounds or to ``"observed"``. Statistics always
    describe every finite selected sample, including values outside the
    histogram domain.
    """
    _validate_image(image)
    samples, resolved_channel = _select_samples(image, channel)
    values = samples
    if np.issubdtype(values.dtype, np.integer):
        finite_mask = np.ones(values.shape, dtype=bool)
        finite_values = values
    else:
        finite_mask = np.isfinite(values)
        finite_values = values[finite_mask]
    resolved_lower, resolved_upper, resolved_mode = _resolve_domain(
        image,
        finite_values,
        lower=lower,
        upper=upper,
        domain_mode=domain_mode,
    )
    edges = _make_bins(
        image,
        lower=resolved_lower,
        upper=resolved_upper,
        bins=bins,
    )
    underflow = int(np.count_nonzero(finite_mask & (values < resolved_lower)))
    overflow = int(np.count_nonzero(finite_mask & (values > resolved_upper)))
    nan_count = int(np.count_nonzero(np.isnan(values)))
    positive_infinity_count = int(np.count_nonzero(np.isposinf(values)))
    negative_infinity_count = int(np.count_nonzero(np.isneginf(values)))
    in_domain = values[finite_mask & (values >= resolved_lower) & (values <= resolved_upper)]

    if np.issubdtype(image.dtype, np.integer) and bins is None:
        counts = np.bincount(
            in_domain.astype(np.int64) - int(resolved_lower),
            minlength=int(resolved_upper - resolved_lower + 1),
        )
    else:
        counts, _ = np.histogram(in_domain, bins=edges)
    counts = _readonly_copy(np.asarray(counts, dtype=np.int64))
    edges = _readonly_copy(edges)
    statistics = (
        statistics_override
        if statistics_override is not None
        else _calculate_statistics(values, finite_values, int(values.size))
    )
    return HistogramResult(
        counts=counts,
        bin_edges=edges,
        lower=resolved_lower,
        upper=resolved_upper,
        channel=resolved_channel,
        domain_mode=resolved_mode,
        underflow_count=underflow,
        overflow_count=overflow,
        nan_count=nan_count,
        positive_infinity_count=positive_infinity_count,
        negative_infinity_count=negative_infinity_count,
        statistics=statistics,
    )
