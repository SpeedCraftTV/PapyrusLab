"""Unit tests for scientific histogram calculation."""

import numpy as np
import pytest

from papyruslab.core.histogram import HistogramError, calculate_histogram
from papyruslab.core.processing import InvalidImageError, InvalidOperationError


def test_uint8_histogram_counts_exact_intensities_and_statistics():
    image = np.array([[0, 1, 1, 255]], dtype=np.uint8)

    result = calculate_histogram(image)

    assert result.counts.shape == (256,)
    assert result.counts[0] == 1
    assert result.counts[1] == 2
    assert result.counts[255] == 1
    assert int(result.counts.sum()) == image.size
    assert result.bin_edges[0] == 0
    assert result.bin_edges[-1] == 256
    assert result.statistics.minimum == 0
    assert result.statistics.maximum == 255
    assert result.statistics.mean == np.mean(image)


def test_uint16_histogram_is_exhaustive_and_exact():
    image = np.arange(65536, dtype=np.uint16).reshape(256, 256)

    result = calculate_histogram(image)

    assert result.counts.shape == (65536,)
    assert int(result.counts.sum()) == 65536
    assert np.all(result.counts == 1)
    assert result.bin_edges[0] == 0
    assert result.bin_edges[-1] == 65536


def test_histogram_class_boundaries_include_upper_bound_once():
    image = np.array([[0, 1, 2, 3]], dtype=np.uint8)

    result = calculate_histogram(image, bins=2, lower=0, upper=3)

    np.testing.assert_array_equal(result.counts, np.array([2, 2]))
    assert int(result.counts.sum()) == image.size


def test_float_histogram_requires_explicit_or_observed_domain():
    image = np.array([[-2.0, 0.5, 3.0]], dtype=np.float32)

    with pytest.raises(InvalidOperationError):
        calculate_histogram(image)

    explicit = calculate_histogram(image, bins=5, lower=-2, upper=3, domain_mode="explicit")
    observed = calculate_histogram(image, bins=5, domain_mode="observed")

    assert explicit.domain_mode == "explicit"
    assert observed.domain_mode == "observed"
    assert int(explicit.counts.sum()) == image.size
    assert int(observed.counts.sum()) == image.size


def test_observed_domain_handles_constant_float_images():
    image = np.full((2, 2), 3.5, dtype=np.float64)

    result = calculate_histogram(image, domain_mode="observed", bins=4)

    assert result.lower < 3.5 < result.upper
    assert int(result.counts.sum()) == image.size
    assert result.statistics.minimum == 3.5
    assert result.statistics.maximum == 3.5


def test_histogram_tracks_out_of_domain_and_non_finite_categories():
    image = np.array([[-1.0, 0.0, 1.0, 2.0, np.nan, np.inf, -np.inf]], dtype=np.float64)

    result = calculate_histogram(image, bins=2, lower=0, upper=1, domain_mode="explicit")

    assert result.underflow_count == 1
    assert result.overflow_count == 1
    assert result.nan_count == 1
    assert result.positive_infinity_count == 1
    assert result.negative_infinity_count == 1
    assert int(result.counts.sum()) == 2
    assert (
        int(result.counts.sum())
        + result.underflow_count
        + result.overflow_count
        + result.nan_count
        + result.positive_infinity_count
        + result.negative_infinity_count
        == result.statistics.sample_count
    )
    assert result.statistics.finite_count == 4
    assert result.statistics.minimum == -1.0
    assert result.statistics.maximum == 2.0


def test_histogram_supports_rgb_channels_and_excludes_rgba_alpha_by_default():
    image = np.array(
        [
            [[1, 10, 100, 255], [2, 20, 200, 0]],
        ],
        dtype=np.uint8,
    )

    aggregate = calculate_histogram(image)
    red = calculate_histogram(image, channel="red")
    alpha = calculate_histogram(image, channel="alpha")

    assert aggregate.statistics.sample_count == 6
    assert red.statistics.sample_count == 2
    assert alpha.statistics.sample_count == 2
    assert red.counts[1] == 1
    assert red.counts[2] == 1
    assert alpha.counts[0] == 1
    assert alpha.counts[255] == 1


def test_histogram_results_are_read_only_and_input_is_unchanged():
    image = np.array([[0, 1, 2]], dtype=np.uint8)
    original = image.copy()

    result = calculate_histogram(image)

    np.testing.assert_array_equal(image, original)
    assert not result.counts.flags.writeable
    assert not result.bin_edges.flags.writeable
    with pytest.raises(ValueError):
        result.counts[0] = 10
    with pytest.raises(ValueError):
        result.counts.setflags(write=True)
    with pytest.raises(ValueError):
        result.bin_edges.setflags(write=True)


def test_histogram_is_reproducible():
    image = np.array([[-2.0, -1.0, 0.0, 1.0]], dtype=np.float64)

    first = calculate_histogram(image, bins=4, lower=-2, upper=1, domain_mode="explicit")
    second = calculate_histogram(image, bins=4, lower=-2, upper=1, domain_mode="explicit")

    np.testing.assert_array_equal(first.counts, second.counts)
    np.testing.assert_array_equal(first.bin_edges, second.bin_edges)
    assert first.statistics == second.statistics


@pytest.mark.parametrize(
    "image",
    [
        np.array([], dtype=np.uint8),
        np.ones((2, 2), dtype=np.int16),
        np.ones((2, 2, 2), dtype=np.uint8),
    ],
)
def test_histogram_rejects_invalid_images(image):
    with pytest.raises(InvalidImageError):
        calculate_histogram(image)


def test_histogram_rejects_unrepresentable_domains():
    with pytest.raises(InvalidOperationError):
        calculate_histogram(
            np.array([[0.0]], dtype=np.float64),
            lower=-1e308,
            upper=1e308,
            domain_mode="explicit",
        )


def test_histogram_rejects_observed_domain_without_finite_values():
    image = np.array([[np.nan, np.inf, -np.inf]], dtype=np.float64)

    with pytest.raises(HistogramError):
        calculate_histogram(image, domain_mode="observed")


def test_histogram_rejects_contradictory_modes_and_excessive_bins():
    with pytest.raises(InvalidOperationError):
        calculate_histogram(np.array([[1]], dtype=np.uint8), domain_mode="observed")
    with pytest.raises(InvalidOperationError):
        calculate_histogram(
            np.array([[0.0, 1.0]], dtype=np.float64),
            lower=0,
            upper=1,
            domain_mode="observed",
        )
    with pytest.raises(InvalidOperationError):
        calculate_histogram(np.array([[0]], dtype=np.uint8), bins=1_000_001)


def test_histogram_extreme_float_statistics_remain_finite():
    image = np.array([[-1e300, 0.0, 1e300]], dtype=np.float64)

    result = calculate_histogram(
        image,
        bins=4,
        lower=-1e300,
        upper=1e300,
        domain_mode="explicit",
    )

    assert result.statistics.mean == 0.0
    assert np.isfinite(result.statistics.standard_deviation)
