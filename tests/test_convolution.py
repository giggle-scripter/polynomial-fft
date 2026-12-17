"""Tests for FFT-based linear polynomial multiplication."""

import numpy as np
import pytest

from polynomial_fft.convolution import multiply_fft, next_power_of_two
from polynomial_fft.fft_recursive import fft_recursive, ifft_recursive
from polynomial_fft.polynomial import multiply_naive


@pytest.mark.parametrize(
    ("n", "expected"), [(1, 1), (2, 2), (3, 4), (17, 32), (128, 128)]
)
def test_next_power_of_two(n, expected):
    assert next_power_of_two(n) == expected


@pytest.mark.parametrize("n", [0, -1])
def test_next_power_of_two_requires_positive_size(n):
    with pytest.raises(ValueError, match="positive integer"):
        next_power_of_two(n)


def test_next_power_of_two_requires_integer():
    with pytest.raises(TypeError):
        next_power_of_two(2.5)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ([1, 1], [2, -1], [2, 1, -1]),
        ([-2], [3], [-6]),
        ([0], [1, 2, 3], [0, 0, 0]),
        ([3, 0, 0], [1, 2], [3, 6, 0, 0]),
        ([-0.5, 1.5, 0.5], [2, -2], [-1, 4, -2, -1]),
        ([1j, 2, 3], [1, 2j], [1j, 0, 3 + 4j, 6j]),
    ],
)
@pytest.mark.parametrize("backend", ["recursive", "iterative"])
def test_fft_product(a, b, expected, backend):
    original_a, original_b = a.copy(), b.copy()
    actual = multiply_fft(a, b, backend=backend)
    assert actual == pytest.approx(expected, abs=1e-12)
    assert actual == pytest.approx(multiply_naive(a, b), abs=1e-12)
    assert len(actual) == len(a) + len(b) - 1
    assert (a, b) == (original_a, original_b)


def test_fft_product_handles_array_inputs():
    np.testing.assert_allclose(
        multiply_fft(np.array([1, 2]), np.array([2, 3])), [2, 7, 6]
    )


@pytest.mark.parametrize(("a", "b"), [([], [1]), ([1], []), ([], [])])
def test_fft_product_rejects_empty_vectors(a, b):
    with pytest.raises(ValueError, match="nonempty"):
        multiply_fft(a, b)


def test_insufficient_padding_wraps_the_quadratic_term():
    a = [0, 1]
    at_roots = fft_recursive(a)
    circular = ifft_recursive([value * value for value in at_roots])
    assert circular == pytest.approx([1, 0], abs=1e-12)
    assert multiply_fft(a, a) == pytest.approx([0, 0, 1], abs=1e-12)


def test_fft_backends_agree_on_unequal_lengths():
    rng = np.random.default_rng(42)
    a = rng.standard_normal(19) + 1j * rng.standard_normal(19)
    b = rng.standard_normal(25)
    recursive = multiply_fft(a, b, backend="recursive")
    iterative = multiply_fft(a, b, backend="iterative")
    np.testing.assert_allclose(recursive, multiply_naive(a, b), atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(iterative, recursive, atol=1e-10, rtol=1e-10)


def test_fft_product_rejects_unknown_backend():
    with pytest.raises(ValueError, match="backend"):
        multiply_fft([1], [1], backend="other")
