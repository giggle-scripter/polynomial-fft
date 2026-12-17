"""Tests for radix-2 FFT implementations."""

from collections import deque
from random import Random

import numpy as np
import pytest

from polynomial_fft.dft import dft, idft
from polynomial_fft.fft_recursive import fft_recursive, ifft_recursive


def test_recursive_fft_known_answer():
    spectrum = [10, -2 - 2j, -2, -2 + 2j]
    assert fft_recursive([1, 2, 3, 4]) == pytest.approx(spectrum, abs=1e-12)
    assert ifft_recursive(spectrum) == pytest.approx([1, 2, 3, 4], abs=1e-12)


@pytest.mark.parametrize("n", [1, 2, 8, 32])
def test_recursive_fft_against_direct_transforms(n):
    rng = Random(42)
    values = [complex(rng.random(), rng.random()) for _ in range(n)]
    assert fft_recursive(values) == pytest.approx(dft(values), abs=1e-12)
    assert ifft_recursive(values) == pytest.approx(idft(values), abs=1e-12)
    assert ifft_recursive(fft_recursive(values)) == pytest.approx(values, abs=1e-12)


@pytest.mark.parametrize("complex_input", [False, True])
def test_recursive_fft_numpy_reference(complex_input):
    rng = np.random.default_rng(42)
    values = rng.standard_normal(512)
    if complex_input:
        values = values + 1j * rng.standard_normal(512)
    n = len(values)
    np.testing.assert_allclose(
        fft_recursive(values), n * np.fft.ifft(values), atol=1e-10
    )
    np.testing.assert_allclose(
        ifft_recursive(values), np.fft.fft(values) / n, atol=1e-10
    )


def test_recursive_fft_singleton_and_nonsliceable_sequence():
    values = deque([3 + 2j])
    result = fft_recursive(values)
    assert result == ifft_recursive(values) == list(values)
    assert fft_recursive(deque([1, 2])) == pytest.approx([3, -1])
    result[0] = 0
    assert list(values) == [3 + 2j]


@pytest.mark.parametrize("transform", [fft_recursive, ifft_recursive])
@pytest.mark.parametrize("values", [[], [1, 2, 3]])
def test_recursive_fft_rejects_invalid_lengths(transform, values):
    with pytest.raises(ValueError, match="positive power of two"):
        transform(values)
