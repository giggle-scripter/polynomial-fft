"""Tests for the direct transforms and the CLRS roots-of-unity lemmas."""

import numpy as np
import pytest

from polynomial_fft.dft import dft, idft


@pytest.mark.parametrize(
    ("values", "spectrum"),
    [
        ([2 + 3j], [2 + 3j]),
        ([0, 0, 0], [0, 0, 0]),
        ([2, 2, 2], [6, 0, 0]),
        ([1, 0, 0, 0], [1, 1, 1, 1]),
        ([1, 2, 3, 4], [10, -2 - 2j, -2, -2 + 2j]),
    ],
)
def test_known_transforms(values, spectrum):
    assert dft(values) == pytest.approx(spectrum, abs=1e-12)
    assert idft(spectrum) == pytest.approx(values, abs=1e-12)


@pytest.mark.parametrize("values", [[-1, 0, 2, 3, 1], [0.5j, 1 - 2j, 2, 3j, -1]])
def test_numpy_reference_and_round_trip(values):
    n = len(values)
    np.testing.assert_allclose(dft(values), n * np.fft.ifft(values), atol=1e-12)
    np.testing.assert_allclose(idft(values), np.fft.fft(values) / n, atol=1e-12)
    assert idft(dft(values)) == pytest.approx(values, abs=1e-12)


@pytest.mark.parametrize("transform", [dft, idft])
def test_direct_transform_rejects_empty_input(transform):
    with pytest.raises(ValueError, match="nonempty"):
        transform([])


def test_cancellation_and_halving_lemmas():
    roots_4 = dft([0, 1, 0, 0])
    roots_8 = dft([0, 1, 0, 0, 0, 0, 0, 0])
    assert roots_8[::2] == pytest.approx(roots_4, abs=1e-12)
    assert [root**2 for root in roots_8] == pytest.approx(roots_4 * 2, abs=1e-12)


@pytest.mark.parametrize("r", [-2, 0, 1, 4, 5, 8])
def test_summation_lemma(r):
    roots = dft([0, 1, 0, 0])
    expected = 4 if r % 4 == 0 else 0
    assert sum(root**r for root in roots) == pytest.approx(expected, abs=1e-12)


def test_dft_linearity_and_input_immutability():
    a = [1j, 2, -1, 3]
    b = [1, 2j, -3j, 4]
    original_a, original_b = a.copy(), b.copy()
    alpha, beta = 2 + 1j, -3
    combined = [alpha * x + beta * y for x, y in zip(a, b, strict=True)]
    expected = [alpha * x + beta * y for x, y in zip(dft(a), dft(b), strict=True)]
    np.testing.assert_allclose(dft(combined), expected, rtol=1e-12, atol=1e-12)
    idft(a)
    assert (a, b) == (original_a, original_b)
