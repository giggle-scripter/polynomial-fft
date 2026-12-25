"""Tests for radix-2 FFT implementations."""

from collections import deque
from random import Random

import numpy as np
import pytest

from polynomial_fft.dft import dft, idft
from polynomial_fft.fft_iterative import (
    bit_reverse_copy,
    fft_iterative,
    ifft_iterative,
    reverse_bits,
    trace_fft_circuit,
)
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


@pytest.mark.parametrize(
    ("index", "width", "expected"),
    [(0, 0, 0), (1, 1, 1), (2, 3, 2), (1, 4, 8), (6, 3, 3)],
)
def test_reverse_bits(index, width, expected):
    assert reverse_bits(index, width) == expected


@pytest.mark.parametrize(("index", "width"), [(-1, 3), (0, -1), (1, 0), (8, 3)])
def test_reverse_bits_rejects_invalid_width_or_index(index, width):
    with pytest.raises(ValueError, match="fit"):
        reverse_bits(index, width)


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (1, [0]),
        (2, [0, 1]),
        (4, [0, 2, 1, 3]),
        (8, [0, 4, 2, 6, 1, 5, 3, 7]),
        (16, [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15]),
    ],
)
def test_bit_reverse_copy(n, expected):
    values = list(range(n))
    result = bit_reverse_copy(values)
    assert result == expected
    assert bit_reverse_copy(result) == values
    result[0] = -1
    assert values == list(range(n))


@pytest.mark.parametrize("values", [[], [1, 2, 3]])
def test_bit_reverse_copy_rejects_invalid_lengths(values):
    with pytest.raises(ValueError, match="positive power of two"):
        bit_reverse_copy(values)


@pytest.mark.parametrize("n", [1, 4, 8, 32, 1024])
@pytest.mark.parametrize("complex_input", [False, True])
def test_iterative_fft_references_and_round_trip(n, complex_input):
    rng = Random(42)
    values = [rng.random() for _ in range(n)]
    if complex_input:
        values = [complex(value, rng.random()) for value in values]
    original = values.copy()
    spectrum = fft_iterative(values)
    inverse = ifft_iterative(values)
    np.testing.assert_allclose(
        spectrum, n * np.fft.ifft(values), rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(inverse, np.fft.fft(values) / n, rtol=1e-10, atol=1e-10)
    assert spectrum == pytest.approx(fft_recursive(values), abs=1e-10)
    assert inverse == pytest.approx(ifft_recursive(values), abs=1e-10)
    if n <= 32:
        assert spectrum == pytest.approx(dft(values), abs=1e-12)
        assert inverse == pytest.approx(idft(values), abs=1e-12)
    assert ifft_iterative(spectrum) == pytest.approx(original, abs=1e-10)
    assert values == original


@pytest.mark.parametrize("transform", [fft_iterative, ifft_iterative])
@pytest.mark.parametrize("values", [[], [1, 2, 3]])
def test_iterative_fft_rejects_invalid_lengths(transform, values):
    with pytest.raises(ValueError, match="positive power of two"):
        transform(values)


def test_circuit_eight_point_example():
    trace = trace_fft_circuit(range(8))
    assert trace.bit_reversed == (0, 4, 2, 6, 1, 5, 3, 7)
    assert [[(i, j) for i, j, _ in s.butterflies] for s in trace.stages] == [
        [(0, 1), (2, 3), (4, 5), (6, 7)],
        [(0, 2), (1, 3), (4, 6), (5, 7)],
        [(0, 4), (1, 5), (2, 6), (3, 7)],
    ]
    assert trace.stages[0].output == (4, -4, 8, -4, 6, -4, 10, -4)
    assert trace.stages[1].output == pytest.approx(
        (12, -4 - 4j, -4, -4 + 4j, 16, -4 - 4j, -4, -4 + 4j)
    )
    assert (trace.output[0], trace.output[4]) == pytest.approx((28, -4))


@pytest.mark.parametrize("n", [1, 2, 4, 8, 32, 1024])
def test_circuit_structure_and_replay(n):
    rng = np.random.default_rng(42)
    values = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).tolist()
    original = values.copy()
    trace = trace_fft_circuit(values)
    assert values == original
    assert trace.depth == n.bit_length() - 1
    assert trace.work == n * trace.depth // 2
    assert trace.bit_reversed == tuple(bit_reverse_copy(values))
    previous = trace.bit_reversed
    for s, stage in enumerate(trace.stages, start=1):
        size = 1 << s
        gates = stage.butterflies
        assert len(gates) == n // 2
        assert sorted(wire for i, j, _ in gates for wire in (i, j)) == list(range(n))

        # Replay in reverse order using only the preceding layer's snapshot.
        replay = [0j] * n
        for i, j, weight in reversed(gates):
            assert j == i + size // 2
            assert i // size == j // size
            expected = np.exp(2j * np.pi * (i % size) / size)
            assert weight == pytest.approx(expected, rel=1e-12, abs=1e-12)
            term = weight * previous[j]
            replay[i], replay[j] = previous[i] + term, previous[i] - term
        assert tuple(replay) == stage.output
        previous = stage.output

    for reference in (
        fft_iterative(values),
        fft_recursive(values),
        n * np.fft.ifft(values),
    ):
        np.testing.assert_allclose(trace.output, reference, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("values", [[], [1, 2, 3]])
def test_circuit_rejects_invalid_lengths(values):
    with pytest.raises(ValueError, match="positive power of two"):
        trace_fft_circuit(values)
