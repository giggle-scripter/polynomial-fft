"""Iterative radix-2 transforms for nonempty power-of-two input lengths."""

from cmath import exp
from collections.abc import Sequence
from math import tau
from operator import index as integer_index

from polynomial_fft.fft_recursive import _require_radix2_length


def reverse_bits(index: int, bit_count: int) -> int:
    """Reverse a nonnegative index over exactly bit_count bits."""
    index = integer_index(index)
    bit_count = integer_index(bit_count)
    if bit_count < 0 or index < 0 or index.bit_length() > bit_count:
        raise ValueError("Index must fit in the given nonnegative bit count")

    reversed_index = 0
    for _ in range(bit_count):
        reversed_index = (reversed_index << 1) | (index & 1)
        index >>= 1
    return reversed_index


def bit_reverse_copy(values: Sequence[complex]) -> list[complex]:
    """Copy a radix-2 sequence to the permutation induced by bit reversal."""
    n = len(values)
    _require_radix2_length(n)
    bit_count = n.bit_length() - 1
    result: list[complex] = [0] * n
    for i, value in enumerate(values):
        result[reverse_bits(i, bit_count)] = value
    return result


def _transform(values: Sequence[complex], sign: int) -> list[complex]:
    result = bit_reverse_copy(values)
    n = len(result)
    for stage in range(1, n.bit_length()):
        size = 1 << stage
        half = size // 2
        root = exp(sign * 1j * tau / size)
        for start in range(0, n, size):
            twiddle = 1 + 0j
            for k in range(start, start + half):
                u = result[k]
                t = twiddle * result[k + half]
                result[k] = u + t
                result[k + half] = u - t
                twiddle *= root
    return result


def fft_iterative(values: Sequence[complex]) -> list[complex]:
    """Compute the positive-exponent DFT with iterative butterfly stages."""
    return _transform(values, 1)


def ifft_iterative(values: Sequence[complex]) -> list[complex]:
    """Compute the negative-exponent inverse iteratively and scale by 1/n."""
    result = _transform(values, -1)
    n = len(result)
    for k, value in enumerate(result):
        result[k] = value / n
    return result
