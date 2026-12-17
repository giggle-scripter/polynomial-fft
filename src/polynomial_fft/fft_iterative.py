"""Iterative radix-2 transforms for nonempty power-of-two input lengths."""

from collections.abc import Sequence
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


def fft_iterative(values: Sequence[complex]) -> list[complex]:
    """Compute the positive-exponent DFT with iterative butterfly stages."""
    raise NotImplementedError


def ifft_iterative(values: Sequence[complex]) -> list[complex]:
    """Compute the negative-exponent inverse iteratively and scale by 1/n."""
    raise NotImplementedError
