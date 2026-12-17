"""Iterative radix-2 transforms for nonempty power-of-two input lengths."""

from collections.abc import Sequence


def bit_reverse_copy(values: Sequence[complex]) -> list[complex]:
    """Return a copy permuted by reversing the bits of each input index."""
    raise NotImplementedError


def fft_iterative(values: Sequence[complex]) -> list[complex]:
    """Compute the positive-exponent DFT with iterative butterfly stages."""
    raise NotImplementedError


def ifft_iterative(values: Sequence[complex]) -> list[complex]:
    """Compute the negative-exponent inverse iteratively and scale by 1/n."""
    raise NotImplementedError
