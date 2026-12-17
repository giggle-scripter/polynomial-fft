"""Recursive radix-2 transforms for nonempty power-of-two input lengths."""

from collections.abc import Sequence


def fft_recursive(values: Sequence[complex]) -> list[complex]:
    """Compute the positive-exponent DFT with a recursive radix-2 FFT."""
    raise NotImplementedError


def ifft_recursive(values: Sequence[complex]) -> list[complex]:
    """Compute the negative-exponent inverse recursively and scale by 1/n."""
    raise NotImplementedError
