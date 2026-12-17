"""FFT-based multiplication of polynomials in coefficient form."""

from collections.abc import Sequence


def next_power_of_two(n: int) -> int:
    """Return the smallest positive power of two at least n, counting 2**0."""
    raise NotImplementedError


def multiply_fft(a: Sequence[complex], b: Sequence[complex]) -> list[complex]:
    """Zero-pad internally and return the product in ascending degree order."""
    raise NotImplementedError
