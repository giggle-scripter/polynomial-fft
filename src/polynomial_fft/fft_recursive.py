"""Recursive radix-2 transforms for nonempty power-of-two input lengths."""

from cmath import exp
from collections.abc import Sequence
from math import tau


def _require_radix2_length(n: int) -> None:
    if n == 0 or n & (n - 1):
        raise ValueError("Transform length must be a positive power of two")


def _fft(values: list[complex], sign: int) -> list[complex]:
    n = len(values)
    if n == 1:
        return values

    even = _fft(values[::2], sign)
    odd = _fft(values[1::2], sign)
    root = exp(sign * 1j * tau / n)
    twiddle = 1 + 0j
    half = n // 2
    result: list[complex] = [0] * n
    for k in range(half):
        term = twiddle * odd[k]
        result[k] = even[k] + term
        result[k + half] = even[k] - term
        twiddle *= root
    return result


def fft_recursive(values: Sequence[complex]) -> list[complex]:
    """Compute the positive-exponent DFT with a recursive radix-2 FFT."""
    _require_radix2_length(len(values))
    return _fft(list(values), 1)


def ifft_recursive(values: Sequence[complex]) -> list[complex]:
    """Compute the negative-exponent inverse recursively and scale by 1/n."""
    n = len(values)
    _require_radix2_length(n)
    return [value / n for value in _fft(list(values), -1)]
