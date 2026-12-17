"""FFT-based multiplication of polynomials in coefficient form."""

from collections.abc import Sequence
from operator import index
from typing import Literal

from polynomial_fft.fft_iterative import fft_iterative, ifft_iterative
from polynomial_fft.fft_recursive import fft_recursive, ifft_recursive


def next_power_of_two(n: int) -> int:
    """Return the smallest power of two at least as large as the positive integer n."""
    n = index(n)
    if n < 1:
        raise ValueError("n must be a positive integer")
    return 1 << (n - 1).bit_length()


def multiply_fft(
    a: Sequence[complex],
    b: Sequence[complex],
    *,
    backend: Literal["recursive", "iterative"] = "recursive",
) -> list[complex]:
    """Compute the padded linear product with the selected radix-2 backend."""
    if len(a) == 0 or len(b) == 0:
        raise ValueError("Coefficient vectors must be nonempty")
    if backend == "recursive":
        forward, inverse = fft_recursive, ifft_recursive
    elif backend == "iterative":
        forward, inverse = fft_iterative, ifft_iterative
    else:
        raise ValueError("FFT backend must be 'recursive' or 'iterative'")

    length = len(a) + len(b) - 1
    size = next_power_of_two(length)
    left = forward(list(a) + [0] * (size - len(a)))
    right = forward(list(b) + [0] * (size - len(b)))
    product = [x * y for x, y in zip(left, right, strict=True)]
    return inverse(product)[:length]
