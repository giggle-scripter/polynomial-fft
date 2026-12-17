"""Direct discrete Fourier transforms using the CLRS sign convention."""

from cmath import exp
from collections.abc import Sequence
from math import tau


def _direct_transform(values: Sequence[complex], sign: int) -> list[complex]:
    n = len(values)
    if n == 0:
        raise ValueError("Transform input must be nonempty")
    roots = [exp(sign * 1j * tau * k / n) for k in range(n)]
    return [
        sum(value * roots[(j * k) % n] for j, value in enumerate(values))
        for k in range(n)
    ]


def dft(values: Sequence[complex]) -> list[complex]:
    """Evaluate the coefficient vector at the roots of unity in quadratic time."""
    return _direct_transform(values, 1)


def idft(values: Sequence[complex]) -> list[complex]:
    """Recover the coefficients using the negative exponent and 1/n scaling."""
    return [value / len(values) for value in _direct_transform(values, -1)]
