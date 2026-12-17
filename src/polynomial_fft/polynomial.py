"""Polynomial operations for coefficients in ascending order of degree."""

from collections.abc import Sequence
from itertools import zip_longest


def add_polynomials(a: Sequence[complex], b: Sequence[complex]) -> list[complex]:
    """Add coefficients in O(max(len(a), len(b))) time."""
    if len(a) == 0 or len(b) == 0:
        raise ValueError("Coefficient vectors must be nonempty")
    return [left + right for left, right in zip_longest(a, b, fillvalue=0)]


def horner_evaluate(coefficients: Sequence[complex], x: complex) -> complex:
    """Evaluate ascending-order coefficients at x in linear time."""
    if len(coefficients) == 0:
        raise ValueError("Coefficient vectors must be nonempty")
    result = coefficients[-1]
    for index in range(len(coefficients) - 2, -1, -1):
        result = result * x + coefficients[index]
    return result


def multiply_naive(a: Sequence[complex], b: Sequence[complex]) -> list[complex]:
    """Multiply directly in Θ(len(a) * len(b)) time, retaining trailing zeros."""
    if len(a) == 0 or len(b) == 0:
        raise ValueError("Coefficient vectors must be nonempty")
    product: list[complex] = [0] * (len(a) + len(b) - 1)
    for i, left in enumerate(a):
        for j, right in enumerate(b):
            product[i + j] += left * right
    return product
