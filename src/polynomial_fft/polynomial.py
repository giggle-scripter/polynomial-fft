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
    descending = reversed(coefficients)
    result = next(descending)
    for coefficient in descending:
        result = result * x + coefficient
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


def evaluate_at_points(
    coefficients: Sequence[complex], points: Sequence[complex]
) -> list[complex]:
    """Evaluate a nonempty coefficient vector at each of the supplied points."""
    if len(points) == 0:
        raise ValueError("Evaluation points must be nonempty")
    return [horner_evaluate(coefficients, point) for point in points]


def lagrange_interpolate(
    points: Sequence[complex], values: Sequence[complex]
) -> list[complex]:
    """Recover ascending-order coefficients from distinct points in quadratic time."""
    n = len(points)
    if n == 0 or n != len(values):
        raise ValueError("Points and values must have the same nonzero length")
    if len(set(points)) != n:
        raise ValueError("Interpolation points must be distinct")

    # Build P(x) = product of all (x - point) factors.
    nodal: list[complex] = [1]
    for point in points:
        nodal = multiply_naive(nodal, [-point, 1])

    coefficients: list[complex] = [0] * n
    for k, (point, value) in enumerate(zip(points, values, strict=True)):
        # Synthetic division by x - point, omitting the zero remainder.
        quotient: list[complex] = [0] * n
        quotient[-1] = nodal[-1]
        for j in range(n - 2, -1, -1):
            quotient[j] = nodal[j + 1] + point * quotient[j + 1]

        denominator = 1
        for j, other in enumerate(points):
            if j != k:
                denominator *= point - other

        scale = value / denominator
        for j, coefficient in enumerate(quotient):
            coefficients[j] += scale * coefficient
    return coefficients
