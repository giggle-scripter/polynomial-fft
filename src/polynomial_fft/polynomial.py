"""Polynomial operations for coefficients in ascending order of degree."""

from collections.abc import Sequence


def horner_evaluate(coefficients: Sequence[complex], x: complex) -> complex:
    """Evaluate ascending-order coefficients at x using Horner's method."""
    raise NotImplementedError


def multiply_naive(a: Sequence[complex], b: Sequence[complex]) -> list[complex]:
    """Multiply two polynomials directly and return ascending-order coefficients."""
    raise NotImplementedError
