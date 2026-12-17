"""Tests for coefficient-form polynomial operations."""

from collections import deque
from importlib import import_module

import pytest

from polynomial_fft.polynomial import (
    add_polynomials,
    evaluate_at_points,
    horner_evaluate,
    lagrange_interpolate,
    multiply_naive,
)


def test_package_imports() -> None:
    import_module("polynomial_fft")


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ([1, -2, 3], [-4, 2], [-3, 0, 3]),
        ([0], [2, 0], [2, 0]),
        ([1j], [0.5], [0.5 + 1j]),
    ],
)
def test_add_polynomials(a, b, expected):
    assert add_polynomials(a, b) == expected
    assert add_polynomials(b, a) == expected


@pytest.mark.parametrize(
    ("coefficients", "x", "expected"),
    [([1, -2, 3], 2, 9), ([-3], 5, -3), ([0], 1j, 0), ([0.5, 1j], 2j, -1.5)],
)
def test_horner_evaluate(coefficients, x, expected):
    assert horner_evaluate(coefficients, x) == expected


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ([1, -2, 3], [-4, 2], [-4, 10, -16, 6]),
        ([0], [5, 6], [0, 0]),
        ([2], [-3], [-6]),
        ([1j, 0.5], [2j, 0], [-2, 1j, 0]),
    ],
)
def test_multiply_naive(a, b, expected):
    assert multiply_naive(a, b) == expected
    assert multiply_naive(b, a) == expected


@pytest.mark.parametrize("operation", [add_polynomials, multiply_naive])
@pytest.mark.parametrize(("a", "b"), [([], [1]), ([1], []), ([], [])])
def test_binary_operations_reject_empty_vectors(operation, a, b):
    with pytest.raises(ValueError, match="nonempty"):
        operation(a, b)


def test_horner_rejects_empty_vector():
    with pytest.raises(ValueError, match="nonempty"):
        horner_evaluate([], 1)


@pytest.mark.parametrize(
    ("coefficients", "points"),
    [
        ([6], [2]),
        ([1, -2], [-1, 3]),
        ([0, 0, 0], [0, 2, 5]),
        ([1, -1, 1, 2], [-2, 0, 1, 3]),
        ([0.5j, 1, 2j], [-1j, 0, 1j]),
    ],
)
def test_interpolation_round_trip(coefficients, points):
    values = evaluate_at_points(coefficients, points)
    assert lagrange_interpolate(points, values) == pytest.approx(coefficients)


def test_pointwise_arithmetic_and_why_two_points_are_insufficient():
    a, b = [1, 1], [2, -1]
    points = [0, 1, 2]
    a_values = evaluate_at_points(a, points)
    b_values = evaluate_at_points(b, points)
    sums = [x + y for x, y in zip(a_values, b_values, strict=True)]
    products = [x * y for x, y in zip(a_values, b_values, strict=True)]
    assert sums == evaluate_at_points(add_polynomials(a, b), points)
    assert products == [2, 2, 0]
    assert lagrange_interpolate(points, products) == pytest.approx(multiply_naive(a, b))
    assert lagrange_interpolate(points[:2], products[:2]) == pytest.approx([2, 0])
    assert horner_evaluate([2, 0], 2) != products[2]


@pytest.mark.parametrize(
    ("points", "values", "message"),
    [([], [], "nonzero length"), ([0, 1], [1], "same"), ([1, 1.0], [1, 2], "distinct")],
)
def test_interpolation_rejects_invalid_inputs(points, values, message):
    with pytest.raises(ValueError, match=message):
        lagrange_interpolate(points, values)


@pytest.mark.parametrize(("coefficients", "points"), [([], [0]), ([1], [])])
def test_evaluate_at_points_rejects_empty_inputs(coefficients, points):
    with pytest.raises(ValueError, match="nonempty"):
        evaluate_at_points(coefficients, points)


def test_horner_on_deque():
    coefficients = deque([1, -2, 3])
    assert horner_evaluate(coefficients, 2) == 9
    assert list(coefficients) == [1, -2, 3]
