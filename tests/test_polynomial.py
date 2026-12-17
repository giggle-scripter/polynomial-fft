"""Tests for coefficient-form polynomial operations."""

from importlib import import_module

import pytest

from polynomial_fft.polynomial import add_polynomials, horner_evaluate, multiply_naive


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
