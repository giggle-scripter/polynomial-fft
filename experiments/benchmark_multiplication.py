"""Time direct and FFT-based multiplication on equal-length polynomials."""

from functools import partial

import numpy as np

from experiments._benchmark import run
from polynomial_fft.convolution import multiply_fft, next_power_of_two
from polynomial_fft.polynomial import multiply_naive

SIZES = tuple(1 << power for power in range(4, 14))
NAIVE_LIMIT = 4096


def multiplication_cases(n: int, rng: np.random.Generator):
    a = rng.integers(-100, 101, size=n).tolist()
    b = rng.integers(-100, 101, size=n).tolist()
    operations = {}
    if n <= NAIVE_LIMIT:
        operations["naive"] = partial(multiply_naive, a, b)
    operations["recursive"] = partial(multiply_fft, a, b, backend="recursive")
    operations["iterative"] = partial(multiply_fft, a, b, backend="iterative")
    length = 2 * n - 1
    return {"output_size": length, "fft_size": next_power_of_two(length)}, operations


if __name__ == "__main__":
    run(
        "benchmark_multiplication",
        "Polynomial multiplication",
        "Coefficients per operand",
        SIZES,
        "Uniform integer coefficients in [-100, 100]",
        multiplication_cases,
    )
