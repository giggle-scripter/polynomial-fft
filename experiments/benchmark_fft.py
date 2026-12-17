"""Compare direct DFT with both radix-2 FFT variants."""

from functools import partial

import numpy as np

from experiments._benchmark import run
from polynomial_fft.dft import dft
from polynomial_fft.fft_iterative import fft_iterative
from polynomial_fft.fft_recursive import fft_recursive

SIZES = tuple(1 << power for power in range(4, 12))
COMPLEX_DATA = (
    "Complex values with independent standard-normal real and imaginary parts"
)


def transform_cases(n: int, rng: np.random.Generator, *, include_direct: bool):
    values = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).tolist()
    operations = {}
    if include_direct:
        operations["direct"] = partial(dft, values)
    operations["recursive"] = partial(fft_recursive, values)
    operations["iterative"] = partial(fft_iterative, values)
    return {}, operations


if __name__ == "__main__":
    run(
        "benchmark_fft",
        "Direct DFT and radix-2 FFT",
        "Input length",
        SIZES,
        COMPLEX_DATA,
        partial(transform_cases, include_direct=True),
    )
