"""Compare the two radix-2 FFT variants at larger sizes."""

from functools import partial

from experiments._benchmark import run
from experiments.benchmark_fft import COMPLEX_DATA, transform_cases

SIZES = tuple(1 << power for power in range(8, 18))


if __name__ == "__main__":
    run(
        "benchmark_fft_variants",
        "Recursive and iterative FFT at larger sizes",
        "Input length",
        SIZES,
        COMPLEX_DATA,
        partial(transform_cases, include_direct=False),
    )
