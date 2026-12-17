"""Measure transform, reconstruction, and polynomial multiplication errors."""

from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from experiments._common import (
    COLORS,
    SEED,
    PlotSeries,
    Row,
    experiment_options,
    plot_series,
    read_rows,
    save_rows,
)
from polynomial_fft.convolution import multiply_fft, next_power_of_two
from polynomial_fft.dft import dft
from polynomial_fft.fft_iterative import fft_iterative, ifft_iterative
from polynomial_fft.fft_recursive import fft_recursive, ifft_recursive
from polynomial_fft.polynomial import multiply_naive

NAME = "numerical_accuracy"
SIZES = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
REFERENCE_LIMIT = 512


def error_metrics(actual: ArrayLike, reference: ArrayLike) -> tuple[float, float | str]:
    expected = np.asarray(reference)
    difference = np.asarray(actual) - expected
    reference_norm = np.linalg.norm(expected)
    maximum = float(np.max(np.abs(difference)))
    relative = (
        float(np.linalg.norm(difference) / reference_norm) if reference_norm else "N/A"
    )
    return maximum, relative


def measure(sizes: tuple[int, ...]) -> list[Row]:
    rng = np.random.default_rng(SEED)
    rows: list[Row] = []
    for n in sizes:
        for data in ("real", "complex"):
            samples = rng.standard_normal(n)
            if data == "complex":
                samples = samples + 1j * rng.standard_normal(n)
            values = samples.tolist()
            reference = n * np.fft.ifft(samples)
            forward = [
                ("recursive", fft_recursive(values)),
                ("iterative", fft_iterative(values)),
            ]
            if n <= REFERENCE_LIMIT:
                forward.append(("direct", dft(values)))
            for algorithm, output in forward:
                rows.append(make_row("numpy", algorithm, data, n, n, output, reference))
            rows.append(
                make_row(
                    "round_trip",
                    "recursive",
                    data,
                    n,
                    n,
                    ifft_recursive(forward[0][1]),
                    samples,
                )
            )
            rows.append(
                make_row(
                    "round_trip",
                    "iterative",
                    data,
                    n,
                    n,
                    ifft_iterative(forward[1][1]),
                    samples,
                )
            )

        if n <= REFERENCE_LIMIT:
            for bound in (10, 1000):
                a = rng.integers(-bound, bound + 1, size=n).tolist()
                b = rng.integers(-bound, bound + 1, size=n // 2 + 1).tolist()
                expected = multiply_naive(a, b)
                padded = next_power_of_two(len(expected))
                for algorithm in ("recursive", "iterative"):
                    output = multiply_fft(a, b, backend=algorithm)
                    rows.append(
                        make_row(
                            "product",
                            algorithm,
                            f"integer_pm{bound}",
                            n,
                            padded,
                            output,
                            expected,
                            len(b),
                        )
                    )

    n = sizes[0]
    zero = [0] * n
    rows.append(make_row("numpy", "direct", "zero", n, n, dft(zero), zero))
    return rows


def make_row(
    comparison: str,
    algorithm: str,
    data: str,
    n: int,
    fft_size: int,
    actual: ArrayLike,
    reference: ArrayLike,
    second_input_size: int = 0,
) -> Row:
    maximum, relative = error_metrics(actual, reference)
    return {
        "comparison": comparison,
        "algorithm": algorithm,
        "data": data,
        "input_size": n,
        "second_input_size": second_input_size or "",
        "fft_size": fft_size,
        "max_abs_error": maximum,
        "relative_l2_error": relative,
    }


def plot(root: Path) -> None:
    rows = read_rows(root / "benchmarks" / f"{NAME}.csv")
    series: list[PlotSeries] = []
    for comparison, suffix, style in [
        ("numpy", "vs NumPy", "-"),
        ("round_trip", "round-trip", "--"),
    ]:
        for algorithm, name in [
            ("direct", "Direct DFT"),
            ("recursive", "Recursive FFT"),
            ("iterative", "Iterative FFT"),
        ]:
            points = sorted(
                (int(row["input_size"]), float(row["max_abs_error"]))
                for row in rows
                if row["comparison"] == comparison
                and row["algorithm"] == algorithm
                and row["data"] == "complex"
                and float(row["max_abs_error"]) > 0
            )
            if points:
                x, y = zip(*points, strict=True)
                series.append(
                    (f"{name} {suffix}", COLORS[algorithm], style, list(x), list(y))
                )

    plot_series(
        root / "figures" / NAME,
        series,
        title="Transform error on complex inputs",
        x_label="Input length",
        y_label="Maximum absolute error",
    )


if __name__ == "__main__":
    options = experiment_options(__doc__)
    if not options.plot_only:
        sizes = SIZES[:2] if options.quick else SIZES
        save_rows(options.output_dir / "benchmarks" / f"{NAME}.csv", measure(sizes))
    plot(options.output_dir)
