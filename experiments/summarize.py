"""Print Markdown tables of benchmark medians, speedups, and accuracy maxima."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

from experiments._benchmark import medians
from experiments._common import RESULTS, read_rows


def summarize_runtime(directory: Path, name: str, algorithms: tuple[str, ...]) -> None:
    timings = medians(read_rows(directory / f"{name}.csv"))
    baseline, *alternatives = algorithms
    headers = [f"{algorithm} (ms)" for algorithm in algorithms]
    headers += [f"{baseline}/{algorithm}" for algorithm in alternatives]
    print(f"### {name}\n\n| Input length | " + " | ".join(headers) + " |")
    print("| ---: | " + " | ".join(["---:"] * len(headers)) + " |")
    sizes = sorted({n for samples in timings.values() for n in samples})
    for n in sizes:
        runtime = {algorithm: timings[algorithm].get(n) for algorithm in algorithms}
        cells = [
            f"{value:.4f}" if value is not None else "—" for value in runtime.values()
        ]
        base_time = runtime[baseline]
        for algorithm in alternatives:
            value = runtime[algorithm]
            cells.append(
                f"{base_time / value:.2f}x" if base_time is not None and value else "—"
            )
        print(f"| {n} | " + " | ".join(cells) + " |")
    print()


def summarize_accuracy(directory: Path) -> None:
    groups = defaultdict(list)
    for row in read_rows(directory / "numerical_accuracy.csv"):
        groups[row["comparison"], row["algorithm"], row["data"]].append(row)
    print("### Numerical accuracy\n")
    print(
        "| Comparison | Algorithm | Data | Worst absolute error | n at worst | Worst relative L2 |"
    )
    print("| --- | --- | --- | ---: | ---: | ---: |")
    for (comparison, algorithm, data), rows in sorted(groups.items()):
        worst = max(rows, key=lambda row: float(row["max_abs_error"]))
        relative = max(
            (
                float(row["relative_l2_error"])
                for row in rows
                if row["relative_l2_error"] != "N/A"
            ),
            default=None,
        )
        relative_text = f"{relative:.3e}" if relative is not None else "N/A"
        print(
            f"| {comparison} | {algorithm} | {data} | {float(worst['max_abs_error']):.3e} | "
            f"{worst['input_size']} | {relative_text} |"
        )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    benchmarks = parser.parse_args().output_dir / "benchmarks"
    summarize_runtime(benchmarks, "benchmark_fft", ("direct", "recursive", "iterative"))
    summarize_runtime(
        benchmarks, "benchmark_multiplication", ("naive", "recursive", "iterative")
    )
    summarize_runtime(benchmarks, "benchmark_fft_variants", ("recursive", "iterative"))
    summarize_accuracy(benchmarks)
