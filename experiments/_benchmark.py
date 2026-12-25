"""Timing and reporting shared by the three runtime experiments."""

import json
import platform
import subprocess
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from experiments._common import (
    COLORS,
    RESULTS,
    SEED,
    PlotSeries,
    Row,
    experiment_options,
    plot_series,
    read_rows,
    save_rows,
)

REPETITIONS = 5
ALGORITHM_NAMES = {
    "direct": "Direct DFT",
    "naive": "Naive multiplication",
    "recursive": "Recursive FFT",
    "iterative": "Iterative FFT",
}
type CaseBuilder = Callable[
    [int, np.random.Generator], tuple[dict[str, int], dict[str, Callable[[], object]]]
]


def measure(sizes: tuple[int, ...], cases: CaseBuilder, repetitions: int) -> list[Row]:
    rng = np.random.default_rng(SEED)
    rows: list[Row] = []
    for n in sizes:
        dimensions, operations = cases(n, rng)
        for algorithm, operation in operations.items():
            operation()  # Warm up this algorithm on this input.
            for repetition in range(1, repetitions + 1):
                start = perf_counter_ns()
                result = operation()
                elapsed = perf_counter_ns() - start
                del result
                rows.append(
                    {
                        "algorithm": algorithm,
                        "input_size": n,
                        "repetition": repetition,
                        "runtime_ms": elapsed / 1_000_000,
                        **dimensions,
                    }
                )
    return rows


def medians(rows: list[dict[str, str]]) -> dict[str, dict[int, float]]:
    groups = defaultdict(list)
    for row in rows:
        key = (row["algorithm"], int(row["input_size"]))
        groups[key].append(float(row["runtime_ms"]))
    result: dict[str, dict[int, float]] = {}
    for (algorithm, size), timings in groups.items():
        result.setdefault(algorithm, {})[size] = median(timings)
    return result


def cpu_name() -> str:
    if platform.system() == "Windows":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()

    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                return value.strip()
    return platform.processor() or platform.machine()


def record_metadata(
    directory: Path,
    name: str,
    rows: list[Row],
    repetitions: int,
    input_data: str,
    measured_at: str,
) -> None:
    path = directory / "metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    commit = None
    if (RESULTS.parent / ".git").exists():
        try:
            commit = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=RESULTS.parent,
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip() or None
        except FileNotFoundError:
            pass  # Git is optional for running benchmarks.
    sizes: dict[str, set[int]] = defaultdict(set)
    for row in rows:
        sizes[str(row["algorithm"])].add(int(row["input_size"]))
    metadata[name] = {
        "measured_at_utc": measured_at,
        "implementation_commit": commit,
        "cpu": cpu_name(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "seed": SEED,
        "warmups": 1,
        "repetitions": repetitions,
        "input_data": input_data,
        "sizes_per_algorithm": {
            algorithm: sorted(values) for algorithm, values in sizes.items()
        },
    }
    path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def plot_benchmark(root: Path, name: str, title: str, x_label: str) -> None:
    runtimes = medians(read_rows(root / "benchmarks" / f"{name}.csv"))
    series: list[PlotSeries] = []
    for algorithm, sizes in runtimes.items():
        label = ALGORITHM_NAMES[algorithm]
        if name == "benchmark_multiplication" and algorithm in (
            "recursive",
            "iterative",
        ):
            label += " multiplication"
        x = sorted(sizes)
        series.append((label, COLORS[algorithm], "-", x, [sizes[size] for size in x]))
    plot_series(
        root / "figures" / name,
        series,
        title=title,
        x_label=x_label,
        y_label="Median runtime (ms)",
    )


def run(
    name: str,
    title: str,
    x_label: str,
    sizes: tuple[int, ...],
    input_data: str,
    cases: CaseBuilder,
) -> None:
    options = experiment_options(title)
    if not options.plot_only:
        repetitions = 2 if options.quick else REPETITIONS
        measured_at = datetime.now(UTC).isoformat(timespec="seconds")
        rows = measure(sizes[:2] if options.quick else sizes, cases, repetitions)
        directory = options.output_dir / "benchmarks"
        save_rows(directory / f"{name}.csv", rows)
        record_metadata(directory, name, rows, repetitions, input_data, measured_at)
    plot_benchmark(options.output_dir, name, title, x_label)
