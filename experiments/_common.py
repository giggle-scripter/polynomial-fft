"""Shared CSV and plotting utilities for the experiments."""

import csv
from argparse import ArgumentParser, Namespace
from pathlib import Path

SEED = 42
RESULTS = Path(__file__).resolve().parents[1] / "results"
COLORS = {
    "direct": "#566574",
    "naive": "#566574",
    "recursive": "#0072B2",
    "iterative": "#D55E00",
}
type Row = dict[str, str | int | float]
type PlotSeries = tuple[str, str, str, list[int], list[float]]


def experiment_options(description: str) -> Namespace:
    parser = ArgumentParser(description=description)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="Measure a small smoke run")
    mode.add_argument("--plot-only", action="store_true", help="Plot the existing CSV")
    parser.add_argument(
        "--output-dir", type=Path, help="Override the results directory"
    )
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = RESULTS / "smoke" if args.quick else RESULTS
    return args


def save_rows(path: Path, rows: list[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def plot_series(
    path: Path,
    series: list[PlotSeries],
    *,
    title: str,
    x_label: str,
    y_label: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 4.6), layout="constrained")
    for label, color, style, x, y in series:
        ax.plot(
            x, y, label=label, color=color, linestyle=style, marker="o", markersize=3.5
        )
    sizes = sorted({size for _, _, _, x, _ in series for size in x})
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    labels = [f"{size:,}".replace(",", "\u202f") for size in sizes]
    ax.set_xticks(sizes, labels)
    ax.set(title=title, xlabel=x_label, ylabel=y_label)
    ax.grid(which="major", color="0.88")
    ax.legend(frameon=False, fontsize="small")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=180)
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})
    plt.close(fig)
