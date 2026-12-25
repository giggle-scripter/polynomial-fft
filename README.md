# Polynomials and the FFT

This university project follows Chapter 30 of *Introduction to Algorithms*, 3rd edition (CLRS). It implements polynomial arithmetic in coefficient and point-value form, the direct DFT and two sequential radix-2 FFTs, then measures numerical accuracy and runtime. [CLRS Chapter 30](https://www.cs.mcgill.ca/~akroit/math/compsci/Cormen%20Introduction%20to%20Algorithms.pdf#page=919)

## Algorithms and cost

| CLRS | Operation | Time | Extra storage including output |
| --- | --- | --- | --- |
| 30.1 | Coefficient addition | O(max(n, m)) | Θ(max(n, m)) |
| 30.1 | Horner evaluation | Θ(n) | Θ(1) |
| 30.1 | Evaluation at k points | Θ(nk) | Θ(k) |
| 30.1 | Lagrange interpolation at n distinct points | Θ(n²) | Θ(n) |
| 30.1 | Direct polynomial multiplication | Θ(nm) | Θ(n + m) |
| 30.2 | Direct DFT and IDFT | Θ(n²) | Θ(n) |
| 30.2 | Recursive FFT and IFFT | Θ(n log n) | Θ(n) peak |
| 30.3 | Bit-reversal copy, iterative FFT and IFFT | Θ(n log n) | Θ(n) |
| 30.3 | Sequential simulation of the forward FFT circuit with all stages retained | Θ(n log n) | Θ(n log n) |
| 30.2–30.3 | FFT polynomial multiplication | Θ(N log N) | Θ(N) |

Here n and m are input lengths and N is the least power of two at least n + m − 1. Logarithmic bounds describe growing inputs. The radix-2 transforms also handle length one. [Derivations and worked examples](docs/theory.md)

- Coefficients are ordered from degree zero upward. A vector of length n has degree-bound n, and its highest nonzero coefficient determines its degree. Use `[0]` for the zero polynomial. Input vectors must be nonempty.
- The CLRS forward exponent is positive and unscaled. The inverse exponent is negative, with division by n. The corresponding references are `n * np.fft.ifft(x)` and `np.fft.fft(x) / n`. Direct transforms accept any positive length. Radix-2 transforms require a power of two.
- `multiply_fft(a, b, backend="recursive")` is the default. Use `backend="iterative"` for the other backend. It pads internally and returns exactly n + m − 1 coefficients, including trailing zeros up to floating-point error. Public operations preserve their inputs.
- FFT results retain complex values. Floating-point roundoff can leave small residuals on either component. Use scale-appropriate tolerances. Direct multiplication of Python integers gives an exact reference, and the Lagrange implementation is intended for small examples with distinct points.

## Setup and test

Use Python 3.13 and run commands from the repository root. On Windows PowerShell, run the following commands.

```powershell
uv venv .venv --python 3.13 --seed
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt -e .
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

Use an existing Python 3.13 virtual environment if available. With the standard launcher, use `py -3.13 -m venv .venv` in place of the `uv` command. On Linux use `python3.13 -m venv .venv` and `source .venv/bin/activate`, then run the same install and check commands.

[Project report (PDF)](report/main.pdf) · [LaTeX source](report/main.tex)

The release suite contains 126 tests. The three saved timing experiments used [`fb4bd1d`](https://github.com/giggle-scripter/polynomial-fft/commit/fb4bd1dabd92b9d585e4f7669752e9b00eae44d9), before circuit simulation was added. With 4,096 coefficients per operand, recursive FFT multiplication took 88.2715 ms versus 4,258.1396 ms for direct multiplication (median of five runs, **48.24×** speedup).

## Reproduce the experiments

Run `python -m experiments.summarize` to inspect the saved data. For new measurements, use a separate output directory as below. To measure the original implementation, check out `fb4bd1d` in a separate worktree.

Run the following commands sequentially in the activated environment. The benchmarks measure one warm-up followed by five timed calls per algorithm and size. Timed calls include internal copies and, for FFT multiplication, padding through the final inverse and truncation. Input generation, CSV I/O, and plotting occur outside the timed interval.

```text
python -m experiments.numerical_accuracy --output-dir results/new
python -m experiments.benchmark_fft --output-dir results/new
python -m experiments.benchmark_multiplication --output-dir results/new
python -m experiments.benchmark_fft_variants --output-dir results/new
python -m experiments.summarize --output-dir results/new
```

Each of the four experiment commands accepts `--quick` for a small run in `results/smoke/`. Use `--plot-only` with any of the four to regenerate its PNG and PDF from the saved CSV. This command regenerates the multiplication figure.

```text
python -m experiments.benchmark_multiplication --plot-only
```

Use `--output-dir PATH` to read or write results elsewhere. The summary command accepts the same option and reads all four CSVs from that results directory.

## Files and scope

- `src/polynomial_fft/` contains the typed algorithm implementations. `tests/` includes known answers, cross-implementation comparisons, and input validation.
- `experiments/` contains the accuracy and timing scripts. Raw CSVs and per-run machine metadata are in [results/benchmarks/](results/benchmarks/), with PNGs and PDFs in [results/figures/](results/figures/).
- [Experimental results](docs/experiments.md) records measured errors, runtimes, and the limits of the comparison. The timing and crossover values describe the tested machine, input sizes, and Python implementation.
- [PROGRESS.md](PROGRESS.md) records M0–M11 and the original handoff.
- [Section 5.2](report/sections/efficient_implementation.tex) describes the circuit. Calling `trace_fft_circuit(range(8))` from `polynomial_fft.fft_iterative` returns the bit-reversed input, gates and outputs by stage, and final output. Its `work` counts 12 butterflies and its `depth` counts 3 stages. The simulation runs sequentially and is excluded from benchmarks.
