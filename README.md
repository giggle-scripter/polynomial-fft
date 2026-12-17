# Polynomials and the FFT

This university project follows Chapter 30 of *Introduction to Algorithms*, 3rd Edition (CLRS). It studies how coefficient and point-value representations lead to FFT-based polynomial multiplication, with an emphasis on mathematical correctness, readable implementations, reproducible experiments, and a Vietnamese academic report.

## Current status

M0 sets up the installable Python package, typed algorithm interfaces, an import smoke test, experiment placeholders, and the LaTeX report skeleton. Algorithm implementations, correctness tests, measurements, and report content are planned for M1–M9. See [PROGRESS.md](PROGRESS.md) for the roadmap and handoff.

## Project structure

```text
polynomial-fft/
├── .venv/                    # Local Python 3.13 environment
├── .gitignore
├── README.md
├── PROGRESS.md
├── pyproject.toml
├── requirements.txt          # Pinned runtime environment
├── requirements-dev.txt      # Pinned runtime and development environment
├── src/polynomial_fft/       # Polynomial, DFT, FFT, and convolution interfaces
├── tests/                    # Import smoke test and future test modules
├── experiments/              # Benchmark, accuracy, and spectral demo placeholders
├── results/
│   ├── benchmarks/           # Raw CSV data will go here
│   └── figures/              # Generated PNG and PDF figures will go here
├── docs/                     # Theory outline and references
└── report/                   # XeLaTeX entry point, bibliography, and section files
```

## Setup and checks

Install Python 3.13 and run the commands below from the project root. NumPy and Matplotlib are runtime dependencies. The development requirements also install pytest and Ruff. For a runtime-only install, use `requirements.txt` in the installation command.

If the commands below cannot find Python 3.13 and you have `uv`, create the environment with `uv venv .venv --python 3.13 --seed` and continue with the installation command for your platform.

### Windows PowerShell

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt -e .
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
```

### Linux

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt -e .
.venv/bin/python -m pytest
.venv/bin/python -m ruff check .
```

## Planned algorithms

| CLRS section | Planned work |
| --- | --- |
| 30.1 | Coefficient and point-value representations, Horner evaluation, and direct polynomial multiplication |
| 30.2 | Direct DFT and inverse DFT, recursive radix-2 FFT and inverse FFT, and FFT-based polynomial multiplication |
| 30.3 | Bit-reversal permutation, iterative butterfly stages, and iterative forward and inverse FFT |

### Mathematical conventions

- Store polynomial coefficients in ascending degree order. For example, `[2, 3, 5]` represents `2 + 3x + 5x²`.
- Follow CLRS for the DFT. The forward transform uses `exp(+2πijk/n)` and is unscaled. The inverse uses `exp(-2πijk/n)` and divides the sum by `n`.
- Require a nonempty input of power-of-two length for radix-2 FFT and inverse FFT.
- Handle zero-padding inside `multiply_fft`. For nonempty inputs of lengths `m` and `n`, pad to a power of two of at least `m + n - 1` and return the first `m + n - 1` coefficients.
- Use NumPy FFT only as a reference. With `norm="forward"`, `numpy.fft.ifft` gives the CLRS forward transform and `numpy.fft.fft` gives its inverse. [NumPy FFT conventions](https://numpy.org/doc/stable/reference/routines.fft.html)
- Compare floating-point results with absolute and relative tolerances appropriate to the input scale and transform length.

## Planned experiments

1. Compare the direct DFT with the recursive and iterative FFTs in `benchmark_fft.py`.
2. Compare naive and FFT-based polynomial multiplication in `benchmark_multiplication.py`.
3. Compare the two FFT variants at larger input sizes in `benchmark_fft_variants.py`.
4. Measure reference agreement and reconstruction error in `numerical_accuracy.py`.
5. Demonstrate optional 2D Fourier-domain image processing inspired by spectral pooling in `spectral_demo.py`.

Use random seed `42`, power-of-two input sizes, and five timed repetitions per configuration. Report the median elapsed time. Time only algorithm execution, with input generation and plotting outside the timed interval. Save raw benchmark measurements as CSV in `results/benchmarks/` and figures as PNG and PDF in `results/figures/`.

## Build the report

Use a TeX distribution with XeLaTeX, BibTeX, Vietnamese Babel support, and Latin Modern fonts. Run these commands from the project root on Windows or Linux.

```text
cd report
xelatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

The report entry point is `report/main.tex`. The build produces `report/main.pdf`.

## References

- Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest, and Clifford Stein. *Introduction to Algorithms*, 3rd ed., Chapter 30, 2009. [CLRS](https://www.cs.mcgill.ca/~akroit/math/compsci/Cormen%20Introduction%20to%20Algorithms.pdf)
- Oren Rippel, Jasper Snoek, and Ryan P. Adams. *Spectral Representations for Convolutional Neural Networks*, 2015. [arXiv:1506.03767](https://arxiv.org/abs/1506.03767)
