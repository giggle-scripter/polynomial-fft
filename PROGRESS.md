# Project progress and handoff

M0–M11 cover the sequential algorithms in CLRS Chapter 30, correctness, numerical accuracy, and runtime experiments. The private repository uses branch `main`. [giggle-scripter/polynomial-fft](https://github.com/giggle-scripter/polynomial-fft)

## Milestones

| Milestone | Commit | Verification and decisions |
| --- | --- | --- |
| M0 | `297f0e5 chore: initialize project` | Verified the existing Python 3.13.13 environment and pushed the skeleton before implementation. Pip check, 1 test, and both Ruff checks passed. |
| M1 | `9863c63 feat: implement polynomial operations` | Ascending coefficient arithmetic and Horner evaluation. 19 tests passed. |
| M2 | `b7bf780 feat: implement point-value representation and interpolation` | Quadratic Lagrange interpolation by synthetic division, with pointwise arithmetic in tests and theory notes. 30 tests passed. |
| M3 | `41f7ebf feat: implement DFT and inverse DFT` | Periodic root lookup, the CLRS signs, and roots-of-unity identities. 46 tests passed. |
| M4 | `042c8f1 feat: implement recursive FFT and IFFT` | Even/odd recursion and inverse normalization. Documented peak and cumulative allocation. 58 tests passed. |
| M5 | `3b89b4a feat: implement FFT-based polynomial multiplication` | Padded linear convolution with retained output length and complex values. Verified circular wraparound without padding. 77 tests passed. |
| M6 | `2678b2c feat: implement bit-reversal permutation` | Fixed-width reversal and permutation checked through length 16. 93 tests passed. |
| M7 | `6852e84 feat: implement iterative FFT and IFFT` | In-place butterfly stages on a working copy and an eight-point walkthrough. 107 tests passed. |
| M8 | `37eaa72 feat: integrate iterative FFT into polynomial multiplication` | Both backends share padding and output logic. Recursive remains the default. 115 tests passed. |
| M9 | `6ec9c23 test: validate correctness and numerical accuracy` | Recorded 109 accuracy rows and produced the accuracy figure. Zero reference norm is marked N/A. 116 tests passed. |
| M10 | `6ace501 experiment: benchmark FFT and polynomial multiplication` | Recorded 365 raw timings from three groups with metadata. Added PNG/PDF figures and a CSV summary command. 116 tests passed. |
| M11 | `docs: finalize project and experimental results` | 117 tests and both Ruff checks passed. All four smoke runs passed, the CSVs and metadata were validated, and all eight figures were reproduced byte-for-byte. |

## Artifacts and limits

- [README.md](README.md) gives setup, checks, and reproduction commands. [Theory notes](docs/theory.md) cover conventions, cost, and worked examples.
- [Raw CSVs and metadata](results/benchmarks/) and [figures](results/figures/) support the [experimental notes](docs/experiments.md). Run `python -m experiments.summarize` for all median, speedup, and error tables.
- FFT arithmetic keeps complex floating-point output. The benchmarks describe one machine and show between-group and within-run timing variation. Testing covered the existing Windows Python 3.13 environment.

## Handoff

- Add the parallel FFT circuit to the theory section of the report. The CLRS circuit permutes inputs by bit reversal and performs log₂(n) stages of n/2 independent butterflies, for Θ(n log n) work and Θ(log n) depth.
- Review the paper provided by the instructor and investigate FFT applications in Deep Learning and LLMs.
- Write the Vietnamese LaTeX report using the existing skeleton and the recorded results.
