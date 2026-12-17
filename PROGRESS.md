# Project progress and handoff

The current scope is the sequential algorithms in CLRS Chapter 30, correctness, numerical accuracy, and runtime experiments.

Repository: [giggle-scripter/polynomial-fft](https://github.com/giggle-scripter/polynomial-fft) (private). Local branch: `main`.

## Milestones

| Milestone | Commit message | Status and verification |
| --- | --- | --- |
| M0 | `chore: initialize project` | Skeleton commit 297f0e5 verified on origin/main. Python 3.13.13, pip check, 1 pytest test, and both Ruff checks pass. |
1Implemented coefficient arithmetic and Horner evaluation, with fixed-length products. 19 passed in pytest. Ruff lint and format pass.2
1Added point evaluation and quadratic Lagrange interpolation using synthetic division. Pointwise arithmetic is demonstrated by tests and the theory example. 30 passed in pytest. Ruff lint and format pass.2
1Implemented direct DFT and IDFT with periodic root lookup and the CLRS sign convention. Tested three roots-of-unity lemmas. 46 passed in pytest. Ruff lint and format pass.2
1Implemented the even/odd recursion and one-pass inverse normalization. Documented peak and cumulative allocation. 58 passed in pytest. Ruff lint and format pass.2
1Implemented padded linear convolution with recursive transforms, preserving complex values and output length. Verified circular aliasing without padding. 77 passed in pytest. Ruff lint and format pass.2
1Implemented fixed-width bit reversal and the working copy permutation. Checked exact mappings and that applying the permutation twice recovers the input. 93 passed in pytest. Ruff lint and format pass.2
1Implemented in-place butterflies on a working copy, checked both transform directions, and recorded the n=8 stages. 107 passed in pytest. Ruff lint and format pass.2
1Both multiplication backends share padding and interpolation. Retained recursive as the default to preserve the M5 API. 115 passed in pytest. Ruff lint and format pass.2
1Verified DFT linearity and measured forward, round-trip, and product errors. CSV and PNG/PDF in results; zero reference norm is marked N/A. 116 passed in pytest. Ruff lint and format pass.2
1Measured three runtime groups sequentially and saved raw repetitions, machine metadata, and three PNG/PDF figures. Added a CSV-based median, speedup, and accuracy summary. 116 passed in pytest. Ruff lint and format pass.2
| M11 | `docs: finalize project and experimental results` | Pending |

## Environment and next step

Use the existing editable installation in the Windows `.venv`. The existing Git Credential Manager session authenticated the repository creation. The official small CSVs, metadata, PNGs, and PDFs are eligible for version control.

Next: M11.

The parallel FFT circuit is reserved for the theory handoff. In the CLRS circuit model, bit reversal feeds log₂(n) stages of n/2 independent butterflies. The work is Θ(n log n) and the depth is Θ(log n).
