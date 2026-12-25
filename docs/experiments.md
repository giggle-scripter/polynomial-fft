# Experimental results

## Setup

The three timing runs started on December 18, 2026 between 01:44 and 01:45 in UTC+7. They used a Windows 11 machine with an Intel Core i7-13620H, Python 3.13.13, and NumPy 2.5.5. The algorithm revision at measurement was [`fb4bd1d`](https://github.com/giggle-scripter/polynomial-fft/commit/fb4bd1dabd92b9d585e4f7669752e9b00eae44d9), before circuit simulation was added. The runs were sequential and used seed 42, one warm-up, and five timed repetitions per configuration. Each row in a runtime CSV is an individual timed call. [Per-run metadata](../results/benchmarks/metadata.json)

Timing used `time.perf_counter_ns()`. At each size in a run, all algorithms used the same pregenerated input. The transform runs used complex standard-normal inputs. The multiplication run used two equal-length vectors with uniform integer coefficients in [−100, 100]. Timings include internal copying, including the iterative bit-reversal pass. The multiplication timings include padding, both forward transforms, pointwise multiplication, inverse transformation, and output truncation. The `fft_size` column describes the padded length available to the FFT backends in that configuration.

## Correctness and accuracy

The unit tests cover known answers, roots-of-unity identities, DFT linearity, round trips, comparisons against direct transforms and NumPy, padding and circular wraparound, both multiplication backends, and invalid inputs.

The experiment measures the maximum magnitude of the error and the L2 norm of the error divided by the L2 norm of the reference. The zero-vector case records absolute error zero and relative error `N/A`. The direct DFT and direct polynomial product references are capped at size 512. Product operands have lengths n and n/2 + 1. [Accuracy CSV](../results/benchmarks/numerical_accuracy.csv) · [Figure](../results/figures/numerical_accuracy.pdf)

| Comparison | Data | n at largest absolute error | Maximum absolute error | Maximum relative L2 in the sweep |
| --- | --- | ---: | ---: | ---: |
| Direct DFT vs NumPy | Complex normal | 512 | 9.335 × 10⁻¹⁴ | 8.472 × 10⁻¹⁶ |
| FFT vs NumPy, both backends | Complex normal | 4,096 | 1.237 × 10⁻¹¹ | 2.930 × 10⁻¹⁴ |
| FFT round trip, both backends | Complex normal | 4,096 | 3.344 × 10⁻¹³ | 4.844 × 10⁻¹⁴ |
| FFT round trip, both backends | Real normal | 4,096 | 2.354 × 10⁻¹³ | 4.913 × 10⁻¹⁴ |
| FFT product vs direct, both backends | Integers in [−10, 10] | 512 | 3.551 × 10⁻¹¹ | 2.170 × 10⁻¹⁴ |
| FFT product vs direct, both backends | Integers in [−1000, 1000] | 512 | 3.711 × 10⁻⁷ | 2.190 × 10⁻¹⁴ |

Both FFT variants produced the same measured error series for this dataset. The figure shows the direct DFT and the recursive FFT series, and the CSV includes each implementation. The complex round-trip maximum drops from 1,024 to 2,048 before rising at 4,096. The larger integer coefficients produced larger absolute errors while relative L2 error stayed on the same scale. The sweep covers these specific inputs and gives no general bound for rounding integer products. General-point Lagrange interpolation can also be sensitive to point spacing and coefficient magnitude.

## Runtime and speedups

Speedups divide two medians at the same input size within a group. The full tables come from `python -m experiments.summarize`, which also prints the accuracy maxima.

| Experiment | n | Direct or naive (ms) | Recursive (ms) | Iterative (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: | --- |
| Direct DFT vs FFT | 2,048 | 587.2813 | 3.1498 | 4.3029 | 186.45× and 136.48× vs direct |
| Polynomial multiplication | 16 | 0.0211 | 0.1175 | 0.1238 | 0.18× and 0.17× vs naive |
| Polynomial multiplication | 128 | 2.0739 | 1.7624 | 1.4561 | 1.18× and 1.42× vs naive |
| Polynomial multiplication | 4,096 | 4,258.1396 | 88.2715 | 124.3829 | 48.24× and 34.23× vs naive |
| FFT variants at larger sizes | 131,072 | — | 583.4092 | 928.2446 | Iterative took 1.59× as long |

- **Direct DFT vs FFT.** All three algorithms ran from length 16 to 2,048. The direct transform became markedly more expensive as n increased, consistent with the quadratic and n log n operation counts. Individual timings show substantial variation. At n = 256 the iterative median was slightly lower than the recursive median in this run. Treat the measured speedups as observations of this run. [CSV](../results/benchmarks/benchmark_fft.csv) · [Figure](../results/figures/benchmark_fft.pdf)
- **Polynomial multiplication.** The first measured crossover for both FFT backends is n = 128. The direct method leads through n = 64, where padding and three transforms contribute overhead for the FFT workflows. At n = 8,192 only the FFT backends were timed to limit the quadratic baseline's runtime. [CSV](../results/benchmarks/benchmark_multiplication.csv) · [Figure](../results/figures/benchmark_multiplication.pdf)
- **FFT variants.** Recursive had the lower median at each tested size in the separate 256–131,072 sweep. This run includes the iterative variant's fixed-width bit-reversal pass, whose cost contributes to total runtime. The experiments do not isolate that cost or attribute the timing difference to it alone. [CSV](../results/benchmarks/benchmark_fft_variants.csv) · [Figure](../results/figures/benchmark_fft_variants.pdf)

The design uses one host, one seed, and five timed calls per configuration. Runs can move with background load and CPU state. Compare timings within each group and treat the crossover as a point on the tested size grid. Asymptotic bounds follow from the algorithms' operation counts.
