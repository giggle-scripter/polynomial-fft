# Theory outline

The outline follows Chapter 30 of the 3rd edition of *Introduction to Algorithms*. Detailed explanations and proofs are scheduled for the corresponding implementation milestones.

## 30.1 Representing polynomials

- Coefficient form in ascending degree order and point-value form.
- Uniqueness of interpolation and conversion between representations.
- Horner evaluation and the cost of evaluating a polynomial at multiple points.
- Direct coefficient multiplication and pointwise multiplication in point-value form.

## 30.2 The DFT and FFT

- Complex roots of unity and their role in evaluation and interpolation.
- Forward DFT with a positive exponent and inverse DFT with a negative exponent and `1/n` scaling.
- Even/odd decomposition, radix-2 recursion, and asymptotic cost.
- FFT-based polynomial multiplication via padding, transformation, pointwise products, and inverse transformation.

## 30.3 Efficient FFT implementations

- Recursive traversal order and bit-reversal permutation.
- Iterative stages, twiddle factors, and butterfly operations.
- Runtime and memory considerations for the recursive and iterative FFT.
- Interpreting the butterfly diagram as a data-flow network.
