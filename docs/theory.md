# Polynomials and the FFT

## 30.1 Representing polynomials

A vector of n coefficients stores powers in ascending order and has degree-bound n. The highest nonzero coefficient determines the degree, which is at most n − 1. Addition takes O(max(n, m)) time. Horner's method takes Θ(n) time per evaluation. Direct multiplication accumulates each pair of coefficients at index i + j in Θ(nm) time.

Point-value form represents a polynomial of degree-bound n by n pairs with distinct abscissae. Evaluating at k points by Horner's method takes Θ(nk) time. Values can then be added or multiplied pairwise on the common set of points.

The Lagrange implementation constructs the nodal polynomial P(x) as the product of all factors (x − xⱼ). For each xₖ it uses synthetic division to form P(x)/(x − xₖ), then weights its coefficients by yₖ divided by the product of all differences (xₖ − xⱼ) for j ≠ k. Constructing P and accumulating all weights both take Θ(n²) time, with Θ(n) working space.

For A(x) = 1 + x and B(x) = 2 − x, the pointwise products at x = 0, 1, 2 are 2, 2, 0. The first two points also fit the constant polynomial 2. The third point determines the quadratic product 2 + x − x², whose coefficients agree with direct multiplication. In general, operands with n and m coefficients require n + m − 1 distinct points to recover the product. CLRS uses 2n points for equal degree-bound n.

## 30.2 The DFT and FFT

### Direct transforms

The forward DFT evaluates A(x) at ωₙᵏ for k = 0, …, n − 1, with ωₙ = exp(2πi/n). By periodicity, the implementation looks up ωₙ raised to (jk mod n) in a table of n roots. The inverse uses the negative exponent and divides each sum by n. The summation lemma cancels terms from distinct indices and leaves n copies of the coefficient being recovered. Both direct transforms take Θ(n²) time and Θ(n) space.

### Recursive FFT

Writing A(x) = E(x²) + xO(x²) separates even and odd coefficient indices. The halving lemma maps the squared evaluation points onto the roots for the two half-size transforms. The paired evaluation points ωₙᵏ and −ωₙᵏ share the same square, so the same odd contribution is added for the first point and subtracted for the second.

The recurrence T(n) = 2T(n/2) + Θ(n) gives Θ(n log n) time. The API copies its input, and the recursion allocates slices and outputs at each level. The live storage summed along a recursion path is geometric, with Θ(n) peak auxiliary storage and Θ(log n) frames. Total list allocation over the run is Θ(n log n) slots. The inverse uses the same recursion with the opposite sign, followed by one normalization pass.

### Polynomial multiplication by FFT

The convolution theorem gives the coefficient product by transforming both operands, multiplying their values pointwise, and applying the inverse. A length-N inverse returns circular coefficients, where powers with the same index modulo N are added together. For example, a length-2 transform of x multiplied pointwise by itself yields the constant 1 upon inversion because x² equals 1 at both evaluation points.

For input lengths n and m, pad to the least power of two N ≥ L = n + m − 1 and return the first L coefficients. With both lengths n a power of two and n ≥ 2, this selects N = 2n as in CLRS. For growing N, the runtime is Θ(N log N), which is Θ((n + m) log(n + m)), and auxiliary storage is Θ(N).

## 30.3 Efficient FFT implementations

### Bit reversal

At each recursive split, the least significant remaining bit chooses the even or odd branch. The leaf order is therefore the order obtained by reversing the fixed-width binary indices. At n = 8 this gives [0, 4, 2, 6, 1, 5, 3, 7]. Reversing each of the log₂(n) bits for n indices takes Θ(n log n) time, and the permutation allocates a Θ(n) working copy.

### Iterative FFT

Each stage doubles the block size. For each pair in a block, the butterfly reads u from the first half and multiplies the corresponding second-half value by the twiddle factor to form t. It writes u + t and u − t to those same positions. Each block starts with twiddle 1 and advances by the primitive root for that stage. There are (n/2) log₂(n) butterflies, giving Θ(n log n) runtime including bit reversal. The butterflies and inverse scaling reuse the Θ(n) working copy.

For input [0, 1, 2, 3, 4, 5, 6, 7], the bit-reversed copy is [0, 4, 2, 6, 1, 5, 3, 7]. Size-2 butterflies produce [4, −4, 8, −4, 6, −4, 10, −4]. At size 4 the blocks become [12, −4 − 4i, −4, −4 + 4i] and [16, −4 − 4i, −4, −4 + 4i]. At size 8, pairing 12 and 16 with twiddle 1 produces bins 0 and 4, namely 28 and −4. The other three pairs use successive powers of exp(2πi/8).
