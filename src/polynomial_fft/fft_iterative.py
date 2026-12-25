"""Iterative radix-2 transforms for nonempty power-of-two input lengths."""

from cmath import exp
from collections.abc import Sequence
from math import tau
from operator import index as integer_index
from typing import NamedTuple

from polynomial_fft.fft_recursive import _require_radix2_length


def reverse_bits(index: int, bit_count: int) -> int:
    """Reverse a nonnegative index over exactly bit_count bits."""
    index = integer_index(index)
    bit_count = integer_index(bit_count)
    if bit_count < 0 or index < 0 or index.bit_length() > bit_count:
        raise ValueError("Index must fit in the given nonnegative bit count")

    reversed_index = 0
    for _ in range(bit_count):
        reversed_index = (reversed_index << 1) | (index & 1)
        index >>= 1
    return reversed_index


def bit_reverse_copy(values: Sequence[complex]) -> list[complex]:
    """Copy a radix-2 sequence to the permutation induced by bit reversal."""
    n = len(values)
    _require_radix2_length(n)
    bit_count = n.bit_length() - 1
    result: list[complex] = [0] * n
    for i, value in enumerate(values):
        result[reverse_bits(i, bit_count)] = value
    return result


type Butterfly = tuple[int, int, complex]


class CircuitStage(NamedTuple):
    """Disjoint (upper wire, lower wire, weight) gates and their output."""

    butterflies: tuple[Butterfly, ...]
    output: tuple[complex, ...]


class CircuitTrace(NamedTuple):
    """Forward FFT with fixed bit-reversal wiring and unit-depth butterflies."""

    bit_reversed: tuple[complex, ...]
    stages: tuple[CircuitStage, ...]

    @property
    def output(self) -> tuple[complex, ...]:
        return self.stages[-1].output if self.stages else self.bit_reversed

    @property
    def work(self) -> int:
        return sum(len(stage.butterflies) for stage in self.stages)

    @property
    def depth(self) -> int:
        return len(self.stages)


def trace_fft_circuit(values: Sequence[complex]) -> CircuitTrace:
    """Simulate the forward circuit sequentially, retaining every stage."""
    result = bit_reverse_copy(values)
    initial = tuple(result)
    stages: list[CircuitStage] = []
    _transform(result, 1, stages)
    return CircuitTrace(initial, tuple(stages))


def _transform(
    result: list[complex], sign: int, stages: list[CircuitStage] | None = None
) -> list[complex]:
    """Transform a bit-reversed working copy in place."""
    n = len(result)
    for stage in range(1, n.bit_length()):
        size = 1 << stage
        half = size // 2
        root = exp(sign * 1j * tau / size)
        if stages is not None:
            # Supply each gate with a fixed weight before evaluating the layer.
            weights = [1 + 0j]
            for _ in range(1, half):
                weights.append(weights[-1] * root)
            gates: list[Butterfly] = []
        # Disjoint pairs allow in-place writes even in the simulation.
        for start in range(0, n, size):
            twiddle = 1 + 0j
            for k in range(start, start + half):
                if stages is not None:
                    twiddle = weights[k - start]
                    gates.append((k, k + half, twiddle))
                u = result[k]
                t = twiddle * result[k + half]
                result[k] = u + t
                result[k + half] = u - t
                if stages is None:
                    twiddle *= root
        if stages is not None:
            stages.append(CircuitStage(tuple(gates), tuple(result)))
    return result


def fft_iterative(values: Sequence[complex]) -> list[complex]:
    """Compute the positive-exponent DFT with iterative butterfly stages."""
    return _transform(bit_reverse_copy(values), 1)


def ifft_iterative(values: Sequence[complex]) -> list[complex]:
    """Compute the negative-exponent inverse iteratively and scale by 1/n."""
    result = _transform(bit_reverse_copy(values), -1)
    n = len(result)
    for k, value in enumerate(result):
        result[k] = value / n
    return result
