"""Direct discrete Fourier transforms using the CLRS sign convention."""

from collections.abc import Sequence


def dft(values: Sequence[complex]) -> list[complex]:
    """Compute the direct DFT with a positive exponent and no scaling."""
    raise NotImplementedError


def idft(values: Sequence[complex]) -> list[complex]:
    """Compute the inverse DFT with a negative exponent and scale by 1/n."""
    raise NotImplementedError
