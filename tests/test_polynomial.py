"""Package smoke test and future polynomial tests."""

from importlib import import_module


def test_package_imports() -> None:
    import_module("polynomial_fft")
