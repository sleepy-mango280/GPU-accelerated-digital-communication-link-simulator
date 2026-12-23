"""Shared test setup.

GPU tests run on the real device when numba can use one, otherwise on Numba's
CUDA simulator. This has to be decided before anything imports numba, and the
choice is printed in the pytest header so a run never silently uses the wrong one.
"""
import pytest

from gpu import Grid, cuda_device_usable, enable_simulator, require_cuda, simulator_enabled

if not simulator_enabled() and not cuda_device_usable():
    enable_simulator()

DEVICE = require_cuda()


def pytest_report_header(config) -> str:
    return f"CUDA backend: {DEVICE}"


@pytest.fixture(scope="session")
def grid() -> Grid:
    """Small grid: odd sizes in the tests exercise the grid-stride loops."""
    return Grid(blocks=4, threads=32)
