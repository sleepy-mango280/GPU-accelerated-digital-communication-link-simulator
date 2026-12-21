"""Shared test setup.

Without an NVIDIA driver, the GPU tests run the same kernels on Numba's CUDA
simulator. This has to be decided before anything imports numba.cuda.
"""
import pytest

from gpu import Grid, cuda_driver_present, enable_simulator, require_cuda, simulator_enabled

if not cuda_driver_present() and not simulator_enabled():
    enable_simulator()

require_cuda()  # silences simulator warnings; raises if a driver exists but no device


@pytest.fixture(scope="session")
def grid() -> Grid:
    """Small grid: odd sizes in the tests exercise the grid-stride loops."""
    return Grid(blocks=4, threads=32)
