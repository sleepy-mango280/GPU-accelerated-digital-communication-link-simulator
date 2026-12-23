"""CUDA device detection, simulator switch, launch geometry and RNG states.

Every kernel in this project uses a *fixed* launch grid of B blocks x T threads
combined with a grid-stride loop: global thread ``t`` processes elements

    t, t + B*T, t + 2*B*T, ...

so one grid covers arrays of any length. Because the grid is fixed, we can
allocate exactly one xoroshiro128+ generator state per thread
(``numba.cuda.random``); thread ``t`` always draws from ``states[t]``. Each
state is the previous one jumped ahead by 2**64 steps, so the per-thread
random streams never overlap.

If no NVIDIA GPU is present, the same kernels can run on Numba's CUDA
*simulator* (``NUMBA_ENABLE_CUDASIM=1``). It executes kernel code as plain
Python. That is useful for correctness checks, but it is slow and gives no
speedup.
"""
from __future__ import annotations

import ctypes.util
import os
import sys
import warnings
from dataclasses import dataclass

SIM_ENV_VAR = "NUMBA_ENABLE_CUDASIM"

NO_GPU_MESSAGE = """\
No CUDA-capable GPU was found (numba.cuda.is_available() returned False).

This simulator runs its kernels on an NVIDIA GPU through Numba CUDA. Check that:
  * the machine has an NVIDIA GPU and `nvidia-smi` works,
  * the NVIDIA driver and the CUDA toolkit are installed, and
  * numba can see them: python -c "from numba import cuda; cuda.detect()"

Alternatives on a machine without a GPU:
  --cpu      run the NumPy reference implementation (fast, no CUDA)
  --cudasim  run the CUDA kernels on Numba's CPU simulator (slow; for debugging)
"""


class CudaUnavailableError(RuntimeError):
    """Raised when a GPU code path is requested but no CUDA device exists."""


@dataclass(frozen=True)
class Grid:
    """Kernel launch geometry: ``kernel[grid.blocks, grid.threads](...)``."""

    blocks: int
    threads: int

    @property
    def size(self) -> int:
        """Total number of threads, i.e. the grid-stride step."""
        return self.blocks * self.threads


def simulator_enabled() -> bool:
    """True if Numba's CUDA simulator is switched on for this process."""
    return os.environ.get(SIM_ENV_VAR, "0") == "1"


def enable_simulator() -> None:
    """Switch to the CUDA simulator. Must run before numba is first imported,
    because numba reads its configuration from the environment at import time."""
    if "numba" in sys.modules and not simulator_enabled():
        raise RuntimeError("enable_simulator() called after numba was imported")
    os.environ[SIM_ENV_VAR] = "1"
    # Under the simulator every RNG setup raises a (filtered) NumbaWarning, and
    # numba's colour highlighting wraps stdout again for each one until printing
    # recurses too deep. Plain messages avoid that.
    os.environ.setdefault("NUMBA_DISABLE_ERROR_MESSAGE_HIGHLIGHTING", "1")


def cuda_driver_present() -> bool:
    """Cheap check for the CUDA driver library, without importing numba.cuda."""
    return any(ctypes.util.find_library(name) for name in ("cuda", "nvcuda"))


def cuda_device_usable() -> bool:
    """Ask numba in a child process whether a real GPU works.

    Unlike cuda_driver_present() this also finds drivers outside the standard
    library paths (as on Colab), and it leaves this process free to pick the
    simulator because numba is not imported here.
    """
    import subprocess

    probe = "from numba import cuda; raise SystemExit(0 if cuda.is_available() else 1)"
    env = {**os.environ, SIM_ENV_VAR: "0"}
    try:
        return subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True,
                              timeout=120).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _silence_simulator_warnings() -> None:
    """The simulator triggers harmless NumbaWarnings and uint64 overflow
    warnings inside numba.cuda.random (xoroshiro relies on wrap-around)."""
    from numba.core.errors import NumbaWarning

    warnings.filterwarnings("ignore", category=NumbaWarning)
    warnings.filterwarnings("ignore", message="overflow encountered", category=RuntimeWarning)


def require_cuda() -> str:
    """Return a short description of the device, or raise CudaUnavailableError."""
    from numba import cuda

    if simulator_enabled():
        _silence_simulator_warnings()
        return "Numba CUDA simulator (CPU emulation: correct but slow)"
    if not cuda.is_available():
        raise CudaUnavailableError(NO_GPU_MESSAGE)
    dev = cuda.get_current_device()
    name = dev.name.decode() if isinstance(dev.name, bytes) else dev.name
    return f"{name} (compute capability {dev.compute_capability[0]}.{dev.compute_capability[1]})"


def make_rng_states(grid: Grid, seed: int):
    """One xoroshiro128+ state per thread of ``grid``, seeded deterministically."""
    from numba.cuda.random import create_xoroshiro128p_states

    return create_xoroshiro128p_states(grid.size, seed=seed)
