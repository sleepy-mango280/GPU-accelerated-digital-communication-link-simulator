from __future__ import annotations

import math

import numpy as np
from numba import cuda
from numba.cuda.random import xoroshiro128p_normal_float32

from gpu import Grid


def ebn0_db_to_sigma(ebn0_db: float, bits_per_symbol: int, code_rate: float = 1.0) -> float:
    ebn0 = 10.0 ** (ebn0_db / 10.0)
    return math.sqrt(1.0 / (2.0 * bits_per_symbol * code_rate * ebn0))


def awgn_cpu(symbols: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.standard_normal(symbols.shape) + 1j * rng.standard_normal(symbols.shape)
    return (symbols + sigma * noise).astype(np.complex64)


@cuda.jit
def _awgn_kernel(states, symbols, sigma):
    tid = cuda.grid(1)
    for i in range(tid, symbols.size, cuda.gridsize(1)):
        ni = sigma * xoroshiro128p_normal_float32(states, tid)
        nq = sigma * xoroshiro128p_normal_float32(states, tid)
        s = symbols[i]
        symbols[i] = complex(s.real + ni, s.imag + nq)


def awgn_gpu(symbols, sigma: float, states, grid: Grid) -> None:
    _awgn_kernel[grid.blocks, grid.threads](states, symbols, np.float32(sigma))
