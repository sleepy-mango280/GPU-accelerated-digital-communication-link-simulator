"""AWGN channel: Eb/N0 -> noise standard deviation, and the noise kernel.

Symbols are complex baseband samples with average energy Es = 1. Each symbol
carries ``k = log2(M)`` coded bits, and each coded bit carries ``R`` (the code
rate) information bits, so the energy per information bit is

    Eb = Es / (k * R).

For a given Eb/N0 (linear ``g = 10**(dB/10)``) the noise density is
``N0 = Eb / g``. Complex AWGN puts variance N0/2 on each of I and Q:

    sigma = sqrt(N0 / 2) = sqrt(1 / (2 * k * R * g)).

For uncoded BPSK (k = R = 1) this gives sigma^2 = 1/(2g), and the bit error
probability is P(n > 1) = Q(1/sigma) = Q(sqrt(2 Eb/N0)), the textbook result.
"""
from __future__ import annotations

import math

import numpy as np
from numba import cuda
from numba.cuda.random import xoroshiro128p_normal_float32

from gpu import Grid


def ebn0_db_to_sigma(ebn0_db: float, bits_per_symbol: int, code_rate: float = 1.0) -> float:
    """Per-dimension noise std for unit-energy symbols at the given Eb/N0."""
    ebn0 = 10.0 ** (ebn0_db / 10.0)
    return math.sqrt(1.0 / (2.0 * bits_per_symbol * code_rate * ebn0))


def awgn_cpu(symbols: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Return ``symbols + n`` with n ~ CN(0, 2 sigma^2) (CPU reference)."""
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
    """Add complex white Gaussian noise *in place* to a device symbol array."""
    _awgn_kernel[grid.blocks, grid.threads](states, symbols, np.float32(sigma))
