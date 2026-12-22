from __future__ import annotations

import math

import numpy as np
from numba import cuda
from numba.cuda.random import xoroshiro128p_normal_float32, xoroshiro128p_uniform_float32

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


# Burst noise: Gilbert-Elliott channel. A two-state Markov chain runs over the
# symbols. In the good state the noise is plain AWGN (sigma). In the bad state
# a jammer adds variance jam_std^2 per dimension. The chain moves good -> bad
# with probability p_gb per symbol and bad -> good with p_bg, so time spent in
# each state is geometric: mean burst 1/p_bg symbols, mean gap 1/p_gb symbols,
# and the long-run bad fraction is p_gb / (p_gb + p_bg).


def burst_probs(mean_burst_bits: float, mean_gap_bits: float, bits_per_symbol: int) -> tuple[float, float]:
    p_gb = min(1.0, bits_per_symbol / mean_gap_bits)
    p_bg = min(1.0, bits_per_symbol / mean_burst_bits)
    return p_gb, p_bg


def burst_mask_cpu(n: int, p_gb: float, p_bg: float, rng: np.random.Generator) -> np.ndarray:
    # Draw alternating geometric sojourn lengths instead of stepping the chain
    # symbol by symbol. The first state comes from the stationary distribution.
    bad = rng.random() < p_gb / (p_gb + p_bg)
    cycle = 1.0 / p_gb + 1.0 / p_bg
    flags, lengths, total = [], [], 0
    while total < n:
        m = int(1.2 * (n - total) / cycle) + 8
        good_len = rng.geometric(p_gb, m)
        bad_len = rng.geometric(p_bg, m)
        pair = (bad_len, good_len) if bad else (good_len, bad_len)
        lengths.append(np.column_stack(pair).ravel())
        flags.append(np.tile([bad, not bad], m))
        total += int(lengths[-1].sum())
    return np.repeat(np.concatenate(flags), np.concatenate(lengths))[:n]


def burst_cpu(symbols: np.ndarray, sigma: float, jam_std: float, p_gb: float, p_bg: float,
              rng: np.random.Generator) -> np.ndarray:
    mask = burst_mask_cpu(symbols.size, p_gb, p_bg, rng)
    std = np.where(mask, math.sqrt(sigma ** 2 + jam_std ** 2), sigma)
    noise = rng.standard_normal(symbols.shape) + 1j * rng.standard_normal(symbols.shape)
    return (symbols + std * noise).astype(np.complex64)


@cuda.jit
def _burst_kernel(states, symbols, sigma, sigma_bad, p_gb, p_bg, segment):
    # The chain is sequential, so each thread runs it over a contiguous segment
    # (grid-stride over segments) and starts each segment in the stationary
    # distribution. Segments are much longer than bursts, so cutting the chain
    # at segment edges barely matters.
    tid = cuda.grid(1)
    pi_bad = p_gb / (p_gb + p_bg)
    n_seg = (symbols.size + segment - 1) // segment
    for seg in range(tid, n_seg, cuda.gridsize(1)):
        bad = xoroshiro128p_uniform_float32(states, tid) < pi_bad
        end = min((seg + 1) * segment, symbols.size)
        for i in range(seg * segment, end):
            std = sigma_bad if bad else sigma
            ni = std * xoroshiro128p_normal_float32(states, tid)
            nq = std * xoroshiro128p_normal_float32(states, tid)
            s = symbols[i]
            symbols[i] = complex(s.real + ni, s.imag + nq)
            u = xoroshiro128p_uniform_float32(states, tid)
            if bad:
                bad = not (u < p_bg)
            else:
                bad = u < p_gb


def burst_gpu(symbols, sigma: float, jam_std: float, p_gb: float, p_bg: float, states, grid: Grid,
              segment: int = 4096) -> None:
    sigma_bad = math.sqrt(sigma ** 2 + jam_std ** 2)
    _burst_kernel[grid.blocks, grid.threads](states, symbols, np.float32(sigma), np.float32(sigma_bad),
                                             np.float32(p_gb), np.float32(p_bg), segment)
