from __future__ import annotations

import math

import numpy as np
from numba import cuda

from gpu import Grid


def bpsk_table() -> np.ndarray:
    return np.array([1.0, -1.0], dtype=np.complex64)


def qpsk_table() -> np.ndarray:
    # Label b0 b1: b0 picks the sign of I, b1 the sign of Q, so adjacent points
    # differ in one bit (Gray). Scaled by 1/sqrt(2) for unit energy.
    pts = [complex(1 - 2 * (lab >> 1), 1 - 2 * (lab & 1)) for lab in range(4)]
    return (np.array(pts) / math.sqrt(2)).astype(np.complex64)


# Gray-coded 4-PAM: neighbouring levels differ in one bit.
_GRAY_PAM4 = {0b00: -3, 0b01: -1, 0b11: 1, 0b10: 3}


def qam16_table() -> np.ndarray:
    # Label b0 b1 b2 b3: (b0, b1) -> I level, (b2, b3) -> Q level, each Gray 4-PAM.
    # Average energy of levels {+-1, +-3} per axis is 5, so 10 per point.
    pts = [complex(_GRAY_PAM4[lab >> 2], _GRAY_PAM4[lab & 0b11]) for lab in range(16)]
    return (np.array(pts) / math.sqrt(10)).astype(np.complex64)


CONSTELLATIONS: dict[str, np.ndarray] = {
    "bpsk": bpsk_table(),
    "qpsk": qpsk_table(),
    "16qam": qam16_table(),
}


def get_constellation(name: str) -> np.ndarray:
    try:
        return CONSTELLATIONS[name]
    except KeyError:
        raise ValueError(f"unknown modulation {name!r}; choose from {sorted(CONSTELLATIONS)}")


def bits_per_symbol(table: np.ndarray) -> int:
    return int(round(math.log2(len(table))))


#CPU reference


def modulate_cpu(bits: np.ndarray, table: np.ndarray) -> np.ndarray:
    k = bits_per_symbol(table)
    groups = np.asarray(bits, dtype=np.int64).reshape(-1, k)
    labels = groups @ (1 << np.arange(k - 1, -1, -1))
    return table[labels]


def demodulate_cpu(symbols: np.ndarray, table: np.ndarray) -> np.ndarray:
    k = bits_per_symbol(table)
    dist = np.abs(symbols[:, None] - table[None, :]) ** 2
    labels = np.argmin(dist, axis=1)
    shifts = np.arange(k - 1, -1, -1)
    return ((labels[:, None] >> shifts) & 1).astype(np.uint8).ravel()


#GPU


@cuda.jit
def _modulate_kernel(bits, table, k, symbols):
    for s in range(cuda.grid(1), symbols.size, cuda.gridsize(1)):
        label = 0
        for j in range(k):
            label = (label << 1) | bits[s * k + j]
        symbols[s] = table[label]


@cuda.jit
def _demodulate_kernel(symbols, table, k, bits):
    for s in range(cuda.grid(1), symbols.size, cuda.gridsize(1)):
        r = symbols[s]
        best = 0
        best_d = math.inf
        for m in range(table.size):
            dr = r.real - table[m].real
            di = r.imag - table[m].imag
            d = dr * dr + di * di
            if d < best_d:
                best_d = d
                best = m
        for j in range(k):
            bits[s * k + j] = (best >> (k - 1 - j)) & 1


def modulate_gpu(bits, table_dev, k: int, grid: Grid):
    if bits.size % k:
        raise ValueError(f"bit count {bits.size} is not a multiple of {k}")
    symbols = cuda.device_array(bits.size // k, dtype=np.complex64)
    _modulate_kernel[grid.blocks, grid.threads](bits, table_dev, k, symbols)
    return symbols


def demodulate_gpu(symbols, table_dev, k: int, grid: Grid):
    bits = cuda.device_array(symbols.size * k, dtype=np.uint8)
    _demodulate_kernel[grid.blocks, grid.threads](symbols, table_dev, k, bits)
    return bits
