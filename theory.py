from __future__ import annotations

import math

import numpy as np
from numba import cuda

DEFAULT_SLICES = 2048
_Q_THREADS = 128


#Q-func

def _split_sign(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.atleast_1d(np.asarray(x, dtype=np.float64))
    return np.abs(x), x < 0

def _apply_sign(q_abs: np.ndarray, negative: np.ndarray) -> np.ndarray:
    return np.where(negative, 1.0 - q_abs, q_abs)

def q_function_cpu(x, n_slices: int = DEFAULT_SLICES) -> np.ndarray:
    """Q(x) via Craig's formula and a NumPy midpoint Riemann sum."""
    ax, neg = _split_sign(x)
    h = (math.pi / 2) / n_slices
    theta = (np.arange(n_slices) + 0.5) * h
    s2 = np.sin(theta) ** 2
    q = np.exp(-(ax[:, None] ** 2) / (2.0 * s2[None, :])).sum(axis=1) * h / math.pi
    return _apply_sign(q, neg)

@cuda.jit
def _craig_q_kernel(x, n_slices, out):
    h = (math.pi / 2.0) / n_slices
    for ix in range(cuda.blockIdx.x, x.size, cuda.gridDim.x):
        x2 = x[ix] * x[ix]
        partial = 0.0
        for j in range(cuda.threadIdx.x, n_slices, cuda.blockDim.x):
            s = math.sin((j + 0.5) * h)
            partial += math.exp(-x2 / (2.0 * s * s))
        cuda.atomic.add(out, ix, partial * h / math.pi)

def q_function_gpu(x, n_slices: int = DEFAULT_SLICES) -> np.ndarray:
    """Q(x) via Craig's formula, Riemann sum evaluated on the GPU."""
    ax, neg = _split_sign(x)
    if ax.size == 0:
        return ax
    out = cuda.to_device(np.zeros_like(ax))
    blocks = min(len(ax), 1024)
    _craig_q_kernel[blocks, _Q_THREADS](cuda.to_device(ax), n_slices, out)
    return _apply_sign(out.copy_to_host(), neg)

def q_function(x, use_gpu: bool = True, n_slices: int = DEFAULT_SLICES) -> np.ndarray:
    return q_function_gpu(x, n_slices) if use_gpu else q_function_cpu(x, n_slices)


#theoretical BER

def db_to_linear(db) -> np.ndarray:
    return 10.0 ** (np.asarray(db, dtype=np.float64) / 10.0)

def ber_bpsk(ebn0_db, use_gpu: bool = True) -> np.ndarray:
    """Uncoded BPSK (and Gray QPSK) in AWGN: Q(sqrt(2 Eb/N0))."""
    return q_function(np.sqrt(2.0 * db_to_linear(ebn0_db)), use_gpu)

def ber_16qam(ebn0_db, use_gpu: bool = True) -> np.ndarray:
    x = np.sqrt(0.8 * db_to_linear(ebn0_db))
    q = q_function(np.concatenate([x, 3 * x, 5 * x]), use_gpu).reshape(3, -1)
    return 0.75 * q[0] + 0.5 * q[1] - 0.25 * q[2]


THEORY_UNCODED = {
    "bpsk": ber_bpsk,
    "qpsk": ber_bpsk,  
    "16qam": ber_16qam,
}


def ber_hamming(mod: str, ebn0_db, use_gpu: bool = True) -> np.ndarray:
    """Hard-decision Hamming(7,4) over ``mod``: exact given the coded-bit error rate."""
    from hamming import K, N, post_decoding_ber

    coded_db = np.asarray(ebn0_db, dtype=np.float64) + 10.0 * np.log10(K / N)
    return post_decoding_ber(THEORY_UNCODED[mod](coded_db, use_gpu))


def ber_rs(mod: str, ebn0_db, use_gpu: bool = True) -> np.ndarray:
    """RS(255,223) over ``mod`` with independent bit errors (no bursts)."""
    from reed_solomon import K, N, post_decoding_ber

    coded_db = np.asarray(ebn0_db, dtype=np.float64) + 10.0 * np.log10(K / N)
    return post_decoding_ber(THEORY_UNCODED[mod](coded_db, use_gpu))


def theoretical_ber(mod: str, code: str, ebn0_db, use_gpu: bool = True) -> np.ndarray | None:
    """Theory curve for a (modulation, code) pair, or None if none is defined."""
    if mod not in THEORY_UNCODED:
        return None
    if code == "none":
        return THEORY_UNCODED[mod](ebn0_db, use_gpu)
    if code == "hamming":
        return ber_hamming(mod, ebn0_db, use_gpu)
    if code == "rs":
        return ber_rs(mod, ebn0_db, use_gpu)
    return None
