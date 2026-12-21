"""Bit utilities: text <-> bits, random bit generation and error counting.

Bits are stored one per ``uint8`` (0 or 1), most significant bit of each byte
first, so ``text -> UTF-8 bytes -> bits`` is ``np.unpackbits``.

Random bits on the GPU come from xoroshiro128+: ``u ~ U[0, 1)`` and
``bit = (u < 0.5)``. Error counting is a reduction: each thread counts
mismatches in its grid-stride slice, then does one ``atomic.add`` into a
global counter.
"""
from __future__ import annotations

import numpy as np
from numba import cuda
from numba.cuda.random import xoroshiro128p_uniform_float32

from gpu import Grid

# ----------------------------------------------------------------- text / bytes


def bytes_to_bits(data: bytes | np.ndarray) -> np.ndarray:
    """Bytes -> bit array (MSB first), dtype uint8."""
    return np.unpackbits(np.frombuffer(bytes(data), dtype=np.uint8))


def bits_to_bytes(bits: np.ndarray) -> bytes:
    """Bit array (MSB first) -> bytes. Trailing bits that do not fill a byte are dropped."""
    n = (len(bits) // 8) * 8
    return np.packbits(np.asarray(bits[:n], dtype=np.uint8)).tobytes()


def text_to_bits(text: str) -> np.ndarray:
    """UTF-8 encode ``text`` and expand it to bits."""
    return bytes_to_bits(text.encode("utf-8"))


def bits_to_text(bits: np.ndarray) -> str:
    """Inverse of text_to_bits. Corrupted bytes show up as U+FFFD."""
    return bits_to_bytes(bits).decode("utf-8", errors="replace")


# ------------------------------------------------------------------ random bits


def random_bits_cpu(n: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` i.i.d. fair bits (CPU reference)."""
    return rng.integers(0, 2, size=n, dtype=np.uint8)


@cuda.jit
def _random_bits_kernel(states, out):
    tid = cuda.grid(1)
    for i in range(tid, out.size, cuda.gridsize(1)):
        out[i] = 1 if xoroshiro128p_uniform_float32(states, tid) < 0.5 else 0


def random_bits_gpu(n: int, states, grid: Grid):
    """``n`` i.i.d. fair bits as a device array (stays on the GPU)."""
    out = cuda.device_array(n, dtype=np.uint8)
    _random_bits_kernel[grid.blocks, grid.threads](states, out)
    return out


# ---------------------------------------------------------------- error counting


def count_bit_errors_cpu(a: np.ndarray, b: np.ndarray) -> int:
    """Hamming distance between two equal-length bit arrays."""
    return int(np.count_nonzero(np.asarray(a) != np.asarray(b)))


@cuda.jit
def _count_errors_kernel(a, b, counter):
    local = 0
    for i in range(cuda.grid(1), a.size, cuda.gridsize(1)):
        if a[i] != b[i]:
            local += 1
    if local > 0:
        cuda.atomic.add(counter, 0, local)


def count_bit_errors_gpu(a, b, grid: Grid) -> int:
    """Hamming distance between two equal-length device bit arrays."""
    if a.size != b.size:
        raise ValueError(f"length mismatch: {a.size} vs {b.size}")
    counter = cuda.to_device(np.zeros(1, dtype=np.int64))
    _count_errors_kernel[grid.blocks, grid.threads](a, b, counter)
    return int(counter.copy_to_host()[0])
