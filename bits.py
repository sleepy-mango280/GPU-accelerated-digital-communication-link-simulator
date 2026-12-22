from __future__ import annotations

import numpy as np
from numba import cuda
from numba.cuda.random import xoroshiro128p_uniform_float32

from gpu import Grid



def bytes_to_bits(data: bytes | np.ndarray) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes(data), dtype=np.uint8))


def bits_to_bytes(bits: np.ndarray) -> bytes:
    n = (len(bits) // 8) * 8
    return np.packbits(np.asarray(bits[:n], dtype=np.uint8)).tobytes()


def text_to_bits(text: str) -> np.ndarray:
    return bytes_to_bits(text.encode("utf-8"))


def bits_to_text(bits: np.ndarray) -> str:
    return bits_to_bytes(bits).decode("utf-8", errors="replace")




def random_bits_cpu(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, 2, size=n, dtype=np.uint8)


@cuda.jit
def _random_bits_kernel(states, out):
    tid = cuda.grid(1)
    for i in range(tid, out.size, cuda.gridsize(1)):
        out[i] = 1 if xoroshiro128p_uniform_float32(states, tid) < 0.5 else 0


def random_bits_gpu(n: int, states, grid: Grid):
    out = cuda.device_array(n, dtype=np.uint8)
    _random_bits_kernel[grid.blocks, grid.threads](states, out)
    return out




def count_bit_errors_cpu(a: np.ndarray, b: np.ndarray) -> int:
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
    if a.size != b.size:
        raise ValueError(f"length mismatch: {a.size} vs {b.size}")
    counter = cuda.to_device(np.zeros(1, dtype=np.int64))
    _count_errors_kernel[grid.blocks, grid.threads](a, b, counter)
    return int(counter.copy_to_host()[0])


@cuda.jit
def _pack_kernel(bits, out):
    for i in range(cuda.grid(1), out.size, cuda.gridsize(1)):
        byte = 0
        for j in range(8):
            byte = (byte << 1) | bits[8 * i + j]
        out[i] = byte


@cuda.jit
def _unpack_kernel(data, out):
    for i in range(cuda.grid(1), data.size, cuda.gridsize(1)):
        byte = data[i]
        for j in range(8):
            out[8 * i + j] = (byte >> (7 - j)) & 1


def pack_bits_gpu(bits, grid: Grid):
    if bits.size % 8:
        raise ValueError(f"bit count {bits.size} is not a multiple of 8")
    out = cuda.device_array(bits.size // 8, dtype=np.uint8)
    _pack_kernel[grid.blocks, grid.threads](bits, out)
    return out


def unpack_bits_gpu(data, grid: Grid):
    out = cuda.device_array(data.size * 8, dtype=np.uint8)
    _unpack_kernel[grid.blocks, grid.threads](data, out)
    return out
