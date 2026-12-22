from __future__ import annotations

import numpy as np
from numba import cuda

from gpu import Grid

PRIM_POLY = 0x11D  # x^8 + x^4 + x^3 + x^2 + 1
FIELD_SIZE = 256
ORDER = FIELD_SIZE - 1  # multiplicative group size; alpha^255 = 1


def build_tables() -> tuple[np.ndarray, np.ndarray]:
    # EXP[i] = alpha^i with alpha = x (= 2), reduced mod PRIM_POLY.
    # EXP is doubled to 510 entries so EXP[LOG[a] + LOG[b]] never needs a mod.
    exp = np.zeros(2 * ORDER, dtype=np.uint8)
    log = np.zeros(FIELD_SIZE, dtype=np.int32)  # LOG[0] is undefined; callers guard zero
    x = 1
    for i in range(ORDER):
        exp[i] = x
        log[x] = i
        x <<= 1
        if x & 0x100:
            x ^= PRIM_POLY
    exp[ORDER:] = exp[:ORDER]
    return exp, log


EXP, LOG = build_tables()


# Scalar arithmetic (CPU). Addition and subtraction are both XOR in characteristic 2.

def add(a: int, b: int) -> int:
    return a ^ b


def mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return int(EXP[LOG[a] + LOG[b]])


def inv(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError("0 has no inverse in GF(256)")
    return int(EXP[ORDER - LOG[a]])


def div(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError("division by zero in GF(256)")
    if a == 0:
        return 0
    return int(EXP[(LOG[a] - LOG[b]) % ORDER])


def power(a: int, n: int) -> int:
    if a == 0:
        return 1 if n == 0 else 0
    return int(EXP[(LOG[a] * n) % ORDER])


def mul_carryless(a: int, b: int) -> int:
    # Table-free shift-and-add multiply, reducing by PRIM_POLY as we go.
    # Slow, but an independent check on the log/antilog tables.
    result = 0
    while b:
        if b & 1:
            result ^= a
        b >>= 1
        a <<= 1
        if a & 0x100:
            a ^= PRIM_POLY
    return result


def mul_vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    prod = EXP[LOG[a] + LOG[b]]
    return np.where((a == 0) | (b == 0), 0, prod).astype(np.uint8)


# Polynomials over GF(256): lists of coefficients, highest degree first.

def poly_scale(p: list[int], x: int) -> list[int]:
    return [mul(c, x) for c in p]


def poly_add(p: list[int], q: list[int]) -> list[int]:
    n = max(len(p), len(q))
    p = [0] * (n - len(p)) + list(p)
    q = [0] * (n - len(q)) + list(q)
    return [a ^ b for a, b in zip(p, q)]


def poly_mul(p: list[int], q: list[int]) -> list[int]:
    out = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a == 0:
            continue
        for j, b in enumerate(q):
            out[i + j] ^= mul(a, b)
    return out


def poly_eval(p: list[int], x: int) -> int:
    y = 0
    for c in p:  # Horner's rule
        y = mul(y, x) ^ c
    return y


def poly_divmod(dividend: list[int], divisor: list[int]) -> tuple[list[int], list[int]]:
    # Long division; "subtract" is XOR.
    if not any(divisor):
        raise ZeroDivisionError("polynomial division by zero")
    divisor = list(divisor)
    while divisor[0] == 0:
        divisor.pop(0)
    out = list(dividend)
    lead_inv = inv(divisor[0])
    n_quot = len(dividend) - len(divisor) + 1
    for i in range(max(n_quot, 0)):
        coef = mul(out[i], lead_inv)
        out[i] = coef
        if coef:
            for j in range(1, len(divisor)):
                out[i + j] ^= mul(divisor[j], coef)
    if n_quot <= 0:
        return [0], out
    return out[:n_quot], out[n_quot:]


# GPU device functions. Kernels pass in the EXP/LOG tables as device arrays.
# There are no exceptions on the device: division by zero returns 0.

@cuda.jit(device=True)
def mul_dev(a, b, exp, log):
    if a == 0 or b == 0:
        return 0
    return exp[log[a] + log[b]]


@cuda.jit(device=True)
def div_dev(a, b, exp, log):
    if a == 0 or b == 0:
        return 0
    return exp[(log[a] - log[b] + ORDER) % ORDER]


@cuda.jit(device=True)
def inv_dev(a, exp, log):
    if a == 0:
        return 0
    return exp[ORDER - log[a]]


@cuda.jit(device=True)
def poly_eval_dev(p, n, x, exp, log):
    # Horner's rule on the first n coefficients of p (highest degree first).
    y = 0
    for i in range(n):
        y = mul_dev(y, x, exp, log) ^ p[i]
    return y


_device_tables: tuple | None = None


def device_tables() -> tuple:
    global _device_tables
    if _device_tables is None:
        _device_tables = (cuda.to_device(EXP), cuda.to_device(LOG))
    return _device_tables


@cuda.jit
def _mul_kernel(a, b, exp, log, out):
    for i in range(cuda.grid(1), out.size, cuda.gridsize(1)):
        out[i] = mul_dev(a[i], b[i], exp, log)


@cuda.jit
def _div_kernel(a, b, exp, log, out):
    for i in range(cuda.grid(1), out.size, cuda.gridsize(1)):
        out[i] = div_dev(a[i], b[i], exp, log)


def mul_gpu(a, b, grid: Grid):
    exp, log = device_tables()
    out = cuda.device_array(a.size, dtype=np.uint8)
    _mul_kernel[grid.blocks, grid.threads](a, b, exp, log, out)
    return out


def div_gpu(a, b, grid: Grid):
    exp, log = device_tables()
    out = cuda.device_array(a.size, dtype=np.uint8)
    _div_kernel[grid.blocks, grid.threads](a, b, exp, log, out)
    return out
