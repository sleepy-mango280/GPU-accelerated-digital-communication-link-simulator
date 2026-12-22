from __future__ import annotations

import math

import numpy as np
from numba import cuda

import bits as bitops
import galois as gf
from gpu import Grid

N = 255          # codeword length in bytes
K = 223          # message length in bytes
NSYM = N - K     # 32 parity bytes
T = NSYM // 2    # corrects up to 16 byte errors

# Arrays are highest degree first: byte i of a codeword is the coefficient of
# x^(N-1-i). The first K bytes are the message (systematic code).


def build_generator() -> list[int]:
    # g(x) = (x - a^0)(x - a^1)...(x - a^31); its roots are what syndromes test.
    g = [1]
    for i in range(NSYM):
        g = gf.poly_mul(g, [1, gf.power(2, i)])
    return g


GENERATOR = build_generator()
_GEN = np.array(GENERATOR, dtype=np.uint8)


# Encoding

def encode_block(msg: list[int] | np.ndarray) -> np.ndarray:
    # c(x) = m(x) x^32 + (m(x) x^32 mod g(x)): divisible by g, message kept intact.
    msg = [int(b) for b in msg]
    if len(msg) != K:
        raise ValueError(f"message must be {K} bytes, got {len(msg)}")
    _, parity = gf.poly_divmod(msg + [0] * NSYM, GENERATOR)
    return np.array(msg + parity, dtype=np.uint8)


def encode_bytes_cpu(data: np.ndarray) -> np.ndarray:
    # Same division as encode_block, run as a shift register over all blocks at once.
    msgs = np.asarray(data, dtype=np.uint8).reshape(-1, K)
    reg = np.zeros((len(msgs), NSYM), dtype=np.uint8)
    for i in range(K):
        fb = msgs[:, i] ^ reg[:, 0]
        reg[:, :-1] = reg[:, 1:] ^ gf.mul_vec(fb[:, None], _GEN[None, 1:-1])
        reg[:, -1] = gf.mul_vec(fb, _GEN[-1])
    return np.hstack([msgs, reg]).ravel()


# Decoding (CPU reference)

def syndromes_cpu(blocks: np.ndarray) -> np.ndarray:
    # S_j = r(a^j), j = 0..31, by Horner's rule across all blocks at once.
    blocks = np.asarray(blocks, dtype=np.uint8).reshape(-1, N)
    roots = gf.EXP[:NSYM]
    s = np.zeros((len(blocks), NSYM), dtype=np.uint8)
    for i in range(N):
        s = gf.mul_vec(s, roots[None, :]) ^ blocks[:, i : i + 1]
    return s


def berlekamp_massey(synd: list[int]) -> list[int]:
    # Shortest LFSR generating the syndromes = error locator Lambda(x),
    # lowest degree first, Lambda[0] = 1. Its degree is the number of errors.
    c = [1] + [0] * NSYM
    b = [1] + [0] * NSYM
    length, shift, last_d = 0, 1, 1
    for n in range(NSYM):
        d = synd[n]
        for i in range(1, length + 1):
            d ^= gf.mul(c[i], synd[n - i])
        if d == 0:
            shift += 1
            continue
        coef = gf.div(d, last_d)
        prev = list(c)
        for i in range(NSYM + 1 - shift):
            c[i + shift] ^= gf.mul(coef, b[i])
        if 2 * length <= n:
            length, b, last_d, shift = n + 1 - length, prev, d, 1
        else:
            shift += 1
    return c[: length + 1]


def _eval_low_first(p: list[int], x: int) -> int:
    y = 0
    for c in reversed(p):
        y = gf.mul(y, x) ^ c
    return y


def chien_search(locator: list[int]) -> list[int]:
    # Error at power p (byte N-1-p) iff Lambda(a^-p) = 0. Evaluated at all 255 powers at once.
    xinv = gf.EXP[(gf.ORDER - np.arange(N)) % gf.ORDER]
    val = np.zeros(N, dtype=np.uint8)
    for c in reversed(locator):
        val = gf.mul_vec(val, xinv) ^ c
    return np.nonzero(val == 0)[0].tolist()


def forney(synd: list[int], locator: list[int], powers: list[int]) -> list[int] | None:
    # Omega(x) = S(x) Lambda(x) mod x^32;  e = X Omega(X^-1) / Lambda'(X^-1), X = a^p.
    # In characteristic 2 the formal derivative keeps only the odd-degree terms.
    omega = [0] * NSYM
    for i in range(NSYM):
        for j in range(min(i, len(locator) - 1) + 1):
            omega[i] ^= gf.mul(locator[j], synd[i - j])
    deriv = [locator[i] if i % 2 else 0 for i in range(1, len(locator))]
    mags = []
    for p in powers:
        x, xinv = gf.power(2, p), gf.power(2, -p)
        denom = _eval_low_first(deriv, xinv)
        if denom == 0:
            return None
        mags.append(gf.div(gf.mul(x, _eval_low_first(omega, xinv)), denom))
    return mags


def correct_block(block: np.ndarray, synd: list[int]) -> tuple[np.ndarray, int]:
    # Returns (corrected block, errors fixed), or (block unchanged, -1) on failure.
    locator = berlekamp_massey(synd)
    n_err = len(locator) - 1
    if n_err > T:
        return block, -1
    powers = chien_search(locator)
    if len(powers) != n_err:  # locator roots not all in the field: > T errors
        return block, -1
    mags = forney(synd, locator, powers)
    if mags is None:
        return block, -1
    fixed = block.copy()
    for p, e in zip(powers, mags):
        fixed[N - 1 - p] ^= e
    return fixed, n_err


def decode_block(block: np.ndarray) -> tuple[np.ndarray, int]:
    block = np.asarray(block, dtype=np.uint8)
    synd = syndromes_cpu(block)[0]
    if not synd.any():
        return block[:K].copy(), 0
    fixed, n_err = correct_block(block, synd.tolist())
    return fixed[:K].copy(), n_err


def decode_bytes_cpu(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Returns (messages, status) with status = errors corrected, or -1 for failure.
    blocks = np.asarray(data, dtype=np.uint8).reshape(-1, N)
    synd = syndromes_cpu(blocks)
    out = blocks[:, :K].copy()
    status = np.zeros(len(blocks), dtype=np.int32)
    for w in np.nonzero(synd.any(axis=1))[0]:
        fixed, status[w] = correct_block(blocks[w], synd[w].tolist())
        out[w] = fixed[:K]
    return out.ravel(), status


# GPU: one thread per codeword

@cuda.jit
def _encode_kernel(msgs, gen, exp, log, out):
    reg = cuda.local.array(NSYM, dtype=np.int32)
    for w in range(cuda.grid(1), msgs.size // K, cuda.gridsize(1)):
        for j in range(NSYM):
            reg[j] = 0
        for i in range(K):
            m = msgs[w * K + i]
            out[w * N + i] = m
            fb = m ^ reg[0]
            for j in range(NSYM - 1):
                reg[j] = reg[j + 1] ^ gf.mul_dev(fb, gen[j + 1], exp, log)
            reg[NSYM - 1] = gf.mul_dev(fb, gen[NSYM], exp, log)
        for j in range(NSYM):
            out[w * N + K + j] = reg[j]


@cuda.jit(device=True)
def _syndromes_dev(rx, base, synd, exp, log):
    nonzero = False
    for j in range(NSYM):
        y = 0
        for i in range(N):
            y = gf.mul_dev(y, exp[j], exp, log) ^ rx[base + i]
        synd[j] = y
        if y != 0:
            nonzero = True
    return nonzero


@cuda.jit(device=True)
def _berlekamp_massey_dev(synd, c, b, prev, exp, log):
    for i in range(NSYM + 1):
        c[i] = 0
        b[i] = 0
    c[0] = 1
    b[0] = 1
    length = 0
    shift = 1
    last_d = 1
    for n in range(NSYM):
        d = synd[n]
        for i in range(1, length + 1):
            d ^= gf.mul_dev(c[i], synd[n - i], exp, log)
        if d == 0:
            shift += 1
            continue
        coef = gf.div_dev(d, last_d, exp, log)
        for i in range(NSYM + 1):
            prev[i] = c[i]
        for i in range(NSYM + 1 - shift):
            c[i + shift] ^= gf.mul_dev(coef, b[i], exp, log)
        if 2 * length <= n:
            length = n + 1 - length
            for i in range(NSYM + 1):
                b[i] = prev[i]
            last_d = d
            shift = 1
        else:
            shift += 1
    return length


@cuda.jit(device=True)
def _eval_low_first_dev(p, degree, x, exp, log):
    y = 0
    for i in range(degree, -1, -1):
        y = gf.mul_dev(y, x, exp, log) ^ p[i]
    return y


@cuda.jit(device=True)
def _derivative_at_dev(c, degree, xinv, exp, log):
    # Lambda'(x) = c1 + c3 x^2 + c5 x^4 + ...  (Horner in x^2)
    x2 = gf.mul_dev(xinv, xinv, exp, log)
    top = degree if degree % 2 == 1 else degree - 1
    y = 0
    for i in range(top, 0, -2):
        y = gf.mul_dev(y, x2, exp, log) ^ c[i]
    return y


@cuda.jit(device=True)
def _chien_forney_dev(synd, c, length, omega, pos, mag, exp, log):
    # Returns the number of errors located and evaluated, or -1 on failure.
    for i in range(NSYM):
        acc = 0
        for j in range(min(i, length) + 1):
            acc ^= gf.mul_dev(c[j], synd[i - j], exp, log)
        omega[i] = acc
    found = 0
    for p in range(N):
        xinv = exp[(gf.ORDER - p) % gf.ORDER]
        if _eval_low_first_dev(c, length, xinv, exp, log) != 0:
            continue
        if found == T:
            return -1
        denom = _derivative_at_dev(c, length, xinv, exp, log)
        if denom == 0:
            return -1
        num = gf.mul_dev(exp[p], _eval_low_first_dev(omega, NSYM - 1, xinv, exp, log), exp, log)
        pos[found] = N - 1 - p
        mag[found] = gf.div_dev(num, denom, exp, log)
        found += 1
    return found


@cuda.jit
def _decode_kernel(rx, exp, log, out, status):
    synd = cuda.local.array(NSYM, dtype=np.int32)
    c = cuda.local.array(NSYM + 1, dtype=np.int32)
    b = cuda.local.array(NSYM + 1, dtype=np.int32)
    prev = cuda.local.array(NSYM + 1, dtype=np.int32)
    omega = cuda.local.array(NSYM, dtype=np.int32)
    pos = cuda.local.array(T, dtype=np.int32)
    mag = cuda.local.array(T, dtype=np.int32)
    for w in range(cuda.grid(1), rx.size // N, cuda.gridsize(1)):
        base = w * N
        for i in range(K):
            out[w * K + i] = rx[base + i]
        if not _syndromes_dev(rx, base, synd, exp, log):
            status[w] = 0
            continue
        length = _berlekamp_massey_dev(synd, c, b, prev, exp, log)
        if length > T:
            status[w] = -1
            continue
        found = _chien_forney_dev(synd, c, length, omega, pos, mag, exp, log)
        if found != length:
            status[w] = -1
            continue
        for e in range(found):
            if pos[e] < K:
                out[w * K + pos[e]] ^= mag[e]
        status[w] = found


def encode_bytes_gpu(data, grid: Grid):
    if data.size % K:
        raise ValueError(f"byte count {data.size} is not a multiple of {K}")
    exp, log = gf.device_tables()
    out = cuda.device_array(data.size // K * N, dtype=np.uint8)
    _encode_kernel[grid.blocks, grid.threads](data, cuda.to_device(_GEN), exp, log, out)
    return out


def decode_bytes_gpu(data, grid: Grid):
    if data.size % N:
        raise ValueError(f"byte count {data.size} is not a multiple of {N}")
    exp, log = gf.device_tables()
    n_blocks = data.size // N
    out = cuda.device_array(n_blocks * K, dtype=np.uint8)
    status = cuda.device_array(n_blocks, dtype=np.int32)
    _decode_kernel[grid.blocks, grid.threads](data, exp, log, out, status)
    return out, status


# Codec on bits, for the link

class ReedSolomonCodec:
    name = "rs"
    k = 8 * K
    n = 8 * N

    def encode_cpu(self, bits: np.ndarray) -> np.ndarray:
        return np.unpackbits(encode_bytes_cpu(np.packbits(bits)))

    def decode_cpu(self, bits: np.ndarray) -> np.ndarray:
        msgs, _ = decode_bytes_cpu(np.packbits(bits))
        return np.unpackbits(msgs)

    def encode_gpu(self, bits, grid: Grid):
        coded = encode_bytes_gpu(bitops.pack_bits_gpu(bits, grid), grid)
        return bitops.unpack_bits_gpu(coded, grid)

    def decode_gpu(self, bits, grid: Grid):
        msgs, _ = decode_bytes_gpu(bitops.pack_bits_gpu(bits, grid), grid)
        return bitops.unpack_bits_gpu(msgs, grid)


# Theory

def post_decoding_ber(p) -> np.ndarray:
    # Bounded-distance decoding on independent bit errors with probability p.
    # A byte is wrong with Ps = 1 - (1-p)^8. With i > T wrong bytes the decoder
    # gives up and passes them through, so the wrong-byte fraction is i/N, and a
    # wrong byte has on average 8p/Ps wrong bits out of 8.
    #   Pb = sum_{i=T+1}^{N} C(N,i) Ps^i (1-Ps)^(N-i) * (i/N) * (p/Ps)
    # Miscorrection (decoding to a wrong codeword) is ~1/T! and is ignored.
    # Terms are summed in log space: C(255, i) and Ps^i over/underflow otherwise.
    p = np.clip(np.atleast_1d(np.asarray(p, dtype=np.float64)), 1e-300, 0.5)
    ps = -np.expm1(8.0 * np.log1p(-p))[:, None]  # 1 - (1-p)^8 without cancellation
    i = np.arange(T + 1, N + 1)[None, :]
    log_binom = np.array([[math.lgamma(N + 1) - math.lgamma(k + 1) - math.lgamma(N - k + 1)
                           for k in range(T + 1, N + 1)]])
    log_terms = log_binom + i * np.log(ps) + (N - i) * np.log1p(-ps)
    return (np.exp(log_terms) * i / N).sum(axis=1) * p / ps[:, 0]
