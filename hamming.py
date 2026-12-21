"""Hamming(7,4): a single-error-correcting block code, written with mod-2 matrices.

Systematic generator and parity-check matrices over GF(2), with
P = [[1,1,0],[1,0,1],[0,1,1],[1,1,1]]:

    G = [ I4 | P ]      (4 x 7)      codeword  c = m G      (mod 2)
    H = [ P^T | I3 ]    (3 x 7)      syndrome  s = H r^T    (mod 2)

G H^T = P + P = 0 (mod 2), so every codeword has a zero syndrome. If the received
word is r = c + e with a single error in position j, then s = H e^T is column j
of H. The seven columns of H are the seven distinct nonzero 3-bit vectors, so
each syndrome identifies exactly one position. The decoder flips that bit and
returns the first four (systematic) bits. Minimum distance is 3: one error is
always corrected, and two or more cause a decoding error.

Exact post-decoding BER on a binary symmetric channel with crossover p: the
code is linear and the channel is symmetric, so we can assume the all-zero
codeword was sent and sum over all 2^7 error patterns e:

    Pb = sum_e p^w(e) (1-p)^(7-w(e)) * (info bits wrong after decoding e) / 4

On the GPU, one thread handles one 4-bit block (encode) or one 7-bit block
(decode), in a grid-stride loop.
"""
from __future__ import annotations

import numpy as np
from numba import cuda

from gpu import Grid

K = 4
N = 7
P = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]], dtype=np.uint8)
G = np.hstack([np.eye(K, dtype=np.uint8), P])        # 4 x 7
H = np.hstack([P.T, np.eye(N - K, dtype=np.uint8)])  # 3 x 7
_SYNDROME_WEIGHTS = np.array([4, 2, 1])               # syndrome bits -> integer 0..7


def build_syndrome_table() -> np.ndarray:
    """table[syndrome] = error position to flip, or -1 for syndrome 0."""
    table = np.full(1 << (N - K), -1, dtype=np.int8)
    for j in range(N):
        table[int(H[:, j] @ _SYNDROME_WEIGHTS)] = j
    return table


SYNDROME_TABLE = build_syndrome_table()


# ------------------------------------------------------------------ CPU reference


def encode_cpu(bits: np.ndarray) -> np.ndarray:
    """Info bits (length multiple of 4) -> codeword bits (length * 7/4)."""
    m = np.asarray(bits, dtype=np.uint8).reshape(-1, K)
    return ((m.astype(np.int64) @ G) % 2).astype(np.uint8).ravel()


def decode_cpu(bits: np.ndarray) -> np.ndarray:
    """Hard-decision syndrome decoding: correct up to one error per 7-bit block."""
    r = np.asarray(bits, dtype=np.uint8).reshape(-1, N).copy()
    syndromes = ((r.astype(np.int64) @ H.T) % 2) @ _SYNDROME_WEIGHTS
    pos = SYNDROME_TABLE[syndromes]
    rows = np.nonzero(pos >= 0)[0]
    r[rows, pos[rows]] ^= 1
    return r[:, :K].ravel()


# ----------------------------------------------------------------------- GPU


@cuda.jit
def _encode_kernel(msg, gen, out):
    for w in range(cuda.grid(1), msg.size // 4, cuda.gridsize(1)):
        for j in range(7):
            c = 0
            for i in range(4):
                c ^= msg[4 * w + i] & gen[i, j]
            out[7 * w + j] = c


@cuda.jit
def _decode_kernel(rx, chk, table, out):
    for w in range(cuda.grid(1), rx.size // 7, cuda.gridsize(1)):
        syndrome = 0
        for row in range(3):
            s = 0
            for j in range(7):
                s ^= rx[7 * w + j] & chk[row, j]
            syndrome = (syndrome << 1) | s
        flip = table[syndrome]
        for i in range(4):
            b = rx[7 * w + i]
            if i == flip:
                b ^= 1
            out[4 * w + i] = b


class HammingCodec:
    """Hamming(7,4) behind the codes.Codec interface."""

    name = "hamming"
    k = K
    n = N

    def __init__(self) -> None:
        self._dev: tuple | None = None  # (G, H, syndrome table) on the device, made on first use

    def _device_tables(self) -> tuple:
        if self._dev is None:
            self._dev = (cuda.to_device(G), cuda.to_device(H), cuda.to_device(SYNDROME_TABLE))
        return self._dev

    def encode_cpu(self, bits: np.ndarray) -> np.ndarray:
        return encode_cpu(bits)

    def decode_cpu(self, bits: np.ndarray) -> np.ndarray:
        return decode_cpu(bits)

    def encode_gpu(self, bits, grid: Grid):
        if bits.size % K:
            raise ValueError(f"bit count {bits.size} is not a multiple of {K}")
        gen, _, _ = self._device_tables()
        out = cuda.device_array(bits.size // K * N, dtype=np.uint8)
        _encode_kernel[grid.blocks, grid.threads](bits, gen, out)
        return out

    def decode_gpu(self, bits, grid: Grid):
        if bits.size % N:
            raise ValueError(f"bit count {bits.size} is not a multiple of {N}")
        _, chk, table = self._device_tables()
        out = cuda.device_array(bits.size // N * K, dtype=np.uint8)
        _decode_kernel[grid.blocks, grid.threads](bits, chk, table, out)
        return out


# ------------------------------------------------------------------- theory


def _info_errors_per_pattern() -> tuple[np.ndarray, np.ndarray]:
    """Weight and post-decoding info-bit errors for all 128 error patterns."""
    patterns = ((np.arange(1 << N)[:, None] >> np.arange(N - 1, -1, -1)) & 1).astype(np.uint8)
    decoded = decode_cpu(patterns.ravel()).reshape(-1, K)  # all-zero codeword was sent
    return patterns.sum(axis=1), decoded.sum(axis=1)


_WEIGHTS, _INFO_ERRORS = _info_errors_per_pattern()


def post_decoding_ber(p) -> np.ndarray:
    """Exact info-bit error rate after decoding, for coded-bit error rate ``p``."""
    p = np.atleast_1d(np.asarray(p, dtype=np.float64))[:, None]
    prob = p ** _WEIGHTS * (1.0 - p) ** (N - _WEIGHTS)
    return (prob * _INFO_ERRORS).sum(axis=1) / K
