"""Registry of channel codes behind one small interface.

A block code maps ``k`` information bits to ``n`` coded bits (rate R = k/n).
Every codec here offers the same four operations, on NumPy arrays (CPU
reference) and on Numba device arrays (GPU):

    encode: info bits (length multiple of k)  -> coded bits (length * n/k)
    decode: hard coded bits                   -> estimated info bits

Available: ``none`` (identity, k = n = 1), ``hamming`` (Hamming(7,4), see
hamming.py) and ``rs`` (Reed-Solomon RS(255,223) on bytes, see reed_solomon.py).
The pipeline in link.py treats all codes the same way.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from gpu import Grid


class Codec(Protocol):
    name: str
    k: int  # information bits per codeword
    n: int  # coded bits per codeword

    def encode_cpu(self, bits: np.ndarray) -> np.ndarray: ...
    def decode_cpu(self, bits: np.ndarray) -> np.ndarray: ...
    def encode_gpu(self, bits, grid: Grid): ...
    def decode_gpu(self, bits, grid: Grid): ...


def code_rate(codec: Codec) -> float:
    return codec.k / codec.n


class IdentityCodec:
    """Uncoded transmission."""

    name = "none"
    k = 1
    n = 1

    def encode_cpu(self, bits: np.ndarray) -> np.ndarray:
        return bits

    def decode_cpu(self, bits: np.ndarray) -> np.ndarray:
        return bits

    def encode_gpu(self, bits, grid: Grid):
        return bits

    def decode_gpu(self, bits, grid: Grid):
        return bits


def get_codec(name: str) -> Codec:
    """Construct a codec by CLI name."""
    from hamming import HammingCodec
    from reed_solomon import ReedSolomonCodec

    factories = {"none": IdentityCodec, "hamming": HammingCodec, "rs": ReedSolomonCodec}
    try:
        return factories[name]()
    except KeyError:
        raise ValueError(f"unknown code {name!r}; choose from {sorted(factories)}")
