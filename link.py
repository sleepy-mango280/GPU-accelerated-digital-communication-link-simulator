"""The end-to-end link and the Monte-Carlo BER estimate.

    info bits -> encoder -> modulator -> channel -> demodulator -> decoder -> info bits'

    BER(Eb/N0) ~= (number of positions where bits != bits') / (number of bits)

Each SNR point streams ``total_bits`` through the link in chunks. A chunk
size is a whole number of codewords and fills a whole number of symbols.
On the GPU every stage reads and writes device arrays, so the only
device->host transfer per chunk is the 8-byte error count.

The GPU and CPU links run identical math, but their random number generators
differ (xoroshiro128+ vs PCG64). They therefore agree statistically, not
bit for bit.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

import bits as bitops
import channel
import modulation
from codes import Codec, code_rate, get_codec
from config import SimConfig, point_seed
from gpu import Grid, make_rng_states


@dataclass(frozen=True)
class BerPoint:
    ebn0_db: float
    bits: int
    errors: int

    @property
    def ber(self) -> float:
        return self.errors / self.bits if self.bits else float("nan")


def info_granule(codec: Codec, k_mod: int) -> int:
    """Smallest info-bit count that is whole codewords AND whole symbols."""
    codewords = k_mod // math.gcd(codec.n, k_mod)
    return codec.k * codewords


def chunk_plan(total_bits: int, chunk_bits: int, granule: int) -> list[int]:
    """Split ``total_bits`` (rounded up to the granule) into granule-aligned chunks."""
    total = -(-total_bits // granule) * granule
    chunk = max(granule, (chunk_bits // granule) * granule)
    sizes = [chunk] * (total // chunk)
    if total % chunk:
        sizes.append(total % chunk)
    return sizes


class Link(ABC):
    """Shared driver; subclasses implement one chunk on their backend."""

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.codec = get_codec(cfg.code)
        self.table = modulation.get_constellation(cfg.mod)
        self.k_mod = modulation.bits_per_symbol(self.table)
        self.rate = code_rate(self.codec)
        self.p_gb, self.p_bg = channel.burst_probs(cfg.burst_mean_bits, cfg.burst_gap_bits, self.k_mod)

    def sigma(self, ebn0_db: float) -> float:
        return channel.ebn0_db_to_sigma(ebn0_db, self.k_mod, self.rate)

    def run_point(self, ebn0_db: float) -> BerPoint:
        self.reseed(point_seed(self.cfg.seed, ebn0_db))
        sigma = self.sigma(ebn0_db)
        plan = chunk_plan(self.cfg.total_bits, self.cfg.chunk_bits,
                          info_granule(self.codec, self.k_mod))
        errors = sum(self.run_chunk(n, sigma) for n in plan)
        return BerPoint(float(ebn0_db), sum(plan), errors)

    def run_curve(self, snr_db: np.ndarray,
                  progress: Callable[[BerPoint], None] | None = None) -> list[BerPoint]:
        points = []
        for snr in snr_db:
            points.append(self.run_point(float(snr)))
            if progress:
                progress(points[-1])
        return points

    @abstractmethod
    def reseed(self, seed: int) -> None: ...

    @abstractmethod
    def send(self, tx: np.ndarray, sigma: float) -> np.ndarray:
        """Send specific info bits (a NumPy array) through the link; return the received bits."""

    @abstractmethod
    def run_chunk(self, n_bits: int, sigma: float) -> int:
        """Send ``n_bits`` random info bits through the link; return the error count."""


class CpuLink(Link):
    """NumPy reference implementation of every stage."""

    def __init__(self, cfg: SimConfig):
        super().__init__(cfg)
        self.rng = np.random.default_rng(cfg.seed)  # replaced per SNR point by reseed()

    def reseed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def add_noise(self, syms: np.ndarray, sigma: float) -> np.ndarray:
        if self.cfg.burst:
            return channel.burst_cpu(syms, sigma, self.cfg.burst_jam_std, self.p_gb, self.p_bg, self.rng)
        return channel.awgn_cpu(syms, sigma, self.rng)

    def transmit(self, tx: np.ndarray, sigma: float) -> np.ndarray:
        coded = self.codec.encode_cpu(tx)
        rx_syms = self.add_noise(modulation.modulate_cpu(coded, self.table), sigma)
        return self.codec.decode_cpu(modulation.demodulate_cpu(rx_syms, self.table))

    def send(self, tx: np.ndarray, sigma: float) -> np.ndarray:
        return self.transmit(np.asarray(tx, dtype=np.uint8), sigma)

    def run_chunk(self, n_bits: int, sigma: float) -> int:
        tx = bitops.random_bits_cpu(n_bits, self.rng)
        return bitops.count_bit_errors_cpu(tx, self.transmit(tx, sigma))


class GpuLink(Link):
    """Numba CUDA implementation; data stays on the device between stages."""

    def __init__(self, cfg: SimConfig):
        from numba import cuda

        super().__init__(cfg)
        self.grid = Grid(cfg.blocks, cfg.threads)
        self.table_dev = cuda.to_device(self.table)
        self.states = None  # xoroshiro128+ states, created per SNR point by reseed()

    def reseed(self, seed: int) -> None:
        self.states = make_rng_states(self.grid, seed)

    def transmit(self, tx_dev, sigma: float):
        g = self.grid
        coded = self.codec.encode_gpu(tx_dev, g)
        syms = modulation.modulate_gpu(coded, self.table_dev, self.k_mod, g)
        if self.cfg.burst:
            channel.burst_gpu(syms, sigma, self.cfg.burst_jam_std, self.p_gb, self.p_bg, self.states, g)
        else:
            channel.awgn_gpu(syms, sigma, self.states, g)
        rx = modulation.demodulate_gpu(syms, self.table_dev, self.k_mod, g)
        return self.codec.decode_gpu(rx, g)

    def send(self, tx: np.ndarray, sigma: float) -> np.ndarray:
        from numba import cuda

        return self.transmit(cuda.to_device(np.asarray(tx, dtype=np.uint8)), sigma).copy_to_host()

    def run_chunk(self, n_bits: int, sigma: float) -> int:
        tx = bitops.random_bits_gpu(n_bits, self.states, self.grid)
        return bitops.count_bit_errors_gpu(tx, self.transmit(tx, sigma), self.grid)


def make_link(cfg: SimConfig, use_gpu: bool) -> Link:
    return GpuLink(cfg) if use_gpu else CpuLink(cfg)
