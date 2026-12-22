"""Default simulation parameters.

The SNR axis is Eb/N0 in dB: energy per *information* bit over the one-sided
noise power spectral density. Monte-Carlo BER estimates need roughly
100 / BER bits for ~10 % relative accuracy, so ``total_bits`` limits how far
down the curve the results can be trusted (1e7 bits -> BER ~1e-5).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"

DEFAULT_SEED = 1234

# Real GPU: 256 x 256 = 65,536 threads, 4 Mbit chunks (~100 MB of device
# memory per chunk across all stages).
GPU_BLOCKS = 256
GPU_THREADS = 256
GPU_CHUNK_BITS = 1 << 22

# CUDA simulator: every thread is a Python thread, so keep the grid tiny.
SIM_BLOCKS = 4
SIM_THREADS = 32
SIM_CHUNK_BITS = 1 << 16

# Burst channel (Gilbert-Elliott), in channel bits so bursts cover the same
# number of bits for every modulation. A jammer std of 1.0 per dimension is
# 3 dB stronger than the unit-energy signal, so bits inside a burst are
# mostly guesses.
BURST_MEAN_BITS = 16.0
BURST_MEAN_GAP_BITS = 10_000.0
BURST_JAM_STD = 1.0


@dataclass(frozen=True)
class SimConfig:
    """Everything needed to reproduce one BER-vs-SNR run."""

    mod: str = "bpsk"
    code: str = "none"
    snr_start_db: float = 0.0
    snr_stop_db: float = 10.0
    snr_step_db: float = 1.0
    total_bits: int = 1_000_000
    chunk_bits: int = GPU_CHUNK_BITS
    blocks: int = GPU_BLOCKS
    threads: int = GPU_THREADS
    seed: int = DEFAULT_SEED
    burst: bool = False
    burst_mean_bits: float = BURST_MEAN_BITS
    burst_gap_bits: float = BURST_MEAN_GAP_BITS
    burst_jam_std: float = BURST_JAM_STD

    def snr_points(self) -> np.ndarray:
        """Inclusive Eb/N0 grid in dB, e.g. 0, 1, ..., 10."""
        n = int(round((self.snr_stop_db - self.snr_start_db) / self.snr_step_db)) + 1
        return self.snr_start_db + self.snr_step_db * np.arange(max(n, 1))

    def for_simulator(self) -> "SimConfig":
        """Shrink the launch grid and chunks for the CUDA simulator."""
        return replace(
            self,
            blocks=min(self.blocks, SIM_BLOCKS),
            threads=min(self.threads, SIM_THREADS),
            chunk_bits=min(self.chunk_bits, SIM_CHUNK_BITS),
        )


def point_seed(seed: int, ebn0_db: float) -> int:
    """Derive an independent, reproducible seed for one SNR point.

    Hashing (seed, SNR) means a point's result does not depend on which other
    points were simulated in the same run.
    """
    ss = np.random.SeedSequence([seed, int(round(ebn0_db * 1000)) & 0xFFFFFFFF])
    return int(ss.generate_state(1, dtype=np.uint64)[0] >> 1)
