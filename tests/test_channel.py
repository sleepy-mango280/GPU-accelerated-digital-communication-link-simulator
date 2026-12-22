import math

import numpy as np
import pytest
from numba import cuda

import channel
from config import SimConfig
from gpu import make_rng_states
from link import CpuLink

P_GB, P_BG = 0.02, 0.2  # test chain: bad fraction 1/11, mean burst 5 symbols


def _runs(mask: np.ndarray) -> np.ndarray:
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return np.nonzero(d == -1)[0] - np.nonzero(d == 1)[0]


def test_burst_probs_are_per_symbol():
    assert channel.burst_probs(16, 10_000, 1) == pytest.approx((1e-4, 1 / 16))
    # 16-QAM carries 4 bits per symbol, so a 16-bit burst lasts 4 symbols.
    assert channel.burst_probs(16, 10_000, 4) == pytest.approx((4e-4, 0.25))


def test_cpu_burst_mask_statistics():
    mask = channel.burst_mask_cpu(2_000_000, P_GB, P_BG, np.random.default_rng(0))
    assert mask.size == 2_000_000
    assert mask.mean() == pytest.approx(P_GB / (P_GB + P_BG), rel=0.03)
    assert _runs(mask).mean() == pytest.approx(1 / P_BG, rel=0.03)
    assert _runs(~mask).mean() == pytest.approx(1 / P_GB, rel=0.03)


def test_cpu_burst_noise_levels():
    n = 400_000
    z = channel.burst_cpu(np.zeros(n, np.complex64), 0.1, 1.0, P_GB, P_BG, np.random.default_rng(1))
    # burst_cpu draws its mask first, so the same seed reproduces the exact mask.
    bad = channel.burst_mask_cpu(n, P_GB, P_BG, np.random.default_rng(1))
    assert np.std(z[~bad].real) == pytest.approx(0.1, rel=0.02)
    assert np.std(z[bad].real) == pytest.approx(math.sqrt(0.01 + 1.0), rel=0.02)


def test_gpu_burst_kernel_statistics(grid):
    # With sigma = 0 the good state adds exactly nothing, so nonzero samples
    # reveal the bad state and the chain can be checked directly.
    n = 12_000
    z = cuda.to_device(np.zeros(n, dtype=np.complex64))
    channel.burst_gpu(z, 0.0, 1.0, P_GB, P_BG, make_rng_states(grid, 3), grid, segment=1_000)
    mask = z.copy_to_host() != 0
    assert mask.mean() == pytest.approx(P_GB / (P_GB + P_BG), rel=0.25)
    assert _runs(mask).mean() == pytest.approx(1 / P_BG, rel=0.25)


def test_rs_cleans_up_bursts_that_hamming_cannot():
    # High SNR: every remaining error comes from a burst. Hamming sees several
    # errors per 7-bit word inside a burst; RS sees a few bad bytes per block.
    def errors(code: str) -> int:
        return CpuLink(SimConfig(mod="qpsk", code=code, burst=True, total_bits=300_000)).run_point(12.0).errors

    assert errors("hamming") > 30
    assert errors("rs") == 0
