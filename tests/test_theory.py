"""Q-function, noise scaling, and simulated BER vs theory."""
import math

import numpy as np
import pytest
from numba import cuda

import channel
import theory
from config import SimConfig
from gpu import make_rng_states
from link import CpuLink, GpuLink

X = np.array([-2.0, -0.5, 0.0, 0.3, 1.0, 2.5, 4.0, 6.0, 8.0])
EXACT = np.array([0.5 * math.erfc(v / math.sqrt(2)) for v in X])


@pytest.mark.parametrize("q", [theory.q_function_cpu, theory.q_function_gpu])
def test_q_function_matches_erfc(q):
    np.testing.assert_allclose(q(X), EXACT, rtol=1e-10)


def test_bpsk_reference_values():
    ber = theory.ber_bpsk([0.0, 8.0], use_gpu=False)
    assert ber[0] == pytest.approx(7.865e-2, rel=1e-3)
    assert ber[1] == pytest.approx(1.909e-4, rel=1e-3)


def test_sigma_accounts_for_code_rate():
    uncoded = channel.ebn0_db_to_sigma(3.0, bits_per_symbol=1)
    assert uncoded == pytest.approx(math.sqrt(1 / (2 * 10 ** 0.3)))
    # Rate 1/2 halves the energy per coded bit -> noise std grows by sqrt(2).
    assert channel.ebn0_db_to_sigma(3.0, 1, 0.5) == pytest.approx(uncoded * math.sqrt(2))


def test_gpu_awgn_has_requested_std(grid):
    z = cuda.to_device(np.zeros(4000, dtype=np.complex64))
    channel.awgn_gpu(z, 0.5, make_rng_states(grid, 5), grid)
    z = z.copy_to_host()
    # Sample std of 4000 normals has ~1.1 % relative error; 5 % is ~4.5 sigma.
    assert z.real.std() == pytest.approx(0.5, rel=0.05)
    assert z.imag.std() == pytest.approx(0.5, rel=0.05)


def _check_against_theory(link, ebn0_db, n_sigma=4.0):
    pt = link.run_point(ebn0_db)
    expected = theory.theoretical_ber(link.cfg.mod, link.cfg.code, [ebn0_db], use_gpu=False)[0]
    # Binomial error count: std = sqrt(N p (1-p)).
    tol = n_sigma * math.sqrt(pt.bits * expected * (1 - expected))
    assert abs(pt.errors - pt.bits * expected) < tol, (pt, expected)


@pytest.mark.parametrize("code,ebn0_db", [("none", 0.0), ("none", 6.0),
                                          ("hamming", 2.0), ("hamming", 6.0)])
def test_cpu_link_matches_theory(code, ebn0_db):
    _check_against_theory(CpuLink(SimConfig(code=code, total_bits=400_000)), ebn0_db)


@pytest.mark.parametrize("code", ["none", "hamming"])
def test_gpu_link_matches_theory(code, grid):
    cfg = SimConfig(code=code, total_bits=2_000, blocks=grid.blocks, threads=grid.threads)
    _check_against_theory(GpuLink(cfg), 0.0)
