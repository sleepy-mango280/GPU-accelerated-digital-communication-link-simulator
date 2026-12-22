import numpy as np
import pytest
from numba import cuda

import modulation as mod
from bits import random_bits_cpu


@pytest.mark.parametrize("name", sorted(mod.CONSTELLATIONS))
def test_unit_average_energy(name):
    table = mod.get_constellation(name)
    assert np.mean(np.abs(table) ** 2) == pytest.approx(1.0)


def test_bpsk_mapping():
    np.testing.assert_array_equal(mod.modulate_cpu(np.array([0, 1, 1, 0]), mod.bpsk_table()),
                                  [1, -1, -1, 1])


@pytest.mark.parametrize("name", sorted(mod.CONSTELLATIONS))
def test_points_are_distinct(name):
    table = mod.get_constellation(name)
    assert len(np.unique(table)) == len(table)


@pytest.mark.parametrize("name", ["qpsk", "16qam"])
def test_gray_coding_nearest_neighbours_differ_in_one_bit(name):
    table = mod.get_constellation(name)
    dist = np.abs(table[:, None] - table[None, :])
    d_min = dist[dist > 0].min()
    pairs = np.argwhere(np.isclose(dist, d_min))
    assert len(pairs) > 0
    for a, b in pairs:
        assert bin(int(a) ^ int(b)).count("1") == 1, (name, a, b)


def test_16qam_layout():
    table = mod.qam16_table() * np.sqrt(10)
    assert sorted(set(np.round(table.real).astype(int))) == [-3, -1, 1, 3]
    assert sorted(set(np.round(table.imag).astype(int))) == [-3, -1, 1, 3]
    assert table[0b0000] == pytest.approx(-3 - 3j)   # Gray 4-PAM: 00 -> -3
    assert table[0b1010] == pytest.approx(3 + 3j)    # 10 -> +3


@pytest.mark.parametrize("name", sorted(mod.CONSTELLATIONS))
def test_noiseless_round_trip_cpu(name):
    table = mod.get_constellation(name)
    b = random_bits_cpu(mod.bits_per_symbol(table) * 1000, np.random.default_rng(0))
    np.testing.assert_array_equal(mod.demodulate_cpu(mod.modulate_cpu(b, table), table), b)


@pytest.mark.parametrize("name", sorted(mod.CONSTELLATIONS))
def test_gpu_matches_cpu_with_noise(name, grid):
    table = mod.get_constellation(name)
    k = mod.bits_per_symbol(table)
    rng = np.random.default_rng(3)
    b = random_bits_cpu(k * 1001, rng)
    td = cuda.to_device(table)
    syms = mod.modulate_gpu(cuda.to_device(b), td, k, grid).copy_to_host()
    np.testing.assert_array_equal(syms, mod.modulate_cpu(b, table))
    noisy = (syms + 0.6 * (rng.standard_normal(syms.size) + 1j * rng.standard_normal(syms.size)))
    noisy = noisy.astype(np.complex64)
    rx = mod.demodulate_gpu(cuda.to_device(noisy), td, k, grid).copy_to_host()
    np.testing.assert_array_equal(rx, mod.demodulate_cpu(noisy, table))


def test_unknown_modulation_is_rejected():
    with pytest.raises(ValueError, match="unknown modulation"):
        mod.get_constellation("ofdm")
