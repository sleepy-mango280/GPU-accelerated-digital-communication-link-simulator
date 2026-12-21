"""Text/bit conversion, random bits and error counting (CPU and GPU)."""
import numpy as np
from numba import cuda

import bits
from gpu import make_rng_states


def test_text_round_trip_including_utf8():
    msg = "hello world ✓ – ünïcødé"
    assert bits.bits_to_text(bits.text_to_bits(msg)) == msg


def test_text_to_bits_is_msb_first():
    assert bits.text_to_bits("A").tolist() == [0, 1, 0, 0, 0, 0, 0, 1]  # 0x41


def test_error_count_gpu_matches_cpu(grid):
    rng = np.random.default_rng(1)
    a = bits.random_bits_cpu(5003, rng)
    b = bits.random_bits_cpu(5003, rng)
    gpu = bits.count_bit_errors_gpu(cuda.to_device(a), cuda.to_device(b), grid)
    assert gpu == bits.count_bit_errors_cpu(a, b)


def test_gpu_random_bits_are_balanced_and_reproducible(grid):
    # Kept small: under the CUDA simulator every random draw runs as Python.
    first = bits.random_bits_gpu(4000, make_rng_states(grid, 42), grid).copy_to_host()
    again = bits.random_bits_gpu(4000, make_rng_states(grid, 42), grid).copy_to_host()
    assert set(np.unique(first)) <= {0, 1}
    assert abs(first.mean() - 0.5) < 0.04  # ~5 sigma for 4000 fair bits
    np.testing.assert_array_equal(first, again)
