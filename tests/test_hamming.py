"""Hamming(7,4): matrix structure, single-error correction, GPU vs CPU, theory."""
import itertools

import numpy as np
import pytest
from numba import cuda

import hamming
from bits import random_bits_cpu

ALL_MESSAGES = np.array(list(itertools.product([0, 1], repeat=4)), dtype=np.uint8)  # 16 x 4


def test_generator_and_parity_check_are_orthogonal():
    assert not ((hamming.G.astype(int) @ hamming.H.T) % 2).any()


def test_parity_check_columns_are_distinct_and_nonzero():
    cols = {tuple(c) for c in hamming.H.T}
    assert len(cols) == 7 and (0, 0, 0) not in cols


def test_minimum_distance_is_three():
    codewords = hamming.encode_cpu(ALL_MESSAGES.ravel()).reshape(-1, 7)
    weights = codewords[1:].sum(axis=1)  # linear code: d_min = min nonzero weight
    assert weights.min() == 3


def _all_single_error_cases() -> tuple[np.ndarray, np.ndarray]:
    """Every message, sent clean and with each of the 7 single-bit errors."""
    codewords = hamming.encode_cpu(ALL_MESSAGES.ravel()).reshape(-1, 7)
    errors = np.vstack([np.zeros(7, dtype=np.uint8), np.eye(7, dtype=np.uint8)])  # 8 x 7
    received = (codewords[:, None, :] ^ errors[None, :, :]).reshape(-1, 7)        # 128 x 7
    expected = np.repeat(ALL_MESSAGES, len(errors), axis=0)
    return received.ravel(), expected.ravel()


def test_cpu_corrects_every_single_bit_error():
    received, expected = _all_single_error_cases()
    np.testing.assert_array_equal(hamming.decode_cpu(received), expected)


def test_gpu_corrects_every_single_bit_error(grid):
    received, expected = _all_single_error_cases()
    decoded = hamming.HammingCodec().decode_gpu(cuda.to_device(received), grid).copy_to_host()
    np.testing.assert_array_equal(decoded, expected)


def test_double_errors_are_not_corrected():
    codeword = hamming.encode_cpu(np.array([1, 0, 1, 1], dtype=np.uint8))
    for i, j in itertools.combinations(range(7), 2):
        r = codeword.copy()
        r[[i, j]] ^= 1
        assert not np.array_equal(hamming.decode_cpu(r), [1, 0, 1, 1])


def test_gpu_matches_cpu_on_random_noisy_words(grid):
    rng = np.random.default_rng(11)
    msg = random_bits_cpu(4 * 999, rng)
    codec = hamming.HammingCodec()
    coded = codec.encode_gpu(cuda.to_device(msg), grid).copy_to_host()
    np.testing.assert_array_equal(coded, hamming.encode_cpu(msg))
    noisy = coded ^ (rng.random(coded.size) < 0.1).astype(np.uint8)
    decoded = codec.decode_gpu(cuda.to_device(noisy), grid).copy_to_host()
    np.testing.assert_array_equal(decoded, hamming.decode_cpu(noisy))


def test_post_decoding_ber_matches_monte_carlo_on_bsc():
    p, n_words = 0.05, 200_000
    rng = np.random.default_rng(7)
    msg = random_bits_cpu(4 * n_words, rng)
    coded = hamming.encode_cpu(msg)
    flips = (rng.random(coded.size) < p).astype(np.uint8)
    ber = np.mean(hamming.decode_cpu(coded ^ flips) != msg)
    assert ber == pytest.approx(hamming.post_decoding_ber(p)[0], rel=0.03)


def test_post_decoding_ber_small_p_limit():
    # For small p, double errors dominate. Summed over the C(7,2) = 21
    # weight-2 patterns, decoding leaves 36 wrong info bits; spread over 4
    # info bits that gives Pb ~ (36 / 4) p^2 = 9 p^2.
    p = 1e-4
    assert hamming.post_decoding_ber(p)[0] == pytest.approx(9 * p ** 2, rel=0.01)
