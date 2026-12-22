import numpy as np
import pytest
from numba import cuda

import bits as bitops
import galois as gf
import reed_solomon as rs

RNG_SEED = 2024


def _message(rng) -> np.ndarray:
    return rng.integers(0, 256, rs.K, dtype=np.uint8)


def _corrupt(codeword: np.ndarray, positions, rng) -> np.ndarray:
    r = codeword.copy()
    r[positions] ^= rng.integers(1, 256, len(positions), dtype=np.uint8)  # nonzero: really an error
    return r


def test_generator_is_monic_degree_32_with_roots_alpha_0_to_31():
    g = rs.GENERATOR
    assert len(g) == rs.NSYM + 1 and g[0] == 1
    assert all(gf.poly_eval(g, gf.power(2, i)) == 0 for i in range(rs.NSYM))
    assert gf.poly_eval(g, gf.power(2, rs.NSYM)) != 0


def test_encoding_is_systematic_and_divisible_by_generator():
    rng = np.random.default_rng(RNG_SEED)
    msg = _message(rng)
    cw = rs.encode_block(msg)
    assert len(cw) == rs.N
    np.testing.assert_array_equal(cw[: rs.K], msg)
    _, remainder = gf.poly_divmod(cw.tolist(), rs.GENERATOR)
    assert not any(remainder)
    assert not rs.syndromes_cpu(cw).any()


def test_shift_register_encoder_matches_polynomial_division():
    rng = np.random.default_rng(RNG_SEED)
    msgs = rng.integers(0, 256, rs.K * 5, dtype=np.uint8)
    expected = np.concatenate([rs.encode_block(m) for m in msgs.reshape(-1, rs.K)])
    np.testing.assert_array_equal(rs.encode_bytes_cpu(msgs), expected)


@pytest.mark.parametrize("n_errors", range(0, rs.T + 1))
def test_corrects_any_up_to_16_byte_errors(n_errors):
    rng = np.random.default_rng(RNG_SEED + n_errors)
    for _ in range(10):
        msg = _message(rng)
        rx = _corrupt(rs.encode_block(msg), rng.choice(rs.N, n_errors, replace=False), rng)
        decoded, status = rs.decode_block(rx)
        assert status == n_errors
        np.testing.assert_array_equal(decoded, msg)


@pytest.mark.parametrize("positions", [
    list(range(16)),                 # burst at the start
    list(range(rs.N - 16, rs.N)),    # all in the parity bytes
    list(range(100, 116)),           # burst in the middle
    [0, rs.N - 1],                   # first and last byte
])
def test_corrects_structured_error_patterns(positions):
    rng = np.random.default_rng(RNG_SEED)
    msg = _message(rng)
    decoded, status = rs.decode_block(_corrupt(rs.encode_block(msg), positions, rng))
    assert status == len(positions)
    np.testing.assert_array_equal(decoded, msg)


def test_reports_failure_at_17_byte_errors():
    rng = np.random.default_rng(RNG_SEED)
    msg = _message(rng)
    cw = rs.encode_block(msg)
    for _ in range(200):
        rx = _corrupt(cw, rng.choice(rs.N, rs.T + 1, replace=False), rng)
        decoded, status = rs.decode_block(rx)
        assert status == -1
        np.testing.assert_array_equal(decoded, rx[: rs.K])  # failure passes the message through


@pytest.mark.parametrize("n_errors", [18, 24, 32, 100])
def test_reports_failure_beyond_17_byte_errors(n_errors):
    rng = np.random.default_rng(RNG_SEED + n_errors)
    cw = rs.encode_block(_message(rng))
    for _ in range(20):
        _, status = rs.decode_block(_corrupt(cw, rng.choice(rs.N, n_errors, replace=False), rng))
        assert status == -1


def test_batch_decoder_matches_single_block_decoder():
    rng = np.random.default_rng(RNG_SEED)
    counts = [0, 2, 16, 17, 40]
    blocks = [_corrupt(rs.encode_block(_message(rng)), rng.choice(rs.N, c, replace=False), rng)
              for c in counts]
    out, status = rs.decode_bytes_cpu(np.concatenate(blocks))
    for w, block in enumerate(blocks):
        msg, st = rs.decode_block(block)
        assert status[w] == st
        np.testing.assert_array_equal(out[w * rs.K:(w + 1) * rs.K], msg)


def test_gpu_encoder_matches_cpu(grid):
    msgs = np.random.default_rng(RNG_SEED).integers(0, 256, rs.K * 6, dtype=np.uint8)
    gpu = rs.encode_bytes_gpu(cuda.to_device(msgs), grid).copy_to_host()
    np.testing.assert_array_equal(gpu, rs.encode_bytes_cpu(msgs))


def test_gpu_decoder_corrects_0_to_16_and_fails_at_17(grid):
    rng = np.random.default_rng(RNG_SEED)
    counts = list(range(rs.T + 1)) + [rs.T + 1, rs.T + 1, rs.T + 1, 30]
    msgs = [_message(rng) for _ in counts]
    rx = np.concatenate([_corrupt(rs.encode_block(m), rng.choice(rs.N, c, replace=False), rng)
                         for m, c in zip(msgs, counts)])
    out, status = rs.decode_bytes_gpu(cuda.to_device(rx), grid)
    out, status = out.copy_to_host().reshape(-1, rs.K), status.copy_to_host()
    expected_status = [c if c <= rs.T else -1 for c in counts]
    assert status.tolist() == expected_status
    for w, c in enumerate(counts):
        if c <= rs.T:
            np.testing.assert_array_equal(out[w], msgs[w])
    cpu_out, cpu_status = rs.decode_bytes_cpu(rx)
    np.testing.assert_array_equal(out.ravel(), cpu_out)
    np.testing.assert_array_equal(status, cpu_status)


def test_gpu_bit_packing_matches_numpy(grid):
    b = np.random.default_rng(RNG_SEED).integers(0, 2, 8 * 301, dtype=np.uint8)
    packed = bitops.pack_bits_gpu(cuda.to_device(b), grid)
    np.testing.assert_array_equal(packed.copy_to_host(), np.packbits(b))
    np.testing.assert_array_equal(bitops.unpack_bits_gpu(packed, grid).copy_to_host(), b)


def test_codec_round_trip_on_bits_cpu_and_gpu(grid):
    codec = rs.ReedSolomonCodec()
    b = np.random.default_rng(RNG_SEED).integers(0, 2, codec.k * 2, dtype=np.uint8)
    coded = codec.encode_cpu(b)
    assert coded.size == codec.n * 2
    noisy = coded.copy()
    noisy[[5, 900, 2100, 4000]] ^= 1  # a few bit errors -> a few byte errors per block
    np.testing.assert_array_equal(codec.decode_cpu(noisy), b)
    gpu_coded = codec.encode_gpu(cuda.to_device(b), grid).copy_to_host()
    np.testing.assert_array_equal(gpu_coded, coded)
    np.testing.assert_array_equal(codec.decode_gpu(cuda.to_device(noisy), grid).copy_to_host(), b)


def test_post_decoding_ber_matches_monte_carlo_on_bsc():
    # p = 0.008 -> ~16 wrong bytes per block on average, so about half the
    # blocks fail: the regime where the formula matters. With ~1250 failed
    # blocks the BER estimate has ~2.5 % relative noise, so 10 % is ~4 sigma.
    p, n_blocks = 0.008, 3000
    rng = np.random.default_rng(RNG_SEED)
    codec = rs.ReedSolomonCodec()
    msg = rng.integers(0, 2, codec.k * n_blocks, dtype=np.uint8)
    coded = codec.encode_cpu(msg)
    noisy = coded ^ (rng.random(coded.size) < p).astype(np.uint8)
    ber = np.mean(codec.decode_cpu(noisy) != msg)
    assert ber == pytest.approx(rs.post_decoding_ber(p)[0], rel=0.10)
