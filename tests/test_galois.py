import numpy as np
import pytest
from numba import cuda

import galois as gf

ALL = np.arange(256, dtype=np.int64)
NONZERO = np.arange(1, 256, dtype=np.int64)
A, B = np.meshgrid(ALL, ALL, indexing="ij")  # every (a, b) pair


def test_exp_table_hits_every_nonzero_element_once():
    # Only true if 0x11D is primitive, i.e. alpha = 2 generates the whole group.
    assert sorted(gf.EXP[:255].tolist()) == list(range(1, 256))
    assert gf.EXP[255] == 1  # alpha^255 = 1


def test_log_inverts_exp():
    assert all(gf.EXP[gf.LOG[a]] == a for a in range(1, 256))


def test_table_mul_matches_carryless_mul_for_all_pairs():
    table = gf.mul_vec(A, B)
    reference = np.array([[gf.mul_carryless(a, b) for b in range(256)] for a in range(256)])
    np.testing.assert_array_equal(table, reference)


def test_scalar_mul_matches_vector_mul():
    for a, b in [(0, 7), (1, 200), (2, 128), (83, 202), (255, 255)]:
        assert gf.mul(a, b) == gf.mul_vec(a, b)


def test_every_nonzero_element_times_its_inverse_is_one():
    assert all(gf.mul(a, gf.inv(a)) == 1 for a in range(1, 256))


def test_inverses_are_unique():
    assert sorted(gf.inv(a) for a in range(1, 256)) == list(range(1, 256))


def test_zero_has_no_inverse():
    with pytest.raises(ZeroDivisionError):
        gf.inv(0)
    with pytest.raises(ZeroDivisionError):
        gf.div(5, 0)


def test_identities_and_zero():
    np.testing.assert_array_equal(gf.mul_vec(ALL, 1), ALL)
    assert not gf.mul_vec(ALL, 0).any()
    assert all(gf.add(a, a) == 0 for a in range(256))  # every element is its own negative


def test_multiplication_is_commutative():
    np.testing.assert_array_equal(gf.mul_vec(A, B), gf.mul_vec(B, A))


def test_multiplication_is_associative_for_all_triples():
    ab = gf.mul_vec(A, B)
    for c in range(256):
        np.testing.assert_array_equal(gf.mul_vec(ab, c), gf.mul_vec(A, gf.mul_vec(B, c)))


def test_multiplication_distributes_over_addition_for_all_triples():
    for c in range(256):
        lhs = gf.mul_vec(A, B ^ c)
        rhs = gf.mul_vec(A, B) ^ gf.mul_vec(A, c)
        np.testing.assert_array_equal(lhs, rhs)


def test_division_undoes_multiplication():
    a, b = np.meshgrid(ALL, NONZERO, indexing="ij")
    for x, y in zip(a.ravel()[::97], b.ravel()[::97]):
        assert gf.div(gf.mul(x, y), y) == x


def test_power():
    assert gf.power(2, 8) == 0x1D  # x^8 = x^4 + x^3 + x^2 + 1 mod 0x11D
    assert gf.power(7, 0) == 1 and gf.power(0, 0) == 1 and gf.power(0, 5) == 0
    assert all(gf.power(a, 255) == 1 for a in range(1, 256))  # Fermat for GF(256)
    assert gf.power(3, -1) == gf.inv(3)


def test_poly_mul_and_eval_agree():
    p, q = [3, 0, 7, 1], [5, 9]
    pq = gf.poly_mul(p, q)
    for x in [0, 1, 2, 77, 255]:
        assert gf.poly_eval(pq, x) == gf.mul(gf.poly_eval(p, x), gf.poly_eval(q, x))


def test_poly_add_pads_shorter_operand():
    assert gf.poly_add([1, 2, 3], [4]) == [1, 2, 3 ^ 4]


def test_poly_divmod_reconstructs_dividend():
    rng = np.random.default_rng(0)
    for _ in range(50):
        dividend = rng.integers(0, 256, size=12).tolist()
        divisor = [int(rng.integers(1, 256))] + rng.integers(0, 256, size=4).tolist()
        q, r = gf.poly_divmod(dividend, divisor)
        assert len(r) == len(divisor) - 1
        assert gf.poly_add(gf.poly_mul(q, divisor), r)[-len(dividend):] == dividend


def test_gpu_mul_and_div_match_cpu_for_all_pairs(grid):
    a, b = A.ravel().astype(np.uint8), B.ravel().astype(np.uint8)
    prod = gf.mul_gpu(cuda.to_device(a), cuda.to_device(b), grid).copy_to_host()
    np.testing.assert_array_equal(prod, gf.mul_vec(a, b))
    quot = gf.div_gpu(cuda.to_device(a), cuda.to_device(b), grid).copy_to_host()
    expected = [gf.div(x, y) if y else 0 for x, y in zip(a.tolist(), b.tolist())]
    np.testing.assert_array_equal(quot, expected)


@cuda.jit
def _poly_eval_kernel(p, xs, exp, log, out):
    for i in range(cuda.grid(1), xs.size, cuda.gridsize(1)):
        out[i] = gf.poly_eval_dev(p, p.size, xs[i], exp, log)


@cuda.jit
def _inv_kernel(xs, exp, log, out):
    for i in range(cuda.grid(1), xs.size, cuda.gridsize(1)):
        out[i] = gf.inv_dev(xs[i], exp, log)


def test_gpu_device_inv_and_poly_eval(grid):
    exp, log = gf.device_tables()
    xs = np.arange(256, dtype=np.uint8)
    out = cuda.device_array(256, dtype=np.uint8)
    _inv_kernel[grid.blocks, grid.threads](cuda.to_device(xs), exp, log, out)
    assert out.copy_to_host()[0] == 0
    np.testing.assert_array_equal(out.copy_to_host()[1:], [gf.inv(a) for a in range(1, 256)])

    p = np.array([3, 0, 7, 1, 200], dtype=np.uint8)
    _poly_eval_kernel[grid.blocks, grid.threads](cuda.to_device(p), cuda.to_device(xs), exp, log, out)
    np.testing.assert_array_equal(out.copy_to_host(), [gf.poly_eval(p.tolist(), x) for x in range(256)])
