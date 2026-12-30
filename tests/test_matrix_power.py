import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# n covers identity (0), single (1), and even/odd repeated squaring.
MATRIX_POWER_EXPONENTS = [0, 1, 2, 3, 5, 8]


# Negative powers require a matrix inverse, which torch only supports for
# float32/float64, so they are exercised separately.
MATRIX_POWER_NEG_EXPONENTS = [-1, -3]


# (batch_shape, matrix_dim). Covers unbatched, batched and stacked-batch cases.
MATRIX_POWER_SHAPES = [
    ((), 2),
    ((), 8),
    ((), 32),
    ((4,), 16),
    ((2, 3), 8),
]


def _make_input(shape, dim, dtype):
    # Build a well-conditioned matrix close to the identity so that repeated
    # squaring keeps element magnitudes bounded. Unit-variance gaussians would
    # blow up geometrically with n and lose all precision in low-precision dtypes.
    eye = torch.eye(dim, dtype=dtype, device=flag_gems.device)
    return torch.randn(shape, dtype=dtype, device=flag_gems.device) * 0.1 + eye


def _matrix_power_golden(inp, n):
    """Reference result for matrix_power.

    ``n == 0`` is the identity matrix, but torch's on-device kernel for that
    case is unreliable once the input is batched: on the kunlunxin/xmlir stack
    it only fills the first batch and leaves the remaining ones as a copy of the
    input. Compute the identity golden on the host, where it is always exact.
    """
    if n == 0:
        ref = torch.matrix_power(inp.cpu(), n)
        return ref if utils.TO_CPU else ref.to(inp.device)
    return torch.matrix_power(inp, n)


@pytest.mark.matrix_power
@pytest.mark.parametrize("batch_shape, dim", MATRIX_POWER_SHAPES)
@pytest.mark.parametrize("n", MATRIX_POWER_EXPONENTS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matrix_power(batch_shape, dim, n, dtype):
    shape = (*batch_shape, dim, dim)
    res_inp = _make_input(shape, dim, dtype)
    # Compare against torch in the same dtype: matrix_power chains matmuls via
    # repeated squaring, so an upcast reference would accumulate far less
    # rounding than the low-precision gems path.
    ref_inp = utils.to_reference(res_inp)

    ref_out = _matrix_power_golden(ref_inp, n)
    res_out = flag_gems.matrix_power(res_inp, n)

    # Accumulated error scales with the matrix dimension and the number of products.
    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=dim * max(n, 1))


@pytest.mark.matrix_power
@pytest.mark.parametrize("batch_shape, dim", MATRIX_POWER_SHAPES)
@pytest.mark.parametrize("n", MATRIX_POWER_NEG_EXPONENTS)
# Negative powers require matrix inversion via lu_factor/lu_solve, which torch
# only supports for float32/float64 (bf16/fp16 inverse is not supported by torch).
@pytest.mark.parametrize("dtype", [torch.float32])
def test_matrix_power_negative(batch_shape, dim, n, dtype):
    shape = (*batch_shape, dim, dim)
    res_inp = _make_input(shape, dim, dtype)
    ref_inp = utils.to_reference(res_inp)

    ref_out = torch.matrix_power(ref_inp, n)
    res_out = flag_gems.matrix_power(res_inp, n)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=dim * abs(n))


@pytest.mark.matrix_power_out
@pytest.mark.parametrize("batch_shape, dim", MATRIX_POWER_SHAPES)
@pytest.mark.parametrize("n", MATRIX_POWER_EXPONENTS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matrix_power_out(batch_shape, dim, n, dtype):
    shape = (*batch_shape, dim, dim)
    res_inp = _make_input(shape, dim, dtype)
    ref_inp = utils.to_reference(res_inp)

    ref_out = _matrix_power_golden(ref_inp, n)

    res_out = torch.empty_like(res_inp)
    out_pointer = res_out.data_ptr()
    result = flag_gems.matrix_power_out(res_inp, n, out=res_out)
    assert result is res_out
    assert result.device == res_inp.device
    assert result.data_ptr() == out_pointer

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=dim * max(n, 1))


@pytest.mark.matrix_power
@pytest.mark.parametrize("dim,n", [(2, 2), (2, 3), (8, 2), (8, 8)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matrix_power_small_k(dim, n, dtype):
    """Regression: small-K powers must not let AABS shrink the dot's TILE_K."""
    inp = _make_input((), dim, dtype)
    ref_inp = utils.to_reference(inp)
    ref_out = _matrix_power_golden(ref_inp, n)
    res_out = flag_gems.matrix_power(inp, n)
    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=dim * max(n, 1))


@pytest.mark.matrix_power_out
@pytest.mark.parametrize("batch_shape, dim", MATRIX_POWER_SHAPES)
@pytest.mark.parametrize("n", MATRIX_POWER_NEG_EXPONENTS)
@pytest.mark.parametrize("dtype", [torch.float32])
def test_matrix_power_out_negative(batch_shape, dim, n, dtype):
    shape = (*batch_shape, dim, dim)
    res_inp = _make_input(shape, dim, dtype)
    ref_inp = utils.to_reference(res_inp)

    ref_out = torch.matrix_power(ref_inp, n)
    res_out = torch.empty_like(res_inp)
    out_pointer = res_out.data_ptr()
    result = flag_gems.matrix_power_out(res_inp, n, out=res_out)
    assert result is res_out
    assert result.data_ptr() == out_pointer

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=dim * abs(n))


@pytest.mark.matrix_power_out
def test_matrix_power_out_negative_singular_raises():
    inp = torch.zeros((2, 2), dtype=torch.float32, device=flag_gems.device)
    out = torch.empty_like(inp)
    with pytest.raises(
        RuntimeError, match=r"(?i)diagonal element is zero|singular|zero|invertible"
    ):
        flag_gems.matrix_power_out(inp, -1, out=out)


@pytest.mark.matrix_power_out
@pytest.mark.parametrize("n", [0, 1, 2, 5])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matrix_power_out_alias_and_noncontiguous(n, dtype, caplog):
    shape = (2, 16, 16)
    base_inp = _make_input(shape, 16, dtype)
    ref_inp = utils.to_reference(base_inp)
    ref_out = _matrix_power_golden(ref_inp, n)

    # Alias: out is input (must not overwrite input prematurely).
    aliased = base_inp.clone()
    aliased_ptr = aliased.data_ptr()
    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.matrix_power_out)
    ):
        res_alias = flag_gems.matrix_power_out(aliased, n, out=aliased)
    assert (
        f"{utils.gems_log_prefix(flag_gems.matrix_power_out)} MATRIX_POWER_OUT"
        in caplog.text
    )
    assert res_alias is aliased
    assert res_alias.data_ptr() == aliased_ptr
    utils.gems_assert_close(res_alias, ref_out, dtype, reduce_dim=16 * max(n, 1))

    # Non-contiguous transposed input and non-contiguous transposed out.
    nc_inp = base_inp.transpose(-1, -2)
    ref_nc = _matrix_power_golden(utils.to_reference(nc_inp), n)
    nc_out = torch.empty_like(base_inp).transpose(-1, -2)
    nc_ptr = nc_out.data_ptr()
    res_nc = flag_gems.matrix_power_out(nc_inp, n, out=nc_out)
    assert res_nc is nc_out
    assert res_nc.data_ptr() == nc_ptr
    utils.gems_assert_close(res_nc, ref_nc, dtype, reduce_dim=16 * max(n, 1))
