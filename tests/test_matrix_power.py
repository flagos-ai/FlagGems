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
@pytest.mark.parametrize("dim", [2, 16, 33, 64])
def test_matrix_power_out_negative_singular_raises(dim):
    # Only the second batch is singular. Exercise both LU implementations.
    inp = torch.eye(dim, dtype=torch.float32, device=flag_gems.device).repeat(2, 1, 1)
    inp[1, -1, -1] = 0
    out = torch.full_like(inp, -7)
    # Backends can report the failed pivot in either LU or the inverse.
    with pytest.raises(
        RuntimeError,
        match=r"(?i)singular|not invertible|diagonal element.*zero|U\[.*\] is zero",
    ):
        flag_gems.matrix_power_out(inp, -1, out=out)
    # A failed factorization must not publish even the first (valid) batch.
    assert torch.all(out == -7)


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


@pytest.mark.matrix_power_out
@pytest.mark.parametrize(
    "shape,n", [((0, 5, 5), 5), ((2, 3, 17, 17), 13), ((2, 65, 65), 6), ((129, 129), 0)]
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matrix_power_out_strided_storage(shape, n, dtype):
    dim = shape[-1]
    inp = _make_input(shape, dim, dtype)
    # Keep a guard element after every output, including the last tile.
    storage = torch.full((*shape[:-1], 2 * dim), -7, device=inp.device, dtype=dtype)
    out = storage[..., ::2]
    ptr = out.data_ptr()
    ref = _matrix_power_golden(utils.to_reference(inp), n)
    result = flag_gems.matrix_power_out(inp, n, out=out)
    assert result is out and result.data_ptr() == ptr
    assert torch.all(storage[..., 1::2] == -7)
    utils.gems_assert_close(result, ref, dtype, reduce_dim=dim * max(n, 1))


@pytest.mark.matrix_power_out
@pytest.mark.parametrize("dim", [64, 65])
def test_matrix_power_out_pivoted_inverse(dim):
    # Multiple row interchanges with both full and partial column blocks.
    inp = torch.eye(dim, dtype=torch.float32, device=flag_gems.device).roll(1, 0)
    out = torch.empty_like(inp)
    result = flag_gems.matrix_power_out(inp, -1, out=out)
    assert result is out
    utils.gems_assert_close(result, utils.to_reference(inp.T), inp.dtype)


@pytest.mark.matrix_power_out
def test_matrix_power_out_dispatch(caplog):
    inp = _make_input((2, 33, 33), 33, torch.float32)
    out = torch.empty_like(inp)
    ref = _matrix_power_golden(utils.to_reference(inp), 5)
    op = flag_gems.matrix_power_out
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(op)):
        with utils.scoped_reduction_registration("matrix_power_out"):
            result = torch.ops.aten.matrix_power.out(inp, 5, out=out)
    assert result is out
    assert f"{utils.gems_log_prefix(op)} MATRIX_POWER_OUT" in caplog.text
    utils.gems_assert_close(result, ref, inp.dtype, reduce_dim=33 * 5)


@pytest.mark.matrix_power_out
@pytest.mark.parametrize("n", [0, 1, 5, 13])
def test_matrix_power_out_repeated_storage(n):
    # A cached launch must follow the current pointers and their alignment.
    dim = 33
    dtype = torch.float32
    shape = (2, dim, dim)
    count = 2 * dim * dim
    for offset in (0, 1, 0):
        src = torch.empty(count + 1, dtype=dtype, device=flag_gems.device)
        stop = offset + count
        inp = src[offset:stop].view(shape)
        inp.copy_(_make_input(shape, dim, dtype))
        buf = torch.full_like(src, -7)
        out = buf[offset:stop].view(shape)
        ref = _matrix_power_golden(utils.to_reference(inp), n)
        result = flag_gems.matrix_power_out(inp, n, out=out)
        assert result is out
        assert buf[0 if offset else -1].item() == -7
        utils.gems_assert_close(result, ref, dtype, reduce_dim=dim * max(n, 1))


@pytest.mark.matrix_power_out
@pytest.mark.parametrize("dim", [33, 64])
@pytest.mark.parametrize("n", [-1, -3])
def test_matrix_power_out_batched_pivots(dim, n):
    # Force row interchanges on distinct, well-conditioned matrices.
    shape = (3, dim, dim)
    inp = torch.randn(shape, dtype=torch.float32, device=flag_gems.device) / dim
    inp += torch.eye(dim, dtype=inp.dtype, device=inp.device)
    inp = inp.roll(1, -2)
    ref = _matrix_power_golden(utils.to_reference(inp), n)
    out = torch.empty_like(inp)
    result = flag_gems.matrix_power_out(inp, n, out=out)
    assert result is out
    utils.gems_assert_close(result, ref, inp.dtype, reduce_dim=dim * abs(n))


@pytest.mark.matrix_power_out
def test_matrix_power_out_scoped_reuse():
    # Exercise a warm dispatch, a changed layout, and restoration on scope exit.
    inp = _make_input((2, 33, 33), 33, torch.float32)
    other = _make_input(inp.shape, 33, torch.float32)
    out = torch.empty_like(inp)
    ref = _matrix_power_golden(utils.to_reference(inp), 5)
    with utils.scoped_reduction_registration("matrix_power_out"):
        for x in (inp, other, other.transpose(-2, -1)):
            assert torch.matrix_power(x, 1, out=out) is out
            torch.testing.assert_close(out, x, rtol=0, atol=0)
        assert torch.matrix_power(inp, 5, out=out) is out
        utils.gems_assert_close(out, ref, inp.dtype, reduce_dim=33 * 5)
        assert torch.matrix_power(other, 1, out=other) is other
    # Outside the registration scope the native implementation is live again.
    assert torch.matrix_power(inp, 1, out=out) is out
    torch.testing.assert_close(out, inp, rtol=0, atol=0)


@pytest.mark.matrix_power_out
@pytest.mark.parametrize("layout", ["alias", "transpose", "offset"])
def test_matrix_power_out_inverse_storage(layout):
    dim = 64
    shape = (2, dim, dim)
    inp = torch.randn(shape, dtype=torch.float32, device=flag_gems.device) / dim
    inp += torch.eye(dim, dtype=inp.dtype, device=inp.device)
    ref = _matrix_power_golden(utils.to_reference(inp), -1)
    if layout == "alias":
        out = inp
    elif layout == "transpose":
        out = torch.empty_like(inp).transpose(-2, -1)
    else:
        storage = torch.full((inp.numel() + 1,), -7, dtype=inp.dtype, device=inp.device)
        out = storage[1:].view(shape)
    ptr = out.data_ptr()
    result = flag_gems.matrix_power_out(inp, -1, out=out)
    assert result is out and out.data_ptr() == ptr
    if layout == "offset":
        assert storage[0].item() == -7
    utils.gems_assert_close(out, ref, inp.dtype, reduce_dim=dim)


@pytest.mark.matrix_power_out
@pytest.mark.parametrize("n", [-1, -3])
def test_matrix_power_out_mixed_inverse_alias(n):
    # The second matrix requires pivoting. Reject the whole iterative result
    # before writing into the storage shared by the input and output.
    inp = torch.eye(64, dtype=torch.float32, device=flag_gems.device).repeat(2, 1, 1)
    inp[0, 0, 0] = 1.25
    inp[1] = inp[1].roll(1, 0)
    ref = _matrix_power_golden(utils.to_reference(inp), n)
    ptr = inp.data_ptr()
    with utils.scoped_reduction_registration("matrix_power_out"):
        result = torch.matrix_power(inp, n, out=inp)
    assert result is inp and result.data_ptr() == ptr
    utils.gems_assert_close(result, ref, inp.dtype, atol=1e-6)


@pytest.mark.matrix_power_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend power schedule")
def test_matrix_power_out_fifth_power_order():
    # With a rounded fourth power, reversing the last product changes the
    # lower left entry from zero to 2**-7. Exercise both direct and cached calls.
    inp = torch.tensor(
        [[1.25, -0.625], [2.0, 1.75]], dtype=torch.float16, device=flag_gems.device
    )
    ref = _matrix_power_golden(utils.to_reference(inp), 5)
    out = torch.empty_like(inp)
    flag_gems.matrix_power_out(inp, 5, out=out)
    utils.gems_assert_close(out, ref, inp.dtype, reduce_dim=10)
    with utils.scoped_reduction_registration("matrix_power_out"):
        for _ in range(2):
            out = torch.empty_like(inp)
            assert torch.matrix_power(inp, 5, out=out) is out
            utils.gems_assert_close(out, ref, inp.dtype, reduce_dim=10)


@pytest.mark.matrix_power_out
@pytest.mark.parametrize("dim", [17, 33, 64, 65])
def test_matrix_power_out_fp32_diagonal(dim):
    # A low mantissa bit must survive every product in the chain.
    inp = torch.eye(dim, dtype=torch.float32, device=flag_gems.device)
    inp = (inp * (1.0 + 2.0**-12)).repeat(2, 1, 1)
    ref = _matrix_power_golden(utils.to_reference(inp), 13)
    out = torch.empty_like(inp)
    for _ in range(2):
        result = flag_gems.matrix_power_out(inp, 13, out=out)
        assert result is out
        utils.gems_assert_close(result, ref, inp.dtype, atol=1e-6)


@pytest.mark.matrix_power_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend Cube scheduling")
@pytest.mark.parametrize("dim", [768, 896, 1024, 1152])
def test_matrix_power_out_dense_fp32(dim):
    # Keep the spectrum bounded, so a missed tile or reduced-precision matmul
    # is visible even after three products. Exercise both cold and warm ATen.
    inp = torch.randn((dim, dim), device=flag_gems.device, dtype=torch.float32)
    inp.mul_(0.25 / dim**0.5)
    inp.diagonal().add_(1.0)
    ref = _matrix_power_golden(utils.to_reference(inp), 5)
    with utils.scoped_reduction_registration("matrix_power_out"):
        for _ in range(2):
            out = torch.full_like(inp, float("nan"))
            ptr = out.data_ptr()
            result = torch.ops.aten.matrix_power.out(inp, 5, out=out)
            assert result is out and out.data_ptr() == ptr
            utils.gems_assert_close(out, ref, inp.dtype, atol=2e-5)


@pytest.mark.matrix_power_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend Cube scheduling")
@pytest.mark.parametrize(
    "dtype,dim,n",
    [
        (torch.float32, 129, 13),
        (torch.float32, 177, 5),
        (torch.float16, 257, 5),
        (torch.float32, 257, 5),
        (torch.float16, 271, 13),
        (torch.float32, 1536, 5),
    ],
)
def test_matrix_power_out_cube_tiles(dtype, dim, n):
    # Exercise masked K tails and guard the end of the output allocation.
    inp = torch.randn((dim, dim), dtype=torch.float32, device=flag_gems.device) / dim
    inp.diagonal().add_(1)
    inp = inp.to(dtype)
    ref = _matrix_power_golden(utils.to_reference(inp), n)
    storage = torch.full((dim * dim + 16,), -7, device=inp.device, dtype=dtype)
    out = storage[:-16].view_as(inp)
    ptr = out.data_ptr()
    with utils.scoped_reduction_registration("matrix_power_out"):
        result = torch.ops.aten.matrix_power.out(inp, n, out=out)
    assert result is out and out.data_ptr() == ptr
    assert torch.all(storage[-16:] == -7)
    if dtype == torch.float16 and utils.TO_CPU:
        # CPU and Cube can round intermediate half products differently.
        # Check the CPU reference with the standard half tolerance, and
        # require the same result as the device for every element.
        utils.gems_assert_close(out, ref, dtype)
        assert torch.equal(out, torch.matrix_power(inp, n))
        return
    utils.gems_assert_close(out, ref, dtype, atol=2e-5)
