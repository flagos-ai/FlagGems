import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# torch.special.chebyshev_polynomial_u only supports float32 on CUDA
# Ascend: BiShengHIR ub overflow on large shapes — tiling block too large for
# UB capacity; see tools/ascend-daily-op-blacklist.txt for the same pattern in
# other special ops.
_SKIP_ON_ASCEND = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="special_chebyshev_polynomial_u ub overflow on Ascend (BiShengHIR tiling)",
)


@pytest.mark.special_chebyshev_polynomial_u
@_SKIP_ON_ASCEND
@pytest.mark.parametrize("shape", utils.SPECIAL_SHAPES)
# torch.special.chebyshev_polynomial_u does not support float16/bfloat16 on CUDA
@pytest.mark.parametrize("dtype", [torch.float32])
@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5])
def test_special_chebyshev_polynomial_u(shape, dtype, n):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x)
    ref_out = torch.special.chebyshev_polynomial_u(ref_x, n)

    res_out = flag_gems.special_chebyshev_polynomial_u(x, n)

    utils.gems_assert_close(res_out, ref_out, dtype)


# ATen promotes int8/uint8 inputs to float32 (wrapped-number semantics) and
# returns float32, so the reference runs through the native int path directly.
# x is clamped to [-1, 1] (the polynomial domain); the int grid there is {-1, 0, 1}.
# Ascend's aclnn special ops reject int8 input, so the reference call below
# would raise there (see tools/ascend-daily-op-blacklist.txt).
_SKIP_ON_ASCEND = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="aclnn special ops don't accept int8 input on Ascend",
)


@pytest.mark.special_chebyshev_polynomial_u
@_SKIP_ON_ASCEND
@pytest.mark.parametrize("shape", utils.SPECIAL_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5])
def test_special_chebyshev_polynomial_u_small_int(shape, dtype, n):
    x = torch.randint(-1, 2, shape, dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    ref_x = utils.to_reference(x)
    ref_out = torch.special.chebyshev_polynomial_u(ref_x, n)
    res_out = flag_gems.special_chebyshev_polynomial_u(x, n)
    assert res_out.dtype == torch.float32
    assert res_out.shape == x.shape
    utils.gems_assert_close(res_out, ref_out, torch.float32)


# ATen has no chebyshev_polynomial_u CUDA kernel for float8; the FlagGems wrapper
# rejects fp8 input the same way (contract matching special_psi).
@pytest.mark.special_chebyshev_polynomial_u
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 rejection coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_chebyshev_polynomial_u_rejects_fp8(dtype):
    x = (
        torch.randn(8, dtype=torch.float32, device=flag_gems.device)
        .clamp(-1, 1)
        .to(dtype)
    )
    # FlagGems' wrapper asserts float32 (AssertionError); ATen raises
    # NotImplementedError. Both are rejections, so accept either here.
    with pytest.raises((RuntimeError, TypeError, AssertionError)):
        flag_gems.special_chebyshev_polynomial_u(x, 2)


# torch.special.chebyshev_polynomial_u only supports float32 on CUDA
@pytest.mark.special_chebyshev_polynomial_u
@_SKIP_ON_ASCEND
@pytest.mark.parametrize("shape", utils.SPECIAL_SHAPES)
# torch.special.chebyshev_polynomial_u does not support float16/bfloat16 on CUDA
@pytest.mark.parametrize("dtype", [torch.float32])
def test_special_chebyshev_polynomial_u_tensor_n(shape, dtype):
    n = torch.randint(0, 6, shape, dtype=torch.int32, device=flag_gems.device)
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_n = utils.to_reference(n)
    ref_x = utils.to_reference(x)
    ref_out = torch.special.chebyshev_polynomial_u(ref_x, ref_n)

    res_out = flag_gems.special_chebyshev_polynomial_u(x, n)

    utils.gems_assert_close(res_out, ref_out, dtype)


# torch.special.chebyshev_polynomial_u only supports float32 on CUDA
@pytest.mark.special_chebyshev_polynomial_u
# torch.special.chebyshev_polynomial_u does not support float16/bfloat16 on CUDA
@pytest.mark.parametrize("dtype", [torch.float32])
@pytest.mark.parametrize("n", [-1, 6, 10])
def test_special_chebyshev_polynomial_u_guard_scalar(dtype, n):
    """Verify that n outside [0, 5] raises ValueError."""
    x = torch.randn(4, dtype=dtype, device=flag_gems.device)
    with pytest.raises(ValueError, match="must be in \\[0, 5\\]"):
        flag_gems.special_chebyshev_polynomial_u(x, n)


# torch.special.chebyshev_polynomial_u only supports float32 on CUDA
@pytest.mark.special_chebyshev_polynomial_u
# torch.special.chebyshev_polynomial_u does not support float16/bfloat16 on CUDA
@pytest.mark.parametrize("dtype", [torch.float32])
def test_special_chebyshev_polynomial_u_guard_tensor(dtype):
    """Verify that tensor n with values outside [0, 5] raises ValueError."""
    # Fixed shape is sufficient for guard behavior testing
    shape = (8,)
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    n = torch.randint(0, 10, shape, dtype=torch.int32, device=flag_gems.device)
    # Force at least one value to be out of range
    n[0] = 6
    with pytest.raises(ValueError, match="must be in \\[0, 5\\]"):
        flag_gems.special_chebyshev_polynomial_u(x, n)
