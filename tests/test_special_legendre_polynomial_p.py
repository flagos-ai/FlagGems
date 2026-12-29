import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# Ascend: the 254-iteration static_range recurrence kernel hangs the Ascend
# (CANN/BiShengHIR) compiler on the (1024, 1024) fp32 specialization, and even
# the small shapes take ~40s per case; the whole file exceeds the per-PR 3600s
# file timeout (ascend-cann900 job on this PR). Triaged in
# tools/ascend-daily-op-blacklist.txt like the other special_* ops.
pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="special_legendre_polynomial_p times out on Ascend (BiShengHIR hang)",
)


@pytest.mark.special_legendre_polynomial_p
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
# special.legendre_polynomial_p only supports float32 in PyTorch
@pytest.mark.parametrize("dtype", [torch.float32])
def test_special_legendre_polynomial_p(shape, dtype):
    # Fixed polynomial degree for basic correctness test
    n = 3
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.special.legendre_polynomial_p(ref_inp, n)
    res_out = flag_gems.special_legendre_polynomial_p(inp, n)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_legendre_polynomial_p
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
# special.legendre_polynomial_p only supports float32 in PyTorch
@pytest.mark.parametrize("dtype", [torch.float32])
@pytest.mark.parametrize("n", [0, 1, 2, 5, 10])
def test_special_legendre_polynomial_p_various_n(shape, dtype, n):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.special.legendre_polynomial_p(ref_inp, n)
    res_out = flag_gems.special_legendre_polynomial_p(inp, n)
    utils.gems_assert_close(res_out, ref_out, dtype)


# ATen promotes int8/uint8 inputs to float32 (INT_TO_FLOAT promotion) and
# returns float32, so the reference runs through the native int path directly.
# x stays in [-1, 1] (the Legendre domain); the int grid there is {-1, 0, 1}.
# Ascend's aclnn special ops reject int8 input, so the reference call below
# would raise there (see tools/ascend-daily-op-blacklist.txt).
_SKIP_ON_ASCEND = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="aclnn special ops don't accept int8 input on Ascend",
)


@pytest.mark.special_legendre_polynomial_p
@_SKIP_ON_ASCEND
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_legendre_polynomial_p_small_int(shape, dtype):
    inp = torch.randint(-1, 2, shape, dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    n = 3
    ref_inp = utils.to_reference(inp)
    ref_out = torch.special.legendre_polynomial_p(ref_inp, n)
    res_out = flag_gems.special_legendre_polynomial_p(inp, n)
    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32)


# ATen has no legendre_polynomial_p CUDA kernel for float8; the FlagGems
# wrapper rejects fp8 input the same way (contract matching
# special_chebyshev_polynomial_w).
@pytest.mark.special_legendre_polynomial_p
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 rejection coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_legendre_polynomial_p_rejects_fp8(dtype):
    x = torch.rand(8, dtype=torch.float32, device=flag_gems.device).to(dtype)
    # FlagGems' wrapper raises ValueError/AssertionError; ATen raises
    # NotImplementedError. Both are rejections, so accept either here.
    with pytest.raises((RuntimeError, TypeError, ValueError, AssertionError)):
        flag_gems.special_legendre_polynomial_p(x, 3)
