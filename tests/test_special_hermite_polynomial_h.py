# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

_FLOAT_DTYPES = [torch.float32]
if flag_gems.runtime.device.support_fp64:
    _FLOAT_DTYPES.append(torch.float64)


@pytest.mark.special_hermite_polynomial_h
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
# special.hermite_polynomial_h reference only supports float32 and float64
@pytest.mark.parametrize("dtype", _FLOAT_DTYPES)
def test_special_hermite_polynomial_h(shape, dtype):
    # Test with tensor n in [0, 9]
    if flag_gems.vendor_name == "cambricon" and dtype == torch.float64:
        pytest.skip("Issue #5253: Not supported")
    if flag_gems.vendor_name == "tsingmicro":
        pytest.skip("Issue #8621: Not supported")
    torch.manual_seed(0)
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    n = torch.randint(0, 10, (1,), device=flag_gems.device).squeeze()

    # Compare against PyTorch in the same dtype: gems replicates PyTorch's
    # in-dtype recurrence, so no float64 upcast is used for the reference.
    ref_inp = utils.to_reference(inp)

    ref_out = torch.special.hermite_polynomial_h(ref_inp, utils.to_reference(n))
    res_out = flag_gems.special_hermite_polynomial_h(inp, n)

    # gems uses the same in-dtype recurrence as PyTorch, but FMA contraction can
    # differ by device; near a root of H_n the cancellation turns a rounding
    # difference at the polynomial's magnitude into a large relative error, so
    # bound the absolute error by that magnitude.
    atol = max(1e-4, 16 * torch.finfo(dtype).eps * ref_out.abs().max().item())
    utils.gems_assert_close(res_out, ref_out, dtype, atol=atol)


@pytest.mark.special_hermite_polynomial_h
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
# special.hermite_polynomial_h reference only supports float32 and float64
@pytest.mark.parametrize("dtype", _FLOAT_DTYPES)
def test_special_hermite_polynomial_h_scalar(shape, dtype):
    # Test with scalar n = 9 (largest supported degree)
    if flag_gems.vendor_name == "cambricon" and dtype == torch.float64:
        pytest.skip("Issue #5253: Not supported")
    if flag_gems.vendor_name == "tsingmicro":
        pytest.skip("Issue #8621: Not supported")
    torch.manual_seed(0)
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    n = 9

    # Compare against PyTorch in the same dtype (no float64 upcast).
    ref_inp = utils.to_reference(inp)

    ref_out = torch.special.hermite_polynomial_h(ref_inp, n)
    res_out = flag_gems.special_hermite_polynomial_h(inp, n)

    # gems uses the same in-dtype recurrence as PyTorch, but FMA contraction can
    # differ by device; near a root of H_n the cancellation turns a rounding
    # difference at the polynomial's magnitude into a large relative error, so
    # bound the absolute error by that magnitude.
    atol = max(1e-4, 16 * torch.finfo(dtype).eps * ref_out.abs().max().item())
    utils.gems_assert_close(res_out, ref_out, dtype, atol=atol)


@pytest.mark.special_hermite_polynomial_h
@pytest.mark.parametrize("dtype", _FLOAT_DTYPES)
# The tensor-degree kernel crashes the Ascend (CANN/BiShengHIR) MLIR compiler;
# triaged in tools/ascend-daily-op-blacklist.txt.
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="test_special_hermite_polynomial_h_out_of_range fails on NPU",
)
def test_special_hermite_polynomial_h_out_of_range(dtype):
    # Verify that n >= 10 or n < 0 raises ValueError
    if flag_gems.vendor_name == "cambricon" and dtype == torch.float64:
        pytest.skip("Issue #5253: Not supported")
    if flag_gems.vendor_name == "tsingmicro":
        pytest.skip("Issue #8621: Not supported")
    inp = torch.randn(4, 4, dtype=dtype, device=flag_gems.device)

    with pytest.raises(ValueError, match="only supports n"):
        flag_gems.special_hermite_polynomial_h(inp, 10)
    with pytest.raises(ValueError, match="only supports n"):
        flag_gems.special_hermite_polynomial_h(inp, -1)

    # Verify that tensor n with values >= 10 raises ValueError
    with pytest.raises(ValueError, match="only supports n"):
        n_bad = torch.tensor(10, dtype=torch.int32, device=flag_gems.device)
        flag_gems.special_hermite_polynomial_h(inp, n_bad)
    with pytest.raises(ValueError, match="only supports n"):
        n_bad = torch.tensor(-1, dtype=torch.int32, device=flag_gems.device)
        flag_gems.special_hermite_polynomial_h(inp, n_bad)


# ATen promotes int8/uint8 inputs to float32 (INT_TO_FLOAT promotion) and
# returns float32, so the reference runs through the native int path directly.
# x stays in [-1, 1] (the Hermite domain of interest); the int grid there is
# {-1, 0, 1}. Ascend's aclnn special ops reject int8 input, so the reference
# call below would raise there (see tools/ascend-daily-op-blacklist.txt).
_SKIP_ON_ASCEND = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="aclnn special ops don't accept int8 input on Ascend",
)


@pytest.mark.special_hermite_polynomial_h
@_SKIP_ON_ASCEND
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_hermite_polynomial_h_small_int(shape, dtype):
    inp = torch.randint(-1, 2, shape, dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    n = torch.randint(0, 10, (1,), device=flag_gems.device).squeeze()
    ref_inp = utils.to_reference(inp)
    ref_out = torch.special.hermite_polynomial_h(ref_inp, utils.to_reference(n))
    res_out = flag_gems.special_hermite_polynomial_h(inp, n)
    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32)


# ATen has no hermite_polynomial_h CUDA kernel for float8; the FlagGems wrapper
# rejects fp8 input the same way (contract matching special_chebyshev_polynomial_w).
@pytest.mark.special_hermite_polynomial_h
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 rejection coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_hermite_polynomial_h_rejects_fp8(dtype):
    x = torch.rand(8, dtype=torch.float32, device=flag_gems.device).to(dtype)
    # FlagGems' wrapper raises ValueError; ATen raises NotImplementedError.
    # Both are rejections, so accept either here.
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        flag_gems.special_hermite_polynomial_h(x, 3)
