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

# Ascend: BiShengHIR ub overflow on large shapes — tiling block too large for
# UB capacity; see tools/ascend-daily-op-blacklist.txt for the same pattern in
# other special ops.
_SKIP_ON_ASCEND = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="special_chebyshev_polynomial_w ub overflow on Ascend (BiShengHIR tiling)",
)


# special.* Chebyshev polynomials only support float32 in PyTorch reference
@pytest.mark.special_chebyshev_polynomial_w
@_SKIP_ON_ASCEND
@pytest.mark.skipif(
    flag_gems.vendor_name == "cambricon", reason="Issue #5254: Not supported"
)
@pytest.mark.parametrize("shape", utils.SPECIAL_SHAPES)
# special.* Chebyshev polynomials: torch ref only supports float32
@pytest.mark.parametrize("dtype", [torch.float32])
def test_special_chebyshev_polynomial_w(shape, dtype):
    # x in [-1, 1] (Chebyshev domain)
    x = torch.rand(shape, dtype=dtype, device=flag_gems.device) * 2 - 1
    ref_x = utils.to_reference(x)
    n = 3

    ref_out = torch.special.chebyshev_polynomial_w(ref_x, n)
    res_out = flag_gems.special_chebyshev_polynomial_w(x, n)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


# Test values outside [-1, 1] — recurrence is valid for all real x
@pytest.mark.special_chebyshev_polynomial_w
@_SKIP_ON_ASCEND
@pytest.mark.skipif(
    flag_gems.vendor_name == "cambricon", reason="Issue #5254: Not supported"
)
@pytest.mark.parametrize("dtype", [torch.float32])
def test_special_chebyshev_polynomial_w_out_of_domain(dtype):
    # Test with |x| > 1 values; W_3(2.0) = 71.0 in PyTorch reference
    x_vals = [-2.0, -1.5, -1.0, 0.0, 1.0, 1.5, 2.0]
    x = torch.tensor(x_vals, dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x)
    n = 3

    ref_out = torch.special.chebyshev_polynomial_w(ref_x, n)
    res_out = flag_gems.special_chebyshev_polynomial_w(x, n)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.special_chebyshev_polynomial_w_out
@_SKIP_ON_ASCEND
@pytest.mark.parametrize("shape", utils.SPECIAL_SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32])
def test_special_chebyshev_polynomial_w_out(shape, dtype):
    x = torch.rand(shape, dtype=dtype, device=flag_gems.device) * 2 - 1
    ref_x = utils.to_reference(x)
    n = 3

    ref_out = torch.special.chebyshev_polynomial_w(ref_x, n)
    out = torch.empty_like(x)
    res_out = flag_gems.special_chebyshev_polynomial_w_out(x, n, out)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)
    # Verify output is the same tensor as `out`
    assert res_out.data_ptr() == out.data_ptr()


# ATen promotes int8/uint8 inputs to float32 (wrapped-number semantics) and
# returns float32, so the reference runs through the native int path directly.
# x stays in [-1, 1] (the Chebyshev domain); the int grid there is {-1, 0, 1}.
# Ascend's aclnn special ops reject int8 input, so the reference call below
# would raise there (see tools/ascend-daily-op-blacklist.txt).
_SKIP_ON_ASCEND = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="aclnn special ops don't accept int8 input on Ascend",
)


@pytest.mark.special_chebyshev_polynomial_w
@_SKIP_ON_ASCEND
@pytest.mark.parametrize("shape", utils.SPECIAL_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_chebyshev_polynomial_w_small_int(shape, dtype):
    x = torch.randint(-1, 2, shape, dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    ref_x = utils.to_reference(x)
    n = 3
    ref_out = torch.special.chebyshev_polynomial_w(ref_x, n)
    res_out = flag_gems.special_chebyshev_polynomial_w(x, n)
    assert res_out.dtype == torch.float32
    assert res_out.shape == x.shape
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


# ATen has no chebyshev_polynomial_w CUDA kernel for float8; the FlagGems wrapper
# rejects fp8 input the same way (contract matching special_psi).
@pytest.mark.special_chebyshev_polynomial_w
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 rejection coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_chebyshev_polynomial_w_rejects_fp8(dtype):
    x = torch.rand(8, dtype=torch.float32, device=flag_gems.device).to(dtype)
    # FlagGems' wrapper raises ValueError; ATen raises NotImplementedError.
    # Both are rejections, so accept either here.
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        flag_gems.special_chebyshev_polynomial_w(x, 3)


# The out variant follows the same promotion: int8/uint8 input, float32 out.
@pytest.mark.special_chebyshev_polynomial_w_out
@_SKIP_ON_ASCEND
@pytest.mark.parametrize("shape", utils.SPECIAL_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_chebyshev_polynomial_w_out_small_int(shape, dtype):
    x = torch.randint(-1, 2, shape, dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    ref_x = utils.to_reference(x)
    n = 3
    ref_out = torch.special.chebyshev_polynomial_w(ref_x, n)
    out = torch.empty(x.shape, dtype=torch.float32, device=flag_gems.device)
    res_out = flag_gems.special_chebyshev_polynomial_w_out(x, n, out)
    assert out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)
    assert res_out.data_ptr() == out.data_ptr()


# ATen has no chebyshev_polynomial_w CUDA kernel for float8; the FlagGems wrapper
# rejects fp8 input the same way (contract matching special_psi).
@pytest.mark.special_chebyshev_polynomial_w_out
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 rejection coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_chebyshev_polynomial_w_out_rejects_fp8(dtype):
    x = torch.rand(8, dtype=torch.float32, device=flag_gems.device).to(dtype)
    out = torch.empty(8, dtype=torch.float32, device=flag_gems.device)
    # Same rejection contract as the functional variant above.
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        flag_gems.special_chebyshev_polynomial_w_out(x, 3, out)
