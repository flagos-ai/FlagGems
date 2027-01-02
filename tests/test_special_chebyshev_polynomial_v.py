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

# Ascend: known NPU failure, see tools/ascend-daily-op-blacklist.txt.
_SKIP_ON_ASCEND = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="known NPU failure, see tools/ascend-daily-op-blacklist.txt",
)


@pytest.mark.special_chebyshev_polynomial_v
@_SKIP_ON_ASCEND
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize(
    "dtype",
    # torch reference only supports float32 on CUDA
    [torch.float32],
)
def test_special_chebyshev_polynomial_v(shape, dtype):
    # Clamp x to [-0.99, 0.99] to avoid division by zero at x=-1
    # and numerical instability near x=-1
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device).clamp(-0.99, 0.99)
    # n is the degree of the polynomial, use small positive integers
    n = torch.randint(0, 5, shape, dtype=dtype, device=flag_gems.device)

    ref_x = utils.to_reference(x, True)
    ref_n = utils.to_reference(n, True)

    ref_out = torch.special.chebyshev_polynomial_v(ref_x, ref_n)
    res_out = flag_gems.special_chebyshev_polynomial_v(x, n)

    utils.gems_assert_close(res_out, ref_out, dtype)


# ATen promotes int8/uint8 inputs to float32 (wrapped-number semantics) and
# returns float32, so the reference runs through the native int path directly.
# The kernel's domain is [-0.99, 0.99]; the int grid there is {0, 1} (x=-1 is
# rejected by the same clamp the fp32 test uses).
# Ascend's aclnn special ops reject int8 input, so the reference call below
# would raise there (see tools/ascend-daily-op-blacklist.txt).
_SKIP_ON_ASCEND = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="aclnn special ops don't accept int8 input on Ascend",
)


@pytest.mark.special_chebyshev_polynomial_v
@_SKIP_ON_ASCEND
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_chebyshev_polynomial_v_small_int(shape, dtype):
    x = torch.randint(0, 2, shape, dtype=torch.int32, device=flag_gems.device).to(dtype)
    n = torch.randint(0, 5, shape, dtype=torch.int32, device=flag_gems.device)
    ref_x = utils.to_reference(x)
    ref_n = utils.to_reference(n)
    ref_out = torch.special.chebyshev_polynomial_v(ref_x, ref_n)
    res_out = flag_gems.special_chebyshev_polynomial_v(x, n)
    assert res_out.dtype == torch.float32
    assert res_out.shape == x.shape
    utils.gems_assert_close(res_out, ref_out, torch.float32)


# ATen has no chebyshev_polynomial_v CUDA kernel for float8; the FlagGems wrapper
# rejects fp8 input the same way (contract matching special_psi).
@pytest.mark.special_chebyshev_polynomial_v
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 rejection coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_chebyshev_polynomial_v_rejects_fp8(dtype):
    x = (
        torch.randn(8, dtype=torch.float32, device=flag_gems.device)
        .clamp(-0.99, 0.99)
        .to(dtype)
    )
    n = torch.randint(0, 5, (8,), dtype=torch.int32, device=flag_gems.device)
    with pytest.raises((RuntimeError, TypeError)):
        flag_gems.special_chebyshev_polynomial_v(x, n)
