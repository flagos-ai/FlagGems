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
from .conftest import QUICK_MODE
from .gemm_utils import GEMM_DTYPES, accuracy_cases


@pytest.mark.router_gemm
@pytest.mark.parametrize(
    "M, N, K, b_column_major", accuracy_cases("router_gemm", QUICK_MODE)
)
@pytest.mark.parametrize("in_dtype", GEMM_DTYPES)
def test_router_gemm_accuracy(M, N, K, in_dtype, b_column_major):
    """Test that router_gemm (low-precision input -> fp32 output) matches fp32 reference."""
    x = torch.randn((M, K), dtype=in_dtype, device=flag_gems.device)
    weight = (
        torch.randn((N, K), dtype=in_dtype, device=flag_gems.device)
        if b_column_major
        else torch.randn((K, N), dtype=in_dtype, device=flag_gems.device).t()
    )

    ref_x = utils.to_reference(x, True)
    ref_weight = utils.to_reference(weight, True)
    ref_out = torch.mm(ref_x, ref_weight.t())

    res_out = flag_gems.router_gemm(x, weight)

    assert res_out.shape == (M, N)
    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32, reduce_dim=K)


@pytest.mark.router_gemm
@pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia"
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] != 9,
    reason="Hopper router_gemm layout regression (issue #2489)",
)
@pytest.mark.parametrize("pad", [1, 8], ids=["unaligned", "aligned"])
def test_router_gemm_gapped_row_stride(pad):
    # K < 4096 sends this case to general_mm instead of split-K.
    M, N, K = 128, 256, 2048
    dtype = torch.bfloat16
    x = torch.randn((M, K + pad), dtype=dtype, device=flag_gems.device)[:, :K]
    weight = torch.randn((N, K), dtype=dtype, device=flag_gems.device)
    assert x.stride() == (K + pad, 1)

    ref_out = torch.mm(
        utils.to_reference(x, True), utils.to_reference(weight, True).t()
    )
    res_out = flag_gems.router_gemm(x, weight)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32, reduce_dim=K)


@pytest.mark.router_gemm
@pytest.mark.parametrize("M, N, K", [(16, 256, 7168)])
@pytest.mark.parametrize("dtype", GEMM_DTYPES)
def test_router_gemm_output_dtype(M, N, K, dtype):
    """Verify output dtype is fp32 (MoE router gate requirement)."""
    x = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    weight = torch.randn((N, K), dtype=dtype, device=flag_gems.device)

    out_fp32 = flag_gems.router_gemm(x, weight)
    assert out_fp32.dtype == torch.float32
