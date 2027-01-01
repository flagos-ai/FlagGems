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

import importlib

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from .conftest import QUICK_MODE
from .gemm_utils import GEMM_DTYPES, accuracy_cases


@pytest.mark.router_gemm
@pytest.mark.op_timeout(3600)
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


@pytest.mark.router_gemm
@pytest.mark.skipif(
    flag_gems.vendor_name != "mthreads", reason="MThreads narrow router GEMM dispatch"
)
@pytest.mark.parametrize("m", [1, 16, 256])
@pytest.mark.parametrize("dtype", GEMM_DTYPES)
def test_router_gemm_mthreads_narrow_nt(monkeypatch, m, dtype):
    router = importlib.import_module(flag_gems.router_gemm.__module__)

    def reject_fallback(*args, **kwargs):
        pytest.fail("N=8 with contiguous weights fell back to generic router GEMM")

    monkeypatch.setattr(router, "generic_router_gemm", reject_fallback)
    x = torch.randn((m, 4096), device=flag_gems.device, dtype=dtype)
    weight = torch.randn((8, 4096), device=x.device, dtype=dtype)
    actual = flag_gems.router_gemm(x, weight)
    reference = x.cpu().double() @ weight.cpu().double().t()
    torch.testing.assert_close(actual.cpu(), reference.float(), rtol=5e-5, atol=2e-3)


@pytest.mark.router_gemm
@pytest.mark.skipif(
    flag_gems.vendor_name != "mthreads", reason="MThreads descriptor base alignment"
)
@pytest.mark.parametrize("unaligned", ("input", "weight"))
@pytest.mark.parametrize("dtype", GEMM_DTYPES)
def test_router_gemm_unaligned_base(unaligned, dtype):
    m, n, k = 16, 256, 2048
    device = flag_gems.device
    if unaligned == "input":
        x = torch.randn(m * k + 1, device=device, dtype=dtype)[1:].view(m, k)
        weight = torch.randn((n, k), device=device, dtype=dtype)
    else:
        x = torch.randn((m, k), device=device, dtype=dtype)
        weight = torch.randn(n * k + 1, device=device, dtype=dtype)[1:].view(n, k)

    reference = utils.to_reference(x, True) @ utils.to_reference(weight, True).t()
    actual = flag_gems.router_gemm(x, weight)
    utils.gems_assert_close(actual, reference, torch.float32, reduce_dim=k)


@pytest.mark.router_gemm
@pytest.mark.skipif(
    flag_gems.vendor_name != "mthreads", reason="MThreads lazy negative view handling"
)
@pytest.mark.parametrize("dtype", GEMM_DTYPES)
@pytest.mark.parametrize("n", (8, 256), ids=("n8", "n256"))
@pytest.mark.parametrize("b_column_major", (False, True), ids=("nn", "nt"))
@pytest.mark.parametrize(
    "negative_x, negative_weight",
    [(True, False), (False, True), (True, True)],
    ids=("input", "weight", "both"),
)
def test_router_gemm_negative_views(
    dtype, n, b_column_major, negative_x, negative_weight
):
    m, k = 16, 2048
    device = flag_gems.device
    x = torch.randn((m, k), device=device, dtype=dtype)
    weight = (
        torch.randn((n, k), device=device, dtype=dtype)
        if b_column_major
        else torch.randn((k, n), device=device, dtype=dtype).t()
    )

    reference = utils.to_reference(x, True) @ utils.to_reference(weight, True).t()
    if negative_x != negative_weight:
        reference = -reference
    actual = flag_gems.router_gemm(
        torch._neg_view(x) if negative_x else x,
        torch._neg_view(weight) if negative_weight else weight,
    )
    utils.gems_assert_close(actual, reference, torch.float32, reduce_dim=k)


@pytest.mark.router_gemm
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend Vector and Cube dispatch"
)
@pytest.mark.parametrize(
    "m,n,k,strided",
    [
        pytest.param(3, 7, 129, True, id="vector"),
        pytest.param(32, 256, 1024, False, id="cube"),
        pytest.param(16, 256, 4096, False, id="split-k"),
    ],
)
@pytest.mark.parametrize("column_major", [False, True], ids=["NN", "NT"])
@pytest.mark.parametrize("negative", ["input", "weight", "both"])
@pytest.mark.parametrize(
    "dtype", (*GEMM_DTYPES, torch.float32), ids=["fp16", "bf16", "fp32"]
)
def test_router_gemm_ascend_negative_views(
    m, n, k, strided, column_major, negative, dtype
):
    device = flag_gems.device
    x = torch.randn((m, 2 * k if strided else k), device=device, dtype=dtype)
    if strided:
        x = x[:, ::2]
    weight = (
        torch.randn((n, k), device=device, dtype=dtype)
        if column_major
        else torch.randn((k, n), device=device, dtype=dtype).t()
    )
    ref_x = utils.to_reference(x, True)
    ref_weight = utils.to_reference(weight, True)
    if negative in ("input", "both"):
        x = torch._neg_view(x)
        ref_x = -ref_x
        assert x.is_neg()
    if negative in ("weight", "both"):
        weight = torch._neg_view(weight)
        ref_weight = -ref_weight
        assert weight.is_neg()

    reference = ref_x @ ref_weight.t()
    actual = flag_gems.router_gemm(x, weight)
    assert actual.dtype == torch.float32
    utils.gems_assert_close(actual, reference, torch.float32, reduce_dim=k)
