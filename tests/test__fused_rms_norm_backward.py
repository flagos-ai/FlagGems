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


@pytest.mark.fused_rms_norm
@pytest.mark.fused_rms_norm_backward
@pytest.mark.parametrize("shape", [(2, 4097), (4097, 1), (32, 64)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_fused_rms_norm_legal_tile_boundary_forward_backward(shape, dtype):
    """Ragged column widths and singleton tails preserve the fused ABI."""
    m, n = shape
    inp_cpu = ((torch.arange(m * n).reshape(shape) % 61 - 30) / 128).to(dtype)
    weight_cpu = ((torch.arange(n) % 19 + 16) / 32).to(dtype)
    grad_cpu = ((torch.arange(m * n).reshape(shape) % 7 - 3) / 128).to(dtype)
    eps = 1e-5

    x = inp_cpu.double()
    w = weight_cpu.double()
    grad = grad_cpu.double()
    rstd = torch.rsqrt(x.square().mean(dim=-1) + eps)
    normalized = x * rstd[:, None]
    expected_y = (normalized.to(dtype).double() * w).to(dtype)
    g = grad * w
    expected_dx = (
        (g - normalized * (normalized * g).mean(dim=-1, keepdim=True)) * rstd[:, None]
    ).to(dtype)
    expected_dw = (grad * normalized).sum(dim=0).to(dtype)

    inp = inp_cpu.to(flag_gems.device)
    weight = weight_cpu.to(flag_gems.device)
    grad_out = grad_cpu.to(flag_gems.device)
    actual_y, actual_rstd = flag_gems._fused_rms_norm(inp, [n], weight, eps)
    actual_dx, actual_dw = flag_gems._fused_rms_norm_backward(
        grad_out, inp, [n], actual_rstd, weight, [True, True]
    )
    assert actual_y.shape == inp.shape
    assert actual_rstd.shape == (m,)
    assert actual_dx.shape == inp.shape
    assert actual_dw.shape == weight.shape
    utils.gems_assert_close(actual_y.cpu(), expected_y, dtype)
    utils.gems_assert_close(actual_rstd.cpu(), rstd.float(), torch.float32)
    utils.gems_assert_close(actual_dx.cpu(), expected_dx, dtype)
    utils.gems_assert_close(actual_dw.cpu(), expected_dw, dtype, reduce_dim=m)


@pytest.mark.fused_rms_norm
@pytest.mark.fused_rms_norm_backward
@pytest.mark.parametrize(
    "shape,normalized", [((0, 5), (5,)), ((2, 0), (0,)), ((2, 0, 3), (0, 3))]
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_fused_rms_norm_empty_forward_backward(shape, normalized, dtype):
    source = torch.empty(shape, dtype=dtype)
    weight_cpu = torch.ones(normalized, dtype=dtype)
    axes = tuple(range(len(shape) - len(normalized), len(shape)))
    reference_rstd = torch.rsqrt(source.float().square().mean(dim=axes) + 1e-5).reshape(
        -1
    )
    reference_y = torch.nn.functional.rms_norm(source, normalized, weight_cpu, 1e-5)
    x = source.to(flag_gems.device)
    weight = weight_cpu.to(x.device)
    y, rstd = flag_gems._fused_rms_norm(x, normalized, weight, 1e-5)
    utils.gems_assert_equal(y.cpu(), reference_y)
    utils.gems_assert_equal(rstd.cpu(), reference_rstd, equal_nan=True)
    for mask in ((True, True), (True, False), (False, True), (False, False)):
        dx, dw = flag_gems._fused_rms_norm_backward(
            y, x, normalized, rstd, weight, mask
        )
        if mask[0]:
            utils.gems_assert_equal(dx.cpu(), torch.empty_like(source))
        else:
            assert dx is None
        if mask[1]:
            utils.gems_assert_equal(dw.cpu(), torch.zeros_like(weight_cpu))
        else:
            assert dw is None


@pytest.mark.fused_rms_norm
@pytest.mark.fused_rms_norm_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend UB-bounded fused RMS path"
)
@pytest.mark.parametrize("shape", [(2, 4097), (3, 8193), (200, 40999)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("has_weight", [False, True])
def test_ascend_fused_rms_norm_wide_bounded(shape, dtype, has_weight):
    m, n = shape
    source = ((torch.arange(m * n).reshape(shape) % 127 - 63) / 512).to(dtype)
    grad_cpu = ((torch.arange(m * n).reshape(shape) % 31 - 15) / 512).to(dtype)
    weight_cpu = ((torch.arange(n) % 113 - 56) / 128).to(dtype) if has_weight else None
    x64, dy64 = source.double(), grad_cpu.double()
    inv64 = torch.rsqrt(x64.square().mean(-1) + 1e-5)
    norm64 = x64 * inv64[:, None]
    if has_weight:
        weight64 = weight_cpu.double()
        expected_y = norm64 * weight64
        weighted_dy = dy64 * weight64
        expected_dw = (dy64 * norm64).sum(0)
    else:
        expected_y = norm64
        weighted_dy = dy64
        expected_dw = None
    expected_dx = (
        weighted_dy - norm64 * (norm64 * weighted_dy).mean(-1, keepdim=True)
    ) * inv64[:, None]
    x = source.to(flag_gems.device)
    dy = grad_cpu.to(x.device)
    weight = weight_cpu.to(x.device) if has_weight else None
    y, rstd = flag_gems._fused_rms_norm(x, [n], weight, 1e-5)
    second_y, second_rstd = flag_gems._fused_rms_norm(x, [n], weight, 1e-5)
    utils.gems_assert_close(y.cpu(), expected_y, dtype)
    utils.gems_assert_close(rstd.cpu(), inv64, torch.float32)
    utils.gems_assert_equal(y.cpu(), second_y.cpu())
    utils.gems_assert_equal(rstd.cpu(), second_rstd.cpu())
    masks = (
        ((True, True), (True, False), (False, True), (False, False))
        if has_weight
        else ((True, False), (False, False))
    )
    for mask in masks:
        dx, dw = flag_gems._fused_rms_norm_backward(dy, x, [n], rstd, weight, mask)
        if mask[0]:
            assert dx.shape == shape
            utils.gems_assert_close(dx.cpu(), expected_dx, dtype)
        else:
            assert dx is None
        if mask[1]:
            assert dw.shape == (n,)
            utils.gems_assert_close(dw.cpu(), expected_dw, dtype, reduce_dim=m)
        else:
            assert dw is None
