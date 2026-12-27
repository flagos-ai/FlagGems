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

import math

import numpy as np
import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    # QUICK_MODE restricts to a single dtype to speed up smoke runs; the full
    # utils.FLOAT_DTYPES set is used otherwise (matches tests/test_rms_norm.py).
    FLOAT_DTYPES = [torch.float32]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES


@pytest.mark.fused_rms_norm
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fused_rms_norm(shape, dtype):
    N = shape[1]
    layer_shape = [
        N,
    ]
    np.random.seed(0)
    np_inp = np.random.uniform(-0.1, 0.1, shape[:2]).astype(np.float32)
    np_grad = np.random.uniform(-0.01, 0.01, shape[:2]).astype(np.float32)
    np_weight = np.random.uniform(-0.1, 0.1, layer_shape).astype(np.float32)

    inp = torch.tensor(np_inp, dtype=dtype, device=flag_gems.device, requires_grad=True)
    weight = torch.tensor(
        np_weight, dtype=dtype, device=flag_gems.device, requires_grad=True
    )

    eps = 1e-5

    ref_inp = utils.to_reference(inp)
    ref_weight = utils.to_reference(weight)

    def _torch_rms_norm(x, weight, eps):
        upcast_x = x.to(torch.float32)
        variance = upcast_x.pow(2).mean(-1, keepdim=True)
        inv_rms = torch.rsqrt(variance + eps)
        hidden_states = upcast_x * inv_rms.to(torch.float32)
        hidden_states = hidden_states.to(x.dtype)
        return weight * hidden_states, inv_rms.squeeze(-1)

    ref_out, ref_inv_rms = _torch_rms_norm(ref_inp, weight=ref_weight, eps=eps)
    res_out, res_inv_rms = flag_gems._fused_rms_norm(
        inp, list(layer_shape), weight=weight, eps=eps
    )

    # Check forward outputs
    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(res_inv_rms, ref_inv_rms, torch.float32)

    # Check backward
    res_grad = torch.tensor(
        np_grad, dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    ref_grad = utils.to_reference(res_grad)

    res_in_grad, res_weight_grad = torch.autograd.grad(res_out, (inp, weight), res_grad)
    ref_in_grad, ref_weight_grad = torch.autograd.grad(
        ref_out, (ref_inp, ref_weight), ref_grad
    )

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)
    utils.gems_assert_close(res_weight_grad, ref_weight_grad, dtype, reduce_dim=N)


@pytest.mark.fused_rms_norm
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fused_rms_norm_no_weight(shape, dtype):
    """Test _fused_rms_norm without weight parameter."""
    N = shape[1]
    layer_shape = [
        N,
    ]
    np.random.seed(0)
    np_inp = np.random.uniform(-0.1, 0.1, shape[:2]).astype(np.float32)

    inp = torch.tensor(np_inp, dtype=dtype, device=flag_gems.device)
    eps = 1e-5

    ref_inp = utils.to_reference(inp)

    def _torch_rms_norm_no_weight(x, eps):
        upcast_x = x.to(torch.float32)
        variance = upcast_x.pow(2).mean(-1, keepdim=True)
        inv_rms = torch.rsqrt(variance + eps)
        hidden_states = upcast_x * inv_rms.to(torch.float32)
        hidden_states = hidden_states.to(x.dtype)
        return hidden_states, inv_rms.squeeze(-1)

    ref_out, ref_inv_rms = _torch_rms_norm_no_weight(ref_inp, eps=eps)
    res_out, res_inv_rms = flag_gems._fused_rms_norm(
        inp, list(layer_shape), weight=None, eps=eps
    )

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(res_inv_rms, ref_inv_rms, torch.float32)


@pytest.mark.fused_rms_norm
def test_fused_rms_norm_aten_dispatch():
    """Ensure torch.ops.aten._fused_rms_norm dispatches to the FlagGems kernel."""
    N = 512
    inp = torch.randn(128, N, dtype=torch.float32, device=flag_gems.device)
    weight = torch.randn(N, dtype=torch.float32, device=flag_gems.device)
    eps = 1e-5

    ref_inp = utils.to_reference(inp)
    ref_weight = utils.to_reference(weight)

    upcast_x = ref_inp.to(torch.float32)
    variance = upcast_x.pow(2).mean(-1, keepdim=True)
    inv_rms = torch.rsqrt(variance + eps)
    ref_out = ref_weight * (upcast_x * inv_rms).to(ref_inp.dtype)
    ref_inv_rms = inv_rms.squeeze(-1)

    res_out, res_inv_rms = flag_gems._fused_rms_norm(inp, [N], weight, eps)

    utils.gems_assert_close(res_out, ref_out, torch.float32)
    utils.gems_assert_close(res_inv_rms, ref_inv_rms, torch.float32)


def _torch_rms_norm_backward(grad_out, x, normalized_shape, rstd, weight, output_mask):
    """Reference RMS-norm backward computed in float32."""
    ndim_batch = x.ndim - len(normalized_shape)
    reduce_dims = tuple(range(ndim_batch, x.ndim))
    upcast_x = x.to(torch.float32)
    # rstd has shape (M,); broadcast it back over the normalized dims.
    inv_rms = rstd.to(torch.float32).reshape(
        x.shape[:ndim_batch] + (1,) * len(normalized_shape)
    )
    normalized = upcast_x * inv_rms
    numel = int(np.prod(normalized_shape))

    dx = None
    if output_mask[0]:
        g = grad_out.to(torch.float32)
        if weight is not None:
            g = g * weight.to(torch.float32)
        row_sum = (normalized * g).sum(dim=reduce_dims, keepdim=True)
        dx = ((g - normalized / numel * row_sum) * inv_rms).to(x.dtype)

    dw = None
    if output_mask[1] and weight is not None:
        reduce_batch = tuple(range(ndim_batch))
        dw = (grad_out.to(torch.float32) * normalized).sum(dim=reduce_batch)
        dw = dw.reshape(normalized_shape).to(x.dtype)

    return dx, dw


@pytest.mark.fused_rms_norm_backward
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("output_mask", [(True, True), (True, False), (False, True)])
def test_fused_rms_norm_backward(shape, dtype, output_mask):
    """Directly exercise aten._fused_rms_norm_backward for each output_mask."""
    N = shape[1]
    normalized_shape = [N]
    eps = 1e-5

    np.random.seed(0)
    np_inp = np.random.uniform(-0.1, 0.1, shape[:2]).astype(np.float32)
    np_grad = np.random.uniform(-0.01, 0.01, shape[:2]).astype(np.float32)
    np_weight = np.random.uniform(-0.1, 0.1, normalized_shape).astype(np.float32)

    inp = torch.tensor(np_inp, dtype=dtype, device=flag_gems.device)
    grad = torch.tensor(np_grad, dtype=dtype, device=flag_gems.device)
    weight = torch.tensor(np_weight, dtype=dtype, device=flag_gems.device)
    rstd = torch.rsqrt(inp.to(torch.float32).pow(2).mean(dim=-1) + eps)

    ref_dx, ref_dw = _torch_rms_norm_backward(
        utils.to_reference(grad),
        utils.to_reference(inp),
        normalized_shape,
        utils.to_reference(rstd),
        utils.to_reference(weight),
        output_mask,
    )

    res_dx, res_dw = flag_gems._fused_rms_norm_backward(
        grad, inp, normalized_shape, rstd, weight, list(output_mask)
    )

    for actual, expected in zip((res_dx, res_dw), (ref_dx, ref_dw)):
        if expected is not None:
            assert actual.device == inp.device
            assert actual.dtype == dtype
            assert actual.shape == expected.shape
    if output_mask[0]:
        utils.gems_assert_close(res_dx, ref_dx, dtype)
    else:
        assert res_dx is None
    if output_mask[1]:
        utils.gems_assert_close(res_dw, ref_dw, dtype, reduce_dim=N)
    else:
        assert res_dw is None


@pytest.mark.fused_rms_norm_backward
@pytest.mark.parametrize(
    "shape", [(2, 16, 16), (4096, 16, 16)]
)  # M*N 512 (small path) / 1M (fused path)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("output_mask", [(True, True), (True, False), (False, True)])
def test_fused_rms_norm_backward_multidim(shape, dtype, output_mask):
    """Multi-dim normalized_shape: dw must come back shaped like
    normalized_shape (aten::_fused_rms_norm_backward semantics), not flat."""
    normalized_shape = [16, 16]
    N = math.prod(normalized_shape)
    eps = 1e-5

    np.random.seed(0)
    np_inp = np.random.uniform(-0.1, 0.1, shape).astype(np.float32)
    np_grad = np.random.uniform(-0.01, 0.01, shape).astype(np.float32)
    np_weight = np.random.uniform(-0.1, 0.1, normalized_shape).astype(np.float32)

    inp = torch.tensor(np_inp, dtype=dtype, device=flag_gems.device)
    grad = torch.tensor(np_grad, dtype=dtype, device=flag_gems.device)
    weight = torch.tensor(np_weight, dtype=dtype, device=flag_gems.device)
    rstd = torch.rsqrt(inp.to(torch.float32).pow(2).mean(dim=(-2, -1)) + eps).reshape(
        -1
    )

    ref_dx, ref_dw = _torch_rms_norm_backward(
        utils.to_reference(grad),
        utils.to_reference(inp),
        normalized_shape,
        utils.to_reference(rstd),
        utils.to_reference(weight),
        output_mask,
    )

    res_dx, res_dw = flag_gems._fused_rms_norm_backward(
        grad, inp, normalized_shape, rstd, weight, list(output_mask)
    )

    for actual, expected in zip((res_dx, res_dw), (ref_dx, ref_dw)):
        if expected is not None:
            assert actual.device == inp.device
            assert actual.dtype == dtype
            assert actual.shape == expected.shape
    if output_mask[0]:
        utils.gems_assert_close(res_dx, ref_dx, dtype)
    else:
        assert res_dx is None
    if output_mask[1]:
        utils.gems_assert_close(res_dw, ref_dw, dtype, reduce_dim=N)
    else:
        assert res_dw is None


@pytest.mark.fused_rms_norm
def test_fused_rms_norm_multidim_autograd():
    """Autograd path with a multi-dim weight: dw flows back as the weight
    gradient, so its shape must be normalized_shape (a flat gradient raises)."""
    torch.manual_seed(0)
    inp = torch.randn(1024, 16, 16, dtype=torch.float32, device=flag_gems.device)
    weight = torch.randn(16, 16, dtype=torch.float32, device=flag_gems.device)
    weight.requires_grad_(True)
    out, _ = flag_gems._fused_rms_norm(inp, [16, 16], weight)
    out.sum().backward()
    assert weight.grad is not None
    assert weight.grad.shape == (16, 16)


@pytest.mark.fused_rms_norm_backward
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fused_rms_norm_backward_no_weight(shape, dtype):
    """aten._fused_rms_norm_backward without a weight tensor returns dw=None."""
    N = shape[1]
    normalized_shape = [N]
    eps = 1e-5

    np.random.seed(0)
    np_inp = np.random.uniform(-0.1, 0.1, shape[:2]).astype(np.float32)
    np_grad = np.random.uniform(-0.01, 0.01, shape[:2]).astype(np.float32)

    inp = torch.tensor(np_inp, dtype=dtype, device=flag_gems.device)
    grad = torch.tensor(np_grad, dtype=dtype, device=flag_gems.device)
    rstd = torch.rsqrt(inp.to(torch.float32).pow(2).mean(dim=-1) + eps)

    ref_dx, _ = _torch_rms_norm_backward(
        utils.to_reference(grad),
        utils.to_reference(inp),
        normalized_shape,
        utils.to_reference(rstd),
        None,
        (True, False),
    )

    res_dx, res_dw = flag_gems._fused_rms_norm_backward(
        grad, inp, normalized_shape, rstd, None, [True, False]
    )

    assert res_dw is None
    assert res_dx.device == inp.device
    assert res_dx.dtype == dtype
    assert res_dx.shape == inp.shape
    utils.gems_assert_close(res_dx, ref_dx, dtype)


@pytest.mark.fused_rms_norm
@pytest.mark.fused_rms_norm_backward
@pytest.mark.parametrize("width", [4097, 8193])
@pytest.mark.parametrize("has_weight", [False, True])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fused_rms_norm_wide_row_boundary(width, has_weight, dtype):
    # Independent high-precision CPU reference; non-divisible widths cover
    # the last partial block in both forward and backward.
    x = torch.randn((3, width), dtype=dtype, device=flag_gems.device)
    weight = (
        torch.randn(width, dtype=dtype, device=flag_gems.device) if has_weight else None
    )
    dy = torch.randn_like(x)
    x_ref = x.cpu().double()
    w_ref = weight.cpu().double() if has_weight else None
    dy_ref = dy.cpu().double()
    inv = torch.rsqrt(x_ref.square().mean(-1) + 1e-5)
    norm = x_ref * inv[:, None]
    expected = norm * w_ref if has_weight else norm
    out, rstd = flag_gems._fused_rms_norm(x, [width], weight, 1e-5)
    utils.gems_assert_close(out, expected, dtype)
    utils.gems_assert_close(rstd, inv, torch.float32)
    dx, dw = flag_gems._fused_rms_norm_backward(
        dy, x, [width], rstd, weight, (True, has_weight)
    )
    g = dy_ref * w_ref if has_weight else dy_ref
    dx_ref = (g - norm * (norm * g).mean(-1, keepdim=True)) * inv[:, None]
    utils.gems_assert_close(dx, dx_ref, dtype)
    if has_weight:
        utils.gems_assert_close(dw, (dy_ref * norm).sum(0), dtype, reduce_dim=3)
    else:
        assert dw is None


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
@pytest.mark.parametrize("shape", [(2, 4097), (3, 8193), (200, 40999)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("has_weight", [False, True])
def test_fused_rms_norm_wide_bounded_masks(shape, dtype, has_weight):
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


@pytest.mark.fused_rms_norm
@pytest.mark.fused_rms_norm_backward
@pytest.mark.parametrize(
    "operand", ["input", "weight", "grad", "stats", "strided_stats"]
)
def test_fused_rms_norm_negative_view(operand):
    rows, width = 3, 17
    x = (torch.arange(rows * width).reshape(rows, width) % 19 - 7).float() / 8
    w = (torch.arange(width).float() + 1) / 16
    dy = (torch.arange(x.numel()).reshape_as(x) % 7 - 2).float() / 16

    def device_value(t, name):
        if name == operand:
            result = (-t).to(flag_gems.device)._neg_view()
            assert result.is_neg() and result.is_contiguous()
            return result
        return t.to(flag_gems.device)

    inp = device_value(x, "input")
    weight = device_value(w, "weight")
    grad = device_value(dy, "grad")
    ref_x = x.double().requires_grad_()
    ref_w = w.double().requires_grad_()
    ref_inv = (ref_x.square().mean(-1) + 1e-5).rsqrt()
    ref_y = ref_x * ref_inv[:, None] * ref_w
    ref_dx, ref_dw = torch.autograd.grad(ref_y, (ref_x, ref_w), dy.double())
    y, inv = flag_gems._fused_rms_norm(inp, (width,), weight, 1e-5)
    saved = ref_inv.detach().float()
    if operand == "strided_stats":
        saved = torch.stack((saved, torch.zeros_like(saved)), 1).to(inp.device)[:, 0]
        assert not saved.is_contiguous()
    else:
        saved = device_value(saved, "stats")
    dx, dw = flag_gems._fused_rms_norm_backward(
        grad, inp, (width,), saved, weight, (True, True)
    )
    for got, ref in ((y, ref_y), (inv, ref_inv), (dx, ref_dx), (dw, ref_dw)):
        assert got.device == inp.device and got.dtype == x.dtype
        assert got.shape == ref.shape
        utils.gems_assert_close(got.cpu(), ref.detach(), x.dtype)
