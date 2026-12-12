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

import hashlib
import json
import math
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import torch
import triton

import flag_gems
from flag_gems import runtime

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES


@contextmanager
def _registered_dispatch(*ops):
    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=list(ops))
        yield
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar


@pytest.mark.rms_norm
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_rms_norm(shape, dtype):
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
        hidden_states = upcast_x * torch.rsqrt(variance + eps).to(torch.float32)
        hidden_states = hidden_states.to(x.dtype)
        return weight * hidden_states

    ref_out = _torch_rms_norm(ref_inp, weight=ref_weight, eps=eps)
    res_out = flag_gems.rms_norm(inp, list(layer_shape), weight=weight, eps=eps)

    res_grad = torch.tensor(
        np_grad, dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    ref_grad = utils.to_reference(res_grad)

    res_grad, res_weight_grad = torch.autograd.grad(res_out, (inp, weight), res_grad)
    ref_grad, ref_weight_grad = torch.autograd.grad(
        ref_out, (ref_inp, ref_weight), ref_grad
    )

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(res_grad, ref_grad, dtype)
    utils.gems_assert_close(res_weight_grad, ref_weight_grad, dtype, reduce_dim=N)


@pytest.mark.rms_norm
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("pitch", [512, 576, 640])
def test_rms_norm_pitched_rows(dtype, pitch):
    rows, columns, eps = 13, 512, 1e-5
    source = torch.randn((rows, pitch), dtype=dtype, device=flag_gems.device)
    x = source[:, :columns].requires_grad_()
    w = torch.randn(columns, dtype=dtype, device=x.device).requires_grad_()
    expected_input = x.detach().contiguous().requires_grad_()
    expected_weight = w.detach().clone().requires_grad_()
    dy = torch.randn_like(x)

    actual = flag_gems.rms_norm(x, (columns,), w, eps)
    expected = flag_gems.rms_norm(expected_input, (columns,), expected_weight, eps)
    fp32 = x.detach().cpu().float()
    normalized = (fp32 * torch.rsqrt(fp32.square().mean(-1, keepdim=True) + eps)).to(
        dtype
    )
    oracle = normalized * w.detach().cpu()
    assert actual.is_contiguous()
    utils.gems_assert_close(actual, oracle, dtype)
    utils.gems_assert_equal(actual, utils.to_reference(expected))

    actual_grads = torch.autograd.grad(actual, (x, w), dy)
    expected_grads = torch.autograd.grad(
        expected, (expected_input, expected_weight), dy
    )
    for grad, expected_grad in zip(actual_grads, expected_grads):
        utils.gems_assert_equal(grad, utils.to_reference(expected_grad))


@pytest.mark.rms_norm
@pytest.mark.parametrize("layout", ["transposed", "batched"])
def test_rms_norm_compact_fallback(layout):
    columns, eps = 512, 1e-5
    if layout == "transposed":
        x = torch.randn((columns, 13), device=flag_gems.device).t()
    else:
        # Two leading dimensions cannot be indexed with a single row pitch.
        x = torch.randn((3, 13, columns), device=flag_gems.device).transpose(0, 1)
    assert not x.is_contiguous()
    w = torch.randn(columns, device=x.device)
    actual = flag_gems.rms_norm(x, (columns,), w, eps)
    oracle = torch.nn.functional.rms_norm(x.cpu(), (columns,), w.cpu(), eps)
    assert actual.is_contiguous()
    utils.gems_assert_close(actual, oracle, x.dtype)


@pytest.mark.rms_norm
@pytest.mark.skipif(
    flag_gems.rms_norm.__module__ != "flag_gems.ops.rms_norm",
    reason="Checks the generic RMSNorm kernel launch guards",
)
def test_rms_norm_empty_rows(monkeypatch):
    class NoLaunch:
        def __getitem__(self, grid):
            pytest.fail(f"empty RMSNorm launched grid {grid}")

    for name in (
        "rms_norm_kernel",
        "rms_norm_grad_dx_kernel",
        "rms_norm_grad_dw_kernel",
    ):
        monkeypatch.setitem(flag_gems.rms_norm.__globals__, name, NoLaunch())

    x = torch.empty((0, 512), device=flag_gems.device, requires_grad=True)
    w = torch.ones(512, device=x.device, requires_grad=True)
    y = flag_gems.rms_norm(x, (512,), w)
    assert y.shape == x.shape
    dx, dw = torch.autograd.grad(y, (x, w), torch.empty_like(y))
    assert dx.shape == x.shape
    utils.gems_assert_equal(dw, torch.zeros_like(w.cpu()))


# Ascend coreDim and large-tensor regressions.
MAX_CORE_DIM = 65535


@pytest.fixture(scope="module")
def ascend_rms_norm():
    """Globals of the module that actually launches the kernels.

    The Ascend backend loads its op files under a second, private module name,
    so ``importlib.import_module`` returns a different module object than the
    one ``flag_gems.rms_norm`` closes over; patching the import would be a no-op.
    """
    return flag_gems.rms_norm.__globals__


class _GridRecorder:
    """Stand-in for a launched kernel that records the grid it was given."""

    def __init__(self, kernel):
        self._kernel = kernel
        self.grids = []

    def __getitem__(self, grid):
        if isinstance(grid, int):
            grid = (grid,)
        self.grids.append(tuple(grid))
        return self._kernel[grid]


def _reference(x, weight, dy, eps):
    """RMSNorm forward and backward in fp32, written out explicitly.

    Kept free of autograd so that the large-M cases below do not need the
    saved activations twice.
    """
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    y = (xf * rstd) * weight.float()

    dyf = dy.float()
    z = dyf * weight.float()
    proj = (z * xf).sum(-1, keepdim=True) / x.shape[-1]
    dx = (z - xf * rstd.pow(2) * proj) * rstd
    # dL/dw_j = sum_i dy_ij * x_ij * rstd_i; unlike dx this carries no weight_j.
    dw = (dyf * xf * rstd).sum(0)
    return y, dx, dw


def _check(M, N, dtype):
    eps = 1e-5
    torch.manual_seed(0)
    x = torch.randn((M, N), dtype=dtype, device=flag_gems.device).requires_grad_(True)
    weight = torch.randn((N,), dtype=dtype, device=flag_gems.device).requires_grad_(
        True
    )
    dy = torch.randn((M, N), dtype=dtype, device=flag_gems.device)
    ref_y, ref_dx, ref_dw = _reference(
        utils.to_reference(x.detach()),
        utils.to_reference(weight.detach()),
        utils.to_reference(dy),
        eps,
    )

    out = flag_gems.rms_norm(x, [N], weight, eps)
    res_y = out.detach()
    out.backward(dy)
    res_dx, res_dw = x.grad, weight.grad

    utils.gems_assert_close(res_y, ref_y, dtype, reduce_dim=N)
    utils.gems_assert_close(res_dx, ref_dx, dtype, reduce_dim=N)
    # d_weight sums M rows, so its magnitude grows with M and blows past the
    # fp16 range long before 65535 rows; compare it in fp32 instead. A sum of M
    # fp16 products only reorders it, so allow a relative tolerance; a strict
    # 1e-6 rtol would gate on summation order rather than on correctness.
    assert res_dw.dtype == dtype
    torch.testing.assert_close(
        utils.to_cpu(res_dw, ref_dw).float(),
        ref_dw,
        rtol=1e-2,
        atol=1e-2 * ref_dw.abs().max(),
    )
    return res_y, res_dx, res_dw


@pytest.mark.rms_norm
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend launch-grid regression"
)
@pytest.mark.parametrize(
    "M, N",
    [
        (65536, 512),  # 65536 rows: one row past the limit.
        (786432, 512),  # The reported coreDim, a realistic token count.
        (70000, 1024),
    ],
)
def test_rms_norm_ascend_core_dim_boundary(ascend_rms_norm, M, N):
    assert M > MAX_CORE_DIM

    names = [
        "rms_norm_kernel",
        "rms_norm_grad_dx_kernel",
        "rms_norm_grad_dw_kernel",
    ]
    # On a TensorView-capable build the forward is served by the tiled kernel
    # instead, which has to cap its grid for the same reason. Record it too and
    # require the forward to come from exactly one of the two.
    forward_names = {"rms_norm_kernel"}
    if "rms_norm_tv_kernel" in ascend_rms_norm:
        names.append("rms_norm_tv_kernel")
        forward_names.add("rms_norm_tv_kernel")

    saved = {name: ascend_rms_norm[name] for name in names}
    recs = {name: _GridRecorder(saved[name]) for name in names}
    try:
        ascend_rms_norm.update(recs)
        _check(M, N, torch.float16)
    finally:
        ascend_rms_norm.update(saved)

    forward_launches = sum(len(recs[name].grids) for name in forward_names)
    assert forward_launches == 1, f"forward launched {forward_launches} times"

    for name, rec in recs.items():
        if name not in forward_names:
            assert len(rec.grids) == 1, f"{name} launched {len(rec.grids)} times"
        for grid in rec.grids:
            # NPU collapses a 2D grid to 1D, so the product is the coreDim.
            core_dim = 1
            for dim in grid:
                core_dim *= dim
            assert 0 < core_dim <= MAX_CORE_DIM, f"{name} launched coreDim={core_dim}"


@pytest.mark.rms_norm
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend launch-grid regression"
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_rms_norm_ascend_core_dim_capped(ascend_rms_norm, monkeypatch, dtype):
    # Cap the grid far below M so every program walks many rows; this covers the
    # in-kernel row loop itself, independent of the real hardware limit.
    monkeypatch.setitem(ascend_rms_norm, "MAX_CORE_DIM", 3)
    _check(1024, 128, dtype)


@pytest.mark.rms_norm
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend launch-grid regression"
)
@pytest.mark.parametrize("M, N", [(2048, 128), (1, 4096), (3, 1)])
def test_rms_norm_ascend_small_shapes(ascend_rms_norm, M, N):
    # M below the cap must keep the one-row-per-program path intact.
    _check(M, N, torch.float32)


@pytest.mark.rms_norm
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend RMSNorm")
@pytest.mark.parametrize(
    "shape,normalized_shape", [((0, 128), (128,)), ((2, 0), (0,)), ((0, 3, 4), (3, 4))]
)
def test_rms_norm_ascend_review_empty(
    ascend_rms_norm, monkeypatch, shape, normalized_shape
):
    class NoLaunch:
        def __getitem__(self, grid):
            pytest.fail(f"empty RMSNorm launched grid {grid}")

    for name in (
        "rms_norm_kernel",
        "rms_norm_grad_dx_kernel",
        "rms_norm_grad_dw_kernel",
    ):
        monkeypatch.setitem(ascend_rms_norm, name, NoLaunch())
    x = torch.empty(
        shape, device=flag_gems.device, dtype=torch.float16, requires_grad=True
    )
    weight = torch.ones(
        normalized_shape, device=x.device, dtype=torch.float32, requires_grad=True
    )
    y, inv = ascend_rms_norm["rms_norm_forward"](x, normalized_shape, weight)
    assert y.shape == x.shape
    dx, dw = ascend_rms_norm["rms_norm_backward"](
        torch.empty_like(x), x, inv, normalized_shape, weight
    )
    assert dx.shape == x.shape and dw.shape == weight.shape and dw.dtype == weight.dtype
    result = flag_gems.rms_norm(x, normalized_shape, weight)
    result.backward(torch.empty_like(x))
    torch.npu.synchronize()
    torch.testing.assert_close(dw.cpu(), torch.zeros_like(weight.cpu()))
    torch.testing.assert_close(weight.grad.cpu(), torch.zeros_like(weight.cpu()))


@pytest.mark.rms_norm
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend RMSNorm")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "shape,normalized_shape", [((1024, 16), (16,)), ((2, 3, 4), (3, 4))]
)
def test_rms_norm_ascend_review_weight_gradient(dtype, shape, normalized_shape):
    x_cpu = torch.ones(shape, dtype=torch.float64, requires_grad=True)
    w_cpu = torch.ones(normalized_shape, dtype=torch.float64, requires_grad=True)
    ref = torch.nn.functional.rms_norm(x_cpu, normalized_shape, w_cpu, eps=1e-5)
    ref.backward(torch.full_like(ref, 128))
    x = x_cpu.detach().to(device=flag_gems.device, dtype=dtype).requires_grad_()
    weight = w_cpu.detach().to(device=x.device, dtype=torch.float32).requires_grad_()
    result = flag_gems.rms_norm(x, normalized_shape, weight, eps=1e-5)
    result.backward(torch.full_like(result, 128))
    torch.npu.synchronize()
    assert weight.grad.shape == weight.shape and weight.grad.dtype == weight.dtype
    assert torch.isfinite(weight.grad).all()
    utils.gems_assert_close(
        result, ref.detach().float(), dtype, reduce_dim=math.prod(normalized_shape)
    )
    torch.testing.assert_close(
        weight.grad.cpu(), w_cpu.grad.float(), rtol=1e-5, atol=1e-4
    )
    torch.testing.assert_close(
        x.grad.cpu().float(), x_cpu.grad.float(), rtol=1e-2, atol=3e-5
    )


@pytest.mark.rms_norm
@pytest.mark.parametrize("width", [17, 4097])
def test_operator_contract_rms_norm_forward(width):
    x = torch.randn((3, width), device=flag_gems.device)
    w = torch.randn(width, device=flag_gems.device)
    ref = (
        x.cpu()
        * torch.rsqrt(torch.mean(x.cpu() ** 2, dim=-1, keepdim=True) + 1e-5)
        * w.cpu()
    )
    utils.gems_assert_close(
        flag_gems.rms_norm(x, (width,), w, 1e-5).cpu(),
        ref,
        ref.dtype,
        rtol=2e-5,
        atol=2e-5,
    )


@pytest.mark.rms_norm
@pytest.mark.skipif(
    os.environ.get("FLAGGEMS_LARGE_TENSOR_TESTS") != "1",
    reason="explicit opt-in: allocates over 8 GiB for the int32 element boundary",
)
def test_operator_contract_rms_norm_crosses_int32_element_offset():
    width = 1024
    rows = 2**31 // width + 1
    x = torch.ones((rows, width), dtype=torch.float16, device=flag_gems.device)
    w = torch.ones(width, dtype=x.dtype, device=x.device)
    actual = flag_gems.rms_norm(x, (width,), w, 1e-5)
    # Independent scalar reference; do not allocate a second full-size FP32 tensor.
    expected = torch.full((3, width), (1 + 1e-5) ** -0.5, dtype=x.dtype)
    sample = actual[[0, rows // 2, rows - 1]].cpu()
    utils.gems_assert_close(sample, expected, expected.dtype, atol=1e-5)


@pytest.mark.rms_norm
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("width", [17, 4097])
@pytest.mark.parametrize("with_weight", [False, True])
def test_review_rms_norm_default_eps_public(dtype, width, with_weight, monkeypatch):
    source = torch.full((2, width), 1e-4, dtype=dtype)
    cpu_weight = torch.ones(width, dtype=dtype) if with_weight else None
    expected = torch.ops.aten.rms_norm.default(source, [width], cpu_weight, None)
    # Independent check for the ATen accumulation-dtype default.
    explicit = torch.ops.aten.rms_norm.default(
        source, [width], cpu_weight, torch.finfo(torch.float32).eps
    )
    utils.gems_assert_equal(expected, explicit)
    x = source.to(flag_gems.device)
    weight = None if cpu_weight is None else cpu_weight.to(flag_gems.device)
    original = flag_gems.rms_norm
    calls = []

    def observed(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    observed.__name__ = original.__name__
    monkeypatch.setattr(flag_gems, "rms_norm", observed)
    with _registered_dispatch("rms_norm"):
        assert "rms_norm" in flag_gems.all_registered_keys()
        actual = torch.ops.aten.rms_norm.default(x, [width], weight, None)
    assert calls == [True]
    utils.gems_assert_close(actual.cpu(), expected, expected.dtype, atol=1e-5)


@pytest.mark.rms_norm
@pytest.mark.parametrize(
    "normalized_shape,weight_shape", [([], ()), ([3], (3,)), ([4], (1,))]
)
def test_review_rms_norm_prelaunch_shape_guard(normalized_shape, weight_shape):
    source = torch.ones(2, 4)
    cpu_weight = torch.ones(weight_shape)
    with pytest.raises(RuntimeError):
        torch.ops.aten.rms_norm.default(source, normalized_shape, cpu_weight, None)
    x = source.to(flag_gems.device)
    weight = cpu_weight.to(flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.rms_norm(x, normalized_shape, weight)


@pytest.mark.rms_norm
@pytest.mark.parametrize("shape", [(0, 17), (2, 0), (0, 0)])
@pytest.mark.parametrize("with_weight", [False, True])
def test_review_rms_norm_empty_public_default(shape, with_weight):
    source = torch.empty(shape)
    width = shape[-1]
    cpu_weight = torch.ones(width) if with_weight else None
    expected = torch.ops.aten.rms_norm.default(source, [width], cpu_weight, None)
    x = source.to(flag_gems.device)
    weight = None if cpu_weight is None else cpu_weight.to(flag_gems.device)
    with _registered_dispatch("rms_norm"):
        actual = torch.ops.aten.rms_norm.default(x, [width], weight, None)
    utils.gems_assert_close(actual.cpu(), expected, expected.dtype, atol=1e-5)


@pytest.mark.rms_norm
@pytest.mark.parametrize("operand", ["input", "weight", "grad"])
def test_rms_norm_negative_view(operand):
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

    inp = device_value(x, "input").requires_grad_()
    weight = device_value(w, "weight").requires_grad_()
    grad = device_value(dy, "grad")
    y = flag_gems.rms_norm(inp, (width,), weight, 1e-5)
    dx, dw = torch.autograd.grad(y, (inp, weight), grad)

    ref_x = x.double().requires_grad_()
    ref_w = w.double().requires_grad_()
    ref_y = ref_x * (ref_x.square().mean(-1, keepdim=True) + 1e-5).rsqrt() * ref_w
    ref_dx, ref_dw = torch.autograd.grad(ref_y, (ref_x, ref_w), dy.double())
    for got, ref in ((y, ref_y), (dx, ref_dx), (dw, ref_dw)):
        assert got.device == inp.device and got.dtype == x.dtype
        assert got.shape == ref.shape
        utils.gems_assert_close(got.detach().cpu(), ref.detach(), x.dtype)


def _wide_bf16_repro_inputs(device, M=128, N=8192):
    """Build a synthetic, in-bounds BF16 input where tiling changes rounding.

    Column 0 carries a large in-bounds value (128..255) whose FP32 square has
    ULP >= 2^-9, while the remaining columns carry 2^-5 (square 2^-10) plus
    consecutive BF16 probe values in [1.0, 4.0). Different ``TILE_N`` loop
    strides change how many small squares are absorbed into lane 0 before the
    final reduction, shifting ``rrms`` across BF16 half-ULP rounding boundaries.
    """
    x = torch.full((M, N), 2.0**-5, dtype=torch.bfloat16)
    x[:, 0] = torch.linspace(128.0, 255.0, M, dtype=torch.bfloat16)
    bf16_probes = torch.arange(0x3F80, 0x3F80 + 256, dtype=torch.int16).view(
        torch.bfloat16
    )
    x[:, 1:257] = bf16_probes.unsqueeze(0)
    weight = torch.ones((N,), dtype=torch.bfloat16)
    return x.to(device=device), weight.to(device=device)


def _torch_bf16_rms_norm_ref(x, weight, eps=1e-5):
    xf = x.to(torch.float32)
    rrms = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * rrms).to(x.dtype) * weight


def _tensor_raw_sha256(tensor):
    t = tensor.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        raw = t.view(torch.uint16).numpy().tobytes()
    else:
        raw = t.numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


@pytest.mark.rms_norm
def test_rms_norm_deterministic_config_selection_portable():
    mod_globals = flag_gems.rms_norm.__globals__
    select_cfg = mod_globals.get("get_deterministic_rms_norm_loop_config")
    if select_cfg is None:
        pytest.skip("Backend overrides rms_norm without loop-config selector")

    c_large = triton.Config({"TILE_N": 8192}, num_warps=16, num_stages=2)
    c_mid = triton.Config({"TILE_N": 2048}, num_warps=8, num_stages=2)
    c_small_w8 = triton.Config({"TILE_N": 1024}, num_warps=8, num_stages=2)
    c_small_w4 = triton.Config({"TILE_N": 1024}, num_warps=4, num_stages=2)

    chosen_a = select_cfg([c_large, c_mid, c_small_w8, c_small_w4])
    chosen_b = select_cfg([c_small_w4, c_large, c_small_w8, c_mid])
    assert chosen_a.all_kwargs() == c_small_w4.all_kwargs()
    assert chosen_b.all_kwargs() == c_small_w4.all_kwargs()

    fallback = select_cfg([])
    assert fallback.kwargs["TILE_N"] == 1024
    assert fallback.num_warps == 4


@pytest.mark.rms_norm
def test_rms_norm_wide_bf16_tiling_divergence():
    if torch.bfloat16 not in utils.FLOAT_DTYPES:
        pytest.skip("BF16 not enabled on this backend")
    mod_globals = flag_gems.rms_norm.__globals__
    loop_kernel = mod_globals.get("rms_norm_loop_kernel")
    select_cfg = mod_globals.get("get_deterministic_rms_norm_loop_config")
    if loop_kernel is None or select_cfg is None:
        pytest.skip("Backend does not use generic rms_norm_loop_kernel")

    configs = runtime.get_tuned_config("rms_norm_loop")
    distinct_tiles = {c.kwargs.get("TILE_N") for c in configs}
    if len(distinct_tiles) < 2:
        pytest.skip("Backend has fewer than two distinct rms_norm_loop tilings")

    x, weight = _wide_bf16_repro_inputs(flag_gems.device)
    M, N = x.shape
    eps = 1e-5
    ref_y = _torch_bf16_rms_norm_ref(
        utils.to_reference(x), utils.to_reference(weight), eps=eps
    )

    det_cfg = select_cfg(configs)
    jit_fn = loop_kernel.jit_function

    def _run_cfg(cfg_item):
        y = torch.empty_like(x)
        inv_rms = torch.empty((M,), device=x.device, dtype=torch.float32)
        jit_fn[(M,)](y, inv_rms, x, weight, N, eps, **cfg_item.all_kwargs())
        return y, inv_rms

    y_det, inv_det = _run_cfg(det_cfg)
    utils.gems_assert_close(y_det, ref_y, torch.bfloat16, reduce_dim=N)

    # Compare against supported tilings with a different TILE_N.
    alt_configs = [
        c for c in configs if c.kwargs.get("TILE_N") != det_cfg.kwargs.get("TILE_N")
    ]
    y_diverged = False
    inv_diverged = False
    for alt_cfg in alt_configs:
        y_alt, inv_alt = _run_cfg(alt_cfg)
        utils.gems_assert_close(y_alt, ref_y, torch.bfloat16, reduce_dim=N)
        if not torch.equal(inv_det, inv_alt):
            inv_diverged = True
        if not torch.equal(y_det, y_alt):
            y_diverged = True
            break
    assert (
        y_diverged or inv_diverged
    ), "Expected distinct supported tilings to change FP32/BF16 rounding"
    assert y_diverged, "Expected distinct supported tilings to change BF16 output bits"


@pytest.mark.rms_norm
def test_rms_norm_wide_bf16_deterministic_opt_in_and_restart_repeatability(
    monkeypatch, tmp_path
):
    if torch.bfloat16 not in utils.FLOAT_DTYPES:
        pytest.skip("BF16 not enabled on this backend")
    mod_globals = flag_gems.rms_norm.__globals__
    if "rms_norm_loop_deterministic_kernel" not in mod_globals:
        pytest.skip("Backend does not use generic rms_norm_loop_deterministic_kernel")

    x, weight = _wide_bf16_repro_inputs(flag_gems.device)
    M, N = x.shape
    eps = 1e-5
    ref_y = _torch_bf16_rms_norm_ref(
        utils.to_reference(x), utils.to_reference(weight), eps=eps
    )

    auto_rec = _GridRecorder(mod_globals["rms_norm_loop_kernel"])
    det_rec = _GridRecorder(mod_globals["rms_norm_loop_deterministic_kernel"])
    monkeypatch.setitem(mod_globals, "rms_norm_loop_kernel", auto_rec)
    monkeypatch.setitem(mod_globals, "rms_norm_loop_deterministic_kernel", det_rec)
    monkeypatch.delenv("FLAGGEMS_RMS_NORM_DETERMINISTIC", raising=False)

    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        # Default path retains autotuning.
        torch.use_deterministic_algorithms(False)
        y_auto, _ = mod_globals["rms_norm_forward"](x, [N], weight, eps=eps)
        utils.gems_assert_close(y_auto, ref_y, torch.bfloat16, reduce_dim=N)
        assert auto_rec.grids == [(M,)]
        assert det_rec.grids == []

        # Opt-in via torch.use_deterministic_algorithms(True).
        torch.use_deterministic_algorithms(True)
        y_det_torch, inv_det_torch = mod_globals["rms_norm_forward"](
            x, [N], weight, eps=eps
        )
        utils.gems_assert_close(y_det_torch, ref_y, torch.bfloat16, reduce_dim=N)
        assert auto_rec.grids == [(M,)]
        assert det_rec.grids == [(M,)]

        # Opt-in via FLAGGEMS_RMS_NORM_DETERMINISTIC=1 without global torch flag.
        torch.use_deterministic_algorithms(False)
        monkeypatch.setenv("FLAGGEMS_RMS_NORM_DETERMINISTIC", "1")
        y_det_env, inv_det_env = mod_globals["rms_norm_forward"](
            x, [N], weight, eps=eps
        )
        assert auto_rec.grids == [(M,)]
        assert det_rec.grids == [(M,), (M,)]
        assert torch.equal(y_det_env, y_det_torch)
        assert torch.equal(inv_det_env, inv_det_torch)

        # Public rms_norm / rms_norm_out wrappers inherit deterministic dispatch.
        y_wrap = flag_gems.rms_norm(x, [N], weight, eps=eps)
        assert torch.equal(y_wrap, y_det_torch)
        y_out = torch.empty_like(x)
        mod_globals["rms_norm_out"](y_out, x, [N], weight, eps=eps)
        assert torch.equal(y_out, y_det_torch)
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)

    # Check bitwise repeatability across fresh restarted worker processes.
    input_path = tmp_path / "wide_bf16_rms_norm_inputs.pt"
    torch.save({"x": x.cpu(), "weight": weight.cpu(), "eps": eps}, input_path)

    worker_code = (
        "import hashlib, json, os, sys, torch, flag_gems\n"
        "payload = torch.load(sys.argv[1], map_location='cpu', weights_only=True)\n"
        "if sys.argv[2] == 'torch':\n"
        "    torch.use_deterministic_algorithms(True)\n"
        "x = payload['x'].to(device=flag_gems.device)\n"
        "w = payload['weight'].to(device=flag_gems.device)\n"
        "y, inv = flag_gems.rms_norm.__globals__['rms_norm_forward'](\n"
        "    x, [x.shape[-1]], w, eps=payload['eps']\n"
        ")\n"
        "y_bytes = y.detach().cpu().contiguous().view(torch.uint16).numpy().tobytes()\n"
        "inv_bytes = inv.detach().cpu().contiguous().numpy().tobytes()\n"
        "print(json.dumps({\n"
        "    'y': hashlib.sha256(y_bytes).hexdigest(),\n"
        "    'inv': hashlib.sha256(inv_bytes).hexdigest(),\n"
        "}))\n"
    )

    src_dir = str(Path(flag_gems.__file__).resolve().parent.parent)

    def _run_worker(mode):
        env = os.environ.copy()
        existing_pp = env.get("PYTHONPATH")
        env["PYTHONPATH"] = (
            f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir
        )
        if mode == "env":
            env["FLAGGEMS_RMS_NORM_DETERMINISTIC"] = "1"
        else:
            env.pop("FLAGGEMS_RMS_NORM_DETERMINISTIC", None)
        proc = subprocess.run(
            [sys.executable, "-c", worker_code, str(input_path), mode],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip().splitlines()[-1]

    expected_y_sha = _tensor_raw_sha256(y_det_torch)
    expected_inv_sha = _tensor_raw_sha256(inv_det_torch)

    w1 = json.loads(_run_worker("env"))
    w2 = json.loads(_run_worker("env"))
    w3 = json.loads(_run_worker("torch"))

    assert w1["y"] == expected_y_sha
    assert w1["inv"] == expected_inv_sha
    assert w2 == w1
    assert w3 == w1
