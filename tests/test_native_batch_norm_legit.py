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
import math

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg
from .accuracy_utils import gems_assert_close, to_reference

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    TRAININGS = [True]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    TRAININGS = [True, False]

SHAPES = [
    (16, 3),
    (32, 32, 32),
    (8, 32, 224, 224),
    (2050, 16, 32, 32),
    (8, 16, 3, 224, 224),
]


def _expected_stats_dtype(fn, dtype):
    if fn.__module__.startswith("flag_gems.ops."):
        return torch.promote_types(dtype, torch.float32)
    return dtype


@pytest.mark.native_batch_norm_legit
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("affine", [True, False])
@pytest.mark.parametrize("training", TRAININGS)
def test_native_batch_norm_legit(shape, dtype, affine, training):
    if flag_gems.vendor_name == "cambricon":
        torch.manual_seed(23)
        torch.mlu.manual_seed_all(23)
    C = shape[1]

    inp = torch.randn(size=shape, dtype=dtype, device=flag_gems.device)
    weight = (
        torch.randn(size=(C,), dtype=dtype, device=flag_gems.device) if affine else None
    )
    bias = (
        torch.randn(size=(C,), dtype=dtype, device=flag_gems.device) if affine else None
    )
    running_mean = torch.zeros(size=(C,), dtype=dtype, device=flag_gems.device)
    running_var = torch.ones(size=(C,), dtype=dtype, device=flag_gems.device)

    eps = 1e-5
    momentum = 0.1

    ref_inp = utils.to_reference(inp, True)
    ref_weight = utils.to_reference(weight, True)
    ref_bias = utils.to_reference(bias, True)
    ref_running_mean = utils.to_reference(running_mean, True)
    ref_running_var = utils.to_reference(running_var, True)

    (
        ref_out,
        ref_save_mean,
        ref_save_var,
    ) = torch.ops.aten._native_batch_norm_legit.default(
        ref_inp,
        ref_weight,
        ref_bias,
        ref_running_mean,
        ref_running_var,
        training,
        momentum,
        eps,
    )

    (
        res_out,
        res_save_mean,
        res_save_var,
    ) = flag_gems._native_batch_norm_legit(
        inp,
        weight,
        bias,
        running_mean,
        running_var,
        training,
        momentum,
        eps,
    )

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(running_mean, ref_running_mean, dtype)
    utils.gems_assert_close(running_var, ref_running_var, dtype)
    stats_dtype = _expected_stats_dtype(flag_gems._native_batch_norm_legit, dtype)
    if training:
        utils.gems_assert_close(res_save_mean, ref_save_mean, stats_dtype)
        utils.gems_assert_close(res_save_var, ref_save_var, stats_dtype)


@pytest.mark.native_batch_norm_legit_no_stats
@pytest.mark.parametrize("shape", [(16, 3), (8, 16, 32), (4, 8, 16, 16)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("affine", [True, False])
def test_native_batch_norm_legit_no_stats(shape, dtype, affine):
    channels = shape[1]
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    original = utils.to_reference(inp)
    weight = (
        torch.randn(channels, dtype=dtype, device=flag_gems.device) if affine else None
    )
    bias = (
        torch.randn(channels, dtype=dtype, device=flag_gems.device) if affine else None
    )

    ref = torch.ops.aten._native_batch_norm_legit.no_stats(
        utils.to_reference(inp, True),
        utils.to_reference(weight, True),
        utils.to_reference(bias, True),
        True,
        0.1,
        1e-5,
    )
    result = flag_gems._native_batch_norm_legit_no_stats(
        inp, weight, bias, True, 0.1, 1e-5
    )

    stats_dtype = _expected_stats_dtype(
        flag_gems._native_batch_norm_legit_no_stats, dtype
    )
    for actual, expected, expected_dtype in zip(
        result, ref, (dtype, stats_dtype, stats_dtype)
    ):
        utils.gems_assert_close(actual, expected, expected_dtype)
    utils.gems_assert_equal(inp, original)


@pytest.mark.native_batch_norm_legit_out
@pytest.mark.native_batch_norm_legit_no_stats_out
@pytest.mark.parametrize(
    "overload",
    [
        pytest.param("out", marks=pytest.mark.native_batch_norm_legit_out),
        pytest.param(
            "no_stats_out", marks=pytest.mark.native_batch_norm_legit_no_stats_out
        ),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_native_batch_norm_legit_out(overload, dtype):
    shape = (4, 8, 16, 16)
    channels = shape[1]
    stats_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    weight = torch.randn(channels, dtype=dtype, device=flag_gems.device)
    bias = torch.randn(channels, dtype=dtype, device=flag_gems.device)

    # Upcast the reference path so the (optionally CPU) reference is computed
    # in high precision, matching how the other tests build their baseline.
    ref_inp = utils.to_reference(inp, True)
    ref_weight = utils.to_reference(weight, True)
    ref_bias = utils.to_reference(bias, True)

    # The reference out tensors follow the (upcast) reference dtype/device; the
    # gems-side out tensors stay in the native dtype on flag_gems.device.
    ref_out = torch.empty_like(ref_inp)
    ref_mean = torch.empty(channels, dtype=ref_inp.dtype, device=ref_inp.device)
    ref_invstd = torch.empty_like(ref_mean)
    out = torch.empty_like(inp)
    save_mean = torch.empty(channels, dtype=stats_dtype, device=flag_gems.device)
    save_invstd = torch.empty_like(save_mean)

    if overload == "out":
        running_mean = torch.zeros(channels, dtype=dtype, device=flag_gems.device)
        running_var = torch.ones(channels, dtype=dtype, device=flag_gems.device)
        ref_running_mean = utils.to_reference(running_mean.clone(), True)
        ref_running_var = utils.to_reference(running_var.clone(), True)
        ref = torch.ops.aten._native_batch_norm_legit.out(
            ref_inp,
            ref_weight,
            ref_bias,
            ref_running_mean,
            ref_running_var,
            True,
            0.1,
            1e-5,
            out=ref_out,
            save_mean=ref_mean,
            save_invstd=ref_invstd,
        )
        result = flag_gems._native_batch_norm_legit_out(
            inp,
            weight,
            bias,
            running_mean,
            running_var,
            True,
            0.1,
            1e-5,
            out=out,
            save_mean=save_mean,
            save_invstd=save_invstd,
        )
        utils.gems_assert_close(running_mean, ref_running_mean, dtype)
        utils.gems_assert_close(running_var, ref_running_var, dtype)
    else:
        ref = torch.ops.aten._native_batch_norm_legit.no_stats_out(
            ref_inp,
            ref_weight,
            ref_bias,
            True,
            0.1,
            1e-5,
            out=ref_out,
            save_mean=ref_mean,
            save_invstd=ref_invstd,
        )
        result = flag_gems._native_batch_norm_legit_no_stats_out(
            inp,
            weight,
            bias,
            True,
            0.1,
            1e-5,
            out=out,
            save_mean=save_mean,
            save_invstd=save_invstd,
        )

    assert result[0].data_ptr() == out.data_ptr()
    assert result[1].data_ptr() == save_mean.data_ptr()
    assert result[2].data_ptr() == save_invstd.data_ptr()
    # gems-side output dtypes: out follows the input dtype, stats stay float32.
    # The reference may be upcast, so compare dtypes against the gems-side
    # expectation rather than the (possibly upcast) reference dtype.
    expected_dtypes = (dtype, stats_dtype, stats_dtype)
    for actual, expected, expected_dtype in zip(result, ref, expected_dtypes):
        assert actual.dtype == expected_dtype
        utils.gems_assert_close(actual.to(dtype), expected.to(dtype), dtype)


def _backward_reference(shape, dtype, training, affine, device):
    """Build the forward graph and return its native gradients.

    The reference reuses the same saved statistics the FlagGems forward hands to
    its backward, so the comparison isolates the backward kernel rather than the
    forward reduction order.
    """
    channels = shape[1]
    inp = torch.randn(shape, dtype=dtype, device=device)
    weight = torch.randn(channels, dtype=dtype, device=device) if affine else None
    bias = torch.randn(channels, dtype=dtype, device=device) if affine else None
    running_mean = torch.zeros(channels, dtype=dtype, device=device)
    running_var = torch.ones(channels, dtype=dtype, device=device)
    grad = torch.randn(shape, dtype=dtype, device=device)
    return inp, weight, bias, running_mean, running_var, grad


@pytest.mark.native_batch_norm_legit_backward
@pytest.mark.underscore_native_batch_norm_legit
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("affine", [True, False])
@pytest.mark.parametrize("training", TRAININGS)
def test_native_batch_norm_legit_backward(shape, dtype, affine, training):
    channels = shape[1]
    inp, weight, bias, running_mean, running_var, grad = _backward_reference(
        shape, dtype, training, affine, flag_gems.device
    )
    reduction = math.prod(shape) // channels

    res_inp = inp.detach().clone().requires_grad_(True)
    res_weight = (
        None if weight is None else weight.detach().clone().requires_grad_(True)
    )
    res_bias = None if bias is None else bias.detach().clone().requires_grad_(True)
    out, save_mean, save_invstd = flag_gems._native_batch_norm_legit(
        res_inp,
        res_weight,
        res_bias,
        running_mean.clone(),
        running_var.clone(),
        training,
        0.1,
        1e-5,
    )
    # The ATen node keeps the saved statistics out of the graph.
    assert save_mean.requires_grad is False
    assert save_invstd.requires_grad is False
    assert type(out.grad_fn).__name__ == "_NativeBatchNormLegitBackwardBackward"

    targets = [t for t in (res_inp, res_weight, res_bias) if t is not None]
    res_grads = torch.autograd.grad(out, targets, grad)

    # The reference runs on the CPU under ``--ref cpu``, so its tensors are
    # built from the reference copies and moved back for the comparison.
    ref_inp = utils.to_reference(inp, True).detach().requires_grad_(True)
    ref_weight = (
        None
        if weight is None
        else utils.to_reference(weight, True).detach().requires_grad_(True)
    )
    ref_bias = (
        None
        if bias is None
        else utils.to_reference(bias, True).detach().requires_grad_(True)
    )
    ref_out, _, _ = torch.ops.aten._native_batch_norm_legit.default(
        ref_inp,
        ref_weight,
        ref_bias,
        utils.to_reference(running_mean, True).clone(),
        utils.to_reference(running_var, True).clone(),
        training,
        0.1,
        1e-5,
    )
    ref_grad = utils.to_reference(grad, True)
    ref_grads = torch.autograd.grad(
        ref_out,
        [t for t in (ref_inp, ref_weight, ref_bias) if t is not None],
        ref_grad,
    )

    # ``--ref cpu`` upcasts the reference to float64; compare in the operator's
    # own dtype as the other backward tests in this repository do.
    utils.gems_assert_close(out, ref_out.to(out.dtype), dtype)
    for res_grad, ref_grad in zip(res_grads, ref_grads):
        ref_grad = ref_grad.to(res_grad.dtype)
        assert res_grad.shape == ref_grad.shape
        assert res_grad.dtype == ref_grad.dtype
        utils.gems_assert_close(
            res_grad, ref_grad, dtype, reduce_dim=reduction, atol=1e-2
        )


@pytest.mark.native_batch_norm_legit_backward
@pytest.mark.underscore_native_batch_norm_legit
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_native_batch_norm_legit_backward_noncontiguous(dtype):
    shape = (8, 8, 6, 10)
    channels = shape[1]
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    # Both layouts are dense but not row-major, so they exercise the strided
    # gradient path; ``channels_last`` must also keep ATen's memory format.
    channels_last = inp.to(memory_format=torch.channels_last)
    assert channels_last.is_contiguous(memory_format=torch.channels_last)
    weight = torch.randn(channels, dtype=dtype, device=flag_gems.device)
    reduction = math.prod(shape) // channels
    layouts = {
        "channels_last": channels_last,
        "permuted": inp.transpose(2, 3),
    }
    for name, value in layouts.items():
        grad = torch.randn_like(value)
        res_inp = value.detach().clone().requires_grad_(True)
        # The reference leaf lives wherever ``to_reference`` puts it (CPU under
        # ``--ref cpu``) and keeps the layout being exercised.
        ref_leaf = utils.to_reference(value, True)
        ref_inp = ref_leaf.detach().clone().requires_grad_(True)
        res_out = flag_gems._native_batch_norm_legit(
            res_inp,
            weight,
            None,
            torch.zeros(channels, dtype=dtype, device=flag_gems.device),
            torch.ones(channels, dtype=dtype, device=flag_gems.device),
            True,
            0.1,
            1e-5,
        )[0]
        ref_stats = (
            torch.zeros(channels, dtype=ref_inp.dtype, device=ref_inp.device),
            torch.ones(channels, dtype=ref_inp.dtype, device=ref_inp.device),
        )
        ref_out = torch.ops.aten._native_batch_norm_legit.default(
            ref_inp,
            utils.to_reference(weight, True),
            None,
            ref_stats[0],
            ref_stats[1],
            True,
            0.1,
            1e-5,
        )[0]
        (res_grad,) = torch.autograd.grad(res_out, res_inp, grad)
        (ref_grad,) = torch.autograd.grad(
            ref_out, ref_inp, utils.to_reference(grad, True)
        )
        ref_grad = ref_grad.to(res_grad.dtype)
        # The gradient buffer must follow ATen's memory-format choice.
        assert res_grad.stride() == ref_grad.stride(), name
        utils.gems_assert_close(
            res_grad, ref_grad, dtype, reduce_dim=reduction, atol=1e-2
        )


@pytest.mark.native_batch_norm_legit_backward
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize(
    "mask", [[True, True, True], [True, False, False], [False, True, False]]
)
def test_native_batch_norm_legit_backward_output_mask(dtype, mask):
    shape = (4, 8, 5, 7)
    channels = shape[1]
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    weight = torch.randn(channels, dtype=dtype, device=flag_gems.device)
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    save_mean = torch.zeros(channels, dtype=torch.float32, device=flag_gems.device)
    save_invstd = torch.ones(channels, dtype=torch.float32, device=flag_gems.device)
    # grad_weight/grad_bias are undivided channel sums, so the tolerance follows
    # the number of reduced elements (same rule as test_batch_norm_backward).
    reduction = math.prod(shape) // channels
    _bn_legit_bwd_run = importlib.import_module(
        "flag_gems.ops._native_batch_norm_legit"
    )._bn_legit_bwd_run
    res = _bn_legit_bwd_run(
        grad,
        inp,
        weight,
        None,
        None,
        save_mean,
        save_invstd,
        True,
        1e-5,
        mask,
    )
    ref = torch.ops.aten.native_batch_norm_backward.default(
        utils.to_reference(grad, True),
        utils.to_reference(inp, True),
        utils.to_reference(weight, True),
        None,
        None,
        utils.to_reference(save_mean, True),
        utils.to_reference(save_invstd, True),
        True,
        1e-5,
        mask,
    )
    for actual, expected in zip(res, ref):
        assert (actual is None) == (expected is None)
        if actual is not None:
            utils.gems_assert_close(
                actual,
                expected.to(actual.dtype),
                dtype,
                reduce_dim=reduction,
                atol=1e-2,
            )


@pytest.mark.native_batch_norm_legit_backward
def test_native_batch_norm_legit_backward_mixed_precision_bias_dtype():
    """Mixed-precision FP16 input with FP32 params must preserve FP32 param grads."""
    device = flag_gems.device
    x = torch.randn((1, 2, 65536), dtype=torch.float16, device=device)
    w = torch.ones((2,), dtype=torch.float32, device=device)
    b = torch.zeros((2,), dtype=torch.float32, device=device, requires_grad=True)
    rm = torch.zeros((2,), dtype=torch.float32, device=device)
    rv = torch.ones((2,), dtype=torch.float32, device=device)
    grad_out = torch.ones((1, 2, 65536), dtype=torch.float16, device=device)

    out, _, _ = flag_gems._native_batch_norm_legit(
        x, w, b, rm.clone(), rv.clone(), False, 0.1, 1e-5
    )
    (gb,) = torch.autograd.grad(out, b, grad_out)
    assert gb.dtype == torch.float32
    expected = torch.tensor([65536.0, 65536.0], dtype=torch.float32, device=device)
    gems_assert_close(gb, to_reference(expected), torch.float32)


@pytest.mark.native_batch_norm_legit_backward
def test_native_batch_norm_legit_backward_strided_weight():
    """Non-contiguous weight must use logical channel values in backward."""
    device = flag_gems.device
    x = torch.randn((2, 2, 8), dtype=torch.float32, device=device, requires_grad=True)
    w_buf = torch.tensor([2.0, 77.0, 3.0, 88.0], dtype=torch.float32, device=device)
    w = w_buf[::2]
    assert w.stride(0) == 2
    b = torch.zeros((2,), dtype=torch.float32, device=device)
    rm = torch.zeros((2,), dtype=torch.float32, device=device)
    rv = torch.ones((2,), dtype=torch.float32, device=device)
    grad_out = torch.randn_like(x)

    out, _, _ = flag_gems._native_batch_norm_legit(
        x, w, b, rm.clone(), rv.clone(), False, 0.1, 1e-5
    )
    (res_gx,) = torch.autograd.grad(out, x, grad_out)

    ref_x = to_reference(x.detach()).requires_grad_(True)
    ref_out, _, _ = torch.ops.aten._native_batch_norm_legit(
        ref_x,
        to_reference(w),
        to_reference(b),
        to_reference(rm.clone()),
        to_reference(rv.clone()),
        False,
        0.1,
        1e-5,
    )
    (ref_gx,) = torch.autograd.grad(ref_out, ref_x, to_reference(grad_out))
    gems_assert_close(res_gx, ref_gx, torch.float32)


@pytest.mark.native_batch_norm_legit_backward
@pytest.mark.skipif(
    not flag_gems.runtime.device.support_fp64, reason="FP64 not supported"
)
def test_native_batch_norm_legit_backward_fp64():
    """FP64 inputs must retain FP64 precision rather than downcasting to FP32."""
    device = flag_gems.device
    x = torch.randn((2, 3, 16), dtype=torch.float64, device=device, requires_grad=True)
    w = torch.randn((3,), dtype=torch.float64, device=device, requires_grad=True)
    b = torch.randn((3,), dtype=torch.float64, device=device, requires_grad=True)
    rm = torch.zeros((3,), dtype=torch.float64, device=device)
    rv = torch.ones((3,), dtype=torch.float64, device=device)
    grad_out = torch.randn_like(x)

    out, _, _ = flag_gems._native_batch_norm_legit(
        x, w, b, rm.clone(), rv.clone(), True, 0.1, 1e-5
    )
    res_gx, res_gw, res_gb = torch.autograd.grad(out, (x, w, b), grad_out)

    ref_x = to_reference(x.detach()).requires_grad_(True)
    ref_w = to_reference(w.detach()).requires_grad_(True)
    ref_b = to_reference(b.detach()).requires_grad_(True)
    ref_out, _, _ = torch.ops.aten._native_batch_norm_legit(
        ref_x,
        ref_w,
        ref_b,
        to_reference(rm.clone()),
        to_reference(rv.clone()),
        True,
        0.1,
        1e-5,
    )
    ref_gx, ref_gw, ref_gb = torch.autograd.grad(
        ref_out, (ref_x, ref_w, ref_b), to_reference(grad_out)
    )
    gems_assert_close(res_gx, ref_gx, torch.float64)
    gems_assert_close(res_gw, ref_gw, torch.float64)
    gems_assert_close(res_gb, ref_gb, torch.float64)


@pytest.mark.native_batch_norm_legit
@pytest.mark.native_batch_norm_legit_backward
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64]
)
def test_native_batch_norm_legit_saved_stats_and_shifted_backward(dtype):
    if dtype == torch.float64 and not flag_gems.runtime.device.support_fp64:
        pytest.skip("FP64 not supported")
    if not flag_gems._native_batch_norm_legit.__module__.startswith("flag_gems.ops."):
        pytest.skip("backend uses vendor _native_batch_norm_legit override")

    device = flag_gems.device
    stats_dtype = torch.promote_types(dtype, torch.float32)
    rng = torch.Generator(device=device).manual_seed(920102)
    shape = (4, 16, 32)
    x0 = (torch.randn(shape, generator=rng, device=device) * 0.25 + 8.0).to(dtype)
    grad_out = torch.randn(shape, generator=rng, device=device).to(dtype)
    w0 = torch.linspace(0.75, 1.25, 16, device=device, dtype=dtype)
    b0 = torch.linspace(-0.1, 0.1, 16, device=device, dtype=dtype)
    rm0 = torch.zeros(16, device=device, dtype=stats_dtype)
    rv0 = torch.ones(16, device=device, dtype=stats_dtype)

    # Eval mode must also preserve accumulation dtype on saved-stat outputs.
    _, eval_mean, eval_invstd = flag_gems._native_batch_norm_legit(
        x0, w0, b0, rm0.clone(), rv0.clone(), False, 0.1, 1e-5
    )
    assert eval_mean.dtype == stats_dtype
    assert eval_invstd.dtype == stats_dtype

    x = x0.detach().clone().requires_grad_(True)
    w = w0.detach().clone().requires_grad_(True)
    b = b0.detach().clone().requires_grad_(True)
    out, save_mean, save_invstd = flag_gems._native_batch_norm_legit(
        x, w, b, rm0.clone(), rv0.clone(), True, 0.1, 1e-5
    )
    assert save_mean.dtype == stats_dtype
    assert save_invstd.dtype == stats_dtype
    dx, dw, db = torch.autograd.grad(out, (x, w, b), grad_out)

    ref_args = [v.to(torch.float64).detach().requires_grad_() for v in (x0, w0, b0)]
    ref_out = torch.nn.functional.batch_norm(
        ref_args[0],
        rm0.clone().to(torch.float64),
        rv0.clone().to(torch.float64),
        ref_args[1],
        ref_args[2],
        True,
        0.1,
        1e-5,
    )
    ref_dx, ref_dw, ref_db = torch.autograd.grad(
        ref_out, ref_args, grad_out.to(torch.float64)
    )
    dx_rel = ((dx.double() - ref_dx).norm() / ref_dx.norm()).item()
    dw_rel = ((dw.double() - ref_dw).norm() / ref_dw.norm()).item()
    db_rel = ((db.double() - ref_db).norm() / ref_db.norm()).item()
    if dtype == torch.bfloat16:
        assert dx_rel < 0.005, f"bf16 legit dx rel L2 too high: {dx_rel:.6f}"
        assert dw_rel < 0.008, f"bf16 legit dw rel L2 too high: {dw_rel:.6f}"
        assert db_rel < 0.008, f"bf16 legit db rel L2 too high: {db_rel:.6f}"
    elif dtype == torch.float16:
        assert dx_rel < 0.0008, f"fp16 legit dx rel L2 too high: {dx_rel:.6f}"
        assert dw_rel < 0.0015, f"fp16 legit dw rel L2 too high: {dw_rel:.6f}"
        assert db_rel < 0.0015, f"fp16 legit db rel L2 too high: {db_rel:.6f}"
    else:
        assert dx_rel < 1e-4, f"{dtype} legit dx rel L2 too high: {dx_rel:.6f}"
        assert dw_rel < 1e-4, f"{dtype} legit dw rel L2 too high: {dw_rel:.6f}"
        assert db_rel < 1e-4, f"{dtype} legit db rel L2 too high: {db_rel:.6f}"
