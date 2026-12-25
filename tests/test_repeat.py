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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    REPEAT_SIZES = [(2, 3, 4, 5)]
else:
    REPEAT_SIZES = [(2, 3, 4, 5), (5, 0, 4)]


@pytest.mark.repeat
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("sizes", REPEAT_SIZES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_repeat(shape, sizes, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    sizes = utils.unsqueeze_tuple(sizes, inp.ndim)

    ref_out = ref_inp.repeat(*sizes)
    res_out = flag_gems.repeat(inp, sizes)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.repeat
def test_scalar_repeat_has_fresh_storage():
    x = torch.tensor(7.0, device=flag_gems.device)
    out = flag_gems.repeat(x, ())
    assert out.shape == ()
    assert out.data_ptr() != x.data_ptr()
    utils.gems_assert_equal(out, torch.tensor(7.0))


@pytest.mark.repeat_backward
@pytest.mark.parametrize(
    "shape,repeats",
    [
        ((3, 5), (2, 3)),
        ((2, 3), (2, 1, 3)),
        ((2, 3, 4), (1, 2, 1)),
        ((2, 3), (2, 1)),
        ((2, 3), (3, 1)),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_repeat_backward(shape, repeats, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    padded_shape = (1,) * (len(repeats) - len(shape)) + shape
    grad = torch.randn(
        tuple(a * b for a, b in zip(repeats, padded_shape)),
        dtype=dtype,
        device=flag_gems.device,
    )
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    res_inp = inp.detach().requires_grad_()

    ref_out = ref_inp.repeat(*repeats)
    res_out = flag_gems.repeat(res_inp, repeats)
    (ref_grad,) = torch.autograd.grad(ref_out, ref_inp, utils.to_reference(grad))
    (res_grad,) = torch.autograd.grad(res_out, res_inp, grad)
    direct_grad = flag_gems.repeat_backward(grad, repeats, shape)

    reduce_dim = math.prod(repeats)
    utils.gems_assert_close(res_grad, ref_grad, dtype, reduce_dim=reduce_dim, atol=1e-3)
    utils.gems_assert_close(
        direct_grad, ref_grad, dtype, reduce_dim=reduce_dim, atol=1e-3
    )


@pytest.mark.repeat_backward
@pytest.mark.parametrize(
    "dtype", [d for d in utils.FLOAT_DTYPES if d in (torch.float16, torch.bfloat16)]
)
@pytest.mark.parametrize("leading", [(2,), (2, 2)])
def test_repeat_backward_leading_dims_round_between_sums(dtype, leading):
    x = torch.ones((2, 3), device=flag_gems.device, dtype=dtype, requires_grad=True)
    ref = utils.to_reference(x.detach()).requires_grad_()
    repeats = leading + (1, 3)
    # At this magnitude one is half an ulp. A flat, high-precision sum
    # incorrectly retains the one across the leading-axis reduction.
    scale = 2 / torch.finfo(dtype).eps
    values = torch.zeros(leading + (3,), dtype=dtype)
    values.reshape(-1, 3)[0, 0] = scale
    values.reshape(-1, 3)[0, 1] = -scale
    values.reshape(-1, 3)[1, 0] = 1
    grad = values[..., None, :, None].expand(*leading, 2, 3, 3).reshape(*leading, 2, 9)
    grad = grad.to(x.device)
    (expected,) = torch.autograd.grad(
        ref.repeat(*repeats), ref, utils.to_reference(grad)
    )
    (actual,) = torch.autograd.grad(flag_gems.repeat(x, repeats), x, grad)
    utils.gems_assert_equal(actual, expected)
    utils.gems_assert_equal(flag_gems.repeat_backward(grad, repeats, x.shape), expected)


@pytest.mark.repeat_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_repeat_backward_zero_repeat(dtype):
    inp = torch.randn((3, 5), dtype=dtype, device=flag_gems.device)
    grad = torch.empty((6, 0), dtype=dtype, device=flag_gems.device)
    result = flag_gems.repeat_backward(grad, (2, 0), inp.shape)
    expected = torch.zeros_like(utils.to_reference(inp))
    utils.gems_assert_equal(result, expected)


@pytest.mark.repeat_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_repeat_backward_registered_dispatch(dtype):
    inp = torch.randn((7, 11), dtype=dtype, device=flag_gems.device, requires_grad=True)
    repeats = (2, 3)
    grad = torch.randn((14, 33), dtype=dtype, device=flag_gems.device)
    # With no added leading axes the VJP is the sum of the repeated entries.
    # For the observed MUSA BF16 mismatch use a same-input independent FP64
    # reference to distinguish native rounding from the FlagGems reduction.
    independent_ref = flag_gems.vendor_name == "mthreads" and dtype == torch.bfloat16
    ref_inp = (
        inp.detach().cpu().double()
        if independent_ref
        else utils.to_reference(inp.detach())
    ).requires_grad_()
    grad_ref = grad.cpu().double() if independent_ref else utils.to_reference(grad)
    (ref_grad,) = torch.autograd.grad(ref_inp.repeat(*repeats), ref_inp, grad_ref)

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["repeat"])
        out = inp.repeat(*repeats)
        assert "RepeatAutogradFunction" in type(out.grad_fn).__name__
        (res_grad,) = torch.autograd.grad(out, inp, grad)
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    utils.gems_assert_close(
        res_grad, ref_grad, dtype, reduce_dim=math.prod(repeats), atol=1e-3
    )


@pytest.mark.repeat_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_repeat_backward_noncontiguous(dtype):
    inp = torch.randn((5, 7), dtype=dtype, device=flag_gems.device).t()
    repeats = (2, 3)
    grad = torch.randn((15, 14), dtype=dtype, device=flag_gems.device).t()
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    res_inp = inp.detach().requires_grad_()

    (ref_grad,) = torch.autograd.grad(
        ref_inp.repeat(*repeats), ref_inp, utils.to_reference(grad)
    )
    (res_grad,) = torch.autograd.grad(flag_gems.repeat(res_inp, repeats), res_inp, grad)
    utils.gems_assert_close(
        res_grad, ref_grad, dtype, reduce_dim=math.prod(repeats), atol=1e-3
    )


@pytest.mark.repeat_backward
@pytest.mark.skipif(
    flag_gems.vendor_name in ("enflame", "ascend"),
    reason=(
        "enflame GCU / ascend torch profiler reports no device-side kernel events "
        "on this backend (device_time_total is 0 for every event), so the kernel "
        "launch count cannot be measured"
    ),
)
@utils._SKIP_CUDA_PROFILER_ON_NPU
def test_repeat_backward_single_kernel():
    from torch.profiler import ProfilerActivity, profile, supported_activities

    activities = supported_activities()
    activity = getattr(ProfilerActivity, flag_gems.device.upper(), None)
    if activity not in activities:
        activity = getattr(ProfilerActivity, "PrivateUse1", None)
    assert activity in activities, f"No device profiler for {flag_gems.device}"

    inp = torch.randn(
        (32, 64), dtype=torch.float32, device=flag_gems.device, requires_grad=True
    )
    repeats = (2, 3)
    grad = torch.randn((64, 192), dtype=torch.float32, device=flag_gems.device)
    out = flag_gems.repeat(inp, repeats)

    def kernel_launches(prof):
        if flag_gems.vendor_name == "kunlunxin":
            # XPU can expose device records without durations. Count the
            # actual launches, never their CPU-side operators or parents.
            return [
                (event.key, event.count)
                for event in prof.events()
                if event.device_type != torch.autograd.DeviceType.CPU
            ]
        return [
            (event.key, event.count)
            for event in prof.key_averages()
            if event.device_time_total > 0
        ]

    trace = [activity]
    if flag_gems.vendor_name == "kunlunxin" and ProfilerActivity.CPU in activities:
        trace.append(ProfilerActivity.CPU)
    with profile(activities=trace) as prof:
        (actual,) = torch.autograd.grad(out, inp, grad)
        flag_gems.runtime.torch_device_fn.synchronize()

    ref_inp = inp.detach().cpu().requires_grad_()
    (expected,) = torch.autograd.grad(ref_inp.repeat(*repeats), ref_inp, grad.cpu())
    utils.gems_assert_close(
        actual, expected, inp.dtype, reduce_dim=math.prod(repeats), atol=1e-3
    )
    launches = kernel_launches(prof)
    if not launches and flag_gems.vendor_name == "kunlunxin":
        # Distinguish a missing trace from a missing backward kernel.
        with profile(activities=trace) as control:
            torch.add(inp.detach(), 1)
            flag_gems.runtime.torch_device_fn.synchronize()
        control_launches = kernel_launches(control)
        if not control_launches:
            pytest.skip(
                "XPU profiler reports no device records even for native add; "
                "numeric backward passed, hardware launch count unavailable"
            )
        pytest.fail(
            f"No repeat backward device launches; native add: {control_launches}"
        )
    backward = [item for item in launches if "repeat_backward" in item[0].lower()]
    assert len(backward) == 1 and backward[0][1] == 1, launches
    assert sum(count for _, count in launches) == 1, launches


@pytest.mark.repeat_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="Kunlun shared backward entry contract"
)
def test_kunlun_repeat_backward_launch_entry(monkeypatch):
    # The vendor's repeat autograd bridge calls the common backward module.
    # Observe the actual launch entry and delegate to the original kernel;
    # this is separate from hardware profiler event counting.
    import importlib

    common = importlib.import_module("flag_gems.ops.repeat")
    kernel = common.repeat_backward_kernel
    launches = []

    class LaunchProbe:
        def __getitem__(self, grid):
            run = kernel[grid]

            def counted(*args, **kwargs):
                launches.append(grid)
                return run(*args, **kwargs)

            return counted

    monkeypatch.setattr(common, "repeat_backward_kernel", LaunchProbe())
    inp = torch.randn(
        (32, 64), dtype=torch.float32, device=flag_gems.device, requires_grad=True
    )
    repeats = (2, 3)
    # Bounded binary fractions ensure all six replica sums are exact.
    grad_cpu = ((torch.arange(64 * 192) % 13 - 6) / 16).reshape(64, 192)
    out = flag_gems.repeat(inp, repeats)
    (actual,) = torch.autograd.grad(out, inp, grad_cpu.to(inp.device))
    ref = inp.detach().cpu().requires_grad_()
    (expected,) = torch.autograd.grad(ref.repeat(*repeats), ref, grad_cpu)
    assert len(launches) == 1, launches
    utils.gems_assert_equal(actual, expected)


@pytest.mark.repeat_backward
def test_scalar_repeat_retains_backward_and_fresh_storage():
    x = torch.tensor(7.0, device=flag_gems.device, requires_grad=True)
    out = flag_gems.repeat(x, ())
    assert out.shape == () and out.data_ptr() != x.data_ptr()
    (grad,) = torch.autograd.grad(out, x, torch.tensor(2.0, device=x.device))
    utils.gems_assert_equal(grad, torch.tensor(2.0))


@pytest.mark.repeat
@pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="THead Python entry")
def test_thead_scalar_repeat_integer_count():
    import inspect

    # FlagGems already imports the vendor under its dispatcher alias.
    # Re-importing the fully qualified package re-runs its ATen registrations.
    thead_repeat = flag_gems.repeat
    source = inspect.getsourcefile(thead_repeat)
    assert source is not None and source.endswith("/_thead/ops/repeat.py")

    x = torch.tensor(7.0, device=flag_gems.device)
    result = thead_repeat(x, 2)
    utils.gems_assert_equal(result, torch.full((2,), 7.0))


@pytest.mark.repeat
@pytest.mark.skipif(flag_gems.vendor_name != "iluvatar", reason="Iluvatar repeat")
@pytest.mark.parametrize("sizes", [(2, 3, 1, 2, 1), (2, 1, 2, 1, 1, 2)])
def test_iluvatar_repeat_high_rank(sizes):
    host = torch.arange(2 * 3 * 5 * 7 * 11, dtype=torch.float32).reshape(2, 3, 5, 7, 11)
    x = host.to(flag_gems.device).transpose(1, 4)
    actual = flag_gems.repeat(x, sizes)
    utils.gems_assert_equal(actual.cpu(), host.transpose(1, 4).repeat(sizes))
