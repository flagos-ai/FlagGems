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

import functools
import os

import pytest
import torch

import flag_gems

from .accuracy_utils import (
    FLOAT_DTYPES,
    gems_assert_close,
    gems_assert_equal,
    to_reference,
)
from .conftest import QUICK_MODE

FLOAT_DTYPES = [torch.float32] if QUICK_MODE else FLOAT_DTYPES
_VENDOR_UNBATCHED_POOLING = ("cambricon", "hygon", "iluvatar", "metax", "sunrise")
_ENFLAME_GCU4_UNBATCHED_SKIP = pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and os.environ.get("ARCH", "").startswith("4"),
    reason="Enflame GCU400 avg_pool3d wrappers still require batched input",
)


AVGPOOL3D_CONFIGS = [
    # (shape, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override)
    # Basic 3x3x3 kernel
    ((2, 3, 16, 16, 16), 3, 2, 1, False, True, None),
    # count_include_pad=False
    ((2, 3, 16, 16, 16), 3, 2, 1, False, False, None),
    # Non-cubic kernel and stride
    ((4, 8, 12, 16, 20), (2, 3, 4), (1, 2, 2), (0, 1, 1), False, True, None),
    # ceil_mode
    ((2, 4, 15, 15, 15), 3, 2, 1, True, True, None),
    # divisor_override: unsupported by torch_xmlir XPU native avg_pool3d, so the
    # aten reference call raises INVALID PARAMETER on kunlunxin; skip there.
    pytest.param(
        (1, 1, 7, 7, 7),
        2,
        1,
        0,
        False,
        True,
        1,
        marks=pytest.mark.skipif(
            flag_gems.vendor_name == "kunlunxin",
            reason="torch_xmlir XPU native avg_pool3d does not support divisor_override",
        ),
    ),
    # Typical CNN shapes
    ((1, 64, 16, 56, 56), 3, 2, 1, False, True, None),
    # No padding
    ((2, 8, 8, 16, 16), 2, 2, 0, False, False, None),
    # Non-symmetric padding
    ((2, 8, 10, 16, 20), 2, 2, (0, 1, 0), False, True, None),
    # Small input
    ((1, 1, 4, 4, 4), 2, 1, 0, False, True, None),
    # Large batch
    ((8, 16, 8, 8, 8), 3, 1, 1, False, True, None),
]


@pytest.mark.avg_pool3d
@pytest.mark.parametrize(
    "shape, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override",
    AVGPOOL3D_CONFIGS,
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_avg_pool3d(
    shape,
    kernel_size,
    stride,
    padding,
    ceil_mode,
    count_include_pad,
    divisor_override,
    dtype,
):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = to_reference(inp, True)

    ref_out = torch.ops.aten.avg_pool3d(
        ref_inp,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        ceil_mode=ceil_mode,
        count_include_pad=count_include_pad,
        divisor_override=divisor_override,
    )

    res_out = flag_gems.avg_pool3d(
        inp,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        ceil_mode=ceil_mode,
        count_include_pad=count_include_pad,
        divisor_override=divisor_override,
    )

    gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.avg_pool3d_backward
@pytest.mark.parametrize(
    "shape, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override",
    AVGPOOL3D_CONFIGS,
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_avg_pool3d_backward(
    shape,
    kernel_size,
    stride,
    padding,
    ceil_mode,
    count_include_pad,
    divisor_override,
    dtype,
):
    if flag_gems.vendor_name == "kunlunxin" and ceil_mode:
        pytest.skip(
            "torch_xmlir XPU native avg_pool3d_backward does not support ceil_mode"
        )
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    ref_inp = to_reference(inp, True)

    ref_out = torch.ops.aten.avg_pool3d(
        ref_inp,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        ceil_mode=ceil_mode,
        count_include_pad=count_include_pad,
        divisor_override=divisor_override,
    )
    out_grad = torch.randn_like(ref_out, dtype=inp.dtype, device=flag_gems.device)
    ref_out_grad = to_reference(out_grad, True)
    ref_inp_grad = torch.ops.aten.avg_pool3d_backward(
        ref_out_grad,
        ref_inp,
        kernel_size,
        stride,
        padding,
        ceil_mode,
        count_include_pad,
        divisor_override,
    )

    res_inp_grad = flag_gems.avg_pool3d_backward(
        out_grad,
        inp,
        kernel_size,
        stride,
        padding,
        ceil_mode,
        count_include_pad,
        divisor_override,
    )
    # 3D backward accumulates over kernel_d * kernel_h * kernel_w elements per
    # input position. With stride < kernel, each input can receive gradient
    # contributions from many overlapping output windows, amplifying fp error.
    # Use kernel_volume^2 as reduce_dim to account for the compounded error
    # from both the accumulation and the per-element division.
    if isinstance(kernel_size, int):
        kd = kh = kw = kernel_size
    else:
        kd, kh, kw = kernel_size
    kernel_volume = kd * kh * kw
    gems_assert_close(
        res_inp_grad, ref_inp_grad, dtype, reduce_dim=kernel_volume * kernel_volume
    )


@pytest.mark.avg_pool3d
@pytest.mark.parametrize(
    "shape, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override",
    AVGPOOL3D_CONFIGS,
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
@_ENFLAME_GCU4_UNBATCHED_SKIP
def test_avg_pool3d_unbatched(
    shape,
    kernel_size,
    stride,
    padding,
    ceil_mode,
    count_include_pad,
    divisor_override,
    dtype,
):
    # Drop the batch dim: ATen accepts (C, D, H, W) for avg_pool3d and returns a
    # 4D tensor (Issue #7797).
    inp = torch.randn(shape[1:], dtype=dtype, device=flag_gems.device)
    ref_inp = to_reference(inp, True)

    ref_out = torch.ops.aten.avg_pool3d(
        ref_inp,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        ceil_mode=ceil_mode,
        count_include_pad=count_include_pad,
        divisor_override=divisor_override,
    )

    res_out = flag_gems.avg_pool3d(
        inp,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        ceil_mode=ceil_mode,
        count_include_pad=count_include_pad,
        divisor_override=divisor_override,
    )

    assert res_out.shape == ref_out.shape
    gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.avg_pool3d_backward
@pytest.mark.parametrize(
    "shape, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override",
    AVGPOOL3D_CONFIGS,
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
@_ENFLAME_GCU4_UNBATCHED_SKIP
def test_avg_pool3d_backward_unbatched(
    shape,
    kernel_size,
    stride,
    padding,
    ceil_mode,
    count_include_pad,
    divisor_override,
    dtype,
):
    if flag_gems.vendor_name == "kunlunxin" and ceil_mode:
        pytest.skip(
            "torch_xmlir XPU native avg_pool3d_backward does not support ceil_mode"
        )
    inp = torch.randn(
        shape[1:], dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    ref_inp = to_reference(inp, True)

    ref_out = torch.ops.aten.avg_pool3d(
        ref_inp,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        ceil_mode=ceil_mode,
        count_include_pad=count_include_pad,
        divisor_override=divisor_override,
    )
    out_grad = torch.randn_like(ref_out, dtype=inp.dtype, device=flag_gems.device)
    ref_out_grad = to_reference(out_grad, True)
    ref_inp_grad = torch.ops.aten.avg_pool3d_backward(
        ref_out_grad,
        ref_inp,
        kernel_size,
        stride,
        padding,
        ceil_mode,
        count_include_pad,
        divisor_override,
    )

    res_inp_grad = flag_gems.avg_pool3d_backward(
        out_grad,
        inp,
        kernel_size,
        stride,
        padding,
        ceil_mode,
        count_include_pad,
        divisor_override,
    )

    assert res_inp_grad.shape == ref_inp_grad.shape
    if isinstance(kernel_size, int):
        kd = kh = kw = kernel_size
    else:
        kd, kh, kw = kernel_size
    kernel_volume = kd * kh * kw
    gems_assert_close(
        res_inp_grad, ref_inp_grad, dtype, reduce_dim=kernel_volume * kernel_volume
    )


@pytest.mark.avg_pool3d_backward
@_ENFLAME_GCU4_UNBATCHED_SKIP
def test_avg_pool3d_backward_rejects_batched_grad_for_unbatched_input():
    inp = torch.randn(2, 7, 9, 11, device=flag_gems.device)
    grad = torch.randn(1, 2, 3, 4, 5, device=flag_gems.device)

    if flag_gems.vendor_name == "kunlunxin":
        # This wrapper diagnoses the mismatch after adding a batch dimension.
        message = r"grad_output has shape .+, expected "
    else:
        message = r"expects a 4D grad_output .+ got 5D"
    with pytest.raises(ValueError, match=message):
        flag_gems.avg_pool3d_backward(grad, inp, 2, 2, 0, False, True, None)


@pytest.mark.avg_pool3d
@pytest.mark.avg_pool3d_backward
@pytest.mark.skipif(
    flag_gems.vendor_name not in _VENDOR_UNBATCHED_POOLING,
    reason="Regression for vendor overrides of unbatched avg_pool3d",
)
def test_avg_pool3d_unbatched_registered_autograd(monkeypatch):
    inp = torch.randn(2, 7, 9, 11, device=flag_gems.device, requires_grad=True)
    ref_inp = inp.detach().cpu().requires_grad_()
    ref_out = torch.ops.aten.avg_pool3d(ref_inp, 2, 2)
    grad = torch.linspace(-1, 2, ref_out.numel(), dtype=ref_out.dtype).reshape(
        ref_out.shape
    )
    ref_grad = torch.autograd.grad(ref_out, ref_inp, grad)[0]
    device_grad = grad.to(inp.device)
    ops = ["avg_pool3d", "avg_pool3d_backward"]
    called = []

    def observe(op):
        implementation = getattr(flag_gems, op)

        @functools.wraps(implementation)
        def wrapper(*args, **kwargs):
            called.append(op)
            return implementation(*args, **kwargs)

        monkeypatch.setattr(flag_gems, op, wrapper)

    for op in ops:
        observe(op)

    # Keep the native CPU reference outside this scoped ATen registration.
    library = torch.library.Library("aten", "IMPL")
    previous = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(
            lib=library, include=ops, registrar=flag_gems.GeneralOpRegistrar
        )
        assert set(ops).issubset(flag_gems.all_registered_keys())
        out = torch.ops.aten.avg_pool3d(inp, 2, 2)
        inp_grad = torch.autograd.grad(out, inp, device_grad)[0]
    finally:
        library._destroy()
        flag_gems.current_work_registrar = previous

    assert called == ops
    assert out.shape == ref_out.shape
    assert inp_grad.shape == inp.shape
    gems_assert_close(out, ref_out, ref_out.dtype)
    gems_assert_close(inp_grad, ref_grad, ref_grad.dtype)


@pytest.mark.avg_pool3d_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend override")
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_avg_pool3d_backward_ascend_strided_grad(dtype):
    # Asymmetric pools with ceil mode exercise both window truncation and
    # independent physical strides on the input and output gradients.
    inp = torch.randn((2, 5, 7, 9, 3), dtype=dtype, device=flag_gems.device).permute(
        0, 4, 1, 2, 3
    )
    params = ((2, 3, 4), (3, 2, 3), (0, 1, 1), True, False, None)
    ref_inp = to_reference(inp, True)
    ref_out = torch.ops.aten.avg_pool3d.default(ref_inp, *params)
    *prefix, width = ref_out.shape
    grad = torch.randn((*prefix, 2 * width), dtype=dtype, device=flag_gems.device)[
        ..., 1::2
    ]
    expected = torch.ops.aten.avg_pool3d_backward.default(
        to_reference(grad, True), ref_inp, *params
    )
    actual = flag_gems.avg_pool3d_backward(grad, inp, *params)
    gems_assert_close(actual, expected, dtype, reduce_dim=24**2)


@pytest.mark.avg_pool3d_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend override")
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("stride", [None, []])
@pytest.mark.parametrize(
    "padding, ceil_mode", [((0, 0, 0), False), ((0, 1, 1), False), ((0, 1, 1), True)]
)
@pytest.mark.parametrize(
    "shape,kernel",
    [
        ((2, 5, 7, 19, 137), (2, 3, 4)),
        ((4, 128, 17, 33, 65), (3, 3, 3)),  # Odd plane boundaries after 2**24.
    ],
)
def test_avg_pool3d_backward_default_stride(
    dtype, stride, padding, ceil_mode, shape, kernel
):
    """Empty and omitted strides use the kernel size, including partial tiles."""
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    args = (kernel, [], padding, ceil_mode, False, None)
    ref_inp = to_reference(inp, True)
    pooled = torch.ops.aten.avg_pool3d.default(ref_inp, *args)
    grad = torch.randn(pooled.shape, dtype=dtype, device=inp.device)
    inp_before = to_reference(inp).clone()
    grad_before = to_reference(grad).clone()
    expected = torch.ops.aten.avg_pool3d_backward.default(
        to_reference(grad, True), ref_inp, *args
    )
    result = flag_gems.avg_pool3d_backward(grad, inp, kernel, stride, *args[2:])
    assert result.shape == inp.shape and result.stride() == inp.stride()
    assert result.data_ptr() not in (inp.data_ptr(), grad.data_ptr())
    gems_assert_close(result, expected, dtype, reduce_dim=24**2)
    gems_assert_equal(inp, inp_before)
    gems_assert_equal(grad, grad_before)


@pytest.mark.avg_pool3d_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend override")
def test_avg_pool3d_backward_aliased_operands(caplog):
    """The identity window must return independent storage even for aliased inputs."""
    from .accuracy_utils import gems_log_logger, gems_log_prefix

    inp = torch.randn((3, 5, 7, 9), device=flag_gems.device)
    before = to_reference(inp).clone()
    op = flag_gems.avg_pool3d_backward
    with caplog.at_level("DEBUG", logger=gems_log_logger(op)):
        result = op(inp, inp, 1, [], 0, False, True, None)
    assert f"{gems_log_prefix(op)} AVG_POOL3D_BACKWARD" in caplog.text
    assert result.data_ptr() != inp.data_ptr()
    gems_assert_equal(inp, before)
    gems_assert_equal(result, before)
