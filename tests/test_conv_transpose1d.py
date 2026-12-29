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

import logging

import pytest
import torch

import flag_gems

from .accuracy_utils import (
    gems_assert_close,
    gems_log_logger,
    gems_log_prefix,
    to_reference,
)
from .conftest import QUICK_MODE

# conv_transpose1d test shapes: (input_shape, weight_shape)
# input: (N, in_channels, L_in)
# weight: (in_channels, out_channels/groups, kernel_width)
if QUICK_MODE:
    SHAPE_CONV_TRANSPOSE1D = [
        ((2, 4, 8), (4, 8, 3)),
    ]
    FLOAT_DTYPES = [torch.float32]
    STRIDES = [1]
    PADDINGS = [1]
else:
    SHAPE_CONV_TRANSPOSE1D = [
        ((2, 4, 8), (4, 8, 3)),
        ((4, 8, 16), (8, 16, 3)),
        ((2, 16, 32), (16, 32, 5)),
    ]
    FLOAT_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
    STRIDES = [1, 2]
    PADDINGS = [0, 1]


@pytest.fixture(autouse=True)
def _full_precision_musa_convolution():
    if flag_gems.vendor_name == "mthreads":
        from torch_musa.core import mudnn

        # Compare with the CPU reference at the original FP32 accuracy.
        with mudnn.flags(allow_tf32=False):
            yield
    else:
        yield


@pytest.mark.conv_transpose1d
@pytest.mark.parametrize("shape, kernel", SHAPE_CONV_TRANSPOSE1D)
@pytest.mark.parametrize("stride", STRIDES)
@pytest.mark.parametrize("padding", PADDINGS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_conv_transpose1d(shape, kernel, stride, padding, dtype, monkeypatch):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=False)
    ref_inp = to_reference(inp, True)
    weight = torch.randn(kernel, dtype=dtype, device=flag_gems.device)
    ref_weight = to_reference(weight, True)
    ref_out = torch.nn.functional.conv_transpose1d(
        ref_inp, ref_weight, bias=None, stride=stride, padding=padding, dilation=1
    )

    res_out = flag_gems.conv_transpose1d(
        inp, weight, bias=None, stride=stride, padding=padding, dilation=1
    )
    in_channels = kernel[0]
    out_channels = kernel[1]
    kernel_width = kernel[2]
    assert res_out.device == inp.device
    assert res_out.dtype == dtype
    assert res_out.shape == ref_out.shape
    gems_assert_close(
        res_out,
        ref_out,
        dtype,
        reduce_dim=kernel_width * max(in_channels, out_channels),
    )


@pytest.mark.conv_transpose1d
@pytest.mark.parametrize("shape, kernel", SHAPE_CONV_TRANSPOSE1D)
@pytest.mark.parametrize("stride", STRIDES)
@pytest.mark.parametrize("padding", PADDINGS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_conv_transpose1d_bias(shape, kernel, stride, padding, dtype, monkeypatch):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=False)
    ref_inp = to_reference(inp, True)
    weight = torch.randn(kernel, dtype=dtype, device=flag_gems.device)
    ref_weight = to_reference(weight, True)
    out_channels = kernel[1]
    kernel_width = kernel[2]
    bias = torch.randn(out_channels, dtype=dtype, device=flag_gems.device)
    ref_bias = to_reference(bias, True)

    ref_out = torch.nn.functional.conv_transpose1d(
        ref_inp, ref_weight, bias=ref_bias, stride=stride, padding=padding, dilation=1
    )

    res_out = flag_gems.conv_transpose1d(
        inp, weight, bias=bias, stride=stride, padding=padding, dilation=1
    )
    in_channels = kernel[0]
    out_channels = kernel[1]
    assert res_out.device == inp.device
    assert res_out.dtype == dtype
    assert res_out.shape == ref_out.shape
    gems_assert_close(
        res_out,
        ref_out,
        dtype,
        reduce_dim=kernel_width * max(in_channels, out_channels),
    )


@pytest.mark.conv_transpose1d
@pytest.mark.parametrize(
    "shape, kernel, groups",
    [
        ((2, 8, 16), (8, 4, 3), 2),
        ((4, 12, 32), (12, 4, 3), 3),
    ],
)
@pytest.mark.parametrize("stride", STRIDES)
@pytest.mark.parametrize("padding", PADDINGS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_conv_transpose1d_groups(
    shape, kernel, groups, stride, padding, dtype, monkeypatch
):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=False)
    ref_inp = to_reference(inp, True)
    weight = torch.randn(kernel, dtype=dtype, device=flag_gems.device)
    ref_weight = to_reference(weight, True)

    ref_out = torch.nn.functional.conv_transpose1d(
        ref_inp,
        ref_weight,
        bias=None,
        stride=stride,
        padding=padding,
        dilation=1,
        groups=groups,
    )

    res_out = flag_gems.conv_transpose1d(
        inp,
        weight,
        bias=None,
        stride=stride,
        padding=padding,
        dilation=1,
        groups=groups,
    )
    in_channels_per_group = kernel[0] // groups
    kernel_width = kernel[2]
    assert res_out.device == inp.device
    assert res_out.dtype == dtype
    assert res_out.shape == ref_out.shape
    gems_assert_close(
        res_out, ref_out, dtype, reduce_dim=kernel_width * in_channels_per_group
    )


@pytest.mark.conv_transpose1d
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="unbatched 2-D path is implemented by the Kunlunxin override",
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_conv_transpose1d_unbatched(dtype):
    in_channels, input_width = 4, 16
    out_channels_per_group, kernel_width = 6, 3
    stride, padding, dilation = 2, 1, 1
    inp = torch.randn((in_channels, input_width), dtype=dtype, device=flag_gems.device)
    weight = torch.randn(
        (in_channels, out_channels_per_group, kernel_width),
        dtype=dtype,
        device=flag_gems.device,
    )
    ref_out = torch.nn.functional.conv_transpose1d(
        to_reference(inp, True),
        to_reference(weight, True),
        bias=None,
        stride=stride,
        padding=padding,
        dilation=dilation,
    )
    res_out = flag_gems.conv_transpose1d(
        inp, weight, bias=None, stride=stride, padding=padding, dilation=dilation
    )
    assert res_out.dim() == 2
    assert res_out.dtype == dtype
    assert res_out.shape == ref_out.shape
    gems_assert_close(
        res_out,
        ref_out,
        dtype,
        reduce_dim=kernel_width * max(in_channels, out_channels_per_group),
    )


@pytest.mark.conv_transpose1d
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="TLE descriptor staging is implemented by the Kunlunxin override",
)
@pytest.mark.parametrize(
    "shape, kernel, groups",
    [
        # groups == 1 but c_k != icg: ROW_LINEAR=False plan
        ((2, 4, 64), (4, 8, 3), 1),
        # groups == 1 and c_k == icg: ROW_LINEAR=True plan
        ((2, 16, 64), (16, 8, 3), 1),
        # grouped: forces the ROW_LINEAR=False descriptor copy layout
        ((2, 16, 64), (16, 4, 3), 2),
    ],
)
@pytest.mark.parametrize("padding", PADDINGS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_conv_transpose1d_tle_staging(shape, kernel, groups, padding, dtype):
    # stride == 1 with input_width == 64 (power-of-two >= 64) selects the
    # _ct1d_pad_x_tle_kernel descriptor staging path on Kunlunxin.
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    weight = torch.randn(kernel, dtype=dtype, device=flag_gems.device)
    ref_out = torch.nn.functional.conv_transpose1d(
        to_reference(inp, True),
        to_reference(weight, True),
        bias=None,
        stride=1,
        padding=padding,
        dilation=1,
        groups=groups,
    )
    res_out = flag_gems.conv_transpose1d(
        inp,
        weight,
        bias=None,
        stride=1,
        padding=padding,
        dilation=1,
        groups=groups,
    )
    in_channels_per_group = kernel[0] // groups
    out_channels_per_group = kernel[1]
    kernel_width = kernel[2]
    assert res_out.device == inp.device
    assert res_out.dtype == dtype
    assert res_out.shape == ref_out.shape
    gems_assert_close(
        res_out,
        ref_out,
        dtype,
        reduce_dim=kernel_width * max(in_channels_per_group, out_channels_per_group),
    )


@pytest.mark.conv_transpose1d
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="staged-input cache is implemented by the Kunlunxin override",
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_conv_transpose1d_staging_cache_invalidates(dtype):
    # In-place mutation bumps the input version and must force a restage.
    inp = torch.randn((2, 4, 64), dtype=dtype, device=flag_gems.device)
    weight = torch.randn((4, 8, 3), dtype=dtype, device=flag_gems.device)
    flag_gems.conv_transpose1d(inp, weight, stride=1, padding=1)
    inp.add_(1.0)
    res_out = flag_gems.conv_transpose1d(inp, weight, stride=1, padding=1)
    ref_out = torch.nn.functional.conv_transpose1d(
        to_reference(inp, True),
        to_reference(weight, True),
        bias=None,
        stride=1,
        padding=1,
    )
    assert res_out.shape == ref_out.shape
    gems_assert_close(res_out, ref_out, dtype, reduce_dim=3 * 8)


@pytest.mark.conv_transpose1d
@pytest.mark.parametrize("shape, kernel", SHAPE_CONV_TRANSPOSE1D)
@pytest.mark.parametrize("dilation", [2, 3] if not QUICK_MODE else [2])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_conv_transpose1d_dilation(shape, kernel, dilation, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    weight = torch.randn(kernel, dtype=dtype, device=flag_gems.device)
    padding = 2
    ref_out = torch.nn.functional.conv_transpose1d(
        to_reference(inp, True),
        to_reference(weight, True),
        bias=None,
        stride=1,
        padding=padding,
        dilation=dilation,
    )
    res_out = flag_gems.conv_transpose1d(
        inp, weight, bias=None, stride=1, padding=padding, dilation=dilation
    )
    assert res_out.shape == ref_out.shape
    gems_assert_close(
        res_out,
        ref_out,
        dtype,
        reduce_dim=kernel[2] * max(kernel[0], kernel[1]),
    )


@pytest.mark.conv_transpose1d
@pytest.mark.parametrize("shape, kernel", SHAPE_CONV_TRANSPOSE1D)
@pytest.mark.parametrize(
    "stride, padding, output_padding",
    [(2, 1, 1), (2, 0, 1), (3, 2, 2)] if not QUICK_MODE else [(2, 1, 1)],
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_conv_transpose1d_output_padding(
    shape, kernel, stride, padding, output_padding, dtype
):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    weight = torch.randn(kernel, dtype=dtype, device=flag_gems.device)
    ref_out = torch.nn.functional.conv_transpose1d(
        to_reference(inp, True),
        to_reference(weight, True),
        bias=None,
        stride=stride,
        padding=padding,
        output_padding=output_padding,
        dilation=1,
    )
    res_out = flag_gems.conv_transpose1d(
        inp,
        weight,
        bias=None,
        stride=stride,
        padding=padding,
        output_padding=output_padding,
        dilation=1,
    )
    assert res_out.shape == ref_out.shape
    gems_assert_close(
        res_out,
        ref_out,
        dtype,
        reduce_dim=kernel[2] * max(kernel[0], kernel[1]),
    )


@pytest.mark.conv_transpose1d
@pytest.mark.parametrize(
    "noncontiguous",
    [
        "input",
        "weight",
        pytest.param(
            "bias",
            marks=pytest.mark.skipif(
                flag_gems.vendor_name != "kunlunxin",
                reason="generic conv_transpose1d does not handle non-contiguous bias",
            ),
        ),
        pytest.param(
            "all",
            marks=pytest.mark.skipif(
                flag_gems.vendor_name != "kunlunxin",
                reason="generic conv_transpose1d does not handle non-contiguous bias",
            ),
        ),
    ],
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_conv_transpose1d_noncontiguous(noncontiguous, dtype):
    in_channels, out_channels, kernel_width = 4, 8, 3
    stride, padding, dilation = 2, 1, 1
    inp = torch.randn((2, in_channels, 32), dtype=dtype, device=flag_gems.device)
    weight = torch.randn(
        (in_channels, out_channels, kernel_width),
        dtype=dtype,
        device=flag_gems.device,
    )
    bias = torch.randn((out_channels,), dtype=dtype, device=flag_gems.device)
    if noncontiguous in ("input", "all"):
        inp = torch.randn((2, in_channels, 64), dtype=dtype, device=flag_gems.device)[
            ..., ::2
        ]
    if noncontiguous in ("weight", "all"):
        weight = torch.randn(
            (in_channels, out_channels, kernel_width * 2),
            dtype=dtype,
            device=flag_gems.device,
        )[..., ::2]
    if noncontiguous in ("bias", "all"):
        bias = torch.randn((out_channels * 2,), dtype=dtype, device=flag_gems.device)[
            ::2
        ]
    if noncontiguous == "input":
        assert not inp.is_contiguous()
    elif noncontiguous == "weight":
        assert not weight.is_contiguous()
    elif noncontiguous == "bias":
        assert not bias.is_contiguous()
    else:
        assert not inp.is_contiguous()
        assert not weight.is_contiguous()
        assert not bias.is_contiguous()
    ref_out = torch.nn.functional.conv_transpose1d(
        to_reference(inp, True),
        to_reference(weight, True),
        bias=to_reference(bias, True),
        stride=stride,
        padding=padding,
        dilation=dilation,
    )
    res_out = flag_gems.conv_transpose1d(
        inp,
        weight,
        bias=bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
    )
    assert res_out.shape == ref_out.shape
    gems_assert_close(
        res_out,
        ref_out,
        dtype,
        reduce_dim=kernel_width * in_channels,
    )


_MISSING_REGISTRAR = object()


@pytest.mark.conv_transpose1d
def test_conv_transpose1d_aten_dispatch_and_log(monkeypatch, caplog):
    inp = torch.randn((2, 4, 16), dtype=torch.float32, device=flag_gems.device)
    weight = torch.randn((4, 6, 3), dtype=torch.float32, device=flag_gems.device)
    stride, padding = 2, 1
    ref_out = torch.nn.functional.conv_transpose1d(
        to_reference(inp, True),
        to_reference(weight, True),
        bias=None,
        stride=stride,
        padding=padding,
        dilation=1,
    )

    calls = []
    real = flag_gems.conv_transpose1d

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(flag_gems, "conv_transpose1d", spy)

    # With no FlagGems registration active, the aten op does not route here.
    torch.nn.functional.conv_transpose1d(
        inp, weight, bias=None, stride=stride, padding=padding, dilation=1
    )
    assert len(calls) == 0

    previous_registrar = getattr(
        flag_gems, "current_work_registrar", _MISSING_REGISTRAR
    )
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["conv_transpose1d"])
        with caplog.at_level(logging.DEBUG, logger=gems_log_logger(real)):
            res_out = torch.ops.aten.conv_transpose1d(
                inp, weight, None, [stride], [padding], [0], 1, [1]
            )
    finally:
        lib._destroy()
        if previous_registrar is _MISSING_REGISTRAR:
            if hasattr(flag_gems, "current_work_registrar"):
                delattr(flag_gems, "current_work_registrar")
        else:
            flag_gems.current_work_registrar = previous_registrar

    assert len(calls) == 1, "aten dispatch did not reach the Gems implementation"
    assert f"{gems_log_prefix(real)} CONV_TRANSPOSE1D" in caplog.text
    assert res_out.shape == ref_out.shape
    assert res_out.dtype == torch.float32
    gems_assert_close(res_out, ref_out, torch.float32, reduce_dim=3 * 6)


@pytest.mark.conv_transpose1d
@pytest.mark.parametrize(
    "input_shape, weight_shape, match",
    [
        pytest.param((1, 0, 4), (0, 2, 3), "in_channels", id="empty_in_channels"),
        pytest.param((1, 2, 4), (2, 3, 0), "kernel_width", id="zero_kernel_width"),
    ],
)
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="Kunlunxin override rejects empty in_channels and zero kernel_width",
)
def test_conv_transpose1d_invalid_channels_or_kernel(input_shape, weight_shape, match):
    inp = torch.randn(input_shape, dtype=torch.float32, device=flag_gems.device)
    weight = torch.randn(weight_shape, dtype=torch.float32, device=flag_gems.device)

    # Native ATen rejects both shapes; the wrapper must agree rather than
    # returning uninitialized memory or feeding a zero-width kernel.
    with pytest.raises(RuntimeError):
        torch.nn.functional.conv_transpose1d(
            torch.empty(input_shape, dtype=torch.float32),
            torch.empty(weight_shape, dtype=torch.float32),
        )
    with pytest.raises(RuntimeError, match=match):
        flag_gems.conv_transpose1d(inp, weight)
