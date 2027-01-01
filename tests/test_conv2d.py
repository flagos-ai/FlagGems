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

vendor_name = flag_gems.vendor_name

if QUICK_MODE:
    SHAPE_CONV2D = [
        ((1, 2, 5, 5), (1, 2, 3, 3), 1),
    ]
    FLOAT_DTYPES = [torch.float32]
    STRIDES = [1]
    PADDINGS = [1]
    DILATIONS = [1]
    BIASES = [True]
    STR_PADDINGS = ["same"]
else:
    SHAPE_CONV2D = [
        ((1, 2, 5, 5), (1, 2, 3, 3), 1),
        ((2, 3, 9, 9), (1, 3, 3, 3), 1),
        ((32, 8, 8, 8), (32, 8, 2, 2), 1),
    ]
    FLOAT_DTYPES = [torch.float16, torch.float32]
    # Issue #2345: fp64 inputs previously failed to compile because the kernel
    # accumulator was hardcoded to fp32. Keep fp64 in the dtype list so this
    # regression stays covered (only when the device supports fp64).
    FLOAT_DTYPES = FLOAT_DTYPES + ([torch.float64] if utils.fp64_is_supported else [])
    STRIDES = [1, 2]
    PADDINGS = [0, 1]
    DILATIONS = [1]  # original: [1, 2], dilation=2 commented out to reduce CI timeout
    BIASES = [True, False]
    STR_PADDINGS = ["valid", "same"]


@pytest.mark.conv2d
@pytest.mark.parametrize("shape, kernel,groups", SHAPE_CONV2D)
@pytest.mark.parametrize("stride", STRIDES)
@pytest.mark.parametrize("padding", PADDINGS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("dilation", DILATIONS)
@pytest.mark.parametrize("bias", BIASES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_conv2d(
    monkeypatch, shape, kernel, stride, padding, groups, dtype, dilation, bias
):
    # Issue 2801: The environment variable is not enforced in operator logic.
    if vendor_name == "hygon":
        monkeypatch.setenv("TRITON_HIP_USE_NEW_STREAM_PIPELINE", "0")

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    ref_inp = utils.to_reference(inp, True)
    torch.backends.cudnn.allow_tf32 = False
    weight = torch.randn(
        kernel, dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    if bias is True:
        bias = torch.randn(
            [weight.shape[0]], dtype=dtype, device=flag_gems.device, requires_grad=True
        )
        bias_ref = utils.to_reference(bias, True)
    else:
        bias = None
        bias_ref = None

    ref_weight = utils.to_reference(weight, True)
    ref_out = torch.nn.functional.conv2d(
        ref_inp,
        ref_weight,
        bias=bias_ref,
        groups=groups,
        stride=stride,
        padding=padding,
        dilation=dilation,
    ).to(dtype)

    res_out = flag_gems.conv2d(
        inp,
        weight,
        bias=bias,
        groups=groups,
        stride=stride,
        padding=padding,
        dilation=dilation,
    )

    utils.gems_assert_close(res_out, ref_out, dtype)

    out_grad = torch.randn_like(ref_out).to(flag_gems.device)

    ref_grad = utils.to_reference(out_grad, True)
    if bias is not None:
        ref_in_grad, ref_weight_grad, ref_bias_grad = torch.autograd.grad(
            ref_out, (ref_inp, ref_weight, bias_ref), ref_grad
        )
        res_in_grad, res_weight_grad, res_bias_grad = torch.autograd.grad(
            res_out, (inp, weight, bias), out_grad
        )
    else:
        ref_in_grad, ref_weight_grad = torch.autograd.grad(
            ref_out, (ref_inp, ref_weight), ref_grad
        )
        res_in_grad, res_weight_grad = torch.autograd.grad(
            res_out, (inp, weight), out_grad
        )

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype, reduce_dim=weight.shape[2])

    utils.gems_assert_close(
        res_weight_grad, ref_weight_grad, dtype, reduce_dim=weight.shape[0]
    )
    if bias is not None:
        utils.gems_assert_close(res_bias_grad, ref_bias_grad, dtype)


@pytest.mark.conv2d
@pytest.mark.parametrize(
    "shape,kernel",
    [
        # Small channel/batch dims: AABS may shrink a dot tile below K=16.
        ((1, 2, 5, 5), (1, 2, 3, 3)),
        # Large channels: MetaX backward-weight autotune tiles must fit 4 KiB.
        ((1, 128, 4, 4), (128, 128, 3, 3)),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_conv2d_small_tiles_regression(shape, kernel, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    weight = torch.randn(
        kernel, dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    ref_inp = utils.to_reference(inp, True)
    ref_weight = utils.to_reference(weight, True)
    ref_out = torch.nn.functional.conv2d(ref_inp, ref_weight).to(dtype)
    res_out = flag_gems.conv2d(inp, weight)
    utils.gems_assert_close(res_out, ref_out, dtype)

    out_grad = torch.randn_like(ref_out).to(flag_gems.device)
    ref_grad = utils.to_reference(out_grad, True)
    ref_in_grad, ref_weight_grad = torch.autograd.grad(
        ref_out, (ref_inp, ref_weight), ref_grad
    )
    res_in_grad, res_weight_grad = torch.autograd.grad(res_out, (inp, weight), out_grad)
    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)
    utils.gems_assert_close(
        res_weight_grad, ref_weight_grad, dtype, reduce_dim=kernel[0]
    )


@pytest.mark.conv2d_padding
@pytest.mark.skipif(vendor_name == "hygon", reason="Issue #2802: operator doesn't work")
@pytest.mark.parametrize("shape, kernel,groups", SHAPE_CONV2D)
@pytest.mark.parametrize("stride", [1])
@pytest.mark.parametrize("padding", STR_PADDINGS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("dilation", DILATIONS)
@pytest.mark.parametrize("bias", BIASES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_conv2d_padding(
    monkeypatch, shape, kernel, stride, padding, groups, dtype, dilation, bias
):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    ref_inp = utils.to_reference(inp, True)
    torch.backends.cudnn.allow_tf32 = False
    weight = torch.randn(
        kernel, dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    if bias is True:
        bias = torch.randn(
            [weight.shape[0]], dtype=dtype, device=flag_gems.device, requires_grad=True
        )
        bias_ref = utils.to_reference(bias, True)
    else:
        bias = None
        bias_ref = None

    ref_weight = utils.to_reference(weight, True)
    ref_out = torch.nn.functional.conv2d(
        ref_inp,
        ref_weight,
        bias=bias_ref,
        groups=groups,
        stride=stride,
        padding=padding,
        dilation=dilation,
    ).to(dtype)

    res_out = flag_gems.conv2d(
        inp,
        weight,
        bias=bias,
        groups=groups,
        stride=stride,
        padding=padding,
        dilation=dilation,
    )

    utils.gems_assert_close(res_out, ref_out, dtype)

    out_grad = torch.randn_like(ref_out).to(flag_gems.device)

    ref_grad = utils.to_reference(out_grad, True)
    if bias is not None:
        ref_in_grad, ref_weight_grad, ref_bias_grad = torch.autograd.grad(
            ref_out, (ref_inp, ref_weight, bias_ref), ref_grad
        )
        res_in_grad, res_weight_grad, res_bias_grad = torch.autograd.grad(
            res_out, (inp, weight, bias), out_grad
        )
    else:
        ref_in_grad, ref_weight_grad = torch.autograd.grad(
            ref_out, (ref_inp, ref_weight), ref_grad
        )
        res_in_grad, res_weight_grad = torch.autograd.grad(
            res_out, (inp, weight), out_grad
        )

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype, reduce_dim=weight.shape[2])

    utils.gems_assert_close(
        res_weight_grad, ref_weight_grad, dtype, reduce_dim=weight.shape[0]
    )
    if bias is not None:
        utils.gems_assert_close(res_bias_grad, ref_bias_grad, dtype)


@pytest.mark.conv2d
@pytest.mark.skipif(vendor_name != "hygon", reason="Hygon BF16 bias rounding")
@pytest.mark.parametrize(
    "groups, channels, size, out_channels, kernel_size",
    [(1, 2, 4, 1, 1), (2, 2, 4, 6, 1), (1, 32, 130, 16, 3), (1, 32, 130, 32, 3)],
    ids=["minimal", "grouped", "packed-cout16", "packed"],
)
def test_conv2d_bf16_bias_matches_separate_add(
    groups, channels, size, out_channels, kernel_size
):
    dtype = torch.bfloat16
    center = kernel_size // 2
    inp = torch.ones((2, groups * channels, size, size), dtype=dtype)
    inp[:, 1::channels] = 2**-9
    weight = torch.zeros(
        (out_channels, channels, kernel_size, kernel_size), dtype=dtype
    )
    weight[:, :2, center, center] = 1
    bias_storage = torch.zeros(2 * out_channels, dtype=dtype)
    bias_storage[::2] = -1
    inp, weight, bias_storage = (
        tensor.to(flag_gems.device) for tensor in (inp, weight, bias_storage)
    )
    bias = bias_storage[::2]

    fused = flag_gems.conv2d(inp, weight, bias, groups=groups).cpu()
    no_bias = flag_gems.conv2d(inp, weight, groups=groups).cpu()
    torch.testing.assert_close(fused, no_bias + bias.cpu()[None, :, None, None])
