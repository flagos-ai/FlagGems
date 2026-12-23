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

import random
import time

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES

MAXPOOL2D_CONFIGS = [
    # Classic case: 3x3 kernel, stride 2, padding 1
    ((4, 3, 32, 32), 3, 2, 1, 1, False),
    # Non-square kernel and stride
    ((8, 16, 28, 28), (3, 5), (1, 2), 1, 1, False),
    # Test ceil_mode
    ((2, 4, 15, 15), 3, 2, 1, 1, True),
    # Test dilation
    ((1, 1, 7, 7), 2, 1, 0, 2, False),
    # Larger case from ResNet
    ((1, 64, 56, 56), 3, 2, 1, 1, False),
    # No padding
    ((2, 8, 16, 16), 2, 2, 0, 1, False),
    # Non-square padding
    ((2, 8, 16, 20), 2, 2, (1, 0), 1, False),
]

# Make sure every thread has same seed.
random.seed(time.time() // 100)


def _ascend_reference_needs_cpu(dilation):
    """Return whether the native Ascend reference rejects ``dilation``.

    aclnnMaxPool2dWithMask only supports dilation=1 (EZ1001/161002), so the
    reference is computed on CPU for other dilations while the FlagGems
    candidate keeps running on the active device.
    """
    if flag_gems.vendor_name != "ascend":
        return False
    dilation_h, dilation_w = (
        (dilation, dilation) if isinstance(dilation, int) else dilation
    )
    return dilation_h != 1 or dilation_w != 1


def _reference_input(inp, upcast, dilation):
    ref_inp = utils.to_reference(inp, upcast)
    if _ascend_reference_needs_cpu(dilation):
        ref_inp = ref_inp.cpu()
    return ref_inp


@pytest.mark.max_pool2d_with_indices
@pytest.mark.parametrize(
    "shape, kernel_size, stride, padding, dilation, ceil_mode", MAXPOOL2D_CONFIGS
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_max_pool2d_with_indices(
    shape, kernel_size, stride, padding, dilation, ceil_mode, dtype
):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    ref_inp = _reference_input(inp, upcast=True, dilation=dilation)

    ref_out, _ = torch.nn.functional.max_pool2d_with_indices(
        ref_inp,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        ceil_mode=ceil_mode,
    )

    res_out, _ = flag_gems.max_pool2d_with_indices(
        inp,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        ceil_mode=ceil_mode,
    )

    utils.gems_assert_close(res_out, ref_out, dtype)


MINIMUM_POOL_CONFIGS = [
    ((1, 1, 2, 2), 2, 2, 0, 1, False),
    ((1, 2, 4, 4), 3, 2, 1, 1, False),
    ((2, 1, 5, 7), 2, 2, 0, 1, True),
    ((1, 1, 5, 5), 2, 1, 0, 2, False),
    ((1, 2, 4, 7), (2, 3), (1, 2), (1, 1), 1, False),
]
MINIMUM_POOL_DTYPES = list(utils.FLOAT_DTYPES)
if flag_gems.runtime.device.support_fp64:
    MINIMUM_POOL_DTYPES.append(torch.float64)


def _assert_exact_pool_output(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.layout == expected.layout
    matches = actual.cpu() == expected
    utils.gems_assert_close(matches, torch.ones_like(matches), torch.bool, atol=0)


@pytest.mark.max_pool2d_with_indices
@pytest.mark.skipif(
    flag_gems.max_pool2d_with_indices.__module__
    != "flag_gems.ops.max_pool2d_with_indices",
    reason="Regression targets the generic kernel and canonical flat indices",
)
@pytest.mark.parametrize(
    "shape,kernel_size,stride,padding,dilation,ceil_mode", MINIMUM_POOL_CONFIGS
)
@pytest.mark.parametrize("dtype", MINIMUM_POOL_DTYPES)
@pytest.mark.parametrize("values", ["negative_inf", "finite_tie", "ramp", "mixed"])
def test_max_pool2d_minimum_indices(
    shape, kernel_size, stride, padding, dilation, ceil_mode, dtype, values, caplog
):
    inp_cpu = torch.full(shape, float("-inf"), dtype=dtype)
    if values == "finite_tie":
        inp_cpu.fill_(-3.0)
    elif values == "ramp":
        inp_cpu = (
            torch.arange(inp_cpu.numel(), dtype=torch.float64).reshape(shape).to(dtype)
        )
    elif values == "mixed":
        inp_cpu[..., ::2, ::2] = 3.0
    inp = inp_cpu.to(flag_gems.device)
    kwargs = dict(
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        ceil_mode=ceil_mode,
    )
    expected, expected_indices = torch.nn.functional.max_pool2d_with_indices(
        inp_cpu, **kwargs
    )
    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.max_pool2d_with_indices)
    ):
        result, indices = flag_gems.max_pool2d_with_indices(inp, **kwargs)
    assert (
        f"{utils.gems_log_prefix(flag_gems.max_pool2d_with_indices)} MAX_POOL2D_WITH_INDICES"
        in caplog.text
    )
    _assert_exact_pool_output(result, expected)
    _assert_exact_pool_output(indices, expected_indices)
    assert result.dtype == dtype and result.device == inp.device
    assert indices.dtype == torch.int64 and indices.device == inp.device
    assert bool((indices >= 0).all())
    assert bool((indices < shape[-2] * shape[-1]).all())


@pytest.mark.max_pool2d_with_indices
@pytest.mark.max_pool2d_with_indices_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia",
    reason="Native CUDA unpool integration for the generic pooling kernel",
)
@pytest.mark.parametrize("shape", [(1, 1, 2, 2), (1, 2, 4, 4)])
def test_max_pool2d_minimum_indices_consumers(shape):
    inp_cpu = torch.full(shape, float("-inf"))
    inp = inp_cpu.to(flag_gems.device)
    expected, expected_indices = torch.nn.functional.max_pool2d_with_indices(
        inp_cpu, 2, 2
    )
    result, indices = flag_gems.max_pool2d_with_indices(inp, 2, 2)
    # Validate before calling native CUDA unpool, which asserts on invalid indices.
    _assert_exact_pool_output(indices, expected_indices)
    actual_unpool = torch.nn.functional.max_unpool2d(
        result, indices, 2, 2, output_size=shape
    )
    expected_unpool = torch.nn.functional.max_unpool2d(
        expected, expected_indices, 2, 2, output_size=shape
    )
    _assert_exact_pool_output(actual_unpool, expected_unpool)
    grad = torch.ones_like(result)
    expected_grad = torch.ops.aten.max_pool2d_with_indices_backward(
        grad.cpu(), inp_cpu, (2, 2), (2, 2), (0, 0), (1, 1), False, expected_indices
    )
    actual_grad = flag_gems.max_pool2d_with_indices_backward(
        grad, inp, (2, 2), (2, 2), (0, 0), (1, 1), False, indices
    )
    _assert_exact_pool_output(actual_grad, expected_grad)


@pytest.mark.max_pool2d_backward
@pytest.mark.parametrize(
    "shape, kernel_size, stride, padding, dilation, ceil_mode", MAXPOOL2D_CONFIGS
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_max_pool2d_backward(
    shape, kernel_size, stride, padding, dilation, ceil_mode, dtype
):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    ref_inp = _reference_input(inp, upcast=True, dilation=dilation)
    ref_out, _ = torch.nn.functional.max_pool2d_with_indices(
        ref_inp,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        ceil_mode=ceil_mode,
    )
    res_out, res_indices = flag_gems.max_pool2d_with_indices(
        inp,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        ceil_mode=ceil_mode,
    )

    out_grad = torch.randn_like(res_out, device=flag_gems.device)
    ref_grad = utils.to_reference(out_grad, upcast=True).to(ref_inp.device)
    (ref_in_grad,) = torch.autograd.grad(ref_out, ref_inp, ref_grad)
    res_in_grad = flag_gems.max_pool2d_backward(
        out_grad,
        inp,
        res_indices,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        ceil_mode=ceil_mode,
    )

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.max_pool2d_with_indices_backward
@pytest.mark.parametrize(
    "shape, kernel_size, stride, padding, dilation, ceil_mode", MAXPOOL2D_CONFIGS
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_max_pool2d_with_indices_backward(
    shape, kernel_size, stride, padding, dilation, ceil_mode, dtype
):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = _reference_input(inp, upcast=True, dilation=dilation)

    # Run forward to get indices
    ref_out, ref_indices = torch.ops.aten.max_pool2d_with_indices(
        ref_inp,
        kernel_size,
        stride,
        padding,
        dilation,
        ceil_mode,
    )
    if flag_gems.vendor_name == "ascend":
        # The backward candidate needs canonical flat indices, while the
        # native NPU forward produces packed indices for its own kernel.
        fixture_out, fixture_indices = torch.ops.aten.max_pool2d_with_indices(
            inp.detach().to(device="cpu", dtype=torch.float32),
            kernel_size,
            stride,
            padding,
            dilation,
            ceil_mode,
        )
        res_out = fixture_out.to(device=inp.device, dtype=inp.dtype)
        res_indices = fixture_indices.to(device=inp.device)
    else:
        res_out, res_indices = torch.ops.aten.max_pool2d_with_indices(
            inp,
            kernel_size,
            stride,
            padding,
            dilation,
            ceil_mode,
        )

    # Create gradient
    out_grad = torch.randn_like(res_out, device=flag_gems.device)
    ref_grad = utils.to_reference(out_grad, upcast=True).to(ref_inp.device)

    # Reference backward (without flag_gems)
    ref_in_grad = torch.ops.aten.max_pool2d_with_indices_backward(
        ref_grad,
        ref_inp,
        kernel_size,
        stride,
        padding,
        dilation,
        ceil_mode,
        ref_indices,
    )

    # FlagGems backward
    res_in_grad = flag_gems.max_pool2d_with_indices_backward(
        out_grad,
        inp,
        kernel_size,
        stride,
        padding,
        dilation,
        ceil_mode,
        res_indices,
    )

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)
