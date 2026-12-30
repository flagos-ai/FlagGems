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

PADDED_POOL_CONFIG = ((4, 3, 32, 32), 3, 2, 1, 1, False)
MAXPOOL2D_CONFIGS = [
    PADDED_POOL_CONFIG,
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


def _uses_ascend_dilated_max_pool(dilation):
    return flag_gems.vendor_name == "ascend" and (
        (isinstance(dilation, (tuple, list)) and any(d != 1 for d in dilation))
        or dilation != 1
    )


# Make sure every thread has same seed.
random.seed(time.time() // 100)


@pytest.mark.max_pool2d
@pytest.mark.max_pool2d_with_indices
@pytest.mark.parametrize(
    "shape, kernel_size, stride, padding, dilation, ceil_mode", MAXPOOL2D_CONFIGS
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_max_pool2d_with_indices(
    shape, kernel_size, stride, padding, dilation, ceil_mode, dtype
):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    ref_inp = utils.to_reference(inp, True)
    if _uses_ascend_dilated_max_pool(dilation):
        ref_inp = ref_inp.cpu()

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


@pytest.mark.max_pool2d_backward
@pytest.mark.parametrize(
    "shape, kernel_size, stride, padding, dilation, ceil_mode", MAXPOOL2D_CONFIGS
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_max_pool2d_backward(
    shape, kernel_size, stride, padding, dilation, ceil_mode, dtype
):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    ref_inp = utils.to_reference(inp, upcast=True)
    if _uses_ascend_dilated_max_pool(dilation):
        ref_inp = ref_inp.cpu()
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
    ref_grad = utils.to_reference(out_grad, upcast=True)
    if _uses_ascend_dilated_max_pool(dilation):
        ref_grad = ref_grad.cpu()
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
    ref_inp = utils.to_reference(inp, upcast=True)
    if _uses_ascend_dilated_max_pool(dilation):
        ref_inp = ref_inp.cpu()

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
    ref_grad = utils.to_reference(out_grad, upcast=True)
    if _uses_ascend_dilated_max_pool(dilation):
        ref_grad = ref_grad.cpu()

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


def _pool_index_reference(inp):
    # Use CPU ATen for flat indices because native Ascend pooling packs them.
    if flag_gems.vendor_name == "ascend":
        return inp.cpu()
    return utils.to_reference(inp, upcast=False)


@pytest.mark.max_pool2d_with_indices
@pytest.mark.parametrize(
    "values",
    [
        [float("-inf"), float("-inf"), float("-inf"), float("-inf")],
        [float("nan"), 1.0, 2.0, 3.0],
        [1.0, float("nan"), 2.0, 3.0],
        [float("nan"), 1.0, float("nan"), 3.0],
        [float("nan"), float("nan"), float("nan"), float("nan")],
        [2.0, 2.0, 1.0, 2.0],
    ],
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_max_pool2d_min_val_and_nan_indices(values, dtype):
    inp = torch.tensor(values, dtype=dtype, device=flag_gems.device).view(1, 1, 2, 2)
    ref_inp = _pool_index_reference(inp)

    ref_out, ref_indices = torch.ops.aten.max_pool2d_with_indices(
        ref_inp, [2, 2], [2, 2], [0, 0], [1, 1], False
    )
    res_out, res_indices = flag_gems.max_pool2d_with_indices(
        inp, [2, 2], [2, 2], [0, 0], [1, 1], False
    )

    utils.gems_assert_equal(res_out, ref_out, equal_nan=True)
    utils.gems_assert_equal(res_indices, ref_indices)

    grad_out = torch.ones_like(res_out)
    ref_grad = torch.ops.aten.max_pool2d_with_indices_backward(
        torch.ones_like(ref_out),
        ref_inp,
        [2, 2],
        [2, 2],
        [0, 0],
        [1, 1],
        False,
        ref_indices,
    )
    res_grad = flag_gems.max_pool2d_with_indices_backward(
        grad_out, inp, [2, 2], [2, 2], [0, 0], [1, 1], False, res_indices
    )
    utils.gems_assert_equal(res_grad, ref_grad)


@pytest.mark.max_pool2d_with_indices
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_max_pool2d_padded_all_neg_inf(dtype):
    # Reuse the forward test's specialization on Ascend to avoid another
    # autotune. The top-left window still starts in padding, before index 0.
    if flag_gems.vendor_name == "ascend":
        shape, *params = PADDED_POOL_CONFIG
    else:
        shape, *params = (1, 1, 1, 1), 3, 1, 1, 1, False

    # Compute flat ATen indices before any device work for this case.
    ref_inp = torch.full(shape, float("-inf"), dtype=dtype, device="cpu")
    ref_out, ref_indices = torch.nn.functional.max_pool2d_with_indices(ref_inp, *params)

    inp = ref_inp.to(flag_gems.device)
    res_out, res_indices = flag_gems.max_pool2d_with_indices(inp, *params)

    utils.gems_assert_equal(res_out, ref_out, equal_nan=True)
    utils.gems_assert_equal(res_indices, ref_indices)
