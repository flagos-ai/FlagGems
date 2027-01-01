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

# 3D volumes of varying sizes for testing reflection padding backward
REFLECTION_PAD3D_SHAPES = [
    (1, 1, 4, 4, 4),
    (2, 3, 8, 8, 8),
    (1, 1, 16, 16, 16),
    (2, 4, 8, 16, 32),
]

# The padding is in ATen order (pad_left, pad_right, top, bottom, front, back) and
# must be strictly less than the corresponding input dimension.
REFLECTION_PAD3D_PADDINGS = [
    (1, 1, 1, 1, 1, 1),
    (2, 2, 2, 2, 2, 2),
    (1, 2, 1, 2, 1, 2),
    (0, 0, 0, 0, 0, 0),
]


def _padded_shape(shape, padding):
    # (N, C, D, H, W) with the padding in ATen order.
    return (
        shape[0],
        shape[1],
        shape[2] + padding[4] + padding[5],
        shape[3] + padding[2] + padding[3],
        shape[4] + padding[0] + padding[1],
    )


def _reference_input(tensor):
    # Sunrise's native PyTorch has no aten::reflection_pad3d_backward on ptpu.
    if flag_gems.vendor_name == "sunrise":
        tensor = tensor.cpu()
    return utils.to_reference(tensor)


@pytest.mark.reflection_pad3d_backward
@pytest.mark.parametrize("shape", REFLECTION_PAD3D_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("padding", REFLECTION_PAD3D_PADDINGS)
def test_reflection_pad3d_backward(shape, dtype, padding):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    # The padded shape in ATen order:
    # (N, C, D + pad_front + pad_back, H + pad_top + pad_bottom, W + pad_left + pad_right)
    padded_shape = _padded_shape(shape, padding)

    # A gradient of ones: every reflected position adds one to its input element.
    grad_output = torch.ones(padded_shape, dtype=dtype, device=flag_gems.device)

    # Reference backward
    ref_x = _reference_input(x)
    ref_grad = _reference_input(grad_output)
    ref_out = torch.ops.aten.reflection_pad3d_backward(ref_grad, ref_x, padding)

    # Gems backward on GPU
    res_out = flag_gems.reflection_pad3d_backward(grad_output, x, padding)

    utils.gems_assert_close(res_out, ref_out, dtype)


# A padding whose axes differ: read in another order it moves the gradient to
# the wrong planes or rejects the call on the gradient shape.
REFLECTION_PAD3D_AXES_DIFFER = [(1, 2, 0, 0, 2, 1), (0, 0, 1, 1, 2, 2)]


def _gradient(shape, dtype):
    # A gradient that varies per position: each reflected position must land on
    # its own input element. Small integers keep every sum exact in the half
    # types, where the kernel rounds each add.
    grad = torch.randint(-4, 5, shape)
    return grad.to(device=flag_gems.device, dtype=dtype)


@pytest.mark.reflection_pad3d_backward
@pytest.mark.parametrize("shape", [(1, 1, 4, 3, 5), (2, 3, 8, 8, 8)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("padding", REFLECTION_PAD3D_AXES_DIFFER)
def test_reflection_pad3d_backward_axes_differ(shape, dtype, padding):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    grad_output = _gradient(_padded_shape(shape, padding), dtype)

    ref_out = torch.ops.aten.reflection_pad3d_backward(
        _reference_input(grad_output), _reference_input(x), padding
    )
    res_out = flag_gems.reflection_pad3d_backward(grad_output, x, padding)

    utils.gems_assert_close(res_out, ref_out, dtype)
