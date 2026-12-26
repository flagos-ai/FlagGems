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

# Cover 3D input, small/large 4D inputs for representative im2col testing
IM2COL_SHAPES = [(3, 8, 8), (1, 3, 16, 16), (16, 64, 64), (32, 128, 128)]
IM2COL_CONFIGS = [
    ((3, 3), (1, 1), (1, 1), (1, 1)),
    ((3, 3), (1, 1), (0, 0), (2, 2)),
    ((5, 4), (2, 2), (2, 1), (1, 2)),
    ((1, 1), (1, 1), (0, 0), (1, 1)),
]


@pytest.mark.im2col_backward
@pytest.mark.parametrize("shape", IM2COL_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("kernel_size, dilation, padding, stride", IM2COL_CONFIGS)
def test_im2col_backward(shape, dtype, kernel_size, dilation, padding, stride):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    ref_x = utils.to_reference(x, True)

    res_out = flag_gems.im2col(x, kernel_size, dilation, padding, stride)
    ref_out = torch.ops.aten.im2col(ref_x, kernel_size, dilation, padding, stride)

    out_grad = torch.randn_like(res_out)
    ref_out_grad = utils.to_reference(out_grad, True)

    (res_dx,) = torch.autograd.grad(res_out, x, out_grad)
    (ref_dx,) = torch.autograd.grad(ref_out, ref_x, ref_out_grad)
    utils.gems_assert_close(res_dx, ref_dx, dtype)

    # The public backward primitive must match the autograd path.
    res_direct = flag_gems.im2col_backward(
        out_grad,
        (shape[-2], shape[-1]),
        kernel_size,
        dilation,
        padding,
        stride,
    )
    utils.gems_assert_close(res_direct, ref_dx, dtype)


@pytest.mark.im2col_backward
@pytest.mark.skipif(flag_gems.vendor_name != "spacemit", reason="SpacemiT kernel")
@pytest.mark.parametrize("shape,dilation", [((19, 27, 4, 5), 1), ((1, 3, 7, 1), 2)])
def test_im2col_backward_spacemit_boundaries(shape, dilation):
    # 513 batch/channel pairs exceed the grid limit. A single column needs
    # masked loads even when a row contains only one value.
    n, _, h, w = shape
    x = torch.ones(shape, device=flag_gems.device, requires_grad=True)
    args = (3, dilation, dilation, 1)
    y = flag_gems.im2col(x, *args)
    grad = torch.arange(y.numel(), dtype=x.dtype, device=x.device)
    grad = grad.view(n, h * w, -1).transpose(1, 2).requires_grad_()
    (dx,) = torch.autograd.grad(y, x, grad, create_graph=True)
    expected = torch.nn.functional.fold(grad, (h, w), *args)
    utils.gems_assert_equal(dx, expected)
    direct = flag_gems.ops.im2col_backward(grad, (h, w), *args)
    utils.gems_assert_equal(direct, expected)

    (dgrad,) = torch.autograd.grad(dx, grad, x.detach())
    utils.gems_assert_equal(dgrad, torch.nn.functional.unfold(x.detach(), *args))
