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


@pytest.mark.unfold_backward
@pytest.mark.parametrize(
    "input_sizes, dim, size, step",
    [
        ((32, 64), 1, 16, 16),
        ((16, 33), 0, 5, 2),
        ((4, 8, 12), -1, 6, 4),
        ((7, 13), 1, 13, 3),
        ((6, 20), 1, 7, 4),
        ((2, 3, 17), -1, 9, 1),
        ((2, 17), 1, 4, 6),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
def test_unfold_backward(input_sizes, dim, size, step, dtype):
    d = dim % len(input_sizes)
    num_windows = (input_sizes[d] - size) // step + 1
    grad_shape = (
        list(input_sizes[:d]) + [num_windows] + list(input_sizes[d + 1 :]) + [size]
    )

    grad_in = torch.randn(grad_shape, dtype=dtype, device=flag_gems.device)

    ref_grad = utils.to_reference(grad_in, True)
    # Some device references reject negative axes. Keep the original dim
    # on the FlagGems call to exercise negative-axis handling.
    ref_out = torch.ops.aten.unfold_backward(ref_grad, input_sizes, d, size, step)

    res_out = flag_gems.unfold_backward(grad_in, input_sizes, dim, size, step)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=size)


@pytest.mark.unfold_backward
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX strided windows")
@pytest.mark.parametrize(
    "batch,width,dim", [(1, 16, 1), (2, 27, -1), (1, 91468, 1), (1, 390736, 1)]
)
@pytest.mark.parametrize("layout", ["dense", "transposed", "expanded"])
def test_metax_overlap_add(batch, width, dim, layout):
    frames = (width - 16) // 4 + 1
    device = flag_gems.device
    if layout == "expanded":
        grad = torch.randn(16, device=device).expand(batch, frames, 16)
    elif layout == "transposed":
        grad = torch.randn(batch, 16, frames + 1, device=device)[:, :, 1:].transpose(
            1, 2
        )
    else:
        grad = torch.randn(batch, frames, 16, device=device)
    sizes = (batch, width)
    expected = torch.ops.aten.unfold_backward.default(
        utils.to_reference(grad), sizes, dim % len(sizes), 16, 4
    )
    actual = flag_gems.unfold_backward(grad, sizes, dim, 16, 4)
    assert actual.is_contiguous() and actual.dtype == torch.float32
    utils.gems_assert_close(
        actual, expected, torch.float32, reduce_dim=16, atol=1e-6, rtol=1e-6
    )


@pytest.mark.unfold_backward
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX strided windows")
def test_metax_overlap_add_other_window():
    grad = torch.randn(2, 5, 5, device=flag_gems.device).transpose(1, 2)
    size = 5
    args = ((2, 13), 1, size, 2)
    expected = torch.ops.aten.unfold_backward.default(utils.to_reference(grad), *args)
    actual = flag_gems.unfold_backward(grad, *args)
    utils.gems_assert_close(
        actual, expected, torch.float32, reduce_dim=size, atol=1e-6, rtol=1e-6
    )


@pytest.mark.unfold_backward
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX strided windows")
@pytest.mark.parametrize("layout", ["dense", "transposed", "expanded"])
def test_metax_overlap_add_neg_view(layout):
    data = torch.randn(2, 16, 5)
    grad = data.to(flag_gems.device)
    if layout == "expanded":
        grad = grad[0, :, 0].expand(2, 5, 16)
    else:
        grad = grad.transpose(1, 2)
        if layout == "dense":
            grad = grad.contiguous()
    expected = torch.ops.aten.unfold_backward.default(
        utils.to_reference(-grad), (2, 32), 1, 16, 4
    )
    view = grad._neg_view()
    assert view.is_neg()
    output = flag_gems.unfold_backward(view, (2, 32), 1, 16, 4)
    utils.gems_assert_close(
        output, expected, torch.float32, reduce_dim=16, atol=1e-6, rtol=1e-6
    )
