# Copyright 2026, The FlagOS Contributors.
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


@pytest.mark.narrow_copy
@pytest.mark.narrow_copy_backward
@pytest.mark.parametrize(
    "shape,dim,start,length",
    [
        ((1024, 1024), 1, 256, 512),
        ((4096, 4096), 1, 1024, 2048),
        ((64, 128, 512), 2, 128, 256),
        ((64, 128, 512), 1, 10, 100),
        ((300, 300), 1, 17, 64),
    ],
)
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="KLX-only tiled-copy backward path",
)
def test_large_backward(shape, dim, start, length):
    # Shapes big enough to take the KLX output-tile / 2D DMA backward paths;
    # the CPU reference is built independently.
    dtype = torch.float32
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    grad_shape = list(shape)
    grad_shape[dim] = length
    grad = torch.randn(grad_shape, dtype=dtype, device=flag_gems.device)
    out = flag_gems.narrow_copy(x, dim, start, length)
    assert out.requires_grad and out.grad_fn is not None
    actual = torch.autograd.grad(out, x, grad)[0]
    ref_x = utils.to_reference(x).detach().requires_grad_(True)
    ref_y = ref_x.narrow(dim, start, length).clone()
    expected = torch.autograd.grad(ref_y, ref_x, utils.to_reference(grad))[0]
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    utils.gems_assert_equal(actual, expected)


def _cpu_same_layout(t):
    size = (
        1
        + t.storage_offset()
        + sum(max(n - 1, 0) * s for (n, s) in zip(t.shape, t.stride()))
    )
    storage = torch.empty(size, dtype=t.dtype)
    view = storage.as_strided(t.shape, t.stride(), t.storage_offset())
    view.copy_(t.detach().cpu().contiguous())
    return view


@pytest.mark.narrow_copy
@pytest.mark.narrow_copy_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("layout", ["strided_grad", "strided_input", "expanded_grad"])
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="KLX-only large-shape layout coverage",
)
def test_large_backward_layouts(dtype, layout):
    # Directly exercise non-contiguous/zero-stride upstream gradients and a
    # strided input on the large backward paths, plus the autograd connection.
    shape, dim, start, length = (1024, 1024), 1, 256, 512
    grad_shape = list(shape)
    grad_shape[dim] = length
    if layout == "strided_input":
        storage = torch.randn((*shape, 2), dtype=dtype, device=flag_gems.device)
        x = storage[..., 1].detach().requires_grad_(True)
        assert not x.is_contiguous()
        grad = torch.randn(grad_shape, dtype=dtype, device=flag_gems.device)
        ref_x = _cpu_same_layout(x).requires_grad_(True)
        ref_grad = utils.to_reference(grad).cpu()
    elif layout == "strided_grad":
        x = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
        grad = torch.randn((*grad_shape, 2), dtype=dtype, device=flag_gems.device)[
            ..., 1
        ]
        assert not grad.is_contiguous()
        ref_x = utils.to_reference(x).detach().cpu().requires_grad_(True)
        ref_grad = _cpu_same_layout(grad)
    else:
        x = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
        scalar = torch.randn((), dtype=dtype, device=flag_gems.device)
        grad = scalar.expand(grad_shape)
        assert grad.stride(dim) == 0
        ref_x = utils.to_reference(x).detach().requires_grad_(True)
        ref_grad = utils.to_reference(scalar).expand(grad_shape)

    out = flag_gems.narrow_copy(x, dim, start, length)
    assert out.requires_grad and out.grad_fn is not None
    actual = torch.autograd.grad(out, x, grad)[0]
    ref_y = ref_x.narrow(dim, start, length).clone()
    expected = torch.autograd.grad(ref_y, ref_x, ref_grad)[0]
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    utils.gems_assert_equal(actual, expected)


@pytest.mark.narrow_copy
@pytest.mark.narrow_copy_backward
@pytest.mark.parametrize("order", [("aligned", "unaligned"), ("unaligned", "aligned")])
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="KLX-only scatter cache alignment coverage",
)
def test_backward_scatter_cache_alignment(order):
    # Aligned and 4-byte-offset gradients have identical shape/stride
    # metadata; both call orders must stay exact and independent of cache hits.
    dtype = torch.float32
    shape, dim, start, length = (5, 7), 1, 1, 3
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    aligned = torch.randn((5, 3), dtype=dtype, device=flag_gems.device)
    storage = torch.randn(16, dtype=dtype, device=flag_gems.device)
    unaligned = storage[1:].view(5, 3)
    assert aligned.data_ptr() % 16 == 0
    assert unaligned.data_ptr() % 16 == 4
    grads = {"aligned": aligned, "unaligned": unaligned}
    ref_x = utils.to_reference(x).detach().requires_grad_(True)
    for name in order:
        grad = grads[name]
        out = flag_gems.narrow_copy(x, dim, start, length)
        assert out.requires_grad and out.grad_fn is not None
        actual = torch.autograd.grad(out, x, grad)[0]
        ref_y = ref_x.narrow(dim, start, length).clone()
        expected = torch.autograd.grad(ref_y, ref_x, utils.to_reference(grad))[0]
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        utils.gems_assert_equal(actual, expected)
