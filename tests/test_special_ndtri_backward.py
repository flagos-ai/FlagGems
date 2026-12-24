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

_DTYPES = [torch.float32] + ([torch.float64] if utils.fp64_is_supported else [])


def _check_backward(x, grad, *, dispatch=False):
    ref = utils.to_reference(x.detach(), True)
    ref.requires_grad_(True)
    expected = torch.autograd.grad(torch.special.ndtri(ref), ref, grad.to(ref))[0]

    x.requires_grad_(True)
    if dispatch:
        lib = torch.library.Library("aten", "IMPL")
        try:
            flag_gems.only_enable(lib=lib, include=["special_ndtri"])
            out = torch.special.ndtri(x)
        finally:
            lib._destroy()
    else:
        out = flag_gems.special_ndtri(x)
    assert type(out.grad_fn).__name__ == "_SpecialNdtriFunctionBackward"
    actual = torch.autograd.grad(out, x, grad)[0]
    utils.gems_assert_close(actual, expected, x.dtype, equal_nan=True)


@pytest.mark.special_ndtri_backward
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("shape", [*utils.POINTWISE_SHAPES, (3, 0)])
def test_special_ndtri_backward(shape, dtype):
    x = torch.empty(shape, device=flag_gems.device, dtype=dtype).uniform_(0.001, 0.999)
    _check_backward(x, torch.randn_like(x))


@pytest.mark.special_ndtri_backward
@pytest.mark.parametrize("dtype", _DTYPES)
def test_special_ndtri_backward_strides(dtype):
    x = (
        torch.empty((19, 13), device=flag_gems.device, dtype=dtype)
        .uniform_(0.001, 0.999)
        .t()
    )
    grad = torch.randn((13, 38), device=x.device, dtype=dtype)[:, ::2]
    _check_backward(x, grad)
    _check_backward(x.detach(), grad[:, :1].expand_as(x))


@pytest.mark.special_ndtri_backward
@pytest.mark.parametrize("dtype", _DTYPES)
def test_special_ndtri_backward_edges(dtype):
    x = torch.tensor(
        [
            0.0,
            1.0,
            0.5,
            0.1,
            0.9,
            1e-6,
            1.0 - 1e-6,
            -1.0,
            2.0,
            float("inf"),
            float("-inf"),
            float("nan"),
        ],
        dtype=dtype,
        device=flag_gems.device,
    )
    _check_backward(x, torch.ones_like(x), dispatch=flag_gems.vendor_name == "nvidia")


@pytest.mark.special_ndtri_backward
def test_special_ndtri_backward_tail():
    # A single ulp in the fp32 quantile at p=1e-38 is amplified by
    # exp(quantile**2 / 2). Compare against an upcast native gradient.
    x = torch.tensor(
        [1e-12, 1e-20, 1e-38], dtype=torch.float32, device=flag_gems.device
    )
    ref = utils.to_reference(x, True).requires_grad_()
    expected = torch.autograd.grad(torch.special.ndtri(ref).sum(), ref)[0]
    x.requires_grad_()
    actual = torch.autograd.grad(flag_gems.special_ndtri(x).sum(), x)[0]
    torch.testing.assert_close(actual.cpu(), expected.float().cpu(), rtol=2e-5, atol=0)
