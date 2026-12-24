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

_DTYPES = utils.FLOAT_DTYPES


def _check_backward(x, grad, *, dispatch=False):
    ref = utils.to_reference(x.detach())
    # ATen's backward is unavailable for fp16 and bf16.
    if ref.dtype in (torch.float16, torch.bfloat16):
        ref = ref.float()
    ref.requires_grad_(True)
    expected = torch.autograd.grad(torch.special.i1(ref), ref, grad.to(ref))[0]

    x.requires_grad_(True)
    if dispatch:
        lib = torch.library.Library("aten", "IMPL")
        try:
            flag_gems.only_enable(lib=lib, include=["special_i1"])
            out = torch.special.i1(x)
        finally:
            lib._destroy()
    else:
        out = flag_gems.special_i1(x)
    assert type(out.grad_fn).__name__ == "_SpecialI1FunctionBackward"
    actual = torch.autograd.grad(out, x, grad)[0]
    utils.gems_assert_close(actual, expected, x.dtype, equal_nan=True)


@pytest.mark.special_i1_backward
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("shape", [*utils.POINTWISE_SHAPES, (3, 0)])
def test_special_i1_backward(shape, dtype):
    x = torch.empty(shape, device=flag_gems.device, dtype=dtype).uniform_(-5.0, 5.0)
    _check_backward(x, torch.randn_like(x))


@pytest.mark.special_i1_backward
@pytest.mark.parametrize("dtype", _DTYPES)
def test_special_i1_backward_strides(dtype):
    x = (
        torch.empty((19, 13), device=flag_gems.device, dtype=dtype)
        .uniform_(-5.0, 5.0)
        .t()
    )
    grad = torch.randn((13, 38), device=x.device, dtype=dtype)[:, ::2]
    _check_backward(x, grad)
    _check_backward(x.detach(), grad[:, :1].expand_as(x))


@pytest.mark.special_i1_backward
def test_special_i1_backward_edges():
    x = torch.tensor(
        [
            0.0,
            -0.0,
            1e-30,
            -1e-30,
            1e-13,
            -1e-13,
            1e-12,
            -1e-12,
            1e-11,
            -1e-11,
            1e-08,
            -1e-08,
            0.0001,
            -0.0001,
            0.01,
            -0.01,
            0.5,
            -0.5,
            1.0,
            -1.0,
            2.0,
            -2.0,
            3.7499999,
            -3.7499999,
            3.75,
            -3.75,
            3.7500001,
            -3.7500001,
            5.0,
            -5.0,
            10.0,
            -10.0,
            20.0,
            -20.0,
            50.0,
            -50.0,
            85.0,
            -85.0,
            float("inf"),
            float("-inf"),
            float("nan"),
        ],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    _check_backward(x, torch.ones_like(x), dispatch=flag_gems.vendor_name == "nvidia")
