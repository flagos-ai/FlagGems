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

_SKIP_FP64 = pytest.mark.skipif(
    not utils.fp64_is_supported,
    reason="FP64 is not supported on this backend",
)


@pytest.mark.std_mean_backward
@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64)]
)
@pytest.mark.parametrize("unbiased", [True, False])
@pytest.mark.parametrize("shape", [(8,), (4, 5)])
def test_std_mean_backward(shape, dtype, unbiased):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp = utils.to_reference(inp, True)

    ref_std, ref_mean = torch.std_mean(ref_inp, unbiased=unbiased)
    res_std, res_mean = flag_gems.std_mean(inp, unbiased=unbiased)
    utils.gems_assert_close(res_std, ref_std, dtype)
    utils.gems_assert_close(res_mean, ref_mean, dtype)

    grad_std = torch.randn_like(res_std)
    grad_mean = torch.randn_like(res_mean)
    ref_gstd = utils.to_reference(grad_std, True)
    ref_gmean = utils.to_reference(grad_mean, True)

    ref_in_grad = torch.autograd.grad(
        (ref_std, ref_mean), ref_inp, (ref_gstd, ref_gmean)
    )[0]
    res_in_grad = torch.autograd.grad((res_std, res_mean), inp, (grad_std, grad_mean))[
        0
    ]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.std_mean_backward
@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64)]
)
@pytest.mark.parametrize("dim", [0, 1])
def test_std_mean_backward_dim(dim, dtype):
    shape = (4, 5)
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp = utils.to_reference(inp, True)

    ref_std, ref_mean = torch.std_mean(ref_inp, dim=dim)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["std_mean.dim"])
        res_std, res_mean = torch.std_mean(inp, dim=dim)
    finally:
        lib._destroy()
    utils.gems_assert_close(res_std, ref_std, dtype)
    utils.gems_assert_close(res_mean, ref_mean, dtype)

    grad_std = torch.randn_like(res_std)
    grad_mean = torch.randn_like(res_mean)
    ref_gstd = utils.to_reference(grad_std, True)
    ref_gmean = utils.to_reference(grad_mean, True)

    ref_in_grad = torch.autograd.grad(
        (ref_std, ref_mean), ref_inp, (ref_gstd, ref_gmean)
    )[0]
    res_in_grad = torch.autograd.grad((res_std, res_mean), inp, (grad_std, grad_mean))[
        0
    ]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)
