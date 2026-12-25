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

import math

import pytest
import torch

import flag_gems
from flag_gems.ops.special_erf import (  # noqa: flag_gems_dispatch
    special_erf as _generic_special_erf,
)

from . import accuracy_utils as utils

# The constant of the formula of ATen for the gradient of erf: 2 / sqrt(pi).
_M_2_SQRTPI = 2.0 / math.sqrt(math.pi)


@pytest.mark.special_erf
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_erf(shape, dtype, caplog):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x)
    if dtype in (torch.float16, torch.bfloat16):
        ref_out = torch.ops.aten.special_erf(ref_x.float()).to(dtype)
    else:
        ref_out = torch.ops.aten.special_erf(ref_x)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.special_erf)):
        act_out = flag_gems.special_erf(x)
    assert f"{utils.gems_log_prefix(flag_gems.special_erf)} SPECIAL_ERF" in caplog.text
    utils.gems_assert_close(act_out, ref_out, dtype)


@pytest.mark.erf
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_erf(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.erf(ref_inp)
    res_out = flag_gems.erf(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.erf_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_erf_(shape, dtype):
    torch.manual_seed(0)
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.erf_(ref_inp)
    res_out = flag_gems.erf_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_erf
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_erf_input_gradient(dtype, monkeypatch):
    # The operator of PyTorch with the generic entry point of FlagGems registered
    # for it: the gradient is the one of the bridge, on every backend its kernel
    # compiles on. A backend copy that computes the forward only, as the Ascend
    # one, has no gradient to compare; the registration takes the entry point
    # from the module attribute, which holds the generic one for this check.
    x = torch.randn((1024,), dtype=dtype, device=flag_gems.device).requires_grad_()
    grad = torch.randn_like(x)

    # The reference is the formula of ATen, 2 / sqrt(pi) * exp(-x * x) * grad, with
    # every operation in float32 and a rounding to the dtype after each one: the
    # kernel rounds where ATen does in the dtype of the input. The chain is built
    # here rather than taken from torch.autograd in the dtype of the input, as the
    # eager kernels of float16 of a backend do not all return the float32 result
    # rounded once: on the Ascend 910B that chain differed from the kernel by up to
    # two units in the last place in 2% of the elements. It is built from copies
    # taken before the call.
    ref_x = utils.to_reference(x.detach().clone()).float()
    ref_grad = utils.to_reference(grad.clone()).float()
    squared = (ref_x * ref_x).to(dtype)
    exponential = torch.exp(-squared.float()).to(dtype)
    scaled = (_M_2_SQRTPI * exponential.float()).to(dtype)
    ref_dx = (scaled.float() * ref_grad).to(dtype)

    monkeypatch.setattr(flag_gems, "special_erf", _generic_special_erf)
    missing = object()
    previous_registrar = getattr(flag_gems, "current_work_registrar", missing)
    try:
        with torch.library._scoped_library("aten", "IMPL") as lib:
            flag_gems.only_enable(lib=lib, include=["special_erf"])
            (dx,) = torch.autograd.grad(torch.special.erf(x), x, grad)
    finally:
        if previous_registrar is missing:
            del flag_gems.current_work_registrar
        else:
            flag_gems.current_work_registrar = previous_registrar
    utils.gems_assert_close(dx, ref_dx, dtype)
