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


@pytest.mark.special_erf
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_erf_small_int(shape, dtype):
    """int8/uint8 inputs promote to float32 (ATen INT_TO_FLOAT promotion)."""
    utils.init_seed(0)
    inp = torch.randint(-3, 4, shape, dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    ref_inp = utils.to_reference(inp)

    ref_out = torch.ops.aten.special_erf(ref_inp.float()).to(torch.float32)
    res_out = flag_gems.special_erf(inp)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.special_erf
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_erf_float8(dtype):
    """ATen erf is not implemented for float8; verify the uint8 byte pattern."""
    utils.init_seed(0)
    inp = torch.rand(32, 17, dtype=torch.float32, device=flag_gems.device).to(dtype)

    res_out = flag_gems.special_erf(inp)

    assert res_out.dtype == dtype
    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.special_erf(ref_inp.float()).to(dtype)
    utils.gems_assert_equal(res_out.view(torch.uint8), ref_out.view(torch.uint8))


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
