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

from . import accuracy_utils as utils


def _tile_values(shape, values, dtype):
    """A tensor of ``shape`` filled by tiling ``values``, cast to ``dtype``."""
    n = max(math.prod(shape), 1)
    reps = math.ceil(n / len(values))
    values = values.to(device=flag_gems.device)
    return values.repeat(reps)[:n].reshape(shape).to(dtype)


@pytest.mark.special_erfinv
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_erfinv(shape, dtype):
    # erfinv input must be in range (-1, 1), generate random values in that range
    x = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(-0.9, 0.9)
    ref_x = utils.to_reference(x)
    if dtype in (torch.float16, torch.bfloat16):
        ref_out = torch.ops.aten.special_erfinv(ref_x.float()).to(dtype)
    else:
        ref_out = torch.ops.aten.special_erfinv(ref_x)
    act_out = flag_gems.special_erfinv(x)
    utils.gems_assert_close(act_out, ref_out, dtype)


@pytest.mark.special_erfinv_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_erfinv_out(shape, dtype):
    x = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(-0.9, 0.9)
    ref_x = utils.to_reference(x)
    if dtype in (torch.float16, torch.bfloat16):
        out_ref = torch.empty_like(ref_x, dtype=torch.float32)
        ref_out = torch.ops.aten.special_erfinv.out(ref_x.float(), out=out_ref)
        out_ref = out_ref.to(dtype)
        ref_out = out_ref
    else:
        out_ref = torch.empty_like(ref_x)
        ref_out = torch.ops.aten.special_erfinv.out(ref_x, out=out_ref)
    out_act = torch.empty_like(x)
    act_out = flag_gems.special_erfinv_out(x, out_act)
    utils.gems_assert_close(act_out, ref_out, dtype)
    utils.gems_assert_close(out_act, out_ref, dtype)


@pytest.mark.special_erfinv_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_erfinv_(shape, dtype):
    # special_erfinv_ has no aten overlay, so call the flag_gems entrypoint
    # directly and compare against the out-of-place aten special_erfinv.
    x = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(-0.9, 0.9)
    ref_x = utils.to_reference(x.clone())
    if dtype in (torch.float16, torch.bfloat16):
        ref_out = torch.ops.aten.special_erfinv(ref_x.float()).to(dtype)
    else:
        ref_out = torch.ops.aten.special_erfinv(ref_x)

    act_x = x.clone()
    res_out = flag_gems.special_erfinv_(act_x)

    assert res_out is act_x
    utils.gems_assert_close(act_x, ref_out, dtype)


@pytest.mark.special_erfinv
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_erfinv_small_int(shape, dtype):
    """int8/uint8 inputs promote to float32 (ATen INT_TO_FLOAT promotion).

    Inputs stay within the erfinv domain {-1, 0, 1} so ATen's inf/-inf poles
    are exercised; values outside [-1, 1] would be NaN in both impls.
    """
    utils.init_seed(0)
    inp = _tile_values(shape, torch.tensor([-1, 0, 1]), dtype)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.ops.aten.special_erfinv(ref_inp.float()).to(torch.float32)
    act_out = flag_gems.special_erfinv(inp)

    assert act_out.dtype == torch.float32
    utils.gems_assert_close(act_out, ref_out, torch.float32, equal_nan=True)


@pytest.mark.special_erfinv_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_erfinv_out_small_int(shape, dtype):
    """int8/uint8 out-variant: the out buffer holds the promoted float32 result."""
    utils.init_seed(0)
    inp = _tile_values(shape, torch.tensor([-1, 0, 1]), dtype)
    ref_inp = utils.to_reference(inp)

    out_ref = torch.empty(shape, dtype=torch.float32, device=ref_inp.device)
    ref_out = torch.ops.aten.special_erfinv.out(ref_inp.float(), out=out_ref)
    out_act = torch.empty(shape, dtype=torch.float32, device=flag_gems.device)
    act_out = flag_gems.special_erfinv_out(inp, out_act)

    assert out_act.dtype == torch.float32
    utils.gems_assert_close(act_out, ref_out, torch.float32, equal_nan=True)
    utils.gems_assert_close(out_act, out_ref, torch.float32, equal_nan=True)


@pytest.mark.special_erfinv_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_erfinv__small_int(shape, dtype):
    """In-place int erfinv_ has no ATen kernel (aten.erfinv_ rejects int dtypes
    with "result type Float can't be cast"), so there is no native baseline to
    diff against.  Assert the documented FlagGems behaviour instead: the value
    erfinv(0)=0 stays 0 and the tensor is returned in-place unchanged in dtype.
    """
    utils.init_seed(0)
    inp = _tile_values(shape, torch.tensor([0, 1]), dtype)

    act_x = inp.clone()
    res_out = flag_gems.special_erfinv_(act_x)

    assert res_out is act_x
    assert act_x.dtype == dtype
    # erfinv(0) = 0 exactly in any dtype
    zeros = act_x.flatten()[torch.nonzero(inp.flatten() == 0).flatten()]
    if zeros.numel():
        assert (zeros == 0).all()


@pytest.mark.special_erfinv
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_erfinv_float8(dtype):
    """ATen erfinv is not implemented for float8; verify the uint8 byte pattern.

    Inputs stay in (-0.875, 0.875): fp8 rounding near the domain edge would
    otherwise land on exactly +/-1.0, whose erfinv is +/-inf and saturates to
    the fp8 max in the kernel instead of staying inf like the reference cast.
    """
    utils.init_seed(0)
    inp = (
        torch.empty(32, 17, dtype=torch.float32, device=flag_gems.device)
        .uniform_(-0.875, 0.875)
        .to(dtype)
    )

    res_out = flag_gems.special_erfinv(inp)

    assert res_out.dtype == dtype
    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.special_erfinv(ref_inp.float()).to(dtype)
    utils.gems_assert_equal(res_out.view(torch.uint8), ref_out.view(torch.uint8))
