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


@pytest.mark.arctanh
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctanh(shape, dtype):
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(-0.99, 0.99)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.arctanh(ref_inp)
    res_out = flag_gems.arctanh(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.arctanh_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctanh_(shape, dtype):
    inp = torch.rand(shape, dtype=dtype, device=flag_gems.device) * 1.8 - 0.9
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.arctanh_()
    res_out = flag_gems.arctanh_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.arctanh_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctanh_out(shape, dtype):
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(-0.99, 0.99)
    out = torch.empty_like(inp)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.empty_like(ref_inp)

    torch.arctanh(ref_inp, out=ref_out)
    flag_gems.arctanh_out(inp, out=out)

    utils.gems_assert_close(out, ref_out, dtype)


@pytest.mark.arctanh
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_arctanh_byte_promote(shape, dtype):
    # ATen promotes integer inputs to float32 (INT_TO_FLOAT); arctanh's domain
    # is [-1, 1], so byte values are mapped into {-1, 0, 1} — a plain scale-then-
    # cast collapses to all zeros, and the |x| -> 1 boundary is what ATen's
    # promotion must get right (arctanh(±1) = ±inf).
    inp = utils.randint_in_range(shape, dtype).to(flag_gems.device)
    inp = torch.where(
        inp % 3 == 0,
        torch.zeros((), dtype=dtype, device=flag_gems.device),
        torch.where(
            inp % 3 == 1,
            torch.ones((), dtype=dtype, device=flag_gems.device),
            torch.full((), -1, dtype=dtype, device=flag_gems.device),
        ),
    )
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.arctanh(ref_inp)
    res_out = flag_gems.arctanh(inp)

    assert res_out.dtype == torch.float32
    # uint8's -1 slot wraps to 255, which is outside arctanh's domain on both
    # sides (ATen and the FlagGems kernel both return NaN there), so the
    # comparison must ignore NaNs.
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


@pytest.mark.arctanh
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_arctanh_cudagraph():
    # Warmup on default stream to populate _LAUNCH_STATE.
    w = torch.full((4096,), 0.5, dtype=torch.float32, device=flag_gems.device)
    flag_gems.arctanh(w)
    torch.cuda.synchronize()

    inp = torch.full((4096,), 0.25, dtype=torch.float32, device=flag_gems.device)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = flag_gems.arctanh(inp)
    torch.cuda.synchronize()

    inp.fill_(0.75)
    g.replay()
    torch.cuda.synchronize()

    expected = torch.arctanh(utils.to_reference(inp))
    utils.gems_assert_close(out, expected, torch.float32)
