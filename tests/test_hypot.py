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


@pytest.mark.hypot
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_hypot(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.hypot(ref_inp1, ref_inp2)
    res_out = flag_gems.hypot(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.hypot_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_hypot_out(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out_buf = torch.empty(shape, dtype=ref_inp1.dtype, device=ref_inp1.device)
    ref_out = torch.ops.aten.hypot.out(ref_inp1, ref_inp2, out=ref_out_buf)

    res_out_buf = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    res_out = flag_gems.hypot_out(inp1, inp2, out=res_out_buf)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.hypot_out
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_hypot_out_non_contiguous(dtype):
    inp1 = torch.randn((4, 8), dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn((4, 8), dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)
    ref_out = torch.hypot(ref_inp1, ref_inp2)

    # out is every second column of a larger buffer; the skipped columns must
    # keep their original values.
    out_buf = torch.full((4, 16), -7.0, dtype=dtype, device=flag_gems.device)
    out_view = out_buf[:, ::2]
    res_out = flag_gems.hypot_out(inp1, inp2, out=out_view)

    assert res_out is out_view
    utils.gems_assert_close(out_view, ref_out, dtype)
    utils.gems_assert_equal(
        out_buf[:, 1::2],
        torch.full_like(out_buf[:, 1::2], -7.0),
    )
