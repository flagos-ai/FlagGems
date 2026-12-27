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
from .conftest import QUICK_MODE

# Quick mode uses minimal parameters; full mode covers various dims and keepdim
if QUICK_MODE:
    DIM_LIST = [[1]]
    KEEP_DIM = [True]
else:
    DIM_LIST = [[0], [1], [-1], [0, 1]]
    KEEP_DIM = [True, False]


@pytest.mark.frobenius_norm
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dim", DIM_LIST)
def test_frobenius_norm(shape, dtype, keepdim, dim):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    # Filter invalid dim combinations
    if any(d >= len(shape) or d < -len(shape) for d in dim):
        pytest.skip("dim out of range for shape")

    ref_out = torch.ops.aten.frobenius_norm.dim(ref_inp, dim, keepdim)
    res_out = flag_gems.frobenius_norm(inp, dim, keepdim)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.frobenius_norm
@pytest.mark.parametrize("width", [256, 2051])
def test_frobenius_norm_large_finite_fp32(width):
    from flag_gems.ops.frobenius_norm import frobenius_norm

    inp = torch.randn((32, width), dtype=torch.float32, device=flag_gems.device)
    inp[2:] *= 1e20
    inp[0].zero_()
    # Cover both large elements and a sum that overflows despite finite squares.
    inp[2].fill_(2e18)

    ref_out = torch.linalg.vector_norm(inp.cpu().double(), dim=-1).float()
    res_out = frobenius_norm(inp, dim=(-1,))

    assert res_out.isfinite().all()
    torch.testing.assert_close(res_out.cpu(), ref_out, rtol=1e-6, atol=0)


@pytest.mark.frobenius_norm
@pytest.mark.parametrize(
    "shape, dim",
    [
        ((0,), [0]),
        ((0, 5), [1]),
        ((5, 0), [1]),
        ((0, 5), [0]),
        ((2, 0, 3), [1]),
        ((2, 0, 3), [0, 2]),
    ],
)
def test_frobenius_norm_zero_size(shape, dim):
    inp = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.ops.aten.frobenius_norm.dim(ref_inp, dim, False)
    res_out = flag_gems.frobenius_norm(inp, dim, False)

    assert res_out.shape == ref_out.shape
    utils.gems_assert_close(res_out, ref_out, torch.float32)


def test_frobenius_norm_duplicate_dim():
    inp = torch.randn(4, 5, dtype=torch.float32, device=flag_gems.device)
    with pytest.raises(RuntimeError, match="multiple times"):
        torch.ops.aten.frobenius_norm.dim(inp, [1, 1], False)
