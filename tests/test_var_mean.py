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

import random
import time

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    DIMS_LIST = [1]
    CORRECTION = [1]
    KEEP_DIM = [True]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    DIMS_LIST = [0, 1, [0, 1], [1, 0]]
    CORRECTION = [0, 1]
    KEEP_DIM = [True, False]

random.seed(time.time() // 100)


@pytest.mark.var_mean
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dim", DIMS_LIST)
@pytest.mark.parametrize("correction", CORRECTION)
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_var_mean(shape, dim, correction, keepdim, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float16:
        pytest.skip("Issue #8507: Skip fp16 var_mean test on tsingmicro platform")
    if shape[0] == 1:  # TODO: res is inf, while ref is nan
        shape = (2, 2)

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_var, ref_mean = torch.var_mean(
        ref_inp, dim, correction=correction, keepdim=keepdim
    )
    # Direct GEMS call: the dispatcher lifts an int dim to IntList.
    dims = dim if isinstance(dim, (list, tuple)) or dim is None else [dim]
    res_var, res_mean = flag_gems.var_mean(
        inp, dims, correction=correction, keepdim=keepdim
    )

    utils.gems_assert_close(res_mean, ref_mean, dtype)
    utils.gems_assert_close(res_var, ref_var, dtype)


@pytest.mark.var_mean
@pytest.mark.parametrize(
    "shape, dim",
    [
        ((4, 8, 4096), 1),  # non-inner, several K tiles
        ((4, 4096, 8), 1),  # non-inner, several N tiles
        ((4096, 4096), 0),  # non-inner, several N and K tiles
        ((4096, 8), 1),  # inner, one tile per row, many rows
        ((3, 40000), 1),  # inner, several N tiles
    ],
)
@pytest.mark.parametrize("correction", [0, 1])
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_var_mean_dim_multi_tile(shape, dim, correction, keepdim, dtype):
    # Larger shapes that exercise the multi-tile reduction loops in the inner
    # and non-inner kernels, which the small default shapes do not reach.
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_var, ref_mean = torch.var_mean(
        ref_inp, dim, correction=correction, keepdim=keepdim
    )
    res_var, res_mean = flag_gems.var_mean(
        inp, dim, correction=correction, keepdim=keepdim
    )

    utils.gems_assert_close(res_var, ref_var, dtype)
    utils.gems_assert_close(res_mean, ref_mean, dtype)


@pytest.mark.var_mean
@pytest.mark.parametrize(
    "shape, dim, kind",
    [
        ((4, 0, 5), 1, "empty_reduce"),  # N == 0: both outputs NaN
        ((2, 0, 3), 1, "empty_reduce"),  # N == 0, keepdim variants below
        ((0, 5), 1, "empty_spectator"),  # M == 0: empty output
        ((5, 0), 0, "empty_spectator"),  # K == 0: empty output
        ((0, 4, 5), 1, "empty_spectator"),
        ((4, 5, 0), 1, "empty_spectator"),
    ],
)
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_var_mean_dim_empty(shape, dim, kind, keepdim, dtype):
    # Exercise the empty-dimension branches of the single-dim path: an empty
    # reduction dim (N == 0) returns NaN for both outputs, an empty spectator
    # dim returns empty outputs. Both match torch.
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, False)

    ref_var, ref_mean = torch.var_mean(ref_inp, dim, keepdim=keepdim)
    res_var, res_mean = flag_gems.var_mean(inp, dim, keepdim=keepdim)

    utils.gems_assert_equal(res_var, ref_var, equal_nan=True)
    utils.gems_assert_equal(res_mean, ref_mean, equal_nan=True)


@pytest.mark.var_mean
def test_var_mean_large_magnitude_no_overflow():
    # The variance fits in float32, but count * count * delta**2 does not.
    # Alternating signs keep the per-lane means apart until the final merge.
    dim = 0
    inp = torch.full((2**20, 2), 1e15, device=flag_gems.device)
    inp[::2] = -1e15
    ref = torch.var(inp.double(), dim=[dim]).float()

    res = flag_gems.var_mean(inp, dim=[dim])[0]

    torch.testing.assert_close(res, ref)
