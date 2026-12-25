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
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES

random.seed(time.time() // 100)


@pytest.mark.count_nonzero
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES + utils.INT_DTYPES + [torch.bool])
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3861: some ops hang in op tests",
)
def test_count_nonzero(shape, dtype):
    if dtype == torch.bool:
        inp = torch.randint(0, 2, shape, dtype=torch.int, device=flag_gems.device).to(
            dtype
        )
    elif dtype in utils.INT_DTYPES:
        inp = torch.randint(-3, 3, shape, device=flag_gems.device).to(dtype)
    else:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp, False)
    dim = random.choice([None] + list(range(inp.ndim)))
    ref_out = torch.count_nonzero(ref_inp, dim)

    res_out = flag_gems.count_nonzero(inp, dim)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.count_nonzero
@pytest.mark.parametrize(
    "shape, dim",
    [
        ((2, 0), 1),
        ((2, 0), 0),
        ((2, 0), -1),
        ((0, 2), 0),
        ((0, 2), 1),
        ((0, 2), -1),
        ((0,), 0),
        ((0,), -1),
        ((2, 0, 3), 1),
        ((2, 0, 3), -2),
        ((2, 0, 3), -1),
        ((2, 3, 0), -1),
        ((0, 2, 3), 1),
        ((0, 2, 3), -1),
    ],
)
def test_count_nonzero_empty_dim(shape, dim):
    inp = torch.empty(shape, dtype=torch.bool, device=flag_gems.device)

    ref_inp = utils.to_reference(inp, False)
    ref_out = torch.count_nonzero(ref_inp, dim)

    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU and ref_out.numel() > 0:
        pytest.skip(
            "device-side aten::count_nonzero on an empty tensor leaves the int64 output "
            "uninitialized on GCU; --ref cpu covers it"
        )

    res_out = flag_gems.count_nonzero(inp, dim)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.count_nonzero
@pytest.mark.parametrize(
    "shape",
    [(0,), (2, 0), (0, 2), (2, 0, 3), (0, 2, 3)],
)
@pytest.mark.parametrize("dtype", [torch.bool, torch.int32, torch.float32])
def test_count_nonzero_empty_no_dim(shape, dtype):
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device)

    ref_out = torch.count_nonzero(utils.to_reference(inp, False))
    res_out = flag_gems.count_nonzero(inp)

    assert res_out.shape == ref_out.shape
    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.count_nonzero
@pytest.mark.parametrize(
    "shape, dim",
    [
        ((2, 2, 3), -1),
        ((2, 2, 3), -2),
        ((2, 2, 3), -3),
        ((2, 9000), -1),
    ],
)
def test_count_nonzero_negative_dim(shape, dim):
    inp = torch.randint(-2, 3, shape, device=flag_gems.device).to(torch.int32)

    ref_out = torch.count_nonzero(utils.to_reference(inp, False), dim=dim)
    res_out = flag_gems.count_nonzero(inp, dim=dim)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.count_nonzero
@pytest.mark.parametrize("value", [0, 5])
@pytest.mark.parametrize("dim", [None, 0, -1])
def test_count_nonzero_scalar(value, dim):
    inp = torch.tensor(value, dtype=torch.int32, device=flag_gems.device)

    ref_out = torch.count_nonzero(utils.to_reference(inp, False), dim)
    res_out = flag_gems.count_nonzero(inp, dim)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.count_nonzero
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
@pytest.mark.parametrize("dtype", FLOAT_DTYPES + utils.INT_DTYPES + [torch.bool])
def test_count_nonzero_dim_multi_tile(shape, dim, dtype):
    # Larger shapes that exercise the multi-tile reduction loops in the inner
    # and non-inner kernels, which the small default shapes do not reach.
    if dtype == torch.bool:
        inp = torch.randint(0, 2, shape, dtype=torch.int, device=flag_gems.device).to(
            dtype
        )
    elif dtype in utils.INT_DTYPES:
        inp = torch.randint(-3, 3, shape, device=flag_gems.device).to(dtype)
    else:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp, False)
    ref_out = torch.count_nonzero(ref_inp, dim)
    res_out = flag_gems.count_nonzero(inp, dim)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.count_nonzero
@pytest.mark.parametrize(
    "shape, dim",
    [
        ((4, 0, 5), 1),  # N == 0: count is 0
        ((0, 5), 1),  # M == 0: empty output
        ((5, 0), 0),  # K == 0: empty output
        ((0, 4, 5), 1),
        ((4, 5, 0), 1),
    ],
)
def test_count_nonzero_dim_empty(shape, dim):
    # Exercise the empty-dimension branches: an empty reduction dim counts to
    # 0, an empty spectator dim gives an empty output. Both match torch.
    inp = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, False)

    ref_out = torch.count_nonzero(ref_inp, dim)
    res_out = flag_gems.count_nonzero(inp, dim)

    utils.gems_assert_equal(res_out, ref_out)
