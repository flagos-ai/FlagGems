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

import importlib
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
    "shape,dim",
    [
        ((0,), None),
        ((0,), 0),
        ((0,), -1),
        ((2, 0), None),
        ((2, 0), 0),
        ((2, 0), 1),
        ((2, 0), -1),
        ((0, 2), 0),
        ((0, 2), 1),
        ((2, 0, 3), 1),
        ((2, 0, 3), 0),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bool, torch.int32, torch.float32])
def test_count_nonzero_empty(shape, dim, dtype, monkeypatch):
    # Regression test for issue #11879: empty inputs must return valid empty or
    # zero-count outputs without division by zero or zero-grid kernel launches.
    ops = importlib.import_module(flag_gems.count_nonzero.__module__)

    class NoLaunch:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            pytest.fail(f"count_nonzero must not launch {self.name} for empty input")

    for attr in (
        "count_nonzero_kernel_1",
        "count_nonzero_kernel",
        "count_nonzero_combin_kernel",
        "count_nonzero_combin_kernel_1",
    ):
        if hasattr(ops, attr):
            monkeypatch.setattr(ops, attr, NoLaunch(attr))

    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    ref_out = torch.count_nonzero(utils.to_reference(inp, False), dim)
    res_out = flag_gems.count_nonzero(inp, dim)

    assert res_out.shape == ref_out.shape
    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.count_nonzero
@pytest.mark.parametrize("dim", [-1, -2, -3])
def test_count_nonzero_negative_dim(dim):
    # Regression test for issue #11879: negative dims must be normalized before
    # building the permutation in dim_compress.
    inp = torch.tensor(
        [[[0, 1, 0], [2, 0, 3]], [[0, 0, 1], [4, 0, 0]]],
        dtype=torch.int32,
        device=flag_gems.device,
    )
    ref_out = torch.count_nonzero(utils.to_reference(inp, False), dim=dim)
    res_out = flag_gems.count_nonzero(inp, dim=dim)
    pos_out = flag_gems.count_nonzero(inp, dim=dim % inp.ndim)

    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(res_out, utils.to_reference(pos_out, False))
