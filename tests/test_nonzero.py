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
import random
import time

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    NONZERO_SHAPES = [(2, 32)]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    NONZERO_SHAPES = utils.REDUCTION_SHAPES + [(2637,)]

random.seed(time.time() // 100)


@pytest.mark.nonzero
@pytest.mark.parametrize("shape", NONZERO_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES + utils.INT_DTYPES + [torch.bool])
def test_nonzero(shape, dtype):
    if dtype == torch.bool:
        inp = torch.randint(0, 2, shape, dtype=torch.int, device=flag_gems.device).to(
            dtype
        )
    elif dtype in utils.INT_DTYPES:
        inp = torch.randint(-3, 3, shape, device=flag_gems.device).to(dtype)
    else:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp, False)
    ref_out = torch.nonzero(ref_inp)

    res_out = flag_gems.nonzero(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.nonzero
@pytest.mark.parametrize(
    "kind", ["empty", "zero_scalar", "scalar", "strided", "nan", "complex"]
)
def test_nonzero_exact_storage_and_tuple_axes(kind):
    cpu = {
        "empty": torch.empty(0, 3),
        "zero_scalar": torch.tensor(0),
        "scalar": torch.tensor(2),
        "strided": torch.tensor([[0, 2], [128, 0]]).T,
        "nan": torch.tensor([float("nan"), 0.0, 2.0, -0.0]),
        "complex": torch.tensor([2j, 0j, 1 + 0j]),
    }[kind]
    inp = cpu.to(flag_gems.device)
    actual = flag_gems.nonzero(inp)
    utils.gems_assert_equal(actual, torch.nonzero(cpu))
    assert actual.untyped_storage().nbytes() == actual.numel() * actual.element_size()
    values = flag_gems.nonzero(inp, as_tuple=True)
    expected = torch.nonzero(cpu, as_tuple=True)
    assert len(values) == len(expected)
    for value, coord in zip(values, expected):
        utils.gems_assert_equal(value, coord)


@pytest.mark.nonzero
@pytest.mark.parametrize("shape", [(3, 7), (0, 7)])
def test_nonzero_uses_aten_output_strides(shape):
    x = torch.arange(math.prod(shape), dtype=torch.int64).reshape(shape)
    expected = torch.nonzero(x)
    actual = flag_gems.nonzero(x.to(flag_gems.device))
    assert actual.stride() == expected.stride()
    utils.gems_assert_equal(actual, expected)
