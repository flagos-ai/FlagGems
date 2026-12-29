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
    THRESHOLD_SHAPE = [(0.3, utils.REDUCTION_SHAPES[0])]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    THRESHOLD_SHAPE = list(zip([0.3, 0.5, 0.7], utils.REDUCTION_SHAPES))

random.seed(time.time() // 100)


@pytest.mark.masked_select
@pytest.mark.parametrize("threshold, shape", THRESHOLD_SHAPE)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_masked_select(shape, dtype, threshold):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    mask = torch.randn(shape, dtype=dtype, device=flag_gems.device) < threshold

    ref_inp = utils.to_reference(inp)
    ref_mask = utils.to_reference(mask)
    ref_out = torch.masked_select(ref_inp, ref_mask)
    res_out = flag_gems.masked_select(inp, mask)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.masked_select
@pytest.mark.parametrize(
    "inp_shape, mask_shape, density",
    [
        ((64, 256), (64, 1), 0.5),
        ((128, 129), (128, 1), 0.3),
        ((2, 32, 512), (2, 32, 1), 0.5),
        ((2, 32, 512), (32, 1), 0.5),
        ((4, 8, 16, 16), (4, 8, 1, 1), 0.5),
        ((32, 2048), (32, 1), 0.0),
        ((32, 2048), (32, 1), 1.0),
        ((1, 2048), (1, 1), 1.0),
        ((1, 128), (12, 1), 0.5),
        ((20000, 32), (20000, 1), 0.4),
        ((40000, 32), (40000, 1), 0.4),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_masked_select_trailing_broadcast_rows(inp_shape, mask_shape, density, dtype):
    gen = torch.Generator().manual_seed(42)
    ref_inp = torch.randn(inp_shape, dtype=dtype, generator=gen)
    if density == 0.0:
        ref_mask = torch.zeros(mask_shape, dtype=torch.bool)
    elif density == 1.0:
        ref_mask = torch.ones(mask_shape, dtype=torch.bool)
    else:
        ref_mask = torch.rand(mask_shape, generator=gen) < density

    ref_out = torch.masked_select(ref_inp, ref_mask)
    res_out = flag_gems.masked_select(
        ref_inp.to(flag_gems.device), ref_mask.to(flag_gems.device)
    )
    utils.gems_assert_equal(res_out.cpu(), ref_out)
