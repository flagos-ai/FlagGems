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
from . import conftest as cfg

# rot90 test shapes - the rotation plane is dims=[0, 1]; higher-rank shapes
# check that the trailing dims are carried through unchanged
if cfg.QUICK_MODE:
    ROT90_SHAPES = [(2, 3), (100, 128), (2, 3, 2), (16, 24, 3, 5)]
    ROT90_K_VALUES = [0, 1, -1]
else:
    ROT90_SHAPES = [(2, 3), (5, 7), (100, 128), (2, 3, 2), (5, 7, 3), (16, 24, 3, 5)]
    ROT90_K_VALUES = [0, 1, 2, 3, -1, -2]


@pytest.mark.rot90
@pytest.mark.parametrize("shape", ROT90_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.BYTE_DTYPES)
@pytest.mark.parametrize("k", ROT90_K_VALUES)
def test_rot90(shape, dtype, k):
    if dtype in utils.BYTE_DTYPES:
        inp = torch.randint(0, 100, shape, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )
    else:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.rot90(ref_inp, k, [0, 1])
    res_out = flag_gems.rot90(inp, k, [0, 1])

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.rot90
@pytest.mark.parametrize("dims", [(1, 0), (0, 2), (-1, -3)])
@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_rot90_arbitrary_axes(dims, k):
    inp = torch.arange(24, dtype=torch.float32, device=flag_gems.device).reshape(
        2, 3, 4
    )
    inp = inp.transpose(0, 2)
    ref_out = torch.rot90(utils.to_reference(inp), k, dims)
    res_out = flag_gems.rot90(inp, k, dims)

    utils.gems_assert_equal(res_out, ref_out)
