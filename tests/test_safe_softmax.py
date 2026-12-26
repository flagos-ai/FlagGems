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

if cfg.QUICK_MODE:
    SAFE_SOFTMAX_SHAPES = [(2, 3)]
else:
    SAFE_SOFTMAX_SHAPES = [(2, 3), (128, 256), (512, 512)]


@pytest.mark.safe_softmax
@pytest.mark.parametrize("shape", SAFE_SOFTMAX_SHAPES)
@pytest.mark.parametrize("in_dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("dim", [-1, 0])
@pytest.mark.parametrize(
    "dtype_arg_sel", ["none", "same", torch.float32, torch.float16, torch.bfloat16]
)
def test_safe_softmax(shape, in_dtype, dim, dtype_arg_sel):
    x = torch.randn(shape, dtype=in_dtype, device=flag_gems.device)
    if dtype_arg_sel == "none":
        dtype_arg = None
    elif dtype_arg_sel == "same":
        dtype_arg = in_dtype
    else:
        dtype_arg = dtype_arg_sel

    ref_x = utils.to_reference(x)
    if dtype_arg in (torch.float16, torch.bfloat16):
        ref_x = ref_x.float()
        ref_out = torch.ops.aten._safe_softmax(ref_x, dim, dtype=torch.float32)
        ref_out = ref_out.to(dtype_arg)
    else:
        ref_out = torch.ops.aten._safe_softmax(ref_x, dim, dtype=dtype_arg)

    act_out = flag_gems._safe_softmax(x, dim, dtype=dtype_arg)
    expected_dtype = dtype_arg if dtype_arg is not None else in_dtype

    utils.gems_assert_close(act_out, ref_out, expected_dtype)


@pytest.mark.safe_softmax
@pytest.mark.parametrize(
    "shape,dim", [((17, 65), 0), ((3, 129, 7, 11), -3), ((2, 1024, 33), 1)]
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_safe_softmax_non_inner_tiles(shape, dim, dtype):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    rows = x.view(-1, x.size(dim), x.stride(dim))
    rows[:, :, :2] = -torch.inf
    rows[:, 0, 1] = torch.nan
    rows[:, -1, 2] = torch.inf
    for out_dtype in (dtype, torch.float32):
        expected = torch.ops.aten._safe_softmax(x.float(), dim).to(out_dtype)
        actual = flag_gems._safe_softmax(x, dim, dtype=out_dtype)
        torch.testing.assert_close(actual, expected, equal_nan=True)
