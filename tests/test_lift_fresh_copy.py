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
    LIFT_FRESH_COPY_SHAPES = [(2, 3)]
else:
    LIFT_FRESH_COPY_SHAPES = [(2, 3), (128, 256), (512, 512)]

# Shapes with a zero dimension: numel() == 0, which the shapes above never hit.
EMPTY_SHAPES = [(0,), (3, 0), (2, 0, 4)]


@pytest.mark.lift_fresh_copy
@pytest.mark.parametrize("shape", LIFT_FRESH_COPY_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_accuracy_lift_fresh_copy(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.lift_fresh_copy(ref_inp)
    res_out = flag_gems.lift_fresh_copy(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.lift_fresh_copy
@pytest.mark.parametrize("shape", LIFT_FRESH_COPY_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.FP8_DTYPES)
def test_accuracy_lift_fresh_copy_low_precision(shape, dtype):
    # Native lift_fresh_copy accepts int8/uint8/float8; the copy kernel is
    # dtype-agnostic byte movement, so the result must round-trip exactly.
    if dtype in utils.BYTE_DTYPES:
        inp = torch.randint(0, 100, shape, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )
    else:
        inp = (torch.randn(shape, dtype=torch.float32, device="cpu") * 0.3).to(
            dtype=dtype, device=flag_gems.device
        )

    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.lift_fresh_copy(ref_inp)
    res_out = flag_gems.lift_fresh_copy(inp)

    assert res_out.dtype == ref_out.dtype == dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.lift_fresh_copy
@pytest.mark.parametrize("shape", EMPTY_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_accuracy_lift_fresh_copy_empty(shape, dtype):
    # Regression test: with numel() == 0 the copy kernel was launched with a
    # zero grid, which aborts the process on the Ascend backend.
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device)

    ref_out = torch.ops.aten.lift_fresh_copy(utils.to_reference(inp))
    res_out = flag_gems.lift_fresh_copy(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)
