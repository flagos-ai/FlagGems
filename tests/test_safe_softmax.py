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
@pytest.mark.parametrize("shape", [(1, 4097), (2, 8192), (3, 12345)])
@pytest.mark.parametrize("in_dtype", utils.FLOAT_DTYPES)
def test_safe_softmax_large_cols(shape, in_dtype):
    """Regression test for n_cols > 4096 multi-block normalization (#11345)."""
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=in_dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x)
    ref_out = torch.ops.aten._safe_softmax(ref_x, -1)
    act_out = flag_gems._safe_softmax(x, dim=-1)
    utils.gems_assert_close(act_out, ref_out, in_dtype)


@pytest.mark.safe_softmax
def test_safe_softmax_large_cols_neginf_and_uniform():
    """Verify all--inf, partial--inf blocks, and uniform rows for n_cols > 4096 (#11345)."""
    # Uniform zeros past 4096 columns
    x_zero = torch.zeros((1, 4097), dtype=torch.float32, device=flag_gems.device)
    ref_zero = torch.ops.aten._safe_softmax(x_zero, -1)
    act_zero = flag_gems._safe_softmax(x_zero, dim=-1)
    utils.gems_assert_close(act_zero, ref_zero, torch.float32)

    # Row 0: all -inf; Row 1: first block all -inf, second block finite; Row 2: first block finite, second -inf
    x_mix = torch.full(
        (3, 5000), -float("inf"), dtype=torch.float32, device=flag_gems.device
    )
    x_mix[1, 4500:] = torch.linspace(-1.0, 1.0, 500, device=flag_gems.device)
    x_mix[2, :100] = torch.linspace(-1.0, 1.0, 100, device=flag_gems.device)
    ref_mix = torch.ops.aten._safe_softmax(x_mix, -1)
    act_mix = flag_gems._safe_softmax(x_mix, dim=-1)
    assert torch.equal(act_mix[0], torch.zeros_like(act_mix[0]))
    utils.gems_assert_close(act_mix, ref_mix, torch.float32)
