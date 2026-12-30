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


@pytest.mark.kron
@pytest.mark.parametrize("shape", utils.KRON_SHAPES)
@pytest.mark.parametrize(
    "dtype", utils.FLOAT_DTYPES + utils.INT_DTYPES + utils.BOOL_TYPES
)
def test_kron(shape, dtype):
    if dtype in utils.INT_DTYPES:
        inp1 = torch.randint(
            low=-10, high=10, size=shape[0], dtype=dtype, device="cpu"
        ).to(flag_gems.device)
        inp2 = torch.randint(
            low=-10, high=10, size=shape[1], dtype=dtype, device="cpu"
        ).to(flag_gems.device)
    elif dtype in utils.FLOAT_DTYPES:
        inp1 = torch.randn(shape[0], dtype=dtype, device=flag_gems.device)
        inp2 = torch.randn(shape[1], dtype=dtype, device=flag_gems.device)
    else:
        inp1 = torch.randint(0, 2, size=shape[0], dtype=dtype, device=flag_gems.device)
        inp2 = torch.randint(0, 2, size=shape[1], dtype=dtype, device=flag_gems.device)

    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)
    # Native kron interleaves two axes per dimension. Ascend Mul supports at most eight.
    if flag_gems.vendor_name == "ascend" and max(inp1.ndim, inp2.ndim) > 4:
        ref_inp1, ref_inp2 = ref_inp1.cpu(), ref_inp2.cpu()

    ref_out = torch.kron(ref_inp1, ref_inp2)
    res_out = flag_gems.kron(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.kron
@pytest.mark.skipif(flag_gems.vendor_name != "kunlunxin", reason="XPU BF16 rounding")
@pytest.mark.parametrize(
    "left,right", [(4, 3), (16, 16), (1024, 1), (32, 32), (64, 64)]
)
def test_kron_bf16_rounding(left, right):
    # Multiplication by 1.5 produces ties with both even and odd lower mantissas.
    x = torch.tensor(
        [1.0078125, -1.0234375, 1.015625, -1.0078125],
        dtype=torch.bfloat16,
        device=flag_gems.device,
    ).repeat(1, left // 4)
    y = torch.full((1, right), 1.5, dtype=x.dtype, device=x.device)
    expected = torch.kron(utils.to_reference(x), utils.to_reference(y))
    utils.gems_assert_equal(flag_gems.kron(x, y), expected)
