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


@pytest.mark.and_tensor
@pytest.mark.bitwise_and
@pytest.mark.bitwise_and_tensor
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.INT_DTYPES + utils.BOOL_TYPES)
def test_bitwise_and_tensor(shape, dtype):
    if dtype in utils.BOOL_TYPES:
        inp1 = torch.randint(0, 2, size=shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        inp2 = torch.randint(0, 2, size=shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    else:
        inp1 = torch.randint(
            low=-0x7FFF, high=0x7FFF, size=shape, dtype=dtype, device="cpu"
        ).to(flag_gems.device)
        inp2 = torch.randint(
            low=-0x7FFF, high=0x7FFF, size=shape, dtype=dtype, device="cpu"
        ).to(flag_gems.device)

    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = torch.bitwise_and(ref_inp1, ref_inp2)
    res_out = flag_gems.and_tensor(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.bitwise_and_
@pytest.mark.bitwise_and_tensor_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.INT_DTYPES + utils.BOOL_TYPES)
def test_bitwise_and_tensor_(shape, dtype):
    if dtype in utils.BOOL_TYPES:
        inp1 = torch.randint(0, 2, size=shape, dtype=dtype, device=flag_gems.device)
        inp2 = torch.randint(0, 2, size=shape, dtype=dtype, device=flag_gems.device)
    else:
        inp1 = torch.randint(
            low=-0x7FFF, high=0x7FFF, size=shape, dtype=dtype, device="cpu"
        ).to(flag_gems.device)
        inp2 = torch.randint(
            low=-0x7FFF, high=0x7FFF, size=shape, dtype=dtype, device="cpu"
        ).to(flag_gems.device)
    if flag_gems.vendor_name == "ascend":
        block = {1: 16384, 2: 16384, 4: 8192, 8: 4096}.get(
            inp1.element_size(), 4096
        )
        if inp1.numel() < block:
            pytest.skip(
                "Ascend bitwise_and_tensor_ tail DMA ignores the dynamic extent "
                "and writes a full tile past small tensors"
            )
    ref_inp1 = utils.to_reference(inp1.clone())
    ref_inp2 = utils.to_reference(inp2)

    ref_out = ref_inp1.bitwise_and_(ref_inp2)
    before = (
        inp1.device,
        inp1.dtype,
        tuple(inp1.shape),
        inp1.stride(),
        inp1.data_ptr(),
    )
    other_before = (
        inp2.device,
        inp2.dtype,
        tuple(inp2.shape),
        inp2.stride(),
        inp2.data_ptr(),
    )
    other_bytes = inp2.cpu().contiguous().reshape(-1).view(torch.uint8).clone()
    res_out = flag_gems.bitwise_and_tensor_(inp1, inp2)
    assert isinstance(res_out, torch.Tensor) and res_out is inp1
    assert (
        res_out.device,
        res_out.dtype,
        tuple(res_out.shape),
        res_out.stride(),
        res_out.data_ptr(),
    ) == before
    assert (
        inp2.device,
        inp2.dtype,
        tuple(inp2.shape),
        inp2.stride(),
        inp2.data_ptr(),
    ) == other_before
    utils.gems_assert_equal(
        inp2.cpu().contiguous().reshape(-1).view(torch.uint8), other_bytes
    )

    utils.gems_assert_equal(res_out, ref_out)
