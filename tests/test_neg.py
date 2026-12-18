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


@pytest.mark.neg
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_neg(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.neg(ref_inp)
    res_out = flag_gems.neg(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.neg_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_neg_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.neg_(ref_inp)
    res_out = flag_gems.neg_(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.neg
@pytest.mark.parametrize("shape", [(), (1,), (32,)])
def test_neg_bf16_small_tensor(shape):
    # Small bf16 tensors take the scalar tile path, which hit unsupported
    # scalar bf16 fneg on MUSA (#11955).
    inp = torch.randn(shape, dtype=torch.bfloat16, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.neg(ref_inp)
    res_out = flag_gems.neg(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.neg_
@pytest.mark.parametrize("shape", [(), (1,), (32,)])
def test_neg__bf16_small_tensor(shape):
    inp = torch.randn(shape, dtype=torch.bfloat16, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.neg_(ref_inp)
    res_out = flag_gems.neg_(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.neg
def test_neg_bf16_preserves_signed_zero():
    inp = torch.tensor(
        [0.0, -0.0, 1.0, -1.0, float("inf"), float("-inf")],
        dtype=torch.bfloat16,
        device=flag_gems.device,
    )
    ref_out = torch.neg(utils.to_reference(inp))
    res_out = flag_gems.neg(inp)

    assert torch.equal(res_out.cpu().view(torch.int16), ref_out.cpu().view(torch.int16))


def _hygon_fp32_neg_input(layout):
    words = torch.tensor(
        [
            0x00000000,
            0x80000000,
            0x00000001,
            0x80000001,
            0x007FFFFF,
            0x807FFFFF,
            0x7F800000,
            0xFF800000,
            0x7FC00001,
            0xFFC12345,
            0x7F800001,
            0xFF812345,
        ],
        dtype=torch.int64,
    ).to(torch.int32)
    if layout == "offset":
        storage = torch.full((26,), 0x42C60000, dtype=torch.int32)
        storage[1:25:2] = words
        shape, stride, offset = (3, 4), (8, 2), 1
    else:
        storage = words
        shape, stride, offset = {
            "contiguous": ((3, 4), (4, 1), 0),
            "transpose": ((4, 3), (1, 4), 0),
            "expand": ((2, 3, 4), (0, 4, 1), 0),
        }[layout]
    return storage, shape, stride, offset


@pytest.mark.neg
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP32 bit semantics")
@pytest.mark.parametrize("layout", ["contiguous", "transpose", "offset", "expand"])
def test_neg_hygon_fp32_bits(layout):
    storage, shape, stride, offset = _hygon_fp32_neg_input(layout)
    device_storage = storage.to(flag_gems.device)
    inp = device_storage.view(torch.float32).as_strided(shape, stride, offset)
    ref_inp = storage.view(torch.float32).as_strided(shape, stride, offset)
    expected = torch.neg(ref_inp)

    result = flag_gems.neg(inp)
    utils.gems_assert_equal(result.cpu().view(torch.int32), expected.view(torch.int32))
    assert result.shape == inp.shape
    assert result.stride() == expected.stride()
    assert result.dtype == inp.dtype and result.device == inp.device
    assert result.untyped_storage()._cdata != inp.untyped_storage()._cdata
    utils.gems_assert_equal(device_storage, storage)


@pytest.mark.neg_
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP32 bit semantics")
@pytest.mark.parametrize("layout", ["contiguous", "transpose", "offset"])
def test_neg__hygon_fp32_bits(layout):
    storage, shape, stride, offset = _hygon_fp32_neg_input(layout)
    device_storage = storage.to(flag_gems.device)
    inp = device_storage.view(torch.float32).as_strided(shape, stride, offset)
    expected_storage = storage.clone()
    expected = expected_storage.view(torch.float32).as_strided(shape, stride, offset)
    torch.neg_(expected)

    ptr = inp.data_ptr()
    result = flag_gems.neg_(inp)
    assert result.data_ptr() == ptr
    assert result.stride() == stride and result.storage_offset() == offset
    utils.gems_assert_equal(device_storage, expected_storage)
