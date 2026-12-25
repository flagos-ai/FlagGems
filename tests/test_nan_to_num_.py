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


@pytest.mark.nan_to_num_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("nan", [None, 0.0, 2.3])
@pytest.mark.parametrize("posinf", [None, 999.0])
@pytest.mark.parametrize("neginf", [None, -999.0])
def test_nan_to_num_(shape, dtype, nan, posinf, neginf):
    base = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    base.view(-1)[0] = float("nan")
    if base.numel() > 1:
        base.view(-1)[1] = float("inf")
    if base.numel() > 2:
        base.view(-1)[2] = float("-inf")

    ref_input = utils.to_reference(base)
    if flag_gems.vendor_name == "kunlunxin":
        # Keep the in-place native reference from consuming the candidate input.
        ref_input = ref_input.clone()
    ref_out = ref_input.nan_to_num_(nan=nan, posinf=posinf, neginf=neginf)

    inp1 = base.clone()
    res_out = flag_gems.nan_to_num_(inp1, nan=nan, posinf=posinf, neginf=neginf)

    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp1, ref_input)
    assert res_out is inp1


@pytest.mark.nan_to_num_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_nan_to_num__low_precision(shape, dtype):
    # Integer tensors have no NaN/inf representation, so native nan_to_num_ is
    # the identity on them; the host wrapper must not hit torch.finfo (which
    # only accepts floating dtypes) and the kernel must leave values as-is.
    cpu_input = torch.randint(1, 100, shape, dtype=torch.int32, device="cpu").to(
        dtype=dtype
    )
    inp1 = cpu_input.to(flag_gems.device)
    ref_input = utils.to_reference(inp1.clone())
    if flag_gems.vendor_name == "kunlunxin":
        # XPU eager nan_to_num_ does not implement int8/uint8; keep the
        # candidate on device and compare with the CPU eager reference.
        ref_input = cpu_input.clone()
    ref_out = ref_input.nan_to_num_()

    res_out = flag_gems.nan_to_num_(inp1)

    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp1, ref_input)
    assert res_out is inp1


@pytest.mark.nan_to_num_
@pytest.mark.skipif(flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin regression")
@pytest.mark.parametrize("shape", [(1024, 1024), (20, 320, 15), (16, 7, 57, 32, 29)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_nan_to_num__dense_values(shape, dtype):
    # Exercise every element of both the unmasked tiled path and masked tails.
    base = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    flat = base.view(-1)
    flat[0::3] = float("nan")
    flat[1::3] = float("inf")
    flat[2::3] = float("-inf")

    ref_input = utils.to_reference(base)
    if flag_gems.vendor_name == "kunlunxin":
        ref_input = ref_input.clone()
    ref_out = ref_input.nan_to_num_()

    inp1 = base.clone()
    res_out = flag_gems.nan_to_num_(inp1)

    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp1, ref_input)
    assert res_out is inp1


@pytest.mark.nan_to_num_
@pytest.mark.skipif(flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin regression")
@pytest.mark.parametrize("numel", [8, 131072 * 9])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_nan_to_num__subnormal_bit_exact(numel, dtype):
    # Finite subnormals, signed zero and dtype extremes must round-trip
    # bit-exactly through the clamp path; NaN/inf use the requested fills.
    if dtype == torch.float32:
        bits_dtype, width = torch.int32, 32
        nan_bits, posinf_bits, neginf_bits, max_bits = (
            0x7FC00000,
            0x7F800000,
            0xFF800000,
            0x7F7FFFFF,
        )
    elif dtype == torch.bfloat16:
        bits_dtype, width = torch.int16, 16
        nan_bits, posinf_bits, neginf_bits, max_bits = (
            0x7FC0,
            0x7F80,
            0xFF80,
            0x7F7F,
        )
    else:
        bits_dtype, width = torch.int16, 16
        nan_bits, posinf_bits, neginf_bits, max_bits = (
            0x7E00,
            0x7C00,
            0xFC00,
            0x7BFF,
        )

    def signed(v):
        return v - (1 << width) if v >= (1 << (width - 1)) else v

    if numel == 8:
        raw = torch.tensor(
            [
                signed(1),
                signed(1 | (1 << (width - 1))),
                signed(max_bits),
                signed(0),
                signed(nan_bits),
                signed(posinf_bits),
                signed(neginf_bits),
                signed(1 << (width - 1)),
            ],
            dtype=bits_dtype,
        )
    else:
        raw = torch.full((numel,), signed(1), dtype=bits_dtype)
        raw[0] = signed(nan_bits)
        raw[1] = signed(posinf_bits)
        raw[2] = signed(neginf_bits)
        raw[3] = signed(1 | (1 << (width - 1)))
        raw[-1] = signed(1 << (width - 1))

    cpu_base = raw.view(dtype)
    for kwargs in ({}, {"nan": 2.3, "posinf": 999.0, "neginf": -999.0}):
        ref = cpu_base.clone()
        ref.nan_to_num_(**kwargs)
        inp1 = cpu_base.to(flag_gems.device).clone()
        res_out = flag_gems.nan_to_num_(inp1, **kwargs)
        assert res_out is inp1
        utils.gems_assert_equal(res_out.cpu().view(bits_dtype), ref.view(bits_dtype))


@pytest.mark.nan_to_num_
@pytest.mark.skipif(flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin regression")
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_nan_to_num__noncontiguous_integer(dtype):
    base = torch.randint(1, 100, (8, 16), dtype=torch.int32, device="cpu").to(dtype)
    base_dev = base.to(flag_gems.device)
    inp1 = base_dev.t()
    assert not inp1.is_contiguous()
    res_out = flag_gems.nan_to_num_(inp1)
    assert res_out is inp1
    utils.gems_assert_equal(base_dev.cpu(), base)


@pytest.mark.nan_to_num_
@pytest.mark.skipif(flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin regression")
def test_nan_to_num__noncontiguous_complex():
    base = torch.tensor(
        [
            [
                complex(float("nan"), 1.0),
                complex(2.0, float("inf")),
                complex(float("-inf"), 3.0),
            ],
            [complex(4.0, 5.0), complex(6.0, -7.0), complex(8.0, 9.0)],
        ],
        dtype=torch.complex64,
    )
    ref = base.clone()
    ref.nan_to_num_()
    storage = base.t().contiguous().to(flag_gems.device)
    inp1 = storage.t()
    assert not inp1.is_contiguous()
    res_out = flag_gems.nan_to_num_(inp1)
    assert res_out is inp1
    utils.gems_assert_equal(storage.cpu(), ref.t().contiguous())
