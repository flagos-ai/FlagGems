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

# Values that sit exactly on a truncation boundary or are not finite.
SPECIAL_VALUES = [
    -float("inf"),
    -2.5,
    -1.5,
    -1.0,
    -0.5,
    -0.0,
    0.0,
    0.5,
    1.0,
    1.5,
    2.5,
    float("inf"),
    float("nan"),
]


@pytest.mark.trunc
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_trunc(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_out = torch.trunc(utils.to_reference(inp))
    res_out = flag_gems.trunc(inp)

    utils.gems_assert_equal(res_out, ref_out)
    assert res_out.shape == ref_out.shape
    assert res_out.dtype == inp.dtype


@pytest.mark.trunc_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_trunc_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.trunc_()
    res_out = flag_gems.trunc_(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.trunc_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend override coverage"
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("strided", [False, True])
def test_trunc_inplace_ascend(dtype, strided, caplog):
    max_finite = torch.finfo(dtype).max
    host = torch.tensor(
        SPECIAL_VALUES + [max_finite, -max_finite, min(max_finite, 2.0**23)],
        dtype=dtype,
    ).repeat(4, 1)
    target = host.to(flag_gems.device)
    if strided:
        ref_inp = host[1:, 1::2].T
        inp = target[1:, 1::2].T
    else:
        ref_inp = host[1:, :]
        inp = target[1:, :]
    ref_inp.trunc_()
    pointer, stride, offset = inp.data_ptr(), inp.stride(), inp.storage_offset()

    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.trunc_)):
        result = flag_gems.trunc_(inp)

    assert f"{utils.gems_log_prefix(flag_gems.trunc_)} TRUNC_" in caplog.text
    assert result is inp
    assert (result.data_ptr(), result.stride(), result.storage_offset()) == (
        pointer,
        stride,
        offset,
    )
    utils.gems_assert_equal(target, host, equal_nan=True)
    assert torch.equal(target.cpu().signbit()[host == 0], host.signbit()[host == 0])


@pytest.mark.trunc_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend override coverage"
)
def test_trunc_inplace_integer_ascend():
    host = torch.tensor([-(2**63), -16777217, 16777217, 2**63 - 1], dtype=torch.int64)
    inp = host.to(flag_gems.device)
    assert flag_gems.trunc_(inp) is inp
    utils.gems_assert_equal(inp, host)


@pytest.mark.trunc
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_trunc_special_values(dtype):
    """Boundary and non-finite inputs must pass through untouched."""
    inp = torch.tensor(SPECIAL_VALUES, dtype=dtype, device=flag_gems.device)

    ref_out = torch.trunc(utils.to_reference(inp))
    res_out = flag_gems.trunc(inp)

    utils.gems_assert_equal(res_out, ref_out, equal_nan=True)


@pytest.mark.trunc
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_trunc_always_rounds_towards_zero(dtype):
    """The sign of a truncated value never flips, and -0.0 stays negative."""
    inp = torch.tensor([-0.5, -0.0, 0.0, 0.5], dtype=dtype, device=flag_gems.device)

    res_out = flag_gems.trunc(inp)

    assert (res_out == 0).all()
    # -0.5 -> -0.0, not +0.0: truncation is towards zero, never across it.
    assert torch.signbit(res_out[0]).item()
    assert torch.signbit(res_out[1]).item()
    assert not torch.signbit(res_out[3]).item()


@pytest.mark.trunc
@pytest.mark.parametrize("dtype", utils.ALL_INT_DTYPES)
def test_trunc_integer_input(dtype):
    """Integer inputs are already integral, so they come back unchanged."""
    inp = torch.randint(-100, 100, (32, 17), dtype=dtype, device=flag_gems.device)

    ref_out = torch.trunc(utils.to_reference(inp))
    res_out = flag_gems.trunc(inp)

    assert res_out.dtype == dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.trunc
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_trunc_small_int_input(dtype):
    """int8/uint8 are already integral; the kernel must round-trip them."""
    inp = torch.randint(
        -100, 100, (32, 17), dtype=torch.int32, device=flag_gems.device
    ).to(dtype)

    ref_out = torch.trunc(utils.to_reference(inp))
    res_out = flag_gems.trunc(inp)

    assert res_out.dtype == dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.trunc
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_trunc_float8_byte_path(dtype):
    """ATen trunc is not implemented for float8; verify the uint8 byte pattern."""
    # Seed so the bitwise byte-pattern comparison is deterministic; the fp8
    # cast of the fp32 reference can land on a rounding boundary for a
    # handful of values when drawn at random.
    utils.init_seed(7)
    inp = torch.randn(32, 17, dtype=torch.float32, device=flag_gems.device).to(dtype)

    res_out = flag_gems.trunc(inp)

    assert res_out.dtype == dtype
    # Reference: truncate the dequantized fp32 value, then re-encode as fp8.
    ref_out = torch.trunc(inp.cpu().float()).to(dtype)
    utils.gems_assert_equal(res_out.view(torch.uint8), ref_out.view(torch.uint8))


@pytest.mark.trunc
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_trunc_non_contiguous(dtype):
    """The pointwise kernel has to read strided input correctly."""
    inp = torch.randn(16, 32, dtype=dtype, device=flag_gems.device).transpose(0, 1)
    assert not inp.is_contiguous()

    ref_out = torch.trunc(utils.to_reference(inp))
    res_out = flag_gems.trunc(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.trunc
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_trunc_empty(dtype):
    inp = torch.empty(0, dtype=dtype, device=flag_gems.device)

    ref_out = torch.trunc(utils.to_reference(inp))
    res_out = flag_gems.trunc(inp)

    assert res_out.shape == (0,)
    assert res_out.dtype == dtype
    utils.gems_assert_equal(res_out, ref_out)
