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

_KUNLUNXIN_ONLY = pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="exercises the Kunlunxin-specific special_exp2 kernel paths",
)

_FP16_BOUNDARY_VALUES = [
    -100.0,
    -30.0,
    -25.0,
    -24.0,
    -23.5,
    -23.0,
    -16.0,
    -11.09,
    -5.0,
    -1.0,
    0.0,
    1.0,
    5.0,
    10.0,
    11.0,
    11.09375,
    15.0,
    15.5,
    15.99,
    16.0,
    16.1,
    17.0,
    20.0,
    23.0,
    23.5,
    30.0,
    100.0,
]

_BF16_BOUNDARY_VALUES = [
    -200.0,
    -140.0,
    -134.0,
    -133.0,
    -132.0,
    -130.0,
    -127.5,
    -127.0,
    -126.5,
    -100.0,
    -88.0,
    -50.0,
    -10.0,
    -1.0,
    0.0,
    1.0,
    10.0,
    50.0,
    80.0,
    88.0,
    120.0,
    126.0,
    127.0,
    127.5,
    128.0,
    129.0,
    150.0,
    200.0,
]


@pytest.mark.special_exp2
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_exp2(shape, dtype, caplog):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.ops.aten.special_exp2(ref_inp)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.special_exp2)):
        res_out = flag_gems.special_exp2(inp)

    assert (
        f"{utils.gems_log_prefix(flag_gems.special_exp2)} SPECIAL_EXP2" in caplog.text
    )
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_exp2
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_exp2_small_int(shape, dtype):
    """int8/uint8 inputs promote to float32 (ATen INT_TO_FLOAT promotion)."""
    utils.init_seed(0)
    inp = torch.randint(-3, 4, shape, dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    ref_inp = utils.to_reference(inp)

    ref_out = torch.ops.aten.special_exp2(ref_inp.float()).to(torch.float32)
    res_out = flag_gems.special_exp2(inp)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.special_exp2
@_KUNLUNXIN_ONLY
@pytest.mark.parametrize("shape", [(4096, 4096), (16, 128, 64, 64)])
def test_special_exp2_large_fp32(shape):
    inp = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.ops.aten.special_exp2(ref_inp)
    res_out = flag_gems.special_exp2(inp)

    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.special_exp2
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_exp2_float8(dtype):
    """ATen exp2 is not implemented for float8; verify the uint8 byte pattern."""
    utils.init_seed(0)
    inp = torch.rand(32, 17, dtype=torch.float32, device=flag_gems.device).to(dtype)

    res_out = flag_gems.special_exp2(inp)

    assert res_out.dtype == dtype
    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.special_exp2(ref_inp.float()).to(dtype)
    utils.gems_assert_equal(res_out.view(torch.uint8), ref_out.view(torch.uint8))


@pytest.mark.special_exp2
@_KUNLUNXIN_ONLY
@pytest.mark.parametrize(
    "dtype, values",
    [
        pytest.param(torch.float16, _FP16_BOUNDARY_VALUES, id="fp16"),
        pytest.param(torch.bfloat16, _BF16_BOUNDARY_VALUES, id="bf16"),
    ],
)
def test_special_exp2_sdnn_boundary(dtype, values, caplog):
    # Contiguous 16-bit tensors of at least 1M elements take the SDNN path;
    # include a partial tile tail as well as the table range boundaries.
    inp = torch.randn((1 << 20) + 37, dtype=dtype, device=flag_gems.device)
    boundary = torch.tensor(values, dtype=dtype, device=flag_gems.device)
    inp[: boundary.numel()] = boundary
    inp[-boundary.numel() :] = boundary
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.ops.aten.special_exp2(ref_inp)
    with caplog.at_level("WARNING"):
        res_out = flag_gems.special_exp2(inp)

    assert "falling back to pointwise" not in caplog.text
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.exp2
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_exp2(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.exp2(ref_inp)
    res_out = flag_gems.exp2(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.exp2_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_exp2_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone(), True)

    ref_out = torch.exp2_(ref_inp)
    res_out = flag_gems.exp2_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)
