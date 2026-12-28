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

_SPECIAL_I1E_LOGGER = flag_gems.special_i1e.__module__
_SPECIAL_I1E_OUT_LOGGER = flag_gems.special_i1e_out.__module__


@pytest.mark.special_i1e
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_i1e(shape, dtype, caplog, pytestconfig):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.special.i1e(ref_inp)
    with caplog.at_level("DEBUG", logger=_SPECIAL_I1E_LOGGER):
        res_out = flag_gems.special_i1e(inp)
    if pytestconfig._override_registry.get_override("special_i1e") is None:
        prefix = utils.gems_log_prefix(flag_gems.special_i1e)
        assert f"{prefix} SPECIAL_I1E" in caplog.text
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_i1e_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_i1e_out(shape, dtype, caplog, pytestconfig):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.empty_like(ref_inp)
    torch.ops.aten.special_i1e.out(ref_inp, out=ref_out)

    out = torch.empty_like(inp)
    with caplog.at_level("DEBUG", logger=_SPECIAL_I1E_OUT_LOGGER):
        res_out = flag_gems.special_i1e_out(inp, out=out)

    if pytestconfig._override_registry.get_override("special_i1e_out") is None:
        prefix = utils.gems_log_prefix(flag_gems.special_i1e_out)
        assert f"{prefix} SPECIAL_I1E_OUT" in caplog.text
    assert res_out is out
    utils.gems_assert_close(res_out, ref_out, dtype)


# ATen promotes int8/uint8 inputs to float32 (INT_TO_FLOAT promotion) and
# returns float32, so the reference runs through the native int path directly.
# i1e(x) = I1(x)*exp(-|x|) stays finite for every finite x, so the full int8
# range is a valid input domain and no value needs to be excluded.
# Ascend's aclnn special ops reject int8 input, so the reference call below
# would raise there (see tools/ascend-daily-op-blacklist.txt).
_SKIP_ON_ASCEND = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="aclnn special ops don't accept int8 input on Ascend",
)


@pytest.mark.special_i1e
@_SKIP_ON_ASCEND
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_i1e_small_int(shape, dtype):
    if dtype is torch.uint8:
        inp = torch.randint(
            0, 256, shape, dtype=torch.int32, device=flag_gems.device
        ).to(dtype)
    else:
        inp = torch.randint(
            -128, 128, shape, dtype=torch.int32, device=flag_gems.device
        ).to(dtype)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.special.i1e(ref_inp)
    res_out = flag_gems.special_i1e(inp)
    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.special_i1e_out
@_SKIP_ON_ASCEND
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_i1e_out_small_int(shape, dtype):
    # ATen promotes integer inputs to float32 for the out variant as well, so
    # the out buffer must be float32 ("result type Float can't be cast to ...
    # Char" otherwise).
    if dtype is torch.uint8:
        inp = torch.randint(
            0, 256, shape, dtype=torch.int32, device=flag_gems.device
        ).to(dtype)
    else:
        inp = torch.randint(
            -128, 128, shape, dtype=torch.int32, device=flag_gems.device
        ).to(dtype)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.special_i1e.out(
        ref_inp,
        out=torch.empty(ref_inp.shape, dtype=torch.float32, device=ref_inp.device),
    )
    out = torch.empty(inp.shape, dtype=torch.float32, device=flag_gems.device)
    res_out = flag_gems.special_i1e_out(inp, out)
    assert out.dtype == torch.float32
    assert res_out.data_ptr() == out.data_ptr()
    utils.gems_assert_close(res_out, ref_out, torch.float32)


# ATen has no i1e CUDA kernel for float8; the FlagGems wrapper rejects fp8
# input the same way (contract matching special_chebyshev_polynomial_w).
@pytest.mark.special_i1e
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 rejection coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_i1e_rejects_fp8(dtype):
    x = torch.rand(8, dtype=torch.float32, device=flag_gems.device).to(dtype)
    # FlagGems' wrapper raises ValueError/AssertionError; ATen raises
    # NotImplementedError. Both are rejections, so accept either here.
    with pytest.raises((RuntimeError, TypeError, ValueError, AssertionError)):
        flag_gems.special_i1e(x)
