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

# Ascend: BiShengHIR ub overflow on (1024, 1024) fp32 — tiling block too large for
# UB capacity; see tools/ascend-daily-op-blacklist.txt for the same pattern in
# other special ops.
_SKIP_ON_ASCEND = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="special_airy_ai ub overflow on Ascend (BiShengHIR tiling)",
)


@pytest.mark.special_airy_ai
@_SKIP_ON_ASCEND
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_airy_ai(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    # Use float32 for reference since PyTorch doesn't support airy_ai on float16
    ref_out = torch.special.airy_ai(ref_inp.float()).to(dtype)
    res_out = flag_gems.special_airy_ai(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, atol=1e-3)


# ATen promotes int8/uint8 inputs to float32 (wrapped-number semantics) and
# returns float32, so the reference runs through the native int path directly.
# Ascend's aclnn special ops reject int8 input, so the reference call below
# would raise there (see tools/ascend-daily-op-blacklist.txt).


@pytest.mark.special_airy_ai
@_SKIP_ON_ASCEND
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_airy_ai_small_int(shape, dtype):
    inp = torch.randint(-20, 20, shape, dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    ref_inp = utils.to_reference(inp)
    ref_out = torch.special.airy_ai(ref_inp)
    res_out = flag_gems.special_airy_ai(inp)
    assert res_out.dtype == torch.float32
    assert res_out.shape == inp.shape
    # FlagGems' airy_ai math (Taylor/asymp split) differs from ATen's polynomial
    # by up to ~1.2e-4 abs on this grid; the fp16 test above already accepts
    # atol=1e-3 for the same reason.
    utils.gems_assert_close(res_out, ref_out, torch.float32, atol=1e-3)


# ATen has no airy_ai CUDA kernel for float8, and the FlagGems wrapper rejects
# fp8 input the same way (contract matching special_psi).
@pytest.mark.special_airy_ai
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 rejection coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_airy_ai_rejects_fp8(dtype):
    inp = torch.randn(8, dtype=torch.float32, device=flag_gems.device).to(dtype)
    with pytest.raises((RuntimeError, TypeError)):
        flag_gems.special_airy_ai(inp)


@pytest.mark.special_airy_ai_out
@_SKIP_ON_ASCEND
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_airy_ai_out(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    # Use float32 for reference since PyTorch doesn't support airy_ai on float16
    out_ref = torch.empty_like(ref_inp, dtype=torch.float32)
    ref_out = torch.special.airy_ai(ref_inp.float(), out=out_ref)
    ref_out = out_ref.to(dtype)

    out_act = torch.empty_like(inp)
    act_out = flag_gems.special_airy_ai_out(inp, out=out_act)

    utils.gems_assert_close(act_out, ref_out, dtype, atol=1e-3)
    utils.gems_assert_close(out_act, ref_out, dtype, atol=1e-3)


# int8/uint8 inputs promote to float32 output, matching ATen; the out tensor
# must be float32 for the reference to write into.
@pytest.mark.special_airy_ai_out
@_SKIP_ON_ASCEND
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_airy_ai_out_small_int(shape, dtype):
    inp = torch.randint(-20, 20, shape, dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    ref_inp = utils.to_reference(inp)
    # --ref cpu puts the reference (and its out tensor) on CPU; keep both
    # reference tensors there — gems_assert_close follows the reference device.
    out_ref = torch.empty_like(ref_inp, dtype=torch.float32)
    ref_out = torch.special.airy_ai(ref_inp, out=out_ref)
    out_act = torch.empty(inp.shape, dtype=torch.float32, device=flag_gems.device)
    act_out = flag_gems.special_airy_ai_out(inp, out=out_act)
    assert out_act.dtype == torch.float32
    # Same kernel math difference as the functional variant above.
    utils.gems_assert_close(act_out, ref_out, torch.float32, atol=1e-3)
    utils.gems_assert_close(out_act, ref_out, torch.float32, atol=1e-3)


# ATen has no airy_ai CUDA kernel for float8; the FlagGems wrapper rejects fp8.
@pytest.mark.special_airy_ai_out
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 rejection coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_airy_ai_out_rejects_fp8(dtype):
    inp = torch.randn(8, dtype=torch.float32, device=flag_gems.device).to(dtype)
    out = torch.empty(8, dtype=torch.float32, device=flag_gems.device)
    with pytest.raises((RuntimeError, TypeError)):
        flag_gems.special_airy_ai_out(inp, out=out)
