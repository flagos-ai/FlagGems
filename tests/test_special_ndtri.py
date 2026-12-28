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

# PyTorch implements ndtri for single and double precision only: ndtri_cuda and
# ndtri_cpu both raise NotImplementedError for Half and BFloat16, so there is no
# reference to compare against for those dtypes. Both supported precisions are
# exercised here; float64 is only included when the backend supports it.
NDTRI_DTYPES = [torch.float32] + ([torch.float64] if utils.fp64_is_supported else [])
NDTRI_UNSUPPORTED_DTYPES = [torch.float16, torch.bfloat16]


@pytest.mark.special_ndtri
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", NDTRI_DTYPES)
def test_special_ndtri(shape, dtype):
    # ndtri is the inverse of the standard normal CDF, so the input is a
    # probability in [0, 1]. The interior of the range is sampled here; the
    # boundaries are covered separately below because they map to infinities.
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(0.01, 0.99)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.ops.aten.special_ndtri(ref_inp)
    res_out = flag_gems.special_ndtri(inp)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_ndtri
@pytest.mark.parametrize("dtype", NDTRI_DTYPES)
def test_special_ndtri_edge_values(dtype):
    # p == 0 and p == 1 map to -inf and +inf, and inputs outside [0, 1] as well
    # as nan map to nan. These are exact values rather than approximations, so
    # they are compared with equality semantics instead of a tolerance.
    inp = torch.tensor(
        [0.0, 1.0, 0.5, -0.1, 1.1, float("nan")],
        dtype=dtype,
        device=flag_gems.device,
    )
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.ops.aten.special_ndtri(ref_inp)
    res_out = flag_gems.special_ndtri(inp)
    torch.testing.assert_close(
        res_out.to(torch.float32).cpu(),
        ref_out.to(torch.float32).cpu(),
        equal_nan=True,
        rtol=0,
        atol=0,
    )


@pytest.mark.special_ndtri
@pytest.mark.parametrize("dtype", NDTRI_DTYPES)
def test_special_ndtri_non_contiguous(dtype):
    # A transposed view exercises the strided path of the pointwise kernel.
    inp = torch.empty((16, 32), dtype=dtype, device=flag_gems.device).uniform_(
        0.01, 0.99
    )
    inp = inp.t()
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.ops.aten.special_ndtri(ref_inp)
    res_out = flag_gems.special_ndtri(inp)
    assert res_out.shape == ref_out.shape
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_ndtri
@pytest.mark.parametrize("dtype", NDTRI_UNSUPPORTED_DTYPES)
def test_special_ndtri_unsupported_dtype(dtype):
    # Half and BFloat16 are rejected by the operator itself, matching the
    # NotImplementedError that the PyTorch reference raises for these dtypes.
    inp = torch.empty((8,), dtype=dtype, device=flag_gems.device).uniform_(0.01, 0.99)
    with pytest.raises(NotImplementedError):
        flag_gems.special_ndtri(inp)


# ATen promotes int8/uint8 inputs to float32 (INT_TO_FLOAT promotion) and
# returns float32: ndtri_cuda runs on the promoted tensor even though no int
# kernel exists. The input is a probability in [0, 1]; the int grids cover the
# 0 (-> -inf) and 1 (-> +inf) endpoints plus the out-of-domain NaN region.
@pytest.mark.special_ndtri
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_ndtri_small_int(shape, dtype):
    if dtype is torch.uint8:
        inp = torch.randint(
            0, 256, shape, dtype=torch.int32, device=flag_gems.device
        ).to(dtype)
    else:
        inp = torch.randint(
            -128, 128, shape, dtype=torch.int32, device=flag_gems.device
        ).to(dtype)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.special_ndtri(ref_inp)
    res_out = flag_gems.special_ndtri(inp)
    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


# ATen has no ndtri CUDA kernel for float8; the FlagGems wrapper rejects fp8
# input the same way it rejects Half/BFloat16 (contract matching the
# NotImplementedError the PyTorch reference raises).
@pytest.mark.special_ndtri
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 rejection coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_ndtri_rejects_fp8(dtype):
    x = torch.rand(8, dtype=torch.float32, device=flag_gems.device).to(dtype)
    # FlagGems' wrapper raises NotImplementedError; ATen raises the same class.
    # Other rejection types are accepted to stay vendor-neutral.
    with pytest.raises((NotImplementedError, RuntimeError, TypeError, ValueError)):
        flag_gems.special_ndtri(x)
