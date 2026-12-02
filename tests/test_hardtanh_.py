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

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"

HARDTANH_MIN_MAX = [(-1.0, 1.0), (0.0, 1.0), (-0.5, 0.5), (-2.0, 0.5)]

# Byte dtypes are supported natively and by the gems kernel; uint8 cannot take
# negative limits (ATen: "cannot do hardtanh on an unsigned type with negative
# limits") and int8 cannot take limits outside [-128, 127], so byte dtypes only
# see the in-range non-negative limits below. fp8 is rejected by the kernel
# entrypoint (and by ATen) and is covered by the rejection test.
HARDTANH_DTYPES = utils.FLOAT_DTYPES + utils.BYTE_DTYPES
HARDTANH_UNSIGNED_MIN_MAX = [(0.0, 1.0), (0.0, 0.5)]


def _hardtanh_input(shape, dtype):
    if dtype is torch.uint8:
        return torch.randint(0, 256, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    if dtype is torch.int8:
        return torch.randint(-128, 128, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    return torch.randn(shape, dtype=dtype, device=flag_gems.device) * 3.0


@pytest.mark.hardtanh_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", HARDTANH_DTYPES)
def test_hardtanh_(shape, dtype):
    if (
        flag_gems.vendor_name == "enflame"
        and dtype in (torch.int8, torch.uint8)
        and not utils.TO_CPU
    ):
        pytest.skip(
            "device-side aten::hardtanh_ on byte dtypes returns TOPSATEN_STATUS_NOT_SUPPORT "
            "on GCU; --ref cpu covers it"
        )
    inp = _hardtanh_input(shape, dtype)
    # Default limits [-1, 1] would be rejected for uint8; use a non-negative
    # range there and the default elsewhere.
    min_val, max_val = (0.0, 100.0) if dtype is torch.uint8 else (-1.0, 1.0)
    if IS_KUNLUNXIN:
        ref_inp = utils.to_reference(inp.clone()).cpu()
    else:
        ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.ops.aten.hardtanh_(ref_inp, min_val, max_val)
    res_out = flag_gems.hardtanh_(inp, min_val, max_val)

    assert res_out is inp
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.hardtanh_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", HARDTANH_DTYPES)
@pytest.mark.parametrize("min_max", HARDTANH_MIN_MAX + HARDTANH_UNSIGNED_MIN_MAX)
def test_hardtanh__explicit(shape, dtype, min_max):
    min_val, max_val = min_max
    if (
        flag_gems.vendor_name == "enflame"
        and dtype in (torch.int8, torch.uint8)
        and not utils.TO_CPU
    ):
        pytest.skip(
            "device-side aten::hardtanh_ on byte dtypes returns TOPSATEN_STATUS_NOT_SUPPORT "
            "on GCU; --ref cpu covers it"
        )
    if dtype is torch.uint8 and min_val < 0:
        pytest.skip("ATen rejects hardtanh on unsigned types with negative limits")
    inp = _hardtanh_input(shape, dtype)
    if IS_KUNLUNXIN:
        ref_inp = utils.to_reference(inp.clone()).cpu()
    else:
        ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.ops.aten.hardtanh_(ref_inp, min_val, max_val)
    res_out = flag_gems.hardtanh_(inp, min_val, max_val)

    assert res_out is inp
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.hardtanh_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_hardtanh__special_values(dtype):
    # Cover boundary values: +/-inf, +/-0, nan. hardtanh_ must propagate NaN
    # like PyTorch and clamp the infinities to [min_val, max_val].
    values = [
        float("nan"),
        float("inf"),
        float("-inf"),
        0.0,
        -0.0,
        -1.0,
        1.0,
        2.0,
        -2.0,
    ]
    inp = torch.tensor(values, dtype=dtype, device=flag_gems.device)
    if IS_KUNLUNXIN:
        ref_inp = utils.to_reference(inp.clone()).cpu()
    else:
        ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.ops.aten.hardtanh_(ref_inp)
    res_out = flag_gems.hardtanh_(inp)

    assert res_out is inp
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.hardtanh_
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_hardtanh__unsupported_dtype(dtype):
    # The gems entrypoint rejects fp8 with RuntimeError, mirroring ATen's
    # NotImplementedError, instead of crashing inside Triton compilation.
    inp = torch.zeros(8, dtype=dtype, device=flag_gems.device)
    with pytest.raises((RuntimeError, TypeError)):
        flag_gems.hardtanh_(inp)
