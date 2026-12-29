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

from .accuracy_utils import (
    BOOL_TYPES,
    BYTE_DTYPES,
    FLOAT_DTYPES,
    INT_DTYPES,
    REDUCTION_SHAPES,
    gems_assert_equal,
    int64_is_supported,
    to_reference,
)

NONZERO_SHAPES = REDUCTION_SHAPES


@pytest.mark.nonzero_numpy
@pytest.mark.parametrize("shape", NONZERO_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES + INT_DTYPES + BOOL_TYPES)
def test_nonzero_numpy(shape, dtype):
    cpu_reference = flag_gems.vendor_name == "enflame" and not int64_is_supported
    if dtype == torch.bool:
        inp = torch.randint(0, 2, shape, dtype=torch.int, device=flag_gems.device).to(
            dtype
        )
    elif dtype in INT_DTYPES:
        if cpu_reference:
            # GCU300 cannot cast a default Long randint to Short on device.
            # Generate the same integer distribution in the tested dtype.
            inp = torch.randint(-3, 3, shape, dtype=dtype, device="cpu").to(
                flag_gems.device
            )
            assert inp.dtype == dtype
            assert inp.device.type == torch.device(flag_gems.device).type
        else:
            inp = torch.randint(-3, 3, shape, device=flag_gems.device).to(dtype)
    else:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    # The device operation still returns its original int64 coordinate axes.
    # GCU300 lacks native int64 Eq; the reference is exact CPU ATen.
    ref_inp = inp.cpu() if cpu_reference else to_reference(inp, False)

    ref_out = torch.ops.aten.nonzero_numpy(ref_inp)
    res_out = flag_gems.nonzero_numpy(inp)

    assert len(res_out) == len(ref_out), "Number of output tensors should match"
    for res_t, ref_t in zip(res_out, ref_out):
        if cpu_reference:
            assert res_t.device == inp.device and res_t.dtype == torch.int64
            assert res_t.shape == ref_t.shape and res_t.stride() == ref_t.stride()
        gems_assert_equal(res_t, ref_t)


@pytest.mark.nonzero_numpy
@pytest.mark.parametrize("shape", NONZERO_SHAPES)
@pytest.mark.parametrize("dtype", BYTE_DTYPES)
def test_nonzero_numpy_low_precision(shape, dtype):
    # Native nonzero_numpy is implemented for int8/uint8; fp8 is not (the
    # native kernel raises "nonzero_cuda not implemented"), so fp8 is not
    # covered here.
    if dtype == torch.uint8:
        inp = torch.randint(0, 3, shape, dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randint(-3, 3, shape, dtype=dtype, device=flag_gems.device)
    # The device operation still returns its original int64 coordinate axes.
    # GCU300 lacks native int64 Eq; the reference is exact CPU ATen.
    cpu_reference = flag_gems.vendor_name == "enflame" and not int64_is_supported
    ref_inp = inp.cpu() if cpu_reference else to_reference(inp, False)
    # Kunlunxin native nonzero_numpy has no int8 kernel. Keep the real
    # device input and compare every axis with same-dtype CPU ATen.
    if flag_gems.vendor_name == "kunlunxin" and dtype == torch.int8:
        ref_inp = inp.cpu()

    ref_out = torch.ops.aten.nonzero_numpy(ref_inp)
    res_out = flag_gems.nonzero_numpy(inp)

    assert len(res_out) == len(ref_out), "Number of output tensors should match"
    for res_t, ref_t in zip(res_out, ref_out):
        if cpu_reference:
            assert res_t.device == inp.device and res_t.dtype == torch.int64
            assert res_t.shape == ref_t.shape and res_t.stride() == ref_t.stride()
        gems_assert_equal(res_t, ref_t)
