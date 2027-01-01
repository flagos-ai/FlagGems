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
    BYTE_DTYPES,
    FLOAT_DTYPES,
    POINTWISE_SHAPES,
    SCALARS,
    gems_assert_close,
    gems_assert_equal,
    ref_fmod,
    to_reference,
)

# tests/test_fmod.py applies a module-level Ascend skip for the generic fmod
# kernels that fail to lower on Ascend. Mirror the fmod_scalar_ cases here on
# Ascend so marker-selected and per-file runs preserve the full 88-case matrix
# without duplicating coverage on other backends or editing tests/test_fmod.py.
_ASCEND_ONLY = pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="covered by tests/test_fmod.py on non-Ascend backends",
)


@pytest.mark.fmod_scalar_
@pytest.mark.parametrize("divisor", [3, -7, 32767, -32768])
def test_fmod_scalar_inplace_int16(divisor):
    # aclnnInplaceFmodScalar does not accept Int16. Keep the oracle on
    # CPU, including on runs without --ref cpu, and test every input value.
    values = torch.arange(-32768, 32768, dtype=torch.int32).short()
    for step in (1, 2):
        reference = torch.full((values.numel() * step,), 19, dtype=torch.int16)
        reference[::step] = values
        storage = reference.to(flag_gems.device, copy=True)
        reference[::step].fmod_(divisor)
        view = storage[::step]
        result = flag_gems.fmod_scalar_(view, divisor)
        assert result is view
        assert result.dtype == torch.int16
        assert result.stride() == (step,)
        gems_assert_equal(storage, reference)


@_ASCEND_ONLY
@pytest.mark.fmod_scalar_
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", SCALARS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fmod_scalar_inplace_ascend(shape, scalar, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar if scalar != 0 else 1.0
    ref_inp1 = to_reference(inp1.clone(), True)
    ref_out = ref_fmod(ref_inp1, inp2, scalar_dtype=dtype)
    res_out = flag_gems.fmod_scalar_(inp1, inp2)
    atol = 1e-3 if abs(scalar) < 0.01 else 1e-4
    gems_assert_close(res_out, ref_out, dtype, atol=atol)


@_ASCEND_ONLY
@pytest.mark.fmod_scalar_
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", BYTE_DTYPES)
def test_fmod_scalar_inplace_byte_ascend(shape, dtype):
    inp1 = torch.randint(1, 100, shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = to_reference(inp1.clone())
    torch.fmod(ref_inp1, 3, out=ref_inp1)
    res_out = flag_gems.fmod_scalar_(inp1, 3)

    assert res_out.dtype == ref_inp1.dtype
    gems_assert_close(res_out, ref_inp1, dtype)
