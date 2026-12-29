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
from .accuracy_utils import _SKIP_FP64


@pytest.mark.conj
@pytest.mark.parametrize("shape", [(256,), (32, 64), (2, 3, 4)])
# conj only operates on complex dtypes (FLOAT_DTYPES/INT_DTYPES not applicable)
@pytest.mark.parametrize("dtype", utils.COMPLEX_DTYPES)
def test_conj(shape, dtype):
    # Create complex input
    real = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    imag = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    inp = torch.complex(real, imag).to(dtype)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.conj(ref_inp)
    res_out = flag_gems.conj(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.underscore_conj
@pytest.mark.parametrize("shape", [(256,), (32, 64), (2, 3, 4)])
# _conj only operates on complex dtypes (FLOAT_DTYPES/INT_DTYPES not applicable)
@pytest.mark.parametrize("dtype", utils.COMPLEX_DTYPES)
def test__conj(shape, dtype):
    # Create complex input
    real = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    imag = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    inp = torch.complex(real, imag).to(dtype)
    ref_inp = utils.to_reference(inp)

    ref_out = torch._conj(ref_inp)
    res_out = flag_gems._conj(inp)

    if flag_gems.vendor_name == "metax":
        # aten::_conj is a zero-copy conjugate-bit view in eager PyTorch; the
        # MetaX override reproduces that view instead of materializing a copy.
        assert res_out.is_conj()
        assert res_out.data_ptr() == inp.data_ptr()
        assert res_out.shape == inp.shape and res_out.stride() == inp.stride()

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.underscore_conj
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("hygon", "kunlunxin"),
    reason="Hygon/kunlunxin _conj reproduce the eager zero-copy conjugate view",
)
@pytest.mark.parametrize("shape", [(257,), (4, 8)])
# complex128 needs the fp64 path (a backend without it silently lands back on
# complex64), so those two cases are skipped where FP64 is unavailable.
@pytest.mark.parametrize(
    "dtype", [torch.complex64, pytest.param(torch.complex128, marks=_SKIP_FP64)]
)
def test__conj_returns_zero_copy_conjugate_view(shape, dtype):
    real = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    imag = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    inp = torch.complex(real, imag).to(dtype)
    ref_inp = utils.to_reference(inp)
    ref_out = torch._conj(ref_inp)

    res_out = flag_gems._conj(inp)
    assert res_out.is_conj()
    assert res_out.data_ptr() == inp.data_ptr()
    utils.gems_assert_close(res_out, ref_out, dtype)

    # conj(conj(x)) = x toggles the bit back without copying.
    res_back = flag_gems._conj(res_out)
    assert not res_back.is_conj()
    assert res_back.data_ptr() == inp.data_ptr()
    utils.gems_assert_close(res_back, ref_inp, dtype)
