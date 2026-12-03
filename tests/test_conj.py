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


@pytest.mark.conj
@pytest.mark.parametrize("shape", [(256,), (32, 64), (2, 3, 4)])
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


@pytest.mark.conj
@pytest.mark.parametrize("dtype", [torch.float32, *utils.COMPLEX_DTYPES])
def test_conj_keeps_lazy_view(dtype):
    inp = torch.empty((5, 7), dtype=dtype, device=flag_gems.device)[1:, ::2]

    with flag_gems.use_gems(include=["conj"]):
        result = torch.ops.aten.conj.default(inp)
        restored = torch.ops.aten.conj.default(result)

    for view in (result, restored):
        assert torch._C._is_alias_of(view, inp)
        assert view.stride() == inp.stride()
        assert view.storage_offset() == inp.storage_offset()
    assert result.is_conj() == dtype.is_complex
    assert not restored.is_conj()
