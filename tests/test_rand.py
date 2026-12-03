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


@pytest.mark.rand
@pytest.mark.parametrize("shape", utils.DISTRIBUTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_rand(shape, dtype):
    res_out = flag_gems.rand(shape, dtype=dtype, device=flag_gems.device)

    ref_out = utils.to_reference(res_out)

    assert (ref_out <= 1.0).all()
    assert (ref_out >= 0.0).all()


@pytest.mark.rand
@pytest.mark.skipif(
    flag_gems.rand.__module__ != "flag_gems.ops.rand",
    reason="This test covers the shared rand implementation",
)
@pytest.mark.skipif(
    not utils.complex_is_supported, reason="Complex tensors are not supported"
)
@pytest.mark.parametrize("shape", [(), (2, 0, 3), (33, 127)])
@pytest.mark.parametrize(
    "dtype",
    [
        torch.complex64,
        pytest.param(
            torch.complex128,
            marks=pytest.mark.skipif(not utils.fp64_is_supported, reason="No FP64"),
        ),
    ],
)
def test_shared_rand_complex(shape, dtype):
    result = flag_gems.rand(shape, dtype=dtype, device=flag_gems.device)
    expected = torch.empty(shape, dtype=dtype)

    assert result.shape == expected.shape
    assert result.stride() == expected.stride()
    assert result.dtype == expected.dtype
    assert result.device.type == torch.device(flag_gems.device).type
    components = torch.view_as_real(result.cpu())
    assert torch.all((components >= 0) & (components < 1))
