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

from flag_gems.ops import transpose


@pytest.mark.transpose
@pytest.mark.parametrize("dim0,dim1", [(0, 2), (-1, -2), (1, 1)])
def test_transpose_strided_view(dim0, dim1):
    import flag_gems

    x = torch.arange(60, device=flag_gems.device).reshape(3, 4, 5)[1:, :, 1:]
    actual = transpose(x, dim0, dim1)
    expected = x.transpose(dim0, dim1)
    assert actual.shape == expected.shape
    assert actual.stride() == expected.stride()
    assert actual.storage_offset() == expected.storage_offset()
    assert actual.data_ptr() == x.data_ptr()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.transpose
def test_transpose_scalar_and_invalid_dims():
    import flag_gems

    x = torch.tensor(1.0, device=flag_gems.device)
    actual = transpose(x, 0, -1)
    assert actual.shape == x.shape
    assert actual.data_ptr() == x.data_ptr()
    with pytest.raises(IndexError):
        transpose(x, 1, 0)
