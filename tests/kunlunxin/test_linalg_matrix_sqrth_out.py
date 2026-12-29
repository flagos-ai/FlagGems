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

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin complex output views"
)


@pytest.mark.linalg_matrix_sqrth_out
@pytest.mark.parametrize("adjoint", [False, True])
def test_sqrth_out_conjugate_view(adjoint):
    # Square a positive definite Hermitian matrix with non-real off-diagonals
    # on CPU so the expected principal root is known without an eigensolver.
    root = torch.tensor([[3, 1 + 2j], [1 - 2j, 4]], dtype=torch.complex64)
    inp = (root @ root).to(flag_gems.device)
    storage = torch.zeros((2, 2, 2), dtype=inp.dtype, device=inp.device)
    view = storage[..., 1]
    out = view.mH if adjoint else view.conj()
    stride = out.stride()

    returned = flag_gems.linalg_matrix_sqrth_out(inp, out=out)

    assert returned is out
    assert out.is_conj() and out.stride() == stride
    # Check the underlying data independently of device conjugate-view copies.
    physical = storage.cpu()
    torch.testing.assert_close(physical[..., 1], root.mH if adjoint else root.conj())
    assert torch.count_nonzero(physical[..., 0]) == 0
