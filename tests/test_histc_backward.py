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

from .accuracy_utils import gems_assert_close, to_reference


@pytest.mark.histc_backward
@pytest.mark.parametrize("shape", [(64,), (100, 100), (0,)])
def test_histc_nondifferentiable(shape):
    inp = torch.rand(shape, device=flag_gems.device).requires_grad_()
    ref_inp = to_reference(inp, True)
    ref = torch.histc(ref_inp, bins=10, min=0, max=1)
    actual = flag_gems.histc(inp, bins=10, min=0, max=1)
    gems_assert_close(actual, ref, inp.dtype)
    assert not ref.requires_grad and ref.grad_fn is None
    assert not actual.requires_grad and actual.grad_fn is None
    with pytest.raises(RuntimeError, match="does not require grad"):
        torch.autograd.grad(actual, inp, torch.ones_like(actual))

    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["histc"])
        dispatched = torch.histc(inp, bins=10, min=0, max=1)
    finally:
        lib._destroy()
    gems_assert_close(dispatched, ref, inp.dtype)
    assert not dispatched.requires_grad and dispatched.grad_fn is None
