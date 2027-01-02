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


@pytest.mark.special_airy_ai_backward
@pytest.mark.parametrize("shape", [(8,), (4, 5), (0,)])
def test_special_airy_ai_nondifferentiable(shape):
    inp = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    inp.requires_grad_()
    ref_inp = utils.to_reference(inp, True)
    ref = torch.special.airy_ai(ref_inp)
    actual = flag_gems.special_airy_ai(inp)
    utils.gems_assert_close(actual, ref, inp.dtype)
    assert not ref.requires_grad and ref.grad_fn is None
    assert not actual.requires_grad and actual.grad_fn is None
    with pytest.raises(RuntimeError, match="does not require grad"):
        torch.autograd.grad(actual, inp, torch.ones_like(actual))

    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["special_airy_ai"])
        dispatched = torch.special.airy_ai(inp)
    finally:
        lib._destroy()
    utils.gems_assert_close(dispatched, ref, inp.dtype)
    assert not dispatched.requires_grad and dispatched.grad_fn is None
