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


@pytest.mark.special_xlog1py_backward
def test_special_xlog1py_torch_dispatch_and_cpu_isolation():
    cpu_x = torch.tensor([0.5, 1.5, -0.25], requires_grad=True)
    cpu_y = torch.tensor([0.25, -0.5, 0.75], requires_grad=True)
    native_cpu_out = torch.special.xlog1py(cpu_x, cpu_y)
    native_cpu_grad_fn = type(native_cpu_out.grad_fn)
    out_grad = torch.tensor([1.0, -2.0, 0.5])
    expected_grads = torch.autograd.grad(native_cpu_out, (cpu_x, cpu_y), out_grad)

    gems_x = cpu_x.detach().to(flag_gems.device).requires_grad_()
    gems_y = cpu_y.detach().to(flag_gems.device).requires_grad_()
    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["special_xlog1py"])
        out = torch.special.xlog1py(gems_x, gems_y)
        assert type(out.grad_fn).__name__ == "_SpecialXlog1PyBackward"
        actual_grads = torch.autograd.grad(
            out, (gems_x, gems_y), out_grad.to(out.device)
        )
        for actual, expected in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual.cpu(), expected)

        cpu_out = torch.special.xlog1py(cpu_x, cpu_y)
        assert type(cpu_out.grad_fn) is native_cpu_grad_fn
        cpu_grads = torch.autograd.grad(cpu_out, (cpu_x, cpu_y), out_grad)
        for actual, expected in zip(cpu_grads, expected_grads):
            torch.testing.assert_close(actual, expected)
    finally:
        flag_gems.current_work_registrar = previous_registrar
        lib._destroy()
