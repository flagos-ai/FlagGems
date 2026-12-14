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


@pytest.mark.take_backward
def test_take_torch_dispatch_and_cpu_isolation():
    index = torch.tensor([0, -1, 2, -3, 2, -1, -8], dtype=torch.int64)
    out_grad = torch.arange(1, index.numel() + 1, dtype=torch.float32)

    cpu_inp = torch.arange(8, dtype=torch.float32, requires_grad=True)
    native_cpu_out = torch.take(cpu_inp, index)
    native_cpu_grad_fn = type(native_cpu_out.grad_fn)
    expected_grad = torch.autograd.grad(native_cpu_out, cpu_inp, out_grad)[0]

    gems_inp = cpu_inp.detach().to(flag_gems.device).requires_grad_()
    gems_index = index.to(flag_gems.device)
    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["take"])
        out = torch.take(gems_inp, gems_index)
        assert type(out.grad_fn).__name__ == "_TakeBackward"
        actual_grad = torch.autograd.grad(out, gems_inp, out_grad.to(out.device))[0]
        torch.testing.assert_close(actual_grad.cpu(), expected_grad)

        cpu_out = torch.take(cpu_inp, index)
        assert type(cpu_out.grad_fn) is native_cpu_grad_fn
        cpu_grad = torch.autograd.grad(cpu_out, cpu_inp, out_grad)[0]
        torch.testing.assert_close(cpu_grad, expected_grad)

        with pytest.raises(IndexError):
            torch.take(cpu_inp, torch.tensor([8], dtype=torch.int64))
    finally:
        flag_gems.current_work_registrar = previous_registrar
        lib._destroy()
