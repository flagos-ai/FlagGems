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


@pytest.mark.stack_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("num_tensors", [1, 3, 5])
@pytest.mark.parametrize("dim", [0, 1, -1])
@pytest.mark.parametrize("shape", [(0,), (4, 5), (2, 3, 4)])
def test_stack_backward(num_tensors, dim, shape, dtype):
    tensors = [
        torch.randn(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
        for _ in range(num_tensors)
    ]
    ref_tensors = [utils.to_reference(t, True) for t in tensors]

    # Exercise non-contiguous inputs: narrow a contiguous batch along the
    # stacked dim to get strided views.
    tensors = [t.unsqueeze(0).expand(2, *t.shape)[0] for t in tensors]
    ref_tensors = [utils.to_reference(t, True) for t in tensors]

    ref_out = torch.stack(ref_tensors, dim=dim)
    res_out = flag_gems.stack(tensors, dim=dim)
    utils.gems_assert_close(res_out, ref_out, dtype)

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    ref_grads = torch.autograd.grad(ref_out, ref_tensors, ref_grad)
    res_grads = torch.autograd.grad(res_out, tensors, out_grad)

    for ref_g, res_g in zip(ref_grads, res_grads):
        utils.gems_assert_close(res_g, ref_g, dtype)


@pytest.mark.stack_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_stack_backward_nonuniform_requires_grad(dtype):
    # Only some inputs require grad: the others receive no gradient computation.
    a = torch.randn((4, 5), dtype=dtype, device=flag_gems.device).requires_grad_()
    b = torch.randn((4, 5), dtype=dtype, device=flag_gems.device)

    res_out = flag_gems.stack([a, b], dim=0)
    out_grad = torch.randn_like(res_out)
    (res_ga,) = torch.autograd.grad(res_out, a, out_grad)

    assert res_ga is not None


@pytest.mark.stack
@pytest.mark.stack_backward
@pytest.mark.parametrize("dim", [0, 1, -1])
def test_torch_stack_dispatches_to_gems(dim, monkeypatch):
    tensors = [
        torch.randn((2, 3), device=flag_gems.device).requires_grad_() for _ in range(3)
    ]
    refs = [t.detach().cpu().requires_grad_() for t in tensors]
    expected = torch.stack(refs, dim=dim)

    calls = []
    original = flag_gems.stack

    def tracked_stack(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    tracked_stack.__name__ = original.__name__
    monkeypatch.setattr(flag_gems, "stack", tracked_stack)
    lib = torch.library.Library("aten", "IMPL")
    previous = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=["stack"])
        actual = torch.stack(tensors, dim=dim)
        assert len(calls) == 1
        assert len(calls[0]) == len(tensors)
        assert all(got is want for got, want in zip(calls[0], tensors))
        assert actual.grad_fn is not None
        torch.testing.assert_close(actual.cpu(), expected)
        grad = torch.randn_like(actual)
        actual_grads = torch.autograd.grad(actual, tensors, grad)
        expected_grads = torch.autograd.grad(expected, refs, grad.cpu())
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_grad.cpu(), expected_grad)
    finally:
        flag_gems.current_work_registrar = previous
        lib._destroy()


@pytest.mark.stack
@pytest.mark.stack_backward
def test_torch_stack_cpu_autograd_isolated(monkeypatch):
    tensors = [
        torch.arange(6, dtype=torch.float32).reshape(2, 3).requires_grad_(),
        torch.arange(6, 12, dtype=torch.float32).reshape(2, 3).requires_grad_(),
    ]
    expected_out = torch.stack(tensors, dim=1)
    grad = torch.arange(12, dtype=torch.float32).reshape_as(expected_out)
    expected_grads = [grad.select(1, i) for i in range(len(tensors))]
    calls = []
    original = flag_gems.stack

    def tracked_stack(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    tracked_stack.__name__ = original.__name__
    monkeypatch.setattr(flag_gems, "stack", tracked_stack)
    lib = torch.library.Library("aten", "IMPL")
    previous = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=["stack"])
        actual = torch.stack(tensors, dim=1)
        assert actual.requires_grad
        assert actual.grad_fn is not None
        assert type(actual.grad_fn).__name__ == "StackBackward0"
        actual_grads = torch.autograd.grad(actual, tensors, grad)
    finally:
        flag_gems.current_work_registrar = previous
        lib._destroy()

    assert calls == []
    torch.testing.assert_close(actual, expected_out)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad)
