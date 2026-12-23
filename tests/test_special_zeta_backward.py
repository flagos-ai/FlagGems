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

_SKIP_FP64 = pytest.mark.skipif(
    not utils.fp64_is_supported,
    reason="FP64 is not supported on this backend",
)


@pytest.mark.special_zeta_backward
@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64)]
)
@pytest.mark.parametrize("shape", [(8,), (4, 5)])
def test_special_zeta_backward(shape, dtype):
    # The q derivative is -s * zeta(s + 1, q).
    x = torch.rand(shape, dtype=dtype, device=flag_gems.device) + 1.0
    q = (torch.rand(shape, dtype=dtype, device=flag_gems.device) + 1.0).requires_grad_()
    ref_x = utils.to_reference(x, True)
    ref_q = utils.to_reference(q, True)

    ref_out = torch.special.zeta(ref_x, ref_q)
    res_out = flag_gems.special_zeta(x, q)
    utils.gems_assert_close(res_out, ref_out, dtype)

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    ref_q_grad = torch.autograd.grad(ref_out, ref_q, ref_grad)[0]
    res_q_grad = torch.autograd.grad(res_out, q, out_grad)[0]

    utils.gems_assert_close(res_q_grad, ref_q_grad, dtype)


@pytest.mark.special_zeta_backward
@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64)]
)
def test_special_zeta_backward_non_contiguous(dtype):
    # Non-contiguous (transposed) inputs must produce the same gradients as
    # their contiguous counterparts.
    x = torch.rand((4, 5), dtype=dtype, device=flag_gems.device) + 1.0
    q = (
        torch.rand((4, 5), dtype=dtype, device=flag_gems.device) + 1.0
    ).requires_grad_()
    q = q.transpose(0, -1)
    x = x.transpose(0, -1)
    ref_x = utils.to_reference(x, True)
    ref_q = utils.to_reference(q, True)

    ref_out = torch.special.zeta(ref_x, ref_q)
    res_out = flag_gems.special_zeta(x, q)
    utils.gems_assert_close(res_out, ref_out, dtype)

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    ref_q_grad = torch.autograd.grad(ref_out, ref_q, ref_grad)[0]
    res_q_grad = torch.autograd.grad(res_out, q, out_grad)[0]

    utils.gems_assert_close(res_q_grad, ref_q_grad, dtype)


@pytest.mark.special_zeta_backward
@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64)]
)
def test_special_zeta_backward_torch_dispatch_q_only(monkeypatch, dtype):
    x = torch.rand(3, 4, dtype=dtype, device=flag_gems.device) + 1.0
    q = (torch.rand(3, 4, dtype=dtype, device=flag_gems.device) + 1.0).requires_grad_()
    ref_x, ref_q = utils.to_reference(x, True), utils.to_reference(q, True)
    ref_out = torch.special.zeta(ref_x, ref_q)
    calls = []
    original = flag_gems.special_zeta

    def tracked(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(flag_gems, "special_zeta", tracked)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["special_zeta"])
        out = torch.special.zeta(x, q)
    finally:
        lib._destroy()
    assert len(calls) == 1
    assert type(out.grad_fn).__name__ == "_SpecialZetaBackward"
    grad = torch.randn_like(out)
    actual = torch.autograd.grad(out, q, grad)[0]
    expected = torch.autograd.grad(ref_out, ref_q, utils.to_reference(grad, True))[0]
    utils.gems_assert_close(actual, expected, dtype, atol=1e-9)


@pytest.mark.special_zeta_backward
def test_special_zeta_backward_s_not_implemented():
    x = (torch.rand(4, device=flag_gems.device) + 1).requires_grad_()
    q = (torch.rand(4, device=flag_gems.device) + 1).requires_grad_()
    ref_x, ref_q = utils.to_reference(x, True), utils.to_reference(q, True)
    ref_out = torch.special.zeta(ref_x, ref_q)
    with pytest.raises(NotImplementedError):
        torch.autograd.grad(ref_out, (ref_x, ref_q), torch.ones_like(ref_out))
    for op in (flag_gems.special_zeta, torch.special.zeta):
        lib = torch.library.Library("aten", "IMPL")
        try:
            flag_gems.only_enable(lib=lib, include=["special_zeta"])
            out = op(x, q)
        finally:
            lib._destroy()
        with pytest.raises(NotImplementedError):
            torch.autograd.grad(out, (x, q), torch.ones_like(out))
