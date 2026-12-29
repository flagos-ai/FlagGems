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


@pytest.mark.take_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "input_shape, index_shape",
    [
        ((8,), (4,)),
        ((4, 5), (4, 5)),
        ((4, 5), (3,)),
        ((2, 3, 4), (6, 2)),
    ],
)
def test_take_backward(input_shape, index_shape, dtype):
    numel = 1
    for s in input_shape:
        numel *= s
    inp = torch.randn(
        input_shape, dtype=dtype, device=flag_gems.device
    ).requires_grad_()
    index = torch.randint(0, numel, index_shape, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    ref_index = utils.to_reference(index)

    ref_out = torch.take(ref_inp, ref_index)
    res_out = flag_gems.take(inp, index)
    utils.gems_assert_close(res_out, ref_out, dtype)

    # Small integer gradients keep repeated-index accumulation exact for fp16
    # and bfloat16 regardless of GPU atomic scatter order.
    out_grad = torch.randint(-2, 3, res_out.shape, device=flag_gems.device).to(dtype)
    ref_grad = utils.to_reference(out_grad, True)

    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]
    res_in_grad = torch.autograd.grad(res_out, inp, out_grad)[0]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.take_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_take_backward_non_contiguous(dtype):
    # Non-contiguous (transposed) input must produce the same gradients as its
    # contiguous counterpart: take flattens in row-major order, so the
    # transposed view is materialized first.
    inp = torch.randn((5, 4), dtype=dtype, device=flag_gems.device).requires_grad_()
    inp_nc = inp.t().requires_grad_()  # (4, 5) non-contiguous
    index = torch.randint(0, 20, (6,), device=flag_gems.device)

    ref_inp = utils.to_reference(inp_nc.contiguous(), True)
    # to_reference() relocates the reference operands to CPU in --ref cpu
    # mode; the index tensor must live on the same device.
    ref_index = utils.to_reference(index, True).long()
    ref_out = torch.take(ref_inp, ref_index)
    res_out = flag_gems.take(inp_nc, index)
    utils.gems_assert_close(res_out, ref_out, dtype)

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]
    res_in_grad = torch.autograd.grad(res_out, inp_nc, out_grad)[0]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.take_backward
def test_take_backward_repeated_indices(dtype=torch.float32):
    # Repeated indices scatter-add: the gradient accumulates at the position.
    inp = torch.randn((4,), dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp = utils.to_reference(inp, True)
    # to_reference() relocates the reference operands to CPU in --ref cpu
    # mode; the index tensor must live on the same device.
    index = torch.tensor([1, 1, 1], device=flag_gems.device)
    ref_index = utils.to_reference(index, True).long()

    ref_out = torch.take(ref_inp, ref_index)
    res_out = flag_gems.take(inp, index)

    out_grad = torch.tensor([1.0, 2.0, 4.0], device=flag_gems.device, dtype=dtype)
    ref_grad = utils.to_reference(out_grad, True)

    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]
    res_in_grad = torch.autograd.grad(res_out, inp, out_grad)[0]

    assert torch.allclose(
        res_in_grad, torch.tensor([0.0, 7.0, 0.0, 0.0], device=flag_gems.device)
    )
    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.take_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_take_backward_negative_indices(dtype):
    inp = torch.randn((8,), dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp = utils.to_reference(inp, True)
    if flag_gems.vendor_name == "ascend":
        ref_inp = ref_inp.cpu()
    index = torch.tensor(
        [0, -1, 2, -3, 2, -1, -8], dtype=torch.int64, device=flag_gems.device
    )
    ref_index = index.to(ref_inp.device)

    ref_out = torch.take(ref_inp, ref_index)
    res_out = flag_gems.take(inp, index)
    utils.gems_assert_close(res_out, ref_out, dtype)

    out_grad = torch.tensor(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        dtype=dtype,
        device=flag_gems.device,
    )
    ref_grad = out_grad.to(device=ref_inp.device, dtype=ref_inp.dtype)
    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]
    res_in_grad = torch.autograd.grad(res_out, inp, out_grad)[0]

    expected = torch.tensor(
        [8.0, 0.0, 8.0, 0.0, 0.0, 4.0, 0.0, 8.0],
        dtype=dtype,
        device=flag_gems.device,
    )
    torch.testing.assert_close(res_in_grad, expected)
    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.take_backward
def test_take_backward_needs_input_grad(dtype=torch.float32):
    # index is an integer tensor: it never receives a gradient.
    inp = torch.randn((6,), dtype=dtype, device=flag_gems.device).requires_grad_()
    index = torch.randint(0, 6, (3,), device=flag_gems.device)

    res_out = flag_gems.take(inp, index)
    out_grad = torch.randn_like(res_out)
    (res_g,) = torch.autograd.grad(res_out, inp, out_grad)
    assert res_g is not None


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
