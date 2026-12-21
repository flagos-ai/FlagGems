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

_SPECIAL_VALUES = [
    float("-inf"),
    -100.0,
    -20.0,
    -1.0,
    0.0,
    1.0,
    20.0,
    100.0,
    float("inf"),
]

# Odd and three-dimensional shapes exercise sliced and transposed layouts.
_NONCONTIG_SHAPES = [(37, 41), (8, 16, 33)]


def _reference_grad(inp, grad_output):
    """Input gradient from the PyTorch reference (CPU/device autograd)."""
    if flag_gems.vendor_name == "ascend":
        return grad_output * torch.sigmoid(-inp)
    ref_out, _ = torch.ops.aten.log_sigmoid_forward(inp)
    (ref_grad,) = torch.autograd.grad(ref_out, inp, grad_outputs=grad_output)
    return ref_grad


def _skip_unsupported_autograd(dtype):
    if flag_gems.vendor_name == "enflame" and dtype == torch.bfloat16:
        pytest.skip(
            "enflame GCU400 bfloat16 log_sigmoid_forward autograd reference does "
            "not build a grad_fn (#11822)"
        )
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame device-side ATen aten::log_sigmoid_forward returns an "
            "uninitialized buffer; the CPU reference path passes"
        )


@pytest.mark.log_sigmoid_forward_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_log_sigmoid_forward_backward(shape, dtype):
    _skip_unsupported_autograd(dtype)

    res_inp = torch.randn(
        shape, dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    res_grad_output = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(res_inp.detach(), True).requires_grad_(True)
    ref_grad_output = utils.to_reference(res_grad_output, True)
    ref_grad_input = _reference_grad(ref_inp, ref_grad_output)

    res_out, _ = flag_gems.log_sigmoid_forward(res_inp)
    (res_grad_input,) = torch.autograd.grad(
        res_out, res_inp, grad_outputs=res_grad_output, retain_graph=True
    )

    utils.gems_assert_close(res_grad_input, ref_grad_input, dtype)


@pytest.mark.log_sigmoid_forward_backward
@pytest.mark.parametrize("shape", _NONCONTIG_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_log_sigmoid_forward_backward_noncontiguous(shape, dtype):
    _skip_unsupported_autograd(dtype)

    base = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    res_inp = base.transpose(0, -1)[::2].detach().requires_grad_(True)
    assert not res_inp.is_contiguous()
    res_grad_output = torch.randn_like(res_inp)

    ref_inp = utils.to_reference(res_inp.detach(), True).requires_grad_(True)
    ref_grad_output = utils.to_reference(res_grad_output, True)
    ref_grad_input = _reference_grad(ref_inp, ref_grad_output)

    res_out, _ = flag_gems.log_sigmoid_forward(res_inp)
    (res_grad_input,) = torch.autograd.grad(
        res_out, res_inp, grad_outputs=res_grad_output, retain_graph=True
    )

    utils.gems_assert_close(res_grad_input, ref_grad_input, dtype)


@pytest.mark.log_sigmoid_forward_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_log_sigmoid_forward_backward_special_values(dtype):
    _skip_unsupported_autograd(dtype)

    res_inp = torch.tensor(
        _SPECIAL_VALUES, dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    res_grad_output = torch.ones_like(res_inp)

    ref_inp = utils.to_reference(res_inp.detach(), True).requires_grad_(True)
    ref_grad_output = utils.to_reference(res_grad_output, True)
    ref_grad_input = _reference_grad(ref_inp, ref_grad_output)

    res_out, _ = flag_gems.log_sigmoid_forward(res_inp)
    (res_grad_input,) = torch.autograd.grad(
        res_out, res_inp, grad_outputs=res_grad_output, retain_graph=True
    )

    utils.gems_assert_close(res_grad_input, ref_grad_input, dtype, equal_nan=True)


@pytest.mark.log_sigmoid_forward_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_log_sigmoid_forward_backward_outputs(shape, dtype):
    """The autograd wrapper must return the same output and buffer as eager."""
    _skip_unsupported_autograd(dtype)

    res_inp = torch.randn(
        shape, dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    res_grad_output = torch.ones_like(res_inp)

    ref_inp_cpu = res_inp.detach().to("cpu")
    ref_out, ref_buffer = torch.ops.aten.log_sigmoid_forward(ref_inp_cpu)

    ref_inp = utils.to_reference(res_inp.detach(), True).requires_grad_(True)
    ref_grad_input = _reference_grad(ref_inp, utils.to_reference(res_grad_output, True))

    res_out, res_buffer = flag_gems.log_sigmoid_forward(res_inp)
    (res_grad_input,) = torch.autograd.grad(
        res_out, res_inp, grad_outputs=res_grad_output, retain_graph=True
    )

    assert not res_buffer.requires_grad
    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(res_buffer, ref_buffer, dtype)
    utils.gems_assert_close(res_grad_input, ref_grad_input, dtype)


@pytest.mark.log_sigmoid_forward_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_log_sigmoid_forward_backward_reused_graph_unaligned_gradient(dtype):
    # Distinct runtime gradients must remain independent of the saved launch;
    # the storage-offset gradient also exercises its alignment fallback.
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame device-side ATen aten::log_sigmoid_forward returns an "
            "uninitialized buffer; the CPU reference path passes"
        )
    shape = (8, 16)
    x = torch.randn(shape, device=flag_gems.device, dtype=dtype, requires_grad=True)
    ref_x = utils.to_reference(x.detach().clone(), True).requires_grad_()
    out = flag_gems.log_sigmoid_forward(x)[0]
    ref_out = torch.ops.aten.log_sigmoid_forward(ref_x)[0]
    for offset in (0, 1):
        storage = torch.randn(x.numel() + offset, device=x.device, dtype=dtype)
        grad = storage[offset:].reshape(shape)
        actual = torch.autograd.grad(out, x, grad, retain_graph=True)[0]
        expected = torch.autograd.grad(
            ref_out, ref_x, utils.to_reference(grad, True), retain_graph=True
        )[0]
        utils.gems_assert_close(actual, expected, dtype)
