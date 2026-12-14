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


@pytest.mark.special_xlog1py_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(8,), (4, 5)])
def test_special_xlog1py_backward(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.special.xlog1py(ref_inp1, ref_inp2)
    res_out = flag_gems.special_xlog1py(inp1, inp2)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    ref_g1, ref_g2 = torch.autograd.grad(ref_out, (ref_inp1, ref_inp2), ref_grad)
    res_g1, res_g2 = torch.autograd.grad(res_out, (inp1, inp2), out_grad)

    utils.gems_assert_close(res_g1, ref_g1, dtype, equal_nan=True)
    utils.gems_assert_close(res_g2, ref_g2, dtype, equal_nan=True)


@pytest.mark.special_xlog1py_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_xlog1py_backward_edge(dtype):
    # B = -1 gives inf gradients (log1p(-1) = -inf, 1+B = 0); match ATen.
    inp1 = torch.ones((4,), dtype=dtype, device=flag_gems.device).requires_grad_()
    inp2 = torch.full((4,), -1.0, dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.special.xlog1py(ref_inp1, ref_inp2)
    res_out = flag_gems.special_xlog1py(inp1, inp2)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)

    out_grad = torch.ones_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    ref_g1, ref_g2 = torch.autograd.grad(
        ref_out,
        (ref_inp1, ref_inp2),
        ref_grad,
        allow_unused=True,
        materialize_grads=True,
    )
    res_g1, res_g2 = torch.autograd.grad(
        res_out, (inp1, inp2), out_grad, allow_unused=True, materialize_grads=True
    )

    utils.gems_assert_close(res_g1, ref_g1, dtype, equal_nan=True)
    utils.gems_assert_close(res_g2, ref_g2, dtype, equal_nan=True)


@pytest.mark.special_xlog1py_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_xlog1py_backward_non_contiguous(dtype):
    # Non-contiguous (transposed) inputs must produce the same gradients as
    # their contiguous counterparts.
    inp1 = torch.randn((4, 5), dtype=dtype, device=flag_gems.device).requires_grad_()
    inp2 = torch.randn((4, 5), dtype=dtype, device=flag_gems.device).requires_grad_()
    inp1 = inp1.transpose(0, -1)
    inp2 = inp2.transpose(0, -1)
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.special.xlog1py(ref_inp1, ref_inp2)
    res_out = flag_gems.special_xlog1py(inp1, inp2)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    ref_g1, ref_g2 = torch.autograd.grad(ref_out, (ref_inp1, ref_inp2), ref_grad)
    res_g1, res_g2 = torch.autograd.grad(res_out, (inp1, inp2), out_grad)

    utils.gems_assert_close(res_g1, ref_g1, dtype, equal_nan=True)
    utils.gems_assert_close(res_g2, ref_g2, dtype, equal_nan=True)


@pytest.mark.special_xlog1py_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("scalar_first", [False, True])
def test_special_xlog1py_backward_scalar(scalar_first, dtype):
    inp = torch.randn((8,), dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp = utils.to_reference(inp, True)
    scalar = 0.25

    ref_args = (scalar, ref_inp) if scalar_first else (ref_inp, scalar)
    res_args = (scalar, inp) if scalar_first else (inp, scalar)
    ref_out = torch.special.xlog1py(*ref_args)
    res_out = flag_gems.special_xlog1py(*res_args)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)
    assert res_out.dtype == inp.dtype
    assert res_out.device == inp.device

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)
    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]
    res_in_grad = torch.autograd.grad(res_out, inp, out_grad)[0]

    assert res_in_grad.dtype == inp.dtype
    assert res_in_grad.device == inp.device
    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype, equal_nan=True)


@pytest.mark.special_xlog1py_backward
def test_special_xlog1py_backward_needs_input_grad(dtype=torch.float32):
    inp1 = torch.randn((4,), dtype=dtype, device=flag_gems.device).requires_grad_()
    inp2 = torch.randn((4,), dtype=dtype, device=flag_gems.device)

    res_out = flag_gems.special_xlog1py(inp1, inp2)
    out_grad = torch.randn_like(res_out)
    (res_g1,) = torch.autograd.grad(res_out, inp1, out_grad)
    assert res_g1 is not None
