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

import math

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

FLOAT_DTYPES = utils.ALL_FLOAT_DTYPES
ORD_LIST = [2, float("inf"), -float("inf"), 0, 1, -1, -2, 3]
# Aligned and irregular reduction dimensions exercise full and partial tiles.
SHAPES = [(2, 32), (17, 33)]
DIM_LIST = [None, 0, 1, [0, 1]]
KEEP_DIM = [True, False]

_ATOL = {
    torch.float16: 2e-2,
    torch.bfloat16: 5e-2,
    torch.float32: 1e-4,
    torch.float64: 1e-5,
}


def _reduce_dim(shape, dim):
    if dim is None:
        return math.prod(shape)
    dims = dim if isinstance(dim, (list, tuple)) else [dim]
    return math.prod(shape[d % len(shape)] for d in dims)


def _check_backward(inp, ord_value, dim, keepdim, dtype):
    """Compare the FlagGems autograd gradient against PyTorch's."""
    if (
        flag_gems.vendor_name == "enflame"
        and not utils.TO_CPU
        and ord_value in (1, -1, float("inf"), -float("inf"), -2)
    ):
        pytest.skip(
            "enflame GCU on-device aten::linalg_vector_norm backward is inaccurate "
            "for p in {1, -1, inf, -inf, -2}; the CPU reference matches the kernel"
        )
    ref_inp = utils.to_reference(inp.detach(), True).requires_grad_()
    res_inp = inp.detach().clone().requires_grad_(True)

    ref_out = torch.linalg.vector_norm(ref_inp, ord_value, dim, keepdim)
    grad_ref = torch.randn_like(ref_out)
    grad_res = grad_ref.to(device=inp.device, dtype=dtype)

    ref_grad = torch.autograd.grad(ref_out, ref_inp, grad_ref, allow_unused=True)[0]
    if ref_grad is None:
        # `ord=0` does not build a graph in PyTorch; the derivative is zero.
        ref_grad = torch.zeros_like(ref_inp)

    res_out = flag_gems.linalg_vector_norm(res_inp, ord_value, dim, keepdim)
    res_grad = torch.autograd.grad(res_out, res_inp, grad_res)[0]

    assert res_grad.shape == ref_grad.shape
    utils.gems_assert_close(
        res_grad,
        ref_grad,
        dtype,
        atol=_ATOL[dtype],
        reduce_dim=_reduce_dim(inp.shape, dim),
        equal_nan=True,
    )


@pytest.mark.linalg_vector_norm_backward
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("ord_value", ORD_LIST)
@pytest.mark.parametrize("dim", DIM_LIST)
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_linalg_vector_norm_backward(shape, ord_value, dim, keepdim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    _check_backward(inp, ord_value, dim, keepdim, dtype)


@pytest.mark.linalg_vector_norm_backward
@pytest.mark.parametrize("ord_value", [2, float("inf"), -float("inf"), 1, -1, 3])
@pytest.mark.parametrize("dim", [None, 1])
@pytest.mark.parametrize("keepdim", KEEP_DIM)
def test_linalg_vector_norm_backward_extreme_values(ord_value, dim, keepdim):
    dtype = torch.float32
    values = [
        [0.0, 0.0, 0.0],
        [0.0, 2.0, -3.0],
        [float("inf"), 2.0, -3.0],
        [-float("inf"), 2.0, -3.0],
        [float("inf"), float("inf")],
    ]
    for row in values:
        if dim is None:
            inp = torch.tensor(row, dtype=dtype, device=flag_gems.device)
        else:
            # Repeat the row so a partial reduction (dim=1) is exercised too.
            inp = torch.tensor(row, dtype=dtype, device=flag_gems.device).repeat(3, 1)
        _check_backward(inp, ord_value, dim, keepdim, dtype)


@pytest.mark.linalg_vector_norm_backward
@pytest.mark.parametrize("ord_value", [2, float("inf"), 1, -1])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_linalg_vector_norm_backward_noncontiguous(ord_value, dtype):
    # A transposed leaf stays non-contiguous; the compressed layout used by the
    # Triton backward must still unscramble the gradient.
    base = torch.randn((6, 4), dtype=dtype, device=flag_gems.device)
    inp = base.t().contiguous().t()  # shape (6, 4), non-contiguous
    assert not inp.is_contiguous()
    _check_backward(inp, ord_value, 1, False, dtype)
    _check_backward(inp, ord_value, 0, True, dtype)
    _check_backward(inp, ord_value, None, False, dtype)
