# Copyright 2026, The FlagOS Contributors.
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

"""Gradient tests for linalg_lstsq (gels driver).

This PyTorch build has no independent ``aten::linalg_lstsq_backward``, so the
operator's backward lives in the forward module as an ``autograd.Function``.
The reference is plain ``torch.linalg.lstsq`` + ``torch.autograd.grad``; the
candidate is ``flag_gems.linalg_lstsq`` (called directly, NOT through
the dispatcher context) with the same upstream gradient, so the two graphs are
independent and the Triton backward is what is being measured.
"""

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# Native CUDA lstsq supports float32/float64 only; filter the shared dtype list.
_DTYPES = [dtype for dtype in utils.FLOAT_DTYPES if dtype == torch.float32]
if flag_gems.runtime.device.support_fp64:
    _DTYPES.append(torch.float64)

# (A shape, b shape). Covers the two native regimes (tall m >= n, wide m < n),
# square, matrix/vector RHS, batches and both broadcast patterns the forward
# accepts.
_CASES = [
    ((16, 4), (16, 2)),  # tall, matrix RHS
    ((16, 4), (16,)),  # tall, vector RHS
    ((8, 8), (8, 3)),  # square
    ((40, 8), (40,)),  # tall, vector RHS
    ((8, 32), (8, 2)),  # wide, matrix RHS
    ((4, 16), (4,)),  # wide, vector RHS
    ((2, 3, 64, 8), (2, 3, 64, 2)),  # batched matrix RHS
    ((2, 3, 64, 8), (2, 3, 64)),  # batched vector RHS
    ((2, 1, 64, 8), (1, 3, 64, 2)),  # broadcast batch
]


def _atol(dtype):
    # fp32 gradients accumulate through a QR + two triangular solves; fp64 is
    # essentially exact.
    return 1e-3 if dtype == torch.float32 else 1e-6


def _grads(A_shape, b_shape, dtype, input_grads=(True, True)):
    """Reference and gems gradients for one case, built independently."""
    dev = flag_gems.device
    A = torch.randn(*A_shape, dtype=dtype, device=dev)
    if (
        flag_gems.vendor_name == "enflame"
        and A_shape[-2] == A_shape[-1]
        and A_shape[-1] > 1
    ):
        # GCU400 has no fp64 so the oracle is float32 too; an unregularized
        # square draw reaches cond ~1e3 where fp32 VJP error exceeds the gate.
        eye = torch.eye(A_shape[-1], dtype=dtype, device=dev)
        A = A + A_shape[-1] * eye
    A = A.requires_grad_(input_grads[0])
    b = torch.randn(*b_shape, dtype=dtype, device=dev).requires_grad_(input_grads[1])

    refA = utils.to_reference(A.detach().clone(), True).requires_grad_(True)
    refb = utils.to_reference(b.detach().clone(), True).requires_grad_(True)
    ref_sol = torch.linalg.lstsq(refA, refb, driver="gels").solution
    out_grad = torch.randn_like(ref_sol)
    ref_inputs = [
        x for x, need in ((refA, input_grads[0]), (refb, input_grads[1])) if need
    ]
    ref_grads = torch.autograd.grad(ref_sol, ref_inputs, out_grad)

    sol = flag_gems.linalg_lstsq(A, b, driver="gels")[0]
    gems_inputs = [x for x, need in ((A, input_grads[0]), (b, input_grads[1])) if need]
    gems_grads = torch.autograd.grad(
        sol, gems_inputs, out_grad.to(device=A.device, dtype=dtype)
    )
    return gems_grads, ref_grads


@pytest.mark.linalg_lstsq_backward
@pytest.mark.parametrize("A_shape,b_shape", _CASES)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_linalg_lstsq_backward(A_shape, b_shape, dtype):
    gems_grads, ref_grads = _grads(A_shape, b_shape, dtype)
    assert len(gems_grads) == len(ref_grads) == 2
    for gem, ref in zip(gems_grads, ref_grads):
        utils.gems_assert_close(gem, ref, dtype, atol=_atol(dtype))


@pytest.mark.linalg_lstsq_backward
@pytest.mark.parametrize("dtype", _DTYPES)
def test_linalg_lstsq_backward_single_input(dtype):
    # Only one input needs a gradient: the other must not be required (and the
    # shared intermediate work must stay valid).
    for needs in ((True, False), (False, True)):
        gems_grads, ref_grads = _grads((24, 6), (24, 2), dtype, input_grads=needs)
        assert len(gems_grads) == len(ref_grads) == 1
        utils.gems_assert_close(gems_grads[0], ref_grads[0], dtype, atol=_atol(dtype))


@pytest.mark.linalg_lstsq_backward
@pytest.mark.parametrize("dtype", _DTYPES)
def test_linalg_lstsq_backward_noncontiguous(dtype):
    # A non-contiguous A (transposed view); the kernel makes it contiguous but
    # the returned gradient must match the contiguous reference.
    dev = flag_gems.device
    base = torch.randn(6, 20, dtype=dtype, device=dev)
    A = base.t().requires_grad_(True)  # (20, 6), column-major strides
    b = torch.randn(20, 2, dtype=dtype, device=dev, requires_grad=True)

    refA = utils.to_reference(A.detach().clone(), True).requires_grad_(True)
    refb = utils.to_reference(b.detach().clone(), True).requires_grad_(True)
    ref_sol = torch.linalg.lstsq(refA, refb, driver="gels").solution
    out_grad = torch.randn_like(ref_sol)
    ref_ga, ref_gb = torch.autograd.grad(ref_sol, [refA, refb], out_grad)

    sol = flag_gems.linalg_lstsq(A, b, driver="gels")[0]
    ga, gb = torch.autograd.grad(sol, [A, b], out_grad.to(device=A.device, dtype=dtype))
    utils.gems_assert_close(ga, ref_ga, dtype, atol=_atol(dtype))
    utils.gems_assert_close(gb, ref_gb, dtype, atol=_atol(dtype))


# Larger shapes that exercise the non-monolithic forward routing (TSQR / WY /
# blocked wide) and are therefore also QR drivers in the backward.
@pytest.mark.linalg_lstsq_backward
@pytest.mark.parametrize(
    "A_shape,b_shape",
    [
        ((4096, 8), (4096, 2)),  # tall, many row chunks -> TSQR
        ((300, 200), (300, 5)),  # near-square -> compact-WY
        ((64, 1024), (64,)),  # wide -> blocked TSQR of A^T
    ],
)
def test_linalg_lstsq_backward_large(A_shape, b_shape):
    dtype = torch.float32
    gems_grads, ref_grads = _grads(A_shape, b_shape, dtype)
    for gem, ref in zip(gems_grads, ref_grads):
        utils.gems_assert_close(gem, ref, dtype, atol=_atol(dtype))


@pytest.mark.linalg_lstsq_backward
@pytest.mark.parametrize("seed", [0, 62, 69, 98])
def test_linalg_lstsq_backward_conditioning(seed):
    # These full-rank 8x8 cases cover modest through ~1e3 condition numbers;
    # seeds 62/69/98 exposed float32 factorization error in the original VJP.
    torch.manual_seed(seed)
    actual, expected = _grads((8, 8), (8, 3), torch.float32)
    for got, want in zip(actual, expected):
        utils.gems_assert_close(got, want, torch.float32, atol=_atol(torch.float32))


@pytest.mark.linalg_lstsq_backward
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("residual_only", [False, True])
@pytest.mark.parametrize(
    "A_shape,b_shape",
    [
        ((16, 4), (16, 2)),
        ((16, 4), (16,)),
        ((2, 1, 16, 4), (1, 3, 16, 2)),
    ],
)
def test_linalg_lstsq_backward_residuals(dtype, residual_only, A_shape, b_shape):
    # Tall matrix/vector systems and broadcast batches have nonempty residuals.
    A = torch.randn(A_shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    b = torch.randn(b_shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    ref_A = utils.to_reference(A.detach().clone(), True).requires_grad_()
    ref_b = utils.to_reference(b.detach().clone(), True).requires_grad_()
    expected = torch.linalg.lstsq(ref_A, ref_b, driver="gels")
    actual = flag_gems.linalg_lstsq(A, b, driver="gels")
    indices = (1,) if residual_only else (0, 1)
    weights = tuple(torch.randn_like(expected[index]) for index in indices)
    want = torch.autograd.grad(
        tuple(expected[index] for index in indices), (ref_A, ref_b), weights
    )
    got = torch.autograd.grad(
        tuple(actual[index] for index in indices),
        (A, b),
        tuple(weight.to(device=A.device, dtype=dtype) for weight in weights),
    )
    for result, reference in zip(got, want):
        utils.gems_assert_close(result, reference, dtype, atol=_atol(dtype))
