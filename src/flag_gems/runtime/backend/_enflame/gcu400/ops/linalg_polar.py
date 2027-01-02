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

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.bmm import bmm
from flag_gems.ops.mm import mm
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._enflame.gcu400.ops.svd import svd
from flag_gems.utils import libentry, pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(is_tensor=[True, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def _scale_rows_kernel(value, scale):
    return value * scale


@pointwise_dynamic(is_tensor=[True, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def _symmetrize_kernel(value, transposed):
    return 0.5 * (value + transposed)


@pointwise_dynamic(is_tensor=[True], promotion_methods=[(0, "DEFAULT")])
@triton.jit
def _copy_kernel(value):
    return value


@pointwise_dynamic(is_tensor=[True], promotion_methods=[(0, "DEFAULT")])
@triton.jit
def _reciprocal_kernel(value):
    return 1.0 / value


@pointwise_dynamic(is_tensor=[True, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def _subtract_kernel(value, other):
    return value - other


@pointwise_dynamic(is_tensor=[True, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def _add_scaled_kernel(value, other):
    return value + 2.0 * other


@pointwise_dynamic(
    is_tensor=[True, True, True], promotion_methods=[(0, 1, 2, "DEFAULT")]
)
@triton.jit
def _sylvester_scale_kernel(value, row_scale, col_scale):
    return value / (row_scale + col_scale)


@libentry()
@triton.jit
def _polar_postprocess_kernel(
    Up,
    S,
    V,
    U,
    H,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    batch = tl.program_id(0).to(tl.int64)
    rows = tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)

    Up += batch * M * N
    S += batch * N
    V += batch * N * N
    U += batch * M * N
    H += batch * N * N

    up = tl.load(
        Up + rows[:, None] * N + cols[None, :],
        (rows[:, None] < M) & (cols[None, :] < N),
        other=0.0,
    )
    v = tl.load(
        V + rows[:, None] * N + cols[None, :],
        (rows[:, None] < N) & (cols[None, :] < N),
        other=0.0,
    )
    singular_values = tl.load(S + cols, cols < N, other=0.0)

    polar_u = tl.dot(up, tl.trans(v), allow_tf32=False)
    polar_h = tl.dot(v * singular_values[None, :], tl.trans(v), allow_tf32=False)

    tl.store(
        U + rows[:, None] * N + cols[None, :],
        polar_u,
        (rows[:, None] < M) & (cols[None, :] < N),
    )
    tl.store(
        H + rows[:, None] * N + cols[None, :],
        polar_h,
        (rows[:, None] < N) & (cols[None, :] < N),
    )


@libentry()
@triton.jit
def _polar_backward_kernel(
    U,
    GradU,
    GradH,
    V,
    S,
    Out,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    batch = tl.program_id(0).to(tl.int64)
    rows = tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)

    left_mask = rows[:, None] < M
    right_mask = cols[None, :] < N
    matrix_mask = left_mask & right_mask
    left_offsets = rows[:, None] * N + cols[None, :]

    a_offsets = batch * M * N + left_offsets
    u = tl.load(U + a_offsets, matrix_mask, other=0.0)
    grad_u = tl.load(GradU + a_offsets, matrix_mask, other=0.0)

    square_mask = (cols[:, None] < N) & (cols[None, :] < N)
    square_offsets = batch * N * N + cols[:, None] * N + cols[None, :]
    grad_h = tl.load(GradH + square_offsets, square_mask, other=0.0)
    v = tl.load(V + square_offsets, square_mask, other=0.0)
    singular_values = tl.load(S + batch * N + cols, cols < N, other=0.0)

    inv_s = 1.0 / tl.where(cols < N, singular_values, 1.0)
    h_inv = tl.dot(v * inv_s[None, :], tl.trans(v), allow_tf32=False)
    ut_gradu = tl.dot(tl.trans(u), grad_u, allow_tf32=False)
    q = tl.dot(tl.trans(v), tl.dot(ut_gradu, v, allow_tf32=False), allow_tf32=False)
    eh = tl.dot(tl.trans(v), tl.dot(grad_h, v, allow_tf32=False), allow_tf32=False)
    denominator = tl.where(
        square_mask, singular_values[:, None] + singular_values[None, :], 1.0
    )
    scale = tl.where(square_mask, singular_values[:, None] / denominator, 0.0)
    zw = (q - tl.trans(q)) / denominator + scale * (eh + tl.trans(eh))
    orth = grad_u - tl.dot(u, ut_gradu, allow_tf32=False)
    grad_a = tl.dot(orth, h_inv, allow_tf32=False) + tl.dot(
        u,
        tl.dot(
            v,
            tl.dot(zw, tl.trans(v), allow_tf32=False),
            allow_tf32=False,
        ),
        allow_tf32=False,
    )
    tl.store(Out + a_offsets, grad_a, matrix_mask)


def _batched_matmul(left, right):
    if left.ndim == 2:
        return mm(left, right)

    batch_shape = left.shape[:-2]
    batch = math.prod(batch_shape)
    if batch == 0:
        return torch.empty(
            (*batch_shape, left.shape[-2], right.shape[-1]),
            dtype=left.dtype,
            device=left.device,
        )

    left_3d = left.reshape(batch, left.shape[-2], left.shape[-1])
    right_3d = right.reshape(batch, right.shape[-2], right.shape[-1])
    result = bmm(left_3d, right_3d)
    return result.reshape(*batch_shape, left.shape[-2], right.shape[-1])


def _validate_input(A):
    if A.ndim < 2:
        raise RuntimeError(
            "linalg.polar: The input tensor A must have at least 2 dimensions."
        )
    if A.shape[-2] < A.shape[-1]:
        raise RuntimeError(
            "linalg.polar: input must have at least as many rows as columns, "
            f"but got {A.shape[-2]} by {A.shape[-1]} matrices"
        )
    if A.dtype != torch.float32:
        raise TypeError(f"linalg_polar only supports float32 input, got {A.dtype}")


def _check_out(A, out, name):
    if out.dtype != A.dtype:
        raise RuntimeError(
            f"Expected out tensor {name} to have dtype {A.dtype}, got {out.dtype}"
        )
    if out.device != A.device:
        raise RuntimeError(
            f"Expected out tensor {name} to be on {A.device}, got {out.device}"
        )


def _with_factors(U, H, S, V, return_factors):
    if return_factors:
        return U, H, S, V
    return U, H


def _linalg_polar_impl(A, out_U=None, out_H=None, return_factors=False):
    _validate_input(A)
    m = A.shape[-2]
    n = A.shape[-1]
    U_shape = A.shape
    H_shape = (*A.shape[:-2], n, n)

    if out_U is not None:
        _check_out(A, out_U, "U")
        _check_out(A, out_H, "H")
        if out_U.shape != U_shape:
            out_U.resize_(U_shape)
        if out_H.shape != H_shape:
            out_H.resize_(H_shape)

    if A.numel() == 0:
        U = out_U
        H = out_H
        if U is None:
            U = torch.empty_like(A, memory_format=torch.contiguous_format)
            H = torch.empty(H_shape, dtype=A.dtype, device=A.device)
        S = torch.empty((*A.shape[:-2], n), dtype=A.dtype, device=A.device)
        V = torch.empty(H_shape, dtype=A.dtype, device=A.device)
        return _with_factors(U, H, S, V, return_factors)

    # A = Up @ diag(S) @ Vh, hence the right polar decomposition is
    # U = Up @ Vh and H = Vh^H @ diag(S) @ Vh.
    Up, S, V = svd(A, some=True, compute_uv=True)
    if m <= 16 and n <= 16:
        direct_out = (
            out_U is not None and out_U.is_contiguous() and out_H.is_contiguous()
        )
        U = (
            out_U
            if direct_out
            else torch.empty(U_shape, dtype=A.dtype, device=A.device)
        )
        H = (
            out_H
            if direct_out
            else torch.empty(H_shape, dtype=A.dtype, device=A.device)
        )
        batch = math.prod(A.shape[:-2]) if A.ndim > 2 else 1
        with torch_device_fn.device(A.device):
            _polar_postprocess_kernel[(batch,)](
                Up.contiguous(),
                S.contiguous(),
                V.contiguous(),
                U,
                H,
                m,
                n,
                BLOCK_M=max(16, triton.next_power_of_2(m)),
                BLOCK_N=16,
            )
        if out_U is not None and not direct_out:
            _copy_kernel(U, out0=out_U)
            _copy_kernel(H, out0=out_H)
            return _with_factors(out_U, out_H, S, V, return_factors)
        return _with_factors(U, H, S, V, return_factors)

    Vh = V.mH
    U = _batched_matmul(Up, Vh)
    scaled_Vh = _scale_rows_kernel(Vh, S.unsqueeze(-1))
    H = _batched_matmul(V, scaled_Vh)
    H = _symmetrize_kernel(H, H.mT)
    if out_U is not None:
        _copy_kernel(U, out0=out_U)
        _copy_kernel(H, out0=out_H)
        return _with_factors(out_U, out_H, S, V, return_factors)
    return _with_factors(U.contiguous(), H.contiguous(), S, V, return_factors)


def linalg_polar_backward(A, U, S, V, grad_U, grad_H):
    logger.debug("GEMS_ENFLAME_GCU400 LINALG_POLAR_BACKWARD")
    if A.numel() == 0 or A.shape[-1] == 0:
        return torch.empty_like(A, memory_format=torch.contiguous_format)

    if grad_U is None:
        grad_U = torch.zeros_like(U)
    if grad_H is None:
        grad_H = torch.zeros(
            (*A.shape[:-2], A.shape[-1], A.shape[-1]),
            dtype=A.dtype,
            device=A.device,
        )

    m = A.shape[-2]
    n = A.shape[-1]
    if m <= 32 and n <= 32:
        return _linalg_polar_backward_fused(A, U, S, V, grad_U, grad_H)
    return _linalg_polar_backward_composed(A, U, S, V, grad_U, grad_H)


def _linalg_polar_backward_fused(A, U, S, V, grad_U, grad_H):
    m = A.shape[-2]
    n = A.shape[-1]
    batch = math.prod(A.shape[:-2]) if A.ndim > 2 else 1
    out = torch.empty_like(A, memory_format=torch.contiguous_format)
    with torch_device_fn.device(A.device):
        _polar_backward_kernel[(batch,)](
            U.contiguous(),
            grad_U.contiguous(),
            grad_H.contiguous(),
            V.contiguous(),
            S.contiguous(),
            out,
            m,
            n,
            BLOCK_M=max(16, triton.next_power_of_2(m)),
            BLOCK_N=max(16, triton.next_power_of_2(n)),
        )
    return out


def _linalg_polar_backward_composed(A, U, S, V, grad_U, grad_H):
    S_row = S.unsqueeze(-1)
    S_col = S.unsqueeze(-2)
    inv_S = _reciprocal_kernel(S)

    H_inv = _batched_matmul(_scale_rows_kernel(V, inv_S.unsqueeze(-2)), V.mH)
    M = _batched_matmul(_batched_matmul(U.mH, grad_U), H_inv)
    residual = _subtract_kernel(grad_H, M)
    basis_residual = _batched_matmul(
        _batched_matmul(V.mH, _symmetrize_kernel(residual, residual.mT)), V
    )
    basis_Z = _sylvester_scale_kernel(basis_residual, S_row, S_col)
    Z = _batched_matmul(_batched_matmul(V, basis_Z), V.mH)
    grad_A = _add_scaled_kernel(_batched_matmul(grad_U, H_inv), _batched_matmul(A, Z))
    return grad_A


class LinalgPolarFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, A):
        U, H, S, V = _linalg_polar_impl(A, return_factors=True)
        ctx.save_for_backward(A, U, S, V)
        return U, H

    @staticmethod
    def backward(ctx, grad_U, grad_H):
        A, U, S, V = ctx.saved_tensors
        return linalg_polar_backward(A, U, S, V, grad_U, grad_H)


def linalg_polar(A):
    logger.debug("GEMS_ENFLAME_GCU400 LINALG_POLAR")
    return LinalgPolarFunction.apply(A)


def linalg_polar_out(A, *, U, H):
    logger.debug("GEMS_ENFLAME_GCU400 LINALG_POLAR_OUT")
    return _linalg_polar_impl(A, U, H)
