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

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.linalg_polar import (
    _check_out,
    _copy_kernel,
    _polar_postprocess_kernel,
    _validate_input,
    linalg_polar_backward,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Mix-mode (cube + 2x vector sub-block) kernels on Ascend overflow at >=32,768 blocks.
_ASCEND_MAX_GRID = 16384


@libentry()
@triton.jit
def _polar_jacobi_kernel(A, Up, S, V, M, N, SWEEPS, R: tl.constexpr, C: tl.constexpr):
    # Stack [A; I] so that the same right rotations accumulate B = A V and V.
    # Keep the entire small matrix live across rotations to avoid rereading
    # recently written columns from global memory.
    batch = tl.program_id(0)
    r = tl.arange(0, R)
    j = tl.arange(0, C)
    row = r[:, None]
    col = j[None, :]
    offsets = batch * M * N + row * N + col
    mask = (row < M) & (col < N)
    a = tl.load(A + offsets, mask, other=0.0)
    scale = tl.max(tl.max(tl.abs(a), 1), 0)
    scale = tl.where(scale > 0.0, scale, 1.0)
    eye = ((row - M == col) & (col < N)).to(tl.float32)
    work = a / scale + eye
    for sweep in range(SWEEPS):
        for p in range(N - 1):
            for q in range(p + 1, N):
                x = tl.sum(tl.where(col == p, work, 0.0), 1)
                y = tl.sum(tl.where(col == q, work, 0.0), 1)
                xx = tl.sum(tl.where(r < M, x * x, 0.0), 0)
                yy = tl.sum(tl.where(r < M, y * y, 0.0), 0)
                xy = tl.sum(tl.where(r < M, x * y, 0.0), 0)
                rotate = tl.abs(xy) > 1.0e-7 * tl.sqrt(xx * yy)
                tau = (yy - xx) / tl.where(rotate, 2.0 * xy, 1.0)
                sign = tl.where(tau < 0.0, -1.0, 1.0)
                t = sign / (tl.abs(tau) + tl.sqrt(1.0 + tau * tau))
                t = tl.where(rotate, t, 0.0)
                c = 1.0 / tl.sqrt(1.0 + t * t)
                s = t * c
                work = tl.where(col == p, (c * x - s * y)[:, None], work)
                work = tl.where(col == q, (s * x + c * y)[:, None], work)

    norms = tl.sqrt(tl.sum(tl.where(mask, work * work, 0.0), 0))
    up = work / tl.where(norms > 0.0, norms, 1.0)[None, :]
    tl.store(Up + offsets, up, mask)
    tl.store(S + batch * N + j, norms * scale, j < N)
    v_offsets = batch * N * N + (row - M) * N + col
    tl.store(V + v_offsets, work, (row >= M) & (row < M + N) & (col < N))


def _polar(A):
    _validate_input(A)
    m, n = A.shape[-2:]
    # Limit the resident augmented matrix to 64 x 32 floats and use the
    # fused small-matrix VJP, which supports up to 32 rows.
    if A.numel() and m > 32:
        raise NotImplementedError("Ascend linalg_polar supports up to 32 rows")

    U = torch.empty_like(A, memory_format=torch.contiguous_format)
    H = torch.empty((*A.shape[:-2], n, n), device=A.device, dtype=A.dtype)
    S = torch.empty((*A.shape[:-2], n), device=A.device, dtype=A.dtype)
    V = torch.empty_like(H)
    if A.numel() == 0:
        return U, H, S, V

    A_flat = A.contiguous().reshape(-1, m, n)
    total_batch = A_flat.shape[0]
    up = torch.empty_like(U)
    up_flat = up.reshape(total_batch, m, n)
    U_flat = U.reshape(total_batch, m, n)
    H_flat = H.reshape(total_batch, n, n)
    S_flat = S.reshape(total_batch, n)
    V_flat = V.reshape(total_batch, n, n)
    # The postprocess kernel loads both factors with a shared row index.
    block = max(16, triton.next_power_of_2(m))
    r_block = triton.next_power_of_2(m + n)
    c_block = max(2, triton.next_power_of_2(n))
    with torch_device_fn.device(A.device):
        for start in range(0, total_batch, _ASCEND_MAX_GRID):
            end = min(start + _ASCEND_MAX_GRID, total_batch)
            grid = (end - start,)
            # Pad single columns as well: Ascend needs a non-unit reduction axis.
            _polar_jacobi_kernel[grid](
                A_flat[start:end],
                up_flat[start:end],
                S_flat[start:end],
                V_flat[start:end],
                m,
                n,
                10,
                R=r_block,
                C=c_block,
            )
            _polar_postprocess_kernel[grid](
                up_flat[start:end],
                S_flat[start:end],
                V_flat[start:end],
                U_flat[start:end],
                H_flat[start:end],
                m,
                n,
                BLOCK_M=block,
                BLOCK_N=block,
            )
    return U, H, S, V


class _PolarFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A):
        U, H, S, V = _polar(A)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(A, U, S, V)
        return U, H

    @staticmethod
    def backward(ctx, grad_U, grad_H):
        return linalg_polar_backward(*ctx.saved_tensors, grad_U, grad_H)


def linalg_polar(A):
    logger.debug("GEMS_ASCEND LINALG_POLAR")
    return _PolarFunction.apply(A)


def linalg_polar_out(A, *, U, H):
    logger.debug("GEMS_ASCEND LINALG_POLAR_OUT")
    _check_out(A, U, "U")
    _check_out(A, H, "H")
    u, h, _, _ = _polar(A)
    for out, value in ((U, u), (H, h)):
        if out.shape != value.shape:
            out.resize_(value.shape)
        if value.numel():
            _copy_kernel(value, out0=out)
    return U, H
