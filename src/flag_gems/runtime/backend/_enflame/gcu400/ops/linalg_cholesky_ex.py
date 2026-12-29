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

"""Triton implementation of ``aten.linalg_cholesky_ex`` (batched Cholesky).

The aten reference returns ``(L, info)``:

* ``L``  -- the requested triangular factor with the unused triangle zeroed,
* ``info`` -- int32 tensor with one entry per matrix (0 on success).

Only one triangle of the input is read (lower when ``upper=False``, upper when
``upper=True``); that triangle is mirrored to form the Hermitian work matrix.

The whole ``BLOCK_N x BLOCK_N`` tile stays register-resident inside one program
per matrix and is factored with an unblocked right-looking Cholesky using
rank-1 updates.  Every floating point operation that contributes to the
returned factor happens inside the Triton kernel; the host wrapper only
allocates outputs, computes a few scalars and launches the kernel.
"""

import logging
import sys

import torch
import triton
import triton.language as tl

import flag_gems

logger = logging.getLogger(__name__)


@triton.jit
def _cholesky_ex_kernel(
    A_ptr,
    Out_ptr,
    Info_ptr,
    N,
    NUM,
    s0,
    s1,
    s2,
    o0,
    o1,
    o2,
    UPPER: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NSTEPS: tl.constexpr,
    IS64: tl.constexpr,
):
    pid = tl.program_id(0)
    r = tl.arange(0, BLOCK_N)
    ri = r[:, None]
    cj = r[None, :]
    valid = (ri < N) & (cj < N)

    # --- load one whole matrix, then mirror the requested triangle ---------
    x = tl.load(A_ptr + pid * s0 + ri * s1 + cj * s2, mask=valid, other=0.0)
    if IS64:
        W = x
    else:
        W = x.to(tl.float32)

    if UPPER:
        tri = tl.where(ri <= cj, W, 0.0)
    else:
        tri = tl.where(ri >= cj, W, 0.0)
    # symmetry: tri + tri^T would double the diagonal
    W = tri + tl.trans(tri) - tl.where(ri == cj, tri, 0.0)
    W = tl.where(valid, W, 0.0)

    # --- unblocked right-looking Cholesky (rank-1 updates) ------------------
    # Invariant: entering step j the tile holds
    #     W = A - sum_{k<j} L[:, k] L[:, k]^T
    # on the trailing (i>j, c>j) sub-block.  The trip count is the exact matrix
    # order, not the padded tile width: rows/columns >= N are zero and the store
    # is masked to the valid region, so the padded steps would be dead work on
    # the serial critical path.
    # ``info`` is the 1-based index of the first non-positive pivot, matching
    # ``aten::linalg_cholesky_ex``; 0 means the factorisation succeeded.
    info = 0
    for j in tl.static_range(NSTEPS):
        col = tl.sum(tl.where(cj == j, W, 0.0), axis=1)
        pivot = tl.sum(tl.where(r == j, col, 0.0))
        # A non-positive or non-finite pivot means the leading minor of order
        # j+1 is not positive definite.  Record the first such j and keep the
        # loop going: the trip count is a static range, and the trailing values
        # are discarded by the caller once info != 0.
        bad = (pivot <= 0.0) or (pivot != pivot)
        if bad and info == 0:
            info = j + 1
        scale = tl.sqrt(pivot)
        inv = 1.0 / scale
        col = tl.where(r > j, col * inv, 0.0)
        col = tl.where(r == j, scale, col)
        # column j now holds L[:, j] exactly (zeros above the diagonal)
        W = tl.where(cj == j, col[:, None], W)
        upd = col[:, None] * col[None, :]
        W = tl.where((ri > j) & (cj > j), W - upd, W)

    if UPPER:
        res = tl.trans(W)
    else:
        res = W

    tl.store(
        Out_ptr + pid * o0 + ri * o1 + cj * o2,
        res.to(Out_ptr.dtype.element_ty),
        mask=valid,
    )
    tl.store(Info_ptr + pid, info)


_MAX_N = 64


def _linalg_cholesky_ex_forward(self, upper=False, check_errors=False):
    # ``aten::linalg_cholesky_ex`` defaults both flags, so they default here as
    # well; otherwise ``torch.linalg.cholesky_ex(A)`` cannot bind.
    logger.debug("GEMS_ENFLAME_GCU400 LINALG_CHOLESKY_EX")
    a = self
    if a.dim() < 2:
        raise RuntimeError(
            "linalg.cholesky: The input tensor A must have at least 2 dimensions."
        )
    if a.shape[-1] != a.shape[-2]:
        raise RuntimeError(
            "linalg.cholesky: A must be batches of square matrices, but they are "
            "%d by %d matrices" % (a.shape[-2], a.shape[-1])
        )

    n = int(a.shape[-1])
    batch_shape = a.shape[:-2]

    # A zero-sized matrix is vacuously factorised; ATen returns empty outputs
    # rather than dividing by the zero matrix order.
    if n == 0 or a.numel() == 0:
        return torch.return_types.linalg_cholesky_ex(
            (
                torch.empty_like(a),
                torch.zeros(batch_shape, dtype=torch.int32, device=a.device),
            )
        )

    if n > _MAX_N:
        raise NotImplementedError("linalg_cholesky_ex kernel supports N <= 64")
    num = int(a.numel()) // (n * n)

    a2 = a.reshape(num, n, n)
    # GCU400 lowering: a masked 2D store whose row axis is the memory-fast
    # axis (transposed output layout, i.e. out stride(1) < stride(2)) is
    # miscompiled -- the tile is written in its register layout (row stride
    # = BLOCK_N, column stride = 1) instead of the given strides, which
    # misplaces every value and can write past the buffer end.  A load with
    # the same transposed runtime strides is fine, so keep the input as-is
    # and allocate the output contiguous (a plain factory allocation): the
    # store then keeps the standard column-fast order that every
    # contiguous case already exercises.
    out = torch.empty(batch_shape + (n, n), dtype=a.dtype, device=a.device)
    out2 = out.reshape(num, n, n)
    info = torch.empty(batch_shape, dtype=torch.int32, device=a.device)

    block_n = triton.next_power_of_2(n)
    _cholesky_ex_kernel[(num,)](
        a2,
        out2,
        info,
        n,
        num,
        a2.stride(0),
        a2.stride(1),
        a2.stride(2),
        out2.stride(0),
        out2.stride(1),
        out2.stride(2),
        UPPER=bool(upper),
        BLOCK_N=block_n,
        NSTEPS=n,
        IS64=bool(a.dtype == torch.float64),
        num_warps=1,
    )

    if check_errors:
        bad = flag_gems.nonzero(info.reshape(-1))
        if bad.numel() > 0:
            first = int(info.reshape(-1)[int(bad[0])])
            raise torch.linalg.LinAlgError(
                "linalg.cholesky_ex: The factorization could not be completed "
                "because the input is not positive-definite (the leading "
                "minor of order %d is not positive-definite)." % first
            )

    return torch.return_types.linalg_cholesky_ex((out, info))


class _CholeskyExBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, self, upper, check_errors):
        L, info = _linalg_cholesky_ex_forward(
            self, upper=upper, check_errors=check_errors
        )
        ctx.save_for_backward(L)
        ctx.upper = bool(upper)
        return L, info

    @staticmethod
    def backward(ctx, grad_L, grad_info):
        (L,) = ctx.saved_tensors
        if grad_L is None:
            return None, None, None
        # Resolve the shared backward per call so wrappers on the shared module apply.
        shared = sys.modules["flag_gems.ops.linalg_cholesky_ex"]
        return shared.linalg_cholesky_ex_backward(grad_L, L, ctx.upper), None, None


def linalg_cholesky_ex(self, upper=False, check_errors=False):
    logger.debug("GEMS_ENFLAME_GCU400 LINALG_CHOLESKY_EX")
    if torch.is_grad_enabled() and self.requires_grad and self.is_floating_point():
        return _CholeskyExBackward.apply(self, bool(upper), bool(check_errors))
    return _linalg_cholesky_ex_forward(self, upper=upper, check_errors=check_errors)


__all__ = ["linalg_cholesky_ex"]
