"""Triton implementation of torch.logdet semantics (log|det| with NaN on negative
determinant and -inf on singular matrices, matching the MUSA device reference).

One program owns one n x n matrix; the matrix lives in a register tile and is
factorized with Gaussian elimination in row order
    log|det A| = sum_k log|u_kk|
and the product of the diagonal signs gives the sign of det, which the reference
reports as NaN.

The elimination is written to minimize cross-lane work: the multiplier column is
extracted with an in-lane reduction along the last axis, and the pivot row is the
only broadcast that needs a cross-lane reduction per step.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_REGISTER_TILE_LIMIT = 32

# The per-elimination-step cost is a dependent chain of vector ops plus one
# cross-lane pivot-row broadcast, so the best warp count depends on how the tile
# splits over lanes for a given n.  Let the autotuner decide per matrix size.
_AUTOTUNE_CONFIGS = [
    triton.Config({}, num_warps=1),
    triton.Config({}, num_warps=2),
    triton.Config({}, num_warps=4),
]


@triton.autotune(configs=_AUTOTUNE_CONFIGS, key=["N"])
@triton.jit
def _logdet_kernel(
    inp_ptr,
    out_ptr,
    sb,
    sm,
    sn,
    N: tl.constexpr,
    BN: tl.constexpr,
):
    pid = tl.program_id(0)
    r = tl.arange(0, BN)
    c = tl.arange(0, BN)

    live = (r[:, None] < N) & (c[None, :] < N)
    ptr = inp_ptr + pid * sb + r[:, None] * sm + c[None, :] * sn
    work = tl.load(ptr, mask=live, other=0.0)

    sing = tl.zeros((), dtype=tl.int32)

    for k in tl.static_range(N):
        # pivot row k (broadcast along columns needs one cross-lane reduction)
        rowk = tl.sum(tl.where((r == k)[:, None], work, 0.0), axis=0)
        if k < N - 1:
            # multiplier column k stays in-lane, and it also carries the pivot:
            # reading the pivot from it keeps the reciprocal off the cross-lane
            # pivot-row broadcast path
            colk = tl.sum(tl.where(c[None, :] == k, work, 0.0), axis=1)
            pivot = tl.sum(tl.where(r == k, colk, 0.0), axis=0)
            sing = sing + (pivot == 0.0).to(tl.int32)
            # an exactly zero pivot is already flagged through `sing`, and the
            # result is forced to -inf, so the division needs no guard
            mul = colk * (1.0 / pivot)
            # rank-1 update on rows below k; columns <= k are dead afterwards
            work = tl.where((r > k)[:, None], work - mul[:, None] * rowk[None, :], work)
        else:
            pivot = tl.sum(tl.where(c == k, rowk, 0.0), axis=0)
            sing = sing + (pivot == 0.0).to(tl.int32)

    diag = tl.sum(tl.where(r[:, None] == c[None, :], work, 0.0), axis=1)
    valid = r < N
    sing = sing + tl.sum(((diag == 0.0) & valid).to(tl.int32), axis=0)
    negc = tl.sum(((diag < 0.0) & valid).to(tl.int32), axis=0)
    logabs = tl.sum(tl.where(valid, tl.log(tl.abs(diag)), 0.0), axis=0)

    res = tl.where(negc % 2 != 0, float("nan"), logabs)
    res = tl.where(sing > 0, -float("inf"), res)
    tl.store(out_ptr + pid, res)


def run(inp):
    logger.debug("GEMS_MTHREADS LOGDET")
    if inp.dim() < 2 or inp.shape[-1] != inp.shape[-2]:
        raise RuntimeError("logdet: input must be batches of square matrices")
    if inp.is_complex():
        raise RuntimeError("logdet: complex inputs are not supported by this kernel")
    if inp.requires_grad:
        raise RuntimeError("logdet: autograd is not supported by this kernel")
    if inp.dtype is not torch.float32:
        raise RuntimeError(f"logdet: unsupported dtype {inp.dtype}")

    n = inp.shape[-1]
    batch_shape = inp.shape[:-2]
    bc = 1
    for s in batch_shape:
        bc *= s

    if n == 0:
        return torch.zeros(batch_shape, dtype=inp.dtype, device=inp.device)
    if bc == 0:
        return torch.empty(batch_shape, dtype=inp.dtype, device=inp.device)
    if n > _REGISTER_TILE_LIMIT:
        raise RuntimeError(
            f"logdet: matrices of size {n} are not supported by the Triton kernel"
        )

    dim = inp.dim()
    sm = inp.stride(-2)
    sn = inp.stride(-1)
    sb = inp.stride(-3) if dim > 2 else 0
    if dim > 3:
        st = inp.stride()
        sh = inp.shape
        for i in range(dim - 3):
            if st[i] != st[i + 1] * sh[i + 1]:
                inp = inp.contiguous()
                sm = inp.stride(-2)
                sn = inp.stride(-1)
                sb = inp.stride(-3)
                break

    bn = max(2, triton.next_power_of_2(n))
    out = torch.empty(bc, dtype=inp.dtype, device=inp.device)
    _logdet_kernel[(bc,)](inp, out, sb, sm, sn, n, bn)
    return out.view(batch_shape)


logdet = run
