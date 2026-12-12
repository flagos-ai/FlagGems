"""Triton implementation of torch.linalg.inv_ex.

Resident per-matrix pivoted Gauss-Jordan elimination:
  one program owns the whole n x n matrix W together with the identity tile Nt.
  For k = 0 .. n-1: partial-pivot on |W[k:, k]|, swap rows k/p of both tiles,
  scale row k by 1/pivot, then eliminate column k from every other row.
  After n steps Nt holds A^{-1}.

The loop body is written to minimise (a) the number of cross-lane reductions and
(b) the number of full-tile passes per iteration:
  * the post-scale pivot column is rebuilt from `colk` instead of being reduced
    again (row-k scaling leaves every other row untouched);
  * the swap and the pivot-row scaling are folded into a single three-way select
    per tile, and the scaled pivot rows are the already-available `rowp * inv_d`
    / `nrowp * inv_d`;
  * the elimination updates need no row mask: `col[k]` is forced to 0, so row k
    of the rank-1 outer product is exactly zero and subtracting it is the
    identity.  `inv_d` is guarded against a zero pivot, so every value stays
    finite and the no-mask update is exact.

`info` reports the 1-based index of the first exactly-zero pivot.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Public alias of torch's linear-algebra error type (same class object as the
# private spelling), raised on singular input when check_errors=True.
_LIN_ALG_ERROR = getattr(torch.linalg, "LinAlgError", RuntimeError)

try:
    _RESULT_TYPE = torch.return_types.linalg_inv_ex
except Exception:  # pragma: no cover - very old torch
    _RESULT_TYPE = None


@triton.jit
def _gj_inv_body(
    A_ptr,
    Inv_ptr,
    Info_ptr,
    n,
    stride_ab,
    stride_am,
    stride_an,
    stride_ib,
    stride_im,
    stride_in,
    BLOCK_N: tl.constexpr,
    IS_F64: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_N)
    offs_n = tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < n) & (offs_n[None, :] < n)

    a_ptrs = (
        A_ptr
        + pid.to(tl.int64) * stride_ab
        + offs_m[:, None] * stride_am
        + offs_n[None, :] * stride_an
    )
    x = tl.load(a_ptrs, mask=mask, other=0.0)
    if IS_F64:
        W = x.to(tl.float64)
    else:
        W = x.to(tl.float32)
    Nt = tl.where(
        mask, tl.where(offs_m[:, None] == offs_n[None, :], 1.0, 0.0).to(W.dtype), 0.0
    )

    info_val = tl.zeros((1,), dtype=tl.int32)

    for k in range(0, n):
        # ---- pivot search on column k, restricted to rows [k, n) ----
        colk = tl.sum(tl.where(offs_n[None, :] == k, W, 0.0), axis=1)
        cand = tl.where((offs_m >= k) & (offs_m < n), tl.abs(colk), -1.0)
        p = tl.argmax(cand, axis=0, tie_break_left=True)

        # ---- extract the two rows involved in the swap from both tiles ----
        rowk = tl.sum(tl.where(offs_m[:, None] == k, W, 0.0), axis=0)
        rowp = tl.sum(tl.where(offs_m[:, None] == p, W, 0.0), axis=0)
        nrowk = tl.sum(tl.where(offs_m[:, None] == k, Nt, 0.0), axis=0)
        nrowp = tl.sum(tl.where(offs_m[:, None] == p, Nt, 0.0), axis=0)

        # ---- pivot value; it is finite by construction (see inv_d guard) ----
        d = tl.sum(tl.where(offs_n == k, rowp, 0.0), axis=0)
        # old row k's column-k entry: after the swap it sits on row p and is the
        # multiplier row p must be updated with.
        ck = tl.sum(tl.where(offs_m == k, colk, 0.0), axis=0)
        info_val = tl.where((d == 0.0) & (info_val == 0), k + 1, info_val)
        inv_d = 1.0 / tl.where(d == 0.0, 1.0, d)

        # ---- swap rows k/p and scale the (new) row k, in one select per tile ----
        rk = rowp * inv_d
        rn = nrowp * inv_d
        W = tl.where(
            offs_m[:, None] == k,
            rk[None, :],
            tl.where(offs_m[:, None] == p, rowk[None, :], W),
        )
        Nt = tl.where(
            offs_m[:, None] == k,
            rn[None, :],
            tl.where(offs_m[:, None] == p, nrowk[None, :], Nt),
        )

        # ---- eliminate column k from every other row ----
        # post-swap column k before row-k scaling: rows outside {k, p} keep their
        # `colk` value, row k is zeroed (its update must be the identity), and
        # post-swap row p carries old row k's column-k entry `ck`.
        col = tl.where(offs_m == k, 0.0, tl.where(offs_m == p, ck, colk))
        W = W - col[:, None] * rk[None, :]
        Nt = Nt - col[:, None] * rn[None, :]

    out_ptrs = (
        Inv_ptr
        + pid.to(tl.int64) * stride_ib
        + offs_m[:, None] * stride_im
        + offs_n[None, :] * stride_in
    )
    tl.store(out_ptrs, Nt.to(x.dtype), mask=mask)
    tl.store(Info_ptr + pid, tl.sum(info_val, axis=0))


@triton.jit
def _inv_kernel(
    A_ptr,
    Inv_ptr,
    Info_ptr,
    n,
    stride_ab,
    stride_am,
    stride_an,
    stride_ib,
    stride_im,
    stride_in,
    BLOCK_N: tl.constexpr,
    IS_F64: tl.constexpr,
):
    _gj_inv_body(
        A_ptr,
        Inv_ptr,
        Info_ptr,
        n,
        stride_ab,
        stride_am,
        stride_an,
        stride_ib,
        stride_im,
        stride_in,
        BLOCK_N,
        IS_F64,
    )


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=1),
        triton.Config({}, num_warps=2),
    ],
    key=["n"],
    warmup=20,
    rep=40,
)
@triton.jit
def _inv_kernel_tuned(
    A_ptr,
    Inv_ptr,
    Info_ptr,
    n,
    stride_ab,
    stride_am,
    stride_an,
    stride_ib,
    stride_im,
    stride_in,
    BLOCK_N: tl.constexpr,
    IS_F64: tl.constexpr,
):
    _gj_inv_body(
        A_ptr,
        Inv_ptr,
        Info_ptr,
        n,
        stride_ab,
        stride_am,
        stride_an,
        stride_ib,
        stride_im,
        stride_in,
        BLOCK_N,
        IS_F64,
    )


def _plain_num_warps(block_n):
    if block_n <= 2:
        return 1
    return 8


# (device name, BLOCK_N, dtype) -> num_warps.  Launch configuration only; no
# input-dependent state is retained, and the device family is part of the key so
# a C500 run can never reuse a C550 winner.
_launch_cache = {}
_dev_names = {}


def _device_name(idx):
    name = _dev_names.get(idx)
    if name is None:
        name = torch.cuda.get_device_name(idx)
        _dev_names[idx] = name
    return name


def _make_result(inverse, info):
    if _RESULT_TYPE is not None:
        return _RESULT_TYPE((inverse, info))
    return (inverse, info)


def linalg_inv_ex(A, check_errors=False, **kwargs):
    logger.debug("GEMS_METAX LINALG_INV_EX")
    if not isinstance(A, torch.Tensor):
        A = torch.as_tensor(A)
    if A.dim() < 2:
        raise ValueError("linalg.inv_ex: input must have at least 2 dimensions")
    n = int(A.shape[-1])
    if int(A.shape[-2]) != n:
        raise ValueError("linalg.inv_ex: input must be batches of square matrices")

    batch_shape = A.shape[:-2]
    inverse = torch.empty(A.shape, dtype=A.dtype, device=A.device)
    if n == 0 or A.numel() == 0:
        return _make_result(
            inverse, torch.zeros(batch_shape, dtype=torch.int32, device=A.device)
        )
    batch = A.numel() // (n * n)
    info = torch.empty(batch_shape, dtype=torch.int32, device=A.device)

    if A.dim() == 2:
        stride_ab, stride_am, stride_an = 0, A.stride(0), A.stride(1)
    elif A.is_contiguous():
        stride_ab, stride_am, stride_an = n * n, n, 1
    else:
        A3 = A.reshape(batch, n, n)
        stride_ab, stride_am, stride_an = A3.stride(0), A3.stride(1), A3.stride(2)
        A = A3
    # `inverse` is freshly allocated and therefore contiguous.
    stride_ib, stride_im, stride_in = n * n, n, 1

    block_n = triton.next_power_of_2(n)
    if block_n < 2:
        block_n = 2
    is_f64 = A.dtype == torch.float64
    args = (
        A,
        inverse,
        info,
        n,
        stride_ab,
        stride_am,
        stride_an,
        stride_ib,
        stride_im,
        stride_in,
    )

    tuned = 4 <= block_n <= 32
    key = (_device_name(A.get_device()), block_n, A.dtype) if tuned else None
    num_warps = _launch_cache.get(key) if tuned else _plain_num_warps(block_n)

    if num_warps is None:
        # First call for this (device, BLOCK_N, dtype): let autotune pick.
        _inv_kernel_tuned[(batch,)](*args, BLOCK_N=block_n, IS_F64=is_f64)
        cfg = getattr(_inv_kernel_tuned, "best_config", None)
        if cfg is not None:
            _launch_cache[key] = int(cfg.num_warps)
    else:
        _inv_kernel[(batch,)](
            *args, BLOCK_N=block_n, IS_F64=is_f64, num_warps=num_warps
        )

    if check_errors:
        bad = info[info != 0]
        if bad.numel() > 0:
            idx = int(bad.flatten()[0].item())
            raise _LIN_ALG_ERROR(
                "linalg.inv_ex: The diagonal element {} is zero, the inversion "
                "could not be completed because the input matrix is singular".format(
                    idx
                )
            )

    return _make_result(inverse, info)
