import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import get_device_properties, libentry
from flag_gems.utils import triton_lang_extension as tle

logger = logging.getLogger(__name__)

_ASCEND_MAX_GRID_BLOCKS = 40


def _physical_cores():
    # Grid size for the batched LU launch: one program per physical core,
    # read from the device instead of assuming one fixed number for every
    # 910B/910C member. The kernel walks the remaining tiles itself, so a
    # single launch covers any batch size while the grid stays at the core
    # count.
    props = get_device_properties()
    cores = getattr(props, "multi_processor_count", None) if props is not None else None
    return cores or _ASCEND_MAX_GRID_BLOCKS


@triton.jit
def _reduce_mul(a, b):
    return a * b


@libentry()
@triton.jit
def _det_blocked_kernel(
    A,
    out,
    N,
    BLOCK: tl.constexpr,
):
    pid = tle.program_id(0)
    base = pid * N * N
    swap_count = tl.zeros((), dtype=tl.int32)

    for k in range(N):
        best_val = tl.full((), -1.0, dtype=A.dtype.element_ty)
        best_row = tl.full((), k, dtype=tl.int32)
        for i0 in range(k, N, BLOCK):
            rows = i0 + tl.arange(0, BLOCK)
            col = tl.load(A + base + rows * N + k, mask=rows < N, other=0.0)
            abs_col = tl.where((rows >= k) & (rows < N), tl.abs(col), -1.0)
            tile_max = tl.max(abs_col, axis=0)
            tile_row = tl.min(tl.where(abs_col == tile_max, rows, N), axis=0)
            is_better = tile_max > best_val
            best_row = tl.where(is_better, tile_row, best_row)
            best_val = tl.where(is_better, tile_max, best_val)

        for j0 in range(k, N, BLOCK):
            cols = j0 + tl.arange(0, BLOCK)
            cmask = cols < N
            row_k = tl.load(A + base + k * N + cols, mask=cmask, other=0.0)
            row_p = tl.load(A + base + best_row * N + cols, mask=cmask, other=0.0)
            tl.store(A + base + k * N + cols, row_p, mask=cmask)
            tl.store(A + base + best_row * N + cols, row_k, mask=cmask)
        swap_count = tl.where(best_row != k, swap_count + 1, swap_count)

        tl.debug_barrier()

        pivot = tl.load(A + base + k * N + k)
        safe_pivot = tl.where(pivot == 0.0, 1.0, pivot)

        for i0 in range(k + 1, N, BLOCK):
            rows = i0 + tl.arange(0, BLOCK)
            rmask = rows < N
            col = tl.load(A + base + rows * N + k, mask=rmask, other=0.0)
            tl.store(A + base + rows * N + k, col / safe_pivot, mask=rmask)

        tl.debug_barrier()

        for i0 in range(k + 1, N, BLOCK):
            rows = i0 + tl.arange(0, BLOCK)
            rmask = rows < N
            l_col = tl.load(A + base + rows * N + k, mask=rmask, other=0.0)
            for j0 in range(k + 1, N, BLOCK):
                cols = j0 + tl.arange(0, BLOCK)
                cmask = cols < N
                u_row = tl.load(A + base + k * N + cols, mask=cmask, other=0.0)
                tmask = rmask[:, None] & cmask[None, :]
                tile = tl.load(
                    A + base + rows[:, None] * N + cols[None, :], mask=tmask, other=0.0
                )
                tile = tile - l_col[:, None] * u_row[None, :]
                tl.store(A + base + rows[:, None] * N + cols[None, :], tile, mask=tmask)

        tl.debug_barrier()

    det = tl.full((), 1.0, dtype=A.dtype.element_ty)
    for i0 in range(0, N, BLOCK):
        d = i0 + tl.arange(0, BLOCK)
        diag = tl.load(A + base + d * N + d, mask=d < N, other=1.0)
        det = det * tl.reduce(diag, 0, combine_fn=_reduce_mul)
    det = tl.where(swap_count % 2 == 0, det, -det)
    tl.store(out + pid, det)


@triton.jit
def _det_batch_kernel(A, out, n_batch, n_iter, N: tl.constexpr, BM: tl.constexpr):
    # Persistent grid: the host launches one program per physical core and
    # each program walks the batch a tile of BM matrices at a time, striding
    # by grid_size * BM. A single launch therefore covers any batch size and
    # the grid never grows past the core count. LU with partial pivoting runs
    # on a (BM, N, N) tile; the batch axis is what fills Ascend's vectors,
    # since a per-matrix program leaves most lanes idle on small N (a 4x4
    # tile is 16 lanes). Masks are built from float index tiles on purpose:
    # a tl.where driven by an *integer* comparison compiles to a path ~10x
    # slower here (measured 68.9us vs 11.0us per 16 iterations of the same
    # loop).
    pid = tl.program_id(0)
    stride = tl.num_programs(0) * BM
    r = tl.arange(0, N)
    c = tl.arange(0, N)
    rf = r.to(tl.float32)
    cf = c.to(tl.float32)
    cidx = cf[None, None, :] + rf[None, :, None] * 0.0
    ridx = rf[None, :, None] + cf[None, None, :] * 0.0

    for m0 in range(pid * BM, n_batch, stride):
        mats = m0 + tl.arange(0, BM)
        bmask = mats < n_batch
        offs = mats[:, None, None] * (N * N) + r[None, :, None] * N + c[None, None, :]
        work = tl.load(A + offs, mask=bmask[:, None, None], other=0.0)
        parity = tl.zeros((BM,), dtype=tl.int32)

        for k in range(n_iter):
            kf = k.to(tl.float32)
            cm = cidx == kf
            col = tl.sum(work * cm.to(tl.float32), axis=2)  # (BM, N)
            abs_col = tl.abs(col)
            abs_col = tl.where(rf[None, :] >= kf, abs_col, -1.0)
            pval = tl.max(abs_col, axis=1)  # (BM,)
            prow = tl.max(tl.where(abs_col == pval[:, None], rf[None, :], -1.0), axis=1)
            # The int round-trip is not dead code: without it BiShengHIR picks
            # a different tiling for the 4x4 shapes (3x slower, and BM=64
            # fails to lower with a UB overflow).
            pf = prow.to(tl.int32).to(tl.float32)

            rk = ridx == kf
            rkf = rk.to(tl.float32)
            row_k = tl.sum(work * rkf, axis=1)  # (BM, N)
            pm = ridx == pf[:, None, None]
            pmf = pm.to(tl.float32)
            row_p = tl.sum(work * pmf, axis=1)  # (BM, N)
            work = work + (row_p[:, None, :] - work) * rkf
            work = work + (row_k[:, None, :] - work) * pmf
            parity = tl.where(prow != kf, parity + 1, parity)

            # multipliers and the pivot must come from the post-swap column
            col = tl.sum(work * cm.to(tl.float32), axis=2)
            pivot = tl.sum(col * (rf[None, :] == kf).to(tl.float32), axis=1)
            safe = tl.where(pivot == 0.0, 1.0, pivot)
            mult = (col / safe[:, None]) * (rf[None, :] > kf).to(tl.float32)
            cmk = cm & (ridx > kf)
            work = work + (mult[:, :, None] - work) * cmk.to(tl.float32)

            umask = (ridx > kf) & (cidx > kf)
            work = work - mult[:, :, None] * row_p[:, None, :] * umask.to(tl.float32)

        diag = tl.sum(work * (ridx == cidx).to(tl.float32), axis=2)
        det = tl.reduce(diag, 1, combine_fn=_reduce_mul)
        det = tl.where(parity % 2 == 0, det, -det)
        tl.store(out + mats, det, mask=bmask)


def _batch_block(n, batch_count, num_cores):
    # Measured optima on the benchmark shapes: 1-8K lanes per program is enough
    # to fill the vector units, and the largest tile that still lowers is 8K
    # lanes for N <= 32 (N=64 only affords 4K). Matrices per program are also
    # capped at 32; wider tiles hit BiShengHIR UB overflows on some shapes.
    # `num_cores` is the wave target: one tile per program per walk step.
    lanes = 8192 if n <= 32 else 4096
    by_lanes = max(1, lanes // (n * n))
    by_batch = triton.next_power_of_2(max(1, batch_count // num_cores))
    return min(by_lanes, by_batch, 32)


def linalg_det(A):
    logger.debug("GEMS_ASCEND LINALG_DET")
    return _linalg_det_impl(A)


def linalg_det_out(A, *, out=None):
    logger.debug("GEMS_ASCEND LINALG_DET_OUT")
    if out is None:
        raise TypeError("linalg_det(): out must be provided for out variant")
    if out.dtype != A.dtype:
        raise RuntimeError(
            f"linalg_det: dtype of out ({out.dtype}) does not match "
            f"dtype of input ({A.dtype})"
        )
    if out.device != A.device:
        raise RuntimeError(
            f"linalg_det: device of out ({out.device}) does not match "
            f"device of input ({A.device})"
        )
    if out.shape != A.shape[:-2]:
        raise RuntimeError(
            f"linalg_det: shape of out {tuple(out.shape)} does not match "
            f"expected shape {tuple(A.shape[:-2])}"
        )
    out.copy_(_linalg_det_impl(A))
    return out


def _linalg_det_impl(A):
    if A.dtype != torch.float32:
        raise NotImplementedError(
            f"FlagGems linalg_det on Ascend currently supports float32 only, "
            f"got {A.dtype}"
        )

    if A.dim() < 2:
        raise ValueError(
            f"linalg_det: input tensor must be at least 2D, got {A.dim()}D"
        )

    m, n = A.shape[-2], A.shape[-1]
    if m != n:
        raise ValueError(
            f"linalg_det: input tensor must be a square matrix, got {m}x{n}"
        )

    batch_shape = A.shape[:-2]
    if n == 0:
        return torch.ones(batch_shape, dtype=A.dtype, device=A.device)

    batch_count = math.prod(batch_shape)
    if batch_count == 0:
        return torch.empty(batch_shape, dtype=A.dtype, device=A.device)

    A_work = A.clone(memory_format=torch.contiguous_format).reshape(batch_count, n, n)
    out = torch.empty(batch_count, dtype=A.dtype, device=A.device)

    is_pow2 = n & (n - 1) == 0
    with torch_device_fn.device(A.device):
        if 1 < n <= 64 and is_pow2:
            num_cores = _physical_cores()
            block = _batch_block(n, batch_count, num_cores)
            _det_batch_kernel[(num_cores,)](
                A_work,
                out,
                batch_count,
                n,
                N=n,
                BM=block,
                num_warps=8,
                num_stages=1,
            )
        else:
            for b_start in range(0, batch_count, _ASCEND_MAX_GRID_BLOCKS):
                chunk = min(_ASCEND_MAX_GRID_BLOCKS, batch_count - b_start)
                _det_blocked_kernel[(chunk,)](
                    A_work[b_start:], out[b_start:], n, BLOCK=64
                )

    return out.reshape(batch_shape)
