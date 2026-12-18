import logging

import torch
import triton
import triton.language as tl
from triton.runtime import driver

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .sum import sum as xpu_sum
from .zero import zero_

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(do_not_specialize=["ignore_index"])
def nll_loss_forward_kernel(
    inp_ptr,
    tgt_ptr,
    wgt_ptr,
    out_ptr,
    ignore_wgt_tgt_ptr,
    ignore_index,
    N,
    C,
    reduction: tl.constexpr = 1,
    BLOCK_N: tl.constexpr = 128,
    PADDED: tl.constexpr = False,
):
    pid_n = tl.program_id(0)
    offsets_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_n = offsets_n < N

    tgt = tl.load(tgt_ptr + offsets_n, mask=mask_n, other=0)
    assert (tgt == ignore_index) or (tgt >= 0 and tgt < C), "Invalid target value"
    ignore_mask = not (tgt == ignore_index) and mask_n

    if wgt_ptr is None:
        wgt_tgt = tl.where(ignore_mask, 1.0, 0.0)
    else:
        wgt_tgt = tl.load(wgt_ptr + tgt, mask=ignore_mask, other=0).to(tl.float32)

    inp_tgt_ptrs = inp_ptr + offsets_n * C + tgt
    inp_tgt = tl.load(inp_tgt_ptrs, mask=ignore_mask, other=0).to(tl.float32)
    out = inp_tgt * wgt_tgt * -1

    if PADDED:
        tl.store(out_ptr + offsets_n, out)
        tl.store(ignore_wgt_tgt_ptr + offsets_n, wgt_tgt)
    else:
        tl.store(out_ptr + offsets_n, out, mask=mask_n)
        if reduction != 0:
            tl.store(ignore_wgt_tgt_ptr + offsets_n, wgt_tgt, mask=mask_n)
        elif pid_n == 0:
            # reduction == 0 ('none'): the caller wants a `total_weight` scalar
            # and ATen's reference value there is always 0.  Emitting it from
            # this kernel keeps the caller off the device tensor-creation path
            # (a `torch.zeros([])` here re-enters the flag_gems `zeros`
            # override, paying a second Triton launch plus its host bookkeeping).
            tl.store(ignore_wgt_tgt_ptr, 0.0)


@libentry()
@triton.jit(do_not_specialize=["ignore_index"])
def nll_loss_forward_reduce_kernel(
    inp_ptr,
    tgt_ptr,
    wgt_ptr,
    out_ptr,
    total_wgt_ptr,
    ignore_index,
    N,
    C,
    REDUCTION: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Single-launch gather + reduction for the case where all N targets fit
    in one block (N <= BLOCK_N).  Produces the same (output, total_weight)
    pair as the two-launch ``nll_loss_forward_kernel`` + ``nll_loss_reduce_kernel``
    path, without materializing the per-element intermediate buffers."""
    offsets = tl.arange(0, BLOCK_N)
    mask = offsets < N
    tgt = tl.load(tgt_ptr + offsets, mask=mask, other=0)
    ignore_mask = not (tgt == ignore_index) and mask

    if wgt_ptr is None:
        wgt_tgt = tl.where(ignore_mask, 1.0, 0.0)
    else:
        wgt_tgt = tl.load(wgt_ptr + tgt, mask=ignore_mask, other=0).to(tl.float32)

    inp_tgt = tl.load(inp_ptr + offsets * C + tgt, mask=ignore_mask, other=0).to(
        tl.float32
    )
    total_loss = tl.sum(inp_tgt * wgt_tgt * -1)
    total_wgt = tl.sum(wgt_tgt)

    if REDUCTION == 1:
        res = total_loss / total_wgt
    else:
        res = total_loss

    tl.store(out_ptr, res.to(out_ptr.dtype.element_ty))
    tl.store(total_wgt_ptr, total_wgt.to(total_wgt_ptr.dtype.element_ty))


# ---------------------------------------------------------------------------
# Flat-launched two-stage gather+reduce (used when a single-program tile would
# be serial in N, i.e. 8192 < N <= _NLL_FUSE_BLOCK_MAX).  Stage 1 is a grid of
# programs each gathering one [BLOCK] chunk into a per-program partial; stage 2
# folds the NPROG partials into the final scalar.  Both launches are bound once
# through `driver.active.flat_launchers` and replayed flat, because on this
# backend the two `fn[grid]` launches alone would dominate the small amount of
# GPU work they feed.  The weight/no-weight kernels are split so the flat ABI
# operand count is fixed: a single `HAS_WEIGHT` kernel folds the unused weight
# pointer out of the compiled body, changing the operand arity per key.
# ---------------------------------------------------------------------------
_FLAT_MISS = object()
_FLAT_LAUNCHERS = _FLAT_MISS


def _flat_launchers():
    global _FLAT_LAUNCHERS
    if _FLAT_LAUNCHERS is _FLAT_MISS:
        _FLAT_LAUNCHERS = getattr(driver.active, "flat_launchers", None)
    return _FLAT_LAUNCHERS


@triton.jit(
    do_not_specialize=["ignore_index", "N", "C"],
    do_not_specialize_on_alignment=[
        "inp_ptr",
        "tgt_ptr",
        "wgt_ptr",
        "po_ptr",
        "pw_ptr",
    ],
)
def nll_loss_partial_wgt_kernel(
    inp_ptr,
    tgt_ptr,
    wgt_ptr,
    po_ptr,
    pw_ptr,
    ignore_index,
    N,
    C,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N
    tgt = tl.load(tgt_ptr + offsets, mask=mask, other=0)
    ignore_mask = not (tgt == ignore_index) and mask
    wgt_tgt = tl.load(wgt_ptr + tgt, mask=ignore_mask, other=0).to(tl.float32)
    inp_tgt = tl.load(inp_ptr + offsets * C + tgt, mask=ignore_mask, other=0).to(
        tl.float32
    )
    tl.store(po_ptr + pid, tl.sum(inp_tgt * wgt_tgt * -1.0))
    tl.store(pw_ptr + pid, tl.sum(wgt_tgt))


@triton.jit(
    do_not_specialize=["ignore_index", "N", "C"],
    do_not_specialize_on_alignment=["inp_ptr", "tgt_ptr", "po_ptr", "pw_ptr"],
)
def nll_loss_partial_nowgt_kernel(
    inp_ptr,
    tgt_ptr,
    po_ptr,
    pw_ptr,
    ignore_index,
    N,
    C,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N
    tgt = tl.load(tgt_ptr + offsets, mask=mask, other=0)
    ignore_mask = not (tgt == ignore_index) and mask
    wgt_tgt = tl.where(ignore_mask, 1.0, 0.0)
    inp_tgt = tl.load(inp_ptr + offsets * C + tgt, mask=ignore_mask, other=0).to(
        tl.float32
    )
    tl.store(po_ptr + pid, tl.sum(inp_tgt * wgt_tgt * -1.0))
    tl.store(pw_ptr + pid, tl.sum(wgt_tgt))


@triton.jit(
    do_not_specialize=["NPROG"],
    do_not_specialize_on_alignment=["po_ptr", "pw_ptr", "out_ptr", "tw_ptr"],
)
def nll_loss_finalize_kernel(
    po_ptr,
    pw_ptr,
    out_ptr,
    tw_ptr,
    NPROG,
    MEAN: tl.constexpr,
    NP2: tl.constexpr,
):
    offsets = tl.arange(0, NP2)
    mask = offsets < NPROG
    total_loss = tl.sum(tl.load(po_ptr + offsets, mask=mask, other=0).to(tl.float32))
    total_wgt = tl.sum(tl.load(pw_ptr + offsets, mask=mask, other=0).to(tl.float32))
    res = total_loss / total_wgt if MEAN else total_loss
    tl.store(out_ptr, res.to(out_ptr.dtype.element_ty))
    tl.store(tw_ptr, total_wgt.to(tw_ptr.dtype.element_ty))


_NLL_FLAT_BLOCK = 1024
_NLL_FLAT_WARPS = 4


def _nll_loss_forward_flat(self, target, weight, reduction, ignore_index, N, C):
    """Two-stage flat-launched gather+reduce for `reduction != 0`."""
    nprog = triton.cdiv(N, _NLL_FLAT_BLOCK)
    partial_o = torch.empty((nprog,), dtype=torch.float32, device=self.device)
    partial_w = torch.empty((nprog,), dtype=torch.float32, device=self.device)
    output = torch.empty([], dtype=self.dtype, device=self.device)
    total_weight = torch.empty([], dtype=self.dtype, device=self.device)

    launchers = _flat_launchers()
    grid = (nprog,)
    has_weight = weight is not None
    kfn = nll_loss_partial_wgt_kernel if has_weight else nll_loss_partial_nowgt_kernel
    key = (self.dtype, _NLL_FLAT_BLOCK, _NLL_FLAT_WARPS, grid[0], has_weight)

    with torch_device_fn.device(self.device):
        if launchers is None:  # older triton: correct, just the usual overhead
            if has_weight:
                kfn[grid](
                    self,
                    target,
                    weight,
                    partial_o,
                    partial_w,
                    ignore_index,
                    N,
                    C,
                    _NLL_FLAT_BLOCK,
                    num_warps=_NLL_FLAT_WARPS,
                    is_use_mask_zero=True,
                )
            else:
                kfn[grid](
                    self,
                    target,
                    partial_o,
                    partial_w,
                    ignore_index,
                    N,
                    C,
                    _NLL_FLAT_BLOCK,
                    num_warps=_NLL_FLAT_WARPS,
                    is_use_mask_zero=True,
                )
        else:
            launch, stream = launchers.acquire(kfn, key)
            if launch is None:
                if has_weight:
                    kernel = kfn[grid](
                        self,
                        target,
                        weight,
                        partial_o,
                        partial_w,
                        ignore_index,
                        N,
                        C,
                        _NLL_FLAT_BLOCK,
                        num_warps=_NLL_FLAT_WARPS,
                        is_use_mask_zero=True,
                    )
                else:
                    kernel = kfn[grid](
                        self,
                        target,
                        partial_o,
                        partial_w,
                        ignore_index,
                        N,
                        C,
                        _NLL_FLAT_BLOCK,
                        num_warps=_NLL_FLAT_WARPS,
                        is_use_mask_zero=True,
                    )
                launchers.bind(kfn, key, kernel, grid)
            else:
                if has_weight:
                    launch(
                        stream,
                        self.data_ptr(),
                        target.data_ptr(),
                        weight.data_ptr(),
                        partial_o.data_ptr(),
                        partial_w.data_ptr(),
                        ignore_index,
                        N,
                        C,
                    )
                else:
                    launch(
                        stream,
                        self.data_ptr(),
                        target.data_ptr(),
                        partial_o.data_ptr(),
                        partial_w.data_ptr(),
                        ignore_index,
                        N,
                        C,
                    )

        mean = reduction == 1
        np2 = triton.next_power_of_2(nprog)
        fkey = (self.dtype, _NLL_FLAT_WARPS, 1, mean, np2)
        if launchers is None:
            nll_loss_finalize_kernel[(1,)](
                partial_o,
                partial_w,
                output,
                total_weight,
                nprog,
                mean,
                np2,
                num_warps=_NLL_FLAT_WARPS,
                is_use_mask_zero=True,
            )
        else:
            launch, stream = launchers.acquire(nll_loss_finalize_kernel, fkey)
            if launch is None:
                kernel = nll_loss_finalize_kernel[(1,)](
                    partial_o,
                    partial_w,
                    output,
                    total_weight,
                    nprog,
                    mean,
                    np2,
                    num_warps=_NLL_FLAT_WARPS,
                    is_use_mask_zero=True,
                )
                launchers.bind(nll_loss_finalize_kernel, fkey, kernel, (1,))
            else:
                launch(
                    stream,
                    partial_o.data_ptr(),
                    partial_w.data_ptr(),
                    output.data_ptr(),
                    total_weight.data_ptr(),
                    nprog,
                )

    return output, total_weight


_NLL_REDUCE_TILE = 8192
_NLL_REDUCE_MAX_TILES = 2
# Widest single tile the fused gather+reduce kernel may take.  `next_pow2(N)`
# is used as the tile while it fits here, so `ntiles == 1` and the shape is
# handled by one launch; a 16384-wide block is the widest that still pays off
# (a single-program kernel is serial in `N`, so this stays bounded).
_NLL_FUSE_BLOCK_MAX = 16384
# Below this N the single-program fused tile is already fast; only the
# 16384-wide tile that `_nll_reduce_tile` picks for larger N goes serial.
_NLL_FLAT_MIN_N = _NLL_REDUCE_TILE + 1
_NLL_FWD_BLOCK_SMALL = 256
_NLL_FWD_BLOCK_LARGE = 512
_NLL_FWD_BLOCK_SWITCH = 1024


def _nll_reduce_tile(n):
    """`(ntiles, TL)` for the reduce path.

    `_NLL_FUSE_BLOCK_MAX` bounds the tile so the fused path stays correct for
    every `N` it is offered: `ntiles == 1` implies `TL >= N` and the whole
    shape is gathered and reduced inside one program.
    """
    pow2 = triton.next_power_of_2(n)
    tl_width = pow2 if pow2 <= _NLL_FUSE_BLOCK_MAX else _NLL_REDUCE_TILE
    return triton.cdiv(n, tl_width), tl_width


def _nll_fwd_block(n):
    return _NLL_FWD_BLOCK_SMALL if n <= _NLL_FWD_BLOCK_SWITCH else _NLL_FWD_BLOCK_LARGE


@libentry()
@triton.jit
def nll_loss_reduce_kernel(
    out_ptr,
    wgt_ptr,
    total_out_ptr,
    total_wgt_ptr,
    MEAN: tl.constexpr,
    NTILES: tl.constexpr,
    TL: tl.constexpr,
):
    total_o = tl.zeros([], dtype=tl.float32)
    total_wgt = tl.zeros([], dtype=tl.float32)
    for i in tl.static_range(NTILES):
        off = i * TL + tl.arange(0, TL)
        o = tl.load(out_ptr + off).to(tl.float32)
        w = tl.load(wgt_ptr + off).to(tl.float32)
        total_o += tl.sum(o)
        total_wgt += tl.sum(w)

    if MEAN:
        res = total_o / total_wgt
    else:
        res = total_o
    tl.store(total_out_ptr, res.to(total_out_ptr.dtype.element_ty))
    tl.store(total_wgt_ptr, total_wgt.to(total_wgt_ptr.dtype.element_ty))


_NLL2D_PARTIAL_PROG_TILES = 4


def _nll2d_partial_config(ntiles):
    """`(nprog, tpp)` with `tpp` the largest divisor of `ntiles` at most
    `_NLL2D_PARTIAL_PROG_TILES` (so `nprog * tpp == ntiles` exactly): no
    program body is unrolled past the 4-tile fault cap and no program ever
    touches a tile outside `[0, ntiles)`."""
    for tpp in (_NLL2D_PARTIAL_PROG_TILES, 2, 1):
        if ntiles % tpp == 0:
            return ntiles // tpp, tpp
    raise RuntimeError("unreachable")


@libentry()
@triton.jit
def nll_loss2d_partial_reduce_kernel(
    out_ptr,
    wgt_ptr,
    pout_ptr,
    pwgt_ptr,
    TPP: tl.constexpr,
    TL: tl.constexpr,
):
    pid = tl.program_id(0)
    total_o = tl.zeros([], dtype=tl.float32)
    total_w = tl.zeros([], dtype=tl.float32)
    for j in tl.static_range(TPP):
        off = (pid * TPP + j) * TL + tl.arange(0, TL)
        o = tl.load(out_ptr + off).to(tl.float32)
        w = tl.load(wgt_ptr + off).to(tl.float32)
        total_o += tl.sum(o)
        total_w += tl.sum(w)
    tl.store(pout_ptr + pid, total_o)
    tl.store(pwgt_ptr + pid, total_w)


@libentry()
@triton.jit
def nll_loss2d_finalize_kernel(
    pout_ptr,
    pwgt_ptr,
    total_out_ptr,
    total_wgt_ptr,
    MEAN: tl.constexpr,
    NP: tl.constexpr,
    nprog,
):
    off = tl.arange(0, NP)
    mask = off < nprog
    total_o = tl.sum(tl.load(pout_ptr + off, mask=mask, other=0).to(tl.float32))
    total_w = tl.sum(tl.load(pwgt_ptr + off, mask=mask, other=0).to(tl.float32))
    if MEAN:
        res = total_o / total_w
    else:
        res = total_o
    tl.store(total_out_ptr, res.to(total_out_ptr.dtype.element_ty))
    tl.store(total_wgt_ptr, total_w.to(total_wgt_ptr.dtype.element_ty))


@libentry()
@triton.jit
def nll_loss_scalar_mean_kernel(num_ptr, den_ptr, out_ptr, tw_ptr):
    num = tl.load(num_ptr).to(tl.float32)
    den = tl.load(den_ptr).to(tl.float32)
    tl.store(out_ptr, (num / den).to(out_ptr.dtype.element_ty))
    tl.store(tw_ptr, den.to(tw_ptr.dtype.element_ty))


_NLL_BWD_BLOCK_N = 256
_NLL_BWD_FILL_BLOCK = 16384
_NLL_BWD_FILL_SMALL = 1024


@triton.jit
def nll_loss_zero_kernel(out_ptr, N, BLOCK: tl.constexpr):
    # Plain 1-D memset for the (N, C) gradient buffer.  Kept as a bare
    # triton.jit kernel: the libentry tuner wrapper costs ~30us of host time
    # per launch here, which dominates this backward.  A single contiguous
    # masked store is the only shape that vectorises on this backend (any
    # gather / 2-D tile in the same kernel falls back to scalar stores), so
    # the zero fill and the N-element scatter stay two tiny 1-D launches.
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + off, 0.0, mask=off < N)


@triton.jit(do_not_specialize=["ignore_index"])
def nll_loss_backward_kernel(
    out_grad_ptr,
    tgt_ptr,
    wgt_ptr,
    inp_grad_ptr,
    ignore_index,
    total_weight,
    N,
    C,
    TGT_STRIDE,
    GRAD_STRIDE,
    WGT_STRIDE,
    reduction: tl.constexpr = 1,
    BLOCK_N: tl.constexpr = 256,
):
    # Sparse scatter over the N target positions; the caller zero-fills the
    # (N, C) gradient first.  The target / upstream gradient / weight are read
    # with their real strides so strided inputs need no copy, and the gather
    # fallback uses tl.where because a masked load's `other` is not honoured
    # for a data-dependent predicate on this backend.
    pid_n = tl.program_id(0)
    offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask = offs < N
    tgt = tl.load(tgt_ptr + offs * TGT_STRIDE, mask=mask, other=ignore_index)
    keep = mask & (tgt != ignore_index)
    tgt_safe = tl.where(keep, tgt, 0)

    if reduction == 0:
        out_grad = tl.load(out_grad_ptr + offs * GRAD_STRIDE, mask=mask, other=0).to(
            tl.float32
        )
    else:
        out_grad = tl.load(out_grad_ptr).to(tl.float32)
    if reduction == 1:
        total_w = tl.load(total_weight).to(tl.float32)
    else:
        total_w = 1.0

    if wgt_ptr is None:
        wgt_tgt = tl.where(keep, 1.0, 0.0)
    else:
        wgt_tgt = tl.load(wgt_ptr + tgt_safe * WGT_STRIDE, mask=keep, other=0).to(
            tl.float32
        )
        wgt_tgt = tl.where(keep, wgt_tgt, 0.0)

    inp_grad = tl.where(keep, -1 * out_grad * wgt_tgt / total_w, 0.0)
    tl.store(inp_grad_ptr + offs * C + tgt_safe, inp_grad, mask=keep)


@libentry()
@triton.jit(do_not_specialize=["ignore_index"])
def nll_loss2d_forward_kernel(
    inp_ptr,
    tgt_ptr,
    wgt_ptr,
    out_ptr,
    ignore_wgt_tgt_ptr,
    ignore_index,
    N,
    C,
    D,
    reduction: tl.constexpr = 1,
    BLOCK_ND: tl.constexpr = 128,
):
    pid_nd = tl.program_id(0)
    offset_nd = pid_nd * BLOCK_ND + tl.arange(0, BLOCK_ND)
    offset_d = offset_nd % D
    offset_n = offset_nd // D

    mask_block = offset_nd < N * D

    tgt_ptrs = tgt_ptr + offset_n * D + offset_d
    tgt = tl.load(tgt_ptrs, mask=mask_block, other=0)
    assert (tgt == ignore_index) or (tgt >= 0 and tgt < C), "Invalid target value"
    ignore_mask = not (tgt == ignore_index) and mask_block

    if wgt_ptr is None:
        wgt_tgt = ignore_mask.to(tl.float32)
    else:
        wgt_tgt = tl.load(wgt_ptr + tgt, mask=ignore_mask, other=0).to(tl.float32)

    inp_tgt_ptrs = inp_ptr + offset_n * C * D + tgt * D + offset_d
    inp_tgt = tl.load(inp_tgt_ptrs, mask=ignore_mask, other=0).to(tl.float32)
    out = inp_tgt * wgt_tgt * -1

    out_ptrs = out_ptr + offset_n * D + offset_d
    tl.store(out_ptrs, out, mask=mask_block)

    if reduction != 0:
        ignore_wgt_tgt_ptrs = ignore_wgt_tgt_ptr + offset_n * D + offset_d
        tl.store(ignore_wgt_tgt_ptrs, wgt_tgt, mask=mask_block)


_NLL2D_MIN_BLOCK_D = 128
_NLL2D_MAX_BLOCK_D = 512


@libentry()
@triton.jit(do_not_specialize=["ignore_index"])
def nll_loss2d_forward_tiled_kernel(
    inp_ptr,
    tgt_ptr,
    wgt_ptr,
    out_ptr,
    ignore_wgt_tgt_ptr,
    ignore_index,
    C,
    reduction: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TILE_N: tl.constexpr = 1,
):
    pid_d = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = (pid_n * TILE_N + tl.arange(0, TILE_N))[:, None]
    cols = (pid_d * BLOCK_D + tl.arange(0, BLOCK_D))[None, :]
    flat = rows * D + cols

    tgt = tl.load(tgt_ptr + flat)
    assert (tgt == ignore_index) or (tgt >= 0 and tgt < C), "Invalid target value"
    ignore_mask = tgt != ignore_index

    if wgt_ptr is None:
        wgt_tgt = tl.where(ignore_mask, 1.0, 0.0)
    else:
        wgt_tgt = tl.load(wgt_ptr + tgt, mask=ignore_mask, other=0).to(tl.float32)

    inp_tgt_ptrs = inp_ptr + rows * (C * D) + tgt * D + cols
    inp_tgt = tl.load(inp_tgt_ptrs, mask=ignore_mask, other=0).to(tl.float32)
    out = inp_tgt * wgt_tgt * -1

    tl.store(out_ptr + flat, out)
    if reduction != 0:
        tl.store(ignore_wgt_tgt_ptr + flat, wgt_tgt)


_NLL2D_FLAT_BLOCKS = (2048, 1024, 512, 256, 128)


def _nll2d_flat_cap(M):
    """Measured best `BLOCK_ND` band for the wide flat kernel.

    The wide flat kernel is a plain 1-D tile; on this backend only tile widths
    that are `<= 64` or a multiple of 1024 map onto the vectorised load path, so
    512-wide tiles behave like the (1 x 512) tiled kernel while 1024/2048-wide
    tiles are ~2x faster (see `nll_loss2d_forward` for the crossover data).

    Wrapper-level `do_bench` minima over 3 interleaved rounds, `weight=None`
    (the weight-gather cells are bimodal and unusable for tuning), block cap
    swept 0(=HEAD)/128/256/512/1024/2048/4096/8192, fp16 / fp32 in us:

      M=2048    39.6/23.9  20.7/15.2  13.9/11.7  *12.6/11.3*  14.3/14.5  20.6/21.1  ...
      M=8192    68.2/55.0  35.6/29.7  26.0/20.5   19.2/15.1   [14.9/14.8] 21.8/21.6  35.5/35.4  61.9/61.3
      M=131072  425/375    223/194    150/135     113/98       96.8/90.3 *89.9/88.8* 94.9/94.4  117/116

    A single tile covering all of `M` is always bad (M=8192 @ 8192 -> 61 us vs
    14.9 us @ 1024), and the optimum grows with `M`.  Interleaved re-measurement
    of the 1024/2048 blocks (fp16 mean-time, us) gives the band breaks used
    below: 2048:512, 4096:512/1024, 8192:1024, 16384:2048, 32768:1024/2048,
    65536:2048, 131072:2048, 524288:2048.
    """
    if M <= 2048:
        return 512
    if M <= 8192:
        return 1024
    return 2048


@libentry()
@triton.jit(do_not_specialize=["ignore_index"])
def nll_loss2d_forward_flat_kernel(
    inp_ptr,
    tgt_ptr,
    wgt_ptr,
    out_ptr,
    ignore_wgt_tgt_ptr,
    ignore_index,
    C,
    reduction: tl.constexpr,
    D: tl.constexpr,
    BLOCK_ND: tl.constexpr,
):
    pid_nd = tl.program_id(0)
    offset_nd = pid_nd * BLOCK_ND + tl.arange(0, BLOCK_ND)

    tgt = tl.load(tgt_ptr + offset_nd)
    assert (tgt == ignore_index) or (tgt >= 0 and tgt < C), "Invalid target value"
    ignore_mask = tgt != ignore_index

    if wgt_ptr is None:
        wgt_tgt = tl.where(ignore_mask, 1.0, 0.0)
    else:
        wgt_tgt = tl.load(wgt_ptr + tgt, mask=ignore_mask, other=0).to(tl.float32)

    offset_d = offset_nd % D
    offset_n = offset_nd // D
    inp_tgt_ptrs = inp_ptr + offset_n * C * D + tgt * D + offset_d
    inp_tgt = tl.load(inp_tgt_ptrs, mask=ignore_mask, other=0).to(tl.float32)
    out = inp_tgt * wgt_tgt * -1

    tl.store(out_ptr + offset_nd, out)
    if reduction != 0:
        tl.store(ignore_wgt_tgt_ptr + offset_nd, wgt_tgt)


def _nll2d_flat_block(M):
    """Widest verified-safe block that divides `M` and fits `_nll2d_flat_cap(M)`.

    `None` means "no unmasked wide tiling possible"; the caller then keeps the
    original 128-wide masked flat kernel.
    """
    cap = _nll2d_flat_cap(M)
    for block in _NLL2D_FLAT_BLOCKS:
        if block <= cap and M % block == 0:
            return block
    return None


def _nll2d_block_d(D):
    """Largest power-of-two `BLOCK_D` in [128, 512] that exactly divides `D`.

    Returns `None` when no such value exists (odd / small trailing dims), in
    which case `nll_loss2d_forward` keeps the original flat kernel.
    """
    block_d = 1
    cap = min(D, _NLL2D_MAX_BLOCK_D)
    while block_d * 2 <= cap and D % (block_d * 2) == 0:
        block_d *= 2
    return block_d if block_d >= _NLL2D_MIN_BLOCK_D else None


_NLL2D_REDUCE_TILE = 8192
_NLL2D_REDUCE_MAX_TILES = 4


def _nll2d_fused_reduce(M):
    """Return `(ntiles, TL)` if `M` elements can be reduced by one unmasked
    fused launch, else `None`."""
    tl_width = min(_NLL2D_REDUCE_TILE, triton.next_power_of_2(M))
    ntiles = triton.cdiv(M, tl_width)
    if ntiles > _NLL2D_REDUCE_MAX_TILES or ntiles * tl_width != M:
        return None
    return ntiles, tl_width


_NLL2D_EXACT_TILE_CAP = 128


def _nll2d_exact_tiles(M):
    """Return `(ntiles, TL)` if `M` elements tile exactly (no padding), else
    `None`.  This is `_nll2d_fused_reduce` without the single-program cap, so
    the caller can choose between the one-program fused path (ntiles <=
    `_NLL2D_REDUCE_MAX_TILES`), the grid-parallel path (ntiles <=
    `_NLL2D_EXACT_TILE_CAP`) and keep the staged `xpu_sum` tail otherwise.
    Both reduced paths require fully unmasked tiles, i.e. `M % TL == 0`."""
    tl_width = min(_NLL2D_REDUCE_TILE, triton.next_power_of_2(M))
    ntiles = triton.cdiv(M, tl_width)
    if ntiles > _NLL2D_EXACT_TILE_CAP or ntiles * tl_width != M:
        return None
    return ntiles, tl_width


@libentry()
@triton.jit(do_not_specialize=["ignore_index"])
def nll_loss2d_backward_kernel(
    out_grad_ptr,
    tgt_ptr,
    wgt_ptr,
    inp_grad_ptr,
    ignore_index,
    total_weight,
    N,
    C,
    D,
    reduction: tl.constexpr = 1,
    BLOCK_ND: tl.constexpr = 128,
):
    pid_nd = tl.program_id(0)
    offset_nd = pid_nd * BLOCK_ND + tl.arange(0, BLOCK_ND)
    offset_d = offset_nd % D
    offset_n = offset_nd // D

    mask_block = offset_nd < N * D

    tgt_ptrs = tgt_ptr + offset_n * D + offset_d
    tgt = tl.load(tgt_ptrs, mask=mask_block, other=0)
    ignore_mask = not (tgt == ignore_index) and mask_block

    if wgt_ptr is None:
        wgt_tgt = ignore_mask.to(tl.float32)
    else:
        wgt_tgt = tl.load(wgt_ptr + tgt, mask=ignore_mask, other=0).to(tl.float32)

    if reduction == 0:
        out_grad_ptrs = out_grad_ptr + offset_n * D + offset_d
        out_grad = tl.load(out_grad_ptrs, mask=mask_block, other=0).to(tl.float32)
    else:
        out_grad = tl.load(out_grad_ptr).to(tl.float32)

    if reduction == 1:
        total_w = tl.load(total_weight).to(tl.float32)
    else:
        total_w = 1
    inp_grad = tl.where(ignore_mask, -1 * out_grad * wgt_tgt / total_w, 0)
    inp_grad_ptrs = inp_grad_ptr + offset_n * C * D + tgt * D + offset_d
    tl.store(inp_grad_ptrs, inp_grad, mask=ignore_mask)


_NLL2D_BWD_FLAT_BLOCKS = (4096, 1024, 512, 256, 128)


def _nll2d_bwd_flat_cap(M):
    """Measured best `BLOCK_ND` band for the wide flat backward scatter.

    Kernel-only `do_bench` minima, summed over 3 dtypes x weight{Y,N} x
    reduction{none,mean,sum} (18 cells per row, us):

      N*D      HEAD(128)  128    256    512    1024   2048   4096   8192
      2048        255     240    220    220    ---    ---     -      -
      8192        515     ---    ---    385    370    ---     -      -
      16384      1134     ---    ---    ---    900    925     -      -
      131072     9383     ---    ---    ---    ---   7765   7577   8000+

    A single tile covering all of `N*D` is always bad, and the optimum grows
    with `N*D`; the weight-gather cells are flat in the width (the discrete
    gather dominates them) so the band is set by the `weight=None` cells.
    """
    if M <= 2048:
        return 512
    if M <= 65536:
        return 1024
    return 4096


def _nll2d_bwd_flat_block(M):
    """Widest whitelisted block that divides `M` and fits `_nll2d_bwd_flat_cap`.

    `None` means "no unmasked wide tiling possible"; the caller then keeps the
    original 128-wide masked flat kernel byte-for-byte.
    """
    cap = _nll2d_bwd_flat_cap(M)
    for block in _NLL2D_BWD_FLAT_BLOCKS:
        if block <= cap and M % block == 0:
            return block
    return None


@libentry()
@triton.jit(do_not_specialize=["ignore_index"])
def nll_loss2d_backward_flat_kernel(
    out_grad_ptr,
    tgt_ptr,
    wgt_ptr,
    inp_grad_ptr,
    ignore_index,
    total_weight,
    C,
    reduction: tl.constexpr,
    D: tl.constexpr,
    BLOCK_ND: tl.constexpr,
):
    pid_nd = tl.program_id(0)
    offset_nd = pid_nd * BLOCK_ND + tl.arange(0, BLOCK_ND)

    tgt = tl.load(tgt_ptr + offset_nd)
    ignore_mask = tgt != ignore_index
    safe_tgt = tl.where(ignore_mask, tgt, 0)

    if reduction == 0:
        out_grad = tl.load(out_grad_ptr + offset_nd).to(tl.float32)
    else:
        out_grad = tl.load(out_grad_ptr).to(tl.float32)

    if wgt_ptr is None:
        wgt_tgt = tl.where(ignore_mask, 1.0, 0.0)
    else:
        wgt_tgt = tl.load(wgt_ptr + safe_tgt).to(tl.float32)

    if reduction == 1:
        total_w = tl.load(total_weight).to(tl.float32)
    else:
        total_w = 1.0

    inp_grad = tl.where(ignore_mask, -1 * out_grad * wgt_tgt / total_w, 0.0)
    offset_d = offset_nd % D
    offset_n = offset_nd // D
    inp_grad_ptrs = inp_grad_ptr + offset_n * (C * D) + safe_tgt * D + offset_d
    tl.store(inp_grad_ptrs, inp_grad)


@triton.jit(do_not_specialize=["ignore_index"])
def _nll_fwd_plain_kernel(
    inp_ptr,
    tgt_ptr,
    wgt_ptr,
    out_ptr,
    ignore_wgt_tgt_ptr,
    ignore_index,
    N,
    C,
    reduction: tl.constexpr = 1,
    BLOCK_N: tl.constexpr = 128,
    PADDED: tl.constexpr = False,
):
    pid_n = tl.program_id(0)
    offsets_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_n = offsets_n < N

    tgt = tl.load(tgt_ptr + offsets_n, mask=mask_n, other=0)
    ignore_mask = (tgt != ignore_index) & mask_n
    tgt_safe = tl.where(ignore_mask, tgt, 0)

    # Zero the value of every lane that is inactive or ignored explicitly.
    # The gather loads keep their predicate (so an inactive lane never touches
    # memory) but the fallback is applied with tl.where instead of relying on
    # the load's `other`, which is not honoured for a data-dependent predicate
    # on this backend (masked lanes keep a stale lane's value).
    if wgt_ptr is None:
        wgt_tgt = tl.where(ignore_mask, 1.0, 0.0)
    else:
        wgt_tgt = tl.load(wgt_ptr + tgt_safe, mask=ignore_mask, other=0).to(tl.float32)
        wgt_tgt = tl.where(ignore_mask, wgt_tgt, 0.0)

    inp_tgt_ptrs = inp_ptr + offsets_n * C + tgt_safe
    inp_tgt = tl.load(inp_tgt_ptrs, mask=ignore_mask, other=0).to(tl.float32)
    inp_tgt = tl.where(ignore_mask, inp_tgt, 0.0)
    out = inp_tgt * wgt_tgt * -1

    if PADDED:
        tl.store(out_ptr + offsets_n, out)
        tl.store(ignore_wgt_tgt_ptr + offsets_n, wgt_tgt)
    else:
        tl.store(out_ptr + offsets_n, out, mask=mask_n)
        if reduction != 0:
            tl.store(ignore_wgt_tgt_ptr + offsets_n, wgt_tgt, mask=mask_n)


@triton.jit
def _nll_fwd_plain_reduce_kernel(
    out_ptr,
    wgt_ptr,
    total_out_ptr,
    total_wgt_ptr,
    MEAN: tl.constexpr,
    NTILES: tl.constexpr,
    TL: tl.constexpr,
):
    total_o = tl.zeros([], dtype=tl.float32)
    total_wgt = tl.zeros([], dtype=tl.float32)
    for i in tl.static_range(NTILES):
        off = i * TL + tl.arange(0, TL)
        o = tl.load(out_ptr + off).to(tl.float32)
        w = tl.load(wgt_ptr + off).to(tl.float32)
        total_o += tl.sum(o)
        total_wgt += tl.sum(w)

    if MEAN:
        res = total_o / total_wgt
    else:
        res = total_o
    tl.store(total_out_ptr, res.to(total_out_ptr.dtype.element_ty))
    tl.store(total_wgt_ptr, total_wgt.to(total_wgt_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["ignore_index"])
def _nll2d_fwd_plain_flat_kernel(
    inp_ptr,
    tgt_ptr,
    wgt_ptr,
    out_ptr,
    ignore_wgt_tgt_ptr,
    ignore_index,
    C,
    reduction: tl.constexpr,
    D: tl.constexpr,
    BLOCK_ND: tl.constexpr,
):
    pid_nd = tl.program_id(0)
    offset_nd = pid_nd * BLOCK_ND + tl.arange(0, BLOCK_ND)

    tgt = tl.load(tgt_ptr + offset_nd)
    assert (tgt == ignore_index) or (tgt >= 0 and tgt < C), "Invalid target value"
    ignore_mask = tgt != ignore_index

    if wgt_ptr is None:
        wgt_tgt = tl.where(ignore_mask, 1.0, 0.0)
    else:
        wgt_tgt = tl.load(wgt_ptr + tgt, mask=ignore_mask, other=0).to(tl.float32)

    offset_d = offset_nd % D
    offset_n = offset_nd // D
    inp_tgt_ptrs = inp_ptr + offset_n * C * D + tgt * D + offset_d
    inp_tgt = tl.load(inp_tgt_ptrs, mask=ignore_mask, other=0).to(tl.float32)
    out = inp_tgt * wgt_tgt * -1

    tl.store(out_ptr + offset_nd, out)
    if reduction != 0:
        tl.store(ignore_wgt_tgt_ptr + offset_nd, wgt_tgt)


@triton.jit
def _nll2d_fwd_plain_partial_reduce_kernel(
    out_ptr,
    wgt_ptr,
    pout_ptr,
    pwgt_ptr,
    TPP: tl.constexpr,
    TL: tl.constexpr,
):
    pid = tl.program_id(0)
    total_o = tl.zeros([], dtype=tl.float32)
    total_w = tl.zeros([], dtype=tl.float32)
    for j in tl.static_range(TPP):
        off = (pid * TPP + j) * TL + tl.arange(0, TL)
        o = tl.load(out_ptr + off).to(tl.float32)
        w = tl.load(wgt_ptr + off).to(tl.float32)
        total_o += tl.sum(o)
        total_w += tl.sum(w)
    tl.store(pout_ptr + pid, total_o)
    tl.store(pwgt_ptr + pid, total_w)


@triton.jit
def _nll2d_fwd_plain_finalize_kernel(
    pout_ptr,
    pwgt_ptr,
    total_out_ptr,
    total_wgt_ptr,
    MEAN: tl.constexpr,
    NP: tl.constexpr,
    nprog,
):
    off = tl.arange(0, NP)
    mask = off < nprog
    total_o = tl.sum(tl.load(pout_ptr + off, mask=mask, other=0).to(tl.float32))
    total_w = tl.sum(tl.load(pwgt_ptr + off, mask=mask, other=0).to(tl.float32))
    if MEAN:
        res = total_o / total_w
    else:
        res = total_o
    tl.store(total_out_ptr, res.to(total_out_ptr.dtype.element_ty))
    tl.store(total_wgt_ptr, total_w.to(total_wgt_ptr.dtype.element_ty))


def _nll_loss_forward_raw(self, target, weight=None, reduction=1, ignore_index=-100):
    logger.debug("GEMS_KUNLUNXIN NLL_LOSS_FWD")
    assert self.ndim <= 2, "Invalid input ndim"

    if self.numel() == 0:
        if reduction == 0:
            loss = torch.empty(target.shape, dtype=self.dtype, device=self.device)
        elif reduction == 1:
            loss = torch.full((), float("nan"), dtype=self.dtype, device=self.device)
        else:
            loss = torch.zeros((), dtype=self.dtype, device=self.device)
        total_weight = torch.zeros((), dtype=self.dtype, device=self.device)
        return loss, total_weight

    shape = list(target.shape)
    N = 1 if self.ndim == 1 else self.shape[0]
    C = self.shape[-1]
    assert target.numel() == N, "Invalid target size"

    self = self.contiguous()
    target = target.contiguous()
    weight = None if weight is None else weight.contiguous()

    if reduction == 0:
        BLOCK_N = _nll_fwd_block(N)
        out = torch.empty(shape, dtype=self.dtype, device=self.device)
        # `nll_loss_forward_kernel` writes the (always zero) `total_weight`
        # scalar itself, so no device-side `torch.zeros([])` is needed here.
        total_weight = torch.empty([], dtype=self.dtype, device=self.device)
        n_blocks = triton.cdiv(N, BLOCK_N)
        with torch_device_fn.device(self.device):
            nll_loss_forward_kernel[(n_blocks, 1, 1)](
                self,
                target,
                weight,
                out,
                total_weight,
                ignore_index,
                N,
                C,
                reduction,
                BLOCK_N,
                False,
                is_use_mask_zero=True,
            )
        return out, total_weight

    # 8192 < N <= 16384: the single fused tile would be 16384-wide and serial in
    # N, where the flat-launched two-stage is clearly faster.  Smaller N keeps
    # the single fused tile, larger N keeps the staged path below.
    if _NLL_FLAT_MIN_N <= N <= _NLL_FUSE_BLOCK_MAX:
        return _nll_loss_forward_flat(
            self, target, weight, reduction, ignore_index, N, C
        )

    ntiles, TL = _nll_reduce_tile(N)

    if ntiles == 1:
        # Single-launch fused gather + reduction: all N targets fit in one
        # block, so emit the final (output, total_weight) scalar pair directly
        # instead of materializing the per-element buffers and launching a
        # second reduce kernel.
        output = torch.empty([], dtype=self.dtype, device=self.device)
        total_weight = torch.empty([], dtype=self.dtype, device=self.device)
        with torch_device_fn.device(self.device):
            nll_loss_forward_reduce_kernel[(1, 1, 1)](
                self,
                target,
                weight,
                output,
                total_weight,
                ignore_index,
                N,
                C,
                reduction,
                TL,
                is_use_mask_zero=True,
            )
        return output, total_weight

    BLOCK_N = _nll_fwd_block(N)
    fused = ntiles <= _NLL_REDUCE_MAX_TILES
    if fused:
        pad_n = triton.cdiv(ntiles * TL, BLOCK_N) * BLOCK_N
        out = torch.empty(pad_n, dtype=self.dtype, device=self.device)
        ignore_weight_tgt = torch.empty(pad_n, dtype=self.dtype, device=self.device)
        n_blocks = pad_n // BLOCK_N
    else:
        out = torch.empty(shape, dtype=self.dtype, device=self.device)
        ignore_weight_tgt = torch.empty(
            target.shape, dtype=self.dtype, device=self.device
        )
        n_blocks = triton.cdiv(N, BLOCK_N)

    with torch_device_fn.device(self.device):
        _nll_fwd_plain_kernel[(n_blocks, 1, 1)](
            self,
            target,
            weight,
            out,
            ignore_weight_tgt,
            ignore_index,
            N,
            C,
            reduction,
            BLOCK_N,
            fused,
        )

    if fused:
        output = torch.empty([], dtype=self.dtype, device=self.device)
        total_weight = torch.empty([], dtype=self.dtype, device=self.device)
        with torch_device_fn.device(self.device):
            _nll_fwd_plain_reduce_kernel[(1, 1, 1)](
                out,
                ignore_weight_tgt,
                output,
                total_weight,
                reduction == 1,
                ntiles,
                TL,
            )
        return output, total_weight

    if reduction == 1:
        total_out = xpu_sum(out)
        total_weight = xpu_sum(ignore_weight_tgt).to(self.dtype)
        output = (total_out / total_weight).to(self.dtype)
    else:
        total_out = xpu_sum(out)
        output = total_out.to(self.dtype)
        total_weight = xpu_sum(ignore_weight_tgt).to(self.dtype)

    return output, total_weight


class _NllLossForwardFunction(torch.autograd.Function):
    """Autograd wrapper for the raw forward.

    ``nll_loss_forward`` is registered on the Autograd dispatch key in
    ``_FULL_CONFIG``; a plain raw kernel there would silently drop the graph
    (``F.nll_loss`` would return a tensor without ``grad_fn``), so mirror the
    generic implementation and expose the Triton forward through
    ``torch.autograd.Function``.
    """

    @staticmethod
    def forward(ctx, inp, target, weight, reduction, ignore_index):
        output, total_weight = _nll_loss_forward_raw(
            inp, target, weight, reduction, ignore_index
        )
        ctx.mark_non_differentiable(total_weight)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(inp, target, total_weight, weight)
        ctx.reduction = reduction
        ctx.ignore_index = ignore_index
        return output, total_weight

    @staticmethod
    def backward(ctx, grad_output, grad_total_weight):
        inp, target, total_weight, weight = ctx.saved_tensors
        grad_input = nll_loss_backward(
            grad_output,
            inp,
            target,
            weight=weight,
            reduction=ctx.reduction,
            ignore_index=ctx.ignore_index,
            total_weight=total_weight,
        )
        return grad_input, None, None, None, None


def nll_loss_forward(self, target, weight=None, reduction=1, ignore_index=-100):
    logger.debug("GEMS_KUNLUNXIN NLL_LOSS_FWD")
    return _NllLossForwardFunction.apply(self, target, weight, reduction, ignore_index)


def nll_loss_backward(
    grad_output,
    self,
    target,
    weight=None,
    reduction=1,
    ignore_index=-100,
    total_weight=None,
):
    logger.debug("GEMS_KUNLUNXIN NLL_LOSS_BWD")
    if grad_output is None:
        return None
    if self.numel() == 0:
        return torch.empty_like(self)
    N = 1 if self.ndim == 1 else self.shape[0]
    C = self.shape[-1]

    grad_input = torch.empty(self.shape, dtype=self.dtype, device=self.device)
    tgt_stride = target.stride(0) if target.dim() > 0 else 0
    grad_stride = grad_output.stride(0) if grad_output.dim() > 0 else 0
    wgt_stride = weight.stride(0) if weight is not None else 0

    # Plain tuple grids: a callable grid costs ~120us per launch on this backend.
    n_elems = N * C
    fill_ptr = grad_input
    n_fill = n_elems
    if self.dtype in (torch.float16, torch.bfloat16) and n_elems % 2 == 0:
        # 16-bit stores fall off this backend's vectorised path (bf16 2M
        # elements costs ~21us vs 6.6us for the same bytes as int32), so fill
        # through a 32-bit view and write two elements per lane.
        fill_ptr = grad_input.reshape(-1).view(torch.int32)
        n_fill = n_elems // 2
    fill_block = (
        _NLL_BWD_FILL_BLOCK if n_fill > _NLL_BWD_FILL_BLOCK else (_NLL_BWD_FILL_SMALL)
    )
    with torch_device_fn.device(self.device):
        nll_loss_zero_kernel[(triton.cdiv(n_fill, fill_block),)](
            fill_ptr, n_fill, fill_block
        )
        nll_loss_backward_kernel[(triton.cdiv(N, _NLL_BWD_BLOCK_N),)](
            grad_output,
            target,
            weight,
            grad_input,
            ignore_index,
            total_weight,
            N,
            C,
            tgt_stride,
            grad_stride,
            wgt_stride,
            reduction,
            _NLL_BWD_BLOCK_N,
        )

    return grad_input


def _nll_loss2d_forward_raw(self, target, weight=None, reduction=1, ignore_index=-100):
    logger.debug("GEMS_KUNLUNXIN NLL_LOSS2D_FWD")
    assert self.ndim >= 3, "Invalid input ndim"

    if self.numel() == 0:
        if reduction == 0:
            loss = torch.empty(target.shape, dtype=self.dtype, device=self.device)
        elif reduction == 1:
            loss = torch.full((), float("nan"), dtype=self.dtype, device=self.device)
        else:
            loss = torch.zeros((), dtype=self.dtype, device=self.device)
        total_weight = torch.zeros((), dtype=self.dtype, device=self.device)
        return loss, total_weight

    N, C = self.shape[0], self.shape[1]
    D = self.numel() // (N * C)
    assert target.numel() == N * D, "Invalid target size"

    target_orig_shape = target.shape
    self_flat = self.reshape(N, C, D).contiguous()
    target_flat = target.reshape(N, D).contiguous()
    weight = None if weight is None else weight.contiguous()

    out = torch.empty((N, D), dtype=self.dtype, device=self.device)
    exact = _nll2d_exact_tiles(N * D) if reduction != 0 else None
    ignore_weight_tgt = None
    if reduction != 0:
        ignore_weight_tgt = torch.empty((N, D), dtype=self.dtype, device=self.device)

    block_d = _nll2d_block_d(D)
    flat_block = _nll2d_flat_block(N * D)
    with torch_device_fn.device(self.device):
        if flat_block is not None:
            _nll2d_fwd_plain_flat_kernel[((N * D) // flat_block, 1, 1)](
                self_flat,
                target_flat,
                weight,
                out,
                ignore_weight_tgt,
                ignore_index,
                C,
                reduction,
                D,
                flat_block,
                is_use_mask_zero=True,
            )
        elif block_d is None:
            grid = lambda meta: (triton.cdiv(N * D, meta["BLOCK_ND"]),)
            nll_loss2d_forward_kernel[grid](
                self_flat,
                target_flat,
                weight,
                out,
                ignore_weight_tgt,
                ignore_index,
                N,
                C,
                D,
                reduction,
                is_use_mask_zero=True,
            )
        else:
            nll_loss2d_forward_tiled_kernel[(D // block_d, N, 1)](
                self_flat,
                target_flat,
                weight,
                out,
                ignore_weight_tgt,
                ignore_index,
                C,
                reduction,
                D,
                block_d,
                is_use_mask_zero=True,
            )

    if reduction == 0:
        output = out.reshape(target_orig_shape)
        total_weight = torch.zeros([], dtype=self.dtype, device=self.device)
        return output, total_weight

    if exact is not None:
        ntiles, tl_width = exact
        output = torch.empty([], dtype=self.dtype, device=self.device)
        total_weight = torch.empty([], dtype=self.dtype, device=self.device)
        wgt_buf = ignore_weight_tgt
        with torch_device_fn.device(self.device):
            if ntiles <= _NLL2D_REDUCE_MAX_TILES:
                _nll_fwd_plain_reduce_kernel[(1, 1, 1)](
                    out,
                    wgt_buf,
                    output,
                    total_weight,
                    reduction == 1,
                    ntiles,
                    tl_width,
                )
            else:
                nprog, tpp = _nll2d_partial_config(ntiles)
                pout = torch.empty((nprog,), dtype=torch.float32, device=self.device)
                pwgt = torch.empty((nprog,), dtype=torch.float32, device=self.device)
                _nll2d_fwd_plain_partial_reduce_kernel[(nprog, 1, 1)](
                    out,
                    wgt_buf,
                    pout,
                    pwgt,
                    tpp,
                    tl_width,
                )
                _nll2d_fwd_plain_finalize_kernel[(1, 1, 1)](
                    pout,
                    pwgt,
                    output,
                    total_weight,
                    reduction == 1,
                    triton.next_power_of_2(nprog),
                    nprog,
                    is_use_mask_zero=True,
                )
        return output, total_weight

    if reduction == 1:
        acc_dtype = (
            torch.float32
            if self.dtype in (torch.float16, torch.bfloat16, torch.float32)
            else None
        )
        total_out = xpu_sum(out, dtype=acc_dtype)
        if weight is None and not (0 <= ignore_index < C):
            exact_count = float(N * D)
            output = (total_out / exact_count).to(self.dtype)
            count_value = (
                exact_count
                if exact_count <= torch.finfo(self.dtype).max
                else float("inf")
            )
            total_weight = torch.full(
                [], count_value, dtype=self.dtype, device=self.device
            )
        else:
            total_weight_acc = xpu_sum(ignore_weight_tgt, dtype=acc_dtype)
            output = torch.empty([], dtype=self.dtype, device=self.device)
            total_weight = torch.empty([], dtype=self.dtype, device=self.device)
            with torch_device_fn.device(self.device):
                nll_loss_scalar_mean_kernel[(1, 1, 1)](
                    total_out,
                    total_weight_acc,
                    output,
                    total_weight,
                )
    else:
        total_out = xpu_sum(out)
        output = total_out.to(self.dtype)
        total_weight = torch.zeros([], dtype=self.dtype, device=self.device)

    return output, total_weight


class _NllLoss2dForwardFunction(torch.autograd.Function):
    """Autograd wrapper for the raw 3d+ forward (see ``_NllLossForwardFunction``)."""

    @staticmethod
    def forward(ctx, inp, target, weight, reduction, ignore_index):
        output, total_weight = _nll_loss2d_forward_raw(
            inp, target, weight, reduction, ignore_index
        )
        ctx.save_for_backward(inp, target, total_weight)
        ctx.weight = weight
        ctx.reduction = reduction
        ctx.ignore_index = ignore_index
        return output, total_weight

    @staticmethod
    def backward(ctx, grad_output, grad_total_weight):
        inp, target, total_weight = ctx.saved_tensors
        grad_input = nll_loss2d_backward(
            grad_output,
            inp,
            target,
            weight=ctx.weight,
            reduction=ctx.reduction,
            ignore_index=ctx.ignore_index,
            total_weight=total_weight,
        )
        return grad_input, None, None, None, None


def nll_loss2d_forward(self, target, weight=None, reduction=1, ignore_index=-100):
    logger.debug("GEMS_KUNLUNXIN NLL_LOSS2D_FWD")
    if self.numel() == 0:
        return _nll_loss2d_forward_raw(self, target, weight, reduction, ignore_index)
    return _NllLoss2dForwardFunction.apply(
        self, target, weight, reduction, ignore_index
    )


def nll_loss2d_backward(
    grad_output,
    self,
    target,
    weight=None,
    reduction=1,
    ignore_index=-100,
    total_weight=None,
):
    logger.debug("GEMS_KUNLUNXIN NLL_LOSS2D_BWD")
    if self.numel() == 0:
        return torch.empty_like(self)
    N, C = self.shape[0], self.shape[1]
    D = self.numel() // (N * C)

    grad_output = grad_output.contiguous()
    target_flat = target.reshape(N, D).contiguous()
    weight = None if weight is None else weight.contiguous()

    grad_input = torch.empty_like(self).contiguous()
    zero_(grad_input)

    flat_block = _nll2d_bwd_flat_block(N * D)
    with torch_device_fn.device(self.device):
        if flat_block is not None:
            nll_loss2d_backward_flat_kernel[((N * D) // flat_block, 1, 1)](
                grad_output,
                target_flat,
                weight,
                grad_input.reshape(N, C, D),
                ignore_index,
                total_weight,
                C,
                reduction,
                D,
                flat_block,
            )
        else:
            grid = lambda meta: (triton.cdiv(N * D, meta["BLOCK_ND"]),)
            nll_loss2d_backward_kernel[grid](
                grad_output,
                target_flat,
                weight,
                grad_input.reshape(N, C, D),
                ignore_index,
                total_weight,
                N,
                C,
                D,
                reduction,
            )

    return grad_input


def nll_loss_nd_forward(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor = None,
    reduction: int = 1,
    ignore_index: int = -100,
):
    logger.debug("GEMS_KUNLUNXIN NLL_LOSS_ND_FWD")
    if input.numel() == 0:
        if reduction == 0:
            loss = torch.empty(target.shape, dtype=input.dtype, device=input.device)
        elif reduction == 1:
            loss = torch.full((), float("nan"), dtype=input.dtype, device=input.device)
        else:
            loss = torch.zeros((), dtype=input.dtype, device=input.device)
        total_weight = torch.zeros((), dtype=input.dtype, device=input.device)
        return loss, total_weight
    if input.dim() < 3:
        return nll_loss_forward(
            input, target, weight=weight, reduction=reduction, ignore_index=ignore_index
        )

    return nll_loss2d_forward(
        input, target, weight=weight, reduction=reduction, ignore_index=ignore_index
    )


def nll_loss_nd_backward(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor = None,
    reduction: int = 1,
    ignore_index: int = -100,
    total_weight: torch.Tensor = None,
):
    logger.debug("GEMS_KUNLUNXIN NLL_LOSS_ND_BWD")
    if input.numel() == 0:
        return torch.empty_like(input)
    if input.dim() < 3:
        return nll_loss_backward(
            grad_output,
            input,
            target,
            weight=weight,
            reduction=reduction,
            ignore_index=ignore_index,
            total_weight=total_weight,
        )

    return nll_loss2d_backward(
        grad_output,
        input,
        target,
        weight=weight,
        reduction=reduction,
        ignore_index=ignore_index,
        total_weight=total_weight,
    )


class _NllLoss2dAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, self, target, weight, reduction, ignore_index):
        output, total_weight = _nll_loss2d_forward_raw(
            self, target, weight, reduction, ignore_index
        )
        ctx.reduction = reduction
        ctx.ignore_index = ignore_index
        ctx.save_for_backward(self, target, weight, total_weight)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        self, target, weight, total_weight = ctx.saved_tensors
        grad_input = nll_loss2d_backward(
            grad_output,
            self,
            target,
            weight=weight,
            reduction=ctx.reduction,
            ignore_index=ctx.ignore_index,
            total_weight=total_weight,
        )
        return grad_input, None, None, None, None


def nll_loss2d(self, target, weight=None, reduction=1, ignore_index=-100):
    logger.debug("GEMS_KUNLUNXIN NLL_LOSS2D")
    return _NllLoss2dAutograd.apply(self, target, weight, reduction, ignore_index)
