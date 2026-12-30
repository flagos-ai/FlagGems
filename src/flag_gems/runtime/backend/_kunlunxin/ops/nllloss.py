import logging
import weakref
from collections import OrderedDict

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.kernel_utils import copy_tensor as _copy_tensor_elements
from flag_gems.utils.kernel_utils import strided_offset as _strided_offset

from .sum import sum as xpu_sum

logger = logging.getLogger(__name__)


def _nll_contiguous(x, shape=None):
    """Return a contiguous copy of ``x`` without aten::clone/contiguous."""
    if x is None:
        return None
    if shape is not None:
        shape = tuple(shape)
        if tuple(x.shape) == shape:
            return x if x.is_contiguous() else _copy_tensor_elements(x)
        if x.is_contiguous():
            return x.view(shape)
        return _copy_tensor_elements(x, shape=shape)
    return x if x.is_contiguous() else _copy_tensor_elements(x)


@triton.jit(do_not_specialize=["ignore_index"])
def _nll2d_target_bounds_kernel(
    tgt_ptr,
    flags_ptr,
    numel,
    C,
    ignore_index,
    shape: tl.constexpr,
    strides: tl.constexpr,
    contiguous: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    if contiguous:
        tgt = tl.load(tgt_ptr + offs, mask=mask, other=0).to(tl.int64)
    else:
        tgt = tl.load(
            tgt_ptr + _strided_offset(offs, shape, strides), mask=mask, other=0
        ).to(tl.int64)
    bad = mask & (tgt != ignore_index) & ((tgt < 0) | (tgt >= C))
    tl.store(flags_ptr + pid, tl.sum(bad.to(tl.int32), 0))


@triton.jit
def _nll2d_target_bounds_reduce_kernel(
    flags_ptr, valid_ptr, nprog, BLOCK: tl.constexpr
):
    lane = tl.arange(0, BLOCK)
    total = tl.zeros([], dtype=tl.int32)
    for start in range(0, nprog, BLOCK):
        idx = start + lane
        total += tl.sum(
            tl.load(flags_ptr + idx, mask=idx < nprog, other=0).to(tl.int32), 0
        )
    tl.store(valid_ptr, (total == 0).to(tl.int32))


_VALIDATED_TARGETS = OrderedDict()
_VALIDATED_TARGETS_MAX = 8


def _target_validation_key(target, C, ignore_index):
    """Cache key for a passing bounds check, or ``None`` if uncacheable.

    Reading the check result back with ``.item()`` synchronises the device
    (measured 50-150us on this backend), which dominates this operator's
    latency.  The bounds check depends only on the target contents plus ``C``
    and ``ignore_index``, so a passing result is remembered while the same
    tensor object is alive and its version counter is unchanged.  In-place
    updates bump the version counter and views share it; inference tensors do
    not track a version counter and are re-checked on every call.

    The anchor is the base tensor for a view, because the dispatcher wrappers
    (e.g. ``aten::nll_loss_nd`` reshapes a 3D target to a 4D view before
    calling ``aten::nll_loss2d``) hand us a fresh view object on every call
    with the same storage and version counter.  Keeping the base tensor alive
    through the weak reference also prevents the storage pointer from being
    recycled while its cached validation result is still recorded.
    """
    try:
        version = target._version
    except Exception:
        return None
    base = target._base
    anchor = target if base is None else base
    return (
        id(anchor),
        version,
        C,
        ignore_index,
        target.dtype,
        tuple(target.shape),
        tuple(target.stride()),
        target.data_ptr(),
        target.device,
    )


def _validate_nll2d_targets(inp, target, weight, ignore_index):
    if target.dtype not in (torch.int64, torch.uint8):
        raise RuntimeError("nll_loss2d expects an int64 or uint8 target")
    if inp.device != target.device or (
        weight is not None and weight.device != inp.device
    ):
        raise RuntimeError("input, target and weight must be on the same device")
    count = target.numel()
    if not count:
        return
    C = inp.shape[1]
    key = _target_validation_key(target, C, ignore_index)
    base = target._base
    anchor = target if base is None else base
    if key is not None:
        entry = _VALIDATED_TARGETS.get(key)
        if entry is not None and entry() is anchor:
            _VALIDATED_TARGETS.move_to_end(key)
            return
    block = 1024
    nprog = triton.cdiv(count, block)
    flags = torch.empty((nprog,), dtype=torch.int32, device=target.device)
    valid = torch.empty((), dtype=torch.int32, device=target.device)
    with torch_device_fn.device(target.device):
        _nll2d_target_bounds_kernel[(nprog,)](
            target,
            flags,
            count,
            C,
            ignore_index,
            tuple(target.shape),
            tuple(target.stride()),
            target.is_contiguous(),
            block,
        )
        _nll2d_target_bounds_reduce_kernel[(1,)](flags, valid, nprog, 256)
    if not valid.item():
        raise IndexError("Target is out of bounds")
    if key is not None:
        _VALIDATED_TARGETS[key] = weakref.ref(anchor)
        _VALIDATED_TARGETS.move_to_end(key)
        while len(_VALIDATED_TARGETS) > _VALIDATED_TARGETS_MAX:
            _VALIDATED_TARGETS.popitem(last=False)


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
    ignore_mask = (tgt != ignore_index) & mask_n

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


_NLL_REDUCE_TILE = 8192
_NLL_REDUCE_MAX_TILES = 2
_NLL_FWD_BLOCK_SMALL = 256
_NLL_FWD_BLOCK_LARGE = 512
_NLL_FWD_BLOCK_SWITCH = 1024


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
    mask_block = offset_nd < N * D
    offset_safe = tl.minimum(offset_nd, N * D - 1)
    offset_d = offset_safe % D
    offset_n = offset_safe // D

    tgt = tl.load(tgt_ptr + offset_n * D + offset_d)
    ignore_mask = (tgt != ignore_index) & mask_block
    tgt_safe = tl.where(ignore_mask, tgt, 0)

    if wgt_ptr is None:
        wgt_tgt = ignore_mask.to(tl.float32)
    else:
        wgt_tgt = tl.load(wgt_ptr + tgt_safe).to(tl.float32)
        wgt_tgt = tl.where(ignore_mask, wgt_tgt, 0.0)

    inp_tgt_ptrs = inp_ptr + offset_n * C * D + tgt_safe * D + offset_d
    inp_tgt = tl.load(inp_tgt_ptrs).to(tl.float32)
    inp_tgt = tl.where(ignore_mask, inp_tgt, 0.0)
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
    ignore_mask = tgt != ignore_index
    tgt_safe = tl.where(ignore_mask, tgt, 0)

    if wgt_ptr is None:
        wgt_tgt = tl.where(ignore_mask, 1.0, 0.0)
    else:
        wgt_tgt = tl.load(wgt_ptr + tgt_safe).to(tl.float32)
        wgt_tgt = tl.where(ignore_mask, wgt_tgt, 0.0)

    inp_tgt_ptrs = inp_ptr + rows * (C * D) + tgt_safe * D + cols
    inp_tgt = tl.load(inp_tgt_ptrs).to(tl.float32)
    inp_tgt = tl.where(ignore_mask, inp_tgt, 0.0)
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


def _nll2d_reduce_flat_block(M):
    """Flat block for the fused reduced path (`reduction != 0`).

    The fused kernel sums each program's tile in registers, so the wider
    4096-lane tile that loses on the store path wins once `M > 32768`:
    M=131072 measured 47.7us (4096) vs 51.8us (2048) with the sum included.
    Smaller `M` keep the store-path optimum.
    """
    if M > 32768:
        for block in (4096, 2048, 1024, 512, 256, 128):
            if M % block == 0:
                return block
    return _nll2d_flat_block(M)


_NLL2D_WGT_REP_CAP = 32
_NLL2D_WGT_REP_BUDGET = 262144
_WEIGHT_REP_CACHE = OrderedDict()
_WEIGHT_REP_CACHE_MAX = 4


def _nll2d_weight_rep_factor(C):
    """Number of weight copies used to fan out the weight gather.

    A discrete gather whose lanes hit the same address serialises on this
    backend (~4.5 ns per repeated lane), which made the weighted path up to
    ~16x slower than the unweighted one when the target table is small.  Each
    lane reads copy ``offset % REP`` of the weight vector instead, so lanes
    with the same target still touch distinct addresses.  ``REP`` is a power
    of two so the modulo stays a mask, and the replicated table is capped at
    ~1 MiB (fp32).
    """
    rep = min(_NLL2D_WGT_REP_BUDGET // max(int(C), 1), _NLL2D_WGT_REP_CAP)
    if rep < 2:
        return 1
    return 1 << (rep.bit_length() - 1)


@libentry()
@triton.jit
def _nll2d_wgt_replicate_kernel(wgt_ptr, out_ptr, C, BLOCK: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_k = tl.program_id(1)
    off = pid_c * BLOCK + tl.arange(0, BLOCK)
    mask = off < C
    v = tl.load(wgt_ptr + off, mask=mask)
    tl.store(out_ptr + pid_k * C + off, v, mask=mask)


def _nll2d_replicated_weight(weight, rep):
    """Tile ``weight`` ``rep`` times, memoised for an unchanged weight tensor.

    Replicating the table costs one small device copy, so the result is kept
    while the same tensor object is alive and its version counter is
    unchanged (same contract as the target-validation cache: in-place updates
    bump the counter and views share it; inference tensors are rebuilt).
    """
    C = weight.numel()
    key = None
    try:
        key = (
            id(weight),
            weight._version,
            rep,
            weight.dtype,
            weight.device,
            weight.data_ptr(),
        )
    except Exception:
        key = None
    if key is not None:
        entry = _WEIGHT_REP_CACHE.get(key)
        if entry is not None:
            if entry[0]() is weight:
                _WEIGHT_REP_CACHE.move_to_end(key)
                return entry[1]
            del _WEIGHT_REP_CACHE[key]
    table = torch.empty((rep * C,), dtype=weight.dtype, device=weight.device)
    block = 1024
    with torch_device_fn.device(weight.device):
        _nll2d_wgt_replicate_kernel[(triton.cdiv(C, block), rep)](
            weight, table, C, block
        )
    if key is not None:
        _WEIGHT_REP_CACHE[key] = (weakref.ref(weight), table)
        _WEIGHT_REP_CACHE.move_to_end(key)
        while len(_WEIGHT_REP_CACHE) > _WEIGHT_REP_CACHE_MAX:
            _WEIGHT_REP_CACHE.popitem(last=False)
    return table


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
_NLL2D_EXACT_TILE_CAP = 128
_NLL2D_REDUCE_PROG_CAP = 8192


def _nll2d_exact_tiles(M):
    """Return `(ntiles, TL)` if `M` elements tile exactly (no padding), else
    `None`.  A single tile is reduced by the one-program kernel; larger counts
    use the grid-parallel partial path (one tile per program; `ntiles <=
    `_NLL2D_EXACT_TILE_CAP`) plus the finalize kernel.  Both reduced paths
    require fully unmasked tiles, i.e. `M % TL == 0`."""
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
    ignore_mask = (tgt != ignore_index) & mask_block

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
    # Load the target through a clamped offset instead of a masked int64
    # load: on this backend a masked load can corrupt the derived predicate,
    # which then lets padded lanes contribute to the stores and sums.
    offsets_safe = tl.minimum(offsets_n, N - 1)
    tgt = tl.load(tgt_ptr + offsets_safe)
    ignore_mask = (tgt != ignore_index) & mask_n
    tgt_safe = tl.where(ignore_mask, tgt, 0)

    if wgt_ptr is None:
        wgt_tgt = tl.where(ignore_mask, 1.0, 0.0)
    else:
        wgt_tgt = tl.load(wgt_ptr + tgt_safe).to(tl.float32)
        wgt_tgt = tl.where(ignore_mask, wgt_tgt, 0.0)

    inp_tgt_ptrs = inp_ptr + offsets_safe * C + tgt_safe
    inp_tgt = tl.load(inp_tgt_ptrs).to(tl.float32)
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
    REP: tl.constexpr = 1,
):
    pid_nd = tl.program_id(0)
    offset_nd = pid_nd * BLOCK_ND + tl.arange(0, BLOCK_ND)

    tgt = tl.load(tgt_ptr + offset_nd)
    ignore_mask = tgt != ignore_index
    tgt_safe = tl.where(ignore_mask, tgt, 0)

    if wgt_ptr is None:
        wgt_tgt = tl.where(ignore_mask, 1.0, 0.0)
    else:
        if REP > 1:
            # Spread lanes across `REP` copies of the small weight vector: a
            # gather whose lanes share one address serialises per lane on this
            # backend, and the copies keep the addresses distinct.
            wgt_ptr = wgt_ptr + (offset_nd % REP) * C
        wgt_tgt = tl.load(wgt_ptr + tgt_safe).to(tl.float32)
        wgt_tgt = tl.where(ignore_mask, wgt_tgt, 0.0)

    offset_d = offset_nd % D
    offset_n = offset_nd // D
    inp_tgt_ptrs = inp_ptr + offset_n * C * D + tgt_safe * D + offset_d
    inp_tgt = tl.load(inp_tgt_ptrs).to(tl.float32)
    inp_tgt = tl.where(ignore_mask, inp_tgt, 0.0)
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
    TL: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * TL + tl.arange(0, TL)
    o = tl.load(out_ptr + off).to(tl.float32)
    w = tl.load(wgt_ptr + off).to(tl.float32)
    tl.store(pout_ptr + pid, tl.sum(o))
    tl.store(pwgt_ptr + pid, tl.sum(w))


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


@triton.jit(do_not_specialize=["ignore_index"])
def _nll_fwd_reduce_fused_kernel(
    inp_ptr,
    tgt_ptr,
    wgt_ptr,
    out_ptr,
    wgt_sum_ptr,
    ignore_index,
    N,
    C,
    reduction: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SINGLE: tl.constexpr,
):
    """Reduced forward for 1D/2D input: sum the block's losses and weights.

    Each program handles one `BLOCK_N` (<=512-lane) tile in a single reduction
    pass.  `SINGLE=True` writes the final scalars directly; otherwise the
    per-program partials go to `out_ptr`/`wgt_sum_ptr` (fp32) for the finalize
    kernel.  Keeping one reduction per program avoids the multi-reduction
    shared-memory hazard of the old static multi-tile loop.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs < N
    offs_safe = tl.minimum(offs, N - 1)
    tgt = tl.load(tgt_ptr + offs_safe)
    keep = (tgt != ignore_index) & mask_n
    tgt_safe = tl.where(keep, tgt, 0)

    if wgt_ptr is None:
        wgt = tl.where(keep, 1.0, 0.0)
    else:
        wgt = tl.load(wgt_ptr + tgt_safe).to(tl.float32)
        wgt = tl.where(keep, wgt, 0.0)

    val = tl.load(inp_ptr + offs_safe * C + tgt_safe).to(tl.float32)
    val = tl.where(keep, val, 0.0)
    loss = val * wgt * -1

    sum_o = tl.sum(loss)
    sum_w = tl.sum(wgt)
    if SINGLE:
        if reduction == 1:
            res = sum_o / sum_w
        else:
            res = sum_o
        tl.store(out_ptr, res.to(out_ptr.dtype.element_ty))
        tl.store(wgt_sum_ptr, sum_w.to(wgt_sum_ptr.dtype.element_ty))
    else:
        tl.store(out_ptr + pid, sum_o)
        tl.store(wgt_sum_ptr + pid, sum_w)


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

    BLOCK_N = _nll_fwd_block(N)
    fused = False
    if reduction != 0:
        TL = min(_NLL_REDUCE_TILE, triton.next_power_of_2(N))
        ntiles = triton.cdiv(N, TL)
        fused = ntiles <= _NLL_REDUCE_MAX_TILES

    if fused:
        n_blocks = triton.cdiv(N, BLOCK_N)
        output = torch.empty([], dtype=self.dtype, device=self.device)
        total_weight = torch.empty([], dtype=self.dtype, device=self.device)
        with torch_device_fn.device(self.device):
            if n_blocks == 1:
                _nll_fwd_reduce_fused_kernel[(1, 1, 1)](
                    self,
                    target,
                    weight,
                    output,
                    total_weight,
                    ignore_index,
                    N,
                    C,
                    reduction,
                    BLOCK_N,
                    True,
                )
            else:
                pout = torch.empty((n_blocks,), dtype=torch.float32, device=self.device)
                pwgt = torch.empty((n_blocks,), dtype=torch.float32, device=self.device)
                _nll_fwd_reduce_fused_kernel[(n_blocks, 1, 1)](
                    self,
                    target,
                    weight,
                    pout,
                    pwgt,
                    ignore_index,
                    N,
                    C,
                    reduction,
                    BLOCK_N,
                    False,
                )
                _nll2d_fwd_plain_finalize_kernel[(1, 1, 1)](
                    pout,
                    pwgt,
                    output,
                    total_weight,
                    reduction == 1,
                    triton.next_power_of_2(n_blocks),
                    n_blocks,
                )
        return output, total_weight

    out = torch.empty(shape, dtype=self.dtype, device=self.device)
    ignore_weight_tgt = None
    if reduction != 0:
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
            False,
        )

    if reduction == 0:
        return out, torch.zeros([], dtype=self.dtype, device=self.device)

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
        grad_input = nll_loss_forward_backward(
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


@triton.jit(do_not_specialize=["ignore_index"])
def _nll2d_fwd_reduce_fused_kernel(
    inp_ptr,
    tgt_ptr,
    wgt_ptr,
    out_ptr,
    wgt_sum_ptr,
    ignore_index,
    C,
    reduction: tl.constexpr,
    D: tl.constexpr,
    BLOCK_ND: tl.constexpr,
    REP: tl.constexpr = 1,
    SINGLE: tl.constexpr = False,
):
    """Reduced flat 3D+ forward: sum each program's tile of losses/weights.

    Same tile math as `_nll2d_fwd_plain_flat_kernel`, but the per-program
    result is the two tile sums so the full out/weight buffers never need to
    be written.  `SINGLE=True` (one program) stores the final scalars.
    """
    pid = tl.program_id(0)
    offset_nd = pid * BLOCK_ND + tl.arange(0, BLOCK_ND)
    if REP > 1:
        wgt_ptr = wgt_ptr + (offset_nd % REP) * C
    tgt = tl.load(tgt_ptr + offset_nd)
    keep = tgt != ignore_index
    tgt_safe = tl.where(keep, tgt, 0)

    if wgt_ptr is None:
        wgt = tl.where(keep, 1.0, 0.0)
    else:
        wgt = tl.load(wgt_ptr + tgt_safe).to(tl.float32)
        wgt = tl.where(keep, wgt, 0.0)

    offset_d = offset_nd % D
    offset_n = offset_nd // D
    val = tl.load(inp_ptr + offset_n * C * D + tgt_safe * D + offset_d).to(tl.float32)
    val = tl.where(keep, val, 0.0)
    loss = val * wgt * -1

    sum_o = tl.sum(loss)
    sum_w = tl.sum(wgt)
    if SINGLE:
        if reduction == 1:
            res = sum_o / sum_w
        else:
            res = sum_o
        tl.store(out_ptr, res.to(out_ptr.dtype.element_ty))
        tl.store(wgt_sum_ptr, sum_w.to(wgt_sum_ptr.dtype.element_ty))
    else:
        tl.store(out_ptr + pid, sum_o)
        tl.store(wgt_sum_ptr + pid, sum_w)


def _nll_loss2d_forward_raw(self, target, weight=None, reduction=1, ignore_index=-100):
    logger.debug("GEMS_KUNLUNXIN NLL_LOSS2D_FWD")
    assert self.ndim >= 3, "Invalid input ndim"
    _validate_nll2d_targets(self, target, weight, ignore_index)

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
    self_flat = _nll_contiguous(self, shape=(N, C, D))
    target_flat = _nll_contiguous(target, shape=(N, D))
    weight = _nll_contiguous(weight)

    block_d = _nll2d_block_d(D)
    flat_block = _nll2d_flat_block(N * D)
    reduce_flat_block = (
        _nll2d_reduce_flat_block(N * D) if reduction != 0 else flat_block
    )
    if reduce_flat_block is not None and reduction != 0:
        flat_block = reduce_flat_block
        nprog = (N * D) // flat_block
        if nprog <= _NLL2D_REDUCE_PROG_CAP:
            wgt_rep = 1
            wgt_table = weight
            if weight is not None:
                wgt_rep = _nll2d_weight_rep_factor(C)
                if wgt_rep > 1:
                    wgt_table = _nll2d_replicated_weight(weight, wgt_rep)
            output = torch.empty([], dtype=self.dtype, device=self.device)
            total_weight = torch.empty([], dtype=self.dtype, device=self.device)
            if nprog == 1:
                with torch_device_fn.device(self.device):
                    _nll2d_fwd_reduce_fused_kernel[(1, 1, 1)](
                        self_flat,
                        target_flat,
                        wgt_table,
                        output,
                        total_weight,
                        ignore_index,
                        C,
                        reduction,
                        D,
                        flat_block,
                        REP=wgt_rep,
                        SINGLE=True,
                    )
                return output, total_weight
            pout = torch.empty((nprog,), dtype=torch.float32, device=self.device)
            pwgt = torch.empty((nprog,), dtype=torch.float32, device=self.device)
            with torch_device_fn.device(self.device):
                _nll2d_fwd_reduce_fused_kernel[(nprog, 1, 1)](
                    self_flat,
                    target_flat,
                    wgt_table,
                    pout,
                    pwgt,
                    ignore_index,
                    C,
                    reduction,
                    D,
                    flat_block,
                    REP=wgt_rep,
                    SINGLE=False,
                )
                _nll2d_fwd_plain_finalize_kernel[(1, 1, 1)](
                    pout,
                    pwgt,
                    output,
                    total_weight,
                    reduction == 1,
                    triton.next_power_of_2(nprog),
                    nprog,
                )
            return output, total_weight

    out = torch.empty((N, D), dtype=self.dtype, device=self.device)
    exact = _nll2d_exact_tiles(N * D) if reduction != 0 else None
    ignore_weight_tgt = None
    if reduction != 0:
        ignore_weight_tgt = torch.empty((N, D), dtype=self.dtype, device=self.device)

    with torch_device_fn.device(self.device):
        if flat_block is not None:
            wgt_rep = 1
            wgt_table = weight
            if weight is not None:
                wgt_rep = _nll2d_weight_rep_factor(C)
                if wgt_rep > 1:
                    wgt_table = _nll2d_replicated_weight(weight, wgt_rep)
            _nll2d_fwd_plain_flat_kernel[((N * D) // flat_block, 1, 1)](
                self_flat,
                target_flat,
                wgt_table,
                out,
                ignore_weight_tgt,
                ignore_index,
                C,
                reduction,
                D,
                flat_block,
                REP=wgt_rep,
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
            if ntiles == 1:
                _nll_fwd_plain_reduce_kernel[(1, 1, 1)](
                    out,
                    wgt_buf,
                    output,
                    total_weight,
                    reduction == 1,
                    1,
                    tl_width,
                )
            else:
                pout = torch.empty((ntiles,), dtype=torch.float32, device=self.device)
                pwgt = torch.empty((ntiles,), dtype=torch.float32, device=self.device)
                _nll2d_fwd_plain_partial_reduce_kernel[(ntiles, 1, 1)](
                    out,
                    wgt_buf,
                    pout,
                    pwgt,
                    tl_width,
                )
                _nll2d_fwd_plain_finalize_kernel[(1, 1, 1)](
                    pout,
                    pwgt,
                    output,
                    total_weight,
                    reduction == 1,
                    triton.next_power_of_2(ntiles),
                    ntiles,
                )
        return output, total_weight

    if reduction == 1:
        acc_dtype = (
            torch.float32
            if self.dtype in (torch.float16, torch.bfloat16, torch.float32)
            else None
        )
        total_out = xpu_sum(out, dtype=acc_dtype)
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
        ctx.mark_non_differentiable(total_weight)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(inp, target, total_weight, weight)
        ctx.reduction = reduction
        ctx.ignore_index = ignore_index
        return output, total_weight

    @staticmethod
    def backward(ctx, grad_output, grad_total_weight):
        if grad_output is None:
            return (None,) * 5
        inp, target, total_weight, weight = ctx.saved_tensors
        grad_input = nll_loss2d_forward_backward(
            grad_output,
            inp,
            target,
            weight=weight,
            reduction=ctx.reduction,
            ignore_index=ctx.ignore_index,
            total_weight=total_weight,
        )
        return grad_input, None, None, None, None


def nll_loss2d_forward(self, target, weight=None, reduction=1, ignore_index=-100):
    logger.debug("GEMS_KUNLUNXIN NLL_LOSS2D_FWD")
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
        return torch.empty(self.shape, dtype=self.dtype, device=self.device)
    N, C = self.shape[0], self.shape[1]
    D = self.numel() // (N * C)

    grad_output = _nll_contiguous(grad_output, shape=(N, D) if reduction == 0 else None)
    target_flat = _nll_contiguous(target, shape=(N, D))
    weight = _nll_contiguous(weight)

    grad_input = torch.empty(self.shape, dtype=self.dtype, device=self.device)
    n_elems = grad_input.numel()
    fill_block = (
        _NLL_BWD_FILL_BLOCK if n_elems > _NLL_BWD_FILL_BLOCK else _NLL_BWD_FILL_SMALL
    )
    with torch_device_fn.device(self.device):
        nll_loss_zero_kernel[(triton.cdiv(n_elems, fill_block),)](
            grad_input, n_elems, fill_block
        )

    flat_block = _nll2d_bwd_flat_block(N * D)
    with torch_device_fn.device(self.device):
        if flat_block is not None:
            nll_loss2d_backward_flat_kernel[((N * D) // flat_block, 1, 1)](
                grad_output,
                target_flat,
                weight,
                grad_input,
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
                grad_input,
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


# Autograd and explicit ATen backward use the same KLX kernel.
nll_loss_forward_backward = nll_loss_backward


# Autograd and explicit ATen backward use the same KLX kernel.
nll_loss2d_forward_backward = nll_loss2d_backward
