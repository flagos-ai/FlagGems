import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_ROWS_TILE = 128
_SAMP_TILE = 128
_RANK_TILE = 64
_MAX_SCAN = 8192


@libentry()
@triton.jit(do_not_specialize=["padding_idx"])
def _ebdb_count_kernel(
    indices_ptr,
    tile_count_ptr,
    num_samples,
    num_weights,
    padding_idx,
    NWP: tl.constexpr,
    BW: tl.constexpr,
    NS: tl.constexpr,
):
    """Per-(sample-tile, row-block) histogram slice: [BW rows x NS samples].

    The count is the only dense ``rows x samples`` stage of the CSR build.
    Same (NS, NWP) parametrisation as the rank kernel, so ``tile_count`` rows
    align with the rank windows.
    """
    tid = tl.program_id(0)
    rid = tl.program_id(1)
    rows = (rid * BW + tl.arange(0, BW))[:, None]
    sp = (tid * NS + tl.arange(0, NS))[None, :]
    live = sp < num_samples
    sp_safe = tl.where(live, sp, num_samples - 1)
    iv = tl.load(indices_ptr + sp_safe).to(tl.int32)
    good = live & (iv != padding_idx) & (iv >= 0) & (iv < num_weights)
    hit = (iv == rows) & good
    cnt = tl.sum(hit.to(tl.int32), axis=1, keep_dims=True)
    tl.store(tile_count_ptr + tid * NWP + rows, cnt)


@libentry()
@triton.jit
def _ebdb_tile_prefix_total_kernel(
    tile_count_ptr,
    counts_ptr,
    prefix_ptr,
    start_ptr,
    meta_ptr,
    NWP: tl.constexpr,
    BW: tl.constexpr,
    NT: tl.constexpr,
    DO_SCAN: tl.constexpr,
):
    """Per-row chunk: exclusive per-tile prefix + total row count (one pass).

    With ``DO_SCAN`` (single row block, i.e. the whole row range lives in one
    program) the in-register totals are also turned into the exclusive per-row
    start offsets and the packed meta ``(start | count<<32)``, removing the
    separate scan kernel launch.
    """
    rid = tl.program_id(0)
    rows = rid * BW + tl.arange(0, BW)
    acc = tl.zeros([BW], dtype=tl.int32)
    for u in range(NT):
        c = tl.load(tile_count_ptr + u * NWP + rows)
        tl.store(prefix_ptr + u * NWP + rows, acc)
        acc += c
    tl.store(counts_ptr + rows, acc)
    if DO_SCAN:
        s = tl.cumsum(acc.to(tl.float32), axis=0) - acc.to(tl.float32)
        s = s.to(tl.int32)
        tl.store(start_ptr + rows, s)
        tl.store(meta_ptr + rows, (acc.to(tl.int64) << 32) | s.to(tl.int64))


@libentry()
@triton.jit
def _ebdb_scan_kernel(counts_ptr, start_ptr, meta_ptr, TILE: tl.constexpr):
    """Exclusive per-row start + packed (start | count<<32) meta in one pass."""
    off = tl.arange(0, TILE)
    c = tl.load(counts_ptr + off).to(tl.float32)
    inclusive = tl.cumsum(c, axis=0)
    s = (inclusive - c).to(tl.int32)
    tl.store(start_ptr + off, s)
    meta = (c.to(tl.int32).to(tl.int64) << 32) | s.to(tl.int64)
    tl.store(meta_ptr + off, meta)


@libentry()
@triton.jit(do_not_specialize=["padding_idx"])
def _ebdb_rank_kernel(
    indices_ptr,
    o2b_ptr,
    start_ptr,
    prefix_ptr,
    packed_ptr,
    num_samples,
    num_weights,
    padding_idx,
    NWP: tl.constexpr,
    TS: tl.constexpr,
    NS: tl.constexpr,
    WS: tl.constexpr,
):
    """Counting-sort rank: write packed64 sample records at global positions.

    ``packed[pos] = (bag << 32) | sid`` so the gather stages need a single
    int64 load per sample instead of two 32-bit loads plus the o2b indirection.

    ``WS`` is the count-tile -> rank-window ratio (128 // count_NS): the
    per-tile prefix is stored at count-tile granularity, so the rank window W
    reads ``prefix[W * WS]``.
    """
    pid = tl.program_id(0)
    s = (pid * TS + tl.arange(0, TS))[:, None]
    live = s < num_samples
    s_safe = tl.where(live, s, num_samples - 1)
    iv = tl.load(indices_ptr + s_safe).to(tl.int32)
    good = live & (iv != padding_idx) & (iv >= 0) & (iv < num_weights)
    tile = pid // (NS // TS)
    sp = (tile * NS + tl.arange(0, NS))[None, :]
    live2 = sp < num_samples
    sp_safe2 = tl.where(live2, sp, num_samples - 1)
    jv = tl.load(indices_ptr + sp_safe2).to(tl.int32)
    earlier = (jv == iv) & (sp < s) & live2
    rank = tl.sum(earlier.to(tl.int32), axis=1, keep_dims=True)
    row_safe = tl.where(good, iv, 0)
    base = tl.load(start_ptr + row_safe) + tl.load(
        prefix_ptr + tile * WS * NWP + row_safe
    )
    pos = base + rank
    dst = tl.where(good, pos, num_samples + s)
    bag = tl.load(o2b_ptr + s_safe).to(tl.int64) & 0xFFFFFFFF
    pv = (bag << 32) | s.to(tl.int64)
    tl.store(packed_ptr + dst, pv)


@libentry()
@triton.jit
def _ebdb_gather_row_kernel(
    grad_ptr,
    bag_ptr,
    psw_ptr,
    meta_ptr,
    pk_ptr,
    out_ptr,
    MODE_MEAN: tl.constexpr,
    HAS_PSW: tl.constexpr,
    SGBF: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
):
    """Row gather, NCB == 1 (D <= BD): one program per row.

    The row header comes from a single packed int64 load (start | count<<32);
    each sample is one packed int64 load (bag<<32 | sid).  The gradient load
    ``grad[bag * D + cols]`` stays affine-contiguous with a scalar base.
    """
    row = tl.program_id(0)
    cols = tl.arange(0, BD)
    md = tl.load(meta_ptr + row)
    start = md.to(tl.int32)
    cnt = (md >> 32).to(tl.int32)
    freq = 1.0
    if SGBF:
        freq = 1.0 / tl.where(cnt > 1, cnt.to(tl.float32), 1.0)
    acc = tl.zeros([BD], dtype=tl.float32)
    for k in range(0, cnt):
        v = tl.load(pk_ptr + start + k)
        bag = (v >> 32).to(tl.int32)
        sid = v.to(tl.int32)
        scale = freq
        if MODE_MEAN:
            bsz = tl.load(bag_ptr + bag).to(tl.float32)
            scale = scale / tl.where(bsz != 0.0, bsz, 1.0)
        if HAS_PSW:
            scale = scale * tl.load(psw_ptr + sid).to(tl.float32)
        g = tl.load(grad_ptr + bag * D + cols)
        acc += g.to(tl.float32) * scale
    tl.store(out_ptr + row * D + cols, acc.to(out_ptr.dtype.element_ty))


@libentry()
@triton.jit
def _ebdb_gather_row2_kernel(
    grad_ptr,
    bag_ptr,
    psw_ptr,
    meta_ptr,
    pk_ptr,
    out_ptr,
    MODE_MEAN: tl.constexpr,
    HAS_PSW: tl.constexpr,
    SGBF: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
):
    """Row gather, NCB == 2 (D == 2*BD): one program per row; sample loop once.

    Two explicit [BD] accumulators so the per-sample packed load and scalar
    scale computation are shared by both column blocks (avoids re-walking the
    CSR and doubling the int64 sample loads).
    """
    row = tl.program_id(0)
    cols0 = tl.arange(0, BD)
    cols1 = BD + tl.arange(0, BD)
    md = tl.load(meta_ptr + row)
    start = md.to(tl.int32)
    cnt = (md >> 32).to(tl.int32)
    freq = 1.0
    if SGBF:
        freq = 1.0 / tl.where(cnt > 1, cnt.to(tl.float32), 1.0)
    acc0 = tl.zeros([BD], dtype=tl.float32)
    acc1 = tl.zeros([BD], dtype=tl.float32)
    for k in range(0, cnt):
        v = tl.load(pk_ptr + start + k)
        bag = (v >> 32).to(tl.int32)
        sid = v.to(tl.int32)
        scale = freq
        if MODE_MEAN:
            bsz = tl.load(bag_ptr + bag).to(tl.float32)
            scale = scale / tl.where(bsz != 0.0, bsz, 1.0)
        if HAS_PSW:
            scale = scale * tl.load(psw_ptr + sid).to(tl.float32)
        g0 = tl.load(grad_ptr + bag * D + cols0)
        acc0 += g0.to(tl.float32) * scale
        g1 = tl.load(grad_ptr + bag * D + cols1)
        acc1 += g1.to(tl.float32) * scale
    tl.store(out_ptr + row * D + cols0, acc0.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + row * D + cols1, acc1.to(out_ptr.dtype.element_ty))


@libentry()
@triton.jit
def _ebdb_gather_row_col_kernel(
    grad_ptr,
    bag_ptr,
    psw_ptr,
    meta_ptr,
    pk_ptr,
    out_ptr,
    MODE_MEAN: tl.constexpr,
    HAS_PSW: tl.constexpr,
    SGBF: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
):
    """Row gather, NCB >= 3: grid (num_weights, NCB); packed loads."""
    row = tl.program_id(0)
    cols = tl.program_id(1) * BD + tl.arange(0, BD)
    md = tl.load(meta_ptr + row)
    start = md.to(tl.int32)
    cnt = (md >> 32).to(tl.int32)
    freq = 1.0
    if SGBF:
        freq = 1.0 / tl.where(cnt > 1, cnt.to(tl.float32), 1.0)
    acc = tl.zeros([BD], dtype=tl.float32)
    for k in range(0, cnt):
        v = tl.load(pk_ptr + start + k)
        bag = (v >> 32).to(tl.int32)
        sid = v.to(tl.int32)
        scale = freq
        if MODE_MEAN:
            bsz = tl.load(bag_ptr + bag).to(tl.float32)
            scale = scale / tl.where(bsz != 0.0, bsz, 1.0)
        if HAS_PSW:
            scale = scale * tl.load(psw_ptr + sid).to(tl.float32)
        g = tl.load(grad_ptr + bag * D + cols)
        acc += g.to(tl.float32) * scale
    tl.store(out_ptr + row * D + cols, acc.to(out_ptr.dtype.element_ty))


@libentry()
@triton.jit
def _ebdb_gather_flat_kernel(
    grad_ptr,
    bag_ptr,
    psw_ptr,
    meta_ptr,
    pk_ptr,
    out_ptr,
    total,
    MODE_MEAN: tl.constexpr,
    HAS_PSW: tl.constexpr,
    SGBF: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    flat = pid * BLOCK + tl.arange(0, BLOCK)
    inb = flat < total
    flat_safe = tl.where(inb, flat, 0)
    row = flat_safe // D
    col = flat_safe % D
    md = tl.load(meta_ptr + row)
    start = md.to(tl.int32)
    cnt = (md >> 32).to(tl.int32)
    cnt = tl.where(inb, cnt, 0)
    freq = tl.full([BLOCK], 1.0, tl.float32)
    if SGBF:
        denom = tl.where(cnt > 1, cnt.to(tl.float32), 1.0)
        freq = 1.0 / denom
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    k_max = tl.max(cnt)
    for k in range(k_max):
        act = k < cnt
        j = tl.where(act, start + k, 0)
        v = tl.load(pk_ptr + j)
        bag = (v >> 32).to(tl.int32)
        sid = v.to(tl.int32)
        scale = freq
        if MODE_MEAN:
            bsz = tl.load(bag_ptr + bag).to(tl.float32)
            scale = scale / tl.where(bsz != 0.0, bsz, 1.0)
        if HAS_PSW:
            scale = scale * tl.load(psw_ptr + sid).to(tl.float32)
        g = tl.load(grad_ptr + bag * D + col)
        acc += tl.where(act, g.to(tl.float32) * scale, 0.0)
    tl.store(out_ptr + flat, acc.to(out_ptr.dtype.element_ty))


@libentry()
@triton.jit
def _ebdb_max_kernel(
    grad_ptr,
    max_idx_ptr,
    out_ptr,
    total,
    num_bags,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    flat = pid * BLOCK + tl.arange(0, BLOCK)
    inb = flat < total
    flat_safe = tl.where(inb, flat, 0)
    row = flat_safe // D
    col = flat_safe % D
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for b in range(num_bags):
        mv = tl.load(max_idx_ptr + b * D + col).to(tl.int32)
        gv = tl.load(grad_ptr + b * D + col).to(tl.float32)
        acc += tl.where(inb & (mv == row), gv, 0.0)
    tl.store(out_ptr + flat, acc.to(out_ptr.dtype.element_ty))


def _pow2_block(width, lo=64, hi=128):
    """Largest power of two in [lo, hi] that divides ``width`` (None if none).

    ``hi`` is deliberately 128 (BD=256 fails to lower, uni_sram signature),
    and ``lo`` is 64 (tiles narrower than 64 lanes silently miscompile on
    this backend, see linalg_svdvals).
    """
    blk = min(hi, triton.next_power_of_2(width))
    while blk >= lo:
        if width % blk == 0:
            return blk
        blk //= 2
    return None


def _fast_path_kind(
    grad,
    indices,
    offset2bag,
    bag_size,
    maximum_indices,
    num_weights,
    mode,
    per_sample_weights,
):
    """Pure-metadata eligibility gate.

    Dispatches no operator at all: only shapes, strides, dtypes and contiguity
    are inspected.  Returning None means "let the generic implementation run".
    """
    if grad.ndim != 2 or not grad.is_contiguous():
        return None
    if int(num_weights) < 1:
        return None
    num_bags, dim = grad.shape
    n_samples = indices.numel()
    if n_samples < 1 or dim < 1 or num_bags < 1:
        return None
    if indices.dtype not in (torch.int32, torch.int64):
        return None
    if not indices.is_contiguous():
        return None
    if mode == 2:
        if maximum_indices is None or maximum_indices.ndim != 2:
            return None
        if tuple(maximum_indices.shape) != (num_bags, dim):
            return None
        if not maximum_indices.is_contiguous():
            return None
        if int(num_weights) * num_bags * dim > (1 << 27):
            return None
        return "max"
    if mode not in (0, 1):
        return None
    if int(num_weights) + 1 > _MAX_SCAN:
        return None
    if offset2bag.numel() != n_samples or not offset2bag.is_contiguous():
        return None
    if bag_size.numel() != num_bags or not bag_size.is_contiguous():
        return None
    if per_sample_weights is not None:
        if per_sample_weights.numel() != n_samples:
            return None
        if not per_sample_weights.is_contiguous():
            return None
    return "csr"


def _count_ns(n_samples):
    """Adaptive count sample-tile width (multiples of 8).

    The count kernel is latency-bound for small ``n_samples`` (one program
    walks a ``[BW x NS]`` tile); shrinking NS to just above the sample count
    cuts per-call cost ~3x for the small shapes.  The rank kernel keeps its
    128-wide window and reads the per-tile prefix at window stride
    ``WS = 128 // NS``, so any NS <= 128 that divides the rank window is safe.
    """
    if n_samples <= 16:
        return 16
    if n_samples <= 32:
        return 32
    if n_samples <= 256:
        return 64
    return 128


def _build_csr(indices, offset2bag, n_samples, num_weights, padding_idx):
    """count -> (exclusive per-tile prefix + totals) -> scan -> rank permutation.

    Together with ``counts``/``start`` it also produces:
    - ``meta``: per-row int64 ``(start | count<<32)`` for one-load row headers;
    - ``packed``: per-sorted-position int64 ``(bag<<32 | sid)``.
    """
    device = indices.device
    n_rows_pad = max(_ROWS_TILE, triton.next_power_of_2(num_weights))
    ns = _count_ns(n_samples)
    n_samp_tiles = triton.cdiv(n_samples, ns)
    n_row_blocks = n_rows_pad // _ROWS_TILE
    counts = torch.empty(n_rows_pad, dtype=torch.int32, device=device)
    start = torch.empty(n_rows_pad, dtype=torch.int32, device=device)
    meta = torch.empty(n_rows_pad, dtype=torch.int64, device=device)
    tile_count = torch.empty(
        n_samp_tiles * n_rows_pad, dtype=torch.int32, device=device
    )
    prefix = torch.empty(n_samp_tiles * n_rows_pad, dtype=torch.int32, device=device)
    _ebdb_count_kernel[(n_samp_tiles, n_row_blocks)](
        indices,
        tile_count,
        n_samples,
        num_weights,
        padding_idx,
        NWP=n_rows_pad,
        BW=_ROWS_TILE,
        NS=ns,
    )
    do_scan = n_row_blocks == 1
    _ebdb_tile_prefix_total_kernel[(n_row_blocks,)](
        tile_count,
        counts,
        prefix,
        start,
        meta,
        NWP=n_rows_pad,
        BW=_ROWS_TILE,
        NT=n_samp_tiles,
        DO_SCAN=do_scan,
    )
    if not do_scan:
        _ebdb_scan_kernel[(1,)](counts, start, meta, TILE=n_rows_pad)
    n_rank_blocks = triton.cdiv(n_samples, _RANK_TILE)
    packed = torch.empty(
        n_samples + n_rank_blocks * _RANK_TILE, dtype=torch.int64, device=device
    )
    _ebdb_rank_kernel[(n_rank_blocks,)](
        indices,
        offset2bag,
        start,
        prefix,
        packed,
        n_samples,
        num_weights,
        padding_idx,
        NWP=n_rows_pad,
        TS=_RANK_TILE,
        NS=_SAMP_TILE,
        WS=_SAMP_TILE // ns,
    )
    return counts, start, meta, packed


def _generic_impl(*args):
    from flag_gems.ops._embedding_bag_dense_backward import (
        _embedding_bag_dense_backward as _generic,
    )

    return _generic(*args)


def _embedding_bag_dense_backward(
    grad: torch.Tensor,
    indices: torch.Tensor,
    offset2bag: torch.Tensor,
    bag_size: torch.Tensor,
    maximum_indices: torch.Tensor,
    num_weights: int,
    scale_grad_by_freq: bool,
    mode: int,
    per_sample_weights: torch.Tensor = None,
    padding_idx: int = -1,
) -> torch.Tensor:
    logger.debug("GEMS_KUNLUNXIN _EMBEDDING_BAG_DENSE_BACKWARD")

    kind = _fast_path_kind(
        grad,
        indices,
        offset2bag,
        bag_size,
        maximum_indices,
        num_weights,
        int(mode),
        per_sample_weights,
    )
    if kind is None:
        return _generic_impl(
            grad,
            indices,
            offset2bag,
            bag_size,
            maximum_indices,
            num_weights,
            scale_grad_by_freq,
            mode,
            per_sample_weights,
            padding_idx,
        )

    device = grad.device
    num_bags, dim = grad.shape
    num_weights = int(num_weights)
    total = num_weights * dim

    if kind == "max":
        block = max(64, min(1024, triton.next_power_of_2(dim)))
        n_blocks = triton.cdiv(total, block)
        buf = torch.empty(n_blocks * block, dtype=grad.dtype, device=device)
        _ebdb_max_kernel[(n_blocks,)](
            grad,
            maximum_indices,
            buf,
            total,
            num_bags,
            D=dim,
            BLOCK=block,
        )
        return buf[:total].view(num_weights, dim)

    n_samples = indices.numel()
    pad = int(padding_idx)
    counts, start, meta, packed = _build_csr(
        indices, offset2bag, n_samples, num_weights, pad
    )

    mode_mean = int(mode) == 1
    has_psw = per_sample_weights is not None
    psw = per_sample_weights if has_psw else indices
    sgbf = bool(scale_grad_by_freq)

    block_d = _pow2_block(dim)
    if block_d is not None:
        out = torch.empty((num_weights, dim), dtype=grad.dtype, device=device)
        ncb = dim // block_d
        if ncb == 1:
            _ebdb_gather_row_kernel[(num_weights,)](
                grad,
                bag_size,
                psw,
                meta,
                packed,
                out,
                MODE_MEAN=mode_mean,
                HAS_PSW=has_psw,
                SGBF=sgbf,
                D=dim,
                BD=block_d,
            )
        elif ncb == 2:
            _ebdb_gather_row2_kernel[(num_weights,)](
                grad,
                bag_size,
                psw,
                meta,
                packed,
                out,
                MODE_MEAN=mode_mean,
                HAS_PSW=has_psw,
                SGBF=sgbf,
                D=dim,
                BD=block_d,
            )
        else:
            _ebdb_gather_row_col_kernel[(num_weights, ncb)](
                grad,
                bag_size,
                psw,
                meta,
                packed,
                out,
                MODE_MEAN=mode_mean,
                HAS_PSW=has_psw,
                SGBF=sgbf,
                D=dim,
                BD=block_d,
            )
        return out

    block = max(64, min(1024, triton.next_power_of_2(dim)))
    n_blocks = triton.cdiv(total, block)
    buf = torch.empty(n_blocks * block, dtype=grad.dtype, device=device)
    _ebdb_gather_flat_kernel[(n_blocks,)](
        grad,
        bag_size,
        psw,
        meta,
        packed,
        buf,
        total,
        MODE_MEAN=mode_mean,
        HAS_PSW=has_psw,
        SGBF=sgbf,
        D=dim,
        BLOCK=block,
    )
    return buf[:total].view(num_weights, dim)
