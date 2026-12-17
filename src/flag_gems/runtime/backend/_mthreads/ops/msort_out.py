"""Triton implementation of aten::msort.out (sort along dim 0, values only).

Strategy: one program owns BLOCK_R independent trailing columns and the whole
dim-0 extent N (padded to POW2_N).  Values are mapped to bijective monotone
integer keys (float bit transform + NaN canonicalisation to the max key), the key
tile is transposed so the sort axis is minor, sorted with tl.sort (bitonic
network) and transformed back.  Read-before-write inside one program keeps
identical-layout in-place aliasing (out is self) safe.

Tile rule: a 512-element program tile with one warp keeps the sort axis inside a
single warp (16 values per lane), so the bitonic exchanges are register moves and
shuffles instead of shared-memory layout conversions with block barriers.  Wider
sort axes scale the warp count with the tile so the per-lane element count stays
bounded at 16 - the regime that is both fastest and verified exact here.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

MAXK32 = 0x7FFFFFFF
MAXK64 = 0x7FFFFFFFFFFFFFFF
# Elements per program (16 per lane with a single warp).
TILE_ELEMS = 512
LANE_ELEMS = 8
LANE_WARPS = 4
# Values per lane at which the bitonic compare-exchange chain is shortest
# without leaving each warp with too little work (measured optimum).
CHAIN_ELEMS = 4
# Streaming multiprocessors of the MTT S5000 target; used to keep small column
# counts spread over the whole device.
NUM_SM = 60

_DT = {
    torch.float16: 0,
    torch.bfloat16: 1,
    torch.float32: 2,
    torch.float64: 3,
    torch.int8: 4,
    torch.uint8: 5,
    torch.int16: 6,
    torch.int32: 7,
    torch.int64: 8,
    torch.bool: 9,
}


@triton.jit
def _key_fwd(x, DT: tl.constexpr):
    """value -> order preserving integer key (all NaNs map to the max key)."""
    if DT == 2:  # float32
        b = x.to(tl.int32, bitcast=True)
        k = b ^ ((b >> 31) & 0x7FFFFFFF)
        k = tl.where(x != x, 0x7FFFFFFF, k)
    elif DT == 3:  # float64
        b = x.to(tl.int64, bitcast=True)
        k = b ^ ((b >> 63) & 0x7FFFFFFFFFFFFFFF)
        k = tl.where(x != x, 0x7FFFFFFFFFFFFFFF, k)
    elif DT == 0 or DT == 1:  # float16 / bfloat16
        b = x.to(tl.int16, bitcast=True).to(tl.int32)
        k = b ^ ((b >> 31) & 0x7FFF)
        k = tl.where(x != x, 0x7FFF, k)
    elif DT == 8:  # int64
        k = x.to(tl.int64)
    else:  # signed/unsigned 8/16/32-bit ints and bool
        k = x.to(tl.int32)
    return k


@triton.jit
def _key_inv(k, DT: tl.constexpr):
    """integer key -> exact original value (bit exact for floats)."""
    if DT == 2:
        b = k ^ ((k >> 31) & 0x7FFFFFFF)
        v = b.to(tl.float32, bitcast=True)
    elif DT == 3:
        b = k ^ ((k >> 63) & 0x7FFFFFFFFFFFFFFF)
        v = b.to(tl.float64, bitcast=True)
    elif DT == 0:
        b = k ^ ((k >> 31) & 0x7FFF)
        v = b.to(tl.int16).to(tl.float16, bitcast=True)
    elif DT == 1:
        b = k ^ ((k >> 31) & 0x7FFF)
        v = b.to(tl.int16).to(tl.bfloat16, bitcast=True)
    elif DT == 4:
        v = k.to(tl.int8)
    elif DT == 5:
        v = k.to(tl.uint8)
    elif DT == 6:
        v = k.to(tl.int16)
    elif DT == 7:
        v = k.to(tl.int32)
    elif DT == 8:
        v = k.to(tl.int64)
    else:  # bool
        v = k != 0
    return v


@triton.jit
def _msort_kernel(
    in_ptr,
    out_ptr,
    R,
    S0: tl.constexpr,
    O0: tl.constexpr,
    TS: tl.constexpr,
    TIS: tl.constexpr,
    TOS: tl.constexpr,
    NT: tl.constexpr,
    N: tl.constexpr,
    POW2_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
    DT: tl.constexpr,
    CONTIG: tl.constexpr,
    KEY64: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = offs_r < R
    if CONTIG:
        ioff = offs_r
        ooff = offs_r
    else:
        ioff = tl.zeros([BLOCK_R], dtype=tl.int32)
        ooff = tl.zeros([BLOCK_R], dtype=tl.int32)
        rem = offs_r
        for j in tl.static_range(0, NT):
            d = TS[j]
            q = rem // d
            idx = rem - q * d
            ioff += idx * TIS[j]
            ooff += idx * TOS[j]
            rem = q

    offs_i = tl.arange(0, POW2_N)
    # Load with the sort axis last so tl.sort needs no transpose of its operand.
    # The column axis then indexes the contiguous direction in memory, which is
    # free here because a fully strided load of one column block already runs at
    # the best measured rate (BLOCK_R=1 is the fastest configuration).
    if POW2_N == N:
        mask = tl.broadcast_to(rmask[:, None], (BLOCK_R, POW2_N))
    else:
        mask = rmask[:, None] & (offs_i[None, :] < N)

    x = tl.load(in_ptr + ioff[:, None] + offs_i[None, :] * S0, mask=mask, other=0)
    k = _key_fwd(x, DT)
    if KEY64:
        k = tl.where(mask, k, 0x7FFFFFFFFFFFFFFF)
    else:
        k = tl.where(mask, k, 0x7FFFFFFF)

    v = _key_inv(tl.sort(k, dim=1), DT)
    tl.store(out_ptr + ooff[:, None] + offs_i[None, :] * O0, v, mask=mask)


@triton.jit
def _copy_kernel(
    src_ptr,
    dst_ptr,
    NR: tl.constexpr,
    R: tl.constexpr,
    S0: tl.constexpr,
    O0: tl.constexpr,
    TS: tl.constexpr,
    TIS: tl.constexpr,
    TOS: tl.constexpr,
    NT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < NR
    i = idx // R
    rem = idx - i * R
    ioff = tl.zeros([BLOCK], dtype=tl.int32)
    ooff = tl.zeros([BLOCK], dtype=tl.int32)
    for j in tl.static_range(0, NT):
        d = TS[j]
        q = rem // d
        sub = rem - q * d
        ioff += sub * TIS[j]
        ooff += sub * TOS[j]
        rem = q
    src = tl.load(src_ptr + ioff + i * S0, mask=mask, other=0)
    tl.store(dst_ptr + ooff + i * O0, src, mask=mask)


def _next_pow2(n):
    return 1 << (n - 1).bit_length() if n > 1 else 1


def _span_bytes(t):
    if t.numel() == 0:
        return 0
    if t.is_contiguous():
        return t.numel() * t.element_size()
    last = 0
    for s, st in zip(t.shape, t.stride()):
        last += (s - 1) * st
    return (last + 1) * t.element_size()


def _layout(src, dst):
    dim = src.dim()
    if dim <= 1:
        s0 = src.stride(0) if dim == 1 else 1
        o0 = dst.stride(0) if dim == 1 else 1
        return s0, o0, (), (), (), 0
    return (
        src.stride(0),
        dst.stride(0),
        tuple(src.shape[1:]),
        tuple(src.stride()[1:]),
        tuple(dst.stride()[1:]),
        dim - 1,
    )


def _launch_sort(src, dst, N, R):
    """sort src along dim0 into dst; shapes already equal and non-empty."""
    # The strided decomposition is dead work whenever both tensors are plain
    # contiguous, and it costs several metadata calls per launch.
    contig = (
        src.dim() >= 1
        and src.is_contiguous()
        and dst.is_contiguous()
        and src.stride(0) == R
        and dst.stride(0) == R
    )
    if contig:
        s0 = o0 = R
        ts = tis = tos = ()
        nt = 0
    else:
        s0, o0, ts, tis, tos, nt = _layout(src, dst)
    pow2_n = _next_pow2(N)
    dt = _DT[src.dtype]
    key64 = dt in (3, 8)
    block_r = max(1, TILE_ELEMS // pow2_n)
    if R < block_r:
        cap = _next_pow2(R)
        if cap < block_r:
            block_r = cap
    # A tiny column count must still spread over the machine: keep halving the
    # column block while there are fewer programs than SMs, but never below a
    # CHAIN_ELEMS * one-warp tile (which would shorten the chain past its
    # optimum and leave lanes idle).
    while block_r > 1 and (R + block_r - 1) // block_r < NUM_SM:
        if (block_r >> 1) * pow2_n < 32 * CHAIN_ELEMS:
            break
        block_r >>= 1
    tile = block_r * pow2_n
    # at most LANE_ELEMS (16) values per lane ...
    nw_legal = (tile + 32 * 16 - 1) // (32 * 16)
    if nw_legal < 1:
        nw_legal = 1
    # ... and prefer keeping a whole column inside a single warp, which needs
    # num_warps <= BLOCK_R (otherwise the column is split across warps and the
    # widest bitonic stages turn into shared-memory exchanges).
    cap = block_r if block_r > nw_legal else nw_legal
    num_warps = tile // (32 * CHAIN_ELEMS)
    if num_warps > cap:
        num_warps = cap
    if num_warps < nw_legal:
        num_warps = nw_legal
    if num_warps > 16:
        num_warps = 16
    grid = (triton.cdiv(R, block_r),)
    _msort_kernel[grid](
        src,
        dst,
        R,
        s0,
        o0,
        ts,
        tis,
        tos,
        nt,
        N,
        pow2_n,
        block_r,
        dt,
        contig,
        key64,
        num_warps=num_warps,
        num_stages=1,
    )


def _launch_copy(src, dst, N, R):
    s0, o0, ts, tis, tos, nt = _layout(src, dst)
    nr = N * R
    block = 1024
    grid = (triton.cdiv(nr, block),)
    _copy_kernel[grid](
        src, dst, nr, R, s0, o0, ts, tis, tos, nt, block, num_warps=4, num_stages=1
    )


def msort_out(self, out=None):
    logger.debug("GEMS_MTHREADS MSORT_OUT")
    if out is None:
        raise TypeError("msort_out() missing required keyword-only argument: 'out'")
    x = self
    if not isinstance(x, torch.Tensor) or not isinstance(out, torch.Tensor):
        raise TypeError("msort_out() expects Tensor arguments")
    if x.dtype != out.dtype:
        raise RuntimeError(
            "result type {} can't be cast to the desired output type {}".format(
                x.dtype, out.dtype
            )
        )
    if x.dtype not in _DT:
        raise RuntimeError("msort_out() unsupported input dtype {}".format(x.dtype))
    if x.device != out.device:
        raise RuntimeError("msort_out() input and out must be on the same device")

    if out.shape != x.shape:
        out.resize_(x.shape)

    numel = x.numel()
    if numel == 0:
        return out

    N = x.shape[0] if x.dim() > 0 else 1
    R = numel // N

    p1 = x.data_ptr()
    p2 = out.data_ptr()
    overlap = (p1 < p2 + _span_bytes(out)) and (p2 < p1 + _span_bytes(x))
    if overlap and not (
        p1 == p2 and x.shape == out.shape and x.stride() == out.stride()
    ):
        tmp = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        _launch_sort(x, tmp, N, R)
        _launch_copy(tmp, out, N, R)
        return out

    _launch_sort(x, out, N, R)
    return out
