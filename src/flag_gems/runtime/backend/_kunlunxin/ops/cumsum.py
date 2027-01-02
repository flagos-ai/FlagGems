import logging

import torch
import triton
import triton.language as tl
from torch._prims_common import is_boolean_dtype, is_integer_dtype

from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.reduction_helpers import (
    contiguous_cast,
    copy_to,
    normalize_dims,
    prepare_out,
    reduction_dtype,
)

from ..utils.bf16_fast_store import bf16_fast_store
from ..utils.tle_copy import tle_copy

logger = logging.getLogger(__name__)
device = device.name


# Widest 1D per-row tile the scan path may use: row programs are the only
# `tl.cumsum` shape this backend lowers at a useful rate, and 4096 int32 lanes
# is the widest tile that still fits uni_sram.
_ROW_WIDE_N = 4096
# Integer inputs scan into an int64 output, and the per-row 4096-lane tile is
# what makes that scan worth its launch: `(4096,4096)` int16 is 0.70 ms with the
# row kernel against 4.04 ms on the 1024-wide group path (0.69x of torch instead
# of 0.12x, measured 2026-11-02). Below N=256 the flat multi-row sweep still
# owns the shape (`(64,64)` 0.98x / `(256,256)` 0.46x flat vs 0.25x / 0.34x row),
# so only [256, 4096] (power-of-two N, so the row tile needs no mask) moves.
_INT_ROW_MIN_N = 256
# Long-row integer scans: the group *count* is the cost, not the group work.
# The same (1024, 65536) int16 scan takes 15.3 ms at GROUP=1024 (65536 CTAs of
# 1024 lanes), 9.2 ms at 2048, 6.3 ms at 4096, 4.47 ms at 16384 (4096 CTAs), and
# back up at 32768 (a 16384-wide row loses) -- so trade width against CTA count.
_INT_GROUP_MAX = 16384


def _int_group(N):
    """Widest power-of-two group <= _INT_GROUP_MAX that divides N (else _GROUP)."""
    g = _INT_GROUP_MAX
    while g > _GROUP:
        if N % g == 0:
            return g
        g //= 2
    return _GROUP


_ROW_MAX_N = 1024

_FLAT_TM = {
    2: 8,
    4: 8,
    8: 8,
    16: 8,
    32: 8,
    64: 8,
    128: 8,
    256: 4,
    512: 2,
    1024: 4,
    2048: 2,
}

_TL_DTYPES = {
    torch.float16: tl.float32,
    torch.bfloat16: tl.float32,
    torch.float32: tl.float32,
    torch.float64: tl.float64,
    torch.bool: tl.int32,
    torch.uint8: tl.int32,
    torch.int8: tl.int32,
    torch.int16: tl.int32,
    torch.int32: tl.int32,
    torch.int64: tl.int64,
    torch.uint64: tl.uint64,
}


@libentry()
@triton.jit
def cumsum_row_kernel(
    inp_ptr,
    out_ptr,
    N: tl.constexpr,
    TILE_N: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    """One row per program; single 1D tile inclusive scan. (2D axis=1
    tl.cumsum silently mis-computes on this backend, so per-row 1D tiles.)"""
    pid = ext.program_id(0)
    row_offset = pid * N
    n_offsets = tl.arange(0, TILE_N)
    if NEED_MASK:
        mask = n_offsets < N
        x = tl.load(inp_ptr + row_offset + n_offsets, mask=mask, other=0.0)
    else:
        x = tl.load(inp_ptr + row_offset + n_offsets)
    if tl.constexpr(x.dtype.is_bf16()) or tl.constexpr(x.dtype.is_fp16()):
        x = x.to(tl.float32)
    elif (
        tl.constexpr(x.dtype.is_int64()) or tl.constexpr(x.dtype.is_uint64())
    ) or tl.constexpr(x.dtype.is_fp64()):
        x = x
    elif tl.constexpr(x.dtype.is_int()):
        x = x.to(tl.int32)
    else:
        x = x.to(tl.float32)
    r = tl.cumsum(x, axis=0)
    if NEED_MASK:
        tl.store(out_ptr + row_offset + n_offsets, r, mask=mask)
    else:
        tl.store(out_ptr + row_offset + n_offsets, r)


@libentry()
@triton.jit
def cumsum_flat_kernel(
    inp_ptr,
    out_ptr,
    N: tl.constexpr,
    BN: tl.constexpr,
    TM: tl.constexpr,
):
    """TM consecutive rows (N elements each) flattened into one BN = TM*N lane
    1D tile, scanned once, then corrected per row: the global scan at lane i
    of row j equals (sum of all rows before j, a per-row constant b_j) plus the
    in-row inclusive scan, so r -= b_j on the j-th band of N lanes recovers
    the exact per-row scan.

    Memory access is fully in-bounds and unmasked (program p owns the
    contiguous block [p*BN, (p+1)*BN) and only ever writes back the addresses
    it loaded, so in-place use is safe), which lets the single 1D tl.cumsum --
    the only scan path this backend lowers correctly -- run at BN >= 1024
    lanes.  Only pure-1D ops are used: any 2D scan / reshape / transpose
    mis-lowers or hits UNREACHABLE on this backend (see _scan_rows_into)."""
    pid = ext.program_id(0)
    base = pid * BN
    idx = tl.arange(0, BN)
    x = tl.load(inp_ptr + base + idx)
    if tl.constexpr(x.dtype.is_bf16()) or tl.constexpr(x.dtype.is_fp16()):
        x = x.to(tl.float32)
    elif (
        tl.constexpr(x.dtype.is_int64()) or tl.constexpr(x.dtype.is_uint64())
    ) or tl.constexpr(x.dtype.is_fp64()):
        x = x
    elif tl.constexpr(x.dtype.is_int()):
        x = x.to(tl.int32)
    else:
        x = x.to(tl.float32)
    r = tl.cumsum(x, axis=0)
    for k in tl.static_range(1, TM):
        b = tl.sum(tl.where(idx < k * N, x, 0), axis=0)
        r = r - tl.where((idx >= k * N) & (idx < (k + 1) * N), b, 0)
    tl.store(out_ptr + base + idx, r)


@libentry()
@triton.jit
def cumsum_chunk_scan_kernel(
    inp_ptr,
    out_ptr,
    sums_ptr,
    N,
    C,
    S,
    ACC_DTYPE: tl.constexpr,
    BN: tl.constexpr,
):
    """Unmasked single-shot scan + sum of one full BN-wide chunk of one row
    (BN | N, so every lane is in-bounds by construction).

    Deliberately contains NO runtime loop around the tl.cumsum and NO masked
    load: the previous chunked online scan (carry chained across multiple
    16k-lane scans in one program) corrupted rows past the 12th, and masked
    4096-lane loads mis-compile on this backend (garbage from the OOB/padding
    lanes of the load leaks into the scan and its sum -- reproduced
    deterministically: (64, 16896)/(40, 25600)/(20, 70000) with a partial
    last chunk are wrong, while every exact BN multiple is exact).  Partial
    chunks are therefore scanned on a zero-padded buffer by
    cumsum_chunk_tail_kernel, and the row prefix from all chunks before c is
    applied afterwards by cumsum_chunk_prefix_kernel.

    S is the row stride of `sums` (== C when there is no tail chunk, C+1
    otherwise); the chunk index c below parses with C while the sum goes to
    row * S + c so full-chunk sums and the tail sum (written by the host)
    share one contiguous (M, S) matrix."""
    pid = ext.program_id(0)
    row = pid // C
    c = pid % C
    n_offsets = c * BN + tl.arange(0, BN)
    x = tl.load(inp_ptr + row * N + n_offsets).to(ACC_DTYPE)
    r = tl.cumsum(x, axis=0)
    tl.store(out_ptr + row * N + n_offsets, r)
    tl.store(sums_ptr + row * S + c, tl.sum(x, axis=0))


@libentry()
@triton.jit
def cumsum_chunk_tail_kernel(
    inp_ptr,
    out_ptr,
    ACC_DTYPE: tl.constexpr,
    TL: tl.constexpr,
):
    """Scan of one zero-padded tail: exactly TL lanes, all in-bounds (the
    buffer is TL wide, padding lanes hold 0), hence unmasked.  No reduction
    inside: a tl.sum at 512-2048 lanes (the tail widths) mis-compiles on this
    backend while the scan itself is exact, so the chunk sum is read by the
    host as the scanned tail's last valid element (r[T-1] == sum(all T))."""
    pid = ext.program_id(0)
    n_offsets = tl.arange(0, TL)
    x = tl.load(inp_ptr + pid * TL + n_offsets).to(ACC_DTYPE)
    r = tl.cumsum(x, axis=0)
    tl.store(out_ptr + pid * TL + n_offsets, r)


@libentry()
@triton.jit
def cumsum_chunk_prefix_kernel(
    out_ptr,
    sums_ptr,
    N,
    CF,
    S,
    BN: tl.constexpr,
):
    """Add the scanned prefix of all chunks before chunk c (a per-row
    constant) to every element of full chunk c.  Pure elementwise
    read-modify-write: no reduction, no scan, so no shared-memory/barrier
    interaction; unmasked (c < N // BN, all lanes in-bounds).  The grid is
    (M * CF,): CF full chunks per row, rows of `sums` are S wide (S == CF
    without a tail, CF + 1 with one)."""
    pid = ext.program_id(0)
    row = pid // CF
    c = pid % CF
    prefix = tl.load(sums_ptr + row * S + tl.maximum(c - 1, 0))
    prefix = tl.where(c > 0, prefix, 0)
    n_offsets = c * BN + tl.arange(0, BN)
    x = tl.load(out_ptr + row * N + n_offsets)
    x = x.to(prefix.dtype)
    tl.store(out_ptr + row * N + n_offsets, x + prefix)


@libentry()
@triton.jit
def cumsum_identity_kernel(
    inp_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    """N == 1: cumsum along a length-1 row is the elementwise identity
    (out dtype may differ, e.g. int -> int64, so a plain kernel is used)."""
    pid = ext.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(inp_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x, mask=mask)


def _scan_rows_into(inp, out, M, N, allow_mm=True):
    """K == 1 (row scan) fast paths: identity for N == 1, prefix-sum matmul when
    _mm_plan accepts the shape (see cumsum_mm_rowblock_kernel), flat multi-row
    sweep for power-of-two N <= 512 (see cumsum_flat_kernel), single-shot row
    kernel for N <= 4096, chunked online scan for N > 4096.

    `allow_mm` is cleared for the matmul path's own remainder rows so the two
    cannot bounce back and forth."""
    f16 = inp.dtype is torch.float16 and out.dtype is torch.float16
    mm_plan = (
        _mm_plan(M, N, f16)
        if allow_mm and inp.dtype in _MM_DTYPES and out.dtype in _MM_DTYPES
        else None
    )
    # Integer/bool inputs scan into int64. The matmul path cannot carry that
    # output (the XPU DMA lowering rejects a 2D i64 store -- "Unsupported dma
    # dst data type"), so these shapes are served by the row kernel instead of
    # the flat/group sweeps; see _ROW_WIDE_N / _INT_ROW_MIN_N.
    int_like = (
        is_integer_dtype(inp.dtype) or is_boolean_dtype(inp.dtype)
    ) and out.dtype is torch.int64
    if N == 1:
        n_elements = inp.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK), 1, 1)
        cumsum_identity_kernel[grid](
            inp,
            out,
            n_elements,
            BLOCK=BLOCK,
            num_warps=4,
            buffer_size_limit=2048,
        )
    elif mm_plan is not None:
        _scan_rows_mm_into(inp, out, M, N, *mm_plan)
    elif int_like and _INT_ROW_MIN_N < N <= _ROW_WIDE_N and (N & (N - 1)) == 0:
        # Power-of-two N in (256, 4096] for an int64 output: one unmasked row
        # program per row (see _ROW_WIDE_N). Non-powers-of-two stay on the
        # group path below, whose zero-padded buffer avoids a masked wide load.
        TILE_N = triton.next_power_of_2(N)
        grid = (M, 1, 1)
        cumsum_row_kernel[grid](
            inp,
            out,
            N=N,
            TILE_N=TILE_N,
            NEED_MASK=0,
            num_warps=8 if TILE_N > 2048 else 4,
            buffer_size_limit=2048,
        )
    elif N in _FLAT_TM and _FLAT_TM[N] * N >= 64 and M >= _FLAT_TM[N]:
        tm = _FLAT_TM[N]
        n_full = (M // tm) * tm
        BN = tm * N
        grid = (n_full // tm, 1, 1)
        cumsum_flat_kernel[grid](
            inp,
            out,
            N=N,
            BN=BN,
            TM=tm,
            num_warps=8,
            buffer_size_limit=2048,
        )
        if n_full < M:
            inp = inp.reshape(-1).narrow(0, n_full * N, (M - n_full) * N)
            out = out.reshape(-1).narrow(0, n_full * N, (M - n_full) * N)
            M = M - n_full
            _scan_rows_into(inp, out, M, N)
    elif N <= _ROW_MAX_N:
        TILE_N = max(64, triton.next_power_of_2(N))
        need_mask = 1 if TILE_N != N else 0
        num_warps = 8 if TILE_N > 2048 else 4
        grid = (M, 1, 1)
        cumsum_row_kernel[grid](
            inp,
            out,
            N=N,
            TILE_N=TILE_N,
            NEED_MASK=need_mask,
            num_warps=num_warps,
            buffer_size_limit=2048,
        )
    else:
        _scan_rows_group_into(inp, out, M, N, _int_group(N) if int_like else _GROUP)


_GROUP = 1024


@libentry()
@triton.jit
def scan_group_sum_kernel(
    inp, sums, N: tl.constexpr, NG: tl.constexpr, GROUP: tl.constexpr
):
    """(R, NG) grid: sum one GROUP-wide group.  The input is zero-padded to
    exactly NG * GROUP columns, so the load is always fully in-bounds and
    needs no mask (masked loads that can read adjacent memory are the one
    construct this backend mis-compiles)."""
    pid_r = ext.program_id(0)
    pid_g = ext.program_id(1)
    offs = pid_g * GROUP + tl.arange(0, GROUP)
    x = tl.load(inp + pid_r * N + offs)
    if tl.constexpr(x.dtype.is_bf16()) or tl.constexpr(x.dtype.is_fp16()):
        x = x.to(tl.float32)
    elif (
        tl.constexpr(x.dtype.is_int64()) or tl.constexpr(x.dtype.is_uint64())
    ) or tl.constexpr(x.dtype.is_fp64()):
        x = x
    elif tl.constexpr(x.dtype.is_int()):
        x = x.to(tl.int32)
    else:
        x = x.to(tl.float32)
    tl.store(sums + pid_r * NG + pid_g, tl.sum(x, axis=0))


@libentry()
@triton.jit
def scan_group_add_kernel(
    inp, out, sums, N: tl.constexpr, NG: tl.constexpr, GROUP: tl.constexpr
):
    """(R, NG) grid: single-shot 1D scan of one group plus the prefix of all
    groups before it (read directly from the pre-scanned `sums`)."""
    pid_r = ext.program_id(0)
    pid_g = ext.program_id(1)
    offs = pid_g * GROUP + tl.arange(0, GROUP)
    x = tl.load(inp + pid_r * N + offs)
    if tl.constexpr(x.dtype.is_bf16()) or tl.constexpr(x.dtype.is_fp16()):
        x = x.to(tl.float32)
    elif (
        tl.constexpr(x.dtype.is_int64()) or tl.constexpr(x.dtype.is_uint64())
    ) or tl.constexpr(x.dtype.is_fp64()):
        x = x
    elif tl.constexpr(x.dtype.is_int()):
        x = x.to(tl.int32)
    else:
        x = x.to(tl.float32)
    base = tl.load(sums + pid_r * NG + tl.maximum(pid_g - 1, 0))
    base = base * (pid_g > 0).to(base.dtype)
    r = tl.cumsum(x, axis=0) + base
    tl.store(out + pid_r * N + offs, r)


def _scan_rows_group_into(inp, out, M, N, GROUP=_GROUP):
    """K == 1, N > _ROW_MAX_N: two-stage group scan.

    Replaces the former chunk-scan + prefix-add path (``cumsum_chunk_*``).
    That path made two full-tensor passes over the data -- one scan+sum pass
    writing ``out`` and ``sums``, then a second read-modify-write prefix-add
    pass over ``out`` -- for ~4N memory traffic.  Here ``scan_group_add_kernel``
    folds the per-group prefix (read directly from the pre-scanned ``sums``)
    into the single-shot group scan, so the data is touched once to sum
    (group_sum: read N) and once to scan+add (group_add: read N, write N) for
    ~3N traffic.  When N is an exact multiple of GROUP there is no partial
    group, so the scan runs straight on ``inp``/``out`` with no zero-pad buffer
    (the common benchmark case 1024x65536 = 16*4096 hits this).  Non-multiples
    fall back to the zero-padded buffer that _scan_mid_into also uses, which
    keeps every load fully in-bounds and unmasked (the one construct this
    backend mis-compiles -- see cumsum_chunk_scan_kernel's note) and carries
    the per-group prefix across kernels rather than inside one program (the
    other backend corner).  bf16/fp16 keep their fp32 accumulation (the group
    kernels up-cast then the fp32 result is cast back on store to ``out``)."""
    inp = inp.reshape(M, N)
    out = out.reshape(M, N)
    n_groups = (N + GROUP - 1) // GROUP
    Np = n_groups * GROUP
    sums_dtype = (
        torch.float64
        if inp.dtype == torch.float64
        else torch.float32 if inp.dtype.is_floating_point else torch.int64
    )
    with torch_device_fn.device(inp.device):
        sums = torch.empty(M, n_groups, dtype=sums_dtype, device=inp.device)
        if Np == N:
            scan_group_sum_kernel[(M, n_groups)](
                inp, sums, N, n_groups, GROUP, num_warps=8, buffer_size_limit=2048
            )
            _scan_rows_into(sums, sums, M, n_groups)
            scan_group_add_kernel[(M, n_groups)](
                inp, out, sums, N, n_groups, GROUP, num_warps=8, buffer_size_limit=2048
            )
        else:
            xp = torch.zeros(M, Np, dtype=inp.dtype, device=inp.device)
            xp[:, :N] = inp
            out_t = torch.empty(M, Np, dtype=out.dtype, device=out.device)
            scan_group_sum_kernel[(M, n_groups)](
                xp, sums, Np, n_groups, GROUP, num_warps=8, buffer_size_limit=2048
            )
            _scan_rows_into(sums, sums, M, n_groups)
            scan_group_add_kernel[(M, n_groups)](
                xp,
                out_t,
                sums,
                Np,
                n_groups,
                GROUP,
                num_warps=8,
                buffer_size_limit=2048,
            )
            out[:, :N] = out_t[:, :N]


# ---------------------------------------------------------------------------
# Prefix sum as a matmul.  tl.dot moves ~1337 GB/s here against ~273 GB/s for a
# tl.cumsum over the same bytes (measured: 64 MB fp32, BLOCK=8192, num_warps and
# buffer_size_limit have no effect on either), so for the row scan the cheapest
# scan is not a scan at all.
# ---------------------------------------------------------------------------

_MM_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
# A whole row must be at least one BM x G tile for the matmul to be worth its
# launch; below that the scan path wins.
_MM_MIN_ELEMS = 1 << 12
# Row offsets are computed in int32 inside the kernel.
_MM_MAX_ELEMS = (1 << 31) - 1
# Single-group (NG == 1) tile budget in fp32 lanes: BM * G + G * G.  There is no
# such simple bound once the group loop exists -- the running carry costs extra
# and the measured feasible set is not a function of the tile size alone
# (G=256/BM=512 with NG == 1 compiles while G=128/BM=512 with NG == 32 does not,
# although the latter tile is smaller) -- so the loop case uses the (G, BM)
# pairs below, every one of which was verified to compile.
_MM_FLAT_BUDGET = 200_000
# Group-loop case: G=128 with BM=128 is the widest tile that both compiles and
# wins here; BM=256 at the same G compiles but is slower on every shape with a
# grid under ~20.
_MM_LOOP_BUDGET = 32_768
_MM_BM_CAND = (512, 256, 128, 64, 32, 16)
_MM_MIN_GRID = 8
_MM_U_CACHE = {}


def _mm_tri_u(G, dev, dtype=torch.float32):
    """Upper-triangular ones, cached per (width, device, dtype)."""
    key = (G, dev, dtype)
    u = _MM_U_CACHE.get(key)
    if u is None:
        u = torch.triu(torch.ones(G, G, dtype=dtype, device=dev))
        _MM_U_CACHE[key] = u
    return u


def _mm_plan(M, N, f16=False):
    """(G, BM) for the matmul row-block scan, or None to use the scan path.

    G must be a power of two (it is a tl.arange extent) and must divide N
    exactly, because the kernel is deliberately unmasked -- see
    cumsum_mm_rowblock_kernel.

    BM is chosen to keep `M % BM` small before anything else: the leftover rows
    are re-planned at a narrower BM, and a narrow row block over a long row is
    so much slower per element that a 2.7% tail (M=10000 at BM=512) cost more
    than the 0.16% tail (BM=256) saved by the wider block -- measured
    (10000, 65536) 0.54x at BM=512 against 0.61x at BM=256."""
    if N < 64 or M < 16 or M * N < _MM_MIN_ELEMS or M * N > _MM_MAX_ELEMS:
        return None
    if N in (64, 128, 256):
        # One group per row: no carry, so a much wider row block fits.
        G, budget = N, _MM_FLAT_BUDGET
    elif f16 and N % 256 == 0 and M >= 128:
        # The fp16 kernel feeds tl.dot narrow operands and pays off at a wider
        # contraction (measured (4096, 4096) 0.715x at G=256 vs 0.674x at 128).
        return 256, 128
    elif N % 128 == 0:
        G, budget = 128, _MM_LOOP_BUDGET
    elif N % 64 == 0:
        G, budget = 64, _MM_LOOP_BUDGET
    else:
        return None
    cand = [b for b in _MM_BM_CAND if b <= M and b * G + G * G <= budget]
    if not cand:
        return None
    waste_cap = max(M // 64, 16)
    pool = [b for b in cand if M % b <= waste_cap] or cand
    min_grid = 4 if N == 64 else _MM_MIN_GRID
    return G, next((b for b in pool if M // b >= min_grid), pool[0])


@libentry()
@triton.jit
def cumsum_mm_rowblock_kernel(
    inp, out, u_ptr, N, NG, G: tl.constexpr, BM: tl.constexpr
):
    """cumsum(x) == x @ U with U upper-triangular ones, so Y[i, k] is
    sum_{j <= k} X[i, j].  One program owns BM whole rows and walks that row's
    NG = N // G groups in order, keeping the running row total in registers, so
    the data is read once and written once (~2N traffic) with no `sums` matrix
    and no second pass.

    Every load is unmasked: the caller guarantees N % G == 0 and only launches
    over the first (M // BM) * BM rows (the remainder goes back through
    _scan_rows_into), because a masked partial group leaks the OOB lanes'
    garbage into the dot and its sum -- the same backend corner documented on
    cumsum_chunk_scan_kernel (reproduced here on (33, 1000): rel err 0.24-0.53).

    `carry` MUST stay a computed value (tl.sum) and never a loaded one: in a
    kernel that also holds a 2D load and a tl.dot, broadcasting a *loaded*
    per-row scalar across the (BM, G) tile mis-compiles on this backend.  That
    was verified against broadcast_to / + zeros / * full(1) / * (arange >= 0),
    against folding the prefix into lane 0 ahead of the dot, and against both a
    strided and a contiguous (transposed `sums`) prefix load -- all wrong, while
    the same load stored 1D and the same broadcast of a computed value are both
    exact.  It is what rules out the two-pass group variant here."""
    pid = ext.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    kk = tl.arange(0, G)
    jj = tl.arange(0, G)
    u = tl.load(u_ptr + jj[:, None] * G + kk[None, :]).to(tl.float32)
    carry = tl.zeros([BM], dtype=tl.float32)
    for g in range(NG):
        cols = g * G + kk
        x = tl.load(inp + rm[:, None] * N + cols[None, :]).to(tl.float32)
        y = tl.dot(x, u, input_precision="ieee") + carry[:, None]
        tl.store(out + rm[:, None] * N + cols[None, :], y.to(out.dtype.element_ty))
        carry = carry + tl.sum(x, axis=1)


@libentry()
@triton.jit
def cumsum_mm_rowblock_f16_kernel(
    inp, out, u_ptr, N, NG, G: tl.constexpr, BM: tl.constexpr
):
    """fp16 variant of cumsum_mm_rowblock_kernel that feeds tl.dot the fp16
    operands directly instead of up-casting to fp32 first.

    This is numerically equivalent, not a trade: every U entry is exactly 1.0,
    so each product is exact in fp16 and tl.dot still accumulates in fp32 --
    only the matmul unit changes.  Measured against the up-casting kernel it is
    worth 1.12x on (64, 64), 1.24x on (256, 256), 1.09x on (4096, 4096) and
    2.75x on (10000, 256).  bf16 does NOT get the same treatment: its narrow
    dot runs out of uni_sram for every (G, BM) that has a group loop, and where
    it does compile the up-casting kernel is already faster."""
    pid = ext.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    kk = tl.arange(0, G)
    jj = tl.arange(0, G)
    u = tl.load(u_ptr + jj[:, None] * G + kk[None, :])
    carry = tl.zeros([BM], dtype=tl.float32)
    for g in range(NG):
        cols = g * G + kk
        x = tl.load(inp + rm[:, None] * N + cols[None, :])
        y = tl.dot(x, u) + carry[:, None]
        tl.store(out + rm[:, None] * N + cols[None, :], y.to(out.dtype.element_ty))
        carry = carry + tl.sum(x.to(tl.float32), axis=1)


def _scan_rows_mm_into(inp, out, M, N, G, BM):
    """K == 1 row scan through the matmul row-block kernel.

    Rows past the last whole BM block are re-planned (a narrower BM, so the tail
    still goes through the matmul) and only drop to the scan path once they are
    too few to plan at all -- the kernel itself is unmasked.  Routing the tail
    back to the scan path directly is what made (10000, 256) and (10000, 65536)
    look like 0.69x/0.61x instead of 1.12x/0.65x: no power-of-two BM divides
    10000, so the leftover rows were paying the old price for the whole launch.
    """
    n_full = (M // BM) * BM
    f16 = inp.dtype is torch.float16 and out.dtype is torch.float16
    kernel = cumsum_mm_rowblock_f16_kernel if f16 else cumsum_mm_rowblock_kernel
    with bf16_fast_store(out.dtype):
        kernel[(n_full // BM,)](
            inp,
            out,
            _mm_tri_u(G, inp.device, inp.dtype if f16 else torch.float32),
            N,
            N // G,
            G=G,
            BM=BM,
            num_warps=8 if G >= 256 else 4,
            buffer_size_limit=2048,
        )
    if n_full == M:
        return
    rest = M - n_full
    tail_in = inp.reshape(-1).narrow(0, n_full * N, rest * N)
    tail_out = out.reshape(-1).narrow(0, n_full * N, rest * N)
    plan = _mm_plan(rest, N, f16)
    # A degenerate row block (BM < 64) is only worth it when the tail plan is
    # flat (one group per row).  Walking a long row that way is slower than the
    # scan path -- measured (10000, 65536): a 16-row BM=16 tail dropped the
    # whole launch from 0.61x to 0.58x, while the same 16-row tail on
    # (10000, 256), where it is a single matmul, is worth 1.51x against 1.09x.
    if plan is not None and (plan[1] >= 64 or plan[0] == N):
        _scan_rows_mm_into(tail_in, tail_out, rest, N, *plan)
    else:
        _scan_rows_into(tail_in, tail_out, rest, N, allow_mm=False)


def _scan_mid_into(inp, out, M, N, K):
    """ "(M, N, K) -> (M, K, N) -> padded group scan -> transpose back."""
    R = M * K
    n_groups = (N + _GROUP - 1) // _GROUP
    Np = n_groups * _GROUP
    with torch_device_fn.device(inp.device):
        inp_t = inp.view(M, N, K).permute(0, 2, 1).contiguous()
        xp = torch.zeros(R, Np, dtype=inp.dtype, device=inp.device)
        xp[:, :N] = inp_t.reshape(R, N)
        sums = torch.empty(
            R,
            n_groups,
            dtype=(
                torch.float64
                if inp.dtype == torch.float64
                else torch.float32 if inp.dtype.is_floating_point else torch.int64
            ),
            device=inp.device,
        )
        out_t = torch.empty(R, Np, dtype=out.dtype, device=out.device)
        scan_group_sum_kernel[(R, n_groups)](
            xp, sums, Np, n_groups, _GROUP, num_warps=8, buffer_size_limit=2048
        )
        _scan_rows_into(sums, sums, R, n_groups)
        scan_group_add_kernel[(R, n_groups)](
            xp, out_t, sums, Np, n_groups, _GROUP, num_warps=8, buffer_size_limit=2048
        )
    src_t = out_t[:, :N].reshape(M, K, N).permute(0, 2, 1)
    try:
        ok = tle_copy(src_t, out.view(M, N, K))
    except Exception:
        ok = False  # e.g. mainline tle lacks UNI_SRAM (same family as the tril fix)
    if not ok:
        torch.ops.aten._copy_from(
            out_t[:, :N].reshape(M, K, N).permute(0, 2, 1), out.view(M, N, K), False
        )


# ---------------------------------------------------------------------------
# Two-pass scan fast path for contiguous last-axis rows.
#
# `tl.cumsum` is lane-scalar on this backend ~ an order of magnitude slower
# than the vendor scan, while `tl.dot` moves tiles through the DMA path.  A
# carried dot loop (carry added back into the [BM, G] tile each iteration)
# prevents the backend from pipelining the loop and costs ~3x; computing each
# G-column group's local scan independently with `tl.dot`, then adding the
# per-group exclusive prefix in a separate 1D pass, is faster for large rows.
#
# Integer outputs are assembled over two exact 16-bit signed planes (int32
# input) or one exact plane (int16): a group-local cumulative sum of 128
# signed 15/16-bit values stays exact in fp32 (< 2^24), so the `tl.dot` on
# up-cast fp32 operands is exact.  Group sums are scanned in fp32 (float) or
# split into two exact base-4096 planes and scanned by a small `tl.dot`
# (integers); the final 1D pass reconstructs the exact integer result.
# ---------------------------------------------------------------------------

_FAST_G = 128
_FAST_TRI_CACHE = {}


@triton.jit
def _fast_fill_tri_kernel(
    out_ptr, width: tl.constexpr, LOWER: tl.constexpr, BLOCK: tl.constexpr
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = offs // width
    col = offs % width
    if LOWER:
        vals = col <= row
    else:
        vals = col >= row
    tl.store(out_ptr + offs, vals.to(tl.float32), mask=offs < width * width)


def _fast_tri(width, dev, lower):
    key = (width, dev, lower)
    t = _FAST_TRI_CACHE.get(key)
    if t is None:
        t = torch.empty((width, width), dtype=torch.float32, device=dev)
        _fast_fill_tri_kernel[(triton.cdiv(width * width, 256),)](
            t, width=width, LOWER=lower, BLOCK=256, num_warps=4, buffer_size_limit=2048
        )
        _FAST_TRI_CACHE[key] = t
    return t


@triton.jit
def _fast_dot_local_f32(
    inp, out_local, sums_t, u_ptr, N, NG, M, G: tl.constexpr, BM: tl.constexpr
):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    kk = tl.arange(0, G)
    jj = tl.arange(0, G)
    u = tl.load(u_ptr + jj[:, None] * G + kk[None, :]).to(tl.float32)
    for g in range(NG):
        cols = g * G + kk
        xf = tl.load(inp + rm[:, None] * N + cols[None, :]).to(tl.float32)
        y = tl.dot(xf, u, input_precision="ieee")
        tl.store(out_local + rm[:, None] * N + cols[None, :], y)
        tl.store(sums_t + g * M + rm, tl.sum(xf, axis=1))


@triton.jit
def _fast_dot_local_i16(
    inp, out_local, sums_t, u_ptr, N, NG, M, G: tl.constexpr, BM: tl.constexpr
):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    kk = tl.arange(0, G)
    jj = tl.arange(0, G)
    u = tl.load(u_ptr + jj[:, None] * G + kk[None, :]).to(tl.float32)
    for g in range(NG):
        cols = g * G + kk
        xf = tl.load(inp + rm[:, None] * N + cols[None, :]).to(tl.float32)
        y = tl.dot(xf, u, input_precision="ieee")
        tl.store(out_local + rm[:, None] * N + cols[None, :], y)
        tl.store(sums_t + g * M + rm, tl.sum(xf, axis=1))


@triton.jit
def _fast_dot_local_i32(
    inp_hi,
    inp_lo,
    out_h,
    out_l,
    sh_t,
    sl_t,
    u_ptr,
    N,
    NG,
    M,
    G: tl.constexpr,
    BM: tl.constexpr,
):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    kk = tl.arange(0, G)
    jj = tl.arange(0, G)
    u = tl.load(u_ptr + jj[:, None] * G + kk[None, :]).to(tl.float32)
    for g in range(NG):
        cols = g * G + kk
        xh = tl.load(inp_hi + rm[:, None] * N + cols[None, :]).to(tl.float32)
        xl = tl.load(inp_lo + rm[:, None] * N + cols[None, :]).to(tl.float32)
        yh = tl.dot(xh, u, input_precision="ieee")
        yl = tl.dot(xl, u, input_precision="ieee")
        tl.store(out_h + rm[:, None] * N + cols[None, :], yh)
        tl.store(out_l + rm[:, None] * N + cols[None, :], yl)
        tl.store(sh_t + g * M + rm, tl.sum(xh, axis=1))
        tl.store(sl_t + g * M + rm, tl.sum(xl, axis=1))


@triton.jit
def _fast_tr_scan_f32(sums_t, pfx_t, l_ptr, M, TILE: tl.constexpr, BM: tl.constexpr):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    gg = tl.arange(0, TILE)
    jj = tl.arange(0, TILE)
    z = tl.load(sums_t + gg[:, None] * M + rm[None, :])
    tri = tl.load(l_ptr + gg[:, None] * TILE + jj[None, :])
    y = tl.dot(tri, z, input_precision="ieee")
    tl.store(pfx_t + gg[:, None] * M + rm[None, :], y - z)


@triton.jit
def _fast_tr_scan_f32_pair(
    sh_t, sl_t, ph_t, pl_t, l_ptr, M, TILE: tl.constexpr, BM: tl.constexpr
):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    gg = tl.arange(0, TILE)
    jj = tl.arange(0, TILE)
    z = tl.load(l_ptr + gg[:, None] * TILE + jj[None, :])
    zh = tl.load(sh_t + gg[:, None] * M + rm[None, :])
    zl = tl.load(sl_t + gg[:, None] * M + rm[None, :])
    yh = tl.dot(z, zh, input_precision="ieee")
    yl = tl.dot(z, zl, input_precision="ieee")
    tl.store(ph_t + gg[:, None] * M + rm[None, :], yh - zh)
    tl.store(pl_t + gg[:, None] * M + rm[None, :], yl - zl)


@triton.jit
def _fast_extract_t2row(sums_t, sums_row, M, NG: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    row = idx // NG
    g = idx % NG
    tl.store(sums_row + idx, tl.load(sums_t + g * M + row))


@triton.jit
def _fast_extract_t2row_pair(
    sh_t, sl_t, sh_row, sl_row, M, NG: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    row = idx // NG
    g = idx % NG
    off = g * M + row
    tl.store(sh_row + idx, tl.load(sh_t + off))
    tl.store(sl_row + idx, tl.load(sl_t + off))


@triton.jit
def _fast_split_sums_t(
    sums_t, hi_t, lo_t, M, NG: tl.constexpr, TILE: tl.constexpr, ROWS: tl.constexpr
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    g = tl.program_id(1)
    off = g * M + row
    s = tl.load(sums_t + off)
    s = tl.where(g < NG, s, 0.0)
    t = s * 0.000244140625
    q = (t + 12582912.0) - 12582912.0
    lo = s - q * 4096.0
    tl.store(hi_t + off, q)
    tl.store(lo_t + off, lo)


@triton.jit
def _fast_add_pfx_f32_row(
    local, pfx, out, N: tl.constexpr, G: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    y = tl.load(local + offs)
    p = tl.load(pfx + offs // G)
    tl.store(out + offs, (y + p).to(out.dtype.element_ty))


@triton.jit
def _fast_add_pfx_f32_tr(
    local,
    pfx_t,
    out,
    N: tl.constexpr,
    G: tl.constexpr,
    NG: tl.constexpr,
    M: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    y = tl.load(local + offs)
    row = offs // N
    g = (offs // G) % NG
    p = tl.load(pfx_t + g * M + row)
    tl.store(out + offs, (y + p).to(out.dtype.element_ty))


@triton.jit
def _fast_add_pfx_i16_row(
    local, pfx, out, N: tl.constexpr, G: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    y = tl.load(local + offs).to(tl.int32)
    p = tl.load(pfx + offs // G).to(tl.int32)
    tl.store(out + offs, (y + p).to(tl.int64))


@triton.jit
def _fast_add_pfx_i16_tr(
    local,
    ph_t,
    pl_t,
    out,
    N: tl.constexpr,
    G: tl.constexpr,
    NG: tl.constexpr,
    M: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    y = tl.load(local + offs).to(tl.int32)
    row = offs // N
    g = (offs // G) % NG
    idx = g * M + row
    h = tl.load(ph_t + idx).to(tl.int32)
    low = tl.load(pl_t + idx).to(tl.int32)
    tl.store(out + offs, (y + low + h * 4096).to(tl.int64))


@triton.jit
def _fast_add_pfx_i32_row(
    lh, ll, ph, pl, out, N: tl.constexpr, G: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    yh = tl.load(lh + offs).to(tl.int32)
    yl = tl.load(ll + offs).to(tl.int32)
    idx = offs // G
    ch = yh + tl.load(ph + idx)
    cl = yl + tl.load(pl + idx)
    col = offs % N
    term = (col + 1) * 32768
    s = cl + term
    carry = ((cl >= 0) & (s < 0)).to(tl.int32)
    hi16 = ch + (s >> 16) + (carry << 16)
    lo16 = s & 65535
    tl.store(out + offs, (hi16.to(tl.int64) << 16) + lo16.to(tl.int64))


@triton.jit
def _fast_add_pfx_i32_tr(
    lh,
    ll,
    phh,
    phl,
    plh,
    pll,
    out,
    N: tl.constexpr,
    G: tl.constexpr,
    NG: tl.constexpr,
    M: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    yh = tl.load(lh + offs).to(tl.int32)
    yl = tl.load(ll + offs).to(tl.int32)
    row = offs // N
    g = (offs // G) % NG
    idx = g * M + row
    ph_h = tl.load(phh + idx).to(tl.int32)
    ph_l = tl.load(phl + idx).to(tl.int32)
    pl_h = tl.load(plh + idx).to(tl.int32)
    pl_l = tl.load(pll + idx).to(tl.int32)
    ch = yh + ph_l + ph_h * 4096
    cl = yl + pl_l + pl_h * 4096
    col = offs % N
    term = (col + 1) * 32768
    s = cl + term
    carry = ((cl >= 0) & (s < 0)).to(tl.int32)
    hi16 = ch + (s >> 16) + (carry << 16)
    lo16 = s & 65535
    tl.store(out + offs, (hi16.to(tl.int64) << 16) + lo16.to(tl.int64))


@triton.jit
def _fast_convert_i16(local, out, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(out + offs, tl.load(local + offs).to(tl.int32).to(tl.int64))


@triton.jit
def _fast_convert_i32(lh, ll, out, N: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    yh = tl.load(lh + offs).to(tl.int32)
    yl = tl.load(ll + offs).to(tl.int32)
    col = offs % N
    term = (col + 1) * 32768
    s = yl + term
    carry = ((yl >= 0) & (s < 0)).to(tl.int32)
    hi16 = yh + (s >> 16) + (carry << 16)
    lo16 = s & 65535
    tl.store(out + offs, (hi16.to(tl.int64) << 16) + lo16.to(tl.int64))


@triton.jit
def _fast_split_i32_kernel(inp, out_hi, out_lo, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(inp + offs)
    hi = x >> 16
    lo = (x & 65535) - 32768
    tl.store(out_hi + offs, hi.to(tl.int16))
    tl.store(out_lo + offs, lo.to(tl.int16))


@triton.jit
def _fast_flat_i32_i64_kernel(
    inp, out, N: tl.constexpr, BN: tl.constexpr, TM: tl.constexpr
):
    pid = tl.program_id(0)
    base = pid * BN
    idx = tl.arange(0, BN)
    x = tl.load(inp + base + idx).to(tl.int64)
    r = tl.cumsum(x, axis=0)
    for k in tl.static_range(1, TM):
        b = tl.sum(tl.where(idx < k * N, x, 0), axis=0)
        r = r - tl.where((idx >= k * N) & (idx < (k + 1) * N), b, 0)
    tl.store(out + base + idx, r)


@triton.jit
def _fast_row_i32_i64_kernel(inp, out, N: tl.constexpr, TILE_N: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * N
    n = tl.arange(0, TILE_N)
    x = tl.load(inp + off + n).to(tl.int64)
    r = tl.cumsum(x, axis=0)
    tl.store(out + off + n, r)


@triton.jit
def _fast_chunk_scan_f32(
    sums_row, pfx_row, u_ptr, NG: tl.constexpr, C: tl.constexpr, BM: tl.constexpr
):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    kk = tl.arange(0, C)
    jj = tl.arange(0, C)
    u = tl.load(u_ptr + jj[:, None] * C + kk[None, :])
    carry = tl.zeros([BM], dtype=tl.float32)
    for c in range(NG // C):
        cols = c * C + kk
        x = tl.load(sums_row + rm[:, None] * NG + cols[None, :])
        y = tl.dot(x, u, input_precision="ieee") + carry[:, None]
        tl.store(pfx_row + rm[:, None] * NG + cols[None, :], y - x)
        carry = carry + tl.sum(x, axis=1)


@triton.jit
def _fast_split_row_f32(inp, hi, lo, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    s = tl.load(inp + offs)
    t = s * 0.000244140625
    q = (t + 12582912.0) - 12582912.0
    tl.store(hi + offs, q)
    tl.store(lo + offs, s - q * 4096.0)


@triton.jit
def _fast_split_row_f32_pair(sh, sl, hh, hl, lh, ll, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    s1 = tl.load(sh + offs)
    t1 = s1 * 0.000244140625
    q1 = (t1 + 12582912.0) - 12582912.0
    tl.store(hh + offs, q1)
    tl.store(hl + offs, s1 - q1 * 4096.0)
    s2 = tl.load(sl + offs)
    t2 = s2 * 0.000244140625
    q2 = (t2 + 12582912.0) - 12582912.0
    tl.store(lh + offs, q2)
    tl.store(ll + offs, s2 - q2 * 4096.0)


@triton.jit
def _fast_add_pfx_i16_tr_single(
    local,
    pfx_t,
    out,
    N: tl.constexpr,
    G: tl.constexpr,
    NG: tl.constexpr,
    M: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    y = tl.load(local + offs).to(tl.int32)
    row = offs // N
    g = (offs // G) % NG
    p = tl.load(pfx_t + g * M + row)
    tl.store(out + offs, (y + p).to(tl.int64))


@triton.jit
def _fast_combine_pfx_tr_i32(hi_t, lo_t, pfx_t, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    h = tl.load(hi_t + offs).to(tl.int32)
    low = tl.load(lo_t + offs).to(tl.int32)
    tl.store(pfx_t + offs, h * 4096 + low)


@triton.jit
def _fast_split_sums_t_pair(
    sh_t, sl_t, hh_t, hl_t, lh_t, ll_t, M, NG: tl.constexpr, ROWS: tl.constexpr
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    g = tl.program_id(1)
    off = g * M + row
    s1 = tl.load(sh_t + off)
    s2 = tl.load(sl_t + off)
    s1 = tl.where(g < NG, s1, 0.0)
    s2 = tl.where(g < NG, s2, 0.0)
    t1 = s1 * 0.000244140625
    q1 = (t1 + 12582912.0) - 12582912.0
    tl.store(hh_t + off, q1)
    tl.store(hl_t + off, s1 - q1 * 4096.0)
    t2 = s2 * 0.000244140625
    q2 = (t2 + 12582912.0) - 12582912.0
    tl.store(lh_t + off, q2)
    tl.store(ll_t + off, s2 - q2 * 4096.0)


@triton.jit
def _fast_combine_pfx_i32(hi, lo, pfx, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    h = tl.load(hi + offs).to(tl.int32)
    low = tl.load(lo + offs).to(tl.int32)
    tl.store(pfx + offs, h * 4096 + low)


@triton.jit
def _fast_combine_pfx_i32_pair(hh, hl, lh, ll, ph, pl, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    h1 = tl.load(hh + offs).to(tl.int32)
    l1 = tl.load(hl + offs).to(tl.int32)
    h2 = tl.load(lh + offs).to(tl.int32)
    l2 = tl.load(ll + offs).to(tl.int32)
    tl.store(ph + offs, h1 * 4096 + l1)
    tl.store(pl + offs, h2 * 4096 + l2)


def _fast_pick_bm(M):
    for b in (128, 64, 32, 16):
        if M >= b and M % b == 0:
            return b
    return None


def _fast_block(n, cap=8192):
    b = cap
    while b > 1 and n % b != 0:
        b //= 2
    return b


def _fast_rows(M, cap=1024):
    b = cap
    while b > 1 and M % b != 0:
        b //= 2
    return b


def _fast_cumsum(inp, dim, dtype, out):
    """Two-pass exact/gemm scan fast path; returns None to keep the old path."""
    if out is not None or inp.ndim == 0 or not inp.is_contiguous():
        return None
    if dim != inp.ndim - 1:
        return None
    src_dtype = inp.dtype
    if src_dtype not in (
        torch.float16,
        torch.float32,
        torch.bfloat16,
        torch.int16,
        torch.int32,
    ):
        return None
    expected = src_dtype if src_dtype.is_floating_point else torch.int64
    if dtype != expected:
        return None
    N = inp.shape[-1]
    if N <= 0 or (N & (N - 1)) != 0:
        return None
    n = inp.numel()
    M = n // N
    is_float = src_dtype.is_floating_point

    # Special N == 256 (single 256-column group, no prefix pass) for integers.
    if N == 256 and not is_float:
        BM = 32 if M >= 32 and M % 32 == 0 else _fast_pick_bm(M)
        if BM is None:
            return None
        G = 256
        NG = 1
        BLOCK = _fast_block(n)
        out = torch.empty(inp.shape, dtype=expected, device=inp.device)
        u = _mm_tri_u(G, inp.device, torch.float32)
        local = torch.empty((M, N), dtype=torch.float32, device=inp.device)
        dummy = torch.empty((M, 1), dtype=torch.float32, device=inp.device)
        with torch_device_fn.device(inp.device):
            if src_dtype == torch.int16:
                _fast_dot_local_i16[(M // BM,)](
                    inp,
                    local,
                    dummy,
                    u,
                    N,
                    NG,
                    M,
                    G=G,
                    BM=BM,
                    num_warps=4,
                    buffer_size_limit=2048,
                )
                _fast_convert_i16[(n // BLOCK,)](
                    local,
                    out,
                    BLOCK=BLOCK,
                    num_warps=8,
                    buffer_size_limit=2048,
                )
            else:
                xhi = torch.empty((M, N), dtype=torch.int16, device=inp.device)
                xlo = torch.empty((M, N), dtype=torch.int16, device=inp.device)
                SB = _fast_block(n, 16384)
                _fast_split_i32_kernel[(n // SB,)](
                    inp,
                    xhi,
                    xlo,
                    n,
                    BLOCK=SB,
                    num_warps=8,
                    buffer_size_limit=2048,
                )
                lh = torch.empty((M, N), dtype=torch.float32, device=inp.device)
                ll = torch.empty((M, N), dtype=torch.float32, device=inp.device)
                dummy2 = torch.empty((M, 1), dtype=torch.float32, device=inp.device)
                _fast_dot_local_i32[(M // BM,)](
                    xhi,
                    xlo,
                    lh,
                    ll,
                    dummy,
                    dummy2,
                    u,
                    N,
                    NG,
                    M,
                    G=G,
                    BM=BM,
                    num_warps=4,
                    buffer_size_limit=2048,
                )
                _fast_convert_i32[(n // BLOCK,)](
                    lh,
                    ll,
                    out,
                    N=N,
                    BLOCK=BLOCK,
                    num_warps=8,
                    buffer_size_limit=2048,
                )
        return out

    # int32 N == 64: single flat kernel, widening in-kernel (no full copy).
    if src_dtype == torch.int32 and N == 64 and N in _FLAT_TM:
        tm = 4 if (M >= 4 and M % 4 == 0) else _FLAT_TM[N]
        BN = tm * N
        if M >= tm and M % tm == 0 and BN >= 64:
            out = torch.empty(inp.shape, dtype=torch.int64, device=inp.device)
            with torch_device_fn.device(inp.device):
                _fast_flat_i32_i64_kernel[(M // tm,)](
                    inp.reshape(-1),
                    out.reshape(-1),
                    N=N,
                    BN=BN,
                    TM=tm,
                    num_warps=8,
                    buffer_size_limit=2048,
                )
            return out
        return None

    if N < 512 or N > 65536 or N % _FAST_G != 0:
        return None
    if src_dtype == torch.int32 and N == 4096:
        out = torch.empty(inp.shape, dtype=torch.int64, device=inp.device)
        with torch_device_fn.device(inp.device):
            _fast_row_i32_i64_kernel[(M,)](
                inp, out, N=N, TILE_N=N, num_warps=8, buffer_size_limit=2048
            )
        return out
    NG = N // _FAST_G
    if is_float:
        if N < 4096 or NG < 32:
            return None
    BM = _fast_pick_bm(M)
    if BM is None:
        return None
    G = _FAST_G
    TILE_PAD = max(16, NG) if NG <= 32 else NG
    small_ng = NG <= 32
    BLOCK = _fast_block(n)
    SBM = 128 if M % 128 == 0 else _fast_pick_bm(M)
    if not small_ng:
        CH = 128 if NG % 128 == 0 else 64
        CB = 128 if M % 128 == 0 else (64 if M % 64 == 0 else _fast_pick_bm(M))
        u_chunk = _mm_tri_u(CH, inp.device, torch.float32)
    out = torch.empty(inp.shape, dtype=expected, device=inp.device)
    u = _mm_tri_u(G, inp.device, torch.float32)
    with torch_device_fn.device(inp.device):
        if is_float:
            local = torch.empty((M, N), dtype=torch.float32, device=inp.device)
            sums_t = torch.empty(
                (TILE_PAD if small_ng else NG, M),
                dtype=torch.float32,
                device=inp.device,
            )
            _fast_dot_local_f32[(M // BM,)](
                inp,
                local,
                sums_t,
                u,
                N,
                NG,
                M,
                G=G,
                BM=BM,
                num_warps=4,
                buffer_size_limit=2048,
            )
            if small_ng:
                pfx_t = torch.empty(
                    (TILE_PAD, M), dtype=torch.float32, device=inp.device
                )
                lmat = _fast_tri(TILE_PAD, inp.device, True)
                _fast_tr_scan_f32[(M // SBM,)](
                    sums_t,
                    pfx_t,
                    lmat,
                    M,
                    TILE=TILE_PAD,
                    BM=SBM,
                    num_warps=4,
                    buffer_size_limit=2048,
                )
                with bf16_fast_store(src_dtype):
                    _fast_add_pfx_f32_tr[(n // BLOCK,)](
                        local,
                        pfx_t,
                        out,
                        N=N,
                        G=G,
                        NG=NG,
                        M=M,
                        BLOCK=BLOCK,
                        num_warps=8,
                        buffer_size_limit=2048,
                    )
            else:
                sums_row = torch.empty((M, NG), dtype=torch.float32, device=inp.device)
                pfx_row = torch.empty((M, NG), dtype=torch.float32, device=inp.device)
                if not tle_copy(sums_t, sums_row.T):
                    EB = _fast_block(M * NG, 8192)
                    _fast_extract_t2row[(M * NG // EB,)](
                        sums_t,
                        sums_row,
                        M,
                        NG=NG,
                        BLOCK=EB,
                        num_warps=8,
                        buffer_size_limit=2048,
                    )
                _fast_chunk_scan_f32[(M // CB,)](
                    sums_row,
                    pfx_row,
                    u_chunk,
                    NG=NG,
                    C=CH,
                    BM=CB,
                    num_warps=4,
                    buffer_size_limit=2048,
                )
                with bf16_fast_store(src_dtype):
                    _fast_add_pfx_f32_row[(n // BLOCK,)](
                        local,
                        pfx_row,
                        out,
                        N=N,
                        G=G,
                        BLOCK=BLOCK,
                        num_warps=8,
                        buffer_size_limit=2048,
                    )
        elif src_dtype == torch.int16:
            local = torch.empty((M, N), dtype=torch.float32, device=inp.device)
            sums_t = torch.empty(
                (TILE_PAD if small_ng else NG, M),
                dtype=torch.float32,
                device=inp.device,
            )
            _fast_dot_local_i16[(M // BM,)](
                inp,
                local,
                sums_t,
                u,
                N,
                NG,
                M,
                G=G,
                BM=BM,
                num_warps=4,
                buffer_size_limit=2048,
            )
            if small_ng:
                hi_t = torch.empty(
                    (TILE_PAD, M), dtype=torch.float32, device=inp.device
                )
                lo_t = torch.empty(
                    (TILE_PAD, M), dtype=torch.float32, device=inp.device
                )
                ph_t = torch.empty(
                    (TILE_PAD, M), dtype=torch.float32, device=inp.device
                )
                pl_t = torch.empty(
                    (TILE_PAD, M), dtype=torch.float32, device=inp.device
                )
                ROWS = _fast_rows(M)
                _fast_split_sums_t[(M // ROWS, TILE_PAD)](
                    sums_t,
                    hi_t,
                    lo_t,
                    M,
                    NG=NG,
                    TILE=TILE_PAD,
                    ROWS=ROWS,
                    num_warps=8,
                    buffer_size_limit=2048,
                )
                lmat = _fast_tri(TILE_PAD, inp.device, True)
                _fast_tr_scan_f32_pair[(M // SBM,)](
                    hi_t,
                    lo_t,
                    ph_t,
                    pl_t,
                    lmat,
                    M,
                    TILE=TILE_PAD,
                    BM=SBM,
                    num_warps=4,
                    buffer_size_limit=2048,
                )
                if M * NG >= 65536:
                    pfx_t = torch.empty(
                        (TILE_PAD, M), dtype=torch.int32, device=inp.device
                    )
                    CB2 = _fast_block(TILE_PAD * M, 4096)
                    _fast_combine_pfx_tr_i32[(TILE_PAD * M // CB2,)](
                        ph_t,
                        pl_t,
                        pfx_t,
                        BLOCK=CB2,
                        num_warps=8,
                        buffer_size_limit=2048,
                    )
                    _fast_add_pfx_i16_tr_single[(n // BLOCK,)](
                        local,
                        pfx_t,
                        out,
                        N=N,
                        G=G,
                        NG=NG,
                        M=M,
                        BLOCK=BLOCK,
                        num_warps=8,
                        buffer_size_limit=2048,
                    )
                else:
                    _fast_add_pfx_i16_tr[(n // BLOCK,)](
                        local,
                        ph_t,
                        pl_t,
                        out,
                        N=N,
                        G=G,
                        NG=NG,
                        M=M,
                        BLOCK=BLOCK,
                        num_warps=8,
                        buffer_size_limit=2048,
                    )
            else:
                sums_row = torch.empty((M, NG), dtype=torch.float32, device=inp.device)
                if not tle_copy(sums_t, sums_row.T):
                    EB = _fast_block(M * NG, 8192)
                    _fast_extract_t2row[(M * NG // EB,)](
                        sums_t,
                        sums_row,
                        M,
                        NG=NG,
                        BLOCK=EB,
                        num_warps=8,
                        buffer_size_limit=2048,
                    )
                hi_row = torch.empty((M, NG), dtype=torch.float32, device=inp.device)
                lo_row = torch.empty((M, NG), dtype=torch.float32, device=inp.device)
                SB2 = _fast_block(M * NG, 16384)
                _fast_split_row_f32[(M * NG // SB2,)](
                    sums_row,
                    hi_row,
                    lo_row,
                    BLOCK=SB2,
                    num_warps=8,
                    buffer_size_limit=2048,
                )
                ph_f = torch.empty((M, NG), dtype=torch.float32, device=inp.device)
                pl_f = torch.empty((M, NG), dtype=torch.float32, device=inp.device)
                _fast_chunk_scan_f32[(M // CB,)](
                    hi_row,
                    ph_f,
                    u_chunk,
                    NG=NG,
                    C=CH,
                    BM=CB,
                    num_warps=4,
                    buffer_size_limit=2048,
                )
                _fast_chunk_scan_f32[(M // CB,)](
                    lo_row,
                    pl_f,
                    u_chunk,
                    NG=NG,
                    C=CH,
                    BM=CB,
                    num_warps=4,
                    buffer_size_limit=2048,
                )
                pfx_row = torch.empty((M, NG), dtype=torch.int32, device=inp.device)
                _fast_combine_pfx_i32[(M * NG // SB2,)](
                    ph_f,
                    pl_f,
                    pfx_row,
                    BLOCK=SB2,
                    num_warps=8,
                    buffer_size_limit=2048,
                )
                _fast_add_pfx_i16_row[(n // BLOCK,)](
                    local,
                    pfx_row,
                    out,
                    N=N,
                    G=G,
                    BLOCK=BLOCK,
                    num_warps=8,
                    buffer_size_limit=2048,
                )
        elif src_dtype == torch.int32:
            xhi = torch.empty((M, N), dtype=torch.int16, device=inp.device)
            xlo = torch.empty((M, N), dtype=torch.int16, device=inp.device)
            SB = _fast_block(n, 16384)
            _fast_split_i32_kernel[(n // SB,)](
                inp,
                xhi,
                xlo,
                n,
                BLOCK=SB,
                num_warps=8,
                buffer_size_limit=2048,
            )
            lh = torch.empty((M, N), dtype=torch.float32, device=inp.device)
            ll = torch.empty((M, N), dtype=torch.float32, device=inp.device)
            nsum = TILE_PAD if small_ng else NG
            sh_t = torch.empty((nsum, M), dtype=torch.float32, device=inp.device)
            sl_t = torch.empty((nsum, M), dtype=torch.float32, device=inp.device)
            _fast_dot_local_i32[(M // BM,)](
                xhi,
                xlo,
                lh,
                ll,
                sh_t,
                sl_t,
                u,
                N,
                NG,
                M,
                G=G,
                BM=BM,
                num_warps=4,
                buffer_size_limit=2048,
            )
            if small_ng:
                hh_t = torch.empty(
                    (TILE_PAD, M), dtype=torch.float32, device=inp.device
                )
                hl_t = torch.empty(
                    (TILE_PAD, M), dtype=torch.float32, device=inp.device
                )
                lh_t = torch.empty(
                    (TILE_PAD, M), dtype=torch.float32, device=inp.device
                )
                ll_t = torch.empty(
                    (TILE_PAD, M), dtype=torch.float32, device=inp.device
                )
                ROWS = _fast_rows(M)
                # Split sh_t / sl_t into transposed base-4096 planes.
                _fast_split_sums_t_pair[(M // ROWS, TILE_PAD)](
                    sh_t,
                    sl_t,
                    hh_t,
                    hl_t,
                    lh_t,
                    ll_t,
                    M,
                    NG=NG,
                    ROWS=ROWS,
                    num_warps=8,
                    buffer_size_limit=2048,
                )
                phh = torch.empty((TILE_PAD, M), dtype=torch.float32, device=inp.device)
                phl = torch.empty((TILE_PAD, M), dtype=torch.float32, device=inp.device)
                plh = torch.empty((TILE_PAD, M), dtype=torch.float32, device=inp.device)
                pll = torch.empty((TILE_PAD, M), dtype=torch.float32, device=inp.device)
                lmat = _fast_tri(TILE_PAD, inp.device, True)
                _fast_tr_scan_f32_pair[(M // SBM,)](
                    hh_t,
                    hl_t,
                    phh,
                    phl,
                    lmat,
                    M,
                    TILE=TILE_PAD,
                    BM=SBM,
                    num_warps=4,
                    buffer_size_limit=2048,
                )
                _fast_tr_scan_f32_pair[(M // SBM,)](
                    lh_t,
                    ll_t,
                    plh,
                    pll,
                    lmat,
                    M,
                    TILE=TILE_PAD,
                    BM=SBM,
                    num_warps=4,
                    buffer_size_limit=2048,
                )
                _fast_add_pfx_i32_tr[(n // BLOCK,)](
                    lh,
                    ll,
                    phh,
                    phl,
                    plh,
                    pll,
                    out,
                    N=N,
                    G=G,
                    NG=NG,
                    M=M,
                    BLOCK=BLOCK,
                    num_warps=8,
                    buffer_size_limit=2048,
                )
            else:
                sh_row = torch.empty((M, NG), dtype=torch.float32, device=inp.device)
                sl_row = torch.empty((M, NG), dtype=torch.float32, device=inp.device)
                okh = tle_copy(sh_t, sh_row.T)
                okl = tle_copy(sl_t, sl_row.T)
                if not (okh and okl):
                    EB = _fast_block(M * NG, 8192)
                    _fast_extract_t2row_pair[(M * NG // EB,)](
                        sh_t,
                        sl_t,
                        sh_row,
                        sl_row,
                        M,
                        NG=NG,
                        BLOCK=EB,
                        num_warps=8,
                        buffer_size_limit=2048,
                    )
                hh_row = torch.empty((M, NG), dtype=torch.float32, device=inp.device)
                hl_row = torch.empty((M, NG), dtype=torch.float32, device=inp.device)
                lh_row = torch.empty((M, NG), dtype=torch.float32, device=inp.device)
                ll_row = torch.empty((M, NG), dtype=torch.float32, device=inp.device)
                SB2 = _fast_block(M * NG, 16384)
                _fast_split_row_f32_pair[(M * NG // SB2,)](
                    sh_row,
                    sl_row,
                    hh_row,
                    hl_row,
                    lh_row,
                    ll_row,
                    BLOCK=SB2,
                    num_warps=8,
                    buffer_size_limit=2048,
                )
                pha = torch.empty((M, NG), dtype=torch.float32, device=inp.device)
                phb = torch.empty((M, NG), dtype=torch.float32, device=inp.device)
                pla = torch.empty((M, NG), dtype=torch.float32, device=inp.device)
                plb = torch.empty((M, NG), dtype=torch.float32, device=inp.device)
                for src, dst in (
                    (hh_row, pha),
                    (hl_row, phb),
                    (lh_row, pla),
                    (ll_row, plb),
                ):
                    _fast_chunk_scan_f32[(M // CB,)](
                        src,
                        dst,
                        u_chunk,
                        NG=NG,
                        C=CH,
                        BM=CB,
                        num_warps=4,
                        buffer_size_limit=2048,
                    )
                ph_row = torch.empty((M, NG), dtype=torch.int32, device=inp.device)
                pl_row = torch.empty((M, NG), dtype=torch.int32, device=inp.device)
                _fast_combine_pfx_i32_pair[(M * NG // SB2,)](
                    pha,
                    phb,
                    pla,
                    plb,
                    ph_row,
                    pl_row,
                    BLOCK=SB2,
                    num_warps=8,
                    buffer_size_limit=2048,
                )
                _fast_add_pfx_i32_row[(n // BLOCK,)](
                    lh,
                    ll,
                    ph_row,
                    pl_row,
                    out,
                    N=N,
                    G=G,
                    BLOCK=BLOCK,
                    num_warps=8,
                    buffer_size_limit=2048,
                )
    return out


def cumsum_wrapper(inp, dim=1, dtype=None, out=None):
    if not isinstance(dim, int):
        raise TypeError("scan dim must be an integer")
    dims = normalize_dims(inp, dim)
    shape = inp.shape
    if dtype is None and out is not None:
        dtype = out.dtype
    dtype = reduction_dtype(inp, dtype)
    if dtype == torch.bool and inp.ndim and inp.numel():
        raise RuntimeError("cumsum is not implemented for nonempty bool outputs")
    if out is not None and (out.dtype != dtype or out.device != inp.device):
        raise RuntimeError("cumsum out must match the requested dtype and input device")

    if not inp.ndim or not inp.numel():
        result = torch.empty(shape, dtype=dtype, device=inp.device)
        if inp.numel():
            copy_to(result, inp)
        if out is not None:
            return copy_to(prepare_out(out, shape, dtype, inp.device), result)
        return result

    fast = _fast_cumsum(inp, dims[0], dtype, out)
    if fast is not None:
        return fast

    # Narrow integers retain the tuned vendor paths: every local scan/group
    # (at most 16384 lanes) fits int32 and its cross-group sums use int64.
    # INT32 values do not have that bound, so widen before scanning.
    narrow_widen = dtype == torch.int64 and inp.dtype in (
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
    )
    inp = contiguous_cast(inp, None if narrow_widen else dtype)
    dim = dims[0]
    N = shape[dim]
    M = inp.numel() // N
    K = 1
    for size in shape[dim + 1 :]:
        K *= size
    M //= K

    # Exact aliasing is safe: row/flat/MM tiles load before storing to their
    # disjoint addresses; grouped scans finish the sums pass first, and the
    # middle-axis path materializes its complete prefixes before copying back.
    # A different view of overlapping storage still needs a temporary.
    direct = (
        out is not None
        and out.is_contiguous()
        and (out is inp or not torch._C._is_alias_of(inp, out))
    )
    work = (
        prepare_out(out, shape, dtype, inp.device)
        if direct
        else torch.empty(shape, dtype=dtype, device=inp.device)
    )
    if K == 1:
        with torch_device_fn.device(inp.device):
            _scan_rows_into(inp, work, M, N)
    else:
        _scan_mid_into(inp, work, M, N, K)
    if out is not None and work is not out:
        return copy_to(prepare_out(out, shape, dtype, inp.device), work)
    return work


def cumsum(inp, dim=1, *, dtype=None):
    logger.debug("GEMS_KUNLUNXIN CUMSUM")
    return cumsum_wrapper(inp, dim, dtype)


def cumsum_out(inp, dim=1, *, dtype=None, out):
    logger.debug("GEMS_KUNLUNXIN CUMSUM_OUT")
    return cumsum_wrapper(inp, dim, dtype, out)


@libentry()
@triton.jit(do_not_specialize=["K", "INNER"])
def normed_cumsum_strided_kernel(inp, out, K, INNER, BLOCK: tl.constexpr):
    row = ext.program_id(0)
    outer = row // INNER
    inner = row % INNER
    base = outer * K * INNER + inner
    offsets = tl.arange(0, BLOCK)
    mask = offsets < K
    x = tl.load(inp + base + offsets * INNER, mask=mask, other=0.0)
    if x.dtype.is_fp16() | x.dtype.is_bf16():
        x = x.to(tl.float32)
    total = tl.sum(x, axis=0)
    result = tl.cumsum(x, axis=0) / total
    tl.store(out + base + offsets * INNER, result, mask=mask)


_FUSED_MAX_N = 4096


@libentry()
@triton.jit
def normed_cumsum_fused_kernel(
    inp,
    out,
    N: tl.constexpr,
    TILE_N: tl.constexpr,
    NEED_MASK: tl.constexpr,
    TILE_M: tl.constexpr,
):
    """TILE_M consecutive rows per program (TILE_M = 1 -> one row per program);
    every row is a single-shot 1D scan divided by the row total.  MUST be
    launched with n_rows % TILE_M == 0: a runtime per-row guard cannot wrap a
    scan on this backend (ConvertTritonXPUToLLVM rejects tt.scan inside a
    runtime scf.if, PassManager::run failed), so the remainder rows are covered
    by a TILE_M = 1 launch in the wrapper.  Only TILE_N lanes are live at a
    time, so TILE_M amortizes program-launch overhead on the launch-bound
    huge-n_rows / small-N corner (measured [64,512,512]: 32768 one-row
    programs -> 16.9ms with the old 8192-lane kernel)."""
    pid = ext.program_id(0)
    n_offsets = tl.arange(0, TILE_N)
    for i in tl.static_range(TILE_M):
        row_off = (pid * TILE_M + i) * N
        if NEED_MASK:
            mask = n_offsets < N
            x = tl.load(inp + row_off + n_offsets, mask=mask, other=0.0)
        else:
            x = tl.load(inp + row_off + n_offsets)
        if tl.constexpr(x.dtype.is_bf16()) or tl.constexpr(x.dtype.is_fp16()):
            x = x.to(tl.float32)
        total = tl.sum(x, axis=0)
        r = tl.cumsum(x, axis=0) / total
        if NEED_MASK:
            tl.store(out + row_off + n_offsets, r, mask=mask)
        else:
            tl.store(out + row_off + n_offsets, r)


@libentry()
@triton.jit(do_not_specialize=["K"])
def normed_cumsum_div_kernel(y, K, ACC_DTYPE: tl.constexpr, BLOCK: tl.constexpr):
    """K > _FUSED_MAX_N: in-place division of a scanned row by the row total
    (the scan's last element).  The scan itself is produced by the proven
    _scan_rows_into chunked path; in-place is safe because each program only
    touches its own row and never re-reads what it wrote."""
    row = ext.program_id(0)
    total = tl.load(y + row * K + (K - 1)).to(ACC_DTYPE)
    for start in range(0, K, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < K
        x = tl.load(y + row * K + offs, mask=mask).to(ACC_DTYPE)
        tl.store(y + row * K + offs, x / total, mask=mask)


_NORMED_MM_MAX_K = 512
_NORMED_U_CACHE = {}


def _normed_tri_u(TK, dev):
    key = (TK, dev)
    u = _NORMED_U_CACHE.get(key)
    if u is None:
        u = torch.triu(torch.ones(TK, TK, dtype=torch.float32, device=dev))
        _NORMED_U_CACHE[key] = u
    return u


@libentry()
@triton.jit
def normed_cumsum_mm_kernel(inp, out, u_ptr, M, K, TK: tl.constexpr, BM: tl.constexpr):
    """normed_cumsum as a prefix-sum matmul: Y = X @ U with U upper-triangular
    ones gives Y[m,k] = sum_{j<=k} X[m,j] (the cumulative sum), vectorized across
    BM rows by a single tl.dot (ieee -> fp32-exact); normed = Y / row_total. This
    turns the launch-bound many-row / short-K corner (one scan per row -> millions
    of programs) into a few GEMM tiles.
    NOTE: TK is the next MULTIPLE OF 16 >= K, NOT next_pow2 -- an oversized pow2
    contraction with many zero-padded lanes makes tl.dot drop terms on this
    backend (verified: K=100/TK=128 wrong, K=100/TK=112 correct)."""
    pid = ext.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    mmask = rm < M
    kk = tl.arange(0, TK)
    kmask = kk < K
    x = tl.load(
        inp + rm[:, None] * K + kk[None, :],
        mask=mmask[:, None] & kmask[None, :],
        other=0.0,
    ).to(tl.float32)
    jj = tl.arange(0, TK)
    u = tl.load(u_ptr + jj[:, None] * TK + kk[None, :]).to(tl.float32)
    y = tl.dot(x, u, input_precision="ieee")
    inv = 1.0 / tl.sum(x, axis=1)
    r = y * inv[:, None]
    tl.store(
        out + rm[:, None] * K + kk[None, :],
        r.to(out.dtype.element_ty),
        mask=mmask[:, None] & kmask[None, :],
    )


def _normed_mm(inp, out, M, K):
    TK = ((K + 15) // 16) * 16
    BM = 64 if K <= 256 else 32
    u = _normed_tri_u(TK, inp.device)
    grid = (triton.cdiv(M, BM),)
    normed_cumsum_mm_kernel[grid](inp, out, u, M, K, TK=TK, BM=BM, num_warps=4)


def normed_cumsum(inp, dim=-1):
    logger.debug("GEMS_KUNLUNXIN NORMED_CUMSUM")
    assert inp.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    dim = dim % inp.ndim
    inp = inp.contiguous()
    if inp.numel() == 0:
        return torch.empty_like(inp)
    K = inp.size(dim)
    # Short-K prefix-sum-as-matmul fast path (see normed_cumsum_mm_kernel): the
    # many-row / short-K shapes are launch-bound as one-scan-per-row; a GEMM over
    # BM rows collapses that. fp64 and K > cap fall through to the scan path.
    use_mm = (1 < K <= _NORMED_MM_MAX_K) and inp.dtype in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    )
    if inp.stride(dim) != 1:
        M = inp.numel() // K
        inp_t = inp.movedim(dim, -1).contiguous()
        out_t = torch.empty_like(inp_t)
        with torch_device_fn.device(inp.device):
            if use_mm:
                _normed_mm(inp_t, out_t, M, K)
            else:
                _scan_rows_into(inp_t, out_t, M, K)
                out_t = out_t / out_t.narrow(-1, K - 1, 1)
        return out_t.movedim(-1, dim)
    M = inp.numel() // K
    out = torch.empty_like(inp)
    with torch_device_fn.device(inp.device):
        if use_mm:
            _normed_mm(inp, out, M, K)
            return out
        _scan_rows_into(inp, out, M, K)
        return out / out.narrow(-1, K - 1, 1)
