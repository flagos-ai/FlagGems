import math
from math import prod

import torch
import triton
import triton.language as tl

# 1 innermost dimension + up to 7 outer dimensions, all baked in as constexpr
# launch parameters (constexprs add no per-launch argument traffic).
R_MAX = 8


@triton.jit
def _asc_flat(
    src_ptr,
    dst_ptr,
    delta,
    n_elem,
    S0: tl.constexpr,
    T0: tl.constexpr,
    S1: tl.constexpr,
    T1: tl.constexpr,
    S2: tl.constexpr,
    T2: tl.constexpr,
    S3: tl.constexpr,
    T3: tl.constexpr,
    S4: tl.constexpr,
    T4: tl.constexpr,
    S5: tl.constexpr,
    T5: tl.constexpr,
    S6: tl.constexpr,
    T6: tl.constexpr,
    S7: tl.constexpr,
    T7: tl.constexpr,
    BLOCK: tl.constexpr,
    MASKED: tl.constexpr,
    I64: tl.constexpr,
):
    """Flat program tile.

    A program owns BLOCK consecutive elements of the contiguous output, and the
    source offset is recovered from the flat index with a statically unrolled
    innermost-first decomposition.  Used when the innermost dimension is too
    narrow to fill a program on its own.  The tile is expressed as a 2-D
    (1, BLOCK) block because that rank lowers to a measurably better layout and
    vectorization on this backend than the equivalent 1-D (BLOCK,) block.
    """
    pid = tl.program_id(0)
    # Widen the program index before scaling so a large flat tile cannot
    # overflow int32 in `pid * BLOCK` before the I64 cast below.
    if I64:
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)[None, :]
    else:
        offs = pid * BLOCK + tl.arange(0, BLOCK)[None, :]
    src = offs * 0 + delta

    q = offs // S0
    src += (offs - q * S0) * T0
    q1 = q // S1
    src += (q - q1 * S1) * T1
    q2 = q1 // S2
    src += (q1 - q2 * S2) * T2
    q3 = q2 // S3
    src += (q2 - q3 * S3) * T3
    q4 = q3 // S4
    src += (q3 - q4 * S4) * T4
    q5 = q4 // S5
    src += (q4 - q5 * S5) * T5
    q6 = q5 // S6
    src += (q5 - q6 * S6) * T6
    src += (q6 - (q6 // S7) * S7) * T7

    if MASKED:
        m = offs < n_elem
        v = tl.load(src_ptr + src, mask=m, other=0)
        tl.store(dst_ptr + offs, v, mask=m)
    else:
        v = tl.load(src_ptr + src)
        tl.store(dst_ptr + offs, v)


@triton.jit
def _asc_rows(
    src_ptr,
    dst_ptr,
    delta,
    S0: tl.constexpr,
    T0: tl.constexpr,
    S1: tl.constexpr,
    T1: tl.constexpr,
    S2: tl.constexpr,
    T2: tl.constexpr,
    S3: tl.constexpr,
    T3: tl.constexpr,
    S4: tl.constexpr,
    T4: tl.constexpr,
    S5: tl.constexpr,
    T5: tl.constexpr,
    S6: tl.constexpr,
    T6: tl.constexpr,
    S7: tl.constexpr,
    T7: tl.constexpr,
    NCS: tl.constexpr,
    C: tl.constexpr,
    ALIGN: tl.constexpr,
    MASKED: tl.constexpr,
    I64: tl.constexpr,
):
    """Column program tile over one outer multi-index.

    A program owns C consecutive elements of the innermost dimension belonging
    to a single outer multi-index `row`.  The whole outer index chain is scalar
    (evaluated once per program), so the only per-element address term is
    `cols * T0`; with T0 == 1 that is a plain contiguous run and, together with
    the ALIGN hint, the loads vectorise.  Output stores are always contiguous.
    """
    pid = tl.program_id(0)
    if I64:
        pid = pid.to(tl.int64)
    if NCS == 1:
        rt = pid
        cs = pid * 0
    else:
        rt = pid // NCS
        cs = pid - rt * NCS

    # A length-1 row axis keeps the program tile a 2-D (1, C) block.  That block
    # rank measures substantially faster on this backend than the equivalent
    # 1-D (C,) block for the same program count, tile and warp count.
    rows = rt + tl.arange(0, 1)
    q = rows
    base = q * 0 + delta
    q1 = q // S1
    base += (q - q1 * S1) * T1
    q2 = q1 // S2
    base += (q1 - q2 * S2) * T2
    q3 = q2 // S3
    base += (q2 - q3 * S3) * T3
    q4 = q3 // S4
    base += (q3 - q4 * S4) * T4
    q5 = q4 // S5
    base += (q4 - q5 * S5) * T5
    q6 = q5 // S6
    base += (q5 - q6 * S6) * T6
    q7 = q6 // S7
    base += (q6 - q7 * S7) * T7
    # base is a multiple of gcd(delta, outer strides) by construction.
    base = tl.multiple_of(base, ALIGN)

    cols = cs * C + tl.arange(0, C)
    if T0 == 1:
        # Column run is contiguous and starts at a multiple of C.
        cols = tl.max_contiguous(tl.multiple_of(cols, C), C)
    src = base[:, None] + cols[None, :] * T0
    dst = rows[:, None] * S0 + cols[None, :]
    if MASKED:
        m = cols[None, :] < S0
        v = tl.load(src_ptr + src, mask=m, other=0)
        tl.store(dst_ptr + dst, v, mask=m)
    else:
        v = tl.load(src_ptr + src)
        tl.store(dst_ptr + dst, v)


def _pow2(x):
    return 1 << (x - 1).bit_length()


# constexpr padding for unused (size, stride) slots: size 1, stride 0.
_PAD = (1, 0) * R_MAX


def run(self, size, stride, storage_offset=None):
    # The whole wrapper is on the measured path (the profiler puts eval latency
    # at kernel + a constant ~3.6us, only ~1.7us of which is the launch API), so
    # the per-call Python work is kept to C-level primitives: math.prod, zip over
    # reversed iterators, and a slice-extended pair list.
    sizes = [int(x) for x in size]
    n = prod(sizes)
    out = torch.empty(sizes, dtype=self.dtype, device=self.device)
    if n == 0:
        return out

    strides = [int(x) for x in stride]
    own_off = self.storage_offset()
    if storage_offset is None:
        off_abs = own_off
    else:
        off_abs = int(storage_offset)
    delta = off_abs - own_off

    # Walk dims innermost-first: drop unit dims and merge neighbours that are
    # already laid out contiguously with respect to each other.  merged[0]
    # becomes the inner dimension, merged[1:] the outer index.
    merged = []
    for s, t in zip(reversed(sizes), reversed(strides)):
        if s == 1:
            continue
        if merged:
            ps, pt = merged[-1]
            if pt * ps == t:
                merged[-1] = (ps * s, pt)
                continue
        merged.append((s, t))
    if not merged:
        merged.append((1, 0))

    r_dim = len(merged)
    if r_dim > R_MAX:
        raise NotImplementedError(
            "as_strided_copy: effective rank %d exceeds supported %d" % (r_dim, R_MAX)
        )

    s0, t0 = merged[0]
    n_rows = 1
    # ALIGN is a divisibility hint on source offsets relative to the tensor
    # pointer, which already points at self.storage_offset().  The absolute
    # element offset is own_off + delta + outer_index, so a valid hint must
    # divide own_off, delta and every outer stride; ignoring own_off could
    # claim more alignment than the view actually has.
    g = math.gcd(abs(own_off), abs(delta))
    for s, t in merged[1:]:
        n_rows *= s
        if g != 1:
            g = math.gcd(g, abs(t))
    if g == 0:
        g = 16

    # The source address is derived from relative offsets, so int32 is only
    # safe when every reachable relative offset (including a negative delta)
    # fits.  Keep a tile-sized margin for the last flat tile, whose lanes are
    # computed before masking.
    span = sum((s - 1) * abs(t) for s, t in zip(sizes, strides))
    max_rel = max(abs(delta), abs(delta + span))
    i64 = max_rel > 2147483647 or n > 2147483647 - 65536
    nbit = (n - 1).bit_length()

    # Per-program tile target.  Measured on this target: per-element kernel cost
    # falls sharply as the work a single program owns grows (float16 ::4 took
    # 39.4us at 512 programs and 14.8us at 128), while block rank and warp count
    # are separate, already-tuned levers.  Keep the small shapes at 1024-2048
    # elements so they stay launch-bound, and give the two largest shapes 8192
    # elements (~32-64 programs) to amortise the per-program cost.
    sh = nbit - 6
    if sh <= 10:
        tile = 1024
    elif sh == 11:
        tile = 2048
    else:
        tile = 8192
    # Per-program byte budget.  Measured on this target, a 32KB per-program tile
    # is unsafe where the element type is floating point AND the access is a
    # stride-2 gather: float32 at 8192 elements and float16/bfloat16 at 16384
    # elements both reproducibly degrade 5-6x (~76us instead of ~11-13us), in
    # either kernel, while int16 at 16384, int32 at 8192 and bool at 16384 (the
    # same 32KB, same gather) are fine and faster.  Floats therefore get a 16KB
    # column budget, integer/bool get 32KB.
    esz = self.element_size()
    big = tile >= 8192
    if big:
        if self.dtype.is_floating_point:
            ctile = 16384 // esz
            ftile = 16384 if esz <= 2 else tile
        else:
            ctile = 32768 // esz
            if ctile > 16384:
                ctile = 16384
            ftile = 16384 if esz == 2 else tile
    else:
        ctile = tile
        ftile = tile

    # Flat constexpr argument list: the merged pairs plus padding to R_MAX.
    flat = []
    for s, t in merged:
        flat.append(s)
        flat.append(t)
    flat.extend(_PAD[: 2 * (R_MAX - r_dim)])

    if _pow2(s0) >= tile:
        # The innermost dimension alone fills a program: scalar outer chain.
        c = ctile
        ncs = (s0 + c - 1) // c
        nw = c >> 8
        if nw < 1:
            nw = 1
        elif nw > 8:
            nw = 8
        _asc_rows[(n_rows * ncs,)](
            self,
            out,
            delta,
            *flat,
            NCS=ncs,
            C=c,
            ALIGN=g,
            MASKED=s0 % c != 0,
            I64=i64,
            num_warps=nw,
        )
    else:
        # Narrow inner dimension: tile over the flat contiguous output instead.
        block = ftile if ftile < n else 1 << nbit
        nw = block >> 8
        if nw < 1:
            nw = 1
        elif nw > 8:
            nw = 8
        _asc_flat[((n + block - 1) // block,)](
            self,
            out,
            delta,
            n,
            *flat,
            BLOCK=block,
            MASKED=n % block != 0,
            I64=i64,
            num_warps=nw,
        )
    return out
