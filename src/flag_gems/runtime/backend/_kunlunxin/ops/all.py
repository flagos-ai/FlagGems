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

import logging
import os

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.reduction_helpers import (
    contiguous_cast,
    fill_scalar_,
    normalize_dims,
)

try:
    import triton.experimental.tle.language as tle
    from triton.runtime import driver
    from triton.tools.tensor_descriptor import TensorDescriptor

    _HAS_TLE = True
except ImportError:  # triton without the XPU tile-language extension
    _HAS_TLE = False

# The row kernel below asks for `num_stages=2` on its loop, which is the whole
# difference between 38us and 63us on (4096,4096) fp16. That attribute only has an
# effect when `tritonxpu-tle-pipeline` runs, and the pass reads this variable at
# pass-construction time (first compile), so it has to be set before that -- import
# time is early enough. It is a no-op for loops that do not carry the attribute.
# `sum.py` sets the same thing; setdefault keeps this idempotent.
os.environ.setdefault("TRITONXPU_TLE_PIPELINE", "1")

logger = logging.getLogger(__name__)

# torch.all: Tests if all elements in input evaluate to True. If the dtype of input
#            is not BOOL, then test if all elements in input evaluate to non-zero value

# ---- perf design (2026-09-05, measured on XPU dev6) ----
# Same skeleton as any.py (see the design note there): reduce-op cost dominates, so
# ALL is a native fp32 MIN(|x|) reduction; result = (min != 0). For real values,
# min(|x|) == 0  <=>  some element is +/-0  <=>  NOT all(x != 0), so (min != 0) is
# exactly torch.all (NaN -> |NaN|=NaN -> !=0 -> True, matching torch's nonzero rule).
# fp16 accumulates natively (~253GB/s); bf16 tl.minimum promotes to fp32 on XPU.
# The old per-element `val != 0` AND-tree (int1) was ~97GB/s; the int32-word paths
# were not viable for ALL (a nonzero int32 word does not imply all bytes nonzero).

BLOCK_M_DEFAULT = 64
BLOCK_N_DEFAULT = 512


def _acc_dtype(dt):
    return tl.float16 if dt == torch.float16 else tl.float32


# =============================================================================
# tle min row-reduce fast path (2026-09-16)
# =============================================================================
# Row-wise `all` is a `min |x|` reduce, and the pointer kernel reads at the known
# GM->LM read-rate wall (~545 GB/s): on (4096,4096) f32 it measured 119us against
# torch's 40us. `tle.gpu` moves the same tile with the cluster DMA instead.
# Kernel shape matters more than any knob here: a per-iteration cross-lane
# `tl.min(tile, axis=1)` measured 302us on that shape (32 barrier-bound reduces),
# a 2-D accumulator with ONE reduce at the end 96us, against 140us for the pointer
# path in the same window — and (64,64) at 9.6us against 15.4us.
#
# The output goes out as int8 and is viewed back as bool by the caller, so the
# second launch the pointer path needs for large M disappears too. bf16 rides an
# fp16 *view* (its zero is the same 15-bit pattern) because bf16 handled natively
# on this path measured ~7x the fp16 cost; bool rides an int8 view for the same
# reason plus a pre-existing miscompile in the pointer path (see `_per_row_all`).
_TLE_TL_DTYPE = {
    torch.float16: tl.float16,
    torch.float32: tl.float32,
    torch.bfloat16: tl.bfloat16,
    torch.int8: tl.int8,  # bool rides here, through an int8 view
}
# (M, N, itemsize) -> (xblock, yblock, row_blocks). Sizing rule: xblock*yblock*4B
# (the fp32 accumulator, the bigger resident) <= 128 KB per buffer, two buffers for
# the pipelined loop. 512-row tiles blow the budget ("TLE kernel stack is over the
# local-memory budget"); yblock 128 measured faster than 64.
_TLE_MIN_GEOM = {}
_TLE_MIN_PLANS = {}
_TLE_MIN_FLAT_LAUNCHERS = None
_TLE_MIN_MISS = object()
# (M, N, dtype) keys whose tle compile failed: a failed compile is re-paid on
# every call (the plan cache above only memoizes successes, and on this triton a
# failure leaves no cache entry behind).  See `_per_row_all` for the measurement.
_TLE_MIN_FAILED = set()


def _npo2(x):
    return 1 << (x - 1).bit_length() if x > 1 else 1


def _tle_min_available():
    if not _HAS_TLE:
        return False
    if os.environ.get("TRITON_ENABLE_XCN_BACKEND"):
        return False
    return os.environ.get("TRITON_XPU_ARCH", "3") == "3"


_TLE_MIN_AVAILABLE = _tle_min_available()


def _tle_min_flat_launchers():
    global _TLE_MIN_FLAT_LAUNCHERS
    if _TLE_MIN_FLAT_LAUNCHERS is _TLE_MIN_MISS:
        _TLE_MIN_FLAT_LAUNCHERS = (
            getattr(driver.active, "flat_launchers", None) if _HAS_TLE else None
        )
    return _TLE_MIN_FLAT_LAUNCHERS


@triton.jit(
    do_not_specialize=["N"],
    do_not_specialize_on_alignment=["a_desc", "c_desc"],
)
def _tle_min_row_kernel(
    a_desc,
    c_desc,
    N,
    XBLOCK: tl.constexpr,
    YBLOCK: tl.constexpr,
    IN_DTYPE: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
    NS: tl.constexpr,
    NEED_ZERO: tl.constexpr,
):
    """`c[m] = (min_j |a[m, j]| != 0)` for a contiguous `[M, N]` input, as int8.

    ⚠️ Two deliberate differences from the sum twin (`sum.py::_tle_sum_row_kernel`):
    the running value is a **2-D accumulator** reduced once at the end, and the
    partial-tile fill is **+inf** -- the neutral element of min (filling 0 would
    turn every "all non-zero" row into a false).
    """
    pid = tl.program_id(0)
    row_off = pid * XBLOCK

    a_lmem = tle.gpu.alloc(
        [XBLOCK, YBLOCK], dtype=IN_DTYPE, layout=None, scope=tle.gpu.lmem
    )
    # The `[XBLOCK]` result row must be staged in cluster-shared SM, not in an
    # LM strip: the writeback is 1 byte per row (narrower than a cache line), and
    # on KL3 that costs a cross-cluster contention penalty on one 64B GM line
    # (~19us of a 30us norm kernel; see triton docs/xpu3/how_to_write_norm).
    # SM is cluster-shared AND its local_ptr honours the index we pass (the LM
    # one drops it and hands back only this core's slice -- verified by the norm
    # case study), so every core drops its own lane in and the writeback leaves
    # as one contiguous `emitCoalescedSM2GM`. Needs the toolchain commit
    # `3d1cdb00` ("support copy_l2g out of a scope=smem buffer, coalesced").
    c_smem = tle.gpu.alloc([XBLOCK], dtype=tl.int8, layout=None, scope=tle.gpu.smem)

    row_ids = tl.broadcast_to(tl.arange(0, XBLOCK)[:, None], (XBLOCK, YBLOCK))
    col_ids = tl.broadcast_to(tl.arange(0, YBLOCK)[None, :], (XBLOCK, YBLOCK))
    a_ptrs = tle.gpu.local_ptr(a_lmem, (row_ids, col_ids))
    c_ptrs = tle.gpu.local_ptr(c_smem, (tl.arange(0, XBLOCK),))

    inf = float("inf")
    acc = tl.full([XBLOCK, YBLOCK], inf, ACC_DTYPE)
    for coff in tl.range(0, N, YBLOCK, num_stages=NS):
        if NEED_ZERO:
            if coff + YBLOCK > N:
                tl.store(a_ptrs, tl.full([XBLOCK, YBLOCK], inf, IN_DTYPE))
        tle.gpu.copy(a_desc, a_lmem, [XBLOCK, YBLOCK], [row_off, coff])
        acc = tl.minimum(acc, tl.abs(tl.load(a_ptrs)).to(ACC_DTYPE))
    r = tl.min(acc, axis=1)
    tl.store(c_ptrs, (r != 0).to(tl.int8))
    tle.gpu.copy(c_smem, c_desc, [XBLOCK], [row_off])


def _tle_min_geom(M, N, itemsize, acc_itemsize):
    key = (M, N, itemsize, acc_itemsize)
    geom = _TLE_MIN_GEOM.get(key)
    if geom is None:
        # Two buffers of <= 128 KB each (software pipelining double-buffers the LM
        # tile), so xblock*yblock*itemsize <= 131072. Measured bests on (4096,4096):
        # fp16/fp32 (512,128)/(512,64) at NS=2 -> 38us/57us; 512 rows blow the
        # budget at 4 B/element.
        row_bytes = N * itemsize
        if row_bytes <= 2048:
            xblock = 512 if M > 64 else 256
        else:
            xblock = min(512, max(128, _npo2(-(-M // 8))))
        # Two clamps, each from a same-window A/B sweep (latin-square order, n=5):
        # (1) The tile must not be wider than M. The old value gave 256 at M=64,
        #     i.e. it cycled 4x the data per tile; snapping it to 64 took (64,64)
        #     f16 from 9388 to 6321 ns (1.485x) and is the main win of that tier.
        #     This one has a principled reason: it holds for any M.
        # (2) For a wide row_bytes AND M >= 4096, 128 beats 512: (4096,4096) f16
        #     1.082x / f32 1.138x. Longer runs are NOT monotonically better --
        #     4KB / 8KB runs drop to 0.69x / 0.35x. The `M >= 4096` bound is
        #     measured, not assumed: the same change lost on all four M=2048
        #     cells, (2048,2048) and (2048,4096) x {f16, f32} (0.897-0.931x, all
        #     in the same direction), so (2) is a single-shape optimum that only
        #     holds at M >= 4096 -- do not generalise it.
        xblock = min(xblock, _npo2(M))
        if row_bytes > 2048 and M >= 4096:
            xblock = min(xblock, 128)
        per_buf = 131072
        # Charge whichever of the input tile and the 2-D accumulator is wider: the
        # accumulator scales with the element count, so an int8 input carrying an
        # fp32 accumulator tripped uni_sram at the same tile that fp16 fit.
        yblock = max(
            8, min(_npo2(N), per_buf // (xblock * max(itemsize, acc_itemsize)))
        )
        while yblock > N and yblock > 1:
            yblock >>= 1
        geom = (xblock, yblock, -(-M // xblock))
        _TLE_MIN_GEOM[key] = geom
    return geom


def _tle_min_row(inp, M, N):
    """`inp` [M, N] contiguous fp16/fp32/bf16/bool -> bool [M] (`all` along the last axis).

    Two views carry dtypes the LM path is bad at:
      * bool -> int8: its storage bytes are 0/1, so `min != 0` over int8 is the same
        predicate, and the conversion happens on the LM tile instead of through a
        masked GM bool load (that path is broken -- see the gate comment in
        `_per_row_all`).
      * bf16 -> fp16: "is this element +/-0" is a property of the 15 non-sign bits,
        which both formats lay out identically -- a bf16 is zero exactly when its
        fp16 reinterpretation is. No value ever crosses between the formats, so no
        rounding or range issue applies. bf16 on this path measured ~7x the fp16
        cost (550-600us vs 71us on the same tile), while the reinterpretation is
        free."""
    return _tle_min_row_raw(inp, M, N).view(torch.bool)


def _tle_min_row_raw(inp, M, N):
    """Same as `_tle_min_row` but returns the int8 scratch (0/1 per row).

    Two of these chained do a global `all`: row mins, then one min over the row
    mins. Both stages are the same kernel, so both ride the flat-launcher cache."""
    if inp.dtype == torch.bool:
        src = inp.view(torch.int8)
    elif inp.dtype == torch.bfloat16:
        src = inp.view(torch.float16)
    else:
        src = inp
    acc_itemsize = 2 if src.dtype in (torch.float16, torch.int8) else 4
    xblock, yblock, row_blocks = _tle_min_geom(M, N, src.element_size(), acc_itemsize)
    acc_dtype = tl.float16 if src.dtype in (torch.float16, torch.int8) else tl.float32
    consts = (
        xblock,
        yblock,
        _TLE_TL_DTYPE[src.dtype],
        acc_dtype,
        2,  # NS: one prefetch buffer of DMA overlap (38us vs 63us on (4096,4096) fp16)
        N % yblock != 0,
    )
    plan_key = (M, N, src.dtype) + consts
    plan = _TLE_MIN_PLANS.get(plan_key)
    mid = torch.empty(M, dtype=torch.int8, device=inp.device)
    if plan is None:
        # Descriptor ABI: base pointer, then `.shape` (i32) and `.strides` (i64).
        # Shapes copied from sum.py's row plan; a shorter meta list makes the flat
        # launcher replay two operands short (measured the hard way).
        plan = ((row_blocks,), consts, plan_key, (M, N, N, 1), (M, 1, N))
        _TLE_MIN_PLANS[plan_key] = plan
    grid, consts_, key_, a_meta, c_meta = plan

    launchers = _tle_min_flat_launchers()
    if launchers is None:  # triton without the launcher cache: correct, just slower
        _tle_min_row_kernel[grid](
            TensorDescriptor.from_tensor(src, block_shape=[consts_[0], consts_[1]]),
            TensorDescriptor.from_tensor(mid, block_shape=[consts_[0]]),
            N,
            *consts_,
        )
    else:
        launch, stream = launchers.acquire(_tle_min_row_kernel, key_)
        if launch is None:
            kernel = _tle_min_row_kernel[grid](
                TensorDescriptor.from_tensor(src, block_shape=[consts_[0], consts_[1]]),
                TensorDescriptor.from_tensor(mid, block_shape=[consts_[0]]),
                N,
                *consts_,
            )
            launchers.bind(_tle_min_row_kernel, key_, kernel, grid)
        else:
            launch(stream, src.data_ptr(), *a_meta, mid.data_ptr(), *c_meta)
    return mid


def heur_m_block_size(args):
    return min(triton.next_power_of_2(args["M"]), BLOCK_M_DEFAULT)


def heur_n_block_size(args):
    return min(triton.next_power_of_2(args["N"]), BLOCK_N_DEFAULT)


def heur_m_block_size_p(args):
    return min(triton.next_power_of_2(args["P"]), BLOCK_M_DEFAULT)


def heur_n_block_size_p(args):
    return min(triton.next_power_of_2(args["C"]), BLOCK_N_DEFAULT)


def heur_n_block_size_nw(args):
    return min(triton.next_power_of_2(args["NW"]), BLOCK_N_DEFAULT)


@triton.jit
def _min2(a, b):
    return tl.minimum(a, b)


@libentry()
@triton.heuristics(
    values={
        "BLOCK_M": heur_m_block_size,
        "BLOCK_N": heur_n_block_size,
    },
)
@triton.jit
def all_dim_kernel(
    inp,
    out,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ACC: tl.constexpr,
):
    """Per-row ALL: reduce each row's |x| min, store (min != 0)."""
    pid = ext.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    inb = inp + rows * N
    outb = out + rows
    row_mask = rows < M
    acc = tl.full([BLOCK_M, BLOCK_N], float("inf"), ACC)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        mask = row_mask and (cols < N)
        a = tl.load(inb + cols, mask, other=float("inf")).to(ACC)
        acc = tl.minimum(acc, tl.abs(a))
    r = tl.reduce(acc, axis=1, combine_fn=_min2)[:, None]
    tl.store(outb, r != 0, row_mask)


@libentry()
@triton.heuristics(
    values={
        "BLOCK_M": heur_m_block_size,
        "BLOCK_N": heur_n_block_size_nw,
    },
)
@triton.jit
def all_bool_dim_kernel(
    inw,
    out,
    M,
    NW,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Per-row ALL on a bool tensor viewed as int32 words.

    bool bytes are 0x00/0x01, so every word <= 0x01010101 and a word holds all-four
    True iff it equals 0x01010101. min over words == 0x01010101 <=> all elements True.
    (all_dim's official tests use FLOAT_DTYPES only; this covers torch.all(bool).)"""
    pid = ext.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    inb = inw + rows * NW
    outb = out + rows
    row_mask = rows < M
    acc = tl.full([BLOCK_M, BLOCK_N], 0x01010101, tl.int32)
    for off in range(0, NW, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        mask = row_mask and (cols < NW)
        w = tl.load(inb + cols, mask, other=0x01010101)
        acc = tl.minimum(acc, w)
    r = tl.reduce(acc, axis=1, combine_fn=_min2)[:, None]
    tl.store(outb, r == 0x01010101, row_mask)


@libentry()
@triton.heuristics(
    values={
        "BLOCK_M": heur_m_block_size,
        "BLOCK_N": heur_n_block_size,
    },
)
@triton.jit
def all_dim_kernel_f(
    inp,
    out,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ACC: tl.constexpr,
):
    """all_dim_kernel variant storing the raw reduced value (float); see any.py -f note."""
    pid = ext.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    inb = inp + rows * N
    outb = out + rows
    row_mask = rows < M
    acc = tl.full([BLOCK_M, BLOCK_N], float("inf"), ACC)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        mask = row_mask and (cols < N)
        a = tl.load(inb + cols, mask, other=float("inf")).to(ACC)
        acc = tl.minimum(acc, tl.abs(a))
    r = tl.reduce(acc, axis=1, combine_fn=_min2)[:, None]
    tl.store(outb, r, row_mask)


@libentry()
@triton.heuristics(
    values={
        "BLOCK_M": heur_m_block_size,
        "BLOCK_N": heur_n_block_size_nw,
    },
)
@triton.jit
def all_bool_dim_kernel_f(
    inw,
    out,
    M,
    NW,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """all_bool_dim_kernel variant storing the raw int32 reduced value; see any.py -f note."""
    pid = ext.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    inb = inw + rows * NW
    outb = out + rows
    row_mask = rows < M
    acc = tl.full([BLOCK_M, BLOCK_N], 0x01010101, tl.int32)
    for off in range(0, NW, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        mask = row_mask and (cols < NW)
        w = tl.load(inb + cols, mask, other=0x01010101)
        acc = tl.minimum(acc, w)
    r = tl.reduce(acc, axis=1, combine_fn=_min2)[:, None]
    tl.store(outb, r, row_mask)


# ---- global (all elements reduced to a single bool): two-stage ----
# 512 leads: it makes stage-1 grid = cdiv(512, 64) = 8 = one program per KL3 cluster,
# the "one program per cluster" optimum. Measured on 1M (dev2, warmup=500): stage total
# 26.5/27.2/26.7us (fp16/fp32/bf16) at 512 against 29.3/29.7/29.4us at 256 (~+9%). 256
# uses only 4 clusters; 1024 oversubscribes (31-32us). buffer_size_limit is inert here.
_GLOBAL_CHUNKS = (512, 256, 128, 64, 32, 16, 8, 4, 2, 1)


def _pick_chunks(n):
    for p in _GLOBAL_CHUNKS:
        if n % p == 0:
            return p
    return 1


@libentry()
@triton.heuristics(
    values={
        "BLOCK_M": heur_m_block_size_p,
        "BLOCK_N": heur_n_block_size_p,
    },
)
@triton.jit
def all_global_s1(
    inp,
    mid,
    P,
    C,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ACC: tl.constexpr,
):
    """Per-chunk min|.| -> one int32 word per chunk (1 = every element non-zero).

    int32, not int8/bool: a 1-byte GM store scalarizes on this stack (measured
    53.6us against 18.4us for the same 4-byte store, i.e. the trap documented at
    `_per_row_all`), while stage 2 over integer partials is what is cheap.
    """
    pid = ext.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    inb = inp + rows * C
    # Stride the partials by 16 words (64 B) so no two cores land in the same cache
    # line: with the plain `mid + rows`, 64 cores each write a 4-byte word into one
    # 64 B line and KL3 charges a cross-cluster contention penalty (measured ~5 us
    # per kernel: 18.2 -> 13.1 us at the near-empty point, 27.3 -> 22.3 us at
    # C=2048 -- the same trap the row kernel dodges by staging its writeback in SM).
    midb = mid + rows * 16
    row_mask = rows < P
    acc = tl.full([BLOCK_M, BLOCK_N], float("inf"), ACC)
    for off in range(0, C, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        mask = row_mask and (cols < C)
        a = tl.load(inb + cols, mask, other=float("inf")).to(ACC)
        acc = tl.minimum(acc, tl.abs(a))
    r = tl.reduce(acc, axis=1, combine_fn=_min2)[:, None]
    tl.store(midb, (r != 0).to(tl.int32), row_mask)


@libentry()
@triton.jit
def all_global_s2(mid, out, P, BLOCK: tl.constexpr):
    """All of the chunk predicates: `min` over the 0/1 words == 1.

    `other=1` is the neutral element of that min (the AND identity), so padded
    lanes of the last block can never force a false.
    """
    offs = tl.arange(0, BLOCK)
    mask = offs < P
    a = tl.load(mid + offs * 16, mask=mask, other=1)  # stride matches all_global_s1
    r = tl.reduce(a, axis=0, combine_fn=_min2)
    tl.store(out, r == 1)


@libentry()
@triton.jit
def all_global_flat_s1(inp, mid, CHUNK, BLOCK: tl.constexpr, ACC: tl.constexpr):
    """1-D contiguous stage-1 (vs. the 2-D cross-row load in `all_global_s1`).

    The caller guarantees `grid*CHUNK == N` and `CHUNK % BLOCK == 0`, so the body
    needs no mask (the 2-D path's `mask = row_mask and (cols < C)` is always true
    under the actual dispatch, but the compiler cannot know that and pays for the
    mask plus `other=` anyway).

    BLOCK must be picked per dtype. On 1M elements BLOCK=16384 is 1.20-1.26x for
    f16/bf16, but an f32 [16384] accumulator is 64 KB and loses (0.79x); f32's
    sweet spot is 8192, and 32768 is worse for both tiers.
    """
    pid = ext.program_id(0)
    base = pid * CHUNK
    offs0 = tl.arange(0, BLOCK)
    acc = tl.full([BLOCK], float("inf"), ACC)
    for off in range(0, CHUNK, BLOCK):
        v = tl.load(inp + base + off + offs0)
        acc = tl.minimum(acc, tl.abs(v).to(ACC))
    r = tl.min(acc, axis=0)
    # Stride the partials by 16 words (same as all_global_s1) so that no two
    # cores share one 64 B line.
    tl.store(mid + pid * 16, (r != 0).to(tl.int32))


_FLAT_GRID = 8


def _flat_plan(n, itemsize):
    """`(grid, BLOCK)` for the 1-D contiguous stage-1; None when not applicable
    (the caller then falls back to the original 2-D path).

    Admission is deliberately conservative: `grid | n` and `BLOCK | (n // grid)`
    must both hold, which is what makes the mask-free body safe. Anything else
    takes the old path -- no mask branch is added here, so a win of unclear size
    is never mixed in.
    """
    if n % _FLAT_GRID:
        return None
    chunk = n // _FLAT_GRID
    block = 16384 if itemsize <= 2 else 8192
    if chunk % block:
        return None
    return _FLAT_GRID, block


@libentry()
@triton.heuristics(
    values={
        "BLOCK_M": heur_m_block_size_p,
        "BLOCK_N": heur_n_block_size_p,
    },
)
@triton.jit
def all_global_bool_s1(inw, mid, P, C, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = ext.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    inb = inw + rows * C
    midb = mid + rows
    row_mask = rows < P
    acc = tl.full([BLOCK_M, BLOCK_N], 0x01010101, tl.int32)
    for off in range(0, C, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        mask = row_mask and (cols < C)
        w = tl.load(inb + cols, mask, other=0x01010101)
        acc = tl.minimum(acc, w)
    r = tl.reduce(acc, axis=1, combine_fn=_min2)[:, None]
    tl.store(midb, r, row_mask)


@libentry()
@triton.jit
def all_global_bool_s2(mid, out, P, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < P
    a = tl.load(mid + offs, mask=mask, other=0x01010101)
    r = tl.reduce(a, axis=0, combine_fn=_min2)
    tl.store(out, r == 0x01010101)


def _global_all(inp):
    """Reduce a flat contiguous input to a single bool. `inp` must be contiguous."""
    n = inp.numel()
    out = torch.empty_strided((), (), dtype=torch.bool, device=inp.device)

    if inp.dtype == torch.bfloat16:
        # "is this element +/-0" is a property of the 15 non-sign bits, which both
        # formats lay out identically -- a bf16 is zero exactly when its fp16
        # reinterpretation is (same trick as `_tle_min_row`). bf16's conversion
        # lowering costs ~2-3x on this path; measured 1.93x / 3.16x on n = 1M / 4M.
        inp = inp.view(torch.float16)

    if inp.dtype == torch.bool and n % 4 == 0:
        view = inp.reshape(-1).view(torch.int32)
        nw = view.numel()
        p = _pick_chunks(nw)
        c = nw // p
        mid = torch.empty((p,), dtype=torch.int32, device=inp.device)
        with torch_device_fn.device(inp.device):
            all_global_bool_s1[(triton.cdiv(p, BLOCK_M_DEFAULT), 1)](
                view.reshape(p, c), mid, p, c, buffer_size_limit=2048
            )
            if p == 1:
                return (mid[0] == 0x01010101).reshape([])
            all_global_bool_s2[(1, 1)](
                mid, out, p, triton.next_power_of_2(p), buffer_size_limit=2048
            )
        return out

    tle_result = _tle_global_all(inp, out, n)
    if tle_result is not None:
        return tle_result

    plan = _flat_plan(n, inp.element_size())
    if plan is not None:
        grid, block = plan
        acc = _acc_dtype(inp.dtype)
        mid = torch.empty((grid * 16,), dtype=torch.int32, device=inp.device)
        with torch_device_fn.device(inp.device):
            all_global_flat_s1[(grid, 1)](
                inp.reshape(-1),
                mid,
                n // grid,
                BLOCK=block,
                ACC=acc,
                buffer_size_limit=2048,
            )
            all_global_s2[(1, 1)](
                mid, out, grid, triton.next_power_of_2(grid), buffer_size_limit=2048
            )
        return out

    p = _pick_chunks(n)
    c = n // p
    acc = _acc_dtype(inp.dtype)
    # int32 partials, not fp32: the same two-stage shape measured 26.6us (fp32)
    # against 22.0us (int32) on 1M -- stage-1 pays nothing for the integer store
    # (18.0 vs 18.4us) while stage-2 drops from 9.8us to 5.4us, purely because the
    # reduce is over an integer type. Both stages carry the same predicate as
    # before, so the result is unchanged.
    # 16x: the partials are strided by 16 words so no two cores share a cache line
    # on the store (see all_global_s1).
    mid = torch.empty((p * 16,), dtype=torch.int32, device=inp.device)
    with torch_device_fn.device(inp.device):
        all_global_s1[(triton.cdiv(p, BLOCK_M_DEFAULT), 1)](
            inp.reshape(p, c), mid, p, c, ACC=acc, buffer_size_limit=2048
        )
        if p == 1:
            return (mid[0] == 1).reshape([])
        all_global_s2[(1, 1)](
            mid, out, p, triton.next_power_of_2(p), buffer_size_limit=2048
        )
    return out


@triton.jit
def reduce_all(a, b):
    return a and b


@libentry()
@triton.jit
def all_kernel_2(mid, out, mid_size, BLOCK_MID: tl.constexpr):
    """Stage-2 global all reduction (shared with isclose.py)."""
    offset = tl.arange(0, BLOCK_MID)
    mask = offset < mid_size
    val = tl.load(mid + offset, mask=mask, other=1)
    nz = tl.where(mask, val != 0, True)
    result = tl.reduce(nz, axis=0, combine_fn=reduce_all)
    tl.store(out, result)


# 1-D global all through the tle row kernel. The pointer flat path is
# bandwidth-bound at ~150 GB/s on this stack (13-16us on 1M elements against
# aten's 10-12us), while the cluster DMA row kernel streams the same bytes and
# emits one int8 predicate per row. Reshape to [512, n/512] so the 8 programs
# (one per KL3 cluster) each reduce 64 rows; a single 512-byte partial reduce
# finishes the scalar result. Measured on 1M: fp16 11.0us / fp32 12.7us against
# 16.5 / 20.0us for the flat pointer path.
_TLE_GLOBAL_ROWS = 512
_TLE_GLOBAL_XBLOCK = 64
_TLE_GLOBAL_YBLOCK = {
    torch.float16: 512,  # 64x512 fp16 tile = 64 KB
    torch.float32: 256,  # 64x256 fp32 tile = 64 KB
}
_TLE_GLOBAL_FAILED = set()


def _tle_global_all(inp, out, n):
    """Try the tle global path; return `out` or None to keep the old path."""
    if not _TLE_MIN_AVAILABLE or inp.dtype not in _TLE_GLOBAL_YBLOCK:
        return None
    if n < (1 << 18) or n > (1 << 24) or n % _TLE_GLOBAL_ROWS:
        return None
    cols = n // _TLE_GLOBAL_ROWS
    xblock = _TLE_GLOBAL_XBLOCK
    yblock = _TLE_GLOBAL_YBLOCK[inp.dtype]
    # Keep the column loop mask-free so the kernel never takes its padded fill.
    if cols < yblock or cols % yblock:
        return None
    key = (inp.dtype, n)
    if key in _TLE_GLOBAL_FAILED:
        return None
    mid = torch.empty(_TLE_GLOBAL_ROWS, dtype=torch.int8, device=inp.device)
    try:
        with torch_device_fn.device(inp.device):
            _tle_min_row_kernel[(_TLE_GLOBAL_ROWS // xblock,)](
                TensorDescriptor.from_tensor(
                    inp.view(_TLE_GLOBAL_ROWS, cols),
                    block_shape=[xblock, yblock],
                ),
                TensorDescriptor.from_tensor(mid, block_shape=[xblock]),
                cols,
                xblock,
                yblock,
                _TLE_TL_DTYPE[inp.dtype],
                _TLE_TL_DTYPE[inp.dtype],
                2,
                False,
            )
            all_kernel_2[(1,)](
                mid,
                out,
                _TLE_GLOBAL_ROWS,
                _TLE_GLOBAL_ROWS,
                buffer_size_limit=2048,
            )
    except Exception as exc:  # noqa: BLE001 -- any gap re-uses the old path
        _TLE_GLOBAL_FAILED.add(key)
        logger.debug("GEMS_KUNLUNXIN ALL tle global fast path unavailable (%s)", exc)
        return None
    return out


def all(inp):
    logger.debug("GEMS_KUNLUNXIN ALL")
    # NOTE (2026-09-16): a TLE flat staging path (row-min over [P, C], then one
    # more pass over the P partials) was tried here and parked: its staging shapes
    # hit `TritonXPUUnrollControl` uni_sram overflows, and a failed compile is only
    # paid for *per call* -- the fallback then masked it into an 8 s/call benchmark
    # cell. The row path below is unaffected; see evidence/all-dim-20260916/ §5.
    dtype = torch.uint8 if inp.dtype == torch.uint8 else torch.bool
    if not inp.numel():
        return fill_scalar_(torch.empty((), dtype=dtype, device=inp.device), 1)
    # The flat kernel must only see logical elements. Its packed-bool route
    # needs both a complete word and a word-aligned start.
    widen = inp.dtype == torch.uint8 or (
        inp.dtype == torch.bool and (inp.numel() % 4 or inp.storage_offset() % 4)
    )
    source = contiguous_cast(inp, torch.float32 if widen else inp.dtype)
    result = _global_all(source)
    return contiguous_cast(result, dtype) if dtype == torch.uint8 else result


def _per_row_all(inp, M, N, out_shape):
    """Reduce a contiguous [M, N] view over its N axis (per row) -> bool tensor.

    See any.py `_per_row_any`: large M uses the wide-scratch two-step form to avoid
    the scalarizing 1-byte bool output store; small M stays single-kernel."""
    # All dtypes ride the tle path when they can: fp16/fp32 natively, bool through
    # an int8 view and bf16 through an fp16 view (see `_tle_min_row` for why those
    # are exact).
    #
    # ⚠️ bool must never reach the pointer kernels *as bool*: their float branch
    # mis-loads 1-byte elements as 0 on XPU for many (M, N) -- an all-True bool
    # (100, 33) came back 100/100 rows "not all" (uint8 broke identically;
    # fp16/fp32/bf16 are unaffected; verified 2026-09-17) -- and the tle compile
    # itself trips `uni_sram` for shapes like (64, 257) bool, so that fallback
    # *is* reached on the default config.  The fallback therefore keeps bool on
    # the int32 word path: pad N up to a multiple of 4 with True (the AND-neutral
    # element) and view the bytes as words.
    key = (M, N, inp.dtype)
    src_ok = inp.dtype in (torch.float16, torch.float32, torch.bfloat16, torch.bool)
    # The descriptor path needs a full minimum column tile. Let the
    # pointer kernels handle shorter rows instead of shrinking it below 8.
    src = inp if inp.ndim == 2 and inp.is_contiguous() and N >= 8 and src_ok else None
    if _TLE_MIN_AVAILABLE and src is not None and key not in _TLE_MIN_FAILED:
        try:
            out = _tle_min_row(src, M, N)
            logger.debug("GEMS_KUNLUNXIN ALL_DIM tle min fast path M=%d N=%d", M, N)
            return out.reshape(out_shape)
        except Exception as exc:  # noqa: BLE001 — any gap re-uses the old path
            # A failed compile is paid again on *every* call: (64, 257) bool
            # measured 7.8 s / 3.5 s / 3.5 s across three calls on this tree
            # against 4.4 s then 0.00 s on the base tree (compiled once, cached).
            # The failure is a deterministic property of (M, N, dtype) -- remember
            # it and skip the retry.
            _TLE_MIN_FAILED.add(key)
            logger.debug(
                "GEMS_KUNLUNXIN ALL_DIM tle min fast path unavailable (%s); "
                "falling back to the pointer kernels",
                exc,
            )
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)
    two_step = M > BLOCK_M_DEFAULT
    if inp.dtype == torch.bool:
        if N % 4 != 0:
            npad = (N + 3) // 4 * 4
            buf = torch.ones((M, npad), dtype=torch.bool, device=inp.device)
            buf[:, :N] = inp.reshape(M, N)
            inp, N = buf, npad
        inw = inp.reshape(-1).view(torch.int32).reshape(M, N // 4)
        if two_step:
            mid = torch.empty(M, dtype=torch.int32, device=inp.device)
            with torch_device_fn.device(inp.device):
                all_bool_dim_kernel_f[grid](inw, mid, M, N // 4, buffer_size_limit=2048)
            return (mid == 0x01010101).reshape(out_shape)
        out = torch.empty(M, dtype=torch.bool, device=inp.device)
        with torch_device_fn.device(inp.device):
            all_bool_dim_kernel[grid](inw, out, M, N // 4, buffer_size_limit=2048)
    else:
        acc = _acc_dtype(inp.dtype)
        if two_step:
            mid_dt = torch.float16 if acc == tl.float16 else torch.float32
            mid = torch.empty(M, dtype=mid_dt, device=inp.device)
            with torch_device_fn.device(inp.device):
                all_dim_kernel_f[grid](inp, mid, M, N, ACC=acc, buffer_size_limit=2048)
            return (mid != 0).reshape(out_shape)
        out = torch.empty(M, dtype=torch.bool, device=inp.device)
        with torch_device_fn.device(inp.device):
            all_dim_kernel[grid](inp, out, M, N, ACC=acc, buffer_size_limit=2048)
    return out.reshape(out_shape)


def all_dim(inp, dim=None, keepdim=False):
    logger.debug("GEMS_KUNLUNXIN ALL_DIM")
    return all_dims(inp, dim, keepdim)


def all_dims(inp, dim=None, keepdim=False):
    logger.debug("GEMS_KUNLUNXIN ALL_DIMS")
    if dim is None:
        out = all(inp)
        return out.reshape([1] * inp.ndim) if keepdim else out
    dims = [] if dim == [] or dim == () else normalize_dims(inp, dim)
    if inp.ndim == 0:
        return all(inp)
    shape = [1 if d in dims else size for d, size in enumerate(inp.shape)]
    if not keepdim:
        shape = [size for d, size in enumerate(shape) if d not in dims]
    dtype = torch.uint8 if inp.dtype == torch.uint8 else torch.bool
    if not inp.numel():
        return fill_scalar_(torch.empty(shape, dtype=dtype, device=inp.device), 1)

    N = 1
    for d in dims:
        N *= inp.shape[d]
    M = inp.numel() // N
    if M == 1:
        return all(inp).reshape(shape)

    # A logical flatten must not opt a higher-rank input into the 2-D
    # descriptor launch. The pointer kernels already index M x N linearly.
    source = dim_compress(inp, dims)
    if dtype == torch.uint8 or (
        source.dtype == torch.bool and (N < 8 or source.storage_offset() % 4)
    ):
        source = contiguous_cast(source, torch.float32)
    out = _per_row_all(source, M, N, shape)
    return contiguous_cast(out, dtype) if dtype == torch.uint8 else out
