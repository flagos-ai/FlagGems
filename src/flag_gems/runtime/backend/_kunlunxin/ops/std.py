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

logger = logging.getLogger(__name__)

# The tle pipeline pass (see sum.py) rotates a loop's GM->LM fill into a
# prefetch; it is only enabled when this variable is set at pass-construction
# time (the first compile), and only changes loops carrying tt.num_stages >= 2.
os.environ.setdefault("TRITONXPU_TLE_PIPELINE", "1")

try:
    import triton.experimental.tle.language as tle
    from triton.tools.tensor_descriptor import TensorDescriptor

    _TLE_GPU_OK = True
except ImportError:  # triton without the XPU tile-language extension
    tle = None
    TensorDescriptor = None
    _TLE_GPU_OK = False

_TLE_DTYPE = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}

# Latched when a tle launch fails on the installed toolchain; the pointer
# paths then take every call. Kept separate per path so one rare shape failing
# to lower does not give up an unrelated fast path for the rest of the process.
_TLE_ROW_BROKEN = False
_TLE_FLAT_BROKEN = False
_TLE_MID_BROKEN = False

# A [BLOCK_M, BLOCK_N] f32 accumulator pair is what the pointer row kernel can
# hold; sum.py measures the same lane budget for its single accumulator.
_TILE_LANES_PAIR = 32768
# One TLE stage buffer (doubled by the pipeline pass) that fits the LM budget.
_TLE_STAGE_BYTES = 256 * 1024
# Largest two-moment tile that fits the same per-core local-memory budget.
_TLE_MID_TILE = 8192
_TLE_CORE_NUM = 64


def _npo2(x):
    return 1 << (x - 1).bit_length() if x > 1 else 1


# ---------------------------------------------------------------------------
# Flat (dim=None) reduction.
#
# Fast path: reshape to a [rows, cols] view and let the tle row kernel reduce
# both moments into one partial per row, then a single merges the partials.
# This is sum.py's flat pipeline with a second accumulator; unlike the pointer
# partial kernel it moves whole tiles through the cluster DMA (measured 15-17us
# for 1M elements against 31-35us for two pointer launches).
# ---------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=["N"],
    do_not_specialize_on_alignment=["a_desc", "s_desc", "q_desc", "g_desc"],
)
def _tle_std_flat_moments_kernel(
    a_desc,
    s_desc,
    q_desc,
    g_desc,
    N,
    XBLOCK: tl.constexpr,
    YBLOCK: tl.constexpr,
    IN_DTYPE: tl.constexpr,
):
    pid = tl.program_id(0)
    row_off = pid * XBLOCK
    a_lmem = tle.gpu.alloc(
        [XBLOCK, YBLOCK], dtype=IN_DTYPE, layout=None, scope=tle.gpu.lmem
    )
    s_lmem = tle.gpu.alloc([XBLOCK], dtype=tl.float32, layout=None, scope=tle.gpu.lmem)
    q_lmem = tle.gpu.alloc([XBLOCK], dtype=tl.float32, layout=None, scope=tle.gpu.lmem)
    row_ids = tl.broadcast_to(tl.arange(0, XBLOCK)[:, None], (XBLOCK, YBLOCK))
    col_ids = tl.broadcast_to(tl.arange(0, YBLOCK)[None, :], (XBLOCK, YBLOCK))
    a_ptrs = tle.gpu.local_ptr(a_lmem, (row_ids, col_ids))
    s_ptrs = tle.gpu.local_ptr(s_lmem, (tl.arange(0, XBLOCK),))
    q_ptrs = tle.gpu.local_ptr(q_lmem, (tl.arange(0, XBLOCK),))
    acc_s = tl.zeros([XBLOCK], dtype=tl.float32)
    acc_q = tl.zeros([XBLOCK], dtype=tl.float32)
    origin_buf = tle.gpu.alloc(
        [XBLOCK, 1], dtype=IN_DTYPE, layout=None, scope=tle.gpu.lmem
    )
    # A zero-row-stride descriptor broadcasts the tensor's first element to
    # every row, giving all partials one common origin for a stable merge.
    tle.gpu.copy(g_desc, origin_buf, [XBLOCK, 1], [0, 0])
    origin = tle.gpu.local_ptr(
        origin_buf, (tl.arange(0, XBLOCK)[:, None], tl.full((XBLOCK, 1), 0, tl.int32))
    )
    anchor = tl.load(origin).to(tl.float32)
    for coff in tl.range(0, N, YBLOCK):
        tle.gpu.copy(a_desc, a_lmem, [XBLOCK, YBLOCK], [row_off, coff])
        v = tl.load(a_ptrs).to(tl.float32)
        v = v - anchor
        acc_s += tl.sum(v, axis=1)
        acc_q += tl.sum(v * v, axis=1)
    # Store row mean offsets from the common origin and centered sums of squares.
    mean = acc_s / N
    tl.store(s_ptrs, mean)
    tl.store(q_ptrs, acc_q - mean * acc_s)
    tle.gpu.copy(s_lmem, s_desc, [XBLOCK], [row_off])
    tle.gpu.copy(q_lmem, q_desc, [XBLOCK], [row_off])


@libentry()
@triton.jit(do_not_specialize=["N", "NB", "correction"])
def _tle_std_flat_merge_kernel(S, Q, Out, N, NB, correction, BLOCK: tl.constexpr):
    off = tl.arange(0, BLOCK)
    mask = off < NB
    s = tl.load(S + off, mask=mask, other=0.0)
    q = tl.load(Q + off, mask=mask, other=0.0)
    avg = tl.sum(s, axis=0) / NB
    centered = tl.where(mask, s - avg, 0.0)
    var = tl.sum(q + (N // NB) * centered * centered, axis=0) / tl.maximum(
        N - correction, 1e-12
    )
    tl.store(Out, tl.sqrt(tl.maximum(var, 0.0)).to(Out.dtype.element_ty))


def _flat_tle_plan(n, itemsize):
    """(rows, cols, XBLOCK, YBLOCK) for the tle flat reduce, or None.

    cols=1024 with ~1024 rows gives four to eight programs, the sweet spot on
    this backend (measured over rows/cols/xb sweeps on 1M f32/f16/bf16). The
    element tile fills the 4 KB/core LM budget: 256x256 for f32 and 128x1024
    for the 16-bit types, whose descriptors move half the bytes per element.
    """
    if not _TLE_GPU_OK or _TLE_FLAT_BROKEN:
        return None
    if n % 1024 != 0:
        return None
    rows = n // 1024
    if rows < 512 or rows > 8192:
        return None
    xb = 256 if itemsize == 4 else 128
    if rows % xb != 0:
        return None
    tile_elems = _TLE_STAGE_BYTES // itemsize
    yb = min(1024, tile_elems // xb)
    if yb < 64 or 1024 % yb != 0:
        return None
    return rows, 1024, xb, yb


def _std_flat_tle(flat, x, N, correction):
    global _TLE_FLAT_BROKEN
    plan = _flat_tle_plan(N, x.element_size())
    if plan is None or x.dtype not in _TLE_DTYPE:
        return False
    rows, cols, xb, yb = plan
    part_s = torch.empty((rows,), dtype=torch.float32, device=x.device)
    part_q = torch.empty((rows,), dtype=torch.float32, device=x.device)
    try:
        with torch_device_fn.device(x.device):
            _tle_std_flat_moments_kernel[(rows // xb,)](
                TensorDescriptor.from_tensor(x.view(rows, cols), block_shape=[xb, yb]),
                TensorDescriptor.from_tensor(part_s, block_shape=[xb]),
                TensorDescriptor.from_tensor(part_q, block_shape=[xb]),
                TensorDescriptor(
                    base=x, shape=[rows, 1], strides=(0, 1), block_shape=[xb, 1]
                ),
                cols,
                xb,
                yb,
                _TLE_DTYPE[x.dtype],
                isCloseCoreTiling=False,
            )
            _tle_std_flat_merge_kernel[(1,)](
                part_s, part_q, flat, N, rows, correction, _npo2(rows)
            )
    except Exception as exc:  # noqa: BLE001
        _TLE_FLAT_BROKEN = True
        logger.debug("GEMS_KUNLUNXIN STD tle flat unavailable (%s); pointer path", exc)
        return False
    return True


# Pointer fallback: BLOCK-wide partial moments then one merge program. Both
# moments of a block live in one f32 scratch, sum in [0, NB) and sum of squares
# in [NB, 2 * NB), so a call allocates once.


@libentry()
@triton.jit
def _std_flat_partial_kernel(
    X, Tmp, N, NB, BLOCK: tl.constexpr, NEED_MASK: tl.constexpr
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    if NEED_MASK:
        x = tl.load(X + off, mask=off < N, other=0.0).to(tl.float32)
    else:
        x = tl.load(X + off).to(tl.float32)
    x = x - tl.load(X).to(tl.float32)
    if NEED_MASK:
        x = tl.where(off < N, x, 0.0)
    tl.store(Tmp + pid, tl.sum(x, axis=0))
    tl.store(Tmp + NB + pid, tl.sum(x * x, axis=0))


@libentry()
@triton.jit
def _std_flat_stage_kernel(Tmp, Dst, NB, DST_NB, BLOCK: tl.constexpr):
    """Fold up to BLOCK partial pairs of the scratch into one pair.

    Every load is a single-shot masked tile (<= 8192 lanes): a runtime loop
    over the scratch miscompiles on this backend (measured: the accumulator
    came back zero), so staging is done by repeated launches instead.
    """
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < NB
    s = tl.load(Tmp + off, mask=mask, other=0.0)
    q = tl.load(Tmp + NB + off, mask=mask, other=0.0)
    tl.store(Dst + pid, tl.sum(s, axis=0))
    tl.store(Dst + DST_NB + pid, tl.sum(q, axis=0))


@libentry()
@triton.jit(do_not_specialize=["correction"])
def _std_flat_merge_kernel(Tmp, Out, N, NB, correction, BLOCK: tl.constexpr):
    off = tl.arange(0, BLOCK)
    mask = off < NB
    s = tl.load(Tmp + off, mask=mask, other=0.0)
    q = tl.load(Tmp + NB + off, mask=mask, other=0.0)
    total_s = tl.sum(s, axis=0)
    total_q = tl.sum(q, axis=0)
    var = (total_q - (total_s / N) * total_s) / tl.maximum(N - correction, 1e-12)
    std_dev = tl.sqrt(tl.maximum(var, 0.0))
    tl.store(Out, std_dev.to(Out.dtype.element_ty))


def _std_flat(x, out, N, correction):
    # FP32 flat descriptor reductions can corrupt partials on the XRE
    # CI toolchain. Use the centered pointer reduction for this dtype.
    if x.dtype != torch.float32 and _std_flat_tle(out, x, N, correction):
        return
    BLOCK = 8192
    stage = 8192
    nb = triton.cdiv(N, BLOCK)
    tmp = torch.empty_strided((2 * nb,), (1,), dtype=torch.float32, device=x.device)
    with torch_device_fn.device(x.device):
        _std_flat_partial_kernel[(nb,)](x, tmp, N, nb, BLOCK, N % BLOCK != 0)
        while nb > stage:
            nxt_nb = triton.cdiv(nb, stage)
            nxt = torch.empty_strided(
                (2 * nxt_nb,), (1,), dtype=torch.float32, device=x.device
            )
            _std_flat_stage_kernel[(nxt_nb,)](tmp, nxt, nb, nxt_nb, stage)
            tmp = nxt
            nb = nxt_nb
        _std_flat_merge_kernel[(1,)](tmp, out, N, nb, correction, _npo2(nb))


# ---------------------------------------------------------------------------
# dim reduce, pointer path: one program owns BLOCK_M rows and keeps a
# [BLOCK_M, BLOCK_N] accumulator for each moment (sum.py's row kernel shape).
# Used for small reductions and whenever the tle path is unavailable.
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(do_not_specialize=["correction"])
def _std_short_row(X, Out, correction, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    v = tl.load(X + row * WIDTH + tl.arange(0, WIDTH)).to(tl.float32)
    centered = v - tl.sum(v, axis=0) / WIDTH
    var = tl.sum(centered * centered, axis=0) / (WIDTH - correction)
    tl.store(Out + row, tl.sqrt(var).to(Out.dtype.element_ty))


@libentry()
@triton.jit(do_not_specialize=["correction"])
def _std_row_kernel(
    X,
    Out,
    M,
    N,
    correction,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rows_c = tl.minimum(rows, M - 1)
    acc_s = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    acc_q = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        if NEED_MASK:
            # A masked load inside this (runtime-bound) loop returns stale
            # values instead of `other` on this backend; clamp the address and
            # fold the bounds test into a 0/1 weight on the value instead.
            w = (cols < N).to(tl.float32)
            cols = tl.minimum(cols, N - 1)
            x = tl.load(X + rows_c[:, None] * N + cols[None, :]).to(
                tl.float32
            ) - tl.load(
                X + tl.broadcast_to(rows_c[:, None] * N, (BLOCK_M, BLOCK_N))
            ).to(
                tl.float32
            )
            acc_s += x * w[None, :]
            acc_q += x * x * w[None, :]
        else:
            x = tl.load(X + rows_c[:, None] * N + cols[None, :]).to(
                tl.float32
            ) - tl.load(
                X + tl.broadcast_to(rows_c[:, None] * N, (BLOCK_M, BLOCK_N))
            ).to(
                tl.float32
            )
            acc_s += x
            acc_q += x * x
    total_s = tl.sum(acc_s, axis=1)
    total_q = tl.sum(acc_q, axis=1)
    var = (total_q - (total_s / N) * total_s) / tl.maximum(N - correction, 1e-12)
    std_dev = tl.sqrt(tl.maximum(var, 0.0))
    if NEED_MASK:
        tl.store(Out + rows, std_dev.to(Out.dtype.element_ty), rows < M)
    else:
        tl.store(Out + rows, std_dev.to(Out.dtype.element_ty))


def _std_row_pointer(x, out, M, N, correction):
    if N <= 1024 and N & (N - 1) == 0 and M >= 32:
        with torch_device_fn.device(x.device):
            _std_short_row[(M,)](x, out, correction, N)
        return
    block_n = min(_npo2(N), 2048)
    block_m = max(1, min(_npo2(M), _TILE_LANES_PAIR // block_n))
    need_mask = (M % block_m != 0) or (N % block_n != 0)
    grid = (triton.cdiv(M, block_m),)
    with torch_device_fn.device(x.device):
        _std_row_kernel[grid](
            x,
            out,
            M,
            N,
            correction,
            block_m,
            block_n,
            need_mask,
        )


# ---------------------------------------------------------------------------
# dim reduce, tle.gpu path: descriptor GM->LM tiles with the pipeline pass
# (vector_norm.py's row-reduce pattern). The two moments are reduced by one
# fused tuple reduction per tile so the two accumulators stay 1-D and the tile
# keeps its full width.
# ---------------------------------------------------------------------------


@triton.jit
def _add_pairs(s1, q1, s2, q2):
    return s1 + s2, q1 + q2


@triton.jit(
    do_not_specialize=["N", "correction"],
    do_not_specialize_on_alignment=["a_desc", "c_desc"],
)
def _tle_std_row_kernel(
    a_desc,
    c_desc,
    N,
    correction,
    XBLOCK: tl.constexpr,
    YBLOCK: tl.constexpr,
    NS: tl.constexpr,
    IN_DTYPE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    SHARED_OUT: tl.constexpr,
):
    pid = tl.program_id(0)
    row_off = pid * XBLOCK
    a_lmem = tle.gpu.alloc(
        [XBLOCK, YBLOCK], dtype=IN_DTYPE, layout=None, scope=tle.gpu.lmem
    )
    # For wide rows, gather the short per-core results into one contiguous
    # cluster write instead of issuing many narrow stores to the same line.
    if SHARED_OUT:
        c_buf = tle.gpu.alloc(
            [XBLOCK], dtype=OUT_DTYPE, layout=None, scope=tle.gpu.smem
        )
    else:
        c_buf = tle.gpu.alloc(
            [XBLOCK], dtype=OUT_DTYPE, layout=None, scope=tle.gpu.lmem
        )
    row_ids = tl.broadcast_to(tl.arange(0, XBLOCK)[:, None], (XBLOCK, YBLOCK))
    col_ids = tl.broadcast_to(tl.arange(0, YBLOCK)[None, :], (XBLOCK, YBLOCK))
    a_ptrs = tle.gpu.local_ptr(a_lmem, (row_ids, col_ids))
    c_ptrs = tle.gpu.local_ptr(c_buf, (tl.arange(0, XBLOCK),))
    acc_s = tl.zeros([XBLOCK], dtype=tl.float32)
    acc_q = tl.zeros([XBLOCK], dtype=tl.float32)
    origin_buf = tle.gpu.alloc(
        [XBLOCK, 1], dtype=IN_DTYPE, layout=None, scope=tle.gpu.lmem
    )
    tle.gpu.copy(a_desc, origin_buf, [XBLOCK, 1], [row_off, 0])
    origin = tle.gpu.local_ptr(
        origin_buf, (tl.arange(0, XBLOCK)[:, None], tl.full((XBLOCK, 1), 0, tl.int32))
    )
    anchor = tl.load(origin).to(tl.float32)
    for coff in tl.range(0, N, YBLOCK, num_stages=NS):
        tle.gpu.copy(a_desc, a_lmem, [XBLOCK, YBLOCK], [row_off, coff])
        v = tl.load(a_ptrs).to(tl.float32)
        v = v - anchor
        s, q = tl.reduce((v, v * v), 1, _add_pairs)
        acc_s += s
        acc_q += q
    var = (acc_q - (acc_s / N) * acc_s) / tl.maximum(N - correction, 1e-12)
    tl.store(c_ptrs, tl.sqrt(tl.maximum(var, 0.0)).to(OUT_DTYPE))
    tle.gpu.copy(c_buf, c_desc, [XBLOCK], [row_off])


def _tle_row_plan(m, n, itemsize):
    """Choose row and column tiles, pipeline stages and the output buffer.

    Only use full tiles. A descriptor tile that overhangs a row or the
    final row block can fault on this backend.
    """
    if not _TLE_GPU_OK or _TLE_ROW_BROKEN:
        return None
    if m * n < 65536:
        return None
    # Keep both pipeline buffers within the per-core LM budget (2 KiB
    # each). Halving the row count preserves the column reduction order.
    if m >= 2048 and m % 128 == 0 and n >= 2048 and itemsize in (2, 4):
        width = _TLE_STAGE_BYTES // (2 * 128 * itemsize)
        if n % width == 0:
            return (128, width, 2, True)
    if m >= 1024:
        xb = 256
    else:
        xb = max(64, 1 << (int(max(m // 8, 16)).bit_length() - 1))
    cap = min(_TLE_STAGE_BYTES // (xb * itemsize), n)
    yb = n & -n  # largest power-of-two divisor of N
    yb = min(yb, cap)
    if yb < 64:
        return None
    if m % xb != 0:
        # The tle row kernel faults when the row block overhangs the tile.
        return None
    if triton.cdiv(m, xb) < 2:
        return None
    return (xb, yb, 2, False)


def _std_row_tle(flat, x, M, N, correction, plan):
    """Row std of the contiguous [M, N] `x` into the padded (>= M,) `flat`."""
    global _TLE_ROW_BROKEN
    xb, yb, ns, shared_out = plan
    xv = x if x.dim() == 2 else x.view(M, N)
    try:
        with torch_device_fn.device(x.device):
            _tle_std_row_kernel[(triton.cdiv(M, xb),)](
                TensorDescriptor.from_tensor(xv, block_shape=[xb, yb]),
                TensorDescriptor.from_tensor(flat, block_shape=[xb]),
                N,
                correction,
                xb,
                yb,
                ns,
                _TLE_DTYPE[x.dtype],
                _TLE_DTYPE[flat.dtype],
                shared_out,
                isCloseCoreTiling=False,
            )
    except Exception as exc:  # noqa: BLE001
        _TLE_ROW_BROKEN = True
        logger.debug("GEMS_KUNLUNXIN STD tle unavailable (%s); pointer path", exc)
        return False
    return True


# ---------------------------------------------------------------------------
# middle-axis reduce, tle.gpu two-stage fold: no dim_compress transpose.
#
# For a contiguous [B, N, K] input reduced over the middle axis, stage one
# tiles the contiguous K columns as [NBLOCK, KBLOCK] and folds the N rows into
# NBLOCK partial planes, storing each group's mean and centered sum of
# squares in FP32. Stage two combines within- and between-group variance.
# ---------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=["N", "K", "kblocks"],
    do_not_specialize_on_alignment=["a_desc", "s_desc", "q_desc"],
)
def _tle_std_mid_stage1_kernel(
    a_desc,
    s_desc,
    q_desc,
    N,
    K,
    kblocks,
    NBLOCK: tl.constexpr,
    KBLOCK: tl.constexpr,
    IN_DTYPE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    pid = tl.program_id(0)
    kb = pid % kblocks
    b = pid // kblocks
    k_off = tl.minimum(kb * KBLOCK, K - KBLOCK)
    a_lmem = tle.gpu.alloc(
        [NBLOCK, KBLOCK], dtype=IN_DTYPE, layout=None, scope=tle.gpu.lmem
    )
    c_lmem = tle.gpu.alloc(
        [NBLOCK, KBLOCK], dtype=tl.float32, layout=None, scope=tle.gpu.lmem
    )
    n_ids = tl.broadcast_to(tl.arange(0, NBLOCK)[:, None], (NBLOCK, KBLOCK))
    k_ids = tl.broadcast_to(tl.arange(0, KBLOCK)[None, :], (NBLOCK, KBLOCK))
    a_ptrs = tle.gpu.local_ptr(a_lmem, (n_ids, k_ids))
    c_ptrs = tle.gpu.local_ptr(c_lmem, (n_ids, k_ids))
    acc_s = tl.zeros([NBLOCK, KBLOCK], tl.float32)
    acc_q = tl.zeros([NBLOCK, KBLOCK], tl.float32)
    # Each lane owns one strided group. Center it on its first sample.
    origin = tle.gpu.alloc(
        [NBLOCK, KBLOCK], dtype=IN_DTYPE, layout=None, scope=tle.gpu.lmem
    )
    tle.gpu.copy(a_desc, origin, [NBLOCK, KBLOCK], [b * N, k_off])
    anchor = tl.load(tle.gpu.local_ptr(origin, (n_ids, k_ids))).to(tl.float32)
    for noff in tl.range(0, N, NBLOCK, num_stages=NUM_STAGES):
        tle.gpu.copy(a_desc, a_lmem, [NBLOCK, KBLOCK], [b * N + noff, k_off])
        v = tl.load(a_ptrs).to(tl.float32) - anchor
        acc_s += v
        acc_q += v * v
    mean = acc_s / (N // NBLOCK)
    acc_q = acc_q - mean * acc_s
    acc_s = mean + anchor
    tl.store(c_ptrs, acc_s)
    tle.gpu.copy(c_lmem, s_desc, [NBLOCK, KBLOCK], [0, b * K + k_off])
    tl.store(c_ptrs, acc_q)
    tle.gpu.copy(c_lmem, q_desc, [NBLOCK, KBLOCK], [0, b * K + k_off])


@triton.jit(
    do_not_specialize=["Nred", "K", "Count", "correction"],
    do_not_specialize_on_alignment=["s_desc", "q_desc", "c_desc"],
)
def _tle_std_mid_stage2_kernel(
    s_desc,
    q_desc,
    c_desc,
    Nred,
    K,
    Count,
    correction,
    KBLOCK: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    NBUF: tl.constexpr,
):
    kb = tl.program_id(0)
    k_off = tl.minimum(kb * KBLOCK, K - KBLOCK)
    n_ids = tl.broadcast_to(tl.arange(0, 1)[:, None], (1, KBLOCK))
    k_ids = tl.broadcast_to(tl.arange(0, KBLOCK)[None, :], (1, KBLOCK))
    c_lmem = tle.gpu.alloc(
        [1, KBLOCK], dtype=OUT_DTYPE, layout=None, scope=tle.gpu.lmem
    )
    c_ptrs = tle.gpu.local_ptr(c_lmem, (n_ids, k_ids))
    acc_s = tl.zeros([1, KBLOCK], tl.float32)
    acc_q = tl.zeros([1, KBLOCK], tl.float32)
    # Combine equal-sized groups using within- and between-group variance.
    origin = tle.gpu.alloc(
        [1, KBLOCK], dtype=tl.float32, layout=None, scope=tle.gpu.lmem
    )
    tle.gpu.copy(s_desc, origin, [1, KBLOCK], [0, k_off])
    anchor = tl.load(tle.gpu.local_ptr(origin, (n_ids, k_ids)))
    group_size = Count // Nred
    if NBUF == 1:
        s0 = tle.gpu.alloc(
            [1, KBLOCK], dtype=tl.float32, layout=None, scope=tle.gpu.lmem
        )
        q0 = tle.gpu.alloc(
            [1, KBLOCK], dtype=tl.float32, layout=None, scope=tle.gpu.lmem
        )
        p_s0 = tle.gpu.local_ptr(s0, (n_ids, k_ids))
        p_q0 = tle.gpu.local_ptr(q0, (n_ids, k_ids))
        for noff in tl.range(0, Nred, 1):
            tle.gpu.copy(s_desc, s0, [1, KBLOCK], [noff, k_off])
            d0 = tl.load(p_s0) - anchor
            acc_s += d0
            acc_q += group_size * (d0 * d0)
            tle.gpu.copy(q_desc, q0, [1, KBLOCK], [noff, k_off])
            acc_q += tl.load(p_q0)
    elif NBUF == 2:
        s0 = tle.gpu.alloc(
            [1, KBLOCK], dtype=tl.float32, layout=None, scope=tle.gpu.lmem
        )
        q0 = tle.gpu.alloc(
            [1, KBLOCK], dtype=tl.float32, layout=None, scope=tle.gpu.lmem
        )
        s1 = tle.gpu.alloc(
            [1, KBLOCK], dtype=tl.float32, layout=None, scope=tle.gpu.lmem
        )
        q1 = tle.gpu.alloc(
            [1, KBLOCK], dtype=tl.float32, layout=None, scope=tle.gpu.lmem
        )
        p_s0 = tle.gpu.local_ptr(s0, (n_ids, k_ids))
        p_q0 = tle.gpu.local_ptr(q0, (n_ids, k_ids))
        p_s1 = tle.gpu.local_ptr(s1, (n_ids, k_ids))
        p_q1 = tle.gpu.local_ptr(q1, (n_ids, k_ids))
        for base in tl.range(0, Nred, 2):
            tle.gpu.copy(s_desc, s0, [1, KBLOCK], [base, k_off], sync=False)
            tle.gpu.copy(q_desc, q0, [1, KBLOCK], [base, k_off], sync=False)
            tle.gpu.copy(s_desc, s1, [1, KBLOCK], [base + 1, k_off], sync=False)
            tle.gpu.copy(q_desc, q1, [1, KBLOCK], [base + 1, k_off], sync=False)
            tle.gpu.dma_wait()
            d0 = tl.load(p_s0) - anchor
            d1 = tl.load(p_s1) - anchor
            acc_s += d0 + d1
            acc_q += group_size * (d0 * d0 + d1 * d1)
            acc_q += tl.load(p_q0) + tl.load(p_q1)
    else:
        s0 = tle.gpu.alloc(
            [1, KBLOCK], dtype=tl.float32, layout=None, scope=tle.gpu.lmem
        )
        q0 = tle.gpu.alloc(
            [1, KBLOCK], dtype=tl.float32, layout=None, scope=tle.gpu.lmem
        )
        s1 = tle.gpu.alloc(
            [1, KBLOCK], dtype=tl.float32, layout=None, scope=tle.gpu.lmem
        )
        q1 = tle.gpu.alloc(
            [1, KBLOCK], dtype=tl.float32, layout=None, scope=tle.gpu.lmem
        )
        s2 = tle.gpu.alloc(
            [1, KBLOCK], dtype=tl.float32, layout=None, scope=tle.gpu.lmem
        )
        q2 = tle.gpu.alloc(
            [1, KBLOCK], dtype=tl.float32, layout=None, scope=tle.gpu.lmem
        )
        s3 = tle.gpu.alloc(
            [1, KBLOCK], dtype=tl.float32, layout=None, scope=tle.gpu.lmem
        )
        q3 = tle.gpu.alloc(
            [1, KBLOCK], dtype=tl.float32, layout=None, scope=tle.gpu.lmem
        )
        p_s0 = tle.gpu.local_ptr(s0, (n_ids, k_ids))
        p_q0 = tle.gpu.local_ptr(q0, (n_ids, k_ids))
        p_s1 = tle.gpu.local_ptr(s1, (n_ids, k_ids))
        p_q1 = tle.gpu.local_ptr(q1, (n_ids, k_ids))
        p_s2 = tle.gpu.local_ptr(s2, (n_ids, k_ids))
        p_q2 = tle.gpu.local_ptr(q2, (n_ids, k_ids))
        p_s3 = tle.gpu.local_ptr(s3, (n_ids, k_ids))
        p_q3 = tle.gpu.local_ptr(q3, (n_ids, k_ids))
        for base in tl.range(0, Nred, 4):
            tle.gpu.copy(s_desc, s0, [1, KBLOCK], [base, k_off], sync=False)
            tle.gpu.copy(q_desc, q0, [1, KBLOCK], [base, k_off], sync=False)
            tle.gpu.copy(s_desc, s1, [1, KBLOCK], [base + 1, k_off], sync=False)
            tle.gpu.copy(q_desc, q1, [1, KBLOCK], [base + 1, k_off], sync=False)
            tle.gpu.copy(s_desc, s2, [1, KBLOCK], [base + 2, k_off], sync=False)
            tle.gpu.copy(q_desc, q2, [1, KBLOCK], [base + 2, k_off], sync=False)
            tle.gpu.copy(s_desc, s3, [1, KBLOCK], [base + 3, k_off], sync=False)
            tle.gpu.copy(q_desc, q3, [1, KBLOCK], [base + 3, k_off], sync=False)
            tle.gpu.dma_wait()
            d0 = tl.load(p_s0) - anchor
            d1 = tl.load(p_s1) - anchor
            d2 = tl.load(p_s2) - anchor
            d3 = tl.load(p_s3) - anchor
            acc_s += d0 + d1 + d2 + d3
            acc_q += group_size * (d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3)
            acc_q += tl.load(p_q0) + tl.load(p_q1) + tl.load(p_q2) + tl.load(p_q3)
    var = (acc_q - (acc_s / Nred) * acc_s * group_size) / tl.maximum(
        Count - correction, 1e-12
    )
    tl.store(c_ptrs, tl.sqrt(tl.maximum(var, 0.0)).to(OUT_DTYPE))
    tle.gpu.copy(c_lmem, c_desc, [1, KBLOCK], [0, k_off])


def _tle_mid_plan(b, n, k, itemsize):
    """Stage plan for the middle-axis fold, or None.

    The tile is at most _TLE_MID_TILE elements (the two-moment equivalent of
    sum.py's 16384-element fold tile after the two accumulators take their
    share of the register/LM budget). NBLOCK divides both N and the tile and
    is the number of partial planes stage two folds; it was swept at 16 for
    (64, 512, 512) (stage one 54us, stage two 10us) against 32 (stage two 16us).
    """
    if not _TLE_GPU_OK or _TLE_MID_BROKEN:
        return None
    if k < _TLE_CORE_NUM or n < 2 or b < 1:
        return None
    kblock = min(_npo2(k), _TLE_MID_TILE)
    while kblock > k:
        kblock >>= 1
    if kblock < 1:
        return None
    nblock = _TLE_MID_TILE // kblock
    while nblock > 1 and (n % nblock or nblock >= n):
        nblock >>= 1
    if nblock < 2 or n % nblock:
        return None
    nstages = 3
    plane = b * k
    kb2 = min(_npo2(plane), 4096)
    while kb2 > _TLE_CORE_NUM and (kb2 > plane or plane // kb2 < 4):
        kb2 >>= 1
    if kb2 < 1:
        return None
    nbuf = 4 if nblock % 4 == 0 else (2 if nblock % 2 == 0 else 1)
    return (nblock, kblock, nstages, plane, kb2, nbuf)


def _std_mid_tle(flat, x, b, n, k, correction, plan):
    """Middle-axis std of contiguous [B, N, K] `x` into contiguous `flat`."""
    global _TLE_MID_BROKEN
    nblock, kblock, nstages, plane, kb2, nbuf = plan
    part_s = torch.empty((nblock, plane), dtype=torch.float32, device=x.device)
    part_q = torch.empty((nblock, plane), dtype=torch.float32, device=x.device)
    kblocks = triton.cdiv(k, kblock)
    try:
        with torch_device_fn.device(x.device):
            _tle_std_mid_stage1_kernel[(b * kblocks,)](
                TensorDescriptor.from_tensor(
                    x.view(b * n, k), block_shape=[nblock, kblock]
                ),
                TensorDescriptor.from_tensor(part_s, block_shape=[nblock, kblock]),
                TensorDescriptor.from_tensor(part_q, block_shape=[nblock, kblock]),
                n,
                k,
                kblocks,
                nblock,
                kblock,
                _TLE_DTYPE[x.dtype],
                nstages,
                isCloseCoreTiling=False,
            )
            _tle_std_mid_stage2_kernel[(triton.cdiv(plane, kb2),)](
                TensorDescriptor.from_tensor(part_s, block_shape=[1, kb2]),
                TensorDescriptor.from_tensor(part_q, block_shape=[1, kb2]),
                TensorDescriptor.from_tensor(flat.view(1, plane), block_shape=[1, kb2]),
                nblock,
                plane,
                n,
                correction,
                kb2,
                _TLE_DTYPE[flat.dtype],
                nbuf,
                isCloseCoreTiling=False,
            )
    except Exception as exc:  # noqa: BLE001
        _TLE_MID_BROKEN = True
        logger.debug("GEMS_KUNLUNXIN STD tle mid unavailable (%s); row path", exc)
        return False
    return True


def std(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS_KUNLUNXIN STD")
    effective_correction = 1.0 if correction is None else float(correction)
    original_shape = x.shape
    input_ndim = x.ndim

    if dim is None:
        N = x.numel()
        if N == 0 or N - effective_correction <= 0:
            return torch.full([], float("nan"), device=x.device, dtype=x.dtype)
        if N == 1 and effective_correction == 0.0:
            out = torch.zeros([], device=x.device, dtype=x.dtype)
            return out.view([1] * input_ndim) if keepdim else out

        out = torch.empty([], device=x.device, dtype=x.dtype)
        _std_flat(x.contiguous(), out, N, effective_correction)
        return out.view([1] * input_ndim) if keepdim else out

    if isinstance(dim, int):
        dim_list = [dim]
    else:
        dim_list = list(dim)
    dim_list_normalized = [d % input_ndim for d in dim_list]

    # Land the reduced dims on the trailing axis so every case is a contiguous
    # (M, N) inner reduction. A contiguous input reduced over its trailing dims
    # already has that layout, so skip the permute/contiguous round trip.
    trailing = list(range(input_ndim - len(dim_list_normalized), input_ndim))
    if x.is_contiguous() and sorted(dim_list_normalized) == trailing:
        x_view = x
    else:
        x_view = None

    N = 1
    for d in dim_list_normalized:
        N *= original_shape[d]
    M = x.numel() // N

    output_shape_kept = list(original_shape)
    for d in dim_list_normalized:
        output_shape_kept[d] = 1

    if M * N > 0 and (N - effective_correction <= 0):
        final_shape = [
            s for i, s in enumerate(original_shape) if i not in dim_list_normalized
        ]
        return torch.full(
            final_shape if not keepdim else output_shape_kept,
            float("nan"),
            device=x.device,
            dtype=x.dtype,
        )
    if N == 1 and effective_correction == 0.0:
        final_shape = [
            s for i, s in enumerate(original_shape) if i not in dim_list_normalized
        ]
        return torch.zeros(
            final_shape if not keepdim else output_shape_kept,
            device=x.device,
            dtype=x.dtype,
        )

    if M * N == 0:
        out = torch.empty(output_shape_kept, device=x.device, dtype=x.dtype)
        return out.squeeze(dim=tuple(dim_list_normalized)) if not keepdim else out

    # A single non-trailing axis on a contiguous input is reduced in place by
    # the two-stage fold instead of materializing the dim_compress transpose.
    if (
        len(dim_list_normalized) == 1
        and input_ndim > 1
        and x.is_contiguous()
        and dim_list_normalized[0] != input_ndim - 1
        and x.dtype in _TLE_DTYPE
    ):
        d = dim_list_normalized[0]
        b = 1
        for size in original_shape[:d]:
            b *= size
        k = x.numel() // (b * N)
        mid_plan = _tle_mid_plan(b, N, k, x.element_size())
        if mid_plan is not None:
            flat_mid = torch.empty((M,), dtype=x.dtype, device=x.device)
            if _std_mid_tle(flat_mid, x, b, N, k, effective_correction, mid_plan):
                out = flat_mid.view(output_shape_kept)
                return (
                    out.squeeze(dim=tuple(dim_list_normalized)) if not keepdim else out
                )

    if x_view is None:
        x_view = dim_compress(x, dim_list_normalized)

    plan = _tle_row_plan(M, N, x_view.element_size())
    if plan is not None:
        xb = plan[0]
        mp = triton.cdiv(M, xb) * xb
    else:
        mp = M
    flat = torch.empty_strided((mp,), (1,), dtype=x.dtype, device=x.device)
    if plan is None or not _std_row_tle(flat, x_view, M, N, effective_correction, plan):
        _std_row_pointer(x_view, flat[:M], M, N, effective_correction)
    out = flat[:M].view(output_shape_kept)
    return out.squeeze(dim=tuple(dim_list_normalized)) if not keepdim else out
