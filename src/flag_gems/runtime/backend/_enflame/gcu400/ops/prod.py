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

"""GCU400-specific prod family implementation.

Structurally aligned with sum.py's persistent fixed grid + tile byte budget in the same directory, with three key
changes for multiplicative reduction:

1. Multiplication has no atomic primitive (atomic_add cannot merge partial products), so cross-program
   merging uses a "last-block finish" single-launch mode: each program writes a partial then
   increments an acq_rel counter, and the last program merges all partials within the same launch
   (following the barrier precedent in masked_scatter_backward).
2. A multiplicative reduction tree costs far more than elementwise vector multiply (~an order of magnitude), so main
paths
   use 2D elementwise accumulators: the reduced dimension is expanded into vector multiply acc *= x by chunk, and the
   tree
   runs only once at each program's finish (inner/global), or degenerates into a narrow per-chunk tree
   (non-inner, tree depth = BI along the reduced dimension).
3. The main loop is mask-free (tail block separated by constexpr), so power-of-2 shapes have zero predicate cost.

Measured (L600/48SP, official bench core shapes kernel mode median w1000/r100,
job j20261111113840_b395bdf9, two fresh rounds geomean 1.355/1.309x, before change
0.405x):
- inner (4096,4096): 233->37us(fp16)/233->42us(fp32);
- non-inner (1024,1024,512): 2224->440us(fp16)/2393->965us(fp32);
- global (1048576,): 61->15us (single launch + per-call zeros counter).

Single-dimension reduction is routed by an (M, N, K) expansion: N==1 uses copy; K==1 and M==1 degenerates to global
reduction; K==1 with very few rows splits once more along N; K==1 uses row reduction; K>1 uses (row, tail-block)
task partitioning.
"""

import builtins
import logging
import math
from functools import reduce as _reduce

import torch
import triton
import triton.language as tl

from flag_gems.ops.prod import linear_offset, reduction_plan
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.reduction_helpers import normalize_dims

from ..utils import complex_reduction

logger = logging.getLogger("flag_gems.ops.prod")

_min = builtins.min
_max = builtins.max

# GCU400 has 48 compute units; a fixed grid plus in-kernel striding can keep the SPs fully occupied.
MAX_GRID = 48

# Backward launches are 1-D: GCU400 caps grid.y at 255, so the per-row work is
# linearized into grid.x (capped at the 65535 hardware limit) and strided.
MAX_GRID_X = 65535

# Row-count-one backward fast path: one persistent 48-program pass covers the flat tensor.
BWD_RATIO_GRID = 48
BWD_RATIO_BLOCK = 32768
BWD_RATIO_WARPS_2B = 2
BWD_RATIO_WARPS_4B = 4
BWD_RATIO_MIN_BLOCK = 256
BWD_SINGLE_MAX = 4096

# Global reduction: for small scales, a single program produces the result in one pass (aligned with the measured
# threshold in sum.py).
GLOBAL_TILE_ELEMS = 65536

# Hyperparameters for the two-stage (partial + merge) global reduction, bucketed by element width:
# For 2-byte (fp16/bf16) partials, use [1,W] element-wise accumulation; W=8192 is measured optimal
# (8.9µs@1M fp16); for 4-byte (fp32 and above) partials, use a per-tile 1D tree +
# scalar accumulation, W=16384 is measured optimal (9.8µs@1M fp32; under fp32 the DSM
# RMW of [1,W] is actually more expensive than the tree).
GLOBAL_PART_W_2B = 8192
GLOBAL_PART_GRID_2B = 48
GLOBAL_PART_W_4B = 16384
GLOBAL_PART_GRID_4B = 32

# Element budget for acc2d in row reduction: 128KB under fp32, to control DSM usage (measured optimal setting).
INNER_ACC_ELEMS = 32768
INNER_MAX_BN = 4096

# Wide-row tree path (N > 2048): the mul tree is on the fast path only when width >= 4096
# (BN=2048 measured +40%, and 1024 or below degrades by orders of magnitude), so BN is pinned to 4096;
# BM is bucketed by element width — for 2-byte tiles after fp32 promotion, BM=16 sits exactly within the DSM concurrency
# line
# and is 8% faster than BM=8; 4-byte tiles are already fp32, so BM=8 (128KB) is actually optimal.
INNER_TREE_BN = 4096
INNER_TREE_BM_2B = 16
INNER_TREE_BM_4B = 8
INNER_TREE_MIN_N = 2048

# Non-row-reduction tiles: BI runs along the reduced dimension (tree depth), BK along the memory-contiguous dimension.
NON_INNER_BI = 128
NON_INNER_BK = 512
NON_INNER_ACC_ELEMS = 65536

# When rows are few but rows are very long, split once more along N across 48 programs.
ROW_SPLIT_MAX_ROWS = 8
ROW_SPLIT_MIN_N = 65536
ROW_SPLIT_BN = 4096


@triton.jit
def _reduce_mul(a, b):
    return a * b


@triton.jit
def _complex_prod_mul(ar, ai, br, bi):
    return ar * br - ai * bi, ar * bi + ai * br


@triton.jit
def _complex_prod_offset(index, SHAPE: tl.constexpr, STRIDES: tl.constexpr):
    offset = tl.full(index.shape, 0, tl.int64)
    remaining = index
    for d in tl.static_range(len(SHAPE) - 1, -1, -1):
        coordinate = remaining % SHAPE[d]
        remaining = remaining // SHAPE[d]
        offset += coordinate * STRIDES[d]
    return offset


@libentry()
@triton.jit
def _complex_prod_dim_kernel(
    source,
    target,
    M,
    N,
    ROW_SHAPE: tl.constexpr,
    ROW_STRIDES: tl.constexpr,
    RED_SHAPE: tl.constexpr,
    RED_STRIDES: tl.constexpr,
    INPUT_COMPLEX: tl.constexpr,
    INPUT_CONJ: tl.constexpr,
    INPUT_NEG: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    num_tile = (M + BLOCK_M - 1) // BLOCK_M
    row_base = tl.arange(0, BLOCK_M)
    col_base = tl.arange(0, BLOCK_N)
    for tile_id in tl.range(pid, num_tile, step):
        rows = tile_id * BLOCK_M + row_base
        row_valid = rows < M
        row_off = _complex_prod_offset(rows, ROW_SHAPE, ROW_STRIDES)
        acc_r = tl.full([BLOCK_M], 1.0, tl.float32)
        acc_i = tl.full([BLOCK_M], 0.0, tl.float32)
        for col_start in tl.range(0, N, BLOCK_N):
            cols = col_start + col_base
            col_valid = cols < N
            col_off = _complex_prod_offset(cols, RED_SHAPE, RED_STRIDES)
            offsets = row_off[:, None] + col_off[None, :]
            valid = row_valid[:, None] & col_valid[None, :]
            if INPUT_COMPLEX:
                real = tl.load(source + 2 * offsets, mask=valid, other=0.0)
                imag = tl.load(source + 2 * offsets + 1, mask=valid, other=0.0)
                if INPUT_CONJ:
                    imag = -imag
            else:
                real = tl.load(source + offsets, mask=valid, other=0.0)
                imag = tl.full((BLOCK_M, BLOCK_N), 0.0, tl.float32)
            if INPUT_NEG:
                real = -real
                imag = -imag
            real = tl.where(valid, real.to(tl.float32), 1.0)
            imag = tl.where(valid, imag.to(tl.float32), 0.0)
            tile_r, tile_i = tl.reduce(
                (real, imag), axis=1, combine_fn=_complex_prod_mul
            )
            new_r = acc_r * tile_r - acc_i * tile_i
            new_i = acc_r * tile_i + acc_i * tile_r
            acc_r = new_r
            acc_i = new_i
        tl.store(target + 2 * rows, acc_r, mask=row_valid)
        tl.store(target + 2 * rows + 1, acc_i, mask=row_valid)


@libentry()
@triton.jit(do_not_specialize=["n_elem"])
def prod_copy_kernel(Out, X, n_elem, BLOCK: tl.constexpr):
    """Reduced dimension length is 1: output is the input itself, done with one elementwise copy."""
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    num_tile = (n_elem + BLOCK - 1) // BLOCK
    for tile_id in tl.range(pid, num_tile, step, num_stages=1):
        offset = tile_id * BLOCK + tl.arange(0, BLOCK)
        mask = offset < n_elem
        x = tl.load(X + offset, mask=mask, other=0)
        tl.store(Out + offset, x.to(Out.dtype.element_ty), mask)


@libentry()
@triton.jit(do_not_specialize=["n_elem"])
def prod_global_single_kernel(X, Out, n_elem, BLOCK: tl.constexpr):
    """Small-scale global product: one program reduces in one pass, no partials and no counter."""
    if (
        tl.constexpr(X.dtype.element_ty == tl.float16)
        | tl.constexpr(X.dtype.element_ty == tl.bfloat16)
        | tl.constexpr(X.dtype.element_ty == tl.float64)
    ):
        cdtype = tl.float32
    else:
        cdtype = X.dtype.element_ty

    offset = tl.arange(0, BLOCK)
    x = tl.load(X + offset, mask=offset < n_elem, other=1).to(cdtype)
    tl.store(Out, tl.reduce(x, 0, _reduce_mul).to(Out.dtype.element_ty))


@libentry()
@triton.jit(do_not_specialize=["n_elem"])
def prod_global_partial_kernel(
    X,
    Part,
    n_elem,
    W: tl.constexpr,
):
    """Partial stage of the persistent streaming global product (measured best form for 2-byte types):

    Element-level acc [1, W] multiplies across tiles (reshape after a flat load, no cross-lane
    movement), with a single closing tree; each program writes one fp32 partial and the merge is
    done by a second launch (prod_global_merge_kernel), needing no counters and no per-call zeros.
    """
    if (
        tl.constexpr(X.dtype.element_ty == tl.float16)
        | tl.constexpr(X.dtype.element_ty == tl.bfloat16)
        | tl.constexpr(X.dtype.element_ty == tl.float64)
    ):
        cdtype = tl.float32
    else:
        cdtype = X.dtype.element_ty

    pid = tl.program_id(0)
    step = tl.num_programs(0)
    num_tile = (n_elem + W - 1) // W
    acc = tl.full([1, W], 1, cdtype)
    for tile_id in tl.range(pid, num_tile, step, num_stages=1):
        offset = tile_id * W + tl.arange(0, W)
        x = tl.load(X + offset, mask=offset < n_elem, other=1).to(cdtype)
        acc *= tl.reshape(x, (1, W))
    tl.store(Part + pid, tl.reduce(tl.reduce(acc, 1, _reduce_mul), 0, _reduce_mul))


@libentry()
@triton.jit(do_not_specialize=["n_elem"])
def prod_global_scalar_partial_kernel(
    X,
    Part,
    n_elem,
    W: tl.constexpr,
):
    """Partial stage of the persistent streaming global product (measured best form for 4-byte types):

    Each tile is collapsed to a scalar by a 1-D mul tree and the scalar acc multiplies across
    tiles -- for fp32 input the [1, W] element-level acc DSM RMW costs more than a per-tile tree.
    """
    if (
        tl.constexpr(X.dtype.element_ty == tl.float16)
        | tl.constexpr(X.dtype.element_ty == tl.bfloat16)
        | tl.constexpr(X.dtype.element_ty == tl.float64)
    ):
        cdtype = tl.float32
    else:
        cdtype = X.dtype.element_ty

    pid = tl.program_id(0)
    step = tl.num_programs(0)
    num_tile = (n_elem + W - 1) // W
    acc = tl.full([], 1, cdtype)
    for tile_id in tl.range(pid, num_tile, step, num_stages=1):
        offset = tile_id * W + tl.arange(0, W)
        x = tl.load(X + offset, mask=offset < n_elem, other=1).to(cdtype)
        acc *= tl.reduce(x, 0, _reduce_mul)
    tl.store(Part + pid, acc.to(Part.dtype.element_ty))


@libentry()
@triton.jit(do_not_specialize=["n_part"])
def prod_global_merge_kernel(
    Part,
    Out,
    n_part,
    NP_BLOCK: tl.constexpr,
):
    """Merge stage of the global product: one program multiplies the [n_part] fp32 partials into one value."""
    offs = tl.arange(0, NP_BLOCK)
    part = tl.load(Part + offs, mask=offs < n_part, other=1.0).to(tl.float32)
    tl.store(Out, tl.reduce(part, 0, _reduce_mul).to(Out.dtype.element_ty))


@libentry()
@triton.jit(do_not_specialize=["M", "N"])
def prod_dim_inner_kernel(
    X,
    Out,
    M,
    N,
    BM: tl.constexpr,
    BN: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    """Reduced dimension is innermost: persistent row-batch tile [BM, BN], acc2d elementwise multiply,
    one tree at each row tile's finish; main loop is mask-free (tail block separated by constexpr).
    """
    if (
        tl.constexpr(X.dtype.element_ty == tl.float16)
        | tl.constexpr(X.dtype.element_ty == tl.bfloat16)
        | tl.constexpr(X.dtype.element_ty == tl.float64)
    ):
        cdtype = tl.float32
    else:
        cdtype = X.dtype.element_ty

    pid = tl.program_id(0)
    step = tl.num_programs(0)
    num_tile = (M + BM - 1) // BM
    for tile_id in tl.range(pid, num_tile, step, num_stages=1):
        m_offset = tile_id * BM + tl.arange(0, BM)
        acc = tl.full([BM, BN], 1, cdtype)
        n_floor = (N // BN) * BN
        for n_start in tl.range(0, n_floor, BN, num_stages=1):
            n_offset = n_start + tl.arange(0, BN)
            if EVEN_M:
                x = tl.load(X + m_offset[:, None] * N + n_offset[None, :])
            else:
                x = tl.load(
                    X + m_offset[:, None] * N + n_offset[None, :],
                    mask=m_offset[:, None] < M,
                    other=1,
                )
            acc *= x.to(cdtype)
        if not EVEN_N:
            n_offset = n_floor + tl.arange(0, BN)
            tail_mask = n_offset[None, :] < N
            if EVEN_M:
                x = tl.load(
                    X + m_offset[:, None] * N + n_offset[None, :],
                    mask=tail_mask,
                    other=1,
                )
            else:
                x = tl.load(
                    X + m_offset[:, None] * N + n_offset[None, :],
                    mask=tail_mask & (m_offset[:, None] < M),
                    other=1,
                )
            acc *= x.to(cdtype)
        out = tl.reduce(acc, 1, _reduce_mul)
        if EVEN_M:
            tl.store(Out + m_offset, out.to(Out.dtype.element_ty))
        else:
            tl.store(Out + m_offset, out.to(Out.dtype.element_ty), mask=m_offset < M)


@libentry()
@triton.jit(do_not_specialize=["M", "N"])
def prod_dim_inner_tree_kernel(
    X,
    Out,
    M,
    N,
    BM: tl.constexpr,
    BN: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    """Row reduction for wide rows (N > 2048): each tile [BM, BN] runs a mul tree per reduction chunk,
    so acc degrades to scalar-level [BM].

    Key gain over the acc2d form: with a single block (N <= BN) acc2d's first multiply is a
    full-tile no-op multiply (acc filled with 1 then multiplied by x), while the tree form
    collapses each block into [BM] directly. A mul tree only lands on the fast path when the width
    is >= 4096 (2048 is +40%, 1024 and below are an order of magnitude worse), so BN is pinned at
    4096 and narrow rows skip this path. Tile fp32 footprint = BM*BN*4B, with BM tiered by
    element width to stay inside the DSM concurrency line (448KB)."""
    if (
        tl.constexpr(X.dtype.element_ty == tl.float16)
        | tl.constexpr(X.dtype.element_ty == tl.bfloat16)
        | tl.constexpr(X.dtype.element_ty == tl.float64)
    ):
        cdtype = tl.float32
    else:
        cdtype = X.dtype.element_ty

    pid = tl.program_id(0)
    step = tl.num_programs(0)
    num_tile = (M + BM - 1) // BM
    for tile_id in tl.range(pid, num_tile, step, num_stages=1):
        m_offset = tile_id * BM + tl.arange(0, BM)
        acc = tl.full([BM], 1, cdtype)
        n_floor = (N // BN) * BN
        for n_start in tl.range(0, n_floor, BN, num_stages=1):
            n_offset = n_start + tl.arange(0, BN)
            if EVEN_M:
                x = tl.load(X + m_offset[:, None] * N + n_offset[None, :])
            else:
                x = tl.load(
                    X + m_offset[:, None] * N + n_offset[None, :],
                    mask=m_offset[:, None] < M,
                    other=1,
                )
            acc *= tl.reduce(x.to(cdtype), 1, _reduce_mul)
        if not EVEN_N:
            n_offset = n_floor + tl.arange(0, BN)
            tail_mask = n_offset[None, :] < N
            if EVEN_M:
                x = tl.load(
                    X + m_offset[:, None] * N + n_offset[None, :],
                    mask=tail_mask,
                    other=1,
                )
            else:
                x = tl.load(
                    X + m_offset[:, None] * N + n_offset[None, :],
                    mask=tail_mask & (m_offset[:, None] < M),
                    other=1,
                )
            acc *= tl.reduce(x.to(cdtype), 1, _reduce_mul)
        if EVEN_M:
            tl.store(Out + m_offset, acc.to(Out.dtype.element_ty))
        else:
            tl.store(Out + m_offset, acc.to(Out.dtype.element_ty), mask=m_offset < M)


@libentry()
@triton.jit(do_not_specialize=["M", "N"])
def prod_dim_row_split_partial_kernel(
    X,
    Part,
    M,
    N,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """When rows are few: split the in-row N dimension across programs, each producing one partial.

    acc2d [BM, BN] multiplies elementwise across chunks, one tree at each program's finish;
    partial layout is [n_part, BM], program i writes row i.
    """
    if (
        tl.constexpr(X.dtype.element_ty == tl.float16)
        | tl.constexpr(X.dtype.element_ty == tl.bfloat16)
        | tl.constexpr(X.dtype.element_ty == tl.float64)
    ):
        cdtype = tl.float32
    else:
        cdtype = X.dtype.element_ty

    pid = tl.program_id(0)
    step = tl.num_programs(0)
    m_offset = tl.arange(0, BM)
    row_mask = m_offset < M
    acc = tl.full([BM, BN], 1, cdtype)
    for col_start in tl.range(pid * BN, N, step * BN, num_stages=1):
        n_offset = col_start + tl.arange(0, BN)
        mask = row_mask[:, None] & (n_offset[None, :] < N)
        x = tl.load(
            X + m_offset[:, None] * N + n_offset[None, :], mask=mask, other=1
        ).to(cdtype)
        acc *= x
    out = tl.reduce(acc, 1, _reduce_mul)
    tl.store(Part + pid * BM + m_offset, out.to(Part.dtype.element_ty), row_mask)


@libentry()
@triton.jit(do_not_specialize=["M", "n_part"])
def prod_dim_row_split_final_kernel(
    Part,
    Out,
    M,
    n_part,
    BLOCK_P: tl.constexpr,
    BM: tl.constexpr,
):
    """Merge [n_part, BM] partials by row (multiplication)."""
    if tl.constexpr(Part.dtype.element_ty == tl.float16) | tl.constexpr(
        Part.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = Part.dtype.element_ty

    p_offset = tl.arange(0, BLOCK_P)[:, None]
    m_offset = tl.arange(0, BM)[None, :]
    mask = (p_offset < n_part) & (m_offset < M)
    part = tl.load(Part + p_offset * BM + m_offset, mask=mask, other=1).to(cdtype)
    out = tl.reduce(part, 0, _reduce_mul)
    m_flat = tl.arange(0, BM)
    tl.store(Out + m_flat, out.to(Out.dtype.element_ty), m_flat < M)


@libentry()
@triton.jit(do_not_specialize=["M", "N", "K"])
def prod_dim_non_inner_kernel(
    X,
    Out,
    M,
    N,
    K,
    BI: tl.constexpr,
    BK: tl.constexpr,
    EVEN_I: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    """K elements follow the reduced dimension: task = (row m, tail block k), multiplying along the reduced dimension.

    Tile is (BI, BK), with BK along the tail (memory-contiguous) dimension so loads are several contiguous segments;
    each chunk runs one BI-deep narrow tree (columns fully parallel), acc [BK] retained along the tail dimension.
    Note: the tree must be in fp32 (or a wide integer type), so cast before reduce."""
    if (
        tl.constexpr(X.dtype.element_ty == tl.float16)
        | tl.constexpr(X.dtype.element_ty == tl.bfloat16)
        | tl.constexpr(X.dtype.element_ty == tl.float64)
    ):
        cdtype = tl.float32
    else:
        cdtype = X.dtype.element_ty

    pid = tl.program_id(0)
    step = tl.num_programs(0)
    num_k_tile = (K + BK - 1) // BK
    num_task = M * num_k_tile
    for task_id in tl.range(pid, num_task, step, num_stages=1):
        m_index = task_id // num_k_tile
        k_tile = task_id % num_k_tile
        k_offset = k_tile * BK + tl.arange(0, BK)
        base = m_index * N * K
        acc = tl.full([BK], 1, cdtype)
        i_floor = (N // BI) * BI
        for i_start in tl.range(0, i_floor, BI, num_stages=1):
            i_offset = i_start + tl.arange(0, BI)[:, None]
            if EVEN_K:
                x = tl.load(X + base + i_offset * K + k_offset[None, :])
            else:
                x = tl.load(
                    X + base + i_offset * K + k_offset[None, :],
                    mask=k_offset[None, :] < K,
                    other=1,
                )
            acc *= tl.reduce(x.to(cdtype), 0, _reduce_mul)
        if not EVEN_I:
            i_offset = i_floor + tl.arange(0, BI)[:, None]
            tail_mask = i_offset < N
            if EVEN_K:
                x = tl.load(
                    X + base + i_offset * K + k_offset[None, :], mask=tail_mask, other=1
                )
            else:
                x = tl.load(
                    X + base + i_offset * K + k_offset[None, :],
                    mask=tail_mask & (k_offset[None, :] < K),
                    other=1,
                )
            acc *= tl.reduce(x.to(cdtype), 0, _reduce_mul)
        if EVEN_K:
            tl.store(Out + m_index * K + k_offset, acc.to(Out.dtype.element_ty))
        else:
            tl.store(
                Out + m_index * K + k_offset,
                acc.to(Out.dtype.element_ty),
                mask=k_offset < K,
            )


def _launch_global_prod(inp, out, n_elem):
    """Global product: small scale uses one program; otherwise persistent streaming + last-block single launch.

    Counter and Part share one zeros buffer (counter occupies the tail element), so one
    memset clears both partials and the counter."""
    with torch_device_fn.device(inp.device):
        if n_elem <= GLOBAL_TILE_ELEMS:
            block = triton.next_power_of_2(n_elem)
            prod_global_single_kernel[(1,)](inp, out, n_elem, BLOCK=block, num_warps=2)
            return

        if inp.element_size() <= 2:
            part_w = GLOBAL_PART_W_2B
            grid_cap = GLOBAL_PART_GRID_2B
            partial_kernel = prod_global_partial_kernel
        else:
            part_w = GLOBAL_PART_W_4B
            grid_cap = GLOBAL_PART_GRID_4B
            partial_kernel = prod_global_scalar_partial_kernel
        num_tile = triton.cdiv(n_elem, part_w)
        grid = _min(grid_cap, num_tile)
        part = torch.empty([grid], dtype=torch.float32, device=inp.device)
        partial_kernel[(grid,)](inp, part, n_elem, W=part_w, num_warps=2)
        prod_global_merge_kernel[(1,)](
            part,
            out,
            grid,
            NP_BLOCK=triton.next_power_of_2(grid),
            num_warps=1,
        )


def _launch_dim_prod(inp, out, M, N, K):
    """Single-dimension product: routed by (M, N, K) shape.

    N == 1           -> output is input, elementwise copy;
    K == 1 and M == 1 -> degenerates to global product (reuse the single-launch global path);
    K == 1 with very few rows -> split once more along N, otherwise 1 program serializes the whole row;
    K == 1           -> row reduction (persistent [BM, BN] acc2d tile);
    K > 1            -> (row, tail-block) partitioning, narrow-tree multiply along the reduced dimension.
    """
    with torch_device_fn.device(inp.device):
        if N == 1:
            n_elem = inp.numel()
            block = _min(
                triton.next_power_of_2(n_elem),
                _max(1024, 262144 // inp.element_size()),
            )
            grid = _min(MAX_GRID, triton.cdiv(n_elem, block))
            prod_copy_kernel[(grid,)](
                out, inp, n_elem, BLOCK=block, num_warps=1 if block < 4096 else 4
            )
            return

        if K == 1:
            if M == 1:
                _launch_global_prod(inp, out, inp.numel())
                return
            if M <= ROW_SPLIT_MAX_ROWS and N >= ROW_SPLIT_MIN_N:
                block_m = triton.next_power_of_2(M)
                block_n = ROW_SPLIT_BN
                grid = _min(MAX_GRID, triton.cdiv(N, block_n))
                part = torch.empty(
                    [grid * block_m], dtype=torch.float32, device=inp.device
                )
                prod_dim_row_split_partial_kernel[(grid,)](
                    inp,
                    part,
                    M,
                    N,
                    BM=block_m,
                    BN=block_n,
                    num_warps=2,
                )
                prod_dim_row_split_final_kernel[(1,)](
                    part,
                    out,
                    M,
                    grid,
                    BLOCK_P=triton.next_power_of_2(grid),
                    BM=block_m,
                    num_warps=1,
                )
                return

            if N > INNER_TREE_MIN_N:
                # Wide-row tree path: the mul tree is on the fast path only when width >= 4096, BN pinned to 4096;
                # BM is bucketed by element width (for 2-byte after fp32 promotion, BM=16 sits exactly within the DSM
                # line,
                # 4-byte tiles are already fp32, so BM=8 is better).
                if inp.element_size() <= 2:
                    tree_bm = INNER_TREE_BM_2B
                else:
                    tree_bm = INNER_TREE_BM_4B
                block_m = _max(
                    1,
                    _min(
                        tree_bm,
                        triton.next_power_of_2(triton.cdiv(M, MAX_GRID)),
                    ),
                )
                grid = _min(MAX_GRID, triton.cdiv(M, block_m))
                prod_dim_inner_tree_kernel[(grid,)](
                    inp,
                    out,
                    M,
                    N,
                    BM=block_m,
                    BN=INNER_TREE_BN,
                    EVEN_M=(M % block_m == 0),
                    EVEN_N=(N % INNER_TREE_BN == 0),
                    num_warps=4,
                )
                return

            # Row reduction: cap the acc2d element budget, and spread row batches across 48 programs according to the
            # number of rows.
            block_n = _min(triton.next_power_of_2(N), INNER_MAX_BN)
            block_m = _max(
                1,
                _min(
                    INNER_ACC_ELEMS // block_n,
                    triton.next_power_of_2(triton.cdiv(M, MAX_GRID)),
                ),
            )
            grid = _min(MAX_GRID, triton.cdiv(M, block_m))
            prod_dim_inner_kernel[(grid,)](
                inp,
                out,
                M,
                N,
                BM=block_m,
                BN=block_n,
                EVEN_M=(M % block_m == 0),
                EVEN_N=(N % block_n == 0),
                num_warps=4 if block_m * block_n >= 8192 else 2,
            )
            return

        # Tail-block width fixed at 512: measured [BI, BK] tile tl.reduce(axis=0) falls into a ~55 Melem/s
        # slow path when BK <= 128 (30x), BK = 256 is intermittently
        # pathological, and only BK >= 512 stays on the fast path; prefer fewer than 48 tasks over
        # halving again (halving only creates pathological tiers).
        block_k = _min(triton.next_power_of_2(K), NON_INNER_BK)
        block_i = _max(
            1,
            _min(
                triton.next_power_of_2(N),
                NON_INNER_ACC_ELEMS // block_k,
                NON_INNER_BI,
            ),
        )
        num_task = M * triton.cdiv(K, block_k)
        grid = _min(MAX_GRID, num_task)
        prod_dim_non_inner_kernel[(grid,)](
            inp,
            out,
            M,
            N,
            K,
            BI=block_i,
            BK=block_k,
            EVEN_I=(N % block_i == 0),
            EVEN_K=(K % block_k == 0),
            num_warps=4,
        )


def _normalize_dtype(inp, dtype):
    """Match aten output dtype inference: non-floating inputs accumulate as int64."""
    if dtype is None:
        dtype = inp.dtype
        if not (dtype.is_floating_point or dtype.is_complex):
            dtype = torch.int64
    return inp, dtype


@libentry()
@triton.jit(do_not_specialize=["N", "NROWS"])
def prod_bwd_count_zeros_kernel(
    X,
    ZC,
    N,
    NROWS,
    OSH: tl.constexpr,
    XOS: tl.constexpr,
    RSH: tl.constexpr,
    XRS: tl.constexpr,
    B: tl.constexpr,
):
    """Count zero elements per reduction row; the backward derivative path depends on it.

    One program per row was the natural mapping, but a 1-D grid only allows
    65535 programs (and a 2-D one caps grid.y at 255), so rows are strided here.
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    idx = tl.arange(0, B)
    num_tile = (N + B - 1) // B
    row = pid
    while row < NROWS:
        xb = linear_offset(row, OSH, XOS)
        acc = tl.zeros([B], tl.int32)
        for t in tl.range(0, num_tile):
            col = t * B + idx
            m = col < N
            x = tl.load(X + xb + linear_offset(col, RSH, XRS), mask=m, other=1.0)
            acc += tl.where(m & (x == 0), 1, 0).to(tl.int32)
        tl.store(ZC + row, tl.sum(acc, 0))
        row += nprog


@libentry()
@triton.jit(do_not_specialize=["N", "NROWS"])
def prod_bwd_ratio_kernel(
    X,
    G,
    Y,
    ZC,
    OUT,
    PREF,
    N,
    NROWS,
    OSH: tl.constexpr,
    XOS: tl.constexpr,
    OOS: tl.constexpr,
    RSH: tl.constexpr,
    XRS: tl.constexpr,
    ORS: tl.constexpr,
    GOS: tl.constexpr,
    B: tl.constexpr,
    EVEN: tl.constexpr,
    CONTIG: tl.constexpr,
    COUNT_ZC: tl.constexpr,
    ACC16: tl.constexpr,
    SINGLE: tl.constexpr,
):
    """Derivative r = grad * result / x for every element; zero rows are overwritten later by
    prod_bwd_zero_kernel.

    X is indexed with its own strides (input may be non-contiguous) while OUT is a fresh
    contiguous buffer, so the two require separate offset maps. When COUNT_ZC is set (row
    count 1), each program streams flat tiles and stores its zero partial at ZC[pid] so the
    zero kernel can sum them; CONTIG removes the per-element offset map for contiguous X.

    The (row, tile) task space is flattened into grid.x: launching (tiles, rows) puts
    the row count on grid.y, which GCU400 caps at 255.
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if SINGLE:
        g = tl.load(G).to(tl.float32)
        y = tl.load(Y).to(tl.float32)
        col = tl.arange(0, B)
        m = col < N
        if CONTIG:
            xoff = col
        else:
            xoff = linear_offset(col, RSH, XRS)
        xr = tl.load(X + xoff, mask=m, other=1.0)
        zc = tl.sum((m & (xr == 0)).to(tl.int32), 0)
        if zc == 0:
            val = g * y / xr.to(tl.float32)
            tl.store(OUT + col, val.to(OUT.dtype.element_ty), mask=m)
        elif zc > 1:
            tl.store(
                OUT + col,
                tl.zeros([B], tl.float32).to(OUT.dtype.element_ty),
                mask=m,
            )
        else:
            xb = linear_offset(pid, OSH, XOS)
            ob = linear_offset(pid, OSH, OOS)
            run = 1.0
            for i in tl.range(0, N):
                xi = tl.load(X + xb + linear_offset(i, RSH, XRS)).to(tl.float32)
                tl.store(PREF + i, run)
                run = run * xi
            run = 1.0
            for i in tl.range(0, N):
                c = N - 1 - i
                xi = tl.load(X + xb + linear_offset(c, RSH, XRS)).to(tl.float32)
                pre = tl.load(PREF + c)
                ooff = ob + linear_offset(c, RSH, ORS)
                tl.store(OUT + ooff, (g * pre * run).to(OUT.dtype.element_ty))
                run = run * xi
    elif COUNT_ZC:
        num_tile = (N + B - 1) // B
        g = tl.load(G).to(tl.float32)
        y = tl.load(Y).to(tl.float32)
        if ACC16:
            zacc = tl.zeros([B], tl.int16)
        else:
            zacc = tl.zeros([B], tl.int32)
        task = pid
        while task < num_tile:
            col = task * B + tl.arange(0, B)
            if CONTIG:
                xoff = col
            else:
                xoff = linear_offset(col, RSH, XRS)
            if EVEN:
                xr = tl.load(X + xoff)
                val = g * y / xr.to(tl.float32)
                tl.store(OUT + col, val.to(OUT.dtype.element_ty))
                zacc += (xr == 0).to(zacc.dtype)
            else:
                m = col < N
                xr = tl.load(X + xoff, mask=m, other=1.0)
                val = g * y / xr.to(tl.float32)
                tl.store(OUT + col, val.to(OUT.dtype.element_ty), mask=m)
                zacc += (m & (xr == 0)).to(zacc.dtype)
            task += nprog
        tl.store(ZC + pid, tl.sum(zacc.to(tl.int32), 0))
    else:
        num_tile = (N + B - 1) // B
        total = num_tile * NROWS
        task = pid
        while task < total:
            row = task % NROWS
            tile = task // NROWS
            xb = linear_offset(row, OSH, XOS)
            ob = linear_offset(row, OSH, OOS)
            g = tl.load(G + linear_offset(row, OSH, GOS)).to(tl.float32)
            y = tl.load(Y + row).to(tl.float32)
            col = tile * B + tl.arange(0, B)
            xoff = xb + linear_offset(col, RSH, XRS)
            ooff = ob + linear_offset(col, RSH, ORS)
            if EVEN:
                x = tl.load(X + xoff).to(tl.float32)
                val = g * y / x
                tl.store(OUT + ooff, val.to(OUT.dtype.element_ty))
            else:
                m = col < N
                x = tl.load(X + xoff, mask=m, other=1.0).to(tl.float32)
                val = g * y / x
                tl.store(OUT + ooff, val.to(OUT.dtype.element_ty), mask=m)
            task += nprog


@libentry()
@triton.jit(do_not_specialize=["N", "NROWS"])
def prod_bwd_zero_kernel(
    X,
    G,
    Y,
    ZC,
    OUT,
    PREF,
    N,
    NROWS,
    NPART,
    OSH: tl.constexpr,
    XOS: tl.constexpr,
    OOS: tl.constexpr,
    RSH: tl.constexpr,
    XRS: tl.constexpr,
    ORS: tl.constexpr,
    GOS: tl.constexpr,
    GLOBAL: tl.constexpr,
    B: tl.constexpr,
    ZC_PARTIAL: tl.constexpr,
):
    """Rows containing zeros: derivative is the product of the other elements per position.

    Global prod (dim=None) zeroes the whole row when two or more zeros are present, matching
    the ATen global prod_backward contract; the per-dim path keeps the naive other-product.
    Rows are strided inside a 1-D grid for the same reason as the other backward kernels.
    With ZC_PARTIAL, ZC holds the per-program zero counts written by prod_bwd_ratio_kernel
    and the row count is summed from them.
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    row = pid
    while row < NROWS:
        if ZC_PARTIAL:
            idx_p = tl.arange(0, 64)
            zc = tl.sum(tl.load(ZC + idx_p, mask=idx_p < NPART, other=0), 0)
        else:
            zc = tl.load(ZC + row)
        if zc != 0:
            xb = linear_offset(row, OSH, XOS)
            ob = linear_offset(row, OSH, OOS)
            if GLOBAL and zc > 1:
                idx = tl.arange(0, B)
                num_tile = (N + B - 1) // B
                for t in tl.range(0, num_tile):
                    col = t * B + idx
                    m = col < N
                    ooff = ob + linear_offset(col, RSH, ORS)
                    tl.store(
                        OUT + ooff,
                        tl.zeros([B], tl.float32).to(OUT.dtype.element_ty),
                        mask=m,
                    )
            else:
                g = tl.load(G + linear_offset(row, OSH, GOS)).to(tl.float32)
                run = 1.0
                for i in tl.range(0, N):
                    x = tl.load(X + xb + linear_offset(i, RSH, XRS)).to(tl.float32)
                    tl.store(PREF + row * N + i, run)
                    run = run * x
                run = 1.0
                for i in tl.range(0, N):
                    c = N - 1 - i
                    x = tl.load(X + xb + linear_offset(c, RSH, XRS)).to(tl.float32)
                    pre = tl.load(PREF + row * N + c)
                    ooff = ob + linear_offset(c, RSH, ORS)
                    tl.store(OUT + ooff, (g * pre * run).to(OUT.dtype.element_ty))
                    run = run * x
        row += nprog


_BWD_KERNEL_CACHE = {}


def _launch_bwd_kernel(kind, kernel, grid, args, meta_key, num_warps=None):
    """Launch through a cached compiled launcher to skip per-call LibEntry dispatch."""
    full_key = (kind, grid) + meta_key
    cached = _BWD_KERNEL_CACHE.get(full_key)
    if cached is None:
        if num_warps is None:
            compiled, _ = kernel[grid](*args)
        else:
            compiled, _ = kernel[grid](*args, num_warps=num_warps)
        launcher = compiled[(grid[0], 1, 1)]
        _BWD_KERNEL_CACHE[full_key] = (compiled, launcher)
        return
    cached[1](*args)


def _ptr_align(meta):
    return tuple((t.dtype, t.data_ptr() % 16) for t in meta)


def _prod_backward(x, grad, y, dim, keepdim):
    shape = tuple(x.shape)
    if x.numel() == 0:
        return torch.empty(shape, dtype=x.dtype, device=x.device)

    global_prod = dim is None
    if global_prod and x.is_contiguous():
        rows = 1
        n = x.numel()
        osh = ()
        ostr = ()
        oos = ()
        rsh = (n,)
        rstr = (1,)
        ors = (1,)
        gos = ()
    else:
        dims, outer, osh, rsh, ostr, rstr = reduction_plan(x, dim)
        rows = math.prod(osh)
        n = math.prod(rsh)
        strides = []
        stride = 1
        for size in reversed(shape):
            strides.append(stride)
            stride *= size
        strides = tuple(reversed(strides))
        oos = tuple(strides[i] for i in outer)
        ors = tuple(strides[i] for i in dims)
        if keepdim:
            gos = tuple(grad.stride(i) for i in outer)
        else:
            gos = tuple(grad.stride(i) for i in range(len(outer)))

    dx = torch.empty(shape, dtype=x.dtype, device=x.device)
    pref = torch.empty((rows * n,), dtype=torch.float32, device=x.device)
    with torch_device_fn.device(x.device):
        if rows == 1:
            warps = BWD_RATIO_WARPS_2B if x.element_size() <= 2 else BWD_RATIO_WARPS_4B
            single = global_prod and n <= BWD_SINGLE_MAX
            if single:
                block = triton.next_power_of_2(_max(n, 1))
                grid = 1
                warps = 1 if x.element_size() <= 2 else BWD_RATIO_WARPS_4B
            else:
                block = BWD_RATIO_BLOCK
                while (
                    block > BWD_RATIO_MIN_BLOCK
                    and triton.cdiv(n, block) < BWD_RATIO_GRID
                ):
                    block >>= 1
                block = _min(block, triton.next_power_of_2(_max(n, 1)))
                grid = _min(BWD_RATIO_GRID, triton.cdiv(n, block))
            zc = torch.empty((grid,), dtype=torch.int32, device=x.device)
            even = n % block == 0
            contig = x.is_contiguous()
            acc16 = x.element_size() <= 2 and triton.cdiv(n, block) <= 32767
            # All three launches are 1-D: grid.y is capped at 255 on GCU400.
            ratio_meta = (
                x.device,
                _ptr_align((x, grad, y, zc, dx, pref)),
                osh,
                ostr,
                oos,
                rsh,
                rstr,
                ors,
                gos,
                block,
                even,
                contig,
                acc16,
                single,
                warps,
            )
            _launch_bwd_kernel(
                "ratio",
                prod_bwd_ratio_kernel,
                (grid,),
                (
                    x,
                    grad,
                    y,
                    zc,
                    dx,
                    pref,
                    n,
                    1,
                    osh,
                    ostr,
                    oos,
                    rsh,
                    rstr,
                    ors,
                    gos,
                    block,
                    even,
                    contig,
                    True,
                    acc16,
                    single,
                ),
                ratio_meta,
                num_warps=warps,
            )
            if not single:
                zero_meta = (
                    x.device,
                    _ptr_align((x, grad, y, zc, dx, pref)),
                    osh,
                    ostr,
                    oos,
                    rsh,
                    rstr,
                    ors,
                    gos,
                    global_prod,
                    block,
                    True,
                    grid,
                    1,
                )
                _launch_bwd_kernel(
                    "zero",
                    prod_bwd_zero_kernel,
                    (1,),
                    (
                        x,
                        grad,
                        y,
                        zc,
                        dx,
                        pref,
                        n,
                        1,
                        grid,
                        osh,
                        ostr,
                        oos,
                        rsh,
                        rstr,
                        ors,
                        gos,
                        global_prod,
                        block,
                        True,
                    ),
                    zero_meta,
                    num_warps=1,
                )
        else:
            zc = torch.empty((rows,), dtype=torch.int32, device=x.device)
            block = triton.next_power_of_2(_min(_max(n, 1), 4096))
            prod_bwd_count_zeros_kernel[(_min(rows, MAX_GRID_X),)](
                x, zc, n, rows, osh, ostr, rsh, rstr, block
            )
            prod_bwd_ratio_kernel[(_min(triton.cdiv(n, block) * rows, MAX_GRID_X),)](
                x,
                grad,
                y,
                zc,
                dx,
                pref,
                n,
                rows,
                osh,
                ostr,
                oos,
                rsh,
                rstr,
                ors,
                gos,
                block,
                n % block == 0,
                False,
                False,
                False,
                False,
            )
            prod_bwd_zero_kernel[(_min(rows, MAX_GRID_X),)](
                x,
                grad,
                y,
                zc,
                dx,
                pref,
                n,
                rows,
                rows,
                osh,
                ostr,
                oos,
                rsh,
                rstr,
                ors,
                gos,
                global_prod,
                block,
                False,
            )
    return dx


class _ProdFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, dim, keepdim, dtype):
        if dtype is not None and dtype != x.dtype:
            from flag_gems.ops.to import to_copy

            working = to_copy(x, dtype=dtype)
        else:
            working = x
        if dim is None:
            y = _prod_raw(working)
        else:
            y = _prod_dim_raw(working, dim, keepdim)
        ctx.save_for_backward(x, y)
        ctx.dim = dim
        ctx.keepdim = keepdim
        return y

    @staticmethod
    def backward(ctx, grad):
        x, y = ctx.saved_tensors
        return (_prod_backward(x, grad, y, ctx.dim, ctx.keepdim), None, None, None)


def _complex_prod(inp, dim, keepdim, dtype):
    if dtype is None:
        dtype = inp.dtype
    if dtype != torch.complex64:
        return complex_reduction(inp, dim, keepdim, dtype=dtype, operation="prod")
    dims = sorted(normalize_dims(inp, dim))
    spectators = [d for d in range(inp.ndim) if d not in dims]
    row_shape = tuple(inp.shape[d] for d in spectators)
    row_strides = tuple(inp.stride(d) for d in spectators)
    red_shape = tuple(inp.shape[d] for d in dims)
    red_strides = tuple(inp.stride(d) for d in dims)
    M = math.prod(row_shape) if row_shape else 1
    N = math.prod(red_shape) if red_shape else 1
    out_shape = (
        tuple(1 if d in dims else inp.shape[d] for d in range(inp.ndim))
        if keepdim
        else row_shape
    )
    if M == 0:
        return torch.empty(out_shape, dtype=dtype, device=inp.device)
    if N == 0:
        return torch.ones(out_shape, dtype=dtype, device=inp.device)
    result = torch.empty(out_shape, dtype=dtype, device=inp.device)
    input_complex = inp.is_complex()
    if input_complex:
        component_dtype = {
            torch.complex32: tl.float16,
            torch.complex64: tl.float32,
            torch.complex128: tl.float64,
        }[inp.dtype]
        source = triton.reinterpret(inp, component_dtype)
    else:
        source = inp
    target = torch.view_as_real(result)
    block_m = 4
    block_n = _min(triton.next_power_of_2(N), 256)
    grid = _min(MAX_GRID, triton.cdiv(M, block_m))
    with torch_device_fn.device(inp.device):
        _complex_prod_dim_kernel[(grid,)](
            source,
            target,
            M,
            N,
            row_shape,
            row_strides,
            red_shape,
            red_strides,
            INPUT_COMPLEX=input_complex,
            INPUT_CONJ=input_complex and inp.is_conj(),
            INPUT_NEG=inp.is_neg(),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=1,
        )
    return result


def _prod_raw(inp, *, dtype=None):
    logger.debug("GEMS_ENFLAME_GCU400 PROD")
    if inp.is_complex() or (dtype is not None and dtype.is_complex):
        return _complex_prod(inp, None, False, dtype)

    inp, dtype = _normalize_dtype(inp, dtype)
    inp = inp.contiguous()
    n_elem = inp.numel()

    out = torch.empty([], dtype=dtype, device=inp.device)
    if n_elem == 0:
        out.fill_(1)
        return out

    _launch_global_prod(inp, out, n_elem)
    return out


def prod(inp, *, dtype=None):
    logger.debug("GEMS_ENFLAME_GCU400 PROD")
    if inp.requires_grad and inp.is_floating_point():
        return _ProdFunction.apply(inp, None, False, dtype)
    return _prod_raw(inp, dtype=dtype)


def _prod_dim_raw(inp, dim=None, keepdim=False, *, dtype=None):
    logger.debug("GEMS_ENFLAME_GCU400 PROD_DIM")
    if inp.is_complex() or (dtype is not None and dtype.is_complex):
        return _complex_prod(inp, dim, keepdim, dtype)

    if not (-inp.ndim <= dim < inp.ndim):
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-inp.ndim}, {inp.ndim - 1}])"
        )
    inp, dtype = _normalize_dtype(inp, dtype)

    shape = list(inp.shape)
    d = dim % inp.ndim
    N = shape[d]
    M = _reduce(lambda x, y: x * y, shape[:d], 1)
    K = _reduce(lambda x, y: x * y, shape[d + 1 :], 1)
    shape[d] = 1
    out = torch.empty(shape, dtype=dtype, device=inp.device)

    if M == 0 or K == 0:
        # A spectator dimension is empty: the output is a valid empty tensor.
        if not keepdim:
            out = torch.squeeze(out, d)
        return out
    if N == 0:
        # The product over an empty dimension is the identity, 1 (unlike max/min
        # which have no identity). Fill the output rather than launching.
        out.fill_(1)
        if not keepdim:
            out = torch.squeeze(out, d)
        return out

    inp = inp.contiguous()
    with torch_device_fn.device(inp.device):
        _launch_dim_prod(inp, out, M, N, K)
    if not keepdim:
        out = torch.squeeze(out, d)
    return out


def prod_dim(inp, dim=None, keepdim=False, *, dtype=None):
    logger.debug("GEMS_ENFLAME_GCU400 PROD_DIM")
    if inp.requires_grad and inp.is_floating_point():
        return _ProdFunction.apply(inp, dim, keepdim, dtype)
    return _prod_dim_raw(inp, dim, keepdim, dtype=dtype)
