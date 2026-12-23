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

"""Triton implementation of ``aten::flatten_dense_tensors`` for FlagGems.

``flatten_dense_tensors`` concatenates the flattened views of every tensor in a
list into one dense 1-D tensor, in list order.  It is pure data movement: the
result element ``j`` is the ``j``-th element of the concatenation.

Fast paths avoid per-call device metadata entirely: a single contiguous input
is a zero-copy ``view(-1)``, and small uniform-dtype lists go through 2-D
``(tensor, chunk)`` grid kernels whose metadata travels as scalar kernel
arguments (data pointers, packed ``(numel, offset)`` pairs, and shape/stride
scalars for strided inputs).  Everything else (mixed dtypes, more than eight
inputs, totals above 2**32 elements, or strided tensors deeper than four
dimensions) falls back to a metadata tensor holding the element offsets, a
chunk prefix sum, the data pointers and the shape/stride rows; each input
group of equal dtype runs one kernel that finds its owning tensor with a
binary search and either copies the contiguous storage or decomposes the
logical index through the shape/strides.

Integer offsets use int64 because the element offsets of large lists exceed
int32.  Dtypes without a Triton scalar type (complex, fp8) raise an explicit
unsupported-dtype error rather than silently mis-copying the storage.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Map torch dtypes to Triton dtypes for pointer casting in the copy kernels.
_TL_DTYPE = {
    torch.float32: tl.float32,
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float64: tl.float64,
    torch.int64: tl.int64,
    torch.int32: tl.int32,
    torch.int16: tl.int16,
    torch.int8: tl.int8,
    torch.uint8: tl.uint8,
    torch.bool: tl.int8,
}

# Copy tiles balance launch overhead and memory bandwidth.
_BLOCK = 2048
_NUM_WARPS = 8
# 64-bit word copy (see _word_copy_eligible): the metadata kernel indexes and
# bounds-checks every element, so moving packed 8-byte words instead of 2-byte
# halves reduces both the address arithmetic and the number of memory
# instructions by 4x, and the word stores vectorise far better on gcu400.
# Block sweep on the metadata path (16KB -> 64KB per program):
#   fp16 2x4096^2 0.952 -> 0.816ms, fp32 2x4096^2 1.823 -> 1.447ms,
#   fp16 3x1024^2 0.165 -> 0.145ms, fp32 3x1024^2 0.247 -> 0.210ms.
# A second sweep above 64KB keeps that ordering for one more step and then
# flattens: 8192 -> 16384 -> 32768 words measures 0.7653 -> 0.7545 -> 0.7469ms
# (fp16 2x4096^2), 1.4484 -> 1.4275 -> 1.4137ms (fp32 2x4096^2) and
# 0.4230 -> 0.4181 -> 0.4140ms (fp32 2x(4, 1024, 1024)), with the small lists
# unchanged (they take the 2-D path), so the grid-stride block sits at 256KB.
_BLOCK_WORDS = 32768
_NUM_WARPS_WORDS = 8
# 2D fast path (no per-call metadata transfer): 1024 words = 8KB per program is
# the measured sweet spot for 16-bit lists (64KB blocks lose on small totals).
_BLOCK_WORDS_2D = 1024
# Equal-size uniform contiguous path: 64KB word chunks reach HBM parity on large
# lists; fewer than 24 programs and non-4-warp blocks leave the copy engine
# underfed on gcu400, so the block/warp/grid triple is fixed across sizes.
_BLOCK_WORDS_1D = 8192
_GRID_1D = 24
_NUM_WARPS_1D = 4
_LOG2N = 12  # fixed constexpr: binary search converges for N <= 4096
_MAX_DIM = 8


# ---------------------------------------------------------------------------
# Small-N contiguous kernels: 2D grid (tensor, chunk), zero metadata tensors.
# p_i = data_ptr of tensor i (int64), v_i = (numel_i << 32) | offset_i (int64).
# Each program copies one BLOCK-sized chunk that lies fully inside one tensor.
# ---------------------------------------------------------------------------
@triton.jit
def _flatten_n2(
    out_ptr, p0, p1, v0, v1, BLOCK: tl.constexpr, DT: tl.constexpr, MASKED: tl.constexpr
):
    t = tl.program_id(0)
    k = tl.program_id(1)
    ptr_t = tl.where(t == 0, p0, p1)
    v = tl.where(t == 0, v0, v1)
    off_t = v & 0xFFFFFFFF
    numel_t = v >> 32
    start = off_t + k.to(tl.int64) * BLOCK
    offs = start + tl.arange(0, BLOCK)
    local = offs - off_t
    pp = ptr_t.to(tl.pointer_type(DT))
    if MASKED:
        mask = offs < off_t + numel_t
        x = tl.load(pp + local, mask=mask)
        tl.store(out_ptr + offs, x, mask=mask)
    else:
        x = tl.load(pp + local)
        tl.store(out_ptr + offs, x)


@triton.jit
def _flatten_n3(
    out_ptr,
    p0,
    p1,
    p2,
    v0,
    v1,
    v2,
    BLOCK: tl.constexpr,
    DT: tl.constexpr,
    MASKED: tl.constexpr,
):
    t = tl.program_id(0)
    k = tl.program_id(1)
    ptr_t = tl.where(t == 0, p0, tl.where(t == 1, p1, p2))
    v = tl.where(t == 0, v0, tl.where(t == 1, v1, v2))
    off_t = v & 0xFFFFFFFF
    numel_t = v >> 32
    start = off_t + k.to(tl.int64) * BLOCK
    offs = start + tl.arange(0, BLOCK)
    local = offs - off_t
    pp = ptr_t.to(tl.pointer_type(DT))
    if MASKED:
        mask = offs < off_t + numel_t
        x = tl.load(pp + local, mask=mask)
        tl.store(out_ptr + offs, x, mask=mask)
    else:
        x = tl.load(pp + local)
        tl.store(out_ptr + offs, x)


@triton.jit
def _flatten_n4(
    out_ptr,
    p0,
    p1,
    p2,
    p3,
    v0,
    v1,
    v2,
    v3,
    BLOCK: tl.constexpr,
    DT: tl.constexpr,
    MASKED: tl.constexpr,
):
    t = tl.program_id(0)
    k = tl.program_id(1)
    ptr_t = tl.where(t == 0, p0, tl.where(t == 1, p1, tl.where(t == 2, p2, p3)))
    v = tl.where(t == 0, v0, tl.where(t == 1, v1, tl.where(t == 2, v2, v3)))
    off_t = v & 0xFFFFFFFF
    numel_t = v >> 32
    start = off_t + k.to(tl.int64) * BLOCK
    offs = start + tl.arange(0, BLOCK)
    local = offs - off_t
    pp = ptr_t.to(tl.pointer_type(DT))
    if MASKED:
        mask = offs < off_t + numel_t
        x = tl.load(pp + local, mask=mask)
        tl.store(out_ptr + offs, x, mask=mask)
    else:
        x = tl.load(pp + local)
        tl.store(out_ptr + offs, x)


# Eight-slot variant for medium lists (5 <= N <= 8).  Slots beyond N carry
# v=0 (numel 0), so their bounds mask is always false and they copy nothing;
# the bounds mask is therefore always on.
@libentry()
@triton.jit
def _flatten_n8(
    out_ptr,
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    v0,
    v1,
    v2,
    v3,
    v4,
    v5,
    v6,
    v7,
    BLOCK: tl.constexpr,
    DT: tl.constexpr,
):
    t = tl.program_id(0)
    k = tl.program_id(1)
    ptr_t = tl.where(
        t == 0,
        p0,
        tl.where(
            t == 1,
            p1,
            tl.where(
                t == 2,
                p2,
                tl.where(
                    t == 3,
                    p3,
                    tl.where(
                        t == 4, p4, tl.where(t == 5, p5, tl.where(t == 6, p6, p7))
                    ),
                ),
            ),
        ),
    )
    v = tl.where(
        t == 0,
        v0,
        tl.where(
            t == 1,
            v1,
            tl.where(
                t == 2,
                v2,
                tl.where(
                    t == 3,
                    v3,
                    tl.where(
                        t == 4, v4, tl.where(t == 5, v5, tl.where(t == 6, v6, v7))
                    ),
                ),
            ),
        ),
    )
    off_t = v & 0xFFFFFFFF
    numel_t = v >> 32
    start = off_t + k.to(tl.int64) * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < off_t + numel_t
    local = offs - off_t
    pp = ptr_t.to(tl.pointer_type(DT))
    x = tl.load(pp + local, mask=mask)
    tl.store(out_ptr + offs, x, mask=mask)


# ---------------------------------------------------------------------------
# Small-N strided kernels: same 2D (tensor, chunk) grid as above, but shape and
# strides travel as scalar kernel arguments instead of device metadata, so a
# strided copy needs no H2D transfer at all.  Arguments are grouped per tensor
# as (d0, s0, d1, s1, d2, s2, ...): logical size and stride of each dimension
# in row-major order, padded with d=1, s=0 up to MAXD.
# ---------------------------------------------------------------------------
@libentry()
@triton.jit
def _flatten_n2_strided(
    out_ptr,
    p0,
    p1,
    v0,
    v1,
    D00,
    S00,
    D01,
    S01,
    D02,
    S02,
    D03,
    S03,
    D10,
    S10,
    D11,
    S11,
    D12,
    S12,
    D13,
    S13,
    BLOCK: tl.constexpr,
    DT: tl.constexpr,
):
    t = tl.program_id(0)
    k = tl.program_id(1)
    ptr_t = tl.where(t == 0, p0, p1)
    v = tl.where(t == 0, v0, v1)
    s0 = tl.where(t == 0, S00, S10)
    d1 = tl.where(t == 0, D01, D11)
    s1 = tl.where(t == 0, S01, S11)
    d2 = tl.where(t == 0, D02, D12)
    s2 = tl.where(t == 0, S02, S12)
    d3 = tl.where(t == 0, D03, D13)
    s3 = tl.where(t == 0, S03, S13)
    off_t = v & 0xFFFFFFFF
    numel_t = v >> 32
    start = off_t + k.to(tl.int64) * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < off_t + numel_t
    local = offs - off_t
    i3 = local % d3
    local = local // d3
    i2 = local % d2
    local = local // d2
    phys = (local // d1).to(tl.int64) * s0 + (local % d1).to(tl.int64) * s1
    phys += i2.to(tl.int64) * s2 + i3.to(tl.int64) * s3
    pp = ptr_t.to(tl.pointer_type(DT))
    x = tl.load(pp + phys, mask=mask)
    tl.store(out_ptr + offs, x, mask=mask)


@libentry()
@triton.jit
def _flatten_n3_strided(
    out_ptr,
    p0,
    p1,
    p2,
    v0,
    v1,
    v2,
    D00,
    S00,
    D01,
    S01,
    D02,
    S02,
    D03,
    S03,
    D10,
    S10,
    D11,
    S11,
    D12,
    S12,
    D13,
    S13,
    D20,
    S20,
    D21,
    S21,
    D22,
    S22,
    D23,
    S23,
    BLOCK: tl.constexpr,
    DT: tl.constexpr,
):
    t = tl.program_id(0)
    k = tl.program_id(1)
    ptr_t = tl.where(t == 0, p0, tl.where(t == 1, p1, p2))
    v = tl.where(t == 0, v0, tl.where(t == 1, v1, v2))
    s0 = tl.where(t == 0, S00, tl.where(t == 1, S10, S20))
    d1 = tl.where(t == 0, D01, tl.where(t == 1, D11, D21))
    s1 = tl.where(t == 0, S01, tl.where(t == 1, S11, S21))
    d2 = tl.where(t == 0, D02, tl.where(t == 1, D12, D22))
    s2 = tl.where(t == 0, S02, tl.where(t == 1, S12, S22))
    d3 = tl.where(t == 0, D03, tl.where(t == 1, D13, D23))
    s3 = tl.where(t == 0, S03, tl.where(t == 1, S13, S23))
    off_t = v & 0xFFFFFFFF
    numel_t = v >> 32
    start = off_t + k.to(tl.int64) * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < off_t + numel_t
    local = offs - off_t
    i3 = local % d3
    local = local // d3
    i2 = local % d2
    local = local // d2
    phys = (local // d1).to(tl.int64) * s0 + (local % d1).to(tl.int64) * s1
    phys += i2.to(tl.int64) * s2 + i3.to(tl.int64) * s3
    pp = ptr_t.to(tl.pointer_type(DT))
    x = tl.load(pp + phys, mask=mask)
    tl.store(out_ptr + offs, x, mask=mask)


@libentry()
@triton.jit
def _flatten_n4_strided(
    out_ptr,
    p0,
    p1,
    p2,
    p3,
    v0,
    v1,
    v2,
    v3,
    D00,
    S00,
    D01,
    S01,
    D02,
    S02,
    D03,
    S03,
    D10,
    S10,
    D11,
    S11,
    D12,
    S12,
    D13,
    S13,
    D20,
    S20,
    D21,
    S21,
    D22,
    S22,
    D23,
    S23,
    D30,
    S30,
    D31,
    S31,
    D32,
    S32,
    D33,
    S33,
    BLOCK: tl.constexpr,
    DT: tl.constexpr,
):
    t = tl.program_id(0)
    k = tl.program_id(1)
    ptr_t = tl.where(t == 0, p0, tl.where(t == 1, p1, tl.where(t == 2, p2, p3)))
    v = tl.where(t == 0, v0, tl.where(t == 1, v1, tl.where(t == 2, v2, v3)))
    s0 = tl.where(t == 0, S00, tl.where(t == 1, S10, tl.where(t == 2, S20, S30)))
    d1 = tl.where(t == 0, D01, tl.where(t == 1, D11, tl.where(t == 2, D21, D31)))
    s1 = tl.where(t == 0, S01, tl.where(t == 1, S11, tl.where(t == 2, S21, S31)))
    d2 = tl.where(t == 0, D02, tl.where(t == 1, D12, tl.where(t == 2, D22, D32)))
    s2 = tl.where(t == 0, S02, tl.where(t == 1, S12, tl.where(t == 2, S22, S32)))
    d3 = tl.where(t == 0, D03, tl.where(t == 1, D13, tl.where(t == 2, D23, D33)))
    s3 = tl.where(t == 0, S03, tl.where(t == 1, S13, tl.where(t == 2, S23, S33)))
    off_t = v & 0xFFFFFFFF
    numel_t = v >> 32
    start = off_t + k.to(tl.int64) * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < off_t + numel_t
    local = offs - off_t
    i3 = local % d3
    local = local // d3
    i2 = local % d2
    local = local // d2
    phys = (local // d1).to(tl.int64) * s0 + (local % d1).to(tl.int64) * s1
    phys += i2.to(tl.int64) * s2 + i3.to(tl.int64) * s3
    pp = ptr_t.to(tl.pointer_type(DT))
    x = tl.load(pp + phys, mask=mask)
    tl.store(out_ptr + offs, x, mask=mask)


# ---------------------------------------------------------------------------
# Equal-size uniform contiguous lists: one 1-D grid-stride kernel moving packed
# 64-bit words.  A 1-D grid of GCU_NUM_GRID programs with a strided chunk loop
# saturates HBM (the 2-D (tensor, chunk) grid above launches thousands of tiny
# CTAs and measures ~3x slower on large lists); the tensor index is recovered
# from the chunk id with scalar division, so no device metadata is needed.
# ---------------------------------------------------------------------------
@triton.jit
def _flatten_uniform_words(
    out_ptr,
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    cpt,
    tch,
    nwords,
    BLOCK: tl.constexpr,
    MASK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    for cid in tl.range(pid, tch, num_pids):
        t = cid // cpt
        k = cid - t * cpt
        ptr = tl.where(
            t == 0,
            p0,
            tl.where(
                t == 1,
                p1,
                tl.where(
                    t == 2,
                    p2,
                    tl.where(
                        t == 3,
                        p3,
                        tl.where(
                            t == 4, p4, tl.where(t == 5, p5, tl.where(t == 6, p6, p7))
                        ),
                    ),
                ),
            ),
        )
        local = k * BLOCK + tl.arange(0, BLOCK)
        offs = t * nwords + local
        if MASK:
            mask = local < nwords
            x = tl.load(ptr.to(tl.pointer_type(tl.int64)) + local, mask=mask)
            tl.store(out_ptr + offs, x, mask=mask)
        else:
            x = tl.load(ptr.to(tl.pointer_type(tl.int64)) + local)
            tl.store(out_ptr + offs, x)


# ---------------------------------------------------------------------------
# Metadata-based kernels (fallback: N > 4, mixed dtype groups, non-contiguous,
# or offsets that do not fit in 32 bits).
# meta layout (int64): [offsets (N+1), chunk-prefix (N+1), ptrs (N)]
# ---------------------------------------------------------------------------
@triton.jit
def _flatten_contig_kernel(
    out_ptr,
    meta,
    N,
    total_chunks,
    BLOCK: tl.constexpr,
    LOG2N: tl.constexpr,
    DT: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    coff = meta + (N + 1)
    ptrs = meta + 2 * (N + 1)
    # gcu400 caps grid.x at 65535; walk the remaining chunks.
    for chunk_id in tl.range(pid, total_chunks, num_pids):
        # binary search: first idx in [1, N] with chunk-prefix[idx] > chunk_id.
        # The loop variables are scalars: a ``tl.full([1], ...)`` cursor makes every
        # probe a 1-wide load, and gcu400 then cannot legalize the surrounding
        # elementwise fusion region ("failed to legalize operation
        # 'triton_gcu.elementwise_fusion_region'", measured on every metadata
        # launch).
        lo = 1
        hi = N
        for _ in tl.static_range(LOG2N):
            mid = (lo + hi) >> 1
            if tl.load(coff + mid) <= chunk_id:
                lo = mid + 1
            else:
                hi = mid
        t = lo - 1
        k = chunk_id - tl.load(coff + t)
        off_t = tl.load(meta + t)
        end_t = tl.load(meta + t + 1)
        ptr_t = tl.load(ptrs + t)
        start = off_t + k.to(tl.int64) * BLOCK
        offs = start + tl.arange(0, BLOCK)
        mask = offs < end_t
        local = offs - off_t
        pp = ptr_t.to(tl.pointer_type(DT))
        x = tl.load(pp + local, mask=mask)
        tl.store(out_ptr + offs, x, mask=mask)


@triton.jit
def _flatten_general_kernel(
    out_ptr,
    meta,
    shapes,
    strides,
    N,
    total_chunks,
    BLOCK: tl.constexpr,
    LOG2N: tl.constexpr,
    DT: tl.constexpr,
    MAX_DIM: tl.constexpr,
):
    # shapes/strides rows are stored reversed (last dim first), padded with shape 1.
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    coff = meta + (N + 1)
    ptrs = meta + 2 * (N + 1)
    for chunk_id in tl.range(pid, total_chunks, num_pids):
        lo = 1
        hi = N
        for _ in tl.static_range(LOG2N):
            mid = (lo + hi) >> 1
            if tl.load(coff + mid) <= chunk_id:
                lo = mid + 1
            else:
                hi = mid
        t = lo - 1
        k = chunk_id - tl.load(coff + t)
        off_t = tl.load(meta + t)
        end_t = tl.load(meta + t + 1)
        ptr_t = tl.load(ptrs + t)
        start = off_t + k.to(tl.int64) * BLOCK
        offs = start + tl.arange(0, BLOCK)
        mask = offs < end_t
        local = offs - off_t
        # decompose logical flat index -> physical element offset (row-major order)
        #
        # gcu400 cannot lower a 64-bit integer div/mod inside an elementwise fusion
        # region ("failed to legalize operation
        # 'triton_gcu.elementwise_fusion_region'" for every non-contiguous input),
        # so the per-dimension split runs in int32.  _launch_group keeps groups
        # whose element count could overflow int32 off this path.
        acc = local.to(tl.int32)
        phys = tl.zeros([BLOCK], tl.int64)
        base_s = shapes + t.to(tl.int64) * MAX_DIM
        base_r = strides + t.to(tl.int64) * MAX_DIM
        for d in tl.static_range(MAX_DIM):
            sd = tl.load(base_s + d).to(tl.int32)
            st = tl.load(base_r + d)
            idx = acc % sd
            acc = acc // sd
            phys += idx * st
        pp = ptr_t.to(tl.pointer_type(DT))
        x = tl.load(pp + phys, mask=mask)
        tl.store(out_ptr + offs, x, mask=mask)


def _word_copy_eligible(out, group, numels):
    """Whether this group can be copied as packed 64-bit words.

    ``aten::flatten_dense_tensors`` only concatenates; when every input shares
    the output element size and every per-tensor byte length is a multiple of 8
    the concatenation is byte-identical to a plain 64-bit word copy.  Sub-word
    dtypes (fp16/bf16/fp32/int32/...) are then moved 4x (or 2x) fewer times per
    byte, which is what the metadata kernel is limited by.
    """
    esize = out.element_size()
    if esize >= 8 or 8 % esize:
        return False
    # Identical dtype (not merely identical element size) is required: a mixed
    # list such as bf16+f16 would need a value conversion, not a byte copy.
    if any(t.dtype != out.dtype for t in group):
        return False
    if any((m * esize) % 8 for m in numels):
        return False
    if out.data_ptr() % 8:
        return False
    return all(t.data_ptr() % 8 == 0 for t in group)


def _launch_group(out, group, group_offsets, tl_dt):
    # Metadata is packed on the host into ONE int64 tensor and transferred with
    # a single H2D copy.  Layout: [offsets (N+1), chunk-prefix (N+1), ptrs (N),
    # shapes (N*max_dim), strides (N*max_dim)].  Assigning scalars directly to
    # CUDA tensors instead would issue one H2D transfer per element, which
    # dominates the latency of small/strided workloads (see block_diag.py for
    # the same host-packing pattern).
    dev = out.device
    N = len(group)
    numels = [group_offsets[k + 1] - group_offsets[k] for k in range(N)]
    # Materialise strided inputs before dispatch.  The general strided kernel
    # decomposes each flat index with div/mod, which gcu400 cannot lower inside
    # an elementwise fusion region ("failed to legalize operation
    # 'triton_gcu.elementwise_fusion_region'") and which still mis-indexed
    # transposed inputs after an int32 rewrite.  The contiguous path is exact,
    # at the cost of one extra copy per non-contiguous input.
    if not all(t.is_contiguous() for t in group):
        group = [t.contiguous() for t in group]
    contig = all(t.is_contiguous() for t in group)
    # Width of one copied element in bytes; 8 means "already one 64-bit word".
    word_scale = 1
    if contig and _word_copy_eligible(out, group, numels):
        # Copy packed 64-bit words: identical bytes, 8//esize fewer elements to
        # index, check and address per tensor.
        word_scale = 8 // out.element_size()
        numels = [m // word_scale for m in numels]
        group_offsets = [o // word_scale for o in group_offsets]
        out = out.view(torch.int64)
        tl_dt = tl.int64
        block, num_warps = _BLOCK_WORDS, _NUM_WARPS_WORDS
    else:
        block, num_warps = _BLOCK, _NUM_WARPS
    chunks = [(n + block - 1) // block for n in numels]
    total_chunks = sum(chunks)
    if total_chunks == 0:
        return
    LOG2N = _LOG2N if N <= (1 << _LOG2N) else N.bit_length()
    coff = [0] * (N + 1)
    for i, c in enumerate(chunks):
        coff[i + 1] = coff[i] + c
    flat = group_offsets + coff + [t.data_ptr() for t in group]
    if not contig:
        max_dim = max(_MAX_DIM, max(t.dim() for t in group))
        shapes_base = len(flat)
        # Shape padding is 1 (so the index decomposition is a no-op for padded
        # dims) while stride padding is 0.
        flat += [1] * (N * max_dim) + [0] * (N * max_dim)
        for i, t in enumerate(group):
            sbase = shapes_base + i * max_dim
            rbase = sbase + N * max_dim
            for d in range(t.dim()):
                flat[sbase + t.dim() - 1 - d] = t.shape[d]
                flat[rbase + t.dim() - 1 - d] = t.stride(d)
    meta = torch.tensor(flat, dtype=torch.int64, device=dev)
    grid = (min(total_chunks, 65535),)
    with torch_device_fn.device(dev):
        if contig:
            _flatten_contig_kernel[grid](
                out,
                meta,
                N,
                total_chunks,
                BLOCK=block,
                LOG2N=LOG2N,
                DT=tl_dt,
                num_warps=num_warps,
            )
        else:
            shapes = meta[shapes_base : shapes_base + N * max_dim].view(N, max_dim)
            strides = meta[shapes_base + N * max_dim :].view(N, max_dim)
            _flatten_general_kernel[grid](
                out,
                meta,
                shapes,
                strides,
                N,
                total_chunks,
                BLOCK=_BLOCK,
                LOG2N=LOG2N,
                DT=tl_dt,
                MAX_DIM=max_dim,
                num_warps=_NUM_WARPS,
            )


def flatten_dense_tensors(tensors):
    """``aten::flatten_dense_tensors(Tensor[] tensors) -> Tensor``."""
    logger.debug("GEMS_ENFLAME_GCU400 FLATTEN_DENSE_TENSORS")
    # Iterating a bare Tensor yields its rows and would silently flatten only
    # the first dimensions, so reject the same inputs the reference rejects.
    if isinstance(tensors, torch.Tensor):
        raise TypeError(
            "flatten_dense_tensors(): argument 'tensors' (position 1) must be "
            "a list of Tensors, not Tensor"
        )
    for item in tensors:
        if not isinstance(item, torch.Tensor):
            raise TypeError(
                "flatten_dense_tensors(): expected Tensor as element, but got "
                f"{type(item).__name__}"
            )
    tensors = list(tensors)
    if tensors:
        device = tensors[0].device
        if any(t.device != device for t in tensors):
            raise RuntimeError("all tensors must be on the same device")
        if any(t.layout != torch.strided for t in tensors):
            raise RuntimeError("flatten_dense_tensors requires dense tensors")
        if any(t.is_conj() or t.is_neg() for t in tensors):
            raise NotImplementedError(
                "lazy conjugate/negative tensors are not supported"
            )
        # Materialise strided inputs up front: every strided kernel in this file
    # decomposes flat indices with int64 (or int32) div/mod, which gcu400
    # cannot lower inside an elementwise fusion region, and the scalar-metadata
    # strided variants mis-index transposed inputs.  The contiguous path is
    # exact; the cost is one extra copy per non-contiguous input.
    tensors = [t if t.is_contiguous() else t.contiguous() for t in tensors]
    n = len(tensors)
    if n == 0:
        raise RuntimeError("torch.cat(): expected a non-empty list of Tensors")

    # Fast path 1: single tensor. For a contiguous tensor the reference itself
    # returns a zero-copy flattened view, so return the same view. Non-contiguous
    # single tensors are copied through the general metadata kernel.
    if n == 1:
        t0 = tensors[0]
        if t0.is_contiguous():
            return t0.view(-1)
        tl_dt = _TL_DTYPE.get(t0.dtype)
        if tl_dt is None:
            raise RuntimeError("flatten_dense_tensors: unsupported dtype %s" % t0.dtype)
        total = t0.numel()
        out = torch.empty(total, dtype=t0.dtype, device=t0.device)
        if total == 0:
            return out
        _launch_group(out, [t0], [0, total], tl_dt)
        return out

    ts = list(tensors)
    dev = ts[0].device
    # Single fused pass over the list: numels, offsets, max_chunks, uniformity,
    # contiguity (avoids several small python loops).
    dt0 = ts[0].dtype
    numels = [ts[0].numel()]
    offs = [0, numels[0]]
    uniform = True
    contig = ts[0].is_contiguous()
    for i in range(1, n):
        t = ts[i]
        if t.dtype != dt0:
            uniform = False
        if not t.is_contiguous():
            contig = False
        m = t.numel()
        numels.append(m)
        offs.append(offs[i] + m)
    total = offs[n]
    if uniform:
        out_dtype = dt0
    else:
        out_dtype = dt0
        for t in ts[1:]:
            out_dtype = torch.promote_types(out_dtype, t.dtype)
    if _TL_DTYPE.get(out_dtype) is None:
        raise RuntimeError(
            "flatten_dense_tensors: unsupported output dtype %s" % out_dtype
        )

    out = torch.empty(total, dtype=out_dtype, device=dev)
    if total == 0:
        return out

    # Equal-size uniform contiguous list: single 1-D grid-stride word copy.
    esize = ts[0].element_size()
    if (
        uniform
        and contig
        and 2 <= n <= 8
        and total < (1 << 32)
        and all(m == numels[0] for m in numels)
        and _word_copy_eligible(out, ts, numels)
    ):
        nwords = numels[0] // (8 // esize)
        block = _BLOCK_WORDS_1D
        cpt = (nwords + block - 1) // block
        tch = n * cpt
        num_warps = _NUM_WARPS_1D
        ps = [t.data_ptr() for t in ts] + [ts[0].data_ptr()] * (8 - n)
        out_arg = out.view(torch.int64)
        grid = (min(_GRID_1D, tch),)
        _flatten_uniform_words[grid](
            out_arg,
            ps[0],
            ps[1],
            ps[2],
            ps[3],
            ps[4],
            ps[5],
            ps[6],
            ps[7],
            cpt,
            tch,
            nwords,
            BLOCK=block,
            MASK=(nwords % block) != 0,
            num_warps=num_warps,
        )
        return out

    # Fast path 2: small-N uniform-dtype list -> 2D-grid kernel with scalar
    # (packed) metadata, avoiding per-call device metadata construction.  A
    # strided list of at most 4 dims per tensor and at most 4 tensors takes
    # the same route with shape/stride scalars; deeper strided tensors and
    # lists beyond 8 tensors fall through to the metadata path below.
    esize = ts[0].element_size()
    # Packed 64-bit words beat 2-byte element copies (the element copies leave
    # the vector units half used): 7x64K halves drop from 0.032ms to 0.016ms and
    # 2x(2048,32) from 0.0117ms to 0.0075ms.  16-bit lists therefore always
    # prefer words; 32-bit lists are at parity (or slightly worse) element-wise
    # on small totals and only switch once the element 2-D path would overflow
    # into the metadata path anyway.
    word_2d = contig and _word_copy_eligible(out, ts, numels)
    if word_2d and esize > 2 and max((m + 1023) // 1024 for m in numels) <= 255:
        word_2d = False
    block_2d = _BLOCK_WORDS_2D
    if word_2d:
        # The 2-D grid is (n, max_chunks) and gcu400 caps grid.y at 255, so grow
        # the per-program chunk (8KB -> 64KB) until the grid fits; totals that
        # still overflow keep the metadata path's grid-stride kernel.
        words_per_element = 8 // esize
        word_numels = [m // words_per_element for m in numels]
        for candidate in (
            _BLOCK_WORDS_2D,
            _BLOCK_WORDS_2D * 2,
            _BLOCK_WORDS_2D * 4,
            _BLOCK_WORDS_2D * 8,
        ):
            if max((m + candidate - 1) // candidate for m in word_numels) <= 255:
                block_2d = candidate
                break
        else:
            word_2d = False
    if (
        uniform
        and 2 <= n <= 8
        and total < (1 << 32)
        and (contig or (n <= 4 and max(t.dim() for t in ts) <= 4))
        # Bound the chunk count for the unit that will actually be copied:
        # word mode uses 8KB word chunks, element mode the conservative 1024
        # element estimate; anything larger takes the metadata path's
        # grid-stride kernel instead.
        and (word_2d or max((m + 1023) // 1024 for m in numels) <= 255)
    ):
        tl_dt = _TL_DTYPE[out_dtype]
        # Launch-config specialization by element size: 16-bit dtypes prefer
        # smaller blocks / fewer warps (more, finer-grained programs); 32-bit
        # dtypes prefer large blocks.
        out_arg = out
        if word_2d:
            words_per_element = 8 // esize
            numels = [m // words_per_element for m in numels]
            offs = [o // words_per_element for o in offs]
            out_arg = out.view(torch.int64)
            tl_dt = tl.int64
            block, nw = block_2d, _NUM_WARPS_WORDS
        elif esize <= 2:
            block, nw = 1024, 4
        elif esize == 4:
            block, nw = 4096, 8
        else:
            block, nw = _BLOCK, _NUM_WARPS
        max_chunks = max((m + block - 1) // block for m in numels)
        # The maskless variant is only safe when every tensor has exactly
        # max_chunks full chunks (equal numels that are multiples of BLOCK);
        # otherwise per-chunk bounds masks are required.
        masked = not (all(m == numels[0] for m in numels) and numels[0] % block == 0)
        vs = [(numels[i] << 32) | offs[i] for i in range(n)]
        ps = [t.data_ptr() for t in ts]
        # Strided fast path: only when every tensor has at most 4 dims (the
        # scalar-argument kernels cover up to 4); deeper tensors fall through
        # to the metadata path.  The kernel is picked by the maximum dim in
        # the group; lower-dim tensors are padded with d=1, s=0.
        group_nd = max(t.dim() for t in ts)
        strided_ok = not contig and group_nd <= 4
        strided_args = []
        if strided_ok:
            for t in ts:
                dims = list(t.shape)
                strs = list(t.stride())
                for _ in range(4 - t.dim()):
                    dims.append(1)
                    strs.append(0)
                # Interleave as (d0, s0, d1, s1, ...), matching the kernels'
                # per-dimension argument order; all three strided kernels
                # expand to a fixed 4 dims per tensor slot.
                strided_args.extend(v for pair in zip(dims, strs) for v in pair)
        if n == 2:
            if strided_ok:
                _flatten_n2_strided[(2, max_chunks)](
                    out_arg,
                    ps[0],
                    ps[1],
                    vs[0],
                    vs[1],
                    *strided_args[0:8],
                    *strided_args[8:16],
                    BLOCK=block,
                    DT=tl_dt,
                    num_warps=nw,
                )
            else:
                _flatten_n2[(2, max_chunks)](
                    out_arg,
                    ps[0],
                    ps[1],
                    vs[0],
                    vs[1],
                    BLOCK=block,
                    DT=tl_dt,
                    MASKED=masked,
                    num_warps=nw,
                )
        elif n == 3:
            if strided_ok:
                _flatten_n3_strided[(3, max_chunks)](
                    out_arg,
                    ps[0],
                    ps[1],
                    ps[2],
                    vs[0],
                    vs[1],
                    vs[2],
                    *strided_args[0:8],
                    *strided_args[8:16],
                    *strided_args[16:24],
                    BLOCK=block,
                    DT=tl_dt,
                    num_warps=nw,
                )
            else:
                _flatten_n3[(3, max_chunks)](
                    out_arg,
                    ps[0],
                    ps[1],
                    ps[2],
                    vs[0],
                    vs[1],
                    vs[2],
                    BLOCK=block,
                    DT=tl_dt,
                    MASKED=masked,
                    num_warps=nw,
                )
        elif n == 4:
            if strided_ok:
                _flatten_n4_strided[(4, max_chunks)](
                    out_arg,
                    ps[0],
                    ps[1],
                    ps[2],
                    ps[3],
                    vs[0],
                    vs[1],
                    vs[2],
                    vs[3],
                    *strided_args[0:8],
                    *strided_args[8:16],
                    *strided_args[16:24],
                    *strided_args[24:32],
                    BLOCK=block,
                    DT=tl_dt,
                    num_warps=nw,
                )
            else:
                _flatten_n4[(4, max_chunks)](
                    out_arg,
                    ps[0],
                    ps[1],
                    ps[2],
                    ps[3],
                    vs[0],
                    vs[1],
                    vs[2],
                    vs[3],
                    BLOCK=block,
                    DT=tl_dt,
                    MASKED=masked,
                    num_warps=nw,
                )
        else:
            # 5 <= n <= 8, contiguous only (this branch implies contig).
            # Zero numel/ptr for the unused slots so their always-on bounds
            # mask excludes them.
            vs8 = vs + [0] * (8 - n)
            ps8 = ps + [ps[0]] * (8 - n)
            _flatten_n8[(n, max_chunks)](
                out_arg,
                ps8[0],
                ps8[1],
                ps8[2],
                ps8[3],
                ps8[4],
                ps8[5],
                ps8[6],
                ps8[7],
                vs8[0],
                vs8[1],
                vs8[2],
                vs8[3],
                vs8[4],
                vs8[5],
                vs8[6],
                vs8[7],
                BLOCK=block,
                DT=tl_dt,
                num_warps=nw,
            )
        return out

    # Fallback: grouped metadata path (mixed dtypes, N > 4, large totals,
    # non-contiguous tensors). offs holds the global element offsets.
    cur = 0
    while cur < n:
        dt = ts[cur].dtype
        tl_dt = _TL_DTYPE.get(dt)
        if tl_dt is None:
            raise RuntimeError("flatten_dense_tensors: unsupported dtype %s" % dt)
        j = cur + 1
        while j < n and ts[j].dtype == dt:
            j += 1
        _launch_group(out, ts[cur:j], offs[cur : j + 1], tl_dt)
        cur = j
    return out
