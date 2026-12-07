# Copyright 2026, The FlagOS Contributors.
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
"""chunk_backward: concatenate per-chunk gradients along ``dim``.

This is the gradient of ``torch.chunk``. ATen has no ``aten::chunk_backward``
schema -- chunk's VJP is the ``SplitBackward`` node, which concatenates the
incoming per-chunk gradients -- so this kernel has no dispatch entry. It is
reached only through ``ChunkFunction.backward`` in
``flag_gems.ops.chunk``, which drives the normal autograd chain.

Every grad decomposes as (outer, d_i, inner) around ``dim``; the whole grad
slab for a fixed leading index ``o`` is a *contiguous* run of ``d_i * inner``
elements that maps to a contiguous run of the same length in the contiguous
output.  So no per-element division is needed: the grid is (tile, segment,
leading index) and the address math is one multiply-add per element.

That address math assumes each grad is a dense run, which an ``expanded`` or
permuted upstream gradient is not.  ``chunk_backward`` therefore materialises
the grads with ``.contiguous()`` when ``is_contiguous()`` is false -- the same
guard the rest of the library uses -- rather than reading a strided buffer
linearly and silently producing wrong values.

This is a pure streaming copy, so the per-call cost is dominated by launch
overhead on small inputs and by sustained bandwidth on large ones.  Both are
addressed by fusing *all* grads into a single launch: the kernel selects the
source pointer for its segment with a compile-time-unrolled ``if/elif`` chain,
and each CTA walks a grid-stride run of tiles so a capped number of CTAs keeps
the memory pipeline saturated without per-tile block-scheduling cost.  A
per-grad launch loop remains as the fallback for shapes the fused kernel does
not cover.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# A single fused launch handles at most this many grad segments; beyond that the
# kernel falls back to one launch per grad. 8 comfortably covers `torch.chunk`
# with the default number of outputs while keeping the unrolled if/elif chain small.
_MAX_SEG = 8
# GCU caps grid.x at 65535 and grid.y/grid.z at 255; larger outer counts and
# tile counts are walked inside the kernel with a grid stride.
_MAX_GRID_X = 65535
_MAX_GRID_YZ = 255


@triton.jit
def _copy_seg(
    src,
    dst,
    nblk,
    slab,
    dst_slab,
    base,
    outer,
    I64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Copy one grad's slabs; tiles and leading indices are walked with a grid stride."""
    o_start = tl.program_id(2)
    o_stride = tl.num_programs(2)
    b_start = tl.program_id(0)
    b_stride = tl.num_programs(0)
    r = tl.arange(0, BLOCK)
    for o in range(o_start, outer, o_stride):
        b = b_start
        for _ in range(0, tl.cdiv(nblk - b, b_stride)):
            offs = b * BLOCK + r
            if I64:
                idx = offs.to(tl.int64)
                s_off = o.to(tl.int64) * slab + idx
                d_off = o.to(tl.int64) * dst_slab + base + idx
            else:
                s_off = o * slab + offs
                d_off = o * dst_slab + base + offs
            mask = offs < slab
            tl.store(dst + d_off, tl.load(src + s_off, mask=mask), mask=mask)
            b += b_stride


@libentry()
@triton.jit
def _cat_fused_kernel(
    dst,
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    dst_slab,
    outer,
    I64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    seg = tl.program_id(1)
    if seg == 0:
        _copy_seg(p0, dst, tl.cdiv(s0, BLOCK), s0, dst_slab, 0, outer, I64, BLOCK)
    elif seg == 1:
        _copy_seg(p1, dst, tl.cdiv(s1, BLOCK), s1, dst_slab, s0, outer, I64, BLOCK)
    elif seg == 2:
        _copy_seg(p2, dst, tl.cdiv(s2, BLOCK), s2, dst_slab, s0 + s1, outer, I64, BLOCK)
    elif seg == 3:
        _copy_seg(
            p3,
            dst,
            tl.cdiv(s3, BLOCK),
            s3,
            dst_slab,
            s0 + s1 + s2,
            outer,
            I64,
            BLOCK,
        )
    elif seg == 4:
        _copy_seg(
            p4,
            dst,
            tl.cdiv(s4, BLOCK),
            s4,
            dst_slab,
            s0 + s1 + s2 + s3,
            outer,
            I64,
            BLOCK,
        )
    elif seg == 5:
        _copy_seg(
            p5,
            dst,
            tl.cdiv(s5, BLOCK),
            s5,
            dst_slab,
            s0 + s1 + s2 + s3 + s4,
            outer,
            I64,
            BLOCK,
        )
    elif seg == 6:
        _copy_seg(
            p6,
            dst,
            tl.cdiv(s6, BLOCK),
            s6,
            dst_slab,
            s0 + s1 + s2 + s3 + s4 + s5,
            outer,
            I64,
            BLOCK,
        )
    else:
        _copy_seg(
            p7,
            dst,
            tl.cdiv(s7, BLOCK),
            s7,
            dst_slab,
            s0 + s1 + s2 + s3 + s4 + s5 + s6,
            outer,
            I64,
            BLOCK,
        )


@libentry()
@triton.jit
def _cat_slab_kernel(
    src_ptr,
    dst_ptr,
    slab,
    dst_slab,
    base,
    outer,
    I64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    _copy_seg(
        src_ptr,
        dst_ptr,
        tl.cdiv(slab, BLOCK),
        slab,
        dst_slab,
        base,
        outer,
        I64,
        BLOCK,
    )


_EL_PER_THREAD = 128
_THREADS = 128
_BLOCK = _EL_PER_THREAD * _THREADS
# Large tiles amortize per-launch DTE startup cost; fewer resident CTAs let each stream a longer run.
_TARGET_CTAS = 480


def chunk_backward(grads, dim=0):
    """Gradient of ``torch.chunk``: concatenate the per-chunk gradients along ``dim``."""
    logger.debug("GEMS_ENFLAME CHUNK_BACKWARD")
    if not isinstance(grads, (list, tuple)):
        grads = [grads]
    if not grads:
        raise ValueError("chunk_backward expects at least one gradient")
    # The kernel walks each grad as a dense run of ``d_i * inner`` elements per
    # leading index. An expanded or permuted upstream gradient (the common case
    # for a broadcast backward) is not dense, so materialise it first instead
    # of reading a strided buffer linearly and silently producing wrong values.
    grads = [g if g.is_contiguous() else g.contiguous() for g in grads]
    g0 = grads[0]
    nd = g0.dim()
    if dim < -nd or dim >= nd:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-nd}, {nd - 1}], but got {dim})"
        )
    d = dim if dim >= 0 else dim + nd

    shape = list(g0.shape)
    sizes = [g.shape[d] for g in grads]
    D = sum(sizes)

    outer = 1
    for k in range(d):
        outer *= shape[k]
    inner = 1
    for k in range(d + 1, nd):
        inner *= shape[k]

    out_shape = list(shape)
    out_shape[d] = D
    out = torch.empty(out_shape, dtype=g0.dtype, device=g0.device)

    dst_slab = D * inner
    use_i64 = (outer * D * inner) >= (1 << 31)

    slens = [s * inner for s in sizes]
    nseg = len(grads)
    nwarps = 2 if g0.dtype == torch.float32 else _THREADS // 32

    grid_z = min(outer, _MAX_GRID_YZ)
    if nseg <= _MAX_SEG:
        # Single fused launch covering every grad.
        total = sum(slens)
        if total:
            maxnblk = max(-(-s // _BLOCK) for s in slens)
            cap = max(1, _TARGET_CTAS // (nseg * grid_z))
            ntile = min(maxnblk, cap, _MAX_GRID_X)
            pts = [g for g in grads]
            ptrs = [pts[i] if i < nseg else pts[0] for i in range(_MAX_SEG)]
            lens = [slens[i] if i < nseg else 0 for i in range(_MAX_SEG)]
            with torch_device_fn.device(g0.device):
                _cat_fused_kernel[(ntile, nseg, grid_z)](
                    out,
                    *ptrs,
                    *lens,
                    dst_slab,
                    outer,
                    I64=use_i64,
                    BLOCK=_BLOCK,
                    num_warps=nwarps,
                )
        return out

    base = 0
    for g, slab in zip(grads, slens):
        if slab:
            nblk = -(-slab // _BLOCK)
            grid_x = min(nblk, _MAX_GRID_X)
            with torch_device_fn.device(g0.device):
                _cat_slab_kernel[(grid_x, 1, grid_z)](
                    g,
                    out,
                    slab,
                    dst_slab,
                    base,
                    outer,
                    I64=use_i64,
                    BLOCK=_BLOCK,
                    num_warps=nwarps,
                )
        base += slab
    return out
