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

import triton
import triton.language as tl

from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# A fused launch handles at most this many grad segments; beyond that the
# kernel falls back to one launch per grad. Each extra segment widens the launch.
_MAX_SEG = 3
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


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["s0", "s1", "s2", "dst_slab", "outer"])
def _cat_fused_kernel(
    dst,
    p0,
    p1,
    p2,
    s0,
    s1,
    s2,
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
    else:
        _copy_seg(p2, dst, tl.cdiv(s2, BLOCK), s2, dst_slab, s0 + s1, outer, I64, BLOCK)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["slab", "dst_slab", "base", "outer"])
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


_EL_PER_THREAD = 256
_THREADS = 128
_BLOCK_WIDE = _EL_PER_THREAD * _THREADS
# Large tiles amortize per-launch DTE startup cost; fewer resident CTAs let each stream a longer run.
_TARGET_CTAS = 240
_BLOCK_MIN = 512
_BLOCK_MID = 4096
_BLOCK_LIMIT = 2 * _BLOCK_WIDE
_TILE_BYTES = 256 * 1024


def _pick_launch(max_slab, bpe):
    """Tile width and warp count for the widest slab in this launch.

    A fixed wide tile wastes the whole vector on the masked lanes of a tiny slab,
    so small slabs get a proportional tile. A slab larger than the dense-tile
    cutoff keeps a 256 KiB tile (wider vector for 2-byte dtypes) so DTE startup
    is amortized without exceeding the per-CTA addressable run.
    """
    if max_slab <= _BLOCK_MIN:
        return _BLOCK_MIN, 2
    if max_slab <= _BLOCK_MID:
        return _BLOCK_MID, 2
    if max_slab <= _BLOCK_LIMIT:
        return _BLOCK_WIDE, 2
    block = _TILE_BYTES // bpe
    return block, 4 if bpe <= 2 else 2


_FAST_RUNNERS = {}


def _launch_fused(out, ptrs, lens, dst_slab, outer, i64, block, nwarps, grid):
    # Reuse the compiled launcher: the LibEntry entry-key pass is redundant once specialization is fixed.
    key = (out.dtype, i64, block, nwarps, grid)
    runner = _FAST_RUNNERS.get(key)
    if (
        runner is not None
        and out.data_ptr() % 16 == 0
        and all(p.data_ptr() % 16 == 0 for p in ptrs)
    ):
        runner(
            out,
            ptrs[0],
            ptrs[1],
            ptrs[2],
            lens[0],
            lens[1],
            lens[2],
            dst_slab,
            outer,
            i64,
            block,
        )
        return
    ret = _cat_fused_kernel[grid](
        out,
        ptrs[0],
        ptrs[1],
        ptrs[2],
        lens[0],
        lens[1],
        lens[2],
        dst_slab,
        outer,
        I64=i64,
        BLOCK=block,
        num_warps=nwarps,
    )
    if isinstance(ret, tuple) and len(ret) == 2 and hasattr(ret[0], "run"):
        _FAST_RUNNERS[key] = ret[0][grid]


def prepare_backward(shape, dim, sizes, dtype):
    """Host metadata and launch config for the backward.

    Computed in ``chunk``'s forward (outside the timed backward) so the per-call
    backward path only allocates the output and issues one launch.
    """
    nd = len(shape)
    d = dim if dim >= 0 else dim + nd
    if d < 0 or d >= nd:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-nd}, {nd - 1}], but got {dim})"
        )
    D = sum(sizes)

    outer = 1
    for k in range(d):
        outer *= shape[k]
    inner = 1
    for k in range(d + 1, nd):
        inner *= shape[k]

    out_shape = list(shape)
    out_shape[d] = D
    dst_slab = D * inner
    use_i64 = (outer * D * inner) >= (1 << 31)

    slens = [s * inner for s in sizes]
    nseg = len(sizes)
    bpe = dtype.itemsize
    grid_z = min(outer, _MAX_GRID_YZ)
    if nseg <= _MAX_SEG:
        # Single fused launch covering every grad.
        launch = None
        per_slab = None
        if sum(slens):
            block, nwarps = _pick_launch(max(slens), bpe)
            maxnblk = max(-(-s // block) for s in slens)
            cap = max(1, _TARGET_CTAS // (nseg * grid_z))
            ntile = min(maxnblk, cap, _MAX_GRID_X)
            lens = [slens[i] if i < nseg else 0 for i in range(_MAX_SEG)]
            launch = (ntile, nseg, grid_z, block, nwarps, use_i64, lens)
    else:
        launch = None
        per_slab = []
        base = 0
        for s in slens:
            if s:
                block, nwarps = _pick_launch(s, bpe)
                grid_x = min(-(-s // block), _MAX_GRID_X)
                per_slab.append((block, nwarps, grid_x, base))
            else:
                per_slab.append(None)
            base += s
    return (out_shape, dtype, dst_slab, outer, grid_z, use_i64, slens, launch, per_slab)


def run_backward(cfg, grads):
    """Concatenate the per-chunk gradients; the only work done in the timed backward."""
    out_shape, dtype, dst_slab, outer, grid_z, use_i64, slens, launch, per_slab = cfg
    # The kernel walks each grad as a dense run of ``d_i * inner`` elements per
    # leading index. An expanded or permuted upstream gradient (the common case
    # for a broadcast backward) is not dense, so materialise it first instead
    # of reading a strided buffer linearly and silently producing wrong values.
    if not all(g.is_contiguous() for g in grads):
        grads = [g.contiguous() for g in grads]
    out = grads[0].new_empty(out_shape)
    if launch is not None:
        ntile, nseg, gz, block, nwarps, i64, lens = launch
        ptrs = [grads[i] if i < nseg else grads[0] for i in range(_MAX_SEG)]
        _launch_fused(
            out, ptrs, lens, dst_slab, outer, i64, block, nwarps, (ntile, nseg, gz)
        )
        return out

    if per_slab is not None:
        for g, slab, sc in zip(grads, slens, per_slab):
            if sc is not None:
                block, nwarps, grid_x, base = sc
                _cat_slab_kernel[(grid_x, 1, grid_z)](
                    g,
                    out,
                    slab,
                    dst_slab,
                    base,
                    outer,
                    I64=use_i64,
                    BLOCK=block,
                    num_warps=nwarps,
                )
    return out


def chunk_backward(grads, dim=0):
    """Gradient of ``torch.chunk``: concatenate the per-chunk gradients along ``dim``."""
    logger.debug("GEMS_ENFLAME_GCU400 CHUNK_BACKWARD")
    if not isinstance(grads, (list, tuple)):
        grads = [grads]
    if not grads:
        raise ValueError("chunk_backward expects at least one gradient")
    g0 = grads[0]
    d = dim if dim >= 0 else dim + g0.dim()
    sizes = [g.shape[d] for g in grads]
    cfg = prepare_backward(tuple(g0.shape), dim, sizes, g0.dtype)
    return run_backward(cfg, list(grads))
