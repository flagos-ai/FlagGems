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

"""XPU override for ``aten::_foreach_copy`` (out-of-place copy over Tensor[]).

``self`` and ``src`` are two ``Tensor[]`` of equal length; position ``i`` is
``out[i] = src[i]`` cast into ``self[i]'s`` dtype (assignment semantics, no type
promotion).  The shared executor in :mod:`flag_gems.utils.foreach` handles the
generic case but its ``foreach_binary_kernel`` guards every load/store with a
runtime ``idx < n_elements`` mask, which blocks the block-DMA lowering even
when the mask is always-true (KERNEL_OPT_EXPERIENCE.md #36); for 16 x
(4096, 4096) that measures ~164 ms against ~1.25-2.4 ms for the torch
reference.

A *homogeneous* list -- one device, one src dtype, one dst dtype, every pair
contiguous (so both storage order and logical order coincide), all with the
same power-of-two element count -- is therefore processed by a dedicated
*unmasked* 2D-grid kernel (axis 0 selects the tensor, axis 1 the chunk) in a
single launch mirroring the ``_foreach_sigmoid`` fast path.  ``_copy_fn`` is a
pure ``return b``, so the kernel only ever touches the source pointer; the
destination is a freshly allocated ``empty_like`` output and the source is
cast on the way out.

The tensor pointers are passed as *direct scalar kernel arguments* and selected
with the ``tl.where`` chain from :mod:`._foreach_direct -- the same recipe the
sibling memory-bound unary overrides use.  Packing the pointers into a
device-side metadata buffer and reloading them with ``tl.load(meta_ptr + t)``
halves the achievable bandwidth (the pointer arrives as a runtime global-memory
load, so the backend cannot apply block-DMA to ``tl.load(ptr + idx)``).  On a
16 x (4096, 4096) fp16 list the meta version measures ~1.75 ms; the direct
version removes the per-call metadata H2D *and* runs at ~0.51 ms, about 2.1x
the torch reference.  Lists longer than :data:`._foreach_direct.MAX_DIRECT`
(the 16-slot selection chain) keep the meta kernel, which is still a single
unmasked launch.

Everything else -- different shapes/numels, non-contiguous or gappy views
(which the paired index math cannot flatten), internal overlaps, empty or
sub-block lists, complex dtypes, mismatched lengths -- falls back to the
generic ``_foreach_binary`` implementation, so validation and error messages
stay identical to the generic path.  The in-place ``_foreach_copy_`` is not
overridden here (it keeps its own override) and is unaffected.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops._foreach_binary import _foreach_copy as _generic_foreach_copy
from flag_gems.utils.foreach import check_tensor_list, tl_dtype

from ._foreach_direct import MAX_DIRECT, _select_ptr

logger = logging.getLogger(__name__)


@triton.jit
def _foreach_copy_direct_kernel(
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    s8,
    s9,
    s10,
    s11,
    s12,
    s13,
    s14,
    s15,
    d0,
    d1,
    d2,
    d3,
    d4,
    d5,
    d6,
    d7,
    d8,
    d9,
    d10,
    d11,
    d12,
    d13,
    d14,
    d15,
    SRC_DT: tl.constexpr,
    DST_DT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Unmasked copy over ``<= MAX_DIRECT`` equal-size tensor pairs.

    The grid is ``(len(tensors), n_elements // BLOCK)``: axis 0 selects the
    tensor, axis 1 the chunk inside it.  Both pointers are scalar kernel
    arguments, so the address is compile-time analysable and the backend can
    lower the dense accesses to block-DMA.  No mask anywhere.
    """
    t = tl.program_id(0)
    chunk = tl.program_id(1)
    src_ptr = _select_ptr(
        t, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15
    ).to(tl.pointer_type(SRC_DT))
    dst_ptr = _select_ptr(
        t, d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15
    ).to(tl.pointer_type(DST_DT))
    idx = chunk * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(src_ptr + idx)
    tl.store(dst_ptr + idx, x.to(DST_DT))


@triton.jit
def _foreach_copy_unmasked_kernel(
    meta_ptr,
    NT: tl.constexpr,
    SRC_DT: tl.constexpr,
    DST_DT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One unmasked launch over ``NT`` equal-size tensor pairs (out-of-place).

    ``meta_ptr`` holds the ``NT`` source pointers followed by the ``NT``
    destination pointers.  Fallback for lists longer than ``MAX_DIRECT`` where
    the scalar-argument selection chain cannot reach.
    """
    t = tl.program_id(0)
    chunk = tl.program_id(1)
    src_ptr = tl.load(meta_ptr + t).to(tl.pointer_type(SRC_DT))
    dst_ptr = tl.load(meta_ptr + NT + t).to(tl.pointer_type(DST_DT))
    idx = chunk * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(src_ptr + idx)
    tl.store(dst_ptr + idx, x.to(DST_DT))


def _pick_block(n_elements, dtype):
    """``(block_size, num_warps)``, mirroring the sibling ``_foreach_sigmoid``.

    Every returned block is a power of two, so the caller only takes the fast
    path when ``n_elements % block == 0``.  ``dtype`` is accepted for
    signature parity with the sibling (a pure copy is dtype-agnostic on the
    block size).
    """
    if n_elements >= 262_144:
        return 131072, 32
    if n_elements >= 65_536:
        return 32768, 16
    if n_elements >= 16_384:
        return 16384, 16
    if n_elements >= 4_096:
        return 4096, 8
    if n_elements >= 1_024:
        return 1024, 4
    return 128, 4


def _launch_direct(tensors, srcs, n_elements, block, num_warps):
    outs = [torch.empty_like(t) for t in tensors]
    src_ptrs = [t.data_ptr() for t in srcs]
    dst_ptrs = [o.data_ptr() for o in outs]
    # The kernel selects by ``program_id(0) < len(tensors)``; pad the unused
    # slots with the first pointer so the argument count is fixed at MAX_DIRECT.
    src_ptrs += [src_ptrs[0]] * (MAX_DIRECT - len(src_ptrs))
    dst_ptrs += [dst_ptrs[0]] * (MAX_DIRECT - len(dst_ptrs))
    grid = (len(tensors), n_elements // block)
    _foreach_copy_direct_kernel[grid](
        *src_ptrs,
        *dst_ptrs,
        tl_dtype(srcs[0].dtype),
        tl_dtype(tensors[0].dtype),
        block,
        num_warps=num_warps,
        unroll_num=16,
        buffer_size_limit=8192,
        isCloseMemoryAsync=False,
    )
    return outs


def _launch_meta(tensors, srcs, dtype, device, n_elements, block, num_warps):
    # Fresh outputs (pure allocation); ``empty_like`` keeps a contiguous
    # destination contiguous, matching the shared executor's staging path.
    outs = [torch.empty_like(t) for t in tensors]
    # One flat Python list -> one tensor -> one H2D transfer: source pointers
    # then destination pointers, both indexed off the same base.
    meta = torch.tensor(
        [t.data_ptr() for t in srcs] + [o.data_ptr() for o in outs],
        dtype=torch.int64,
    ).to(device, non_blocking=True)
    grid = (len(tensors), n_elements // block)
    _foreach_copy_unmasked_kernel[grid](
        meta,
        len(tensors),
        tl_dtype(srcs[0].dtype),
        tl_dtype(dtype),
        block,
        num_warps=num_warps,
        unroll_num=16,
        buffer_size_limit=8192,
        isCloseMemoryAsync=False,
    )
    return outs


def _launch_fast(tensors, srcs, dtype, device):
    n_elements = tensors[0].numel()
    block, num_warps = _pick_block(n_elements, dtype)
    if n_elements % block != 0:
        return None
    # Complex sources are addressed as interleaved real components by the
    # generic executor; the unmasked kernel has no such mapping, so let that
    # path handle them instead of raising on ``tl_dtype``.
    try:
        tl_dtype(srcs[0].dtype)
        tl_dtype(dtype)
    except NotImplementedError:
        return None
    if len(tensors) <= MAX_DIRECT:
        return _launch_direct(tensors, srcs, n_elements, block, num_warps)
    return _launch_meta(tensors, srcs, dtype, device, n_elements, block, num_warps)


def _try_fast(tensors, srcs):
    if not tensors:
        return None
    first = tensors[0]
    dtype = first.dtype
    src_first = srcs[0]
    src_dtype = src_first.dtype
    device = first.device
    n_elements = first.numel()
    if n_elements < 1:
        return None
    for a, b in zip(tensors, srcs):
        if a.dtype != dtype:
            return None
        if b.dtype != src_dtype:
            return None
        if a.device != device or b.device != device:
            return None
        if a.numel() != n_elements or b.numel() != n_elements:
            return None
        # The flat copy maps storage order of the source onto storage order of
        # the destination; that is element-wise only when both are contiguous
        # (a transposed-but-dense view would silently transpose ``out``).
        if not a.is_contiguous() or not b.is_contiguous():
            return None
    return _launch_fast(tensors, srcs, dtype, device)


def _foreach_copy(self, src, non_blocking=False):
    del non_blocking
    logger.debug("GEMS_KUNLUNXIN _FOREACH_COPY")
    tensors = check_tensor_list(self)
    srcs = check_tensor_list(src)
    if len(tensors) != len(srcs):
        raise RuntimeError(
            f"Tensor list must have same number of elements as tensor list, "
            f"got {len(tensors)} and {len(srcs)}"
        )
    outs = _try_fast(tensors, srcs)
    if outs is not None:
        return outs
    return _generic_foreach_copy(tensors, srcs)


__all__ = ["_foreach_copy"]
