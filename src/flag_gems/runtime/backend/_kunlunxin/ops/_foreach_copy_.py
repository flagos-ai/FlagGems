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

"""XPU override for ``aten::_foreach_copy_`` (in-place copy over Tensor[]).

The shared executor's masked grid-stride kernel guards every load/store with a
runtime ``idx < n`` predicate and selects each pair's pointer inside the tile
loop; on XPU that blocks block-DMA lowering and measured ~47 GB/s (22.6 ms for
16 x 16M elements against 0.53 ms native).  Dense contiguous same-dtype lists
therefore take a direct-pointer fast path:

* equal element counts divisible by the tile size use the same unmasked
  2D-grid direct kernel as the out-of-place ``_foreach_copy`` override;
* heterogeneous element counts (the varying ``length + i`` benchmark lists)
  use a direct-pointer kernel that picks the pair's element count with the
  same scalar ``tl.where`` chain, copies every full tile unmasked, and only
  uses a masked predicate for the final partial tile of each tensor.

Lists are split into chunks of ``_MAX_DIRECT`` (16) pairs, each launched once.
Pointers and sizes are passed as scalar kernel arguments (no per-call metadata
upload).  Everything else -- different source/destination dtypes, bool,
non-contiguous or gapped views, broadcasting, aliases/overlaps, empty or
mismatched lists -- falls back to the shared validated executor so error and
version semantics stay identical.
"""

import logging

import torch
import triton
import triton.language as tl
from torch.autograd.graph import increment_version

from flag_gems.utils.foreach import tl_dtype

from ._foreach_copy import _foreach_copy_direct_kernel
from ._foreach_direct import _pick_block, _select_ptr

logger = logging.getLogger(__name__)

_MAX_DIRECT = 16
_FAST_DTYPES = frozenset(
    (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    )
)
_VAR_SIZE_ARGS = [f"n{i}" for i in range(_MAX_DIRECT)]

_get_storage_id = getattr(
    torch._C, "_storage_id", lambda tensor: tensor.untyped_storage()._cdata
)


@triton.jit(do_not_specialize=_VAR_SIZE_ARGS)
def _foreach_copy_var_kernel(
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
    n0,
    n1,
    n2,
    n3,
    n4,
    n5,
    n6,
    n7,
    n8,
    n9,
    n10,
    n11,
    n12,
    n13,
    n14,
    n15,
    DT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Direct-pointer copy for per-tensor element counts.

    The grid is ``(active_tensors, ceil(max_n / BLOCK))``.  Full tiles take the
    unmasked load/store so they stay block-DMA lowering eligible; only the last
    tile of a tensor whose length is not a multiple of ``BLOCK`` is masked.
    """
    t = tl.program_id(0)
    chunk = tl.program_id(1)
    n = _select_ptr(
        t, n0, n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12, n13, n14, n15
    )
    start = chunk * BLOCK
    if start < n:
        src_ptr = _select_ptr(
            t, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15
        ).to(tl.pointer_type(DT))
        dst_ptr = _select_ptr(
            t, d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15
        ).to(tl.pointer_type(DT))
        idx = start + tl.arange(0, BLOCK)
        if start + BLOCK <= n:
            value = tl.load(src_ptr + idx)
            tl.store(dst_ptr + idx, value)
        else:
            mask = idx < n
            value = tl.load(src_ptr + idx, mask=mask)
            tl.store(dst_ptr + idx, value, mask=mask)


def _try_fast(dsts, srcs):
    if type(dsts) not in (list, tuple) or type(srcs) not in (list, tuple):
        return False
    count = len(dsts)
    if count == 0 or len(srcs) != count:
        return False
    tensor_type = torch.Tensor
    first_dst = dsts[0]
    first_src = srcs[0]
    if type(first_dst) is not tensor_type or type(first_src) is not tensor_type:
        return False
    device = first_dst.device
    if device.type in ("cpu", "meta", "npu"):
        return False
    dtype = first_dst.dtype
    if dtype not in _FAST_DTYPES or first_src.dtype is not dtype:
        return False

    dst_ptrs = []
    src_ptrs = []
    sizes = []
    reads = set()
    writes = set()
    for dst, src in zip(dsts, srcs):
        if type(dst) is not tensor_type or type(src) is not tensor_type:
            return False
        if dst.device != device or src.device != device:
            return False
        if dst.dtype is not dtype or src.dtype is not dtype:
            return False
        if dst.layout != torch.strided or src.layout != torch.strided:
            return False
        if dst.shape != src.shape:
            return False
        if not dst.is_contiguous() or not src.is_contiguous():
            return False
        if dst.is_conj() or src.is_conj() or dst.is_neg() or src.is_neg():
            return False
        if dst._is_zerotensor() or src._is_zerotensor():
            return False
        n = dst.numel()
        # Keep the 32-bit tile arithmetic in the kernels from overflowing:
        # ``start + BLOCK`` reaches ``n + BLOCK`` and ``idx`` peaks at
        # ``start + BLOCK - 1`` (the largest ``_pick_block`` tile is 131072),
        # so ``n`` must leave room for one tile below 2**31.
        if n == 0 or n >= (1 << 31) - 131072:
            return False
        dst_storage = _get_storage_id(dst)
        src_storage = _get_storage_id(src)
        if (
            dst_storage == src_storage
            or dst_storage in reads
            or dst_storage in writes
            or src_storage in writes
        ):
            return False
        reads.add(src_storage)
        writes.add(dst_storage)
        dst_ptrs.append(dst.data_ptr())
        src_ptrs.append(src.data_ptr())
        sizes.append(n)

    launches = []
    for offset in range(0, count, _MAX_DIRECT):
        end = offset + _MAX_DIRECT
        chunk_sizes = sizes[offset:end]
        active = len(chunk_sizes)
        max_n = max(chunk_sizes)
        uniform = min(chunk_sizes) == max_n
        block, num_warps = _pick_block(max_n)
        src_chunk = src_ptrs[offset:end]
        dst_chunk = dst_ptrs[offset:end]
        pad = _MAX_DIRECT - active
        src_args = src_chunk + [src_chunk[0]] * pad
        dst_args = dst_chunk + [dst_chunk[0]] * pad
        if uniform and max_n % block == 0:
            launches.append(
                (
                    "direct",
                    list(dsts[offset:end]),
                    src_args,
                    dst_args,
                    (active, max_n // block),
                    block,
                    num_warps,
                )
            )
        else:
            # Short lists are latency-bound: one masked tile per tensor is
            # faster than several tiny blocks (16 x 257 measured 21.8 us at
            # block 128 against 7.5 us at block 1024).
            if max_n <= 8192:
                block = max(1024, 1 << (max_n - 1).bit_length())
                num_warps = 4 if block <= 1024 else 8
            launches.append(
                (
                    "var",
                    list(dsts[offset:end]),
                    src_args,
                    dst_args,
                    chunk_sizes + [0] * pad,
                    (active, (max_n + block - 1) // block),
                    block,
                    num_warps,
                )
            )

    tl_dt = tl_dtype(dtype)
    for launch in launches:
        if launch[0] == "direct":
            _, chunk_dsts, src_args, dst_args, grid, block, num_warps = launch
            _foreach_copy_direct_kernel[grid](
                *src_args,
                *dst_args,
                tl_dt,
                tl_dt,
                block,
                num_warps=num_warps,
                unroll_num=16,
                buffer_size_limit=8192,
                isCloseMemoryAsync=False,
            )
        else:
            _, chunk_dsts, src_args, dst_args, size_args, grid, block, num_warps = (
                launch
            )
            _foreach_copy_var_kernel[grid](
                *src_args,
                *dst_args,
                *size_args,
                tl_dt,
                block,
                num_warps=num_warps,
                unroll_num=16,
                buffer_size_limit=8192,
                isCloseMemoryAsync=False,
            )
        increment_version(chunk_dsts)
    return True


def _foreach_copy_(self, src, non_blocking=False):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_COPY_")
    if _try_fast(self, src):
        return None
    from flag_gems.ops._foreach_binary import foreach_copy_

    return foreach_copy_(self, src, non_blocking=non_blocking)


__all__ = ["_foreach_copy_"]
