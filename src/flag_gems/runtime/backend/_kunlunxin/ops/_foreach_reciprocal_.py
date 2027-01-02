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

"""XPU override for ``aten::_foreach_reciprocal_`` (in-place reciprocal over Tensor[]).

The shared ``foreach_unary`` executor masks every load/store with a runtime
``idx < n_elements`` guard and reloads the tensor pointers from a device-side
metadata buffer, which blocks the block-DMA lowering and adds a scalar global
load per program.  A homogeneous list of float tensors therefore gets one
unmasked 2D-grid launch whose tensor pointers are scalar kernel arguments
(``_select_ptr``), the same recipe as ``_foreach_abs_``/``_foreach_sign_``/
``_foreach_round_``.

The element math is the fp32 SFU ``rsqrt(|x|)^2`` with the sign reapplied,
matching the generic ``_reciprocal_func``; a true fp32 division measured ~1.35x
slower on the memory-bound benchmark shapes.  A bf16 result goes through the
launch-scoped fast bf16 store lowering, which avoids the default per-lane
rounding chain (~1.5x faster than the default store on 16.7M-element tensors).

Everything the fast path cannot express -- non-divisible sizes, fewer than 128
elements, lists longer than ``MAX_DIRECT``, mixed dtypes/shapes, gappy or
overlapping views, integral inputs (which the promoting op rejects in place)
and complex inputs -- falls back to the shared executor unchanged.
"""

import logging

import torch
import triton
import triton.language as tl
import triton.language.extra.xpu.libdevice as xpu
from _kunlunxin.utils.bf16_fast_store import bf16_fast_store
from torch.autograd.graph import increment_version

from flag_gems.utils.foreach import (
    check_tensor_list,
    has_internal_overlap,
    is_flat_addressable,
    tl_dtype,
)

from ._foreach_direct import MAX_DIRECT, _pick_block, _select_ptr
from ._foreach_unary import apply_unary

logger = logging.getLogger(__name__)

_FAST_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@triton.jit
def _reciprocal_fast(x):
    # Reciprocal through the SFU rsqrt: ``rsqrt(|x|)^2`` restores the
    # magnitude and the sign is reapplied afterwards.  The generic executor
    # uses the same identity.
    v = x.to(tl.float32)
    p = xpu.rsqrt(tl.abs(v))
    p = p * p
    return tl.where(v < 0.0, -p, p)


@triton.jit
def _foreach_reciprocal_unmasked_kernel(
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    p8,
    p9,
    p10,
    p11,
    p12,
    p13,
    p14,
    p15,
    DT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One unmasked launch over the tensor list (in-place)."""
    t = tl.program_id(0)
    chunk = tl.program_id(1)
    ptr = _select_ptr(
        t, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15
    ).to(tl.pointer_type(DT))
    idx = chunk * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(ptr + idx)
    tl.store(ptr + idx, _reciprocal_fast(x).to(DT))


def _launch_fast(tensors) -> bool:
    """Run the direct-pointer kernel over a homogeneous ``tensors`` list.

    Returns ``True`` when the fast path ran; ``False`` otherwise (the caller
    falls back to ``foreach_unary``).  The precondition gate mirrors
    ``_foreach_direct._launch_fast``: one device, one fast float dtype,
    dense/flat-addressable, no internal overlap, equal element count, at least
    128 elements and a size divisible by the block.
    """
    if not tensors or len(tensors) > MAX_DIRECT:
        return False
    first = tensors[0]
    dtype = first.dtype
    if dtype not in _FAST_DTYPES:
        return False
    device = first.device
    n_elements = first.numel()
    if n_elements < 128:
        return False
    for t in tensors:
        if t.dtype != dtype or t.device != device or t.numel() != n_elements:
            return False
        if not is_flat_addressable(t):
            return False
        if has_internal_overlap(t):
            return False
    block, num_warps = _pick_block(n_elements)
    if n_elements % block != 0:
        return False
    ptrs = [t.data_ptr() for t in tensors]
    ptrs += [ptrs[0]] * (MAX_DIRECT - len(ptrs))
    grid = (len(tensors), n_elements // block)
    with bf16_fast_store(dtype):
        _foreach_reciprocal_unmasked_kernel[grid](
            *ptrs,
            tl_dtype(dtype),
            block,
            num_warps=num_warps,
            unroll_num=16,
            buffer_size_limit=8192,
            isCloseMemoryAsync=False,
        )
    return True


def _foreach_reciprocal_(self):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_RECIPROCAL_")
    tensors = check_tensor_list(self)
    if _launch_fast(tensors):
        # The Triton kernel writes the storage directly, so the in-place
        # version bump ATen performs has to be applied here (one per tensor).
        for t in tensors:
            increment_version(t)
        # In-place schemas return ``()``; returning the list would make the
        # dispatcher reject the kernel.
        return None
    apply_unary("reciprocal", tensors, inplace=True)
    for t in tensors:
        # The shared executor stages non-flat views through ``copy_``, which
        # already bumps the version; flat tensors are written by the kernel.
        if is_flat_addressable(t):
            increment_version(t)
    return None
