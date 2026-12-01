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

"""XPU override for the out-of-place unary foreach ops.

Covers ``aten::_foreach_abs``, ``_foreach_frac``, ``_foreach_reciprocal`` and
``_foreach_trunc`` -- the four unary rows of the shared executor that had no
XPU override yet.  The in-place ``_foreach_abs_`` already runs through the
direct-pointer kernel in ``_foreach_direct``; its out-of-place sibling, and the
other three, still went through ``foreach_unary``.

The shared executor masks every load and store with a runtime ``idx <
n_elements`` guard and reloads the tensor pointers from a device-side metadata
buffer, so each program pays a scalar global load before it touches data and
the accesses cannot lower to block-DMA.  For a homogeneous float list that is
the whole cost: a 6 x 4096^2 fp16 list measured ~138 ms against ~0.55 ms for the
native op.

Here the list is processed by one unmasked launch with the pointers passed as
scalar kernel arguments (``_select_ptr``), exactly like ``_foreach_sigmoid``.
Everything the fast path cannot express -- mixed dtypes or shapes, non-dense or
overlapping views, sizes that are not a multiple of the block, more than
``MAX_DIRECT`` tensors, integral input where the op promotes -- falls back to
the generic entry point unchanged.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops._foreach_unary import _foreach_abs as _generic_foreach_abs
from flag_gems.ops._foreach_unary import _foreach_frac as _generic_foreach_frac
from flag_gems.ops._foreach_unary import (
    _foreach_reciprocal as _generic_foreach_reciprocal,
)
from flag_gems.ops._foreach_unary import _foreach_trunc as _generic_foreach_trunc
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.foreach import (
    check_tensor_list,
    has_internal_overlap,
    is_flat_addressable,
    tl_dtype,
)
from flag_gems.utils.triton_lang_extension import trunc as _trunc

from ._foreach_direct import MAX_DIRECT, _pick_block, _select_ptr

logger = logging.getLogger(__name__)

_FAST_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

_OP_ABS = 0
_OP_FRAC = 1
_OP_RECIPROCAL = 2
_OP_TRUNC = 3


@triton.jit
def _unary_math(x, OP: tl.constexpr):
    """Per-element math, identical to the generic unary table.

    ``abs`` keeps the native dtype; the other three compute in fp32 and cast
    back, which is what ``frac_``/``reciprocal``/``trunc_`` do.
    """
    if OP == 0:
        return tl.abs(x)
    xf = x.to(tl.float32)
    if OP == 1:
        return (xf - _trunc(xf)).to(x.dtype)
    if OP == 2:
        return (1.0 / xf).to(x.dtype)
    return _trunc(xf).to(x.dtype)


@triton.jit
def _foreach_unary_out_kernel(
    i0,
    i1,
    i2,
    i3,
    i4,
    i5,
    i6,
    i7,
    i8,
    i9,
    i10,
    i11,
    i12,
    i13,
    i14,
    i15,
    o0,
    o1,
    o2,
    o3,
    o4,
    o5,
    o6,
    o7,
    o8,
    o9,
    o10,
    o11,
    o12,
    o13,
    o14,
    o15,
    OP: tl.constexpr,
    DT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One unmasked out-of-place launch over the tensor list.

    Grid is ``(NT, n_elements // BLOCK)`` with no mask anywhere, so the
    accesses stay block-DMA.
    """
    t = tl.program_id(0)
    chunk = tl.program_id(1)
    in_ptr = _select_ptr(
        t, i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11, i12, i13, i14, i15
    ).to(tl.pointer_type(DT))
    out_ptr = _select_ptr(
        t, o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15
    ).to(tl.pointer_type(DT))
    idx = chunk * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(in_ptr + idx)
    tl.store(out_ptr + idx, _unary_math(x, OP))


def _launch(tensors, op):
    """Run the direct kernel and return the output list, or None."""
    first = tensors[0]
    dtype = first.dtype
    if dtype not in _FAST_DTYPES:
        return None
    device = first.device
    n_elements = first.numel()
    if n_elements < 128:
        return None
    for t in tensors:
        if t.dtype != dtype or t.device != device or t.numel() != n_elements:
            return None
        if not is_flat_addressable(t) or has_internal_overlap(t):
            return None
    block, num_warps = _pick_block(n_elements)
    if n_elements % block != 0:
        return None
    outs = [torch.empty_like(t) for t in tensors]
    in_ptrs = [t.data_ptr() for t in tensors]
    in_ptrs += [in_ptrs[0]] * (MAX_DIRECT - len(in_ptrs))
    out_ptrs = [o.data_ptr() for o in outs]
    out_ptrs += [out_ptrs[0]] * (MAX_DIRECT - len(out_ptrs))
    grid = (len(tensors), n_elements // block)
    with torch_device_fn.device(device):
        _foreach_unary_out_kernel[grid](
            *in_ptrs,
            *out_ptrs,
            op,
            tl_dtype(dtype),
            block,
            num_warps=num_warps,
            unroll_num=16,
            buffer_size_limit=8192,
            isCloseMemoryAsync=False,
        )
    return outs


def _try_fast(tensors, op):
    if not tensors or len(tensors) > MAX_DIRECT:
        return None
    return _launch(tensors, op)


def _foreach_abs(self):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_ABS")
    tensors = check_tensor_list(self)
    outs = _try_fast(tensors, _OP_ABS)
    if outs is not None:
        return outs
    return _generic_foreach_abs(tensors)


def _foreach_frac(self):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_FRAC")
    tensors = check_tensor_list(self)
    outs = _try_fast(tensors, _OP_FRAC)
    if outs is not None:
        return outs
    return _generic_foreach_frac(tensors)


def _foreach_reciprocal(self):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_RECIPROCAL")
    tensors = check_tensor_list(self)
    outs = _try_fast(tensors, _OP_RECIPROCAL)
    if outs is not None:
        return outs
    return _generic_foreach_reciprocal(tensors)


def _foreach_trunc(self):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_TRUNC")
    tensors = check_tensor_list(self)
    outs = _try_fast(tensors, _OP_TRUNC)
    if outs is not None:
        return outs
    return _generic_foreach_trunc(tensors)
