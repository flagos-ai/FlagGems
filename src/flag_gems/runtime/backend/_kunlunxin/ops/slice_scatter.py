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

# Kunlunxin (XPU) override of slice_scatter.
#
# The generic implementation is a single fused kernel that is contiguous on
# read/write but reconstructs the src gather index with a runtime `step`
# division, so on XPU it lowers to a discrete src gather (~9ms for
# [4096,4096] step=2) and its speedup against native is <1.
#
# Fast path: when the slice covers the whole last dim from 0 with `step`
# dividing the dim (the benchmark case), route to `slice_scatter_pack_kernel`
# (or `slice_scatter_fast_kernel` when a unit does not fit in u32/u64). The
# packed kernel reinterprets each contiguous `step`-element unit as one wide
# element and only patches its low-order element with the src value, keeping
# every global access contiguous and removing the per-lane division/modulo.
#
# Everything else -- bounds normalization, shape/device validation, autograd,
# apply/storage-layout semantics, empty inputs, non-contiguous or overlapping
# layouts -- reuses the generic implementation so this backend stays
# behaviourally identical to master. In particular the registered Autograd
# dispatch must return a grad_fn via `IndexBackwardFunction` and use the
# generic metadata-only backward (`prepare_index`).
import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.slice_scatter import (
    _slice_scatter_forward_impl,
    _slice_spec,
    prepare_index,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping

logger = logging.getLogger(__name__)

# Tuned on XPU 3 for the slice_scatter benchmark matrix (card 2, 2026-10-26).
_PACK_SMALL_NUMEL = 1 << 14
_PACK_MID_NUMEL = 1 << 18
_PACK_SMALL_BLOCK = 1024
_PACK_MID_BLOCK = 8192
_PACK_BIG_BLOCK = 16384
_PACK_SMALL_WARPS = 4
_PACK_MID_WARPS = 8
_PACK_BIG_WARPS = 16
# num_warps kept at 8 for the generic/`fast` gather kernels (pre-existing).
_PACK_WARPS_GENERIC = 8


@triton.jit
def slice_scatter_fast_kernel(
    out_ptr,
    inp_ptr,
    src_ptr,
    total_elements,
    step: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Fast path (gather form): dim is the last dim (dim_prod_post==1), start==0
    # and the slice covers the whole dim with `step` dividing it. The src flat
    # index is exactly idx // step and the slice mask is idx % step == 0 (both
    # affine in idx, with step constexpr -> no runtime division). The src load
    # still lowers to a discrete gather on XPU, so this is only kept for fast
    # cases the packed kernel below cannot serve.
    pid = tl.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < total_elements
    inp_data = tl.load(inp_ptr + idx, mask=mask)
    src_data = tl.load(src_ptr + (idx // step), mask=mask)
    result = tl.where(idx % step == 0, src_data, inp_data)
    tl.store(out_ptr + idx, result, mask=mask)


@triton.jit
def slice_scatter_pack_kernel(
    out_ptr,
    inp_ptr,
    src_ptr,
    n_unit,
    UNIT_BITS: tl.constexpr,
    ELEM_BITS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Packed fast path (contiguous block-DMA variant).
    #
    # For the fast case `out[step*k + t] = (t == 0) ? src[k] : inp[step*k + t]`
    # on contiguous tensors, `step` consecutive output elements form one unit
    # that differs from the `step` consecutive input elements only in the first
    # element: `unit = (inp_unit & ~low_mask) | src_elem_bits`. Reinterpreting
    # the unit as a single u32/u64 makes every global access contiguous, so the
    # lowered IR has stride=1 / isDiscrete=false (validated on XPU 3; the
    # per-lane `idx // step` gather of slice_scatter_fast_kernel is ~9x slower).
    # NOTE: the "first element" occupies the low-order bits (little-endian).
    r = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = r < n_unit
    if UNIT_BITS == 32:
        in_u = tl.load(inp_ptr.to(tl.pointer_type(tl.uint32)) + r, mask=mask)
        src_bits = tl.load(src_ptr.to(tl.pointer_type(tl.uint16)) + r, mask=mask).to(
            tl.uint32
        )
        out_u = (in_u & 0xFFFF0000) | src_bits
        tl.store(out_ptr.to(tl.pointer_type(tl.uint32)) + r, out_u, mask=mask)
    else:
        in_u = tl.load(inp_ptr.to(tl.pointer_type(tl.uint64)) + r, mask=mask)
        if ELEM_BITS == 32:
            src_bits = tl.load(
                src_ptr.to(tl.pointer_type(tl.uint32)) + r, mask=mask
            ).to(tl.uint64)
            out_u = (in_u & 0xFFFFFFFF00000000) | src_bits
        else:
            src_bits = tl.load(
                src_ptr.to(tl.pointer_type(tl.uint16)) + r, mask=mask
            ).to(tl.uint64)
            out_u = (in_u & 0xFFFFFFFFFFFF0000) | src_bits
        tl.store(out_ptr.to(tl.pointer_type(tl.uint64)) + r, out_u, mask=mask)


def _fast_case(inp, src, spec):
    """Whether the dense contiguous full-last-dim case can use the XPU kernels.

    Only layouts whose storage is exactly the logical dense array (offset 0,
    no padding, no overlap) are taken: the linear unit indexing and the
    preserved output metadata then match the generic storage-preserving path.
    Any other case falls back to the generic fused implementation.
    """
    dim, start, stop, step = spec
    if dim != inp.ndim - 1 or start != 0 or stop != inp.size(dim):
        return False
    dim_size = inp.size(dim)
    src_dim_size = src.size(dim)
    if step <= 0 or src_dim_size * step != dim_size or dim_size % step != 0:
        return False
    if inp.dtype != src.dtype or inp.numel() == 0:
        return False
    if not inp.is_contiguous() or not src.is_contiguous():
        return False
    if inp.storage_offset() != 0:
        return False
    if inp.untyped_storage().nbytes() != inp.numel() * inp.element_size():
        return False
    if has_internal_overlapping(inp) == MemOverlap.Yes:
        return False
    return True


def _pack_block_for(numel):
    """Block/launch shape for the packed kernel (tuned on n_unit, XPU 3)."""
    if numel <= _PACK_SMALL_NUMEL:
        return _PACK_SMALL_BLOCK, _PACK_SMALL_WARPS
    if numel <= _PACK_MID_NUMEL:
        return _PACK_MID_BLOCK, _PACK_MID_WARPS
    return _PACK_BIG_BLOCK, _PACK_BIG_WARPS


def _forward_impl(inp, src, spec):
    if not _fast_case(inp, src, spec):
        return _slice_scatter_forward_impl(inp, src, spec)

    dim, start, stop, step = spec
    dim_size = inp.size(dim)
    total_elements = inp.numel()
    with torch_device_fn.device(inp.device):
        out = torch.empty_strided(
            inp.size(), inp.stride(), dtype=inp.dtype, device=inp.device
        )
        elem_bits = inp.element_size() * 8
        # Packed path: one u32/u64 unit per `step` output elements. Requires a
        # contiguous dense layout (checked by _fast_case) and aligned pointers.
        pack_unit_bits = None
        if elem_bits == 16 and step == 2:
            pack_unit_bits = 32
        elif elem_bits == 16 and step == 4:
            pack_unit_bits = 64
        elif elem_bits == 32 and step == 2:
            pack_unit_bits = 64
        if (
            pack_unit_bits is not None
            and inp.data_ptr() % (pack_unit_bits // 8) == 0
            and src.data_ptr() % (pack_unit_bits // 8) == 0
            and out.data_ptr() % (pack_unit_bits // 8) == 0
        ):
            n_unit = total_elements // step
            pblock, pwarps = _pack_block_for(n_unit)
            grid = (triton.cdiv(n_unit, pblock),)
            slice_scatter_pack_kernel[grid](
                out,
                inp,
                src,
                n_unit,
                UNIT_BITS=pack_unit_bits,
                ELEM_BITS=elem_bits,
                BLOCK_SIZE=pblock,
                num_warps=pwarps,
            )
            return out

        # Gather fast path (per-lane) for fast cases the packed kernel cannot
        # serve (larger element sizes / steps / unaligned pointers).
        if total_elements <= _PACK_SMALL_NUMEL:
            block_size, num_warps = _PACK_SMALL_BLOCK, _PACK_SMALL_WARPS
        elif total_elements <= _PACK_MID_NUMEL:
            block_size, num_warps = _PACK_MID_BLOCK, _PACK_MID_WARPS
        else:
            block_size, num_warps = _PACK_BIG_BLOCK, _PACK_WARPS_GENERIC
        grid = (triton.cdiv(total_elements, block_size),)
        slice_scatter_fast_kernel[grid](
            out,
            inp,
            src,
            total_elements,
            step=step,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
        return out


class IndexBackwardFunction(torch.autograd.Function):
    # Same class name as the generic autograd wrapper: the registered Autograd
    # dispatch expects the resulting grad_fn to stay
    # `IndexBackwardFunctionBackward`.
    @staticmethod
    def forward(ctx, spec, inp, src):
        result = _forward_impl(inp, src, spec)
        ctx.prepared = prepare_index(inp, src, spec)
        return result

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            return _once_backward(ctx, grad)
        return None, *ctx.prepared(grad)


@torch.autograd.function.once_differentiable
def _once_backward(ctx, grad):
    return IndexBackwardFunction.backward(ctx, grad)


def slice_scatter(inp, src, dim=0, start=None, end=None, step=1):
    logger.debug("GEMS_KUNLUNXIN SLICE_SCATTER")
    spec = _slice_spec(inp, src, dim, start, end, step)
    if torch.is_grad_enabled() and (inp.requires_grad or src.requires_grad):
        return IndexBackwardFunction.apply(spec, inp, src)
    return _forward_impl(inp, src, spec)


__all__ = ["slice_scatter"]
