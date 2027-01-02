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

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Dimensions the kernel decodes with unrolled scalar arguments. `self` is first
# run through `_collapse_dims`, which folds memory-adjacent dimensions together,
# so a contiguous tensor of *any* rank arrives here as rank 1. Only a tensor
# whose strides stay non-collapsible past this many dimensions (a >8-D permuted
# view) needs the host-side offset fallback below.
MAX_UNROLL_RANK = 8

# Block size and warp count of the Scatter launch; module constants ease shape tiering and regression sweeps.
_SCATTER_BLOCK_SIZE = 1024
_SCATTER_NUM_WARPS = 4
# Below this many scattered elements a narrower block wins: the launch is then
# split into more programs, so the atomics of an `accumulate=True` call contend
# inside smaller lane groups. Measured on fp16/bf16/fp32 (2k indices, 4k
# elements): block 512 -> 0.055 ms vs block 1024 -> 0.107 ms. From 48k elements
# up the wider block is 2-4% faster, so the tier is a plain element count.
_SCATTER_SMALL_BLOCK_SIZE = 512
_SCATTER_SMALL_N = 8192

# `torch.Tensor.put_` accepts these but Triton has no atomic for them, so
# `accumulate=True` is staged through an int32 buffer. int32 add + narrowing
# cast reproduces native's wraparound exactly (verified against ATen on the
# int8/uint8/int16 min/max boundaries).
_NARROW_INT_DTYPES = (torch.int8, torch.uint8, torch.int16)

# ATen error messages name the *scalar type* ("Int", "Short"), not the Python
# dtype repr ("torch.int32"), so reproduce that spelling verbatim.
_SCALAR_TYPE_NAMES = {
    torch.uint8: "Byte",
    torch.int8: "Char",
    torch.int16: "Short",
    torch.int32: "Int",
    torch.int64: "Long",
    torch.float16: "Half",
    torch.float32: "Float",
    torch.float64: "Double",
    torch.bfloat16: "BFloat16",
    torch.bool: "Bool",
    torch.complex32: "ComplexHalf",
    torch.complex64: "ComplexFloat",
    torch.complex128: "ComplexDouble",
}


def _complex32_kernel_name():
    """ATen's ComplexHalf error names the kernel that refused the call.

    torch_gcu ships no device kernel for complex32 ``put_``, so aten always ends
    up in the CPU kernel and reports ``take_put_cpu`` -- the same name that is
    observed with or without ``ENFLAME_PT_OP_DEBUG_CONFIG=fallback_cpu=all_ops``.
    """
    return "take_put_cpu"


@libentry()
@triton.jit(do_not_specialize=["N"])
def put_stage_widen_kernel(
    dst_ptr,
    src_ptr,
    layout_ptr,
    N,
    src_shape0,
    src_shape1,
    src_shape2,
    src_shape3,
    src_shape4,
    src_shape5,
    src_shape6,
    src_shape7,
    src_stride0,
    src_stride1,
    src_stride2,
    src_stride3,
    src_stride4,
    src_stride5,
    src_stride6,
    src_stride7,
    TO_BOOL: tl.constexpr,
    RANK: tl.constexpr,
    IS_CONTIGUOUS: tl.constexpr,
    HAS_PRECOMPUTED_OFFSETS: tl.constexpr,
    RANK_DYN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Widen ``src`` into an int32 staging buffer holding its row-major order.

    ``dst`` is the row-major flattening of the operand (``N`` elements) and
    ``src`` is that same operand, which may be a strided view: the flat offset
    is decoded against ``src``'s real strides (``_collapse_dims`` output passed
    as the unrolled shape/stride arguments, or the layout vector for a rank past
    ``MAX_UNROLL_RANK``) rather than read as if it were contiguous storage.
    ``bool`` is normalized to 0/1 explicitly rather than relying on the
    element-wise cast.
    """
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    if HAS_PRECOMPUTED_OFFSETS:
        cur = offsets
        src_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        for i in tl.static_range(RANK_DYN - 1, -1, -1):
            dim_size = tl.load(layout_ptr + i).to(tl.int64)
            dim_stride = tl.load(layout_ptr + RANK_DYN + i).to(tl.int64)
            src_offsets += (cur % dim_size) * dim_stride
            cur = cur // dim_size
    elif IS_CONTIGUOUS:
        src_offsets = offsets
    else:
        cur = offsets
        src_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        if RANK > 7:
            src_offsets += (cur % src_shape7) * src_stride7
            cur = cur // src_shape7
        if RANK > 6:
            src_offsets += (cur % src_shape6) * src_stride6
            cur = cur // src_shape6
        if RANK > 5:
            src_offsets += (cur % src_shape5) * src_stride5
            cur = cur // src_shape5
        if RANK > 4:
            src_offsets += (cur % src_shape4) * src_stride4
            cur = cur // src_shape4
        if RANK > 3:
            src_offsets += (cur % src_shape3) * src_stride3
            cur = cur // src_shape3
        if RANK > 2:
            src_offsets += (cur % src_shape2) * src_stride2
            cur = cur // src_shape2
        if RANK > 1:
            src_offsets += (cur % src_shape1) * src_stride1
            cur = cur // src_shape1
        if RANK > 0:
            src_offsets += cur * src_stride0

    value = tl.load(src_ptr + src_offsets, mask=mask, other=0)
    if TO_BOOL:
        value = tl.where(value != 0, 1, 0)
    tl.store(dst_ptr + offsets, value.to(tl.int32), mask=mask)


@libentry()
@triton.jit(do_not_specialize=["N"])
def put_stage_narrow_kernel(
    dst_ptr,
    src_ptr,
    layout_ptr,
    N,
    dst_shape0,
    dst_shape1,
    dst_shape2,
    dst_shape3,
    dst_shape4,
    dst_shape5,
    dst_shape6,
    dst_shape7,
    dst_stride0,
    dst_stride1,
    dst_stride2,
    dst_stride3,
    dst_stride4,
    dst_stride5,
    dst_stride6,
    dst_stride7,
    TO_BOOL: tl.constexpr,
    RANK: tl.constexpr,
    IS_CONTIGUOUS: tl.constexpr,
    HAS_PRECOMPUTED_OFFSETS: tl.constexpr,
    RANK_DYN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Narrow a contiguous int32 accumulator back into the destination dtype.

    ``src`` holds the destination's values in row-major logical order, but
    ``dst`` may be a strided view, so the store decodes the flat offset against
    ``dst``'s real strides -- the same decomposition the scatter uses. A
    truncating store reproduces ATen's two's-complement wrap for int8, uint8
    and int16; ``bool`` saturates instead (``True + True`` is ``True``), so it
    compares against zero rather than keeping the low bit.
    """
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    value = tl.load(src_ptr + offsets, mask=mask, other=0)

    if HAS_PRECOMPUTED_OFFSETS:
        cur = offsets
        dst_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        for i in tl.static_range(RANK_DYN - 1, -1, -1):
            dim_size = tl.load(layout_ptr + i).to(tl.int64)
            dim_stride = tl.load(layout_ptr + RANK_DYN + i).to(tl.int64)
            dst_offsets += (cur % dim_size) * dim_stride
            cur = cur // dim_size
    elif IS_CONTIGUOUS:
        dst_offsets = offsets
    else:
        cur = offsets
        dst_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        if RANK > 7:
            dst_offsets += (cur % dst_shape7) * dst_stride7
            cur = cur // dst_shape7
        if RANK > 6:
            dst_offsets += (cur % dst_shape6) * dst_stride6
            cur = cur // dst_shape6
        if RANK > 5:
            dst_offsets += (cur % dst_shape5) * dst_stride5
            cur = cur // dst_shape5
        if RANK > 4:
            dst_offsets += (cur % dst_shape4) * dst_stride4
            cur = cur // dst_shape4
        if RANK > 3:
            dst_offsets += (cur % dst_shape3) * dst_stride3
            cur = cur // dst_shape3
        if RANK > 2:
            dst_offsets += (cur % dst_shape2) * dst_stride2
            cur = cur // dst_shape2
        if RANK > 1:
            dst_offsets += (cur % dst_shape1) * dst_stride1
            cur = cur // dst_shape1
        if RANK > 0:
            dst_offsets += cur * dst_stride0

    if TO_BOOL:
        tl.store(dst_ptr + dst_offsets, value != 0, mask=mask)
    else:
        tl.store(dst_ptr + dst_offsets, value, mask=mask)


@triton.jit
def _trap_if(cond):
    """Raise a device-side assertion when any index is out of range.

    Uses plain ``tl.device_assert`` instead of vendor inline assembly: the
    PTX/AMDGCN ``trap`` snippets have no lowering on GCU400. Scatter launches
    pass ``debug=True`` so the assert survives ``TRITON_DEBUG=0``; callers
    still mask invalid lanes, so a bad index can never write outside the
    tensor.
    """
    tl.device_assert(cond == 0, "put_(): index out of bounds")


@libentry()
@triton.jit(do_not_specialize=["N", "inp_numel"], debug=True)
def put_kernel(
    inp_ptr,
    index_ptr,
    source_ptr,
    layout_ptr,
    inp_numel,
    N,
    inp_shape0,
    inp_shape1,
    inp_shape2,
    inp_shape3,
    inp_shape4,
    inp_shape5,
    inp_shape6,
    inp_shape7,
    inp_stride0,
    inp_stride1,
    inp_stride2,
    inp_stride3,
    inp_stride4,
    inp_stride5,
    inp_stride6,
    inp_stride7,
    RANK: tl.constexpr,
    IS_ACCUMULATE: tl.constexpr,
    IS_CONTIGUOUS: tl.constexpr,
    HAS_PRECOMPUTED_OFFSETS: tl.constexpr,
    RANK_DYN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    # Load the flat (linear) index into the input tensor, treated as 1-D.
    idx = tl.load(index_ptr + offsets, mask=mask, other=0).to(tl.int64)

    # Negative index counts back from the end of the flattened tensor.
    wrapped = tl.where(idx < 0, idx + inp_numel, idx)

    # Bounds check on the *original* index, matching ATen's CUDA assertion
    # `idx < numel && idx >= -numel`: the valid range is [-inp_numel, inp_numel).
    index_valid = (wrapped >= 0) & (wrapped < inp_numel)
    _trap_if(tl.max((mask & (~index_valid)).to(tl.int32)) > 0)

    # Gate the write on validity as well, so an out-of-range index can never
    # touch memory outside `self`.
    final_mask = mask & index_valid
    # Keep the decoded coordinate in range even for masked-off lanes.
    idx = tl.where(index_valid, wrapped, 0)

    if HAS_PRECOMPUTED_OFFSETS:
        # More collapsed dims than the unrolled signature carries: decode the
        # flat index against the layout vector in a `RANK_DYN`-trip loop. The
        # loop is fully device-side, so the host never computes offsets.
        cur = idx
        inp_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        for i in tl.static_range(RANK_DYN - 1, -1, -1):
            dim_size = tl.load(layout_ptr + i).to(tl.int64)
            dim_stride = tl.load(layout_ptr + RANK_DYN + i).to(tl.int64)
            inp_offsets += (cur % dim_size) * dim_stride
            cur = cur // dim_size
    elif IS_CONTIGUOUS:
        # For a row-major contiguous tensor the flat index is already the
        # element offset, so the multi-dimensional decomposition drops out.
        # This is the common case and avoids the integer divisions below.
        inp_offsets = idx
    else:
        # Convert the flat index to a multi-dimensional coordinate, then to the
        # physical element offset via the input strides. This handles
        # non-contiguous `self` (transposed / sliced / strided views) and, via
        # the storage_offset already baked into `inp_ptr`, views into a larger
        # storage.
        cur = idx
        inp_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        if RANK > 7:
            inp_offsets += (cur % inp_shape7) * inp_stride7
            cur = cur // inp_shape7
        if RANK > 6:
            inp_offsets += (cur % inp_shape6) * inp_stride6
            cur = cur // inp_shape6
        if RANK > 5:
            inp_offsets += (cur % inp_shape5) * inp_stride5
            cur = cur // inp_shape5
        if RANK > 4:
            inp_offsets += (cur % inp_shape4) * inp_stride4
            cur = cur // inp_shape4
        if RANK > 3:
            inp_offsets += (cur % inp_shape3) * inp_stride3
            cur = cur // inp_shape3
        if RANK > 2:
            inp_offsets += (cur % inp_shape2) * inp_stride2
            cur = cur // inp_shape2
        if RANK > 1:
            inp_offsets += (cur % inp_shape1) * inp_stride1
            cur = cur // inp_shape1
        if RANK > 0:
            inp_offsets += cur * inp_stride0

    # `source` is indexed by the same flat position as `index`.
    src_val = tl.load(source_ptr + offsets, mask=final_mask, other=0)

    if IS_ACCUMULATE:
        tl.atomic_add(inp_ptr + inp_offsets, src_val, mask=final_mask, sem="relaxed")
    else:
        tl.store(inp_ptr + inp_offsets, src_val, mask=final_mask)


def _collapse_dims(shape, stride):
    """Fold memory-adjacent dimensions together, preserving flat-index order.

    `put_` addresses `self` by its flattened (row-major) index, so any group of
    trailing dimensions that is contiguous in memory can be treated as one
    dimension without changing which element a flat index names. This turns a
    contiguous tensor of any rank into rank 1 and keeps the in-kernel decode
    within MAX_UNROLL_RANK for every realistic layout.
    """
    new_shape, new_stride = [], []
    for d in reversed(range(len(shape))):
        if shape[d] == 1:
            # A size-1 dimension contributes a constant 0 to the offset.
            continue
        if new_shape and new_stride[-1] * new_shape[-1] == stride[d]:
            new_shape[-1] *= shape[d]
        else:
            new_shape.append(shape[d])
            new_stride.append(stride[d])
    new_shape.reverse()
    new_stride.reverse()
    return new_shape, new_stride


def _is_non_overlapping_and_dense(t):
    """Mirror of `TensorImpl::is_non_overlapping_and_dense()`."""
    if t.is_contiguous():
        return True
    sizes_strides = sorted((s, sz) for sz, s in zip(t.shape, t.stride()) if sz != 1)
    expected = 1
    for stride, size in sizes_strides:
        if stride != expected:
            return False
        expected *= size
    return True


def _has_internal_overlap(t):
    """Mirror of `at::has_internal_overlap()`: MemOverlap::{No,Yes,TooHard}."""
    if _is_non_overlapping_and_dense(t):
        return "no"
    # A zero stride on a dimension of size > 1 aliases the same element.
    for size, stride in zip(t.shape, t.stride()):
        if size > 1 and stride == 0:
            return "yes"
    return "too_hard"


def _overlap_status(a, b):
    """Mirror of `c10::get_overlap_status()`: Full / Partial / No / TooHard."""
    if a is b:
        return "full"
    if a.numel() == 0 or b.numel() == 0:
        return "no"
    if not _is_non_overlapping_and_dense(a) or not _is_non_overlapping_and_dense(b):
        return "too_hard"
    if a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr():
        return "no"
    a_begin, b_begin = a.data_ptr(), b.data_ptr()
    a_end = a_begin + a.numel() * a.element_size()
    b_end = b_begin + b.numel() * b.element_size()
    if a_begin == b_begin and a_end == b_end:
        # Identical byte range: only a matching layout means element-wise identity.
        return "full" if a.stride() == b.stride() else "partial"
    if a_begin < b_end and b_begin < a_end:
        return "partial"
    return "no"


def _assert_no_internal_overlap(t):
    """`at::assert_no_internal_overlap` -- rejects e.g. an expanded `self`."""
    if _has_internal_overlap(t) == "yes":
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to tensor "
            "refers to a single memory location. Please clone() the tensor before "
            "performing the operation."
        )


def _check_and_unalias(written_to, other):
    """Apply ATen's overlap rules to a read-only operand, in a single pass.

    ATen raises for a Full/Partial overlap status but deliberately permits
    `TooHard` (either operand non-dense, e.g. `self=t[::2]`, `source=t[1::2]`),
    where byte ranges interleave without sharing elements. Its element-at-a-time
    CUDA kernel tolerates that; ours would read and write the same bytes
    concurrently and race, so snapshot the operand instead -- the pre-operation
    values are exactly what ATen computes.
    """
    status = _overlap_status(written_to, other)
    if status in ("full", "partial"):
        raise RuntimeError(
            "unsupported operation: some elements of the input tensor and the "
            "written-to tensor refer to a single memory location. Please clone() "
            "the tensor before performing the operation."
        )
    if status == "too_hard":
        return other.clone()
    return other


def _flatten(t):
    """Contiguous 1-D view of `t`, in flattened (row-major) element order."""
    if t.ndim == 1 and t.is_contiguous():
        return t
    return t.contiguous().reshape(-1)


def _launch(inp, index_flat, source_flat, accumulate):
    """Launch `put_kernel` over an already-validated, already-flat triple."""
    N = index_flat.numel()
    inp_numel = inp.numel()

    if inp.is_contiguous():
        # The overwhelmingly common case: the flat index *is* the element
        # offset, so skip dim collapsing entirely and let the kernel skip the
        # decode too. Worth special-casing because at small N this operator is
        # dominated by host-side launch preparation.
        shape, stride, rank = [inp_numel], [1], 1
    else:
        shape, stride = _collapse_dims(list(inp.shape), list(inp.stride()))
        rank = len(shape)

    has_precomputed = rank > MAX_UNROLL_RANK
    dyn_rank = rank if has_precomputed else 0
    if has_precomputed:
        # A >MAX_UNROLL_RANK collapsed layout (a heavily permuted high-rank
        # view). Hand the kernel the layout vector (sizes then strides) and let
        # it decode in a loop, so no offsets are computed on the host and no
        # extra device launches precede the scatter.
        layout_arg = torch.tensor(shape + stride, dtype=torch.int64, device=inp.device)
    else:
        # Unused on this path; pass `inp` so no allocation happens at all.
        layout_arg = inp

    # Pad to exactly MAX_UNROLL_RANK. Truncation only ever applies on the
    # precomputed-offsets path, where these arguments are unused -- padding
    # without truncating would push extra positionals into the constexprs.
    shape = (shape + [1] * MAX_UNROLL_RANK)[:MAX_UNROLL_RANK]
    stride = (stride + [0] * MAX_UNROLL_RANK)[:MAX_UNROLL_RANK]

    # This kernel is a pure scatter: one load and one store per index, no reuse
    # and no cross-lane communication. It is bound by memory latency and, at
    # small N, by launch overhead -- measured block/warp sweeps showed no
    # difference, so keep a single fixed configuration.
    BLOCK_SIZE = (
        _SCATTER_SMALL_BLOCK_SIZE if N <= _SCATTER_SMALL_N else _SCATTER_BLOCK_SIZE
    )
    num_warps = _SCATTER_NUM_WARPS
    grid = (triton.cdiv(N, BLOCK_SIZE),)

    with torch_device_fn.device(inp.device):
        put_kernel[grid](
            inp,
            index_flat,
            source_flat,
            layout_arg,
            inp_numel,
            N,
            *shape,
            *stride,
            RANK=rank if not has_precomputed else 0,
            IS_ACCUMULATE=accumulate,
            IS_CONTIGUOUS=(rank == 1 and stride[0] == 1),
            HAS_PRECOMPUTED_OFFSETS=has_precomputed,
            RANK_DYN=dyn_rank,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
            # Keep tl.device_assert enabled even with TRITON_DEBUG=0; otherwise
            # the out-of-range check is stripped and bad indices are masked.
            debug=True,
        )


def _stage_layout(src):
    """Layout vector + launch geometry decoding ``src``'s flat logical order.

    Shared by the widen and narrow staging kernels: ``put_`` addresses the
    *row-major flattening* of the tensor, so every flat offset has to be turned
    into a real element address with this decomposition whenever the tensor is
    not contiguous.
    """
    N = src.numel()
    if src.is_contiguous():
        shape, stride, rank = [N], [1], 1
    else:
        shape, stride = _collapse_dims(list(src.shape), list(src.stride()))
        rank = len(shape)
    has_precomputed = rank > MAX_UNROLL_RANK
    dyn_rank = rank if has_precomputed else 0
    if has_precomputed:
        layout_arg = torch.tensor(shape + stride, dtype=torch.int64, device=src.device)
    else:
        # Unused on this path; pass `src` so no allocation happens at all.
        layout_arg = src
    shape = (shape + [1] * MAX_UNROLL_RANK)[:MAX_UNROLL_RANK]
    stride = (stride + [0] * MAX_UNROLL_RANK)[:MAX_UNROLL_RANK]
    return layout_arg, shape, stride, rank, has_precomputed, dyn_rank


def _stage_to_int32(src, bool_normalize=False):
    """Device-side widen of ``src`` into a contiguous int32 buffer.

    The staging buffer holds ``src``'s values in row-major logical order, which
    is the order ``put_`` indexes ``self`` in. ``src`` may be a strided view, so
    the read decodes the flat offset against its real strides -- reading it as
    contiguous storage would pick up the wrong elements.
    """
    out = torch.empty(src.numel(), dtype=torch.int32, device=src.device)
    N = out.numel()
    if N == 0:
        return out
    layout_arg, shape, stride, rank, has_precomputed, dyn_rank = _stage_layout(src)
    BLOCK_SIZE = 1024
    put_stage_widen_kernel[(triton.cdiv(N, BLOCK_SIZE),)](
        out,
        src,
        layout_arg,
        N,
        *shape,
        *stride,
        TO_BOOL=bool_normalize,
        RANK=rank if not has_precomputed else 0,
        IS_CONTIGUOUS=(rank == 1 and stride[0] == 1),
        HAS_PRECOMPUTED_OFFSETS=has_precomputed,
        RANK_DYN=dyn_rank,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=4,
    )
    return out


def _stage_back(dst, staged, to_bool=False):
    """Device-side narrow of a contiguous int32 ``staged`` back into ``dst``.

    ``staged`` holds ``dst``'s values in row-major logical order, which is the
    order ``put_`` indexes ``self`` in -- but ``dst`` itself may be a strided
    view, so the narrowing store decodes the flat offset against ``dst``'s real
    strides (the same layout handling ``_launch`` uses for the scatter).
    """
    N = staged.numel()
    if N == 0:
        return dst
    layout_arg, shape, stride, rank, has_precomputed, dyn_rank = _stage_layout(dst)
    BLOCK_SIZE = 1024
    put_stage_narrow_kernel[(triton.cdiv(N, BLOCK_SIZE),)](
        dst,
        staged,
        layout_arg,
        N,
        *shape,
        *stride,
        TO_BOOL=to_bool,
        RANK=rank if not has_precomputed else 0,
        IS_CONTIGUOUS=(rank == 1 and stride[0] == 1),
        HAS_PRECOMPUTED_OFFSETS=has_precomputed,
        RANK_DYN=dyn_rank,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=4,
    )
    return dst


def _put_impl(inp, index, source, accumulate=False):
    inp_numel = inp.numel()

    # Flatten index/source so each program handles one (index, source) pair.
    # `.contiguous()` must come *before* `reshape(-1)`: on an already-1-D
    # strided view (`idx[::2]`) `reshape(-1)` is a no-op that preserves the
    # non-unit stride, and the kernel reads with unit stride -- silently
    # scattering the wrong values. `_flatten` skips both calls when the operand
    # is already a contiguous 1-D tensor, which is the common case.
    index_flat = _flatten(index)
    source_flat = _flatten(source)

    if index_flat.numel() == 0:
        # Nothing to scatter. ATen still validates (above) but performs no write,
        # including when `self` itself is empty.
        return inp

    if inp_numel == 0:
        raise IndexError("put_(): Tried to put elements into an empty tensor")

    dtype = inp.dtype

    if dtype.is_complex:
        # Triton has no complex type. A complex tensor is an interleaved
        # (real, imag) pair, so `view_as_real` gives two strided real views that
        # `put_` can scatter independently -- the flat index of a complex
        # element is the flat index of both its components.
        real_view = torch.view_as_real(inp)
        if real_view.dtype == torch.float64:
            # complex128's fp64 real view has no GCU400 Triton lowering and
            # aborts while compiling. Scatter fp32 staging buffers instead and
            # copy them back into the complex128 tensor afterwards.
            re = real_view[..., 0].contiguous().to(torch.float32)
            im = real_view[..., 1].contiguous().to(torch.float32)
            src_real = torch.view_as_real(source_flat).contiguous().to(torch.float32)
            _launch(re, index_flat, src_real[..., 0].contiguous(), accumulate)
            _launch(im, index_flat, src_real[..., 1].contiguous(), accumulate)
            real_view[..., 0].copy_(re)
            real_view[..., 1].copy_(im)
            return inp
        re, im = real_view[..., 0], real_view[..., 1]
        src_real = torch.view_as_real(source_flat)
        _launch(re, index_flat, src_real[..., 0].contiguous(), accumulate)
        _launch(im, index_flat, src_real[..., 1].contiguous(), accumulate)
        return inp

    if accumulate and dtype in _NARROW_INT_DTYPES:
        # Triton has no atomic_add for int8/uint8/int16 (and none for bool).
        # Accumulate into an int32 staging buffer, then narrow back. Both the
        # widen and the narrow run as Triton kernels: the narrowing store wraps
        # exactly like native's integer accumulate.
        staged = _stage_to_int32(inp)
        _launch(staged, index_flat, _stage_to_int32(source_flat), True)
        _stage_back(inp, staged)
        return inp

    if accumulate and dtype is torch.bool:
        # `accumulate=True` on bool is a logical OR in native (measured: any
        # True source lands as True, an already-True slot stays True). int32
        # atomic_add then a `!= 0` narrow reproduces it without a bool atomic.
        staged = _stage_to_int32(inp, bool_normalize=True)
        _launch(
            staged, index_flat, _stage_to_int32(source_flat, bool_normalize=True), True
        )
        _stage_back(inp, staged, to_bool=True)
        return inp

    _launch(inp, index_flat, source_flat, accumulate)
    return inp


def put_(inp, index, source, accumulate=False):
    logger.debug("GEMS_ENFLAME_GCU400 PUT_")

    # Validation order mirrors ATen: device, then index dtype, then source
    # dtype, then numel, then the memory-overlap checks. Measured against
    # `torch.Tensor.put_` on inputs that violate two rules at once.
    if index.device != inp.device or source.device != inp.device:
        bad, name = (
            (index, "index") if index.device != inp.device else (source, "source")
        )
        raise RuntimeError(
            f"Expected all tensors to be on the same device, but got {name} is "
            f"on {bad.device}, different from other tensors on {inp.device} "
            "(when checking argument in method wrapper_GCU__put_)"
        )
    if index.dtype != torch.int64:
        raise RuntimeError(
            "put_(): Expected a long tensor for index, but got "
            f"{_SCALAR_TYPE_NAMES.get(index.dtype, str(index.dtype))}"
        )
    if source.dtype != inp.dtype:
        raise RuntimeError(
            "put_(): self and source expected to have the same dtype, but got "
            f"self.dtype = {_SCALAR_TYPE_NAMES.get(inp.dtype, str(inp.dtype))} "
            f"and source.dtype = "
            f"{_SCALAR_TYPE_NAMES.get(source.dtype, str(source.dtype))}"
        )
    if index.numel() != source.numel():
        raise IndexError(
            "put_(): Expected source and index to have the same number of elements, "
            f"but got source.numel() = {source.numel()}, index.numel() = {index.numel()}"
        )
    if inp.dtype == torch.complex32:
        # Native GCU `put_` has no ComplexHalf kernel and falls back to the CPU
        # kernel (`take_put_cpu` raises NotImplementedError); Triton cannot
        # represent complex32 either. Reject it explicitly so the failure matches
        # ATen instead of silently routing through the FP16 real-view path.
        raise NotImplementedError(
            f'"{_complex32_kernel_name()}" not implemented for '
            f"'{_SCALAR_TYPE_NAMES.get(torch.complex32, 'ComplexHalf')}'"
        )

    _assert_no_internal_overlap(inp)
    index = _check_and_unalias(inp, index)
    source = _check_and_unalias(inp, source)

    return _put_impl(inp, index, source, accumulate)
