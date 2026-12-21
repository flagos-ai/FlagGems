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
"""Shared implementation pieces for the Kunlunxin (XPU) ``put`` / ``put_``.

Both overrides need the same platform workarounds, so they live here and the
two operator modules stay thin wrappers around them:

* The XPU toolchain cannot assemble the generic kernel's PTX trap (``llc``
  rejects the inline asm) and has no ``__assert_fail`` for ``tl.device_assert``.
  Out-of-range indices are therefore recorded in a small device flag and
  reported from the host as an ``IndexError`` after the launch (the same
  host-side rejection contract native ``aten::put_`` has on this platform).
* Masked discrete stores are mis-lowered once the tile is wider than the
  active lanes, and a masked load's ``other`` is not honoured. Scatter/staging
  loads are clamped and unmasked, and invalid lanes are diverted to a scratch
  buffer instead of being masked out of the store.
* ``tl.atomic_add`` loses updates on duplicate addresses on this backend, so
  ``accumulate=True`` uses the atomics-free winner loop in
  ``_put_accumulate.py``. Narrow integer/bool dtypes are staged through
  int32 Triton kernels.
"""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from ._put_accumulate import put_accumulate_into
from .copy import copy_ as _gems_copy_

# ATen spells dtypes with its own ScalarType names in the `put_` error messages;
# mirror them so the text raised here matches the native op.
_SCALAR_TYPE_NAMES = {
    torch.float16: "Half",
    torch.float32: "Float",
    torch.float64: "Double",
    torch.bfloat16: "BFloat16",
    torch.int8: "Char",
    torch.int16: "Short",
    torch.int32: "Int",
    torch.int64: "Long",
    torch.uint8: "Byte",
    torch.bool: "Bool",
    torch.complex32: "ComplexHalf",
    torch.complex64: "ComplexFloat",
    torch.complex128: "ComplexDouble",
}

# ATen's ``TypeName`` spelling, which is what the ``out=`` dtype check prints
# ("Expected out tensor to have dtype float, but got double instead"). It is a
# different table from ``ScalarType``'s ("Float"/"Double"), and the two really
# do appear in different messages, so both are needed to match native exactly.
_TYPE_NAME_NAMES = {
    torch.float16: "c10::Half",
    torch.float32: "float",
    torch.float64: "double",
    torch.bfloat16: "c10::BFloat16",
    torch.int8: "signed char",
    torch.int16: "short",
    torch.int32: "int",
    torch.int64: "long int",
    torch.uint8: "unsigned char",
    torch.bool: "bool",
    torch.complex32: "c10::complex<c10::Half>",
    torch.complex64: "c10::complex<float>",
    torch.complex128: "c10::complex<double>",
}

# `tl.atomic_add` has no lowering for sub-32-bit types, so the accumulate path for
# these dtypes runs the atomics on an int32 staging buffer and narrows the result
# afterwards. ATen accumulates in the tensor's own dtype and lets it wrap
# (measured: int8 100 + 3*100 -> -112, uint8 200 + 3*100 -> 244, int16
# 30000 + 3*10000 -> -5536); a two's-complement int32 add truncated back to the
# destination width reproduces that wrap exactly. bool saturates instead (logical
# OR), which the narrowing kernel handles by comparing against zero.
_NARROW_ACC_DTYPES = (torch.int8, torch.uint8, torch.int16, torch.bool)

# Dimensions the staging/scatter kernels decode with unrolled scalar arguments.
# `self` is first run through `_collapse_dims`, which folds memory-adjacent
# dimensions together, so a contiguous tensor of *any* rank arrives here as
# rank 1. Only a tensor whose strides stay non-collapsible past this many
# dimensions (a >8-D permuted view) needs the layout-vector loop below.
MAX_UNROLL_RANK = 8

# Reported through a host-side ``IndexError`` once the device flag says an index
# was out of ``[-out_numel, out_numel)``. The wording mirrors the message CPU
# ATen raises for the same rejection; this backend has no device-side assert
# lowering, so the platform's own `aten::put_` also rejects from the host.
_OOB_MESSAGE = (
    "out of range: tried to access an index outside [-numel, numel) "
    "on the written-to tensor"
)


def _scalar_type_name(dtype):
    return _SCALAR_TYPE_NAMES.get(dtype, str(dtype))


def _type_name(dtype):
    return _TYPE_NAME_NAMES.get(dtype, str(dtype))


def _validate_put_args(out, index, source):
    """Mirror the input validation torch performs on ``put``/``put_``/``put.out``.

    Kept separate from the scatter implementation so the ``out=`` overload can
    run it *before* it copies ``self`` into ``out``: native leaves ``out``
    untouched when the arguments are rejected, and copying first would clobber
    a caller-provided buffer on the error path.
    """
    if index.dtype != torch.int64:
        raise RuntimeError(
            "put_(): Expected a long tensor for index, but got "
            + _scalar_type_name(index.dtype)
        )
    if source.dtype != out.dtype:
        raise RuntimeError(
            "put_(): self and source expected to have the same dtype, but got "
            f"self.dtype = {_scalar_type_name(out.dtype)} and "
            f"source.dtype = {_scalar_type_name(source.dtype)}"
        )
    if index.numel() != source.numel():
        raise IndexError(
            "put_(): Expected source and index to have the same number of elements, "
            f"but got source.numel() = {source.numel()}, index.numel() = {index.numel()}"
        )


def _check_same_device(self, index, source, out=None):
    """ATen requires self, index and source (and ``out``) to share one device."""
    for name, tensor in (("index", index), ("source", source)):
        if tensor.device != self.device:
            raise RuntimeError(
                f"Expected all tensors to be on the same device, but got {name} is "
                f"on {tensor.device}, different from other tensors on {self.device} "
                f"(when checking argument in method wrapper_CUDA__put_)"
            )
    if out is not None and out.device != self.device:
        raise RuntimeError(
            f"Expected out tensor to have device {self.device}, but got "
            f"{out.device} instead"
        )


def _reject_complex32(dtype):
    """Match native's rejection of ComplexHalf (no target kernel exists)."""
    if dtype == torch.complex32:
        raise NotImplementedError(
            '"take_put_cpu" not implemented for '
            f"'{_SCALAR_TYPE_NAMES.get(torch.complex32, 'ComplexHalf')}'"
        )


def _raise_if_oob(oob_flag):
    """Surface an out-of-range index recorded by the device check.

    The XPU backend has no device-side assert lowering, so the rejection is
    reported from the host, matching native ``aten::put_`` on this platform.
    Reading the flag drains the stream; that is inherent to turning a device
    range check into a synchronous host exception.
    """
    if oob_flag.item() != 0:
        raise IndexError(_OOB_MESSAGE)


def _oob_check(index_flat, numel, oob_flag):
    """Launch the range check over ``index_flat`` into ``oob_flag``."""
    N = index_flat.numel()
    if N == 0:
        return
    BLOCK_SIZE = 1024
    with torch_device_fn.device(index_flat.device):
        put_oob_check_kernel[(triton.cdiv(N, BLOCK_SIZE),)](
            index_flat, oob_flag, numel, N, BLOCK_SIZE=BLOCK_SIZE
        )


@libentry()
@triton.jit(do_not_specialize=["N", "out_numel"])
def put_oob_check_kernel(index_ptr, oob_ptr, out_numel, N, BLOCK_SIZE: tl.constexpr):
    """Set ``oob_ptr`` when any index falls outside ``[-out_numel, out_numel)``.

    A standalone kernel used by the accumulate paths, where the scatter itself
    is replaced by the winner loop. Loads are clamped and unmasked for the same
    backend reason as the scatter kernel. Only a program that saw a bad lane
    stores into the flag, which is allocated zeroed.
    """
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    raw_index = tl.load(index_ptr + tl.minimum(offsets, N - 1)).to(tl.int64)
    raw_index = tl.where(mask, raw_index, 0)
    cur_index = tl.where(raw_index < 0, raw_index + out_numel, raw_index)
    index_valid = (cur_index >= 0) & (cur_index < out_numel)
    oob = tl.max((mask & (~index_valid)).to(tl.int32)) > 0
    if oob:
        tl.store(oob_ptr, 1)


@libentry()
@triton.jit(do_not_specialize=["N", "out_numel"])
def put_scatter_kernel(
    out_ptr,
    trash_ptr,
    oob_ptr,
    index_ptr,
    source_ptr,
    layout_ptr,
    out_numel,
    N,
    out_shape0,
    out_shape1,
    out_shape2,
    out_shape3,
    out_shape4,
    out_shape5,
    out_shape6,
    out_shape7,
    out_stride0,
    out_stride1,
    out_stride2,
    out_stride3,
    out_stride4,
    out_stride5,
    out_stride6,
    out_stride7,
    RANK: tl.constexpr,
    IS_CONTIGUOUS: tl.constexpr,
    HAS_PRECOMPUTED_OFFSETS: tl.constexpr,
    RANK_DYN: tl.constexpr,
    ELEMS_PER_SLOT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Scatter ``source`` into ``out`` at the flat positions given by ``index``.

    ``index`` addresses the row-major flattening of ``out``, and negative entries
    wrap by ``out_numel``. For a contiguous tensor the flat index is already the
    element offset, so the multi-dimensional decode drops out. Otherwise the
    offset is decoded against the collapsed shape/stride arguments (or the
    layout vector for a rank past ``MAX_UNROLL_RANK``).

    ``ELEMS_PER_SLOT`` is 2 for complex tensors, which are scattered through
    their ``view_as_real`` interleaved (real, imag) pairs because Triton has no
    complex dtype. The shape/stride vectors then still describe the *complex*
    tensor, so the decoded offset is simply doubled.

    Out-of-range indices are recorded in ``oob_ptr`` for the host to raise
    (this backend has no device-side assert lowering); such lanes are skipped
    so a bad index can never write outside ``out``. Loads are clamped and
    unmasked and stores are unmasked (invalid lanes are diverted to
    ``trash_ptr``) because masked discrete stores/loads are mis-lowered on this
    backend at wide tiles.
    """
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    last = N - 1
    raw_index = tl.load(index_ptr + tl.minimum(offsets, last)).to(tl.int64)
    raw_index = tl.where(mask, raw_index, 0)
    # A negative index counts back from the end of the flattened tensor.
    cur_index = tl.where(raw_index < 0, raw_index + out_numel, raw_index)
    index_valid = (cur_index >= 0) & (cur_index < out_numel)
    final_mask = mask & index_valid
    oob = tl.max((mask & (~index_valid)).to(tl.int32)) > 0
    if oob:
        tl.store(oob_ptr, 1)
    # Keep the decoded coordinate in range even for diverted lanes.
    cur_index = tl.where(final_mask, cur_index, 0)

    if HAS_PRECOMPUTED_OFFSETS:
        cur = cur_index
        out_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        for i in tl.static_range(RANK_DYN - 1, -1, -1):
            dim_size = tl.load(layout_ptr + i).to(tl.int64)
            dim_stride = tl.load(layout_ptr + RANK_DYN + i).to(tl.int64)
            out_offsets += (cur % dim_size) * dim_stride
            cur = cur // dim_size
    elif IS_CONTIGUOUS:
        out_offsets = cur_index
    else:
        cur = cur_index
        out_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        if RANK > 7:
            out_offsets += (cur % out_shape7) * out_stride7
            cur = cur // out_shape7
        if RANK > 6:
            out_offsets += (cur % out_shape6) * out_stride6
            cur = cur // out_shape6
        if RANK > 5:
            out_offsets += (cur % out_shape5) * out_stride5
            cur = cur // out_shape5
        if RANK > 4:
            out_offsets += (cur % out_shape4) * out_stride4
            cur = cur // out_shape4
        if RANK > 3:
            out_offsets += (cur % out_shape3) * out_stride3
            cur = cur // out_shape3
        if RANK > 2:
            out_offsets += (cur % out_shape2) * out_stride2
            cur = cur // out_shape2
        if RANK > 1:
            out_offsets += (cur % out_shape1) * out_stride1
            cur = cur // out_shape1
        if RANK > 0:
            out_offsets += cur * out_stride0

    trash_off = tl.arange(0, BLOCK_SIZE)
    src_off = tl.minimum(offsets, last)
    if ELEMS_PER_SLOT == 1:
        value = tl.load(source_ptr + src_off)
        dst = tl.where(final_mask, out_ptr + out_offsets, trash_ptr + trash_off)
        tl.store(dst, value)
    else:
        # Complex: `out_ptr` and `source_ptr` address the real views, so complex
        # element k occupies real slots 2k (real part) and 2k + 1 (imaginary).
        # The trash slots are interleaved per component too, one pair per lane.
        real = tl.load(source_ptr + 2 * src_off)
        imag = tl.load(source_ptr + 2 * src_off + 1)
        real_off = 2 * out_offsets
        trash_real = trash_ptr + 2 * trash_off
        tl.store(tl.where(final_mask, out_ptr + real_off, trash_real), real)
        tl.store(tl.where(final_mask, out_ptr + real_off + 1, trash_real + 1), imag)


def _collapse_dims(shape, stride):
    """Fold memory-adjacent dimensions together, preserving flat-index order.

    ``put``/``put_`` address ``self`` by its flattened (row-major) index, so any
    group of trailing dimensions that is contiguous in memory can be treated as
    one dimension without changing which element a flat index names. This turns
    a contiguous tensor of any rank into rank 1 and keeps the in-kernel decode
    within ``MAX_UNROLL_RANK`` for every realistic layout.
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


def _layout_args(meta):
    """Prepare the shape/stride arguments decoding ``meta``'s flat order."""
    if meta.is_contiguous():
        shape, stride, rank = [meta.numel()], [1], 1
    else:
        shape, stride = _collapse_dims(list(meta.shape), list(meta.stride()))
        rank = len(shape)
    has_precomputed = rank > MAX_UNROLL_RANK
    dyn_rank = rank if has_precomputed else 0
    if has_precomputed:
        # A >MAX_UNROLL_RANK collapsed layout (a heavily permuted high-rank
        # view). Hand the kernel the layout vector (sizes then strides) and let
        # it decode in a loop, so no offsets are computed on the host.
        layout_arg = torch.tensor(shape + stride, dtype=torch.int64, device=meta.device)
    else:
        # Unused on this path; pass `meta` so no allocation happens at all.
        layout_arg = meta
    shape = (shape + [1] * MAX_UNROLL_RANK)[:MAX_UNROLL_RANK]
    stride = (stride + [0] * MAX_UNROLL_RANK)[:MAX_UNROLL_RANK]
    is_contiguous = rank == 1 and stride[0] == 1
    rank_arg = 0 if has_precomputed else rank
    return layout_arg, shape, stride, rank_arg, has_precomputed, dyn_rank, is_contiguous


def _put_block_config(N):
    if N <= 1024:
        return 1024, 1
    elif N <= 8192:
        return 1024, 4
    else:
        return 2048, 8


def _launch_scatter(meta, data, index_flat, source_flat, oob, elems_per_slot):
    """Launch the scatter kernel for ``meta``'s layout and ``data``'s storage.

    ``meta`` and ``data`` differ only for complex tensors, where ``data`` is the
    interleaved real view of ``meta`` and ``source_flat`` is the flattened real
    view of the complex source.
    """
    N = index_flat.numel()
    BLOCK_SIZE, num_warps = _put_block_config(N)
    grid = (triton.cdiv(N, BLOCK_SIZE),)
    (
        layout_arg,
        shape,
        stride,
        rank_arg,
        has_precomputed,
        dyn_rank,
        is_contiguous,
    ) = _layout_args(meta)

    if not has_precomputed:
        # Unused on this path; pass the int64 index tensor as a non-null
        # placeholder (complex `meta` cannot be passed as a pointer).
        layout_arg = index_flat

    # Diverted lanes write here; the values are discarded (see the kernel
    # docstring: masked discrete stores are mis-lowered on this backend).
    trash = torch.empty(
        BLOCK_SIZE * elems_per_slot, dtype=data.dtype, device=data.device
    )

    with torch_device_fn.device(meta.device):
        put_scatter_kernel[grid](
            data,
            trash,
            oob,
            index_flat,
            source_flat,
            layout_arg,
            meta.numel(),
            N,
            *shape,
            *stride,
            RANK=rank_arg,
            IS_CONTIGUOUS=is_contiguous,
            HAS_PRECOMPUTED_OFFSETS=has_precomputed,
            RANK_DYN=dyn_rank,
            ELEMS_PER_SLOT=elems_per_slot,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
        )


def _is_dense(tensor):
    """True when ``tensor`` covers ``[data_ptr, data_ptr + numel)`` exactly.

    A dense tensor may still be non-contiguous (a transpose, say): it permutes the
    same element set without gaps or repeats, so a flat element-wise copy of
    ``numel`` elements reproduces it bit-for-bit and never touches an element
    outside the view.
    """
    if tensor.numel() == 0:
        return True
    strides = tensor.stride()
    if any(stride <= 0 for stride in strides):
        return False
    span = 1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, strides))
    return span == tensor.numel()


def _flat_copy(dst, src):
    """Copy ``src`` into ``dst`` using FlagGems/Triton data movement.

    When both sides are dense with identical strides, a single flat copy of the
    underlying storage suffices (through the vendor block-DMA ``copy_``). Anything
    else goes through the FlagGems ``copy_`` operator, which honours both stride
    sets; complex tensors are copied via their interleaved real views because
    Triton has no complex dtype.
    """
    N = dst.numel()
    if N == 0:
        return dst
    if _is_dense(dst) and _is_dense(src) and dst.stride() == src.stride():
        if dst.is_complex():
            real_dst = torch.view_as_real(dst)
            real_src = torch.view_as_real(src)
            flat_dst = torch.as_strided(
                real_dst, (2 * N,), (1,), storage_offset=real_dst.storage_offset()
            )
            flat_src = torch.as_strided(
                real_src, (2 * N,), (1,), storage_offset=real_src.storage_offset()
            )
        else:
            flat_dst = torch.as_strided(
                dst, (N,), (1,), storage_offset=dst.storage_offset()
            )
            flat_src = torch.as_strided(
                src, (N,), (1,), storage_offset=src.storage_offset()
            )
        _gems_copy_(flat_dst, flat_src)
        return dst

    if dst.is_complex():
        _gems_copy_(torch.view_as_real(dst), torch.view_as_real(src))
    else:
        _gems_copy_(dst, src)
    return dst


def _flatten_operand(t):
    """Contiguous 1-D tensor with ``t``'s elements in row-major flatten order."""
    if t.ndim == 1 and t.is_contiguous():
        return t
    out = torch.empty(t.shape, dtype=t.dtype, device=t.device)
    _flat_copy(out, t)
    return out.reshape(-1)


def _contiguous_copy(t):
    """Copy ``t`` into a fresh row-major contiguous tensor via Triton/DMA."""
    out = torch.empty(t.shape, dtype=t.dtype, device=t.device)
    _flat_copy(out, t)
    return out


def _accumulate_complex(out, index_flat, source_flat, oob):
    """Accumulate complex ``source_flat`` into ``out`` one component at a time.

    ``out`` is accumulated through its interleaved real view: component ``c`` of
    slot ``i`` lives in real slot ``2*i + c``. The winner loop works on a
    contiguous row-major buffer, so a strided ``out`` is copied in and back with
    FlagGems data movement rather than a host tensor op.
    """
    _oob_check(index_flat, out.numel(), oob)
    working = out if out.is_contiguous() else _contiguous_copy(out)
    flat_out = torch.view_as_real(working).reshape(-1)
    flat_src = torch.view_as_real(source_flat).reshape(-1)
    for offset in (0, 1):
        put_accumulate_into(
            flat_out,
            index_flat,
            flat_src,
            slot_scale=2,
            slot_offset=offset,
        )
    if working is not out:
        _flat_copy(out, working)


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


def _stage_to_int32(src, bool_normalize=False):
    """Device-side widen of ``src`` into a contiguous int32 buffer.

    The staging buffer holds ``src``'s values in row-major logical order, which
    is the order ``put``/``put_`` index ``self`` in. ``src`` may be a strided
    view, so the read decodes the flat offset against its real strides -- reading
    it as contiguous storage would pick up the wrong elements.
    """
    out = torch.empty(src.numel(), dtype=torch.int32, device=src.device)
    N = out.numel()
    if N == 0:
        return out
    (
        layout_arg,
        shape,
        stride,
        rank_arg,
        has_precomputed,
        dyn_rank,
        is_contiguous,
    ) = _layout_args(src)
    BLOCK_SIZE = 1024
    with torch_device_fn.device(src.device):
        put_stage_widen_kernel[(triton.cdiv(N, BLOCK_SIZE),)](
            out,
            src,
            layout_arg,
            N,
            *shape,
            *stride,
            TO_BOOL=bool_normalize,
            RANK=rank_arg,
            IS_CONTIGUOUS=is_contiguous,
            HAS_PRECOMPUTED_OFFSETS=has_precomputed,
            RANK_DYN=dyn_rank,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=4,
        )
    return out


def _stage_back(dst, staged, to_bool=False):
    """Device-side narrow of a contiguous int32 ``staged`` back into ``dst``.

    ``staged`` holds ``dst``'s values in row-major logical order, which is the
    order ``put``/``put_`` index ``self`` in -- but ``dst`` itself may be a
    strided view, so the narrowing store decodes the flat offset against ``dst``'s
    real strides (the same layout handling ``_launch_scatter`` uses).
    """
    N = staged.numel()
    if N == 0:
        return dst
    (
        layout_arg,
        shape,
        stride,
        rank_arg,
        has_precomputed,
        dyn_rank,
        is_contiguous,
    ) = _layout_args(dst)
    BLOCK_SIZE = 1024
    with torch_device_fn.device(dst.device):
        put_stage_narrow_kernel[(triton.cdiv(N, BLOCK_SIZE),)](
            dst,
            staged,
            layout_arg,
            N,
            *shape,
            *stride,
            TO_BOOL=to_bool,
            RANK=rank_arg,
            IS_CONTIGUOUS=is_contiguous,
            HAS_PRECOMPUTED_OFFSETS=has_precomputed,
            RANK_DYN=dyn_rank,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=4,
        )
    return dst
