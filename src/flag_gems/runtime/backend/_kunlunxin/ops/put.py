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

from flag_gems.ops.put import (
    _NARROW_ACC_DTYPES,
    _check_same_device,
    _is_dense,
    _put_block_config,
    _scalar_type_name,
    _type_name,
    _validate_put_args,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(do_not_specialize=["N", "out_numel"])
def put_scatter_kernel(
    out_ptr,
    index_ptr,
    source_ptr,
    layout_ptr,
    out_numel,
    N,
    RANK: tl.constexpr,
    IS_ACCUMULATE: tl.constexpr,
    IS_CONTIGUOUS: tl.constexpr,
    ELEMS_PER_SLOT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Scatter ``source`` into ``out`` at the flat positions given by ``index``.

    The XPU backend drops store predicates and has no trap form, so the store is
    unmasked: every lane writes an in-range address, and the lanes past ``N``
    replay flat slot 0 -- same input load, same decoded address, same value --
    an idempotent duplicate of the first lane's write. Out-of-range indices are
    rejected by ``_check_put_bounds`` before the launch.
    """
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # Full tiles take plain vector loads; only the one tile that crosses ``N``
    # needs clamped addresses (a per-lane ``where``/``minimum`` on a contiguous
    # address defeats the XPU vectorizer: measured ~2 GB/s vs ~600 GB/s). Each
    # arm stores, because the XPU lowering rejects an if whose result is a
    # tensor.
    if IS_CONTIGUOUS:
        if (pid + 1) * BLOCK_SIZE <= N:
            _put_scatter_tile(
                out_ptr,
                index_ptr,
                source_ptr,
                layout_ptr,
                out_numel,
                N,
                offsets,
                RANK=RANK,
                IS_ACCUMULATE=IS_ACCUMULATE,
                IS_CONTIGUOUS=True,
                ELEMS_PER_SLOT=ELEMS_PER_SLOT,
                HAS_TAIL=False,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        else:
            _put_scatter_tile(
                out_ptr,
                index_ptr,
                source_ptr,
                layout_ptr,
                out_numel,
                N,
                offsets,
                RANK=RANK,
                IS_ACCUMULATE=IS_ACCUMULATE,
                IS_CONTIGUOUS=True,
                ELEMS_PER_SLOT=ELEMS_PER_SLOT,
                HAS_TAIL=True,
                BLOCK_SIZE=BLOCK_SIZE,
            )
    else:
        # The decode loop inside a runtime branch trips the XPU memory-cache
        # pass; a non-contiguous ``out`` is rare, so always take the clamped
        # path here.
        _put_scatter_tile(
            out_ptr,
            index_ptr,
            source_ptr,
            layout_ptr,
            out_numel,
            N,
            offsets,
            RANK=RANK,
            IS_ACCUMULATE=IS_ACCUMULATE,
            IS_CONTIGUOUS=False,
            ELEMS_PER_SLOT=ELEMS_PER_SLOT,
            HAS_TAIL=True,
            BLOCK_SIZE=BLOCK_SIZE,
        )


@triton.jit
def _put_scatter_tile(
    out_ptr,
    index_ptr,
    source_ptr,
    layout_ptr,
    out_numel,
    N,
    offsets,
    RANK: tl.constexpr,
    IS_ACCUMULATE: tl.constexpr,
    IS_CONTIGUOUS: tl.constexpr,
    ELEMS_PER_SLOT: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Kunlunxin scatter tile. See ``put_scatter_kernel``."""
    # Lanes past ``N`` (only possible when HAS_TAIL) replay flat slot 0, which
    # makes their whole computation identical to the first lane's and their
    # write an idempotent duplicate.
    if HAS_TAIL:
        src_off = tl.where(offsets < N, offsets, 0)
    else:
        src_off = offsets
    raw_index = tl.load(index_ptr + src_off).to(tl.int64)
    # A negative index counts back from the end of the flattened tensor.
    cur_index = tl.where(raw_index < 0, raw_index + out_numel, raw_index)
    in_range = (cur_index >= 0) & (cur_index < out_numel)
    # An out-of-range index is dropped: its address folds to 0, which is in
    # range, and this backend has no device-side trap.
    decode_index = tl.where(in_range, cur_index, 0)

    if IS_CONTIGUOUS:
        out_offsets = decode_index
    else:
        cur = decode_index
        out_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        for i in tl.static_range(RANK - 1, -1, -1):
            dim_size = tl.load(layout_ptr + i).to(tl.int64)
            dim_stride = tl.load(layout_ptr + RANK + i).to(tl.int64)
            out_offsets += (cur % dim_size) * dim_stride
            cur = cur // dim_size

    if ELEMS_PER_SLOT == 1:
        value = tl.load(source_ptr + src_off)
        if IS_ACCUMULATE:
            # An out-of-range index and a tail lane must add nothing.
            if HAS_TAIL:
                addend = tl.where(offsets < N, tl.where(in_range, value, 0), 0)
            else:
                addend = tl.where(in_range, value, 0)
            tl.atomic_add(out_ptr + out_offsets, addend)
        else:
            tl.store(out_ptr + out_offsets, value)
    else:
        # Complex: `out_ptr` and `source_ptr` address the real views, so
        # complex element k occupies real slots 2k (real) and 2k + 1 (imag).
        real = tl.load(source_ptr + 2 * src_off)
        imag = tl.load(source_ptr + 2 * src_off + 1)
        real_off = 2 * out_offsets
        if IS_ACCUMULATE:
            if HAS_TAIL:
                real = tl.where(offsets < N, tl.where(in_range, real, 0), 0)
                imag = tl.where(offsets < N, tl.where(in_range, imag, 0), 0)
            else:
                real = tl.where(in_range, real, 0)
                imag = tl.where(in_range, imag, 0)
            tl.atomic_add(out_ptr + real_off, real)
            tl.atomic_add(out_ptr + real_off + 1, imag)
        else:
            tl.store(out_ptr + real_off, real)
            tl.store(out_ptr + real_off + 1, imag)


@libentry()
@triton.jit(do_not_specialize=["N"])
def put_flat_copy_kernel(dst_ptr, src_ptr, N, BLOCK_SIZE: tl.constexpr):
    """Element-wise copy of ``N`` elements between two identically strided buffers.

    Kunlunxin drops store predicates, so the copy is unmasked and the tail lanes
    re-copy slot 0 (an idempotent duplicate of the first lane's write).
    """
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    safe = tl.where(offsets < N, offsets, 0)
    value = tl.load(src_ptr + safe)
    tl.store(dst_ptr + safe, value)


@libentry()
@triton.jit(do_not_specialize=["N"])
def put_narrow_cast_kernel(
    dst_ptr, src_ptr, N, TO_BOOL: tl.constexpr, BLOCK_SIZE: tl.constexpr
):
    """Narrow a contiguous int32 accumulator back into the destination dtype.

    A truncating store reproduces ATen's two's-complement wrap for int8, uint8 and
    int16. ``bool`` is different: ATen's accumulate saturates (``True + True`` is
    ``True``), whereas truncating an int32 to i1 keeps only the low bit and would
    turn a count of two into ``False``, so bool compares against zero instead.
    Kunlunxin drops store predicates, so the store is unmasked and tail lanes
    re-narrow slot 0 (see ``put_flat_copy_kernel``).
    """
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    safe = tl.where(offsets < N, offsets, 0)
    value = tl.load(src_ptr + safe)
    if TO_BOOL:
        tl.store(dst_ptr + safe, value != 0)
    else:
        tl.store(dst_ptr + safe, value)


def _flat_copy(dst, src):
    """Copy ``src`` into ``dst`` through the Kunlunxin copy kernel."""
    N = dst.numel()
    if N == 0:
        return dst
    if _is_dense(dst) and _is_dense(src) and dst.stride() == src.stride():
        from .copy import copy_

        if src.is_complex():
            copy_(torch.view_as_real(dst), torch.view_as_real(src))
            return dst
        return copy_(dst, src)

    from flag_gems.ops.copy import copy_

    return copy_(dst, src)


@libentry()
@triton.jit(do_not_specialize=["N", "numel"])
def put_wrap_index_kernel(dst_ptr, src_ptr, numel, N, BLOCK_SIZE: tl.constexpr):
    """Write ``index`` with negative entries wrapped by ``numel``.

    The native scatter-add rejects negative indices, while ``put`` wraps them.
    A dedicated launch (instead of a dispatched ``torch.where``, measured at
    ~220 us for 2K elements under the gems pointwise wrapper) keeps the small
    accumulate case inside its launch-overhead budget. Tail lanes replay slot 0,
    an idempotent duplicate of the first lane's write.
    """
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if (pid + 1) * BLOCK_SIZE <= N:
        value = tl.load(src_ptr + offsets)
        tl.store(dst_ptr + offsets, tl.where(value < 0, value + numel, value))
    else:
        safe = tl.where(offsets < N, offsets, 0)
        value = tl.load(src_ptr + safe)
        tl.store(dst_ptr + safe, tl.where(value < 0, value + numel, value))


def _klx_accumulate(meta, data, index, source, elems_per_slot):
    """Wrap flat indices, then use the KLX duplicate-safe indexed reduction."""
    from .index_add import index_add_

    # `index_add_` rejects negative entries, while `put` wraps them by numel.
    # Normalising unconditionally avoids a host round trip to detect them.
    numel = meta.numel()
    wrapped = torch.empty_like(index)
    BLOCK_SIZE = 1024
    with torch_device_fn.device(index.device):
        put_wrap_index_kernel[(triton.cdiv(index.numel(), BLOCK_SIZE),)](
            wrapped,
            index,
            numel,
            index.numel(),
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=4,
        )
    index = wrapped

    if elems_per_slot == 2:
        # Complex: accumulate the interleaved real and imaginary parts
        # separately; the flat index names the same complex element for both.
        for part in (0, 1):
            cur = data[..., part]
            add = source[..., part].contiguous().reshape(-1)
            buf = cur.contiguous().reshape(-1)
            index_add_(buf, 0, index, add)
            cur.copy_(buf.reshape(cur.shape))
        return

    if data.is_contiguous():
        index_add_(data.reshape(-1), 0, index, source)
        return

    # Row-major gather, accumulate, scatter back through the real strides. The
    # native kernel takes a 1-D destination.
    flat = data.contiguous().reshape(-1)
    index_add_(flat, 0, index, source)
    data.copy_(flat.reshape(data.shape))


def _launch_scatter(meta, data, index, source, accumulate, elems_per_slot):
    """Launch the scatter. ``meta`` supplies the layout, ``data`` the storage.

    The two differ only for complex tensors, where ``data`` is the interleaved real
    view of ``meta``.
    """
    if accumulate:
        _klx_accumulate(meta, data, index, source, elems_per_slot)
        return

    N = index.numel()
    BLOCK_SIZE, num_warps = _put_block_config(N)
    grid = (triton.cdiv(N, BLOCK_SIZE),)

    contiguous = meta.is_contiguous()
    if contiguous:
        # The layout vector is dead on the contiguous path; pass `index` as a
        # non-null placeholder so no host-to-device copy happens at all.
        layout_t = index
        rank = 0
    else:
        # Sizes and strides go in one buffer: two separate `torch.tensor(...,
        # device=...)` calls cost ~28 us of host-to-device latency, one costs ~14.
        layout_t = torch.tensor(
            list(meta.shape) + list(meta.stride()),
            dtype=torch.int64,
            device=meta.device,
        )
        rank = meta.ndim

    with torch_device_fn.device(data.device):
        put_scatter_kernel[grid](
            data,
            index,
            source,
            layout_t,
            meta.numel(),
            N,
            RANK=rank,
            IS_ACCUMULATE=accumulate,
            IS_CONTIGUOUS=contiguous,
            ELEMS_PER_SLOT=elems_per_slot,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
        )


def _put_scatter(out, index, source, accumulate):
    """Scatter ``source`` into ``out`` at the flat positions in ``index``."""
    N = index.numel()
    if N == 0:
        return out
    if out.numel() == 0:
        # ATen rejects a write into an empty tensor before it looks at `index`.
        raise IndexError("put_(): Tried to put elements into an empty tensor")

    if out.dtype == torch.complex32:
        # Native KLX has no device kernel for ComplexHalf and dispatches to the
        # CPU implementation, so mirror that error message.
        raise NotImplementedError(
            '"take_put_cpu" not implemented for '
            f"'{_scalar_type_name(torch.complex32)}'"
        )

    if out.dtype == torch.complex64 and not accumulate:
        # Scatter each complex number as one complete 64-bit element.
        _launch_scatter(
            out,
            torch.view_as_real(out).view(torch.int64),
            index,
            torch.view_as_real(source).view(torch.int64),
            False,
            elems_per_slot=1,
        )
    elif out.is_complex():
        # Triton has no complex dtype; scatter the interleaved real views. The
        # complex tensor still supplies shape/stride (see `put_scatter_kernel`).
        _launch_scatter(
            out,
            torch.view_as_real(out),
            index,
            torch.view_as_real(source),
            accumulate,
            elems_per_slot=2,
        )
    elif accumulate and out.dtype in _NARROW_ACC_DTYPES:
        # `tl.atomic_add` has no sub-32-bit lowering: accumulate into a contiguous
        # int32 staging buffer holding `out`'s row-major values, then narrow back.
        row_major = out if out.is_contiguous() else out.contiguous()
        staging = row_major.to(torch.int32)
        _launch_scatter(staging, staging, index, source.to(torch.int32), accumulate, 1)
        narrowed = torch.empty_like(row_major)
        BLOCK_SIZE = 1024
        with torch_device_fn.device(out.device):
            put_narrow_cast_kernel[(triton.cdiv(narrowed.numel(), BLOCK_SIZE),)](
                narrowed,
                staging,
                narrowed.numel(),
                TO_BOOL=out.dtype == torch.bool,
                BLOCK_SIZE=BLOCK_SIZE,
                num_warps=4,
            )
        _flat_copy(out, narrowed)
    else:
        _launch_scatter(out, out, index, source, accumulate, elems_per_slot=1)

    return out


@triton.jit
def _put_bounds_kernel(INDEX, INVALID, N, NUMEL, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = off < N
    # XPU masked loads can still issue the tail address and `other=` is not a
    # dependable cure there; clamp the read and ignore clamped lanes via
    # `valid` so no lane ever dereferences past the index buffer.
    safe = tl.where(valid, off, 0)
    pos = tl.load(INDEX + safe)
    if tl.max((valid & ((pos < -NUMEL) | (pos >= NUMEL))).to(tl.int32), axis=0):
        tl.store(INVALID, 1)


def _check_put_bounds(tensor, index):
    # KLX native put reports a synchronous IndexError. A device-side Triton
    # assert is a no-op on this compiler. Transfer only the validation flag.
    if not index.numel():
        return
    if not tensor.numel():
        raise IndexError("put: index out of range")
    flat = index.contiguous().reshape(-1)
    invalid = torch.zeros((), dtype=torch.int32, device=tensor.device)
    with torch_device_fn.device(tensor.device):
        _put_bounds_kernel[(triton.cdiv(flat.numel(), 1024),)](
            flat, invalid, flat.numel(), tensor.numel(), BLOCK=1024
        )
    if invalid.item():
        raise IndexError("put: index out of range")


def put_impl(out, index, source, accumulate):
    # `index` and `source` are read in row-major flatten order, so flatten them to
    # 1-D contiguous buffers (copying only when they are not already) and the
    # kernel can address them with a plain 0-based offset.
    return _put_scatter(
        out, index.contiguous().reshape(-1), source.contiguous().reshape(-1), accumulate
    )


@libentry()
@triton.jit(do_not_specialize=["N", "K"])
def put_backward_kernel(
    grad_ptr,
    index_ptr,
    grad_self_ptr,
    grad_source_ptr,
    N,
    K,
    WRITE_SELF: tl.constexpr,
    NEED_SOURCE: tl.constexpr,
    ELEMS_PER_SLOT: tl.constexpr,
    GRAD_SHAPE: tl.constexpr,
    GRAD_STRIDES: tl.constexpr,
    GRAD_CONTIGUOUS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Kunlunxin fused gradient of ``put`` for ``self`` and ``source``.

    XPU drops store predicates and can issue tail addresses for masked loads,
    so every lane works on an in-range canonical position: tail lanes replay
    the last valid element of the tile/index, making their stores idempotent
    duplicates of an active lane's write.
    """
    pid = tl.program_id(0)
    tile_start = pid * BLOCK_SIZE
    lanes = tl.arange(0, BLOCK_SIZE)
    offsets = tile_start + lanes

    if WRITE_SELF:
        pos = tl.where(offsets < N, offsets, N - 1)
        if GRAD_CONTIGUOUS:
            grad_offsets = pos
        else:
            remaining = pos
            grad_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
            for dim in tl.static_range(len(GRAD_SHAPE) - 1, -1, -1):
                grad_offsets += (remaining % GRAD_SHAPE[dim]) * GRAD_STRIDES[dim]
                remaining = remaining // GRAD_SHAPE[dim]
        overwritten = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
        for k in range(0, K):
            raw_index = tl.load(index_ptr + k)
            index = tl.where(raw_index < 0, raw_index + N, raw_index)
            overwritten += (pos == index).to(tl.int32)

        is_overwritten = overwritten != 0
        if ELEMS_PER_SLOT == 1:
            grad = tl.load(grad_ptr + grad_offsets)
            grad = tl.where(is_overwritten, 0.0, grad)
            tl.store(grad_self_ptr + pos, grad)
        else:
            real = tl.load(grad_ptr + 2 * grad_offsets)
            imag = tl.load(grad_ptr + 2 * grad_offsets + 1)
            real = tl.where(is_overwritten, 0.0, real)
            imag = tl.where(is_overwritten, 0.0, imag)
            tl.store(grad_self_ptr + 2 * pos, real)
            tl.store(grad_self_ptr + 2 * pos + 1, imag)

    if NEED_SOURCE:
        safe_offsets = tl.where(offsets < K, offsets, K - 1)
        raw_index = tl.load(index_ptr + safe_offsets)
        index = tl.where(raw_index < 0, raw_index + N, raw_index)
        if GRAD_CONTIGUOUS:
            source_grad_offsets = index
        else:
            remaining = index
            source_grad_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
            for dim in tl.static_range(len(GRAD_SHAPE) - 1, -1, -1):
                source_grad_offsets += (remaining % GRAD_SHAPE[dim]) * GRAD_STRIDES[dim]
                remaining = remaining // GRAD_SHAPE[dim]
        if ELEMS_PER_SLOT == 1:
            grad = tl.load(grad_ptr + source_grad_offsets)
            tl.store(grad_source_ptr + safe_offsets, grad)
        else:
            real = tl.load(grad_ptr + 2 * source_grad_offsets)
            imag = tl.load(grad_ptr + 2 * source_grad_offsets + 1)
            tl.store(grad_source_ptr + 2 * safe_offsets, real)
            tl.store(grad_source_ptr + 2 * safe_offsets + 1, imag)


def put_backward(grad_output, index, source_shape, accumulate, needs_input_grad):
    """Fused gradient of ``put`` for ``self`` and ``source``."""
    logger.debug("GEMS_KUNLUNXIN PUT_BACKWARD")
    need_self, need_source = needs_input_grad
    if not need_self and not need_source:
        return None, None

    grad = grad_output
    write_self = need_self and not accumulate
    # ATen passes the upstream self gradient through in accumulate mode.
    grad_self = grad if need_self and accumulate else None
    if write_self:
        grad_self = torch.empty(grad.shape, dtype=grad.dtype, device=grad.device)
    grad_source = (
        torch.empty(source_shape, dtype=grad.dtype, device=grad.device)
        if need_source
        else None
    )
    N = grad.numel()
    K = index.numel()
    work = max(N if write_self else 0, K if need_source else 0)
    if work == 0:
        return grad_self, grad_source

    data = grad
    self_data = grad_self if write_self else grad
    source_data = grad_source if need_source else grad
    elems_per_slot = 1
    grad_strides = tuple(grad.stride())
    grad_contiguous = grad.is_contiguous()
    if grad.is_complex():
        real_dtype = {
            torch.complex32: torch.float16,
            torch.complex64: torch.float32,
            torch.complex128: torch.float64,
        }[grad.dtype]
        data = torch.view_as_real(grad).contiguous().view(real_dtype)
        self_data = (
            torch.view_as_real(grad_self).view(real_dtype) if write_self else data
        )
        source_data = (
            torch.view_as_real(grad_source).view(real_dtype) if need_source else data
        )
        elems_per_slot = 2
        grad_contiguous = True

    index = index.contiguous().reshape(-1)
    # The XPU unroll-control pass rejects this kernel above a 64-element tile.
    block_size = 64
    grid = (triton.cdiv(work, block_size),)
    with torch_device_fn.device(grad.device):
        put_backward_kernel[grid](
            data,
            index,
            self_data,
            source_data,
            N,
            K,
            write_self and N > 0,
            need_source and K > 0,
            elems_per_slot,
            tuple(grad.shape),
            grad_strides,
            grad_contiguous,
            block_size,
            num_warps=4,
        )
    return grad_self, grad_source


def _put_forward(self, index, source, accumulate=False):
    _check_same_device(self, index, source)
    _validate_put_args(self, index, source)
    _check_put_bounds(self, index)

    # `empty_like` mirrors `self`'s layout when `self` is dense and falls back to
    # row-major otherwise, which is exactly what ATen's `put` returns in each case.
    # Writing into this fresh buffer is what keeps `put` from mutating `self`.
    out = torch.empty_like(self)
    _flat_copy(out, self)

    return put_impl(out, index, source, accumulate)


class PutFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, self, index, source, accumulate=False):
        flat_index = index.contiguous().reshape(-1)
        ctx.save_for_backward(flat_index)
        ctx.source_shape = tuple(source.shape)
        ctx.accumulate = accumulate
        return _put_forward(self, index, source, accumulate)

    @staticmethod
    def backward(ctx, grad_output):
        (index,) = ctx.saved_tensors
        grad_self, grad_source = put_backward(
            grad_output,
            index,
            ctx.source_shape,
            ctx.accumulate,
            (ctx.needs_input_grad[0], ctx.needs_input_grad[2]),
        )
        return grad_self, None, grad_source, None


def put(self, index, source, accumulate=False):
    logger.debug("GEMS_KUNLUNXIN PUT")
    if torch.is_grad_enabled() and (self.requires_grad or source.requires_grad):
        return PutFunction.apply(self, index, source, accumulate)
    return _put_forward(self, index, source, accumulate)


def put_out(self, index, source, accumulate=False, *, out=None):
    logger.debug("GEMS_KUNLUNXIN PUT_OUT")

    if out is None:
        return put(self, index, source, accumulate)

    _check_same_device(self, index, source, out)

    # Every validation runs before ``out`` is touched (native leaves a
    # caller-provided buffer untouched on the error path). ATen's ordering is
    # index dtype first, then the out dtype, then the source/numel checks;
    # with several arguments wrong at once, native reports the first one in
    # that sequence, so the order is observable and matched here.
    _validate_put_args(self, index, source)
    if out.dtype != self.dtype:
        raise RuntimeError(
            f"Expected out tensor to have dtype {_type_name(self.dtype)}, "
            f"but got {_type_name(out.dtype)} instead"
        )

    assert (
        has_internal_overlapping(out) != MemOverlap.Yes
    ), "Unsupported operation: trying to inplace write to an internally overlapping tensor."

    _check_put_bounds(self, index)

    # `out` must match `self`; copy self into out first if they are different.
    if out is not self:
        if out.shape != self.shape:
            out = out.resize_as_(self)
        _flat_copy(out, self)

    put_impl(out, index, source, accumulate)
    return out
