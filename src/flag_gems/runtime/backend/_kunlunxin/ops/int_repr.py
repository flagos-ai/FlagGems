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

"""Kunlunxin specialization of ``aten::int_repr`` / ``aten::int_repr.out``.

The generic implementation copies the quantized storage bit-exactly with a flat
kernel for dense spans and a rank-decomposing strided kernel otherwise.  On
Kunlunxin the strided kernel lowers the per-lane address into a vector gather,
and the XPU backend's VGather only accepts I16/FP16/BF16/I32/FP32: for a
1-byte quantized dtype (``quint8`` / ``qint8``) with a non-dense layout whose
innermost stride is a small constant (``inp[..., ::2]``) the compile crashes
with "Only support I16/FP16/BF16/I32/FP32 in VGather!"
(``LoadStoreOpToLLVM.cpp:2056`` UNREACHABLE).

For the interleaved stride-2 layout this override copies through contiguous
int32 words instead: each target element sits at byte ``2k`` of the storage,
which is byte 0 or byte 2 of int32 word ``k // 2``, so a flat 4-byte load plus
two byte extracts reproduces the codes with no discrete 1-byte load at all.
The generic strided kernel stays in use for every other 1-byte non-dense
layout (e.g. an ``expand``ed broadcast view, whose stride-0 reads compile
fine), and all dense layouts / other dtypes keep the generic path unchanged.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.int_repr import (
    _ALIGN_BYTES,
    _BLOCK,
    _HEAD_BLOCK,
    _MAX_RANK,
    _Q_TO_INT,
    _SPLIT_MIN_ELEMS,
    _int_repr_flat_kernel,
    _int_repr_strided_kernel,
    _int_view,
    _is_storage_dense,
    _linear_alias,
    _padded,
)

logger = logging.getLogger(__name__)

__all__ = ["int_repr"]

# Flat-copy launch config.  On this target a wide masked tile with more warps
# roughly halves the copy time vs the generic BLOCK=4096 (measured 0.22ms ->
# 0.06ms for a 2**24-element quint8 copy), which matters because the flat path
# is the one every contiguous quantized tensor takes.
_FLAT_BLOCK = 65536
_FLAT_WARPS = 16


@triton.jit
def _int_repr_i32_copy_kernel(w_in_ptr, w_out_ptr, nwords, BLOCK: tl.constexpr):
    """Flat 4-byte word copy for contiguous 1-byte storage (one load/store per
    4 elements instead of per element; measured at native-copy parity)."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < nwords
    v = tl.load(w_in_ptr + offs, mask=mask)
    tl.store(w_out_ptr + offs, v, mask=mask)


@triton.jit
def _int_repr_stride2_words_kernel(w_ptr, out16_ptr, nwords, BLOCK: tl.constexpr):
    """Interleaved stride-2 1-byte view -> dense bytes.

    Each target element sits at byte ``2k`` of the storage, i.e. bytes 0 and 2
    of int32 word ``k // 2``.  Packing the two bytes into one int16 (``[b0, b2]``)
    and storing it contiguously avoids both the unsupported 1-byte gather and
    the two scalar byte stores of the naive word variant (measured ~0.09 ms vs
    ~26 ms for a 2**23-element copy)."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < nwords
    w = tl.load(w_ptr + offs, mask=mask)
    packed = ((w & 0xFF) | ((w >> 16) << 8)).to(tl.int16)
    tl.store(out16_ptr + offs, packed, mask=mask)


@triton.jit
def _int_repr_u8_words_strided_kernel(
    w_ptr, out_ptr, numel, row_bytes, inner, byte_off, BLOCK: tl.constexpr
):
    """Stride-2 1-byte view -> dense bytes via int32 word extraction.

    Each target element sits at byte ``row * row_bytes + col * 2 + byte_off``
    of the storage; the byte is extracted from the containing int32 word, so no
    1-byte gather is emitted for the odd-width / odd-offset stride-2 views the
    packed words kernel cannot handle."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    byte = (offs // inner) * row_bytes + (offs % inner) * 2 + byte_off
    word = tl.load(w_ptr + byte // 4, mask=mask)
    val = ((word >> (8 * (byte & 3))) & 0xFF).to(tl.uint8)
    tl.store(out_ptr + offs, val, mask=mask)


def _is_stride2_interleaved(shape, strides, numel):
    """True for ``base[..., ::2]``-style views of a contiguous storage.

    The last dimension strides by 2 bytes, every other dimension walks a dense
    span of ``2 * inner`` bytes, and the byte offset is 4-aligned so the words
    line up with the extracted bytes.  The words kernel packs two target
    elements per int16, so an even element count is required regardless of the
    inner dimension's parity (e.g. ``(4, 6, 8, 10)[..., ::2]`` has shape
    ``(4, 6, 8, 5)`` and ``numel == 960``).
    """
    if not shape or strides[-1] != 2:
        return False
    if numel % 2:
        return False
    inner = shape[-1]
    expect = 2 * inner
    # Walk the outer strides from the innermost outwards in their natural
    # order.  Sorting by stride would accept a permuted (transposed) layout
    # whose strides happen to form the same dense span, but the packed kernel
    # reads physical storage order, so a permuted layout would be copied in
    # the wrong (logical) order.
    for n, s in zip(reversed(shape[:-1]), reversed(strides[:-1])):
        if n <= 1:
            continue
        if s != expect:
            return False
        expect *= n
    return True


def _is_stride2(shape, strides):
    """True for ``base[..., ::2]``-style views of a contiguous storage,
    regardless of the base's inner width or the byte offset.

    The last dimension strides by 2 bytes and every outer dimension walks a
    dense span, so a single ``row_bytes`` stride describes the whole outer
    region for the word-extraction kernel.
    """
    if not shape or strides[-1] != 2:
        return False
    for i in range(len(shape) - 2):
        if strides[i] != strides[i + 1] * shape[i + 1]:
            return False
    return True


def int_repr(self, out=None):
    """Return the raw integer codes of the affine-quantized tensor ``self``.

    Implements both ``aten::int_repr(Tensor self) -> Tensor`` and
    ``aten::int_repr.out(Tensor self, *, Tensor(a!) out) -> Tensor(a!)``.
    """
    logger.debug("GEMS_KUNLUNXIN INT_REPR")
    if not isinstance(self, torch.Tensor):
        raise TypeError(
            "int_repr(): argument 'self' must be a Tensor, not "
            f"{type(self).__name__}"
        )
    if not self.is_quantized:
        raise RuntimeError(
            f"int_repr(): expected a quantized tensor, got dtype {self.dtype}"
        )
    out_dtype = _Q_TO_INT.get(self.dtype)
    if out_dtype is None:
        raise RuntimeError(f"int_repr(): unsupported quantized dtype {self.dtype}")

    shape = self.shape
    numel = self.numel()
    stride = self.stride()
    dense = _is_storage_dense(numel, shape, stride)
    in_view = _int_view(self, out_dtype)

    # XPU VGather has no 1-byte support: a discrete i8/u8 gather crashes the
    # compiler.  A stride-2 view of a contiguous storage is copied through
    # int32 word loads plus byte extraction instead.
    if (
        in_view.element_size() == 1
        and not dense
        and not in_view.is_contiguous()
        and _is_stride2(shape, stride)
        and (out is None or isinstance(out, torch.Tensor))
    ):
        inner = shape[-1]
        row_bytes = stride[-2] if len(shape) >= 2 else 0
        byte_off = self.storage_offset() % 4
        storage = self.untyped_storage()
        # Byte of the last element relative to the storage offset; the word
        # read is word-aligned and the allocator pads, so the up-to-3-byte
        # over-read stays in bounds.
        last_byte = (numel - 1) // inner * row_bytes + (numel - 1) % inner * 2
        if self.storage_offset() + last_byte < storage.size():
            strided_out = False
            if out is None:
                out = torch.empty(shape, dtype=out_dtype, device=self.device)
            else:
                if out.dtype != out_dtype:
                    raise RuntimeError(
                        "int_repr(): expected out tensor to have dtype "
                        f"{out_dtype}, but got "
                        f"{getattr(out, 'dtype', type(out).__name__)} instead"
                    )
                if out.shape != shape:
                    out.resize_(shape)
                strided_out = not out.is_contiguous()
            if numel:
                nwords = (last_byte + byte_off) // 4 + 1
                nwords = min(nwords, storage.size() // 4 - self.storage_offset() // 4)
                w32 = torch.empty(0, dtype=torch.int32, device=self.device)
                w32.set_(
                    storage,
                    self.storage_offset() // 4,
                    (nwords,),
                    (1,),
                )
                dst = (
                    torch.empty(shape, dtype=out_dtype, device=self.device)
                    if strided_out
                    else out
                )
                if (
                    _is_stride2_interleaved(shape, stride, numel)
                    and byte_off == 0
                    and (dst.storage_offset() * dst.element_size()) % 2 == 0
                ):
                    # Aligned even-width case: pack two bytes per int16.
                    nw = numel // 2
                    dst16 = torch.empty(0, dtype=torch.int16, device=self.device)
                    dst16.set_(
                        dst.untyped_storage(),
                        (dst.storage_offset() * dst.element_size()) // 2,
                        (nw,),
                        (1,),
                    )
                    _int_repr_stride2_words_kernel[(triton.cdiv(nw, _FLAT_BLOCK),)](
                        w32, dst16, nw, BLOCK=_FLAT_BLOCK, num_warps=_FLAT_WARPS
                    )
                else:
                    # Odd-width / odd-offset case: decode each byte address.
                    dst8 = torch.empty(0, dtype=torch.uint8, device=self.device)
                    dst8.set_(
                        dst.untyped_storage(),
                        dst.storage_offset() * dst.element_size(),
                        (numel,),
                        (1,),
                    )
                    _int_repr_u8_words_strided_kernel[
                        (triton.cdiv(numel, _FLAT_BLOCK),)
                    ](
                        w32,
                        dst8,
                        numel,
                        row_bytes,
                        inner,
                        byte_off,
                        BLOCK=_FLAT_BLOCK,
                        num_warps=_FLAT_WARPS,
                    )
                if strided_out:
                    # Copy the extracted codes into the strided out buffer; the
                    # read is contiguous (the temp) so no 1-byte gather runs.
                    sizes = _padded(_MAX_RANK, shape, 1)
                    istrides = _padded(_MAX_RANK, dst.stride(), 0)
                    ostrides = _padded(_MAX_RANK, out.stride(), 0)
                    _int_repr_strided_kernel[(triton.cdiv(numel, _BLOCK),)](
                        dst, out, numel, *sizes, *istrides, *ostrides, BLOCK=_BLOCK
                    )
            return out

    if out is None:
        if dense:
            # Same strides as the input: element offsets from each data_ptr()
            # are then the same linear span, so the copy is one flat pass.
            out = torch.empty_strided(
                shape, stride, dtype=out_dtype, device=self.device
            )
        else:
            out = torch.empty(shape, dtype=out_dtype, device=self.device)
    else:
        if not isinstance(out, torch.Tensor) or out.dtype != out_dtype:
            raise RuntimeError(
                "int_repr(): expected out tensor to have dtype "
                f"{out_dtype}, but got "
                f"{getattr(out, 'dtype', type(out).__name__)} instead"
            )
        if out.shape != shape:
            out.resize_(shape)

    if numel == 0:
        # Never launch a zero grid: one fully masked program is legal and the
        # empty result is already correct.
        _int_repr_flat_kernel[(1,)](in_view, out, 0, BLOCK=_FLAT_BLOCK)
        return out

    if dense and stride == out.stride():
        # 1-byte contiguous copies move four elements per int32 word (one
        # load/store instead of four); measured at native-copy parity.  Only
        # dense inputs qualify: a non-dense layout (e.g. a stride-2 view) with
        # a caller-provided out of the same strides would read/write the gaps
        # instead of the strided elements.
        if (
            in_view.element_size() == 1
            and numel % 4 == 0
            and in_view.storage_offset() % 4 == 0
            and out.storage_offset() % 4 == 0
        ):
            nwords = numel // 4
            win = torch.empty(0, dtype=torch.int32, device=self.device)
            win.set_(
                in_view.untyped_storage(),
                in_view.storage_offset() // 4,
                (nwords,),
                (1,),
            )
            wout = torch.empty(0, dtype=torch.int32, device=self.device)
            wout.set_(out.untyped_storage(), out.storage_offset() // 4, (nwords,), (1,))
            _int_repr_i32_copy_kernel[(triton.cdiv(nwords, _FLAT_BLOCK),)](
                win, wout, nwords, BLOCK=_FLAT_BLOCK, num_warps=_FLAT_WARPS
            )
            return out
        # The kernel copies from in_view; base the split decision on its
        # offset (for a fresh alias this equals self's, otherwise it is 0).
        base = in_view.storage_offset()
        misalign = (base * out.element_size()) % _ALIGN_BYTES
        if misalign == 0 or numel < _SPLIT_MIN_ELEMS:
            _int_repr_flat_kernel[(triton.cdiv(numel, _FLAT_BLOCK),)](
                in_view, out, numel, BLOCK=_FLAT_BLOCK, num_warps=_FLAT_WARPS
            )
        else:
            itemsize = out.element_size()
            head = min(numel, (_ALIGN_BYTES - misalign) // itemsize)
            rest = numel - head
            # The bulk kernel is launched with BLOCK=_FLAT_BLOCK and a grid of
            # bulk // _FLAT_BLOCK, so the bulk length must round down on the
            # same multiple as its grid; otherwise a gap between the covered
            # span and the tail is never copied.
            bulk = rest - rest % _FLAT_BLOCK
            if head:
                _int_repr_flat_kernel[(1,)](in_view, out, head, BLOCK=_HEAD_BLOCK)
            if bulk:
                # Shifted aliases keep the bulk base 16-byte aligned while the
                # kernel address expression remains base + arange.
                _int_repr_flat_kernel[(bulk // _FLAT_BLOCK,)](
                    _linear_alias(in_view, out_dtype, head),
                    _linear_alias(out, out_dtype, head),
                    bulk,
                    BLOCK=_FLAT_BLOCK,
                    num_warps=_FLAT_WARPS,
                )
            if rest - bulk:
                _int_repr_flat_kernel[(1,)](
                    _linear_alias(in_view, out_dtype, head + bulk),
                    _linear_alias(out, out_dtype, head + bulk),
                    rest - bulk,
                    BLOCK=_FLAT_BLOCK,
                    num_warps=_FLAT_WARPS,
                )
        return out

    sizes = _padded(_MAX_RANK, shape, 1)
    istrides = _padded(_MAX_RANK, stride, 0)
    ostrides = _padded(_MAX_RANK, out.stride(), 0)
    grid = (triton.cdiv(numel, _BLOCK),)
    _int_repr_strided_kernel[grid](
        in_view, out, numel, *sizes, *istrides, *ostrides, BLOCK=_BLOCK
    )
    return out
