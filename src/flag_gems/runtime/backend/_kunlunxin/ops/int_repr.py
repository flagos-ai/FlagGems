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

An aligned interleaved stride-2 view keeps a packed int32-to-int16 fast path.
Other 1-byte layouts that cannot use a flat copy decode their logical byte
addresses from the input strides and extract the codes from complete int32
words. This includes odd-width rows, odd offsets, transposed stepped slices
and caller-provided strided outputs. Wider integer codes use the same logical
address decoding with direct int32 loads. Leading broadcasts of contiguous
byte blocks keep the generic kernel's contiguous byte-read path.

The final one to three storage bytes are copied with bounded contiguous byte
loads into a separate zero-padded word. Neither extraction path reads beyond
the logical storage, and no allocator padding is assumed. Dense flat copies
remain separate.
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
def _int_repr_tail_word_kernel(in_ptr, out_ptr, TAIL_BYTES: tl.constexpr):
    offs = tl.arange(0, 4)
    val = tl.load(in_ptr + offs, mask=offs < TAIL_BYTES, other=0)
    tl.store(out_ptr + offs, val)


@triton.jit
def _int_repr_words_strided_kernel(
    w_ptr,
    tail_ptr,
    out_ptr,
    numel,
    byte_off,
    n0: tl.constexpr,
    n1: tl.constexpr,
    n2: tl.constexpr,
    n3: tl.constexpr,
    n4: tl.constexpr,
    ia0: tl.constexpr,
    ia1: tl.constexpr,
    ia2: tl.constexpr,
    ia3: tl.constexpr,
    ia4: tl.constexpr,
    ob0: tl.constexpr,
    ob1: tl.constexpr,
    ob2: tl.constexpr,
    ob3: tl.constexpr,
    ob4: tl.constexpr,
    FULL_WORDS: tl.constexpr,
    TAIL_BYTES: tl.constexpr,
    BYTE_CODES: tl.constexpr,
    FLAT_OUT: tl.constexpr,
    I64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Decode logical byte addresses using only in-bounds word loads.

    The rank is padded to ``_MAX_RANK`` (5) size-1 / stride-0 slots and the
    index decomposition is unrolled by hand, mirroring the generic strided
    kernel: a ``shape: tl.constexpr`` tuple walked with ``tl.static_range``
    loses constexpr chain analysis and costs 4-10x on this compiler.
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if I64:
        offs = offs.to(tl.int64)
    mask = offs < numel
    rem = offs
    byte = offs * 0 + byte_off
    oidx = offs * 0

    j = rem % n4
    byte += j * ia4
    oidx += j * ob4
    rem = rem // n4

    j = rem % n3
    byte += j * ia3
    oidx += j * ob3
    rem = rem // n3

    j = rem % n2
    byte += j * ia2
    oidx += j * ob2
    rem = rem // n2

    j = rem % n1
    byte += j * ia1
    oidx += j * ob1
    rem = rem // n1

    j = rem % n0
    byte += j * ia0
    oidx += j * ob0

    word_idx = byte // 4
    if FULL_WORDS:
        word = tl.load(w_ptr + word_idx, mask=mask & (word_idx < FULL_WORDS), other=0)
    else:
        word = tl.full((BLOCK,), 0, tl.int32)
    if TAIL_BYTES:
        tail = tl.load(tail_ptr)
        word = tl.where(word_idx < FULL_WORDS, word, tail)
    if BYTE_CODES:
        val = ((word >> (8 * (byte & 3))) & 0xFF).to(tl.uint8)
    else:
        val = word
    if FLAT_OUT:
        tl.store(out_ptr + offs, val, mask=mask)
    else:
        tl.store(out_ptr + oidx, val, mask=mask)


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


def _is_contiguous_broadcast(shape, strides):
    """Whether leading broadcast dimensions repeat a contiguous byte block."""
    expected = 1
    broadcast = False
    for n, s in zip(reversed(shape), reversed(strides)):
        if n <= 1:
            continue
        if s == 0:
            broadcast = True
        elif broadcast or s != expected:
            return False
        else:
            expected *= n
    return broadcast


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

    if (
        in_view.element_size() == 1
        and len(shape) <= _MAX_RANK
        and _is_contiguous_broadcast(shape, stride)
    ):
        # Preserve the contiguous byte-load path for repeated dense blocks.
        dst = (
            out
            if out.is_contiguous()
            else torch.empty(shape, dtype=out_dtype, device=self.device)
        )
        sizes = _padded(_MAX_RANK, shape, 1)
        istrides = _padded(_MAX_RANK, stride, 0)
        dstrides = _padded(_MAX_RANK, dst.stride(), 0)
        grid = (triton.cdiv(numel, _BLOCK),)
        _int_repr_strided_kernel[grid](
            in_view, dst, numel, *sizes, *istrides, *dstrides, BLOCK=_BLOCK
        )
        if dst is not out:
            ostrides = _padded(_MAX_RANK, out.stride(), 0)
            _int_repr_strided_kernel[grid](
                dst, out, numel, *sizes, *dstrides, *ostrides, BLOCK=_BLOCK
            )
        return out

    if not (dense and stride == out.stride()):
        storage = in_view.untyped_storage()
        itemsize = in_view.element_size()
        offset = in_view.storage_offset() * itemsize
        if (
            itemsize == 1
            and _is_stride2_interleaved(shape, stride, numel)
            and offset % 4 == 0
            and out.is_contiguous()
            and out.storage_offset() % 2 == 0
            and offset + 2 * numel <= storage.nbytes()
        ):
            nw = numel // 2
            w32 = torch.empty(0, dtype=torch.int32, device=self.device)
            w32.set_(storage, offset // 4, (nw,), (1,))
            dst16 = torch.empty(0, dtype=torch.int16, device=self.device)
            dst16.set_(out.untyped_storage(), out.storage_offset() // 2, (nw,), (1,))
            _int_repr_stride2_words_kernel[(triton.cdiv(nw, _FLAT_BLOCK),)](
                w32, dst16, nw, BLOCK=_FLAT_BLOCK, num_warps=_FLAT_WARPS
            )
            return out

        nwords, tail_bytes = divmod(storage.nbytes(), 4)
        w32 = torch.empty(0, dtype=torch.int32, device=self.device)
        w32.set_(storage, 0, (nwords,), (1,))
        byte_strides = tuple(s * itemsize for s in stride)
        out_strides = tuple(out.stride())
        flat_out = out.is_contiguous()
        max_byte = offset + sum((n - 1) * bs for n, bs in zip(shape, byte_strides))
        max_out = (
            numel - 1
            if flat_out
            else sum((n - 1) * s for n, s in zip(shape, out_strides))
        )
        tail_word = w32
        if tail_bytes:
            tail_word = torch.empty((1,), dtype=torch.int32, device=self.device)
            tail_dst = torch.empty(0, dtype=torch.uint8, device=self.device)
            tail_dst.set_(tail_word.untyped_storage(), 0, (4,), (1,))
            tail_src = torch.empty(0, dtype=torch.uint8, device=self.device)
            tail_src.set_(storage, 4 * nwords, (tail_bytes,), (1,))
            _int_repr_tail_word_kernel[(1,)](tail_src, tail_dst, TAIL_BYTES=tail_bytes)
        _int_repr_words_strided_kernel[(triton.cdiv(numel, _BLOCK),)](
            w32,
            tail_word,
            out,
            numel,
            offset,
            *_padded(_MAX_RANK, shape, 1),
            *_padded(_MAX_RANK, byte_strides, 0),
            *_padded(_MAX_RANK, out_strides, 0),
            FULL_WORDS=nwords,
            TAIL_BYTES=tail_bytes,
            BYTE_CODES=itemsize == 1,
            FLAT_OUT=flat_out,
            I64=max(max_byte, max_out, numel) >= (1 << 31) - _BLOCK,
            BLOCK=_BLOCK,
        )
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
