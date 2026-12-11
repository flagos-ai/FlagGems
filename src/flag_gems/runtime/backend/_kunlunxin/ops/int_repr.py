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

"""Kunlunxin override of ``aten::int_repr``.

The generic rank-decomposing strided kernel
(``flag_gems.ops.int_repr._int_repr_strided_kernel``) passes its sizes *and*
strides as ``constexpr``.  For a 1-byte non-dense layout such as
``inp[..., ::2]`` that constant-folds into a fixed-stride, 64-lane ``tl.load``
which the flagtree XPU compiler rejects with::

    llvm_unreachable("Only support I16/FP16/BF16/I32/FP32 in VGather!")

(LoadStoreOpToLLVM.cpp:2012 - 8-bit VGather is unsupported).  All other inputs
(storage-dense layouts, zero-stride ``expand`` views, ``qint32``) take the
generic path unchanged, since dense layouts use the flat copy kernel and i32
gathers are supported.

The replacement strided kernel keeps the *sizes* ``constexpr`` (the modulo and
division operators then fold into multiply-shift sequences) but moves the
*strides* to runtime scalars.  A runtime stride prevents the compiler from
const-folding the address expression into a fixed-stride vectorised gather, so
the load drops onto the general gather path that the XPU backend can lower for
8-bit dtypes.  The output is almost always a freshly allocated contiguous
tensor, so the store stays ``out_ptr + offs`` (``OUT_CONTIG`` fast path); a
caller-supplied non-contiguous ``out`` is served by the general scatter store.

The storage-dense 1-byte cases never reach the strided kernel: a quint8 /
qint8 storage is a dense byte array, so the copy is served by an ``int64``
vector-lane kernel (``_int_repr_vec8_kernel``) that copies eight codes per
lane.  The XPU compiler widens the 8-byte load/store into vector accesses (a
1-byte-per-lane copy reaches only ~0.07 TB/s on a 16M-element span), while an
``int64`` lane with a large ``BLOCK`` saturates at ~1.5 TB/s.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.int_repr import (
    _BLOCK,
    _Q_TO_INT,
    _int_repr_flat_kernel,
    _int_view,
    _is_storage_dense,
    _padded,
    int_repr as _generic_int_repr,
)

logger = logging.getLogger(__name__)

# Rank of the largest decomposed shape.  Matches the generic kernel so the
# same ``_padded`` arrays drive both kernels.
_MAX_RANK = 5

# 1-byte integer dtypes: the only ones the XPU compiler cannot lower a
# fixed-stride vectorised gather for.
_BYTE_DTYPES = (torch.uint8, torch.int8)

# Dense fast path: copy 8 codes per ``int64`` lane.  ``_VEC8_BLOCK`` and
# ``_VEC8_WARPS`` were tuned on a 16M-element quint8 span (BLOCK=16384, 4 warps
# -> ~1.5 TB/s versus ~0.07 TB/s for the 1-byte-per-lane flat kernel).
_VEC8_BLOCK = 16384
_VEC8_WARPS = 4
# Small masked program for the unaligned head and the byte tail of a span.
_TAIL_BLOCK = 16


@triton.jit
def _int_repr_vec8_kernel(in_ptr, out_ptr, n8, BLOCK: tl.constexpr):
    """Bit-exact copy of a dense 1-byte span, 8 bytes per lane.

    The quantized storage of a quint8 / qint8 tensor is a dense byte array, so
    reading it as ``int64`` copies eight codes per lane.  The widened load and
    store are lowered to vector accesses by the XPU backend (the 8-bit
    per-lane variant cannot be widened there), and the large ``BLOCK`` keeps
    the streaming copy near the memory bandwidth ceiling.
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n8
    val = tl.load(in_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, val, mask=mask)


@triton.jit
def _int_repr_byte_tail_kernel(in_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """Copy the unaligned head / byte tail that does not fill an 8-byte lane."""
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    val = tl.load(in_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, val, mask=mask)


@triton.jit
def _int_repr_strided_kernel(
    in_ptr,
    out_ptr,
    numel,
    ia0,
    ia1,
    ia2,
    ia3,
    ia4,
    ob0,
    ob1,
    ob2,
    ob3,
    ob4,
    n0: tl.constexpr,
    n1: tl.constexpr,
    n2: tl.constexpr,
    n3: tl.constexpr,
    n4: tl.constexpr,
    OUT_CONTIG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Copy through arbitrary (possibly zero / non-dense) strides.

    The logical shape is right-padded with size-1 / stride-0 slots so a single
    unrolled decomposition covers every rank, exactly like the generic kernel.
    Sizes are ``constexpr`` (folded divisors); input and output strides are
    runtime scalars so the load/store addresses stay opaque to the compiler and
    no fixed-stride 8-bit VGather can be formed.
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    rem = offs
    iidx = tl.zeros([BLOCK], tl.int32)
    oidx = tl.zeros([BLOCK], tl.int32)

    j = rem % n4
    iidx += j * ia4
    oidx += j * ob4
    rem = rem // n4

    j = rem % n3
    iidx += j * ia3
    oidx += j * ob3
    rem = rem // n3

    j = rem % n2
    iidx += j * ia2
    oidx += j * ob2
    rem = rem // n2

    j = rem % n1
    iidx += j * ia1
    oidx += j * ob1
    rem = rem // n1

    j = rem % n0
    iidx += j * ia0
    oidx += j * ob0

    val = tl.load(in_ptr + iidx, mask=mask)
    if OUT_CONTIG:
        tl.store(out_ptr + offs, val, mask=mask)
    else:
        tl.store(out_ptr + oidx, val, mask=mask)


def _byte_span_alias(tensor, dtype, storage_offset, n):
    """Metadata-only ``set_`` alias of ``tensor``'s storage over ``n`` elements.

    ``storage_offset`` is in units of ``dtype``'s element size.  No device work
    and no payload allocation happen here.
    """
def _byte_span_alias(tensor, dtype, storage_offset, n):
    """Metadata-only ``set_`` alias of ``tensor``'s storage over ``n`` elements.

    ``storage_offset`` is in units of ``dtype``'s element size.  No device work
    and no payload allocation happen here.
    """
    alias = torch.empty(0, dtype=dtype, device=tensor.device)
    alias.set_(tensor.untyped_storage(), storage_offset, (n,), (1,))
    return alias


def _int_repr_view(self, out_dtype):
    """Zero-copy aliasing view of the quantized storage (reference semantics).

    ``Tensor.view(dtype)`` cannot be used here: on the kunlunxin build it
    returns a tensor that is still ``is_quantized`` (the XDNN view quirk), so
    the alias is built with ``set_`` exactly like the vendored
    ``_int_repr_impl`` (quantized_max_pool3d.py), which yields a plain integer
    tensor sharing the quantized storage.
    """
    alias = torch.empty(0, dtype=out_dtype, device=self.device)
    alias.set_(
        self.untyped_storage(),
        self.storage_offset(),
        tuple(self.shape),
        self.stride(),
    )
    return alias


def _int_repr_vec8(self, out, numel):
    """Bit-exact copy of a dense 1-byte span using 8-byte vector lanes.

    ``self`` is a storage-dense quantized tensor with 1-byte codes and ``out``
    a buffer of the same byte count whose own storage is dense over its span.
    Both aliases below are metadata-only reinterprets of the existing storages,
    so no device work is added beyond the kernel launches.
    """
    in_base = self.storage_offset()  # 1-byte element size -> byte offset
    out_base = out.storage_offset()
    n8, tail = divmod(numel, 8)
    if n8:
        iv = _byte_span_alias(self, torch.int64, in_base // 8, n8)
        ov = _byte_span_alias(out, torch.int64, out_base // 8, n8)
        _int_repr_vec8_kernel[(triton.cdiv(n8, _VEC8_BLOCK),)](
            iv, ov, n8, BLOCK=_VEC8_BLOCK, num_warps=_VEC8_WARPS
        )
    if tail:
        ib = _byte_span_alias(self, torch.uint8, in_base + n8 * 8, tail)
        ob = _byte_span_alias(out, torch.uint8, out_base + n8 * 8, tail)
        _int_repr_byte_tail_kernel[(1,)](ib, ob, tail, BLOCK=_TAIL_BLOCK)
    return out


def int_repr(self, out=None):
    """Return the raw integer codes of the affine-quantized tensor ``self``."""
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

    if out is None:
        # The kunlunxin reference ``aten::int_repr`` returns an *aliasing* view
        # of the quantized storage (the vendored ``_int_repr_impl`` in
        # quantized_max_pool3d.py: the integer representation shares the
        # quantized storage, per ATen semantics; XDNN's own kernel raises
        # ``cudaErrorInvalidDeviceFunction`` and poisons the device context).
        # Serving the plain overload with the same zero-copy view matches the
        # reference semantics exactly (O(1) on both sides) instead of paying a
        # full materialising copy that the reference does not perform.
        return _int_repr_view(self, out_dtype)

    # .out overload: write the caller's buffer, so the codes are materialised.
    if not isinstance(out, torch.Tensor) or out.dtype != out_dtype:
        raise RuntimeError(
            "int_repr(): expected out tensor to have dtype "
            f"{out_dtype}, but got "
            f"{getattr(out, 'dtype', type(out).__name__)} instead"
        )
    if out.shape != shape:
        out.resize_(shape)

    # Dense 1-byte spans are copied fastest as 8-byte vector lanes.  This path
    # requires both bases to be 8-byte aligned and a contiguous output buffer;
    # anything else keeps the generic or the vendor strided path.
    if (
        out_dtype in _BYTE_DTYPES
        and dense
        and self.storage_offset() % 8 == 0
        and out.is_contiguous()
        and out.storage_offset() % 8 == 0
    ):
        if numel == 0:
            # Never launch a zero grid: the empty result is already correct.
            return out
        return _int_repr_vec8(self, out, numel)

    # Only the 1-byte non-dense path needs the vendor kernel: the generic
    # constexpr-strided kernel cannot lower the resulting fixed-stride 8-bit
    # VGather on the flagtree XPU backend.  Everything else (dense spans, flat
    # copies, expanded zero-stride views, qint32) is handled by the generic
    # implementation.
    if out_dtype not in _BYTE_DTYPES or dense:
        return _generic_int_repr(self, out)

    in_view = _int_view(self, out_dtype)
    if out is None:
        out = torch.empty(shape, dtype=out_dtype, device=self.device)
    if numel == 0:
        # Never launch a zero grid: one fully masked program is legal and the
        # empty result is already correct.
        _int_repr_flat_kernel[(1,)](in_view, out, 0, BLOCK=_BLOCK)
        return out

    sizes = _padded(_MAX_RANK, shape, 1)
    istrides = _padded(_MAX_RANK, stride, 0)
    ostrides = _padded(_MAX_RANK, out.stride(), 0)
    grid = (triton.cdiv(numel, _BLOCK),)
    _int_repr_strided_kernel[grid](
        in_view,
        out,
        numel,
        *istrides,
        *ostrides,
        *sizes,
        OUT_CONTIG=out.is_contiguous(),
        BLOCK=_BLOCK,
    )
    return out
