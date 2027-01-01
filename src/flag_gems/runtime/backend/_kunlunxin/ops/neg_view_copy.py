# Copyright 2026 The FlagOS Contributors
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

"""Kunlunxin implementation of ``aten::neg_view_copy(.out)``.

``neg_view_copy(self)`` returns a fresh contiguous tensor holding ``-self``;
the ``.out`` overload writes into the caller buffer and returns that object.
The result participates in autograd like the native op:
``d(-x)/dx == -grad_out``.

Pure streaming elementwise map: memory-bandwidth bound, one kernel launch,
masked tail.  Negation is exact for every dtype:
  * integers -> two's-complement wrap in the native type (no widening);
  * floats   -> integer sign-bit XOR on an integer view of the buffers, which
                is the true IEEE sign flip for +-0.0, inf, NaN and denormals.
Arithmetic ``v * -1.0`` is deliberately NOT used for floats: on this backend
bfloat16 loses the sign of zero, and an in-kernel ``bf16 <-> int16`` bitcast
fails to compile in the TritonXPUDtypeConvert pass with Triton's int16 XOR
promoting the mask to int32.

For contiguous float tensors the buffers are reinterpreted as their widest
integer word (fp16/bf16 -> one int32 holding two independent lanes) so the hot
kernel is integer-only and moves twice the bytes per launched program.  The
hot path uses large tiles: 1024 words for small tensors and 65536 words with
16 warps for large ones.  Non-contiguous float tensors reinterpret the pointer
inside the kernel (host ``Tensor.view(dtype)`` needs a contiguous last
dimension) and share a jointly-collapsed path of up to 8 dimensions.
"""

import logging
import warnings

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Element-wise op selected in the kernels.
_OP_COPY = 0  # y = x            (source carries a lazy neg flag)
_OP_NEG = 1  # y = -x           (integer dtypes)
_OP_XOR = 2  # y = x ^ MASK     (float dtypes, on an integer view)

# dtype -> (elements per word, sign mask on the word, use 64-bit words).
_WORD_VIEW = {
    torch.float32: (1, -2147483648, 0),  # 0x80000000
    torch.float64: (1, -9223372036854775808, 1),  # 0x8000000000000000
    torch.float16: (2, -2147450880, 0),  # 0x80008000
    torch.bfloat16: (2, -2147450880, 0),  # 0x80008000
}

# dtype -> (element integer view, sign mask on the element).
_ELEM_VIEW = {
    torch.float16: (torch.int16, -32768),  # 0x8000
    torch.bfloat16: (torch.int16, -32768),  # 0x8000
    torch.float32: (torch.int32, -2147483648),
    torch.float64: (torch.int64, -9223372036854775808),
}

# dtype -> (in-kernel pointer reinterpret kind, sign mask on the element).
# The strided path cannot use a host ``Tensor.view(dtype)`` (that requires a
# contiguous last dimension), so it reinterprets the pointer inside the kernel
# instead: 1 -> int16, 2 -> int32, 3 -> int64.
_ELEM_KIND = {
    torch.float16: (1, -32768),  # 0x8000
    torch.bfloat16: (1, -32768),  # 0x8000
    torch.float32: (2, -2147483648),  # 0x80000000
    torch.float64: (3, -9223372036854775808),  # 0x8000000000000000
}

_SUPPORTED = frozenset(
    (
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    )
)

# Element-granularity geometry.  Validated numerically: the 16-bit integer XOR
# path is miscompiled at BLOCK >= 2048 on this target, so it stays pinned.
_BLOCK = 1024
_WARPS = 4

# Word-granularity geometry (validated bit-exact for BLOCK 1024..32768).
_W_SMALL_MAX = 1 << 16
_W_SMALL_BLOCK, _W_SMALL_WARPS = 1024, 4
_W_LARGE_BLOCK, _W_LARGE_WARPS = 65536, 16


# --------------------------------------------------------------------------- #
# Hot path: contiguous, integer words.
# --------------------------------------------------------------------------- #
@triton.jit
def _neg_word_kernel(
    in_ptr, out_ptr, nw, MASK: tl.constexpr, WIDE: tl.constexpr, BLOCK: tl.constexpr
):
    # Reinterpret the float buffers as integers inside the kernel so the host
    # does no per-call Tensor.view(dtype); the cast is address-preserving, so
    # for 16-bit dtypes one int32 word covers two independent lanes.
    if WIDE:
        ip = in_ptr.to(tl.pointer_type(tl.int64))
        op = out_ptr.to(tl.pointer_type(tl.int64))
    else:
        ip = in_ptr.to(tl.pointer_type(tl.int32))
        op = out_ptr.to(tl.pointer_type(tl.int32))
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK), BLOCK)
    m = offs < nw
    x = tl.load(ip + offs, mask=m)
    tl.store(op + offs, x ^ MASK, mask=m)


# --------------------------------------------------------------------------- #
# Element-granularity contiguous kernel (odd tails, integers, lazy-neg copy).
# --------------------------------------------------------------------------- #
@triton.jit
def _neg_flat_kernel(
    in_ptr, out_ptr, n, OP: tl.constexpr, MASK: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK), BLOCK)
    lo = offs < n
    x = tl.load(in_ptr + offs, mask=lo)
    if OP == 0:
        y = x
    elif OP == 1:
        y = -x
    else:
        y = x ^ MASK
    tl.store(out_ptr + offs, y, mask=lo)


# --------------------------------------------------------------------------- #
# Generic strided path: up to 8 jointly-collapsed logical dimensions.
#   linear = ((((i0*s1 + i1)*s2 + i2)*s3 + i3)*s4 + i4)... + i7
#   (i7 innermost / fastest)
# Unused dimensions are padded at the front with size 1 / stride 0, and the
# kernel reinterprets the pointer for the float sign-bit XOR path, so no host
# ``Tensor.view(dtype)`` is needed for non-contiguous tensors.
# --------------------------------------------------------------------------- #
@triton.jit
def _neg_nd_kernel(
    in_ptr,
    out_ptr,
    n,
    s7,
    s6,
    s5,
    s4,
    s3,
    s2,
    s1,
    a0,
    a1,
    a2,
    a3,
    a4,
    a5,
    a6,
    a7,
    b0,
    b1,
    b2,
    b3,
    b4,
    b5,
    b6,
    b7,
    OP: tl.constexpr,
    MASK: tl.constexpr,
    KIND: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    lo = offs < n

    # C-order decomposition, innermost dimension first.  For padded slots the
    # size is 1, so the quotient/remainder pair is a no-op.
    rest = offs
    i7 = rest % s7
    rest = rest // s7
    i6 = rest % s6
    rest = rest // s6
    i5 = rest % s5
    rest = rest // s5
    i4 = rest % s4
    rest = rest // s4
    i3 = rest % s3
    rest = rest // s3
    i2 = rest % s2
    rest = rest // s2
    i1 = rest % s1
    i0 = rest // s1

    in_off = (
        i0 * a0 + i1 * a1 + i2 * a2 + i3 * a3 + i4 * a4 + i5 * a5 + i6 * a6 + i7 * a7
    )
    out_off = (
        i0 * b0 + i1 * b1 + i2 * b2 + i3 * b3 + i4 * b4 + i5 * b5 + i6 * b6 + i7 * b7
    )

    if KIND == 1:
        ip = in_ptr.to(tl.pointer_type(tl.int16))
        op = out_ptr.to(tl.pointer_type(tl.int16))
        x = tl.load(ip + in_off, mask=lo)
        tl.store(op + out_off, x ^ MASK, mask=lo)
    elif KIND == 2:
        ip = in_ptr.to(tl.pointer_type(tl.int32))
        op = out_ptr.to(tl.pointer_type(tl.int32))
        x = tl.load(ip + in_off, mask=lo)
        tl.store(op + out_off, x ^ MASK, mask=lo)
    elif KIND == 3:
        ip = in_ptr.to(tl.pointer_type(tl.int64))
        op = out_ptr.to(tl.pointer_type(tl.int64))
        x = tl.load(ip + in_off, mask=lo)
        tl.store(op + out_off, x ^ MASK, mask=lo)
    else:
        x = tl.load(in_ptr + in_off, mask=lo)
        if OP == 0:
            y = x
        elif OP == 1:
            y = -x
        else:
            y = x ^ MASK
        tl.store(out_ptr + out_off, y, mask=lo)


def _collapse_joint(shape, istrides, ostrides):
    """Drop size-1 dims, then merge adjacent dims contiguous in both tensors."""
    dims = []
    for sz, a, b in zip(shape, istrides, ostrides):
        sz = int(sz)
        if sz == 1:
            continue
        dims.append((sz, int(a), int(b)))
    merged = []
    for sz, a, b in dims:
        if merged:
            psz, pa, pb = merged[-1]
            if pa == a * sz and pb == b * sz:
                merged[-1] = (psz * sz, a, b)
                continue
        merged.append((sz, a, b))
    return merged


def _run_elem(in_arg, out_arg, mask, op, kind=0):
    """Element-granularity launch; also the strided and odd-tail path."""
    n = in_arg.numel()
    if n == 0:
        return
    if kind == 0 and in_arg.is_contiguous() and out_arg.is_contiguous():
        grid = (max(1, triton.cdiv(n, _BLOCK)),)
        _neg_flat_kernel[grid](
            in_arg, out_arg, n, OP=op, MASK=mask, BLOCK=_BLOCK, num_warps=_WARPS
        )
        return

    dims = _collapse_joint(in_arg.shape, in_arg.stride(), out_arg.stride())
    if len(dims) > 8:
        raise ValueError("neg_view_copy: unsupported tensor rank")
    pad = 8 - len(dims)
    sizes = [1] * 8
    istr = [0] * 8
    ostr = [0] * 8
    for i, (sz, sa, sb) in enumerate(dims):
        j = pad + i
        sizes[j] = sz
        istr[j] = sa
        ostr[j] = sb

    grid = (max(1, triton.cdiv(n, _BLOCK)),)
    _neg_nd_kernel[grid](
        in_arg,
        out_arg,
        n,
        sizes[7],
        sizes[6],
        sizes[5],
        sizes[4],
        sizes[3],
        sizes[2],
        sizes[1],
        istr[0],
        istr[1],
        istr[2],
        istr[3],
        istr[4],
        istr[5],
        istr[6],
        istr[7],
        ostr[0],
        ostr[1],
        ostr[2],
        ostr[3],
        ostr[4],
        ostr[5],
        ostr[6],
        ostr[7],
        OP=op,
        MASK=mask,
        KIND=kind,
        BLOCK=_BLOCK,
        num_warps=_WARPS,
    )


def _launch(src, dst):
    """Write the (possibly negated) copy of ``src`` into ``dst``."""
    n = src.numel()
    if n == 0:
        return

    if src.is_neg():
        # Lazy neg flag: out = -logical(self) = physical copy.
        _run_elem(src, dst, 0, _OP_COPY)
        return

    word = _WORD_VIEW.get(src.dtype)
    if word is not None and src.is_contiguous() and dst.is_contiguous():
        pack, mask, wide = word
        if (
            n % pack == 0
            and src.storage_offset() % pack == 0
            and dst.storage_offset() % pack == 0
        ):
            nw = n // pack
            if nw <= _W_SMALL_MAX:
                blk, warps = _W_SMALL_BLOCK, _W_SMALL_WARPS
            else:
                blk, warps = _W_LARGE_BLOCK, _W_LARGE_WARPS
            _neg_word_kernel[((nw + blk - 1) // blk,)](
                src, dst, nw, MASK=mask, WIDE=wide, BLOCK=blk, num_warps=warps
            )
            return

    elem = _ELEM_VIEW.get(src.dtype)
    if elem is not None:
        if src.is_contiguous() and dst.is_contiguous():
            itype, mask = elem
            _run_elem(src.view(itype), dst.view(itype), mask, _OP_XOR)
        else:
            # ``Tensor.view(dtype)`` needs a contiguous last dimension, so a
            # non-contiguous float tensor cannot use the host-view XOR path.
            # Reinterpret the pointer in the kernel instead; the sign flip
            # stays an exact integer XOR for every float dtype.
            kind, mask = _ELEM_KIND[src.dtype]
            _run_elem(src, dst, mask, _OP_XOR, kind=kind)
        return

    _run_elem(src, dst, 0, _OP_NEG)


class _NegViewCopy(torch.autograd.Function):
    """Autograd bridge: ``d(-x)/dx == -grad_out``, both directions on device."""

    @staticmethod
    def forward(ctx, src):
        dst = torch.empty(src.shape, dtype=src.dtype, device=src.device)
        _launch(src, dst)
        return dst

    @staticmethod
    def backward(ctx, grad):
        out = torch.empty(grad.shape, dtype=grad.dtype, device=grad.device)
        _launch(grad, out)
        return out


def neg_view_copy(self: torch.Tensor, *, out: torch.Tensor = None) -> torch.Tensor:
    """``aten::_neg_view_copy``: fresh contiguous tensor holding ``-self``.

    Passing ``out=`` selects the ``.out`` overload: the negated copy is
    written into the caller buffer and that object is returned.
    """
    if out is not None:
        return neg_view_copy_out(self, out=out)
    logger.debug("GEMS_KUNLUNXIN NEG_VIEW_COPY")
    if not isinstance(self, torch.Tensor):
        raise TypeError(
            "_neg_view_copy: self must be a torch.Tensor, got %r" % (type(self),)
        )
    if self.dtype not in _SUPPORTED:
        raise TypeError(
            "_neg_view_copy: negation is not implemented for dtype %s" % (self.dtype,)
        )
    if self.layout != torch.strided:
        raise ValueError("_neg_view_copy: only strided tensors are supported")

    if self.requires_grad and torch.is_grad_enabled():
        return _NegViewCopy.apply(self)
    out = torch.empty(self.shape, dtype=self.dtype, device=self.device)
    _launch(self, out)
    return out


def neg_view_copy_out(self: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
    """``aten::_neg_view_copy.out``: write ``-self`` into ``out``."""
    logger.debug("GEMS_KUNLUNXIN NEG_VIEW_COPY_OUT")
    if not isinstance(self, torch.Tensor):
        raise TypeError(
            "_neg_view_copy: self must be a torch.Tensor, got %r" % (type(self),)
        )
    if self.dtype not in _SUPPORTED:
        raise TypeError(
            "_neg_view_copy: negation is not implemented for dtype %s" % (self.dtype,)
        )
    if self.layout != torch.strided:
        raise ValueError("_neg_view_copy: only strided tensors are supported")
    # Match the generic master ``_neg_view_copy.out`` contract: the caller
    # buffer must be a tensor of the input dtype on the same device, and a
    # shape mismatch is resized (as ATen out= operators do).
    if not isinstance(out, torch.Tensor):
        raise TypeError("_neg_view_copy: out must be a torch.Tensor")
    if out.dtype != self.dtype:
        raise RuntimeError("_neg_view_copy.out: dtype of input and output must match.")
    if out.device != self.device:
        raise RuntimeError(
            "_neg_view_copy.out: input and output must be on the same device."
        )
    if out.shape != self.shape:
        out.resize_(self.shape)
    _launch(self, out)
    return out


def _neg_view_copy(self: torch.Tensor, *, out: torch.Tensor = None):
    warnings.warn(
        "_neg_view_copy is deprecated "
        "and will be removed in a future release; "
        "use neg_view_copy instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return neg_view_copy(self, out=out)


def _neg_view_copy_out(self: torch.Tensor, *, out: torch.Tensor):
    warnings.warn(
        "_neg_view_copy_out is deprecated "
        "and will be removed in a future release; "
        "use neg_view_copy_out instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return neg_view_copy_out(self, out=out)
