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

"""Kunlunxin specialization of ``aten::_cast_Int``.

The generic implementation allocates the output with FlagGems' ``empty``
helpers and launches 256/512-element tiles through a per-element 64-bit
div/mod strided decoder.  On this backend that costs:

* a zero-fill kernel launched with a callable grid for every output (a
  callable grid costs ~150 ms per launch here);
* one program per 256/512 elements, where per-program dispatch overhead
  dominates both the small and the 16M-element cases;
* five int64 div/mod steps per element on non-contiguous views such as
  ``x.t()`` and ``x[:, ::2]``.

This module keeps the same dtype, layout and validation contract as the
generic op, and adds the following accelerator paths:

* the output is allocated directly with ``torch.empty``/``torch.empty_strided``
  using the layout native ``empty_like(preserve_format)`` chooses; every
  element is written by the cast kernel, so no zero-fill launch is needed;
* unit-stride (contiguous or dense-permuted) inputs use a flat kernel with
  wide tiles (1024..65536 elements scaled to the element count, 4..32 warps,
  and the XPU unroll/buffer options that let the backend vectorise the
  conversion and memory transactions);
* layouts whose input strides are a uniform multiple of the dense output
  strides (``x.t()`` on a square, ``x[:, ::2]``, ``x[::2]``) use a single
  affine gather ``src[f * MULT] -> dst[f]`` with ``MULT`` as a compile-time
  constant and no per-element division;
* float16 reads through a uint16 alias and widens via float32 in the kernel:
  on this backend the direct 16-bit float-to-int conversion is ~40% slower
  than the bitcast-and-widen path.

Complex, sparse, CPU, quantized and other unusual inputs delegate to the
generic implementation unchanged.
"""

import logging
import sys

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# XPU compile options shared by the vectorised kernels (same recipe as the
# backend's copy/foreach kernels): unroll the tile and bound the staging
# buffer so the backend lowers the dense accesses to block-DMA/vector moves.
_COMPILE_OPTS = dict(unroll_num=16, buffer_size_limit=8192, isCloseMemoryAsync=False)

_INT32_MAX = 2**31 - 1

_OPT_DTYPES = (
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)


def _generic_cast_Int(self, non_blocking=False):
    """Delegate to the generic FlagGems implementation.

    ``SpecOpRegistrar`` only rebinds ``flag_gems.cast_Int`` to this module;
    ``flag_gems.ops.cast_Int`` keeps the upstream implementation (which also
    handles complex, sparse and unusual layouts).
    """
    module = sys.modules.get("flag_gems.ops.cast_Int")
    if module is None:
        import flag_gems.ops.cast_Int  # noqa: F401

        module = sys.modules["flag_gems.ops.cast_Int"]
    return module.cast_Int(self, non_blocking)


@triton.jit
def _to_int32(v, F16_BITS: tl.constexpr):
    if F16_BITS:
        # v holds float16 raw bits loaded through a uint16 alias; widen through
        # float32 (the direct fp16 -> int32 lowering scalarises on this backend).
        v = v.to(tl.float16, bitcast=True).to(tl.float32)
    return v.to(tl.int32)


@triton.jit
def _cast_flat(
    x_ptr,
    out_ptr,
    n,
    BLOCK: tl.constexpr,
    FULL: tl.constexpr,
    F16_BITS: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    off = tl.max_contiguous(tl.multiple_of(off, BLOCK), BLOCK)
    if FULL:
        v = tl.load(x_ptr + off)
        tl.store(out_ptr + off, _to_int32(v, F16_BITS))
    else:
        mask = off < n
        v = tl.load(x_ptr + off, mask=mask)
        tl.store(out_ptr + off, _to_int32(v, F16_BITS), mask=mask)


@triton.jit
def _cast_flat64(
    x_ptr,
    out_ptr,
    n,
    BLOCK: tl.constexpr,
    FULL: tl.constexpr,
    F16_BITS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    off = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    if FULL:
        v = tl.load(x_ptr + off)
        tl.store(out_ptr + off, _to_int32(v, F16_BITS))
    else:
        mask = off < n
        v = tl.load(x_ptr + off, mask=mask)
        tl.store(out_ptr + off, _to_int32(v, F16_BITS), mask=mask)


@triton.jit
def _cast_affine(
    x_ptr,
    out_ptr,
    n,
    MULT: tl.constexpr,
    BLOCK: tl.constexpr,
    FULL: tl.constexpr,
    F16_BITS: tl.constexpr,
):
    """Dense destination, source offset = MULT * destination flat offset."""
    pid = tl.program_id(0)
    f = pid * BLOCK + tl.arange(0, BLOCK)
    f = tl.max_contiguous(tl.multiple_of(f, BLOCK), BLOCK)
    if FULL:
        v = tl.load(x_ptr + f * MULT)
        tl.store(out_ptr + f, _to_int32(v, F16_BITS))
    else:
        mask = f < n
        v = tl.load(x_ptr + f * MULT, mask=mask)
        tl.store(out_ptr + f, _to_int32(v, F16_BITS), mask=mask)


def _contiguous_strides(shape):
    strides = [0] * len(shape)
    acc = 1
    for d in range(len(shape) - 1, -1, -1):
        strides[d] = acc
        # ATen's contiguous strides treat a zero-sized dimension as size 1
        # rather than collapsing the following strides to zero.
        acc *= shape[d] if shape[d] != 0 else 1
    return strides


def _allocate_out(source):
    """Allocate the int32 result with native ``empty_like``'s layout."""
    shape = tuple(source.shape)
    if source.numel() and source.ndim > 1:
        if all(source.stride(d) > 0 or shape[d] == 1 for d in range(source.ndim)):
            physical_layout = sorted(
                range(source.ndim), key=lambda d: source.stride(d), reverse=True
            )
            strides = [0] * source.ndim
            acc = 1
            for d in reversed(physical_layout):
                strides[d] = acc
                acc *= shape[d]
            return torch.empty_strided(
                shape, strides, dtype=torch.int32, device=source.device
            )
    return torch.empty_strided(
        shape,
        _contiguous_strides(shape),
        dtype=torch.int32,
        device=source.device,
    )


def _uniform_multiple(shape, in_strides, out_strides):
    """Return ``c`` when ``in_strides == c * out_strides`` on dims of size > 1.

    The dense output's storage offsets are exactly ``0..n-1``, so the input
    offset of output element ``f`` is then ``c * f``.
    """
    mult = None
    for sz, si, so in zip(shape, in_strides, out_strides):
        if sz == 1:
            continue
        if si <= 0 or so <= 0 or si % so:
            return None
        c = si // so
        if mult is None:
            mult = c
        elif mult != c:
            return None
    return 1 if mult is None else mult


def _flat_config(n):
    if n <= 2048:
        return 1024, 4
    if n <= 1 << 16:
        return 8192, 8
    if n <= 1 << 20:
        return 32768, 16
    return 65536, 32


def _affine_config(n):
    if n <= 2048:
        return 1024, 4
    if n <= 1 << 14:
        return 4096, 4
    return 16384, 8


def _f16_bits_view(t):
    """Zero-copy uint16 alias so the kernel can widen fp16 via float32 bits."""
    try:
        return t.view(torch.uint16)
    except Exception:
        return torch.empty(0, dtype=torch.uint16, device=t.device).set_(
            t.untyped_storage(), t.storage_offset(), t.shape, t.stride()
        )


def _launch_flat(src, out, n):
    f16_bits = src.dtype is torch.float16
    if f16_bits:
        src = _f16_bits_view(src)
    if n > _INT32_MAX:
        block, warps = 65536, 32
        _cast_flat64[((n + block - 1) // block,)](
            src,
            out,
            n,
            BLOCK=block,
            FULL=(n % block == 0),
            F16_BITS=f16_bits,
            num_warps=warps,
            **_COMPILE_OPTS,
        )
        return
    block, warps = _flat_config(n)
    _cast_flat[((n + block - 1) // block,)](
        src,
        out,
        n,
        BLOCK=block,
        FULL=(n % block == 0),
        F16_BITS=f16_bits,
        num_warps=warps,
        **_COMPILE_OPTS,
    )


def _launch_affine(src, out, n, mult):
    f16_bits = src.dtype is torch.float16
    if f16_bits:
        src = _f16_bits_view(src)
    block, warps = _affine_config(n)
    _cast_affine[((n + block - 1) // block,)](
        src,
        out,
        n,
        MULT=mult,
        BLOCK=block,
        FULL=(n % block == 0),
        F16_BITS=f16_bits,
        num_warps=warps,
        **_COMPILE_OPTS,
    )


def cast_Int(self, non_blocking=False):
    logger.debug("GEMS_KUNLUNXIN CAST_INT")
    if not isinstance(self, torch.Tensor):
        raise TypeError(
            "Expected a value of type 'Tensor' for argument 'self' but got '"
            + type(self).__name__
            + "'"
        )
    if not isinstance(non_blocking, bool):
        raise TypeError(
            "Expected a value of type 'bool' for argument 'non_blocking' but got '"
            + type(non_blocking).__name__
            + "'"
        )
    if self.dtype is torch.int32:
        return self
    if (
        not self.is_cuda
        or self.layout is not torch.strided
        or self.is_complex()
        or self.is_quantized
        or self.is_neg()
        or self.dtype not in _OPT_DTYPES
    ):
        return _generic_cast_Int(self, non_blocking)
    n = self.numel()
    if self.is_contiguous() and n:
        out = torch.empty(self.shape, dtype=torch.int32, device=self.device)
    else:
        out = _allocate_out(self)
    if n == 0:
        return out
    if self.is_contiguous():
        _launch_flat(self, out, n)
        return out
    mult = _uniform_multiple(tuple(self.shape), self.stride(), out.stride())
    if mult is not None and mult * (n - 1) <= _INT32_MAX:
        if mult == 1:
            _launch_flat(self, out, n)
            return out
        _launch_affine(self, out, n, mult)
        return out
    # Non-affine strided layouts (expanded views, channels-last, ragged
    # slices, ...) keep the generic implementation.
    return _generic_cast_Int(self, non_blocking)
