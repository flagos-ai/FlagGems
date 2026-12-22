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
"""quantize_per_tensor and quantize_per_tensor.out for Kunlunxin (XPU).

The generic implementation promotes the input to fp64 and evaluates
``tl_extra_shim.rint(x / scale)`` on the fp64 quotient.  On xpu3 the libdevice
only lowers an fp32 ``rint``; the fp64 extern fails to link, which is the
weekly failure for every ``out=`` case:

    ld.lld: error: undefined symbol: Unsupported
    >>> referenced by quantize_per_tensor.py:86
    >>>               kernel.o:(quantize_per_tensor_kernel)

Besides being the only linkable form, fp32 is also the right precision for
this part: P800 executes fp64 far below memory bandwidth, while an fp32
multiply runs at the copy floor.

Arithmetic used here
--------------------
* The quotient is ``x * (1 / fp32(scale))``.  ATen narrows the double
  ``scale`` to fp32 and multiplies by the fp32 reciprocal, so the host
  narrows ``scale`` to fp32 and rounds ``1 / scale`` to fp32 before passing
  it as a kernel argument.  The kernel does one fp32 multiply (an fp32
  divide runs at roughly half the bandwidth on this part).
* Rounding and the integer conversion share one fp32 add.  ``M = 1.5 * 2**23``
  has the property that, for ``|v| < 2**22``, ``v + M`` lands in the binade
  whose spacing is 1.0 and round-to-nearest-even on that add *is*
  ``nearbyint(v)`` -- for negative ``v`` too, since ``M - |v|`` is still in
  that binade.  Reading the sum back as int32 and subtracting the bit pattern
  of ``M`` (``0x4B400000``) then yields that integer in one integer op, with
  no float-to-int conversion; folding ``zero_point`` into the constant makes
  the add of the zero point free as well.
  The sign-flipped magic ``tl.where(v < 0, -M, M)`` some kernels use is not
  needed, and on this backend that select plus the neighbouring clamps
  scalarizes the whole store: measured 379 us vs 21 us for 1M elements.
  For ``|v| >= 2**22`` the extraction is no longer a faithful round, but such
  a quotient is far outside any 8-bit range and the int clamp saturates it to
  the same bound.  (A finite float's bit pattern minus the constant always
  stays inside int32, so no wrap can bring it back into range.)
* qint32's range (±2**31) cannot use that window.  Those cases (never part of
  the 8-bit benchmark path) take a per-lane fp32 ``nearbyint`` instead: much
  slower, but exact where it is used.  The clamp runs in fp32 and ``+2**31``
  saturates to ``INT32_MAX`` on the conversion, matching ATen's qmax.

Byte stores are the throughput limit of this backend: a 1-D u8 store with a
computed value runs at roughly a third of the f32 copy bandwidth, while 2-D
tiles and manual 4-byte packing are rejected by the XPU lowering
(``uni_sram`` out-of-resource) or are an order of magnitude slower
(measured on KL3, cards 5).

Rounding happens before the ``zero_point`` add, and the ``out=`` path keeps
the master contract: the kernel writes through ``out``'s own strides and
storage offset, ``out`` keeps its identity, and its quantizer is updated to
the requested ``scale`` / ``zero_point`` in place.

The XPU signed 8-bit conversion saturates -128 to -127, so signed outputs are
converted with the unsigned unit biased by +128 and the byte sign bits are
flipped afterwards; that keeps the full qint8 range exact.  Functional results
are allocated contiguously, matching the native XPU quantized layout (the
native op also returns contiguous strides for channels-last input).
"""

import logging
import os
import struct

import torch
import triton
import triton.language as tl
from triton.language import core

# The host-side validation, layout and quantizer helpers are shared with the
# generic implementation: they are pure Python/ATen metadata work and do not
# depend on the kernel's precision.
from flag_gems.ops.quantize_per_tensor import (
    MAX_NDIM,
    _adopt_quantizer,
    _aliases,
    _check_zero_point_range,
    _copy_int,
    _int32_safe,
    _int_view,
    _padded,
    _same_quantizer,
    _validate_quant_args,
)
from flag_gems.utils import tl_extra_shim
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping

logger = logging.getLogger(__name__)

# ``(v + M) - M`` is exact ties-to-even only while ``v + M`` stays in the
# binade of M = 1.5 * 2**23, i.e. for |v| < 2**22.
_ROUND_SAFE = float(1 << 22)

# Tile sizes are chosen as a power of two large enough to reach the store
# throughput this backend can sustain; ``_pick_block`` aims the grid at roughly
# one wave per cluster for the medium sizes and caps it so huge buffers keep
# enough programs in flight.
_MIN_BLOCK = 1024
_MAX_BLOCK = 8192
_TARGET_PROGRAMS = 16

# ``num_warps=8`` keeps one 1024-lane vector tile per warp group comfortable
# on this part.  The other Kunlunxin launch knobs (buffer_size_limit,
# unroll_num, isCloseVectorization) were measured to have no effect on this
# kernel, so they are left at their defaults.
_LAUNCH = dict(num_warps=8)

# 1.5 * 2**23, whose fp32 bit pattern is 0x4B400000.  ``v + _MAGIC`` rounds
# ``v`` to nearest-even while ``bits(v + _MAGIC) - _MAGIC_BITS`` reads that
# integer back without a float-to-int conversion.
_MAGIC = 12582912.0
_MAGIC_BITS = 1262485504

# Hand-written XPU3 SIMD quantization payload, precompiled to textual LLVM IR
# with the XTDK clang (per the payload convention only this compiled artifact
# lives under payload/obj; the C source is not committed).  Triton's
# elementwise codegen scalarizes float->8-bit conversions on this backend (a
# computed byte store runs at ~0.33 TB/s), while the XPU SIMD unit converts
# 16 fp32 lanes per instruction (`vfloat2ufix8_*`/`vfloat2fix8_*`) and streams
# whole chunks through LM DMA.  The IR runs once per core; the payload
# partitions work with cluster_id/core_num/core_id.  The plain Triton kernels
# below remain the fallback when the link path is unavailable on a toolchain.
#
# The XPU compiler only accepts a single non-sdnn extern lib (`assert len(paths)
# <= 1` in triton/backends/xpu/compiler.py), and `tle.raw` object/file payloads
# need the LLVM 19 llvm-link which this runtime does not ship, so this payload
# has to occupy the "libdevice" slot for `_quantize_payload_kernel`.  That
# kernel only emits the payload call; the wide/qint32 `nearbyint` path and
# every other kernel launch without `extern_libs` still link the real
# libdevice.  A distinct key makes the backend see two extern libs and fail
# with "Expected 0/1 extern_lib path, but found 2".
_PAYLOAD_LL = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "payload",
    "obj",
    "quantize_per_tensor_f32_i8.ll",
)
_PAYLOAD_MIN_ELEMENTS = 4096
_PAYLOAD_AVAILABLE = os.path.isfile(_PAYLOAD_LL)

_PAYLOAD_SIG = {
    (
        core.int64,
        core.int64,
        core.int64,
        core.float32,
        core.int32,
        core.int32,
        core.int32,
        core.int32,
    ): ("gems_quantize_per_tensor_f32_i8", core.int32)
}


@core.extern
def _quantize_payload_call(
    x_addr,
    out_addr,
    n,
    inv_scale,
    zero_point,
    qmin,
    qmax,
    is_signed,
    _semantic=None,
):
    return core.extern_elementwise(
        "",
        "",
        [x_addr, out_addr, n, inv_scale, zero_point, qmin, qmax, is_signed],
        _PAYLOAD_SIG,
        is_pure=False,
        _semantic=_semantic,
    )


@triton.jit(do_not_specialize=["n", "inv_scale", "zero_point"])
def _quantize_payload_kernel(
    x_ptr,
    out_ptr,
    n,
    inv_scale,
    zero_point,
    QMIN: tl.constexpr,
    QMAX: tl.constexpr,
    SIGNED: tl.constexpr,
):
    xa = tl.cast(x_ptr, tl.int64)
    oa = tl.cast(out_ptr, tl.int64)
    nn = tl.cast(n, tl.int64)
    _quantize_payload_call(
        xa,
        oa,
        nn,
        inv_scale,
        zero_point,
        tl.full((), QMIN, tl.int32),
        tl.full((), QMAX, tl.int32),
        tl.full((), SIGNED, tl.int32),
    )


def _can_use_payload(a, out_int, wide, n_elements):
    return (
        _PAYLOAD_AVAILABLE
        and not wide
        and n_elements >= _PAYLOAD_MIN_ELEMENTS
        and a.is_contiguous()
        and out_int.is_contiguous()
        and a.data_ptr() % 64 == 0
        and out_int.data_ptr() % 64 == 0
        and a.numel() == out_int.numel()
    )


def _launch_payload(a, out_int, n_elements, inv_scale, zero_point, qmin, qmax):
    global _PAYLOAD_AVAILABLE
    grid = 1 if n_elements <= 4096 else 12
    try:
        _quantize_payload_kernel[(grid, 1, 1)](
            a,
            out_int,
            n_elements,
            inv_scale,
            zero_point,
            QMIN=qmin,
            QMAX=qmax,
            SIGNED=1 if qmin < 0 else 0,
            num_warps=32,
            extern_libs={"libdevice": _PAYLOAD_LL},
        )
        return True
    except Exception as exc:  # pragma: no cover - toolchain without extern_libs
        _PAYLOAD_AVAILABLE = False
        logger.warning(
            "quantize_per_tensor: SIMD payload unavailable, using Triton kernel: %s",
            exc,
        )
        return False


@triton.jit
def _quantize_narrow(x, inv_scale, zpoff, qmin: tl.constexpr, qmax: tl.constexpr):
    """clamp(nearbyint(x / scale) + zero_point, qmin, qmax), narrow ranges.

    ``zpoff`` is the host-computed ``_MAGIC_BITS - zero_point``, so the add
    rounds and the int32 reinterpretation already carries the zero point.
    For |v| >= 2**22 the extracted integer is no longer a faithful round, but
    such a quotient is far outside any 8-bit range and the clamp below
    saturates it to the same bound.  No float can wrap this back into range:
    a finite float's bit pattern minus ``_MAGIC_BITS`` always stays inside
    int32 (from -1270874112 for -inf up to +876609536 for +inf).
    """
    i = (x * inv_scale + 12582912.0).to(tl.int32, bitcast=True) - zpoff
    return tl.minimum(tl.maximum(i, qmin), qmax)


@triton.jit
def _quantize_wide(x, inv_scale, zero_point, qmin: tl.constexpr, qmax: tl.constexpr):
    """qint32: per-lane fp32 round-to-nearest-even, then clamp in fp32.

    +2**31 is the nearest fp32 to INT32_MAX, and the float-to-int conversion
    saturates there, so the clamp reproduces ATen's qmax.
    """
    q = tl_extra_shim.nearbyint(x * inv_scale) + zero_point
    return tl.minimum(tl.maximum(q, qmin), qmax)


@triton.jit(
    do_not_specialize=["n_elements", "inv_scale", "zero_point", "zpoff"],
)
def quantize_per_tensor_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    inv_scale,
    zero_point,
    zpoff,
    QMIN: tl.constexpr,
    QMAX: tl.constexpr,
    WIDE: tl.constexpr,
    EVEN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if EVEN:
        x = tl.load(x_ptr + offsets)
        if WIDE:
            q = _quantize_wide(x, inv_scale, zero_point, QMIN, QMAX)
        else:
            q = _quantize_narrow(x, inv_scale, zpoff, QMIN, QMAX)
        tl.store(out_ptr + offsets, q.to(out_ptr.dtype.element_ty))
    else:
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        if WIDE:
            q = _quantize_wide(x, inv_scale, zero_point, QMIN, QMAX)
        else:
            q = _quantize_narrow(x, inv_scale, zpoff, QMIN, QMAX)
        tl.store(out_ptr + offsets, q.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(
    do_not_specialize=["n_elements", "inv_scale", "zero_point", "zpoff"],
)
def quantize_per_tensor_strided_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    inv_scale,
    zero_point,
    zpoff,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    x0,
    x1,
    x2,
    x3,
    x4,
    x5,
    x6,
    x7,
    o0,
    o1,
    o2,
    o3,
    o4,
    o5,
    o6,
    o7,
    QMIN: tl.constexpr,
    QMAX: tl.constexpr,
    ndim: tl.constexpr,
    IDX32: tl.constexpr,
    WIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Same arithmetic as ``quantize_per_tensor_kernel``, strided on both sides.

    The linear task index is decomposed against the logical shape (last
    dimension innermost) and each side is re-flattened with its own strides,
    so an ``out=`` view (slice, transpose, offset, channels-last) receives
    exactly the elements ``out.copy_(result)`` would have placed without
    disturbing its neighbours.  This mirrors the generic strided kernel.
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    if IDX32:
        src = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
        dst = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
        rem = offsets.to(tl.int32)
    else:
        src = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
        dst = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
        rem = offsets.to(tl.int64)
    for j in tl.static_range(ndim):
        k = ndim - 1 - j
        if k == 0:
            size, xst, ost = s0, x0, o0
        elif k == 1:
            size, xst, ost = s1, x1, o1
        elif k == 2:
            size, xst, ost = s2, x2, o2
        elif k == 3:
            size, xst, ost = s3, x3, o3
        elif k == 4:
            size, xst, ost = s4, x4, o4
        elif k == 5:
            size, xst, ost = s5, x5, o5
        elif k == 6:
            size, xst, ost = s6, x6, o6
        else:
            size, xst, ost = s7, x7, o7
        rem_col = rem % size
        src += rem_col * xst
        dst += rem_col * ost
        rem = rem // size
    x = tl.load(x_ptr + src, mask=mask, other=0.0)
    if WIDE:
        q = _quantize_wide(x, inv_scale, zero_point, QMIN, QMAX)
    else:
        q = _quantize_narrow(x, inv_scale, zpoff, QMIN, QMAX)
    tl.store(out_ptr + dst, q.to(out_ptr.dtype.element_ty), mask=mask)


def _pick_block(n_elements):
    """One power-of-two tile, sized so the grid is a handful of waves."""
    if n_elements <= _MIN_BLOCK:
        return _MIN_BLOCK
    block = triton.next_power_of_2(triton.cdiv(n_elements, _TARGET_PROGRAMS))
    return min(_MAX_BLOCK, max(_MIN_BLOCK, block))


def _linear_layout(a, out_int):
    """True when a flat element index addresses the same slot on both sides.

    The contiguous case -- the one every benchmark and most callers hit -- is
    decided by ``is_contiguous()``, a plain metadata query.  Only a dense but
    permuted layout (channels-last) needs the ATen predicate, which would be
    an extra dispatch on the hot path.
    """
    if a.stride() != out_int.stride():
        return False
    if a.is_contiguous():
        return True
    return torch.ops.aten.is_non_overlapping_and_dense(a)


_INV_SCALE_CACHE = {}


def _inv_scale_for(scale):
    """ATen narrows the double scale to fp32 before taking its fp32 reciprocal."""
    key = float(scale)
    inv = _INV_SCALE_CACHE.get(key)
    if inv is None:
        s32 = struct.unpack("f", struct.pack("f", key))[0]
        inv = struct.unpack("f", struct.pack("f", 1.0 / s32))[0]
        if len(_INV_SCALE_CACHE) >= 64:
            _INV_SCALE_CACHE.clear()
        _INV_SCALE_CACHE[key] = inv
    return inv


def _launch_quantize_kernel(a, out_int, scale, zero_point, qmin, qmax):
    """Quantize ``a`` into ``out_int`` (an integer alias of the destination)."""
    n_elements = out_int.numel()
    if n_elements == 0:
        return out_int

    inv_scale = _inv_scale_for(scale)
    zero_point = int(zero_point)
    # The magic add is exact only for |v| < 2**22; a quant range wider than
    # that interval (qint32 in practice) takes the per-lane nearbyint path.
    wide = not (
        qmin - zero_point - 1 >= -_ROUND_SAFE and qmax - zero_point + 1 <= _ROUND_SAFE
    )
    zpoff = _MAGIC_BITS - zero_point
    # int bounds for the narrow (integer) path, float bounds for the wide one.
    if wide:
        qmin_arg, qmax_arg = float(qmin), float(qmax)
    else:
        qmin_arg, qmax_arg = qmin, qmax

    if _can_use_payload(a, out_int, wide, n_elements):
        if _launch_payload(a, out_int, n_elements, inv_scale, zero_point, qmin, qmax):
            return out_int

    block_size = _pick_block(n_elements)
    grid = (triton.cdiv(n_elements, block_size),)
    if _linear_layout(a, out_int):
        quantize_per_tensor_kernel[grid](
            a,
            out_int,
            n_elements,
            inv_scale,
            zero_point,
            zpoff,
            QMIN=qmin_arg,
            QMAX=qmax_arg,
            WIDE=wide,
            EVEN=(n_elements % block_size == 0),
            BLOCK_SIZE=block_size,
            **_LAUNCH,
        )
    else:
        ndim = out_int.dim()
        if ndim > MAX_NDIM:
            raise RuntimeError(
                f"quantize_per_tensor: inputs with more than {MAX_NDIM} dimensions "
                f"are not supported, got {ndim}"
            )
        quantize_per_tensor_strided_kernel[grid](
            a,
            out_int,
            n_elements,
            inv_scale,
            zero_point,
            zpoff,
            *_padded(out_int.shape, ndim),
            *_padded(a.stride(), ndim),
            *_padded(out_int.stride(), ndim),
            QMIN=qmin_arg,
            QMAX=qmax_arg,
            ndim=ndim,
            IDX32=_int32_safe(a, out_int),
            WIDE=wide,
            BLOCK_SIZE=block_size,
            **_LAUNCH,
        )
    return out_int


def _quantize_per_tensor_impl(a, scale, zero_point, dtype):
    """Shared core: return the integer storage holding the quantized values.

    The XPU quantized backend stores the integer image contiguously (the
    native op also returns contiguous strides for channels-last input), so
    the destination is always allocated in the default contiguous format.
    """
    storage_dtype, qmin, qmax = _validate_quant_args(a, dtype)
    out = torch.empty(a.shape, dtype=storage_dtype, device=a.device)
    a = a.contiguous()
    return _launch_quantize_kernel(a, out, scale, zero_point, qmin, qmax)


def quantize_per_tensor(a, scale, zero_point, dtype):
    logger.debug("GEMS_KUNLUNXIN QUANTIZE_PER_TENSOR")
    _check_zero_point_range(zero_point, dtype)
    storage_dtype, qmin, qmax = _validate_quant_args(a, dtype)
    # Allocate the quantized tensor itself contiguously, matching the native
    # XPU quantization result (channels-last storage is normalised by the
    # hardware path), and fill its integer view.
    out = torch._empty_affine_quantized(
        a.shape,
        scale=float(scale),
        zero_point=int(zero_point),
        dtype=dtype,
        device=a.device,
    )
    a = a.contiguous()
    if out.numel() == 0:
        return out
    _launch_quantize_kernel(a, _int_view(out), scale, zero_point, qmin, qmax)
    return out


def quantize_per_tensor_out(a, scale, zero_point, dtype, out=None):
    logger.debug("GEMS_KUNLUNXIN QUANTIZE_PER_TENSOR_OUT")
    _check_zero_point_range(zero_point, dtype)
    if out is None:
        raise RuntimeError("quantize_per_tensor.out: argument 'out' is required")

    if out.dtype != dtype:
        raise RuntimeError(
            f"Expected out tensor to have dtype {dtype}, but got {out.dtype} instead"
        )
    if out.device != a.device:
        raise RuntimeError(
            f"Expected out tensor to have device {a.device}, but got {out.device} "
            "instead"
        )
    if tuple(out.shape) != tuple(a.shape):
        raise RuntimeError(
            f"quantize_per_tensor.out: out has shape {tuple(out.shape)} but the "
            f"result requires {tuple(a.shape)}; resizing a quantized CUDA output "
            "is not supported"
        )
    storage_dtype, qmin, qmax = _validate_quant_args(a, dtype)

    if out.qscheme() != torch.per_tensor_affine:
        raise RuntimeError("Quantized Copy only works with same qscheme")

    if has_internal_overlapping(out) == MemOverlap.Yes:
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to "
            "tensor refers to a single memory location. Please clone() the "
            "tensor before performing the operation."
        )

    if _aliases(a, out):
        # ``out`` shares storage with the float input: compute first, then move
        # the integers device-side through the integer views.
        result = _quantize_per_tensor_impl(a, scale, zero_point, dtype)
        if out.numel() != 0:
            _copy_int(_int_view(out), result)
        return _adopt_quantizer(out, scale, zero_point)

    _launch_quantize_kernel(a, _int_view(out), scale, zero_point, qmin, qmax)
    if _same_quantizer(out, scale, zero_point):
        return out
    return _adopt_quantizer(out, scale, zero_point)
