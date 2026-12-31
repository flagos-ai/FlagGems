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
"""Kunlunxin override of ``quantize_per_tensor`` / ``quantize_per_tensor_out``.

The generic kernel rounds with ``tl_extra_shim.rint`` (libdevice
``_ZN3xpu4rintEf``), which is evaluated one lane at a time on this backend
(measured 5.3 ms for 16.7M elements, ~35x slower than the native op).

The override keeps the generic host-side contract (validation, layout
handling, strided / aliased ``out`` paths) and changes the arithmetic:

* 8-bit quantized dtypes (quint8 / qint8) use a magic-add round-to-nearest-even
  ``(v + 1.5*2^23) + (zero_point - 1.5*2^23)`` after clamping ``v`` into the
  integer window ``[qmin - zero_point, qmax - zero_point]``.  Clamping to
  integer bounds before rounding is exact because rounding is monotone and the
  bounds are integers, so the final clamp folds into the pre-clamp (2 fewer
  vector ops than the generic min/max chain).
* ``v = x * inv_scale`` with ``inv_scale = fp32(1.0 / fp32(scale))``.  Native
  ATen on this platform (and the CPU reference) use the fp32 reciprocal
  multiply, not the fp64 division the generic CUDA path documents.
* qint32 keeps the generic nearbyint kernel: its window (2^32) does not fit the
  magic-add exact range (|v| < 2^22).

On kunlunxin native/CPU ``quantize_per_tensor`` always returns a contiguous
tensor (channels-last is not preserved), so the override allocates contiguous
output; this also matches the reference strides in
``test_quantize_per_tensor_memory_format`` / ``..._keeps_layout``.

For contiguous 8-bit inputs whose element count is a multiple of 4096, a TLE
fast path streams each core's tile through LM with the cluster DMA engine and
does the arithmetic and byte conversion with XPU vector instructions
(``vfloat2ufix8_*``): four 16-lane vectors become one 64-byte ``vstore``.
The remaining shapes/layouts (qint32, non-contiguous, non-divisible tails)
keep the elementwise Triton kernel below.
"""

import logging
import struct

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle.language as tle
    from triton.tools.tensor_descriptor import TensorDescriptor

    _HAS_TLE_ASM = hasattr(tle, "gpu") and all(
        hasattr(tle.gpu, a) for a in ("alloc", "copy", "local_ptr", "lmem")
    )
except Exception:  # triton without the XPU tile-language extension
    tle = None
    TensorDescriptor = None
    _HAS_TLE_ASM = False

from flag_gems.ops.quantize_per_tensor import (
    _QDTYPE_FROM_INT,
    _QINT_DTYPES,
    MAX_NDIM,
    _aliases,
    _check_zero_point_range,
    _copy_int,
    _int32_safe,
    _int_view,
    _padded,
    _validate_quant_args,
)
from flag_gems.utils import tl_extra_shim
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping

logger = logging.getLogger(__name__)

_MAGIC = 12582912.0  # 1.5 * 2^23
# Magic-add is exact only while |v| < 2^22; the 8-bit pre-clamp window is at
# most +-385 so this always holds.  qint32 keeps the generic nearbyint kernel.
_WIDE_DTYPE = torch.qint32

# ``vfloat2ufix8_{ll,lh,hl,hh}`` converts 16 fp32 lanes into 16 bytes and merges
# them into one quarter of a 64-byte vector register; four quarters pack 64
# consecutive elements into one 64-byte store.  The vector conversion saturates
# unsigned to [0, 255] (signed int8 is written as q + 128 then xor 0x80), so the
# clamp folds into the conversion: saturation after round-half-even equals
# clamping to the integer bounds.  Each asm call handles one core's whole LM
# tile (``chunks`` groups of 64 elements); the surrounding TLE copy moves the
# tile between GM and its per-core LM buffer with the cluster DMA engine.
_TLE_BASE_BLOCK = 4096  # elements per program for one 64-element chunk per core
_TLE_MAX_CHUNKS = 16  # 4KB fp32 + 1KB uint8 per core stays under the 8KB LM budget
_TLE_CLUSTER_NUM = 12
# Relative per-program / per-chunk cost on P800 (waves * (fixed + per-chunk)):
# measured from chunks=8/16 at 16.7M (76.7us / 63.5us) and 1M chunk sweeps.
_TLE_FIXED_COST = 0.617
_TLE_CHUNK_COST = 0.1476


def _f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _tle_quant_asm(chunks, signed):
    """Inline asm for one LM tile of ``chunks`` * 64 elements.

    Operand map: $0 dummy out, $1..$4 input LM base + {0,1024,2048,3072},
    $5 output LM base, $6 inv_scale bits, $7 magic bits, $8 round_bias bits,
    $9 xor mask bits (signed only).
    """
    lines = [
        "vxor.u.mz vr7{mr1}, vr7, vr7;",
        "vor.f.mz vr0{mr1}, $6, vr7;",
        "vor.f.mz vr1{mr1}, $7, vr7;",
        "vor.f.mz vr2{mr1}, $8, vr7;",
    ]
    if signed:
        lines.append("vor.f.mz vr5{mr1}, $9, vr7;")
    for g in range(chunks):
        base_op = 1 + (g // 4)
        base_off = (g % 4) * 256
        lines.append("vxor.u.mz vr7{mr1}, vr7, vr7;")
        for sub, quad in enumerate(("ll", "lh", "hl", "hh")):
            in_off = base_off + sub * 64
            lines.append(f"vload_mask16.mz vr6{{mr1}}, {in_off}(${base_op});")
            lines.append("vmul.f.mz.rn vr6{mr1}, vr0, vr6;")
            lines.append("vadd.f.mz.rn vr6{mr1}, vr1, vr6;")
            lines.append("vadd.f.mz.rn vr6{mr1}, vr2, vr6;")
            lines.append(f"vfloat2ufix8_{quad}.rz vr7, vr6;")
        if signed:
            lines.append("vxor.s.mz vr7{mr1}, vr7, vr5;")
        lines.append(f"vstore_mask64.mz vr7{{mr1}}, {g * 64}($5);")
    return "\n".join(lines)


_TLE_CONSTRAINTS = tl.constexpr("=&r,r,r,r,r,r,r,r,r,r")
_ASM_U1 = tl.constexpr(_tle_quant_asm(1, False))
_ASM_S1 = tl.constexpr(_tle_quant_asm(1, True))
_ASM_U2 = tl.constexpr(_tle_quant_asm(2, False))
_ASM_S2 = tl.constexpr(_tle_quant_asm(2, True))
_ASM_U4 = tl.constexpr(_tle_quant_asm(4, False))
_ASM_S4 = tl.constexpr(_tle_quant_asm(4, True))
_ASM_U8 = tl.constexpr(_tle_quant_asm(8, False))
_ASM_S8 = tl.constexpr(_tle_quant_asm(8, True))
_ASM_U16 = tl.constexpr(_tle_quant_asm(16, False))
_ASM_S16 = tl.constexpr(_tle_quant_asm(16, True))


@triton.jit(do_not_specialize=["inv_bits", "magic_bits", "rb_bits", "xor_bits"])
def _quantize_per_tensor_tle_kernel(
    x_desc,
    out_desc,
    inv_bits,
    magic_bits,
    rb_bits,
    xor_bits,
    BLOCK: tl.constexpr,
    CHUNKS: tl.constexpr,
    SIGNED: tl.constexpr,
):
    pid = tl.program_id(0)
    xb = tle.gpu.alloc([BLOCK], dtype=tl.float32, layout=None, scope=tle.gpu.lmem)
    ob = tle.gpu.alloc([BLOCK], dtype=tl.uint8, layout=None, scope=tle.gpu.lmem)
    tle.gpu.copy(x_desc, xb, [BLOCK], [pid * BLOCK])
    idx = tl.arange(0, 64)
    pin = tle.gpu.local_ptr(xb, (idx,)).to(tl.int64, bitcast=True)
    p0 = pin
    p1 = pin + 1024
    p2 = pin + 2048
    p3 = pin + 3072
    pout = tle.gpu.local_ptr(ob, (idx,)).to(tl.int64, bitcast=True)
    inv_t = tl.full([64], inv_bits, tl.int64)
    mg_t = tl.full([64], magic_bits, tl.int64)
    rb_t = tl.full([64], rb_bits, tl.int64)
    xr_t = tl.full([64], xor_bits, tl.int64)
    args_list = [p0, p1, p2, p3, pout, inv_t, mg_t, rb_t, xr_t]
    if CHUNKS == 1:
        if SIGNED:
            _ = tl.inline_asm_elementwise(
                asm=_ASM_S1,
                constraints=_TLE_CONSTRAINTS,
                args=args_list,
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
        else:
            _ = tl.inline_asm_elementwise(
                asm=_ASM_U1,
                constraints=_TLE_CONSTRAINTS,
                args=args_list,
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
    elif CHUNKS == 2:
        if SIGNED:
            _ = tl.inline_asm_elementwise(
                asm=_ASM_S2,
                constraints=_TLE_CONSTRAINTS,
                args=args_list,
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
        else:
            _ = tl.inline_asm_elementwise(
                asm=_ASM_U2,
                constraints=_TLE_CONSTRAINTS,
                args=args_list,
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
    elif CHUNKS == 4:
        if SIGNED:
            _ = tl.inline_asm_elementwise(
                asm=_ASM_S4,
                constraints=_TLE_CONSTRAINTS,
                args=args_list,
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
        else:
            _ = tl.inline_asm_elementwise(
                asm=_ASM_U4,
                constraints=_TLE_CONSTRAINTS,
                args=args_list,
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
    elif CHUNKS == 8:
        if SIGNED:
            _ = tl.inline_asm_elementwise(
                asm=_ASM_S8,
                constraints=_TLE_CONSTRAINTS,
                args=args_list,
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
        else:
            _ = tl.inline_asm_elementwise(
                asm=_ASM_U8,
                constraints=_TLE_CONSTRAINTS,
                args=args_list,
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
    else:
        if SIGNED:
            _ = tl.inline_asm_elementwise(
                asm=_ASM_S16,
                constraints=_TLE_CONSTRAINTS,
                args=args_list,
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
        else:
            _ = tl.inline_asm_elementwise(
                asm=_ASM_U16,
                constraints=_TLE_CONSTRAINTS,
                args=args_list,
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
    tle.gpu.copy(ob, out_desc, [BLOCK], [pid * BLOCK])


def _pick_tle_chunks(n):
    best = None
    best_est = None
    for chunks in (1, 2, 4, 8, 16):
        block = _TLE_BASE_BLOCK * chunks
        if n % block:
            continue
        grid = n // block
        waves = (grid + _TLE_CLUSTER_NUM - 1) // _TLE_CLUSTER_NUM
        est = waves * (_TLE_FIXED_COST + _TLE_CHUNK_COST * chunks)
        if best is None or est < best_est:
            best, best_est = chunks, est
    return best


def _launch_tle_quant(a, out_int, scale, zero_point, dtype, chunks):
    signed = dtype == torch.qint8
    shift = 128 if signed else 0
    xor_bits = 0x8080808080808080 if signed else 0
    inv_bits = _f32_bits(_inv_scale_fp32(scale))
    magic_bits = _f32_bits(_MAGIC)
    rb_bits = _f32_bits(float(int(zero_point) + shift) - _MAGIC)
    block = _TLE_BASE_BLOCK * chunks
    n = a.numel()
    # Build the 1-D descriptors straight from the operands: the descriptor
    # carries its own shape/strides and only needs ``base.data_ptr()``, so no
    # ``view(-1)`` is needed (viewing a quantized tensor's dtype view hangs on
    # this torch_xmlir build).
    out_u8 = out_int if out_int.dtype == torch.uint8 else out_int.view(torch.uint8)
    x_desc = TensorDescriptor(a, [n], [1], [block])
    out_desc = TensorDescriptor(out_u8, [n], [1], [block])
    _quantize_per_tensor_tle_kernel[(n // block,)](
        x_desc,
        out_desc,
        inv_bits,
        magic_bits,
        rb_bits,
        xor_bits,
        BLOCK=block,
        CHUNKS=chunks,
        SIGNED=signed,
    )


@triton.jit(
    do_not_specialize=[
        "n_elements",
        "inv_scale",
        "round_bias",
        "lo_pre",
        "hi_pre",
    ]
)
def quantize_per_tensor_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    inv_scale,
    round_bias,
    lo_pre,
    hi_pre,
    BLOCK_SIZE: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if EVEN:
        raw = tl.load(x_ptr + offsets)
    else:
        raw = tl.load(x_ptr + offsets, mask=offsets < n_elements, other=0.0)
    v = raw * inv_scale
    # Clamp into [qmin - zp, qmax - zp] before rounding: rounding is monotone
    # and both bounds are integers, so this equals clamp(round(v), qmin, qmax)
    # elementwise and removes the two post-round min/max vector ops.
    v = tl.minimum(tl.maximum(v, lo_pre), hi_pre)
    q = (v + 12582912.0) + round_bias
    if EVEN:
        tl.store(out_ptr + offsets, q.to(out_ptr.dtype.element_ty))
    else:
        tl.store(
            out_ptr + offsets,
            q.to(out_ptr.dtype.element_ty),
            mask=offsets < n_elements,
        )


@triton.jit(
    do_not_specialize=[
        "n_elements",
        "inv_scale",
        "round_bias",
        "lo_pre",
        "hi_pre",
    ]
)
def quantize_per_tensor_strided_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    inv_scale,
    round_bias,
    lo_pre,
    hi_pre,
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
    ndim: tl.constexpr,
    IDX32: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Magic-add quantization decomposed against both sides' own strides."""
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
    raw = tl.load(x_ptr + src, mask=mask, other=0.0)
    v = raw * inv_scale
    v = tl.minimum(tl.maximum(v, lo_pre), hi_pre)
    q = (v + 12582912.0) + round_bias
    tl.store(out_ptr + dst, q.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements", "inv_scale", "zero_point"])
def _quantize_per_tensor_wide_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    inv_scale,
    zero_point,
    qmin: tl.constexpr,
    qmax: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    EVEN: tl.constexpr,
):
    """qint32 window: keep nearbyint (round-half-even) with the reciprocal
    multiply the native/CPU reference uses."""
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if EVEN:
        raw = tl.load(x_ptr + offsets)
    else:
        raw = tl.load(x_ptr + offsets, mask=offsets < n_elements, other=0.0)
    q = tl_extra_shim.rint(raw.to(tl.float32) * inv_scale) + zero_point
    q = tl.minimum(tl.maximum(q, qmin), qmax)
    if EVEN:
        tl.store(out_ptr + offsets, q.to(out_ptr.dtype.element_ty))
    else:
        tl.store(
            out_ptr + offsets,
            q.to(out_ptr.dtype.element_ty),
            mask=offsets < n_elements,
        )


@triton.jit(do_not_specialize=["n_elements", "inv_scale", "zero_point"])
def _quantize_per_tensor_strided_wide_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    inv_scale,
    zero_point,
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
    qmin: tl.constexpr,
    qmax: tl.constexpr,
    ndim: tl.constexpr,
    IDX32: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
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
    raw = tl.load(x_ptr + src, mask=mask, other=0.0)
    q = tl_extra_shim.rint(raw.to(tl.float32) * inv_scale) + zero_point
    q = tl.minimum(tl.maximum(q, qmin), qmax)
    tl.store(out_ptr + dst, q.to(out_ptr.dtype.element_ty), mask=mask)


def _fp32(v):
    """Round a Python float to the nearest fp32 value (host scalar math)."""
    return struct.unpack("<f", struct.pack("<f", v))[0]


def _inv_scale_fp32(scale):
    """Match the reference's fp32 reciprocal multiply exactly.

    Both operands are first narrowed to fp32, matching the C++ kernel's
    ``1.0f / scale_f32``; computing ``1.0 / float32(scale)`` in Python doubles
    and narrowing once agrees with the IEEE fp32 division for the values here
    (verified against CPU reference over 1M random elements x 9 scales).
    """
    s32 = _fp32(float(scale))
    return _fp32(1.0 / s32)


def _pick_block(n_elements):
    # Tuned on XPU3: a single 4096-lane program for tiny tensors, 32768-lane
    # tiles once the tensor is large enough to amortise them.
    if n_elements >= 1_000_000:
        return 32768
    if n_elements >= 4096:
        return 4096
    block = 1 << max(0, (n_elements - 1).bit_length())
    return min(4096, max(256, block))


def _int_view_fast(qtensor):
    """Cheap writable integer alias via dtype view, falling back to set_.

    ``Tensor.view(dtype)`` on a quantized tensor returns a metadata-only
    uint8/int8 view sharing storage, offset and strides (~0.8 us versus ~5 us
    for ``empty(0) + set_``).  Verify the metadata survived for the rare
    layouts where it may not, and fall back to ``_int_view`` otherwise.
    """
    storage_dtype = _QINT_DTYPES[qtensor.dtype]
    try:
        view = qtensor.view(storage_dtype)
    except Exception:
        return _int_view(qtensor)
    if (
        view.shape == qtensor.shape
        and view.stride() == qtensor.stride()
        and view.storage_offset() == qtensor.storage_offset()
    ):
        return view
    return _int_view(qtensor)


def _linear_layout_fast(a, out_int):
    """Fast check for the flat 1-D kernel eligible layouts."""
    if a.is_contiguous() and out_int.is_contiguous():
        return True
    return (
        a.stride() == out_int.stride()
        and torch.ops.aten.is_non_overlapping_and_dense(a)  # torch-ok: layout predicate
    )


def _launch_quantize_kernel(a, out_int, scale, zero_point, qmin, qmax, dtype):
    n_elements = out_int.numel()
    if n_elements == 0:
        return out_int
    if (
        _HAS_TLE_ASM
        and dtype in (torch.quint8, torch.qint8)
        and a.is_contiguous()
        and out_int.is_contiguous()
    ):
        chunks = _pick_tle_chunks(n_elements)
        if chunks is not None:
            try:
                _launch_tle_quant(a, out_int, scale, zero_point, dtype, chunks)
                return out_int
            except Exception:
                # Older toolchains without the TLE vector-asm path fall back
                # to the elementwise Triton kernel below.
                logger.debug(
                    "GEMS_KUNLUNXIN QUANTIZE_PER_TENSOR TLE fast path unavailable",
                    exc_info=True,
                )
    block = _pick_block(n_elements)
    inv_scale = _inv_scale_fp32(scale)
    grid = ((n_elements + block - 1) // block,)
    launch_opts = dict(num_warps=8, buffer_size_limit=8192, unroll_num=16)
    wide = dtype == _WIDE_DTYPE
    if wide:
        if _linear_layout_fast(a, out_int):
            _quantize_per_tensor_wide_kernel[grid](
                a,
                out_int,
                n_elements,
                inv_scale,
                int(zero_point),
                qmin=qmin,
                qmax=qmax,
                BLOCK_SIZE=block,
                EVEN=(n_elements % block == 0),
                **launch_opts,
            )
        else:
            ndim = out_int.dim()
            if ndim > MAX_NDIM:
                raise RuntimeError(
                    f"quantize_per_tensor: inputs with more than {MAX_NDIM} "
                    f"dimensions are not supported, got {ndim}"
                )
            _quantize_per_tensor_strided_wide_kernel[grid](
                a,
                out_int,
                n_elements,
                inv_scale,
                int(zero_point),
                *_padded(out_int.shape, ndim),
                *_padded(a.stride(), ndim),
                *_padded(out_int.stride(), ndim),
                qmin=qmin,
                qmax=qmax,
                ndim=ndim,
                IDX32=_int32_safe(a, out_int),
                BLOCK_SIZE=block,
                **launch_opts,
            )
        return out_int
    round_bias = float(int(zero_point)) - _MAGIC
    lo_pre = float(qmin - int(zero_point))
    hi_pre = float(qmax - int(zero_point))
    if _linear_layout_fast(a, out_int):
        quantize_per_tensor_kernel[grid](
            a,
            out_int,
            n_elements,
            inv_scale,
            round_bias,
            lo_pre,
            hi_pre,
            BLOCK_SIZE=block,
            EVEN=(n_elements % block == 0),
            **launch_opts,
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
            round_bias,
            lo_pre,
            hi_pre,
            *_padded(out_int.shape, ndim),
            *_padded(a.stride(), ndim),
            *_padded(out_int.stride(), ndim),
            ndim=ndim,
            IDX32=_int32_safe(a, out_int),
            BLOCK_SIZE=block,
            **launch_opts,
        )
    return out_int


def _quantize_per_tensor_impl(a, scale, zero_point, dtype):
    storage_dtype, qmin, qmax = _validate_quant_args(a, dtype)
    # Kunlunxin native/CPU quantize_per_tensor always produces a contiguous
    # output (it does not preserve channels-last), so mirror that layout here.
    out = torch.empty(a.shape, dtype=storage_dtype, device=a.device)
    if not a.is_contiguous():
        a = a.contiguous()
    return _launch_quantize_kernel(a, out, scale, zero_point, qmin, qmax, dtype)


def _make_per_tensor_from_int(int_repr, scale, zero_point):
    result = torch._empty_affine_quantized(  # torch-ok: empty shell for integer storage
        0,
        scale=float(scale),
        zero_point=int(zero_point),
        dtype=_QDTYPE_FROM_INT[int_repr.dtype],
        device=int_repr.device,
    )
    result.set_(
        int_repr.untyped_storage(),
        int_repr.storage_offset(),
        tuple(int_repr.shape),
        int_repr.stride(),
    )
    return result


def quantize_per_tensor(a, scale, zero_point, dtype):
    logger.debug("GEMS_KUNLUNXIN QUANTIZE_PER_TENSOR")
    _check_zero_point_range(zero_point, dtype)
    int_repr = _quantize_per_tensor_impl(a, scale, zero_point, dtype)
    return _make_per_tensor_from_int(int_repr, float(scale), int(zero_point))


def quantize_per_tensor_out(a, scale, zero_point, dtype, *, out=None):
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
        result = _quantize_per_tensor_impl(a, scale, zero_point, dtype)
        if out.numel() != 0:
            _copy_int(_int_view(out), result)
        return _adopt_quantizer(out, scale, zero_point)

    _launch_quantize_kernel(
        a,
        _int_view_fast(out),
        scale,
        zero_point,
        qmin,
        qmax,
        dtype,
    )
    if out.q_scale() == float(scale) and out.q_zero_point() == int(zero_point):
        return out
    return _adopt_quantizer(out, scale, zero_point)


def _adopt_quantizer(out, scale, zero_point):
    """Copy of the generic quantizer-adoption helper (see generic module)."""
    alias = torch._empty_affine_quantized(  # torch-ok: empty shell to adopt quantizer
        0,
        scale=float(scale),
        zero_point=int(zero_point),
        dtype=out.dtype,
        device=out.device,
    )
    alias.set_(
        out.untyped_storage(),
        out.storage_offset(),
        tuple(out.shape),
        out.stride(),
    )
    out.data = alias
    return out
