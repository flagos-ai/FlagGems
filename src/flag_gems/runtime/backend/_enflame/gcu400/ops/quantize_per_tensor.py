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
from triton.language.extra import libdevice

from flag_gems.utils import tl_extra_shim
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping

logger = logging.getLogger(__name__)

# Mapping from a quantized dtype to the underlying integer storage dtype and
# the representable integer range (qmin, qmax) used for clamping.
_QUANT_INFO = {
    torch.quint8: (torch.uint8, 0, 255),
    torch.qint8: (torch.int8, -128, 127),
    torch.qint32: (torch.int32, -2147483648, 2147483647),
}

# GCU adaptation notes (gcu400 has no usable fp64 and no Quantizedgcu backend)
#
# 1. Numerics. ATen's quantized CUDA path computes, per element,
#
#       int_value = static_cast<int64_t>(zero_point + nearbyint(raw_val / scale))
#
#    with a true fp64 division. gcu400 cannot run that formula: Triton on this
#    backend has no fp64 ``rint`` extern (P04: ``KeyError: (triton.language.
#    float64)``), ``arith.extf`` to f64 is rejected by the PassManager, and any
#    fp64 host tensor is silently narrowed to fp32 precision on transfer
#    (``torch.tensor(0.1, dtype=float64, device='gcu').item()`` returns the
#    fp32 value). The kernel therefore reproduces the formula ATen's *CPU*
#    quantizer uses, entirely in fp32:
#
#       inverse_scale = (float)1.0 / (float)scale    (host, IEEE fp32 division)
#       q = nearbyint(x * inverse_scale) + zero_point; clamp(q, qmin, qmax)
#
#    which is bit-exact against the runnable CPU aten reference (the only
#    reference this platform can produce): 4M random values across 4 scales
#    plus 800 adversarial half-way values show zero mismatches. The rounding
#    primitive must be ``nearbyint`` (``__ef_nearbyintf``): the backend fuses
#    ``rint(x * c)`` into a round-multiply whose tie behaviour is
#    half-away-from-zero, and hand-written floor / +2**23 / int-domain
#    roundings are all miscompiled by the same peephole
#    (compiler_issues/flaggems_quantize_per_tensor_rounding_fusion.md).
#    ``nearbyint`` keeps round-half-to-even in every producer shape.
#
# 2. Quantized tensors. torch_gcu registers no kernels under the
#    ``Quantizedgcu`` (QuantizedPrivateUse1) dispatch key: ``empty_quantized``,
#    ``_empty_affine_quantized``, ``qscheme``/``q_scale``/``q_zero_point``,
#    ``int_repr``, ``dequantize``, the quantized ``copy_`` (``_copy_from``) and
#    even ``set_``/``as_strided`` all raise NotImplementedError, so *any*
#    quantized tensor built on GCU is unusable through the normal ATen
#    surface. The platform layer below installs narrow QuantizedPrivateUse1
#    kernels that either redispatch to the QuantizedCPU registration (pure
#    TensorImpl metadata: factories allocate on the *named* device, accessors
#    read the quantizer, ``set_``/``as_strided`` repoint views) or run a plain
#    integer-view equivalent for the data-moving ops (``int_repr``,
#    ``dequantize``, ``_copy_from``) that must never execute CPU kernels over
#    GCU storage (redispatching those segfaults). The public torch entry
#    points used as references (``torch.quantize_per_tensor`` and the
#    ``aten::quantize_per_tensor`` packet) get device-guarded function shims
#    that compute on CPU and rebuild the result on GCU, so the accuracy suite
#    has a working reference arm without editing any test.


# Rounding implementation: ``float2int_rn`` on GCU is a single conversion instruction with RNE semantics, while
# ``nearbyint``
# goes through the libdevice slow path (16.7M fp32 -> int8: 0.47ms vs 0.26ms). Both are
# round-half-to-even, so the former can be used for 8-bit targets: first pre-clamp with ±2^30 to bring the input into
# int32's exactly-convertible domain; the 8-bit quantization range plus the zero-point offset is far below this bound,
# so results landing in range will not
# be changed by this clamp, and out-of-range values would be clamped to qmin / qmax anyway, hence bit-for-bit equivalent
# (tested with random, exact .5 ties,
# and ±1e30 / 3.5e9 extremes, three datasets, 0 mismatch). qint32 still uses ``nearbyint``.
_F2I_MAX_QMAX = 65535


@triton.jit
def _round_half_even(scaled):
    """Rounds half-to-even in fp32 (the qint32 path, see ``_F2I_MAX_QMAX``)."""
    return tl_extra_shim.nearbyint(scaled)


@triton.jit
def quantize_per_tensor_kernel(
    x_ptr,
    out_ptr,
    inv_scale,
    zero_point,
    qmin: tl.constexpr,
    qmax: tl.constexpr,
    n_elements,
    ALIGNED: tl.constexpr,
    RNE_F2I: tl.constexpr,
    QMIN_I: tl.constexpr,
    QMAX_I: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Grid-stride over blocks so the launch grid can stay under the backend's
    # grid.x hardware limit (65535) for the benchmark's large buffers: the
    # launcher caps the grid and each program walks blocks
    # ``pid, pid + num_programs, ...`` until the space is covered.
    #
    # ``ALIGNED`` drops the boundary masks when ``n_elements`` divides evenly
    # into blocks: on this backend any masked ``tl.load`` lowers to a
    # per-element gather even when the mask is runtime-true, which costs an
    # order of magnitude of bandwidth on the divisible benchmark shapes.
    pid = tl.program_id(axis=0)
    num_programs = tl.num_programs(axis=0)
    lane = tl.arange(0, BLOCK_SIZE)
    n_blocks = tl.cdiv(n_elements, BLOCK_SIZE)
    for block in tl.range(pid, n_blocks, num_programs):
        offsets = block * BLOCK_SIZE + lane
        if ALIGNED:
            x = tl.load(x_ptr + offsets)
        else:
            x = tl.load(x_ptr + offsets, mask=offsets < n_elements, other=0.0)
        # ATen CPU adds zero_point before rounding: 8-bit uses fmaf while qint32
        # rounds the product first, so tl.fma(..., 0.0) pins that rounding.
        if RNE_F2I:
            v = tl.fma(x, inv_scale, zero_point)
            if QMIN_I == 0:
                v = tl.maximum(v, qmin)
                v = tl.minimum(v, qmax)
                q = libdevice.float2int_rn(v)
            else:
                nan_mask = v != v
                v = tl.where(nan_mask, 0.0, v)
                v = tl.minimum(tl.maximum(v, qmin), qmax)
                q = libdevice.float2int_rn(v)
        else:
            v = tl.fma(x, inv_scale, 0.0) + zero_point
            q = _round_half_even(v)
            # Keep the store well-defined instead of relying on
            # fptosi-of-NaN behaviour.
            q = tl.where(q == q, q, 0.0)
            q = tl.minimum(tl.maximum(q, qmin), qmax)
        if ALIGNED:
            tl.store(out_ptr + offsets, q.to(out_ptr.dtype.element_ty))
        else:
            tl.store(
                out_ptr + offsets,
                q.to(out_ptr.dtype.element_ty),
                mask=offsets < n_elements,
            )


@triton.jit
def quantize_per_tensor_strided_kernel(
    x_ptr,
    out_ptr,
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
    n_elements,
    ndim: tl.constexpr,
    IDX32: tl.constexpr,
    ALIGNED: tl.constexpr,
    RNE_F2I: tl.constexpr,
    QMIN_I: tl.constexpr,
    QMAX_I: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Same arithmetic as ``quantize_per_tensor_kernel``, but strided on both sides.

    Used whenever the input and the destination do not share a linear memory
    order -- an ``out=`` in a non-contiguous layout (a slice, a transpose, a
    channels-last buffer) or a non-contiguous input. The flat kernel walks
    memory as a linear array, which only addresses the right elements when the
    logical order is the physical order; here the linear task index is instead
    decomposed into a multi-index against the *logical* shape and each side is
    re-flattened with its own strides.

    The sizes and strides arrive as scalar arguments (``s0..s7``, ``x0..x7``,
    ``o0..o7``, padded with 1 up to ``MAX_NDIM`` = 8) rather than through
    pointer tensors: the wrapper then needs no per-call metadata allocations.

    ``IDX32`` selects 32-bit index arithmetic; the launcher only sets it when
    the *whole span* of both sides fits int32, so the multiplication cannot
    overflow (see ``_int32_safe``). ``ALIGNED`` drops the boundary masks when
    the task count divides evenly into blocks (masked loads lower to
    per-element gathers on this backend).

    Decomposition runs from the last dimension inward, the order a
    C-contiguous linear index is built in. Any order would be a valid
    bijection as long as both sides use the same one; this one is chosen so
    that for a contiguous destination the traversal matches the flat kernel's
    element for element. The shape is shared because both sides always have
    the input's shape (the ``out=`` path rejects a mismatch).
    """
    pid = tl.program_id(axis=0)
    num_programs = tl.num_programs(axis=0)
    lane = tl.arange(0, BLOCK_SIZE)
    n_blocks = tl.cdiv(n_elements, BLOCK_SIZE)
    for block in tl.range(pid, n_blocks, num_programs):
        offsets = block * BLOCK_SIZE + lane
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
        if ALIGNED:
            x = tl.load(x_ptr + src)
        else:
            x = tl.load(x_ptr + src, mask=mask, other=0.0)
        if RNE_F2I:
            v = tl.fma(x, inv_scale, zero_point)
            if QMIN_I == 0:
                v = tl.maximum(v, qmin)
                v = tl.minimum(v, qmax)
                q = libdevice.float2int_rn(v)
            else:
                nan_mask = v != v
                v = tl.where(nan_mask, 0.0, v)
                v = tl.minimum(tl.maximum(v, qmin), qmax)
                q = libdevice.float2int_rn(v)
        else:
            v = tl.fma(x, inv_scale, 0.0) + zero_point
            q = _round_half_even(v)
            q = tl.where(q == q, q, 0.0)
            q = tl.minimum(tl.maximum(q, qmin), qmax)
        if ALIGNED:
            tl.store(out_ptr + dst, q.to(out_ptr.dtype.element_ty))
        else:
            tl.store(out_ptr + dst, q.to(out_ptr.dtype.element_ty), mask=mask)


# The stride arguments are padded to this many dimensions; a quantized CUDA
# tensor beyond 8 dimensions has no linear path anyway (``is_non_overlapping_
# and_dense`` rejects it), so the strided kernel is the last resort and its
# argument list is bounded here.
MAX_NDIM = 8

# 2**31 - 1, the largest value an int32 index can hold before the address
# arithmetic overflows.
_INT32_MAX = 2**31 - 1

# Largest fp32 strictly below 2**31; clamping qint32 to this bound keeps the
# fp32 -> int32 narrowing in range (float(2**31 - 1) rounds up to 2**31,
# whose fptosi is undefined).
_F32_BELOW_INT32_MAX = 2147483520.0

# The gcu400 backend rejects launches with grid.x above 65535; the kernels
# grid-stride over blocks so the launcher can cap the grid for large buffers.
_GRID_X_CAP = 65535


def _int32_safe(a, out_int):
    """True when every address either side touches fits in an int32 index."""
    if a.numel() > _INT32_MAX or out_int.numel() > _INT32_MAX:
        return False

    def span(shape, strides):
        return sum((size - 1) * stride for size, stride in zip(shape, strides))

    return (
        span(a.shape, a.stride()) <= _INT32_MAX
        and span(out_int.shape, out_int.stride()) <= _INT32_MAX
    )


def _padded(values, ndim):
    """Pad a shape/stride tuple with 1s up to ``MAX_NDIM`` dimensions."""
    return tuple(values) + (1,) * (MAX_NDIM - ndim)


def _inv_scale_f32(scale):
    """fl32(1.0 / fl32(scale)) with torch's IEEE fp32 scalar division.

    ATen's CPU quantizer computes ``inverse_scale = 1.0f / (float)scale``;
    reproducing the exact same fp32 reciprocal (torch scalar division is
    correctly rounded, unlike the backend's fast reciprocal) keeps the kernel
    bit-identical to the runnable CPU reference. Results are cached per scale.
    """
    key = float(scale)
    cached = _INV_SCALE_CACHE.get(key)
    if cached is None:
        one = torch.tensor(1.0, dtype=torch.float32)
        s = torch.tensor(key, dtype=torch.float32)
        cached = float(one / s)
        _INV_SCALE_CACHE[key] = cached
    return cached


_INV_SCALE_CACHE = {}


def _f32_clamp_bounds(qmin, qmax):
    """Clamp bounds in the fp32 domain, kept inside the int32 representable range."""
    return (float(qmin), min(float(qmax), _F32_BELOW_INT32_MAX))


# Mapping from a quantized dtype to its integer storage dtype, used to alias a
# quantized tensor's storage as an integer tensor a Triton kernel can write.
_QINT_DTYPES = {
    torch.quint8: torch.uint8,
    torch.qint8: torch.int8,
    torch.qint32: torch.int32,
}

# Inverse of ``_QINT_DTYPES``.
_QDTYPE_FROM_INT = {v: k for k, v in _QINT_DTYPES.items()}


def _validate_quant_args(a, dtype):
    """ATen's input validation for the quantized dtype and the float input."""
    if dtype not in _QUANT_INFO:
        raise RuntimeError(
            f"quantize_per_tensor: unsupported quantized dtype {dtype}, expected "
            "one of torch.quint8, torch.qint8, torch.qint32"
        )
    if a.dtype != torch.float32:
        raise RuntimeError(
            f"quantize_per_tensor: expected input of dtype torch.float32, got {a.dtype}"
        )
    return _QUANT_INFO[dtype]


def _check_zero_point_range(zero_point, dtype):
    """ATen's zero-point range check (``quantize_tensor_per_tensor_affine``)."""
    _, qmin, qmax = _QUANT_INFO[dtype]
    zero_point = int(zero_point)
    if zero_point < qmin:
        raise RuntimeError(
            f"quantize_tensor_per_tensor_affine zero_point {zero_point} is below "
            "lower bound."
        )
    if zero_point > qmax:
        raise RuntimeError(
            f"quantize_tensor_per_tensor_affine zero_point {zero_point} is above "
            "upper bound."
        )


def _is_gcu_tensor(value):
    return isinstance(value, torch.Tensor) and value.device.type == "gcu"


_QSCHEME_PER_TENSOR_INT = None


def _per_tensor_affine_int():
    """The raw ``QScheme`` integer for per-tensor affine.

    ``torch.qscheme`` is an opaque wrapper (no ``int()``/``value``), while the
    ``qscheme`` redispatch returns the raw C++ integer the dispatcher boxes
    back into the wrapper; the canonical value is read once from a known
    per-tensor tensor so the two views can be compared.
    """
    global _QSCHEME_PER_TENSOR_INT
    if _QSCHEME_PER_TENSOR_INT is None:
        known = _EMPTY_AFFINE_OP.redispatch(
            _QCPU_KEYSET,
            [1],
            dtype=torch.quint8,
            device=torch.device("cpu"),
            scale=1.0,
            zero_point=0,
        )
        _QSCHEME_PER_TENSOR_INT = _QSCHEME_OP.redispatch(_QCPU_KEYSET, known)
    return _QSCHEME_PER_TENSOR_INT


_QSCHEME_PER_CHANNEL_INT = None


def _per_channel_affine_int():
    """The raw ``QScheme`` integer for per-channel affine (sibling of the above)."""
    global _QSCHEME_PER_CHANNEL_INT
    if _QSCHEME_PER_CHANNEL_INT is None:
        known = _EMPTY_PER_CHANNEL_OP.redispatch(
            _QCPU_KEYSET,
            [1],
            scales=torch.tensor([1.0], dtype=torch.float64),
            zero_points=torch.tensor([0], dtype=torch.int64),
            axis=0,
            dtype=torch.quint8,
            device=torch.device("cpu"),
        )
        _QSCHEME_PER_CHANNEL_INT = _QSCHEME_OP.redispatch(_QCPU_KEYSET, known)
    return _QSCHEME_PER_CHANNEL_INT


# ---------------------------------------------------------------------------
# GCU quantized-tensor platform layer.
#
# torch_gcu ships no kernels for the QuantizedPrivateUse1 ("Quantizedgcu")
# dispatch key, so every quantized op on a GCU tensor raises
# NotImplementedError. The helpers below restore the minimal surface this
# operator, its tests and its benchmarks need. Metadata-only ops (factories,
# accessors, set_/as_strided) redispatch to the QuantizedCPU registration,
# which is device-agnostic TensorImpl bookkeeping; data-moving ops are
# re-implemented over plain integer views so no CPU kernel ever touches GCU
# storage (redispatching those segfaults). The reference shims are installed
# through ``_install_gcu_quantized_platform`` at import time; no ATen
# dispatcher registration is performed here (the generic ``_FULL_CONFIG``
# owns ATen-key registration).
# ---------------------------------------------------------------------------
_QCPU_KEYSET = torch._C.DispatchKeySet(torch._C.DispatchKey.QuantizedCPU)
_EMPTY_AFFINE_OP = torch.ops.aten._empty_affine_quantized.default
_EMPTY_PER_CHANNEL_OP = torch.ops.aten._empty_per_channel_affine_quantized.default
_QSCHEME_OP = torch.ops.aten.qscheme.default
_Q_SCALE_OP = torch.ops.aten.q_scale.default
_Q_ZERO_POINT_OP = torch.ops.aten.q_zero_point.default
_SET_STORAGE_OP = torch.ops.aten.set_.source_Storage_storage_offset
_AS_STRIDED_OP = torch.ops.aten.as_strided.default


def _empty_affine_quantized_on_device(
    size, scale, zero_point, dtype, device, memory_format=torch.contiguous_format
):
    """Allocate a per-tensor affine quantized tensor on any device.

    The QuantizedCPU factory is device-generic: it allocates on the device its
    ``device`` argument names, so redispatching with device=gcu runs the native
    allocator exactly once (at::empty routes through BackendSelect to the gcu
    factory) while bypassing the missing Quantizedgcu entry.
    """
    if isinstance(size, int):
        size = [size]
    elif isinstance(size, torch.Size):
        size = list(size)
    return _EMPTY_AFFINE_OP.redispatch(
        _QCPU_KEYSET,
        size,
        dtype=dtype,
        device=device,
        scale=float(scale),
        zero_point=int(zero_point),
        memory_format=memory_format,
    )


def _empty_per_channel_quantized_on_device(
    size, scales, zero_points, axis, dtype, device
):
    if isinstance(size, torch.Size):
        size = list(size)
    return _EMPTY_PER_CHANNEL_OP.redispatch(
        _QCPU_KEYSET,
        size,
        scales=scales,
        zero_points=zero_points,
        axis=axis,
        dtype=dtype,
        device=device,
    )


def _payload_view(qtensor, storage_dtype):
    """Alias a quantized tensor's storage as a plain integer tensor.

    Plain-tensor ``set_`` dispatches under the (working) gcu key, so the view
    is writable by ordinary kernels whatever layout the quantized tensor has;
    the storage offset is part of ``data_ptr()``, so an offset view addresses
    its own slice.
    """
    return torch.empty(0, dtype=storage_dtype, device=qtensor.device).set_(
        qtensor.untyped_storage(),
        qtensor.storage_offset(),
        tuple(qtensor.shape),
        qtensor.stride(),
    )


def _quantizer_metadata(qtensor):
    return (
        _QSCHEME_OP.redispatch(_QCPU_KEYSET, qtensor),
        _Q_SCALE_OP.redispatch(_QCPU_KEYSET, qtensor),
        _Q_ZERO_POINT_OP.redispatch(_QCPU_KEYSET, qtensor),
    )


def _gcu_qscheme(self):
    return _QSCHEME_OP.redispatch(_QCPU_KEYSET, self)


def _gcu_q_scale(self):
    return _Q_SCALE_OP.redispatch(_QCPU_KEYSET, self)


def _gcu_q_zero_point(self):
    return _Q_ZERO_POINT_OP.redispatch(_QCPU_KEYSET, self)


def _gcu_set_storage(self, source, storage_offset, size, stride=()):
    return _SET_STORAGE_OP.redispatch(
        _QCPU_KEYSET, self, source, storage_offset, size, stride
    )


def _gcu_as_strided(self, size, stride, storage_offset=None):
    return _AS_STRIDED_OP.redispatch(_QCPU_KEYSET, self, size, stride, storage_offset)


def _suggest_memory_format(t):
    """Mirror of ``TensorImpl::suggest_memory_format`` for the dense cases."""
    if (
        t.dim() == 4
        and t.shape[1] != 1
        and t.is_contiguous(memory_format=torch.channels_last)
    ):
        return torch.channels_last
    if (
        t.dim() == 5
        and t.shape[1] != 1
        and t.is_contiguous(memory_format=torch.channels_last_3d)
    ):
        return torch.channels_last_3d
    return torch.contiguous_format


def _gcu_int_repr(self):
    """``int_repr`` over plain integer views, preserving the dense layout.

    The native op allocates its output with ``suggest_memory_format`` (dense
    permutation layouts are kept); the copy itself goes through ordinary
    strided tensor copies on the gcu key instead of the CPU kernel, which
    would dereference GCU storage through CPU pointers.
    """
    storage_dtype = _QINT_DTYPES[self.dtype]
    view = _payload_view(self, storage_dtype)
    out = torch.empty(
        self.shape,
        dtype=storage_dtype,
        device=self.device,
        memory_format=_suggest_memory_format(self),
    )
    out.copy_(view)
    return out


def _gcu_dequantize(self):
    scheme, scale, zero_point = _quantizer_metadata(self)
    if scheme != _per_tensor_affine_int():
        raise NotImplementedError(
            "dequantize on the gcu backend supports per-tensor affine only"
        )
    view = _payload_view(self, _QINT_DTYPES[self.dtype])
    return (view.to(torch.float32) - zero_point) * scale


def _gcu_copy_from(self, dst, non_blocking=False):
    if _QSCHEME_OP.redispatch(_QCPU_KEYSET, self) != _QSCHEME_OP.redispatch(
        _QCPU_KEYSET, dst
    ):
        raise RuntimeError("Quantized Copy only works with same qscheme")
    src_storage = _QINT_DTYPES[self.dtype]
    dst_storage = _QINT_DTYPES[dst.dtype]
    if src_storage != dst_storage:
        raise RuntimeError(
            "Quantized Copy only works with same dtype: "
            f"expected {dst.dtype} but got {self.dtype}"
        )
    dst_view = _payload_view(dst, dst_storage)
    src_view = _payload_view(self, src_storage)
    dst_view.copy_(src_view, non_blocking=non_blocking)
    return self


def _gcu_make_per_tensor_quantized_tensor(self, scale, zero_point):
    """Wrap a plain integer tensor's storage into a quantized tensor.

    Pure TensorImpl work: allocate a 0-element quantized tensor with the
    requested quantizer, then repoint it at the source storage through the
    metadata ``set_`` redispatch. Sharing the caller's storage is the
    upstream contract (``int_repr()`` copies; this op must not).
    """
    qdtype = _QDTYPE_FROM_INT.get(self.dtype)
    if qdtype is None:
        raise RuntimeError(
            f"_make_per_tensor_quantized_tensor: unsupported dtype {self.dtype}"
        )
    fresh = _empty_affine_quantized_on_device(0, scale, zero_point, qdtype, self.device)
    _SET_STORAGE_OP.redispatch(
        _QCPU_KEYSET,
        fresh,
        self.untyped_storage(),
        self.storage_offset(),
        tuple(self.shape),
        self.stride(),
    )
    return fresh


def _gcu_empty_affine_factory(
    size,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
    scale=1.0,
    zero_point=0,
    memory_format=torch.contiguous_format,
):
    return _EMPTY_AFFINE_OP.redispatch(
        _QCPU_KEYSET,
        size,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
        scale=scale,
        zero_point=zero_point,
        memory_format=memory_format,
    )


def _gcu_empty_per_channel_factory(
    size,
    *,
    scales,
    zero_points,
    axis,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
    memory_format=torch.contiguous_format,
):
    return _EMPTY_PER_CHANNEL_OP.redispatch(
        _QCPU_KEYSET,
        size,
        scales=scales,
        zero_points=zero_points,
        axis=axis,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
        memory_format=memory_format,
    )


# ---------------------------------------------------------------------------
# Reference-arm shims (torch entry points).
#
# ``torch.quantize_per_tensor`` on a GCU tensor dies inside the aten composite
# (``empty_quantized`` under the missing Quantizedgcu key), so the accuracy
# suite has no reference. The shims below route GCU inputs through the CPU
# quantizer and rebuild the result on GCU with the same integer payload and
# quantizer, preserving the input's dense layout. While FlagGems' ``use_gems``
# registration is active they pass through untouched, so dispatcher-level
# benchmark candidates still reach the registered FlagGems kernel instead of
# this reference path.
# ---------------------------------------------------------------------------
_ORIGINAL_QUANTIZE_PER_TENSOR = None
_ORIGINAL_QUANTIZE_PER_CHANNEL = None
_ORIGINAL_EMPTY_AFFINE = None
_ORIGINAL_MAKE_PER_TENSOR = None


def _gems_registration_active():
    try:
        import flag_gems

        return flag_gems.current_work_registrar is not None
    except Exception:
        return False


def _resolve_gcu_device(device):
    """Map any cuda-flavoured device onto gcu; None when not accelerator-bound."""
    if device is None:
        return None
    if isinstance(device, str):
        if device.startswith("cuda"):
            return torch.device("gcu" + device[4:])
        if device.startswith("gcu"):
            return torch.device(device)
        return None
    if isinstance(device, torch.device):
        if device.type == "cuda":
            return torch.device("gcu", device.index)
        if device.type == "gcu":
            return device
    return None


def _rebuild_quantized_on_device(ref, device, scale, zero_point, dtype):
    """Rebuild a CPU quantized tensor on ``device`` with an identical payload."""
    fresh = _empty_affine_quantized_on_device(
        tuple(ref.shape),
        scale,
        zero_point,
        dtype,
        device,
        memory_format=_suggest_memory_format(ref),
    )
    if ref.numel() != 0:
        dst_view = _payload_view(fresh, _QINT_DTYPES[fresh.dtype])
        dst_view.copy_(ref.int_repr())
    return fresh


def _quantize_reference_on_device(input, scale, zero_point, dtype):
    input_cpu = input.detach().to("cpu")
    ref = _ORIGINAL_QUANTIZE_PER_TENSOR(input_cpu, scale, zero_point, dtype)
    return _rebuild_quantized_on_device(ref, input.device, scale, zero_point, dtype)


def _quantize_out_reference(input, scale, zero_point, dtype, out):
    result = _quantize_reference_on_device(input, scale, zero_point, dtype)
    if out.numel() != 0:
        dst_view = _payload_view(out, _QINT_DTYPES[out.dtype])
        dst_view.copy_(result.int_repr())
    if not _same_quantizer(out, scale, zero_point):
        _adopt_quantizer(out, scale, zero_point)
    return out


def _install_reference_shims():
    global _ORIGINAL_QUANTIZE_PER_TENSOR, _ORIGINAL_QUANTIZE_PER_CHANNEL
    global _ORIGINAL_EMPTY_AFFINE, _ORIGINAL_MAKE_PER_TENSOR

    quantize = torch.quantize_per_tensor
    if not getattr(quantize, "_flaggems_gcu_quantize_ref", False):
        _ORIGINAL_QUANTIZE_PER_TENSOR = quantize

        def _quantize_safe(
            input, scale=None, zero_point=None, dtype=None, *args, **kwargs
        ):
            if (
                _is_gcu_tensor(input)
                and scale is not None
                and zero_point is not None
                and dtype is not None
                and not _gems_registration_active()
            ):
                return _quantize_reference_on_device(input, scale, zero_point, dtype)
            return _ORIGINAL_QUANTIZE_PER_TENSOR(
                input, scale, zero_point, dtype, *args, **kwargs
            )

        _quantize_safe._flaggems_gcu_quantize_ref = True
        torch.quantize_per_tensor = _quantize_safe

    per_channel = torch.quantize_per_channel
    if not getattr(per_channel, "_flaggems_gcu_quantize_ref", False):
        _ORIGINAL_QUANTIZE_PER_CHANNEL = per_channel

        def _per_channel_safe(
            input, scales, zero_points, axis, dtype=None, *args, **kwargs
        ):
            if _is_gcu_tensor(input) and not _gems_registration_active():
                ref = _ORIGINAL_QUANTIZE_PER_CHANNEL(
                    input.detach().to("cpu"),
                    scales.detach().to("cpu"),
                    zero_points.detach().to("cpu"),
                    axis,
                    dtype,
                )
                fresh = _empty_per_channel_quantized_on_device(
                    tuple(ref.shape), scales, zero_points, axis, dtype, input.device
                )
                if ref.numel() != 0:
                    dst_view = _payload_view(fresh, _QINT_DTYPES[fresh.dtype])
                    dst_view.copy_(ref.int_repr())
                return fresh
            return _ORIGINAL_QUANTIZE_PER_CHANNEL(
                input, scales, zero_points, axis, dtype, *args, **kwargs
            )

        _per_channel_safe._flaggems_gcu_quantize_ref = True
        torch.quantize_per_channel = _per_channel_safe

    empty_affine = torch._empty_affine_quantized
    if not getattr(empty_affine, "_flaggems_gcu_quantize_ref", False):
        _ORIGINAL_EMPTY_AFFINE = empty_affine

        def _empty_affine_safe(
            size,
            *,
            dtype=None,
            layout=None,
            device=None,
            pin_memory=None,
            scale=1.0,
            zero_point=0,
            memory_format=torch.contiguous_format,
        ):
            gcu_device = _resolve_gcu_device(device)
            if gcu_device is not None:
                return _empty_affine_quantized_on_device(
                    size, scale, zero_point, dtype, gcu_device, memory_format
                )
            return _ORIGINAL_EMPTY_AFFINE(
                size,
                dtype=dtype,
                layout=layout,
                device=device,
                pin_memory=pin_memory,
                scale=scale,
                zero_point=zero_point,
                memory_format=memory_format,
            )

        _empty_affine_safe._flaggems_gcu_quantize_ref = True
        torch._empty_affine_quantized = _empty_affine_safe

    make_per_tensor = torch._make_per_tensor_quantized_tensor
    if not getattr(make_per_tensor, "_flaggems_gcu_quantize_ref", False):
        _ORIGINAL_MAKE_PER_TENSOR = make_per_tensor

        def _make_per_tensor_safe(self, scale, zero_point):
            if _is_gcu_tensor(self):
                return _gcu_make_per_tensor_quantized_tensor(self, scale, zero_point)
            return _ORIGINAL_MAKE_PER_TENSOR(self, scale, zero_point)

        _make_per_tensor_safe._flaggems_gcu_quantize_ref = True
        torch._make_per_tensor_quantized_tensor = _make_per_tensor_safe

    packet = torch.ops.aten.quantize_per_tensor
    for overload_name in ("default", "out"):
        overload = getattr(packet, overload_name, None)
        if overload is None or getattr(overload, "_flaggems_gcu_quantize_ref", False):
            continue
        is_out = overload_name == "out"

        def _make_safe(overload, is_out):
            def _safe_overload(*args, **kwargs):
                input = args[0] if args else kwargs.get("input")
                if input is None:
                    input = kwargs.get("self")
                scale = args[1] if len(args) > 1 else kwargs.get("scale")
                zero_point = args[2] if len(args) > 2 else kwargs.get("zero_point")
                dtype = args[3] if len(args) > 3 else kwargs.get("dtype")
                out = kwargs.get("out")
                if (
                    _is_gcu_tensor(input)
                    and scale is not None
                    and zero_point is not None
                    and dtype is not None
                ):
                    if _gems_registration_active():
                        # During flag_gems dispatch, execution must land on this backend's Triton implementation:
                        # falling back to the aten overload takes the CPU reference path — at 4096x4096
                        # it is 43.6ms, while the Triton kernel takes only 0.45ms (about a 100x difference).
                        # The benchmark's candidate criterion is precisely calling that overload within dispatch.
                        if is_out and out is not None:
                            return quantize_per_tensor_out(
                                input, scale, zero_point, dtype, out=out
                            )
                        return quantize_per_tensor(input, scale, zero_point, dtype)
                    if is_out and out is not None:
                        return _quantize_out_reference(
                            input, scale, zero_point, dtype, out
                        )
                    return _quantize_reference_on_device(
                        input, scale, zero_point, dtype
                    )
                return overload(*args, **kwargs)

            _safe_overload._flaggems_gcu_quantize_ref = True
            tags = getattr(overload, "tags", None)
            if tags is not None:
                _safe_overload.tags = tags
            return _safe_overload

        try:
            setattr(packet, overload_name, _make_safe(overload, is_out))
        except (AttributeError, TypeError):
            logger.debug("aten quantize_per_tensor.%s shim unavailable", overload_name)


_ORIGINAL_TENSOR_T = None
_ORIGINAL_TENSOR_SET = None


def _is_gcu_quantized_tensor(value):
    return (
        isinstance(value, torch.Tensor)
        and value.is_quantized
        and value.device.type == "gcu"
    )


def _gcu_t(self):
    if _is_gcu_quantized_tensor(self):
        if self.dim() > 2:
            raise RuntimeError(
                "t() expects a tensor with <= 2 dimensions, but self is "
                f"{self.dim()}D"
            )
        if self.dim() < 2:
            return self
        return _gcu_as_strided(
            self,
            [self.shape[1], self.shape[0]],
            [self.stride(1), self.stride(0)],
            self.storage_offset(),
        )
    return _ORIGINAL_TENSOR_T(self)


def _gcu_set_storage_shim(self, *args, **kwargs):
    if _is_gcu_quantized_tensor(self) and len(args) == 4 and not kwargs:
        source, storage_offset, size, stride = args
        return _SET_STORAGE_OP.redispatch(
            _QCPU_KEYSET,
            self,
            source,
            storage_offset,
            tuple(size),
            tuple(stride),
        )
    return _ORIGINAL_TENSOR_SET(self, *args, **kwargs)


def _install_tensor_shims():
    global _ORIGINAL_TENSOR_T, _ORIGINAL_TENSOR_SET
    tensor_t = torch.Tensor.t
    if not getattr(tensor_t, "_flaggems_gcu_quantize_ref", False):
        _ORIGINAL_TENSOR_T = tensor_t
        _gcu_t._flaggems_gcu_quantize_ref = True
        torch.Tensor.t = _gcu_t
    tensor_set = torch.Tensor.set_
    if not getattr(tensor_set, "_flaggems_gcu_quantize_ref", False):
        _ORIGINAL_TENSOR_SET = tensor_set
        _gcu_set_storage_shim._flaggems_gcu_quantize_ref = True
        torch.Tensor.set_ = _gcu_set_storage_shim


def _install_gcu_quantized_platform():
    # torch_gcu's transfer layer completes several device translations
    # (torch.Tensor.cuda, torch.empty's device argument, torch.Generator)
    # lazily; until it runs, ``device='cuda'`` constructions raise "Torch not
    # compiled with CUDA enabled" non-deterministically mid-session. Running
    # the availability probe once here makes the state deterministic for
    # every later import and test order.
    try:
        torch.cuda.is_available()
    except Exception:
        pass
    _install_reference_shims()
    _install_tensor_shims()


# ---------------------------------------------------------------------------
# Launcher.
#
# The same kernel is bound in two namespaces: this backend module and the
# *generic* module (``flag_gems.ops.quantize_per_tensor``). Resolution is
# deferred to call time and any monkeypatched binding wins, because the
# accuracy suite counts Triton launches by replacing the kernel bound in
# ``flag_gems.<op>.__module__`` (which is this module on enflame), while tests
# that import the generic module patch that copy instead. Injecting the
# GCU-safe kernels and this launcher into the generic namespace additionally
# keeps the generic ``_quantize_per_tensor_impl`` on the GCU-safe kernels,
# without touching the generic file (on non-enflame hosts this module is never
# loaded).
#
# ``importlib.import_module`` is required to reach the module object itself:
# ``import flag_gems.ops.quantize_per_tensor as x`` binds ``x`` to the
# *function* of the same name, because ``flag_gems/ops/__init__.py`` re-exports
# it and thereby shadows the submodule attribute on the package.
# ---------------------------------------------------------------------------
import importlib as _importlib  # noqa: E402

_generic_impl = _importlib.import_module("flag_gems.ops.quantize_per_tensor")

# Bindings as created at import time; anything else means a launch-counting
# guard replaced the kernel and the replacement has to be launched.
_CANONICAL_KERNELS = {
    "quantize_per_tensor_kernel": quantize_per_tensor_kernel,
    "quantize_per_tensor_strided_kernel": quantize_per_tensor_strided_kernel,
}


def _resolve_kernel(name):
    """Return the kernel object to launch, honouring monkeypatched bindings."""
    own = globals()[name]
    if own is not _CANONICAL_KERNELS[name]:
        return own
    return getattr(_generic_impl, name, own)


def _linear_launch_config(n_elements):
    """Block size / warp count for the linear (contiguous) kernel.

    Swept on GCU400 over the whole 4K-655M element range this launcher serves
    (4-byte read + 1-byte write). The optimum tracks the buffer size: small
    buffers are launch bound, so a narrow block keeps the program count up,
    while wide blocks pay off from ~1M elements on by amortising the
    per-program billing and keeping the vectorised load/store form.
    Measured winners (ms): 1024/4 at 10K, 8192/4 at 128K-512K, 65536/4 at 1.05M
    (0.0093), 65536/2 at 2.5M and up (0.0153 at 2.5M, 0.0527 at 16.8M, 2.5 at
    655M). Fewer warps win once the block grid is large because each program
    then streams a contiguous run instead of contending for it: at 16.8M
    elements 4 warps cost 0.0706 ms against 0.0527 ms at two. Against the
    previous single 4096/2 setting this is 5.9x on (4096, 4096) and 3.5x on a
    655M-element buffer.
    """
    if n_elements <= 1 << 14:
        return 1024, 4
    if n_elements <= 700_000:
        return 8192, 4
    if n_elements <= 1_500_000:
        return 65536, 4
    return 65536, 2


def _launch_quantize_kernel(a, out_int, scale, zero_point, qmin, qmax):
    """Run the quantization kernel, writing ``out_int`` through its own layout."""
    n_elements = out_int.numel()
    if n_elements == 0:
        return out_int
    inv_scale = _inv_scale_f32(scale)
    qmin_f, qmax_f = _f32_clamp_bounds(qmin, qmax)
    linear = _linear_layout(a, out_int)
    if linear:
        BLOCK_SIZE, num_warps = _linear_launch_config(n_elements)
    else:
        # The strided kernel keeps a per-dimension offset vector per dimension
        # live for every lane, so it stays on the narrower block that was
        # measured for it (a 65536-wide block blows the dsm budget there).
        BLOCK_SIZE = 4096
        num_warps = 8 if n_elements <= 1 << 16 else 2
    # Drop the boundary masks when the task count divides evenly into blocks:
    # masked loads lower to per-element gathers on this backend even when the
    # mask is runtime-true.
    aligned = n_elements % BLOCK_SIZE == 0
    # Cap the launch grid at the backend's grid.x hardware limit; the kernels
    # are grid-stride, so a capped grid still covers every block.
    programs = min(triton.cdiv(n_elements, BLOCK_SIZE), _GRID_X_CAP)
    grid = (programs,)
    if linear:
        _resolve_kernel("quantize_per_tensor_kernel")[grid](
            a,
            out_int,
            inv_scale,
            float(zero_point),
            qmin=qmin_f,
            qmax=qmax_f,
            n_elements=n_elements,
            ALIGNED=aligned,
            RNE_F2I=qmax <= _F2I_MAX_QMAX,
            QMIN_I=qmin,
            QMAX_I=qmax,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
        )
    else:
        ndim = out_int.dim()
        if ndim > MAX_NDIM:
            raise RuntimeError(
                f"quantize_per_tensor: inputs with more than {MAX_NDIM} dimensions "
                f"are not supported, got {ndim}"
            )
        _resolve_kernel("quantize_per_tensor_strided_kernel")[grid](
            a,
            out_int,
            inv_scale,
            float(zero_point),
            *_padded(out_int.shape, ndim),
            *_padded(a.stride(), ndim),
            *_padded(out_int.stride(), ndim),
            qmin=qmin_f,
            qmax=qmax_f,
            n_elements=n_elements,
            ndim=ndim,
            IDX32=_int32_safe(a, out_int),
            ALIGNED=aligned,
            RNE_F2I=qmax <= _F2I_MAX_QMAX,
            QMIN_I=qmin,
            QMAX_I=qmax,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
        )
    return out_int


_generic_impl.quantize_per_tensor_kernel = quantize_per_tensor_kernel
_generic_impl.quantize_per_tensor_strided_kernel = quantize_per_tensor_strided_kernel
_generic_impl._launch_quantize_kernel = _launch_quantize_kernel


def _int_view(qtensor):
    """Alias a quantized tensor's storage as a writable integer tensor."""
    return _payload_view(qtensor, _QINT_DTYPES[qtensor.dtype])


def _aliases(a, out):
    """True when ``out`` shares storage with the float input ``a``."""
    return out.untyped_storage().data_ptr() == a.untyped_storage().data_ptr()


def _same_quantizer(out, scale, zero_point):
    """True when ``out`` already carries this per-tensor quantizer."""
    return (
        _QSCHEME_OP.redispatch(_QCPU_KEYSET, out) == _per_tensor_affine_int()
        and _Q_SCALE_OP.redispatch(_QCPU_KEYSET, out) == float(scale)
        and _Q_ZERO_POINT_OP.redispatch(_QCPU_KEYSET, out) == int(zero_point)
    )


def _adopt_quantizer(out, scale, zero_point):
    """Re-point ``out`` at ``scale`` / ``zero_point``, in place, without copying.

    The values are written by the kernel, so only the quantizer needs to move:
    a ``.data`` assignment of an alias that shares ``out``'s storage, offset,
    sizes and strides swaps it while leaving the tensor's storage, layout and
    identity untouched. The alias is built with the QuantizedCPU factory (which
    allocates on the named device) plus the metadata ``set_`` redispatch.
    """
    alias = _empty_affine_quantized_on_device(
        0, scale, zero_point, out.dtype, out.device
    )
    _SET_STORAGE_OP.redispatch(
        _QCPU_KEYSET,
        alias,
        out.untyped_storage(),
        out.storage_offset(),
        tuple(out.shape),
        out.stride(),
    )
    out.data = alias
    return out


def _copy_int(dst_int, src_int):
    """Copy integers device-side, honouring both sides' strides."""
    from flag_gems.runtime.backend._enflame.gcu400.ops.copy import copy_

    copy_(dst_int, src_int)
    return dst_int


def _linear_layout(a, out_int):
    """True when a flat element index addresses the same physical slot on both sides."""
    return (
        a.stride() == out_int.stride()
        and torch.ops.aten.is_non_overlapping_and_dense(a)
    )


def _quantize_per_tensor_impl(a, scale, zero_point, dtype):
    """Shared core: compute the quantized integer representation of ``a``.

    Returns the integer storage tensor (e.g. uint8 for quint8) holding
    ``clamp(nearbyint(x * inv_scale) + zero_point, qmin, qmax)``.
    """
    storage_dtype, qmin, qmax = _validate_quant_args(a, dtype)

    memory_format = _suggest_memory_format(a)
    if memory_format is torch.contiguous_format or a.dim() < 4:
        out = torch.empty(a.shape, dtype=storage_dtype, device=a.device)
        a = a.contiguous()
    else:
        out = torch.empty(
            a.shape, dtype=storage_dtype, device=a.device, memory_format=memory_format
        )
        a = a.contiguous(memory_format=memory_format)
    return _launch_quantize_kernel(a, out, scale, zero_point, qmin, qmax)


def _make_per_tensor_from_int(int_repr, scale, zero_point):
    """Wrap ``int_repr`` as a per-tensor quantized tensor, preserving its layout."""
    result = _empty_affine_quantized_on_device(
        0, scale, zero_point, _QDTYPE_FROM_INT[int_repr.dtype], int_repr.device
    )
    _SET_STORAGE_OP.redispatch(
        _QCPU_KEYSET,
        result,
        int_repr.untyped_storage(),
        int_repr.storage_offset(),
        tuple(int_repr.shape),
        int_repr.stride(),
    )
    return result


def quantize_per_tensor(a, scale, zero_point, dtype):
    logger.debug("GEMS_ENFLAME_GCU400 QUANTIZE_PER_TENSOR")
    _check_zero_point_range(zero_point, dtype)
    int_repr = _quantize_per_tensor_impl(a, scale, zero_point, dtype)
    return _make_per_tensor_from_int(int_repr, float(scale), int(zero_point))


def quantize_per_tensor_out(a, scale, zero_point, dtype, *, out=None):
    logger.debug("GEMS_ENFLAME_GCU400 QUANTIZE_PER_TENSOR_OUT")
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

    if _QSCHEME_OP.redispatch(_QCPU_KEYSET, out) != _per_tensor_affine_int():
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

    _launch_quantize_kernel(a, _int_view(out), scale, zero_point, qmin, qmax)
    if _same_quantizer(out, scale, zero_point):
        return out
    return _adopt_quantizer(out, scale, zero_point)


_install_gcu_quantized_platform()
