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

"""Ascend TLE implementation of ``aten::le_.Scalar(self, other)``.

Semantics (verified against CPU ATen ``torch.ops.aten.le_.Scalar``):
  * Mutates ``self`` in place and returns the same tensor object (identity).
  * Writes exact ``1`` / ``0`` in ``self``'s dtype according to ATen wrapped-
    scalar type promotion (NaN compares False, ``-0.0 <= 0.0`` is True,
    respects active ``torch.get_default_dtype()`` for bool/int + float scalar).
  * Rejects in-place mutation of leaf tensors requiring grad and 0-stride
    aliased views, and increments the autograd version counter when invoked
    directly outside ATen's ``ADInplaceOrView`` key.

Active dynamic kernel set (2 kernels, zero shape/stride constexpr):
  1. ``_le_scalar_contig_tle_kernel``: 1-D contiguous fast path with three
     memory-hierarchy regimes sized within the 192 KiB UB budget (safe across
     CANN 9.0.1 / 9.1.0 / 9.2.1):
       - ``_MODE_SINGLE``: direct single-tile launch for small and light-medium
         tensors (``numel <= ncores * single_block``), eliminating loop setup
         and single-core tail stalls.
       - ``_MODE_PREFETCH``: 1-deep software-pipelined prefetch loop for
         L2-resident streaming tensors (``nbytes <= L2_cache_size``), overlapping
         MTE2 loads with vector compare and MTE3 stores without pipeline setup
         overhead.
       - ``_MODE_DSA_COPY`` / ``_MODE_TLE_STAGE``: 2-stage ``tle.dsa.pipeline``
         for HBM-bound tensors (``nbytes > L2_cache_size``), using explicit
         ``tle.dsa.copy`` for fp16/fp32 (32 KiB tiles) and ``tle.dsa.to_buffer``
         / ``tle.dsa.to_tensor`` UB staging for bf16 (32 KiB tiles).
  2. ``_le_scalar_strided_kernel``: general N-D non-contiguous strided view
     in-place path with host dimension coalescing and odd-encoded runtime
     shape/stride tuples to prevent Triton specialization recompilation.
"""

import logging
import math
import struct

import torch
import torch_npu  # noqa: F401
import triton
import triton.experimental.tle as tle
import triton.language as tl
from torch.autograd.forward_ad import unpack_dual

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_DEV_INFO = {}
_STRIDED_BLOCK = 2048
_FP32_MAX = 3.4028234663852886e38
_F64_MASK63 = 0x7FFFFFFFFFFFFFFF
_F64_NAN_KEY = -9223372036854775808  # int64 min (< NEG_INF_KEY => always False)
_DEFAULT_L2_BYTES = 192 * 1024 * 1024

_FP8_DTYPES = tuple(
    getattr(torch, name)
    for name in (
        "float8_e4m3fn",
        "float8_e5m2",
        "float8_e4m3fnuz",
        "float8_e5m2fnuz",
    )
    if hasattr(torch, name)
)

_CMP_NATIVE = 0
_CMP_F32 = 1
_CMP_I32 = 2
_CMP_FP64 = 3
_CMP_BOOL_F32 = 4

_MODE_SINGLE = 0
_MODE_PREFETCH = 1
_MODE_DSA_COPY = 2
_MODE_TLE_STAGE = 3


def _device_info(device):
    """Query ``(vector_core_num, l2_cache_bytes)`` once per NPU device."""
    dev = device.index
    if dev is None:
        dev = torch.npu.current_device()
    info = _DEV_INFO.get(dev)
    if info is not None:
        return info

    ncores = 0
    l2_bytes = 0
    try:
        props = torch.npu.get_device_properties(dev)
        ncores = int(
            getattr(props, "vector_core_num", 0)
            or getattr(props, "num_vectorcore", 0)
            or 0
        )
        raw_l2 = int(getattr(props, "L2_cache_size", 0) or 0)
        if raw_l2 > 0:
            # torch_npu reports L2_cache_size in bytes on 2.10+; guard against
            # builds that report MiB as a small integer.
            l2_bytes = raw_l2 * 1024 * 1024 if raw_l2 < 1024 * 1024 else raw_l2
    except Exception:
        ncores = 0
        l2_bytes = 0

    if ncores <= 0:
        try:
            tprops = triton.runtime.driver.active.utils.get_device_properties(dev)
            ncores = int(tprops.get("num_vectorcore", tprops.get("num_aicore", 0)) or 0)
        except Exception:
            ncores = 0
    if ncores <= 0:
        ncores = 20
    if l2_bytes <= 0:
        l2_bytes = _DEFAULT_L2_BYTES

    info = (ncores, l2_bytes)
    _DEV_INFO[dev] = info
    return info


def _coalesce_strided(shape, strides):
    """Drop unit dims and merge adjacent contiguous dimensions."""
    dims = []
    for k, s in zip(shape, strides):
        if k == 1:
            continue
        if dims and dims[-1][1] == k * s:
            dims[-1] = (dims[-1][0] * k, s)
        else:
            dims.append((k, s))
    if not dims:
        return (1,), (1,)
    return tuple(d[0] for d in dims), tuple(d[1] for d in dims)


@triton.jit
def _eval_le(
    x,
    s,
    et: tl.constexpr,
    CMP_MODE: tl.constexpr,
):
    if CMP_MODE == 3:
        key = tl.where(x < 0, x ^ 0x7FFFFFFFFFFFFFFF, x)
        cond = (key >= -9218868437227405313) & (key <= s.to(tl.int64))
        return tl.where(
            cond,
            tl.full([1], 0x3FF0000000000000, tl.int64),
            tl.full([1], 0, tl.int64),
        )
    if CMP_MODE == 1:
        cmp = x.to(tl.float32) <= s.to(tl.float32)
        return cmp.to(et)
    if CMP_MODE == 4:
        # Bool storage is viewed as uint8 for the in-place write.  Convert
        # every nonzero byte back to ATen truthiness before comparison.
        cmp = (x != 0).to(tl.float32) <= s.to(tl.float32)
        return cmp.to(et)
    if CMP_MODE == 2:
        cmp = x.to(tl.int32) <= s.to(tl.int32)
        return cmp.to(et)
    return (x <= s.to(et)).to(et)


@libentry()
@triton.jit(do_not_specialize=["n", "s"])
def _le_scalar_contig_tle_kernel(
    a_ptr,
    n,
    s,
    BLOCK: tl.constexpr,
    MODE: tl.constexpr,
    CMP_MODE: tl.constexpr,
):
    et = a_ptr.dtype.element_ty
    lanes = tl.arange(0, BLOCK)
    pid = tl.program_id(0).to(tl.int64)
    n64 = n.to(tl.int64)

    if MODE == 0:
        base = pid * BLOCK
        p = (a_ptr + base) + lanes
        mask = (base + lanes) < n64
        x = tl.load(p, mask=mask, other=0)
        y = _eval_le(x, s, et, CMP_MODE)
        tl.store(p, y, mask=mask)
        return

    nprog = tl.num_programs(0).to(tl.int64)
    n_full = n64 // BLOCK
    q = n_full // nprog
    rem_tiles = n_full % nprog
    start_tile = pid * q + tl.minimum(pid, rem_tiles)
    cnt = q + tl.where(pid < rem_tiles, 1, 0)

    if MODE == 1:
        # 1-deep software-pipelined prefetch: issue MTE2 load for tile i before
        # vector compare and MTE3 store of tile i-1.
        if cnt > 0:
            p = (a_ptr + start_tile * BLOCK) + lanes
            val = tl.load(p)
            for i in range(1, cnt):
                next_p = (a_ptr + (start_tile + i.to(tl.int64)) * BLOCK) + lanes
                next_val = tl.load(next_p)
                tl.store(p, _eval_le(val, s, et, CMP_MODE))
                p = next_p
                val = next_val
            tl.store(p, _eval_le(val, s, et, CMP_MODE))
    elif MODE == 2:
        # Explicit GM <-> UB TLE DSA copy inside a 2-stage pipeline.
        a_ub = tle.dsa.alloc([BLOCK], dtype=et, mem_addr_space=tle.dsa.ascend.UB)
        for i in tle.dsa.pipeline(0, cnt, 1, num_stages=2):
            o = (start_tile + i.to(tl.int64)) * BLOCK + lanes
            tle.dsa.copy(a_ptr + o, a_ub, [BLOCK])
            x = tle.dsa.to_tensor(a_ub)
            y = _eval_le(x, s, et, CMP_MODE)
            tle.dsa.copy(tle.dsa.to_buffer(y, tle.dsa.ascend.UB), a_ptr + o, [BLOCK])
        tl.debug_barrier()
    else:
        # 2-stage TLE pipeline with affine loads/stores and explicit UB staging
        # of the output tile (fits 32 KiB bf16 tiles cleanly in 192 KiB UB).
        for i in tle.dsa.pipeline(0, cnt, 1, num_stages=2):
            base = (start_tile + i.to(tl.int64)) * BLOCK
            p = (a_ptr + base) + lanes
            x = tl.load(p)
            y = _eval_le(x, s, et, CMP_MODE)
            yb = tle.dsa.to_buffer(y, tle.dsa.ascend.UB)
            y = tle.dsa.to_tensor(yb, writable=False)
            tl.store(p, y)

    rem = n64 - n_full * BLOCK
    if (pid == 0) and (rem > 0):
        tail_base = n_full * BLOCK
        p_tail = (a_ptr + tail_base) + lanes
        mask = lanes < rem
        x_tail = tl.load(p_tail, mask=mask, other=0)
        y_tail = _eval_le(x_tail, s, et, CMP_MODE)
        tl.store(p_tail, y_tail, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["n", "shape", "strides", "s"])
def _le_scalar_strided_kernel(
    a_ptr,
    n,
    shape,
    strides,
    s,
    BLOCK: tl.constexpr,
    CMP_MODE: tl.constexpr,
):
    et = a_ptr.dtype.element_ty
    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    n64 = n.to(tl.int64)
    ntiles = (n64 + BLOCK - 1) // BLOCK

    q = ntiles // nprog
    rem_tiles = ntiles % nprog
    start_tile = pid * q + tl.minimum(pid, rem_tiles)
    cnt = q + tl.where(pid < rem_tiles, 1, 0)
    lanes = tl.arange(0, BLOCK).to(tl.int64)

    for i in tle.dsa.pipeline(0, cnt, 1, num_stages=2):
        idx = (start_tile + i.to(tl.int64)) * BLOCK + lanes
        mask = idx < n64
        rem = idx
        off = tl.zeros([BLOCK], dtype=tl.int64)
        for axis in tl.static_range(len(shape) - 1, -1, -1):
            dim = ((shape[axis] - 3) >> 1).to(tl.int64)
            st = ((strides[axis] - 3) >> 1).to(tl.int64)
            off += (rem % dim) * st
            rem = rem // dim
        x = tl.load(a_ptr + off, mask=mask, other=0)
        y = _eval_le(x, s, et, CMP_MODE)
        tl.store(a_ptr + off, y, mask=mask)


def _round_to_fp16(val):
    if math.isnan(val) or math.isinf(val):
        return val
    try:
        return struct.unpack("<e", struct.pack("<e", val))[0]
    except OverflowError:
        return float("inf") if val > 0.0 else float("-inf")


def _round_to_bf16(val):
    if math.isnan(val) or math.isinf(val):
        return val
    if val > _FP32_MAX:
        return float("inf")
    if val < -_FP32_MAX:
        return float("-inf")
    u32 = struct.unpack("<I", struct.pack("<f", val))[0]
    if ((u32 >> 23) & 0xFF) == 0xFF:
        return val
    lsb = (u32 >> 16) & 1
    u32_r = (u32 + 0x7FFF + lsb) & 0xFFFF0000
    if (u32_r & 0x7FFFFFFF) >= 0x7F800000:
        return float("inf") if (u32 & 0x80000000) == 0 else float("-inf")
    return struct.unpack("<f", struct.pack("<I", u32_r))[0]


def _round_to_fp32(val):
    if math.isnan(val) or math.isinf(val):
        return val
    if val > _FP32_MAX:
        return float("inf")
    if val < -_FP32_MAX:
        return float("-inf")
    return struct.unpack("<f", struct.pack("<f", val))[0]


def _round_float_for_dtype(val, dtype):
    if dtype == torch.float16:
        return _round_to_fp16(val)
    if dtype == torch.bfloat16:
        return _round_to_bf16(val)
    if dtype == torch.float32:
        return _round_to_fp32(val)
    return val


def _fp64_scalar_to_key(val):
    if math.isnan(val):
        return _F64_NAN_KEY
    if val == 0.0:
        return 0
    bits = struct.unpack("<q", struct.pack("<d", val))[0]
    return bits ^ _F64_MASK63 if bits < 0 else bits


def _round_int_to_float_value(x, mant_bits, max_finite):
    """Return exact Python float equal to IEEE-754 RNE cast of integer ``x``."""
    if x == 0:
        return 0.0
    neg = x < 0
    ax = -x if neg else x
    p = ax.bit_length() - 1
    if p <= mant_bits:
        val = float(ax)
    else:
        shift = p - mant_bits
        q = ax >> shift
        rem = ax & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (q & 1)):
            q += 1
        rounded = q << shift
        val = float("inf") if rounded > max_finite else float(rounded)
    return -val if neg else val


def _int_max_le_float(bf, cmp_dtype, info):
    """Return the largest integer ``k`` in ``[info.min, info.max]`` satisfying
    ``cast(k, cmp_dtype) <= cast(bf, cmp_dtype)``, or ``None`` if none exist.
    """
    if math.isnan(bf):
        return None
    target = _round_float_for_dtype(bf, cmp_dtype)
    if math.isnan(target):
        return None
    if cmp_dtype == torch.float16:
        mant_bits, max_finite = 10, 65504
    elif cmp_dtype == torch.bfloat16:
        mant_bits, max_finite = 7, ((1 << 8) - 1) << (127 - 7)
    elif cmp_dtype == torch.float32:
        mant_bits, max_finite = 23, ((1 << 24) - 1) << (127 - 23)
    else:
        mant_bits, max_finite = 52, ((1 << 53) - 1) << (1023 - 52)

    lo = int(info.min)
    hi = int(info.max)
    if _round_int_to_float_value(lo, mant_bits, max_finite) > target:
        return None
    if _round_int_to_float_value(hi, mant_bits, max_finite) <= target:
        return hi
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if _round_int_to_float_value(mid, mant_bits, max_finite) <= target:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _prepare_scalar(A, B):
    if isinstance(B, torch.Tensor):
        B = B.item()
    dtype = A.dtype
    if dtype.is_complex or dtype in _FP8_DTYPES:
        raise NotImplementedError(f"le_scalar_ is not implemented for {dtype}")

    if dtype == torch.bool:
        # Honor ATen scalar promotion (including active default_dtype) while
        # keeping unsigned byte loads so non-canonical bool bytes compare True.
        cmp_dtype = torch.result_type(A, B)
        if cmp_dtype == torch.bool:
            b_bool = bool(B)
            f_res = False <= b_bool
            t_res = True <= b_bool
        elif cmp_dtype.is_floating_point:
            try:
                bf = float(B)
            except OverflowError:
                bf = float("inf") if B > 0 else float("-inf")
            bf = _round_float_for_dtype(bf, cmp_dtype)
            f_res = 0.0 <= bf
            t_res = 1.0 <= bf
        else:
            bi = int(B)
            f_res = 0 <= bi
            t_res = 1 <= bi
        if t_res:
            thresh = 1.0
        elif f_res:
            thresh = 0.0
        else:
            thresh = -1.0
        return A.view(torch.uint8), thresh, _CMP_BOOL_F32

    if dtype == torch.float64:
        try:
            bf = float(B)
        except OverflowError:
            bf = float("inf") if B > 0 else float("-inf")
        return A.view(torch.int64), _fp64_scalar_to_key(bf), _CMP_FP64

    if dtype.is_floating_point:
        try:
            bf = float(B)
        except OverflowError:
            bf = float("inf") if B > 0 else float("-inf")
        bf = _round_float_for_dtype(bf, dtype)
        return A, bf, _CMP_NATIVE

    info = torch.iinfo(dtype)
    bits = info.bits

    if isinstance(B, float):
        cmp_dtype = torch.result_type(A, B)
        k = _int_max_le_float(B, cmp_dtype, info)
        if k is None:
            return A, float("nan"), _CMP_F32
        return A, k, _CMP_I32 if bits <= 16 else _CMP_NATIVE

    wrapped = (int(B) - int(info.min)) % (1 << bits) + int(info.min)
    # Upcast narrow integer dtypes (int8/uint8/int16) to int32 for vector
    # comparisons (fixes signedness on uint8 and avoids int16 scalarization).
    cmp_mode = _CMP_I32 if bits <= 16 else _CMP_NATIVE
    return A, wrapped, cmp_mode


def _select_contig_plan(storage, cmp_mode, n, ncores, l2_bytes):
    """Choose ``(mode, block, grid)`` within the 192 KiB UB budget."""
    dt = storage.dtype
    esz = storage.element_size()

    # Tiny shapes: single or dual program without loop overhead.
    if n <= 4096:
        if esz >= 8:
            blk = 2048
        elif dt in (torch.float32, torch.int32) and cmp_mode == _CMP_NATIVE:
            blk = 4096
        else:
            blk = 2048
        return _MODE_SINGLE, blk, triton.cdiv(n, blk)

    # Light-medium shapes: one tile per program across up to ``ncores`` cores.
    if dt == torch.float16 and cmp_mode == _CMP_NATIVE:
        single_blk = 8192
    elif esz >= 8:
        single_blk = 2048
    else:
        single_blk = 4096
    if n <= ncores * single_blk:
        return _MODE_SINGLE, single_blk, triton.cdiv(n, single_blk)

    # HBM-bound vs L2-resident streaming regimes.
    is_hbm = (n * esz) > l2_bytes
    if is_hbm and cmp_mode == _CMP_NATIVE:
        if dt == torch.float16:
            blk = 16384
            return _MODE_DSA_COPY, blk, max(1, min(n // blk, ncores))
        if dt == torch.float32:
            blk = 8192
            return _MODE_DSA_COPY, blk, max(1, min(n // blk, ncores))
        if dt == torch.bfloat16:
            blk = 16384
            return _MODE_TLE_STAGE, blk, max(1, min(n // blk, ncores))

    # L2-resident streaming (and extended dtypes): 1-deep software prefetch.
    if dt == torch.float16 and cmp_mode == _CMP_NATIVE:
        blk = 16384
    elif dt == torch.float32 and cmp_mode == _CMP_NATIVE:
        blk = 8192
    elif dt == torch.bfloat16 and cmp_mode == _CMP_NATIVE:
        blk = 8192
    elif esz >= 8:
        blk = 2048
    else:
        blk = 4096

    n_full = n // blk
    grid = max(1, min(n_full, ncores))
    return _MODE_PREFETCH, blk, grid


def _check_inplace_autograd(A):
    """Validate in-place autograd constraints before mutating storage."""
    if A.is_inference() and not torch._C.is_inference_mode_enabled():
        raise RuntimeError(
            "Inplace update to inference tensor outside InferenceMode is not allowed."
        )
    if not (torch.is_grad_enabled() and A.requires_grad):
        return
    if A._is_view():
        meta = torch._C._autograd._get_creation_meta(A)
        creation = torch._C._autograd.CreationMeta
        if meta == creation.MULTI_OUTPUT_NODE:
            raise RuntimeError(
                "A view from a function that returns multiple views "
                "cannot be modified inplace."
            )
        if meta in (creation.NO_GRAD_MODE, creation.INFERENCE_MODE):
            mode = "no_grad" if meta == creation.NO_GRAD_MODE else "inference"
            raise RuntimeError(
                f"A view was created in {mode} mode and is being modified "
                "inplace with grad mode enabled."
            )
        if meta == creation.IN_CUSTOM_FUNCTION:
            raise RuntimeError(
                "Modifying a view created inside a custom Function inplace "
                "would override its custom backward."
            )
        if meta != creation.DEFAULT:
            raise RuntimeError(f"Cannot modify a view created with {meta} in-place")
    if A.is_leaf:
        raise RuntimeError(
            "a leaf Variable that requires grad is being used in an in-place operation."
        )
    base = A._base
    if base is not None and base.is_leaf and base.requires_grad:
        raise RuntimeError(
            "a view of a leaf Variable that requires grad is being used in an in-place operation."
        )


def _apply_le_scalar_(A, B):
    n = A.numel()
    if n:
        storage, scalar, cmp_mode = _prepare_scalar(A, B)
        is_contig = storage.is_contiguous()
        c_shape, c_strides = (), ()
        if not is_contig:
            c_shape, c_strides = _coalesce_strided(storage.shape, storage.stride())
            if len(c_shape) == 1 and c_strides[0] == 1:
                is_contig = True

        with torch_device_fn.device(A.device):
            ncores, l2_bytes = _device_info(A.device)
            if is_contig:
                flat = storage.as_strided((n,), (1,))
                mode, block, grid = _select_contig_plan(
                    storage, cmp_mode, n, ncores, l2_bytes
                )
                _le_scalar_contig_tle_kernel[(grid,)](
                    flat,
                    n,
                    scalar,
                    BLOCK=block,
                    MODE=mode,
                    CMP_MODE=cmp_mode,
                )
            else:
                # Odd-encode runtime shape/strides (>1) so Triton 3.5 never
                # specializes tuple elements on 1 or divisibility by 16.
                enc_shape = tuple(2 * k + 3 for k in c_shape)
                enc_strides = tuple(2 * s + 3 for s in c_strides)
                strided_blk = 1024 if storage.element_size() >= 8 else _STRIDED_BLOCK
                ntiles = triton.cdiv(n, strided_blk)
                grid = max(1, min(ntiles, ncores))
                _le_scalar_strided_kernel[(grid,)](
                    storage,
                    n,
                    enc_shape,
                    enc_strides,
                    scalar,
                    BLOCK=strided_blk,
                    CMP_MODE=cmp_mode,
                )
    return A


class _LeScalarInplace(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scalar):
        ctx.mark_dirty(x)
        return _apply_le_scalar_(x, scalar)

    @staticmethod
    def backward(ctx, grad):
        return torch.zeros(grad.shape, dtype=grad.dtype, device=grad.device), None

    @staticmethod
    def jvp(ctx, tangent, _):
        return _apply_le_scalar_(tangent, float("nan"))


def le_scalar_(A, B):
    """In-place less-than-or-equal comparison with scalar ``B``; returns ``A``."""
    logger.debug("GEMS_ASCEND LE_SCALAR_")
    # Below ADInplaceOrView, ATen already handles autograd and version bumps.
    direct = not (
        torch._C._dispatch_tls_is_dispatch_key_excluded(
            torch._C.DispatchKey.ADInplaceOrView
        )
        and not torch._C.is_inference_mode_enabled()
    )
    if direct:
        _check_inplace_autograd(A)
    n = A.numel()
    if n and any(s == 0 and k > 1 for s, k in zip(A.stride(), A.shape)):
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to tensor "
            "refers to a single memory location. Please clone()"
        )

    if direct and (
        (torch.is_grad_enabled() and A.requires_grad)
        or unpack_dual(A).tangent is not None
    ):
        return _LeScalarInplace.apply(A, B)

    _apply_le_scalar_(A, B)
    if direct:
        torch.autograd.graph.increment_version(A)
    return A
