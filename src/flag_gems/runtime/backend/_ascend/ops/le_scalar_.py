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
    scalar type promotion (NaN compares False, ``-0.0 <= 0.0`` is True).
  * Rejects in-place mutation of leaf tensors requiring grad and 0-stride
    aliased views, and increments the autograd version counter when invoked
    directly outside ATen's ``ADInplaceOrView`` key.

Active dynamic kernel set (2 kernels, zero shape/stride constexpr):
  1. ``_le_scalar_contig_tle_kernel``: 1-D contiguous fast path using
     ``tle.dsa.pipeline(num_stages=2)`` with contiguous per-core tile
     partitioning, affine GM loads/stores (avoiding extra UB double-copy from
     ``tle.dsa.copy`` in the current FlagTree build so full 64 KiB tiles fit
     in the 192 KiB UB), explicit ``tle.dsa.to_buffer``/``tle.dsa.to_tensor``
     UB staging where beneficial, a single-program unpipelined path for small
     tensors (``numel <= 4096``), and a race-free masked tail on program 0.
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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_NCORES = {}
_SMALL_BLOCK = 4096
_STRIDED_BLOCK = 2048
_FP32_MAX = 3.4028234663852886e38
_F64_ONE_BITS = 0x3FF0000000000000
_F64_MASK63 = 0x7FFFFFFFFFFFFFFF
_F64_NEG_INF_KEY = -9218868437227405313
_F64_NAN_KEY = -9223372036854775808  # int64 min (< NEG_INF_KEY => always False)


def _vector_cores(device):
    dev = device.index
    if dev is None:
        dev = torch.npu.current_device()
    n = _NCORES.get(dev)
    if n is None:
        n = 0
        try:
            n = int(torch.npu.get_device_properties(dev).vector_core_num or 0)
        except Exception:
            n = 0
        if n <= 0:
            try:
                props = triton.runtime.driver.active.utils.get_device_properties(dev)
                n = int(props.get("num_vectorcore", props.get("num_aicore", 0)) or 0)
            except Exception:
                n = 0
        if n <= 0:
            n = 20
        _NCORES[dev] = n
    return n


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


_CMP_NATIVE = 0
_CMP_F32 = 1
_CMP_I32 = 2
_CMP_FP64 = 3
_CMP_BOOL_F32 = 4


@triton.jit
def _eval_le(
    x,
    s,
    et: tl.constexpr,
    CMP_MODE: tl.constexpr,
    USE_WHERE: tl.constexpr,
):
    if CMP_MODE == 3:
        key = tl.where(x < 0, x ^ 0x7FFFFFFFFFFFFFFF, x)
        cond = (key >= -9218868437227405313) & (key <= s.to(tl.int64))
        return tl.where(
            cond, tl.full([1], 0x3FF0000000000000, tl.int64), tl.full([1], 0, tl.int64)
        )
    if CMP_MODE == 1:
        cmp = x.to(tl.float32) <= s.to(tl.float32)
        return cmp.to(et)
    if CMP_MODE == 4:
        # Bool storage is viewed as uint8 for the in-place write.  Convert
        # every nonzero byte back to ATen truthiness before promotion.
        cmp = (x != 0).to(tl.float32) <= s.to(tl.float32)
        return cmp.to(et)
    if CMP_MODE == 2:
        cmp = x.to(tl.int32) <= s.to(tl.int32)
        return cmp.to(et)
    if USE_WHERE:
        one = tl.full([1], 1, et)
        zero = tl.full([1], 0, et)
        return tl.where(x <= s.to(et), one, zero)
    return (x <= s.to(et)).to(et)


@libentry()
@triton.jit(do_not_specialize=["n", "s"])
def _le_scalar_contig_tle_kernel(
    a_ptr,
    n,
    s,
    BLOCK: tl.constexpr,
    SMALL: tl.constexpr,
    CMP_MODE: tl.constexpr,
    USE_WHERE: tl.constexpr,
    STAGE_UB: tl.constexpr,
):
    et = a_ptr.dtype.element_ty
    lanes = tl.arange(0, BLOCK)

    if SMALL:
        mask = lanes < n
        x = tl.load(a_ptr + lanes, mask=mask, other=0)
        y = _eval_le(x, s, et, CMP_MODE, USE_WHERE)
        tl.store(a_ptr + lanes, y, mask=mask)
        return

    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    n64 = n.to(tl.int64)
    n_full = n64 // BLOCK

    q = n_full // nprog
    rem_tiles = n_full % nprog
    start_tile = pid * q + tl.minimum(pid, rem_tiles)
    cnt = q + tl.where(pid < rem_tiles, 1, 0)

    for i in tle.dsa.pipeline(0, cnt, 1, num_stages=2):
        base = (start_tile + i.to(tl.int64)) * BLOCK
        p = (a_ptr + base) + lanes
        x = tl.load(p)
        y = _eval_le(x, s, et, CMP_MODE, USE_WHERE)
        if STAGE_UB:
            yb = tle.dsa.to_buffer(y, tle.dsa.ascend.UB)
            y = tle.dsa.to_tensor(yb, writable=False)
        tl.store(p, y)

    rem = n64 - n_full * BLOCK
    if (pid == 0) and (rem > 0):
        tail_base = n_full * BLOCK
        p_tail = (a_ptr + tail_base) + lanes
        mask = lanes < rem
        x_tail = tl.load(p_tail, mask=mask, other=0)
        y_tail = _eval_le(x_tail, s, et, CMP_MODE, USE_WHERE)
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
        y = _eval_le(x, s, et, CMP_MODE, False)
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


def _fp64_scalar_to_key(val):
    if math.isnan(val):
        return _F64_NAN_KEY
    if val == 0.0:
        return 0
    bits = struct.unpack("<q", struct.pack("<d", val))[0]
    return bits ^ _F64_MASK63 if bits < 0 else bits


def _prepare_scalar(A, B):
    if isinstance(B, torch.Tensor):
        B = B.item()
    dtype = A.dtype
    if dtype == torch.bool:
        # ATen promotes a bool tensor with a scalar to the scalar's category.
        # Keep the byte representation unsigned so non-canonical True bytes
        # (for example 0xff from a uint8 view) still compare as True.
        try:
            bf = float(B)
        except OverflowError:
            bf = float("inf") if B > 0 else float("-inf")
        if not math.isnan(bf):
            if bf > _FP32_MAX:
                bf = float("inf")
            elif bf < -_FP32_MAX:
                bf = float("-inf")
        return A.view(torch.uint8), bf, _CMP_BOOL_F32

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
        if dtype == torch.float16:
            bf = _round_to_fp16(bf)
        elif dtype == torch.bfloat16:
            bf = _round_to_bf16(bf)
        elif dtype == torch.float32 and not math.isnan(bf):
            if bf > _FP32_MAX:
                bf = float("inf")
            elif bf < -_FP32_MAX:
                bf = float("-inf")
        return A, bf, _CMP_NATIVE

    if isinstance(B, float):
        bf = B
        if not math.isnan(bf):
            if bf > _FP32_MAX:
                bf = float("inf")
            elif bf < -_FP32_MAX:
                bf = float("-inf")
        return A, bf, _CMP_F32

    info = torch.iinfo(dtype)
    bits = info.bits
    wrapped = (int(B) - int(info.min)) % (1 << bits) + int(info.min)
    # Upcast narrow integer dtypes (int8/uint8/int16) to int32 for vector
    # comparisons (fixes signedness on uint8 and avoids int16 scalarization).
    cmp_mode = _CMP_I32 if bits <= 16 else _CMP_NATIVE
    return A, wrapped, cmp_mode


def _contig_tile_policy(storage, cmp_mode):
    """Select power-of-two UB tile tier from element width and vector opmath budget."""
    dt = storage.dtype
    if dt == torch.float16:
        return 32768, True, False
    if dt == torch.float32:
        return 16384, True, False
    if dt == torch.bfloat16:
        return 16384, False, True
    if cmp_mode in (_CMP_F32, _CMP_I32):
        return 4096 if storage.element_size() >= 8 else 8192, False, False
    esz = storage.element_size()
    if esz == 4:
        return 8192, False, False
    return 2048, False, False


def le_scalar_(A, B):
    """In-place less-than-or-equal comparison with scalar ``B``; returns ``A``."""
    logger.debug("GEMS_ASCEND LE_SCALAR_")
    direct = not torch._C._dispatch_tls_is_dispatch_key_excluded(
        torch._C.DispatchKey.ADInplaceOrView
    )
    if direct and torch.is_grad_enabled() and A.requires_grad:
        if A.is_leaf or (
            A._base is not None and A._base.is_leaf and A._base.requires_grad
        ):
            raise RuntimeError(
                "a leaf Variable that requires grad is being used in an in-place operation."
            )
    n = A.numel()
    if n and any(s == 0 and k > 1 for s, k in zip(A.stride(), A.shape)):
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to tensor "
            "refers to a single memory location. Please clone()"
        )

    if n:
        storage, scalar, cmp_mode = _prepare_scalar(A, B)
        is_contig = storage.is_contiguous()
        c_shape, c_strides = (), ()
        if not is_contig:
            c_shape, c_strides = _coalesce_strided(storage.shape, storage.stride())
            if len(c_shape) == 1 and c_strides[0] == 1:
                is_contig = True

        with torch_device_fn.device(A.device):
            ncores = _vector_cores(A.device)
            if is_contig:
                flat = storage.as_strided((n,), (1,))
                small_block = 2048 if storage.element_size() >= 8 else _SMALL_BLOCK
                if n <= small_block:
                    _le_scalar_contig_tle_kernel[(1,)](
                        flat,
                        n,
                        scalar,
                        BLOCK=small_block,
                        SMALL=True,
                        CMP_MODE=cmp_mode,
                        USE_WHERE=False,
                        STAGE_UB=False,
                    )
                else:
                    block, use_where, stage_ub = _contig_tile_policy(storage, cmp_mode)
                    n_full = n // block
                    grid = (max(1, min(n_full, ncores)),)
                    _le_scalar_contig_tle_kernel[grid](
                        flat,
                        n,
                        scalar,
                        BLOCK=block,
                        SMALL=False,
                        CMP_MODE=cmp_mode,
                        USE_WHERE=use_where,
                        STAGE_UB=stage_ub,
                    )
            else:
                # Odd-encode runtime shape/strides (>1) so Triton 3.5 never
                # specializes tuple elements on 1 or divisibility by 16.
                enc_shape = tuple(2 * k + 3 for k in c_shape)
                enc_strides = tuple(2 * s + 3 for s in c_strides)
                ntiles = triton.cdiv(n, _STRIDED_BLOCK)
                grid = (max(1, min(ntiles, ncores)),)
                _le_scalar_strided_kernel[grid](
                    storage,
                    n,
                    enc_shape,
                    enc_strides,
                    scalar,
                    BLOCK=_STRIDED_BLOCK,
                    CMP_MODE=cmp_mode,
                )

    if direct:
        torch.autograd.graph.increment_version(A)
    return A
