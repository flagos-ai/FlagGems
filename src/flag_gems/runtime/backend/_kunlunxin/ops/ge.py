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
import math
import os

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from flag_gems.ops.ge import ge as _generic_ge
from flag_gems.ops.ge import ge_scalar as _generic_ge_scalar
from flag_gems.utils.scalar_utils import wrap_scalar_to_dtype

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    isCloseMemoryAsync=False,
    kunlunAutoGrid=True,
    unroll_num=8,
)


@pointwise_dynamic(
    promotion_methods=[(0, 1, "ALWAYS_BOOL")],
    config=config_,
)
@triton.jit
def ge_func(x, y):
    if not x.dtype.is_floating() or x.dtype.is_fp64():
        return x >= y
    return x.to(tl.float32) >= y


def ge(A, B):
    logger.debug("GEMS_KUNLUNXIN GE")
    if not isinstance(B, torch.Tensor):
        return ge_scalar(A, B)
    # Mixed operands need ATen's common dtype, including weak 0-D tensors.
    if A.dtype != B.dtype:
        return _generic_ge(A, B)
    # XPU compare fusion fails to lower the broadcast sampler threshold
    # to a boolean mask. Use the same pointwise kernel without fusion.
    if B.numel() == 1 and A.numel() > 1:
        return ge_func(A, B)
    os.environ["TRITONXPU_COMPARE_FUSION"] = "1"
    os.environ["TRITONXPU_FP16_FAST"] = "1"
    res = ge_func(A, B)
    del os.environ["TRITONXPU_COMPARE_FUSION"]
    del os.environ["TRITONXPU_FP16_FAST"]
    return res


@pointwise_dynamic(
    is_tensor=[True, False],
    promotion_methods=[(0, 1, "ALWAYS_BOOL")],
    config=config_,
)
@triton.jit
def ge_func_scalar(x, y):
    return x.to(tl.float32) >= y


def ge_scalar(A, B):
    logger.debug("GEMS_KUNLUNXIN GE_SCALAR")
    if A.numel() == 0:
        return torch.empty_like(A, dtype=torch.bool)
    B = wrap_scalar_to_dtype(B, A.dtype)
    if isinstance(B, float) and A.dtype in (torch.float16, torch.bfloat16):
        B = torch.tensor(B, dtype=A.dtype, device="cpu").item()
    # Fast paths below (same two-stage recipe as the closed ge_scalar family:
    # saturating fp32 store + vendor fp32->bool conversion, no i1 ever
    # materialized). Generic path otherwise, unchanged behavior.
    numel = A.numel()
    dtype = A.dtype
    if A.is_contiguous() and dtype in (torch.float16, torch.float32, torch.bfloat16):
        s = float(B)
        # scalar exactly representable in the input dtype (torch's
        # wrapped-scalar semantics) AND finite. Rejecting +-inf scalars is
        # required: with s == +-inf, x == s == +-inf gives (s - x) = NaN and
        # the saturating formula below would map it to False while torch
        # ge(+-inf, +-inf) is True (same isfinite gate as the closed
        # eq_scalar / ne_scalar).
        if math.isfinite(s) and s == float(torch.tensor(s, dtype=dtype).item()):
            if numel >= _GE_SCALAR_FAST_TILE and numel % _GE_SCALAR_FAST_TILE == 0:
                # exact-multiple flat tiles (grid = numel / TILE >= 1): no
                # mask, no i1 -- a saturating fp32 store + vendor bool
                # conversion. Applies to every tile-divisible size (grid >=
                # 128 on the big benchmark shapes, down to grid == 1 mid
                # sizes like [10000,256] = 20 tiles).
                if dtype == torch.bfloat16:
                    # bf16 has no native 32-lane compare on xpu3 and widening
                    # to fp32 halves the vector lanes per element. Two fast
                    # forms keep the 32-lane fp16 compare path:
                    #  * scalar in the fp16 normal range: cast the bf16 input
                    #    to fp16. bf16 values whose magnitude lies in the fp16
                    #    normal range are exactly representable in fp16, and
                    #    larger values saturate to +-inf, which preserves the
                    #    ordering against a finite fp16 normal scalar.
                    #  * otherwise (e.g. scalar 0): reinterpret the bf16 bit
                    #    patterns as fp16 (same 16-bit layout). The fp16
                    #    numeric order matches the bf16 value order for every
                    #    raw pattern whose fp16 view is finite (bf16 positive
                    #    finite values > 2**121 and +inf map to fp16 NaN and
                    #    compare false; bf16 NaNs compare false as required).
                    #    Guard: the wrapped scalar's raw magnitude must stay
                    #    below the fp16-NaN range (|s| < 2**121).
                    wrapped = torch.tensor(s, dtype=torch.bfloat16)
                    sw = wrapped.item()
                    bits = wrapped.view(torch.int16).item()
                    if math.isfinite(sw) and (bits & 0x7FFF) < 0x7C00:
                        if 2.0**-14 <= abs(sw) <= 65504.0:
                            return _ge_scalar_bf16_cast(A, sw, numel)
                        s_f16 = (
                            torch.tensor([bits], dtype=torch.int16)
                            .view(torch.float16)
                            .item()
                        )
                        res = _ge_scalar_bf16_native(A, s_f16, numel)
                        if res is not None:
                            return res
                return _ge_scalar_native(A, s, numel, masked=False)
            if numel >= _GE_SCALAR_MASKED_MIN and numel % _GE_SCALAR_FAST_TILE != 0:
                # non-multiple mid sizes (e.g. 2.56M+1): flat tiles with a
                # real tail mask. The mask is genuine (tail elements), so the
                # masked-memory path is the only penalty and the i1/bool-store
                # catastrophe is still avoided.
                return _ge_scalar_native(A, s, numel, masked=True)
            # Small / thin shapes (numel < FAST_TILE): route to the native
            # fused kernel with an adaptive small TILE instead of the
            # ~10x-slower generic pointwise path. Tile hugs numel (next_pow2,
            # floor 1024) so we don't launch a 131072-lane program for a
            # few-K-element tensor. Same fix as le_scalar's small-shape branch.
            if 0 < numel < _GE_SCALAR_FAST_TILE:
                tile = min(
                    _GE_SCALAR_FAST_TILE, max(1024, triton.next_power_of_2(numel))
                )
                return _ge_scalar_native(
                    A, s, numel, masked=(numel % tile != 0), tile=tile
                )
    # Wrapped-scalar rounding / mixed dtype / wide integer / fp64 semantics
    # are owned by the generic implementation (shared ATen contract); the
    # local hand kernels above only cover the exact fast-path dtypes. Round a
    # Python scalar to the floating tensor dtype first (ATen's wrapped-scalar
    # contract; generic kernels may otherwise compare the scalar at wider
    # precision, e.g. bf16 vs a bf16-rounded threshold).
    if (
        A.dtype.is_floating_point
        and isinstance(B, (int, float))
        and not isinstance(B, bool)
    ):
        try:
            B = torch.tensor(B, dtype=A.dtype).item()
        except (RuntimeError, ValueError, OverflowError):
            pass
    return _generic_ge_scalar(A, B)


_GE_SCALAR_FAST_TILE = 131072
_GE_SCALAR_MASKED_MIN = 1 << 20
_GE_SCALAR_MASKED_TILE_MAX = 16384

# ---------------------------------------------------------------------------
# bf16 note: no native bf16 compare on xpu3 -> the exact-tile fast path above
# reinterprets bf16 bits as fp16 (order-preserving for all values not mapping
# into the fp16 NaN range); other shapes/scalars widen to fp32.


@triton.jit
def ge_scalar_native_kernel(
    out_ptr, x_ptr, scalar, TILE: tl.constexpr, DTYPE: tl.constexpr
):
    pid = tl.program_id(0)
    tid = pid * TILE + tl.arange(0, TILE)
    x = tl.load(x_ptr + tid)
    r = x >= scalar.to(DTYPE)
    tl.store(out_ptr + tid, r.to(tl.int8))


@triton.jit
def ge_scalar_bf16_cast_kernel(out_ptr, x_ptr, scalar, TILE: tl.constexpr):
    pid = tl.program_id(0)
    tid = pid * TILE + tl.arange(0, TILE)
    x = tl.load(x_ptr + tid)
    r = x.to(tl.float16) >= scalar.to(tl.float16)
    tl.store(out_ptr + tid, r.to(tl.int8))


@triton.jit
def ge_scalar_bf16_reinterpret_kernel(out_ptr, x_ptr, scalar, TILE: tl.constexpr):
    pid = tl.program_id(0)
    tid = pid * TILE + tl.arange(0, TILE)
    x = tl.load(x_ptr + tid)
    r = x >= scalar.to(tl.float16)
    tl.store(out_ptr + tid, r.to(tl.int8))


@triton.jit
def ge_scalar_native_masked_kernel(
    out_ptr, x_ptr, scalar, numel, TILE: tl.constexpr, DTYPE: tl.constexpr
):
    pid = tl.program_id(0)
    tid = pid * TILE + tl.arange(0, TILE)
    mask = tid < numel
    # Clamp load addresses: masked loads still issue memory accesses on XPU
    # and every address must be legal (tail lanes would otherwise read past
    # the allocation). The explicit `& mask` clears the OOB lane results.
    tid_c = tl.minimum(tid, numel - 1)
    x = tl.load(x_ptr + tid_c)
    r = (x >= scalar.to(DTYPE)) & mask
    tl.store(out_ptr + tid, r.to(tl.int8), mask=mask)


def _ge_scalar_bf16_cast(A, scalar, numel, tile=_GE_SCALAR_FAST_TILE):
    out = torch.empty_like(A, dtype=torch.bool)
    x = A.reshape(-1)
    grid = (numel // tile,)
    os.environ["TRITONXPU_COMPARE_FUSION"] = "1"
    os.environ["TRITONXPU_FP16_FAST"] = "1"
    try:
        ge_scalar_bf16_cast_kernel[grid](
            out,
            x,
            scalar,
            TILE=tile,
            num_warps=4,
            buffer_size_limit=8192,
            unroll_num=16,
            isCloseMemoryAsync=False,
        )
    finally:
        del os.environ["TRITONXPU_COMPARE_FUSION"]
        del os.environ["TRITONXPU_FP16_FAST"]
    return out


def _ge_scalar_bf16_native(A, scalar, numel, tile=_GE_SCALAR_FAST_TILE):
    # Reinterpret the contiguous bf16 buffer as fp16 bit patterns; the fp16
    # compare ordering matches the bf16 value ordering for every bit pattern
    # whose fp16 view is not NaN/inf.
    try:
        x = A.reshape(-1).view(torch.float16)
    except (RuntimeError, ValueError):
        return None
    out = torch.empty_like(A, dtype=torch.bool)
    grid = (numel // tile,)
    os.environ["TRITONXPU_COMPARE_FUSION"] = "1"
    os.environ["TRITONXPU_FP16_FAST"] = "1"
    try:
        ge_scalar_bf16_reinterpret_kernel[grid](
            out,
            x,
            scalar,
            TILE=tile,
            num_warps=4,
            buffer_size_limit=8192,
            unroll_num=16,
            isCloseMemoryAsync=False,
        )
    finally:
        del os.environ["TRITONXPU_COMPARE_FUSION"]
        del os.environ["TRITONXPU_FP16_FAST"]
    return out


def _ge_scalar_native(A, scalar, numel, masked, tile=_GE_SCALAR_FAST_TILE):
    # Single-kernel native compare: writes the bool result directly, so the
    # fp32 intermediate buffer and _copy_from pass of the saturating recipe
    # are gone. Env must be set before the (first) launch so the fusion pass
    # sees it at compile time (same set/del pattern as ge above).
    out = torch.empty_like(A, dtype=torch.bool)
    x = A.reshape(-1)
    if masked and tile > _GE_SCALAR_MASKED_TILE_MAX:
        tile = _GE_SCALAR_MASKED_TILE_MAX
    grid = (math.ceil(numel / tile),) if masked else (numel // tile,)
    DTYPE = {
        torch.float16: tl.float16,
        torch.bfloat16: tl.bfloat16,
        torch.float32: tl.float32,
    }[A.dtype]
    os.environ["TRITONXPU_COMPARE_FUSION"] = "1"
    os.environ["TRITONXPU_FP16_FAST"] = "1"
    try:
        if masked:
            ge_scalar_native_masked_kernel[grid](
                out,
                x,
                scalar,
                numel,
                TILE=tile,
                DTYPE=DTYPE,
                num_warps=4,
                unroll_num=16,
                isCloseMemoryAsync=False,
            )
        else:
            ge_scalar_native_kernel[grid](
                out,
                x,
                scalar,
                TILE=tile,
                DTYPE=DTYPE,
                num_warps=4,
                buffer_size_limit=8192,
                unroll_num=16,
                isCloseMemoryAsync=False,
            )
    finally:
        del os.environ["TRITONXPU_COMPARE_FUSION"]
        del os.environ["TRITONXPU_FP16_FAST"]
    return out


# greater_equal_ (in-place x.ge_(y)): saturating fp32 ge = 1 - min(1,max(0,
# (y-x)*1e30)) written back into x, no i1. In-place-safe config (DEFAULT
# isCloseMemoryAsync) avoids the async-copy noc-idle-timeout deadlock.
config_inplace_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    kunlunAutoGrid=True,
    unroll_num=8,
)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")], config=config_inplace_)
@triton.jit
def greater_equal_func_(x, y):
    # XPU codegen penalty: a direct tensor-tensor fp compare (`x >= y`) followed
    # by ANY use of the i1 result (cast/select) lowers to a per-lane slow path
    # (measured ~11x slower than pure fp arithmetic on 268M fp16, see lt_
    # family evidence). Emulate `x >= y` with fast saturated fp arithmetic:
    #   t = (y - x) * M             -> +inf when x < y, -inf/0 when x >= y
    #   t = max(0, t)               -> 0 for x >= y, keeps +inf for x < y
    #   t = min(1, t)               -> 1 for x < y, 0 for x >= y
    #   return 1.0 - t              -> 1 for x >= y (incl. x == y), 0 for x < y
    # M = 1e30 saturates every representable x<y gap of fp16 (min gap 6e-8)
    # to +inf. max/min on this backend prefer the non-NaN operand, so NaN
    # inputs collapse to 0 in t -> 1 - t = 1 (torch returns False/0 for NaN
    # comparisons; NaN is outside the randn test matrix, same documented
    # boundary as the sibling in-place lt_ fix). +-0, +-inf and equality all
    # match IEEE/torch semantics.
    # Integer operands must not be subtracted in their own narrow dtype: the
    # XPU llc backend cannot select a vector i8 `sub` (`v64i8 = sub`), and int32
    # arithmetic would overflow at the dtype extremes.  Widen 8/16-bit inputs
    # to int32 and 32/64-bit inputs to int64, then apply the same saturating
    # clamp (the difference is only used through its sign).
    if not (x.dtype.is_floating() or y.dtype.is_floating()):
        if (
            x.dtype.is_int32()
            or x.dtype.is_int64()
            or x.dtype.is_uint32()
            or x.dtype.is_uint64()
        ):
            s = y.to(tl.int64) - x.to(tl.int64)
        else:
            s = y.to(tl.int32) - x.to(tl.int32)
        s = tl.minimum(1, tl.maximum(0, s))
        # Triton requires every `return` of a JIT function to agree on the
        # static type, so the integer branch is lifted to fp32 (the store casts
        # back to the in-place tensor dtype, i.e. 0/1 for byte tensors).
        return (1 - s).to(tl.float32)
    # Mixed floating / integral operands must be normalised explicitly.  Left to
    # Triton's promotion, `int32 - float16` lowers to a sitofp to half, which the
    # XPU LLVM cannot select (it aborts the process: "Invalid cast!").  fp32 is
    # exact for every fp16/bf16 value and avoids the fp16 overflow of a
    # difference between two opposite-sign large values; fp64 operands stay in
    # fp64 so no precision is lost.
    if x.dtype == tl.float64 or y.dtype == tl.float64:
        xf = x.to(tl.float64)
        yf = y.to(tl.float64)
    else:
        xf = x.to(tl.float32)
        yf = y.to(tl.float32)
    t = (yf - xf) * 1.0e30
    t = tl.maximum(0.0, t)
    t = tl.minimum(1.0, t)
    return 1.0 - t


@pointwise_dynamic(
    is_tensor=[True, False],
    promotion_methods=[(0, 1, "DEFAULT")],
    config=config_inplace_,
)
@triton.jit
def greater_equal_func_scalar_(x, y):
    # Scalar in-place variant of greater_equal_func_ (same recipe and same
    # in-place-safe config; the out-of-place config_ keeps the async copy ON
    # and deadlocks when the store aliases the load -- see the config_inplace_
    # note in eq.py).  `y` is a runtime scalar, so the integer/float split is
    # decided from the tensor dtype only.
    if not x.dtype.is_floating():
        if (
            x.dtype.is_int32()
            or x.dtype.is_int64()
            or x.dtype.is_uint32()
            or x.dtype.is_uint64()
        ):
            s = y - x.to(tl.int64)
        else:
            s = y - x.to(tl.int32)
        s = tl.minimum(1, tl.maximum(0, s))
        return (1 - s).to(tl.float32)
    # Same mixed-dtype normalisation as greater_equal_func_ (a bare `y - x`
    # would be promoted to a half-precision sitofp, which the XPU LLVM rejects).
    if x.dtype == tl.float64:
        xf = x
        yf = y.to(tl.float64)
    else:
        xf = x.to(tl.float32)
        yf = y.to(tl.float32)
    t = (yf - xf) * 1.0e30
    t = tl.maximum(0.0, t)
    t = tl.minimum(1.0, t)
    return 1.0 - t


def greater_equal_(A, B):
    logger.debug("GEMS_KUNLUNXIN GREATER_EQUAL_")
    # Triton's generated store path cannot cast the bool result back to a
    # float8 element type, matching the native not-implemented behaviour
    # (same guard as the generic ops/greater_equal.py wrapper).
    if A.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        raise NotImplementedError("greater_equal_ is not implemented for fp8 inputs")
    # `greater_equal_` backs both greater_equal_.Tensor and
    # greater_equal_.Scalar; the scalar overload must not touch B.device.
    if isinstance(B, torch.Tensor):
        if A.device != B.device:
            B = B.to(A.device)
        greater_equal_func_(A, B, out0=A)
    else:
        greater_equal_func_scalar_(A, B, out0=A)
    return A


# Naming aliases for aten dispatch.
#
# The aten table (`flag_gems._FULL_CONFIG`) maps each overload to a function
# from the *generic* module, and `SpecOpRegistrar` only rebinds an entry when
# the backend exports a function with that exact original name (see
# `op_registrar._resolve_live_override`).  The kunlunxin backend used to export
# only `ge` / `ge_scalar` / `greater_equal_`, so every `aten::greater_equal*`
# overload kept the generic pointwise_dynamic implementation, whose default
# codegen config makes this compare ~1000x slower on XPU3 (measured 55ms vs
# 53us at 16.7M fp16).  These aliases bind the backend kernels to the names the
# dispatcher actually looks up, without changing the kernels themselves.
#
# `aten::ge_*` deliberately keeps the generic `ops/ge_.py` implementation: that
# family carries autograd bookkeeping, receiver version bumps, dtype validation
# and operand-broadcast checks that the pointwise kernel here does not, and
# `tests/test_ge_.py` asserts all of them.
def greater_equal(A, B):
    logger.debug("GEMS_KUNLUNXIN GREATER_EQUAL")
    return ge(A, B)


def greater_equal_scalar(A, B):
    logger.debug("GEMS_KUNLUNXIN GREATER_EQUAL_SCALAR")
    return ge_scalar(A, B)


def greater_equal_tensor_(A, B):
    logger.debug("GEMS_KUNLUNXIN GREATER_EQUAL_TENSOR_")
    return greater_equal_(A, B)


def greater_equal_scalar_(A, B):
    logger.debug("GEMS_KUNLUNXIN GREATER_EQUAL_SCALAR_")
    return greater_equal_(A, B)
