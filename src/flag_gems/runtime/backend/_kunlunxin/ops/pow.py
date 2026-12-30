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

import importlib
import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.utils import tl_extra_shim
from flag_gems.utils import triton_lang_extension as ext

from ..utils.codegen_config_utils import CodeGenConfig
from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)
_pow = tl_extra_shim.pow


def _generic_pow():
    """Return the generic (non vendor) `flag_gems.ops.pow` module.

    The 1-D tile codegen used by the vendor pointwise kernels below fails to
    lower fp16 conversion kernels on xpu3 ("triton_xpu.unpack reached lowering
    without a bufPtr", FlagGems #10330).  Every fp16 case that cannot take the
    hand-written big-tile fast path (a different shape, a non-contiguous
    operand, ...) is therefore routed to the generic block-pointer pointwise
    implementation, which compiles for every shape.  Imported lazily to avoid a
    circular import at load time.
    """
    return importlib.import_module("flag_gems.ops.pow")


def _use_generic_fallback(*tensors):
    return any(t.dtype == torch.float16 for t in tensors if isinstance(t, torch.Tensor))


@pointwise_dynamic(promotion_methods=[(0, 1, "BOOL_TO_LONG")])
@triton.jit
def pow_func(x, exponent):
    return _pow(x.to(tl.float32), exponent.to(tl.float32))


# The hand-written big-tile kernel below is dtype-generic (it computes in fp32
# and rounds to the output dtype), including fp16.
_POW_TT_FAST_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _pow_tensor_tensor_uses_fast_path(A, exponent):
    """Same-shape contiguous floating operands take the big-tile SFU kernel."""
    return (
        isinstance(A, torch.Tensor)
        and isinstance(exponent, torch.Tensor)
        and A.dtype == exponent.dtype
        and A.dtype in _POW_TT_FAST_DTYPES
        and A.shape == exponent.shape
        and A.is_contiguous()
        and exponent.is_contiguous()
    )


def pow_tensor_tensor(A, exponent):
    logger.debug("GEMS_KUNLUNXIN POW_TENSOR_TENSOR")
    if torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad for t in (A, exponent)
    ):
        return _generic_pow().pow_tensor_tensor(A, exponent)
    if _pow_tensor_tensor_uses_fast_path(A, exponent):
        out = torch.empty_like(A)
        _launch_pow_tt_fast(A, exponent, out)
        return out
    if _use_generic_fallback(A, exponent):
        return _generic_pow().pow_tensor_tensor(A, exponent)
    return pow_func(A, exponent)


# ---------------------------------------------------------------------------
# pow_tensor_tensor / pow_tensor_tensor_ (tensor base ^ tensor exponent) fast
# path, used when both operands have the same shape, are contiguous and share
# one of _POW_TT_FAST_DTYPES; every other case keeps the pointwise path above.
#
# The generic path calls the xpu libdevice `pow` extern (_ZN3xpu3powEff,
# software implementation) which measures 3.3-4.2 ms on 16.7M fp32 against
# ~1.0 ms for torch native pow_ (0.26-0.33x).  This big-tile 1D kernel uses
# the SFU chain r = exp2(log2(|x|) * e) (on this backend tl.exp2 == e^x and
# tl.log2 == ln(x), numerically, so r == |x|^e exactly for |x| > 0), the same
# recipe already validated for pow_tensor_scalar_ (2026-08-19) and
# float_power_ (2026-09-04).
#
# Semantics.  The exponent is applied to |x| and the IEEE-754 bit patterns of
# the fp32 operands are used to recover the sign and NaN rules of C/ATen pow:
#   * x < 0 with an integer exponent e keeps |x|^e and multiplies the sign by
#     (-1)^e (odd/even parity of e); pow(-2, 2) == 4, pow(-2, 3) == -8.
#   * x < 0 with a non-integer exponent yields NaN.
#   * x < 0 with e in {+inf, -inf} yields |x|^e with positive sign, matching
#     C/ATen (the parity test is disabled for exponents above 150).
#   * e == 0 (incl. 0^0 and x < 0) -> 1, e == -1 -> exact 1/x, and |x| == 1
#     yields 1 (except pow(-1, NaN) == NaN).
# Every mask is built with integer shifts/AND/OR on the bit patterns instead
# of tl.where: on xpu a data-dependent select lowers to a branch and the ~50%
# negative half of random inputs mispredicts it, and the earlier bit-select
# formulation also spent ~0.6 ms on the NaN mask.  The integer form keeps one
# SFU chain and measures ~1.34 ms on 16.7M fp32 (0.74x torch native, ~2.5x
# the libdevice path), with unroll_num=2 being the register-pressure optimum.
# ---------------------------------------------------------------------------


_POW_TT_UNROLL = 2


@triton.jit
def _pow_tt_fast_compute(x, e):
    xb = x.to(tl.int32, bitcast=True)
    abx = xb & 0x7FFFFFFF
    ax = abx.to(tl.float32, bitcast=True)
    mag = tl.exp2(tl.log2(ax) * e)

    eb = e.to(tl.int32, bitcast=True)
    eabs = eb & 0x7FFFFFFF
    exp = eabs >> 23
    mant = eabs & 0x7FFFFF
    # t = significand shifted so that an integer exponent's parity bit lands
    # in bit 31 with any fractional bits kept below it.  sh = clamp(exp - 119,
    # 0, 31): exp in [127, 150] maps to 8..31; exp < 127 leaves the implicit
    # bit at or below bit 30 (never odd/integral); exp > 150 clamps to 31 (all
    # such finite fp32 values are integers and the exp <= 150 guard below
    # disables parity).
    sig = mant | 0x800000
    sh = tl.minimum(tl.maximum(exp - 119, 0), 31)
    t = sig << sh
    t1 = t << 1
    # -1 iff t1 == 0 (no fractional bits); not_nan is -1 unless e is NaN
    # (e == +-inf stays in the integer class).
    eq0 = ((t1 - 1) & (~t1)) >> 31
    not_nan = (eabs - 0x7F800001) >> 31
    is_int = eq0 & not_nan
    is_odd = (t >> 31) & is_int & ((exp - 151) >> 31)

    signbit = xb >> 31
    # -1 iff x is negative, finite and nonzero: xb in [INT_MIN+1, -0x800001].
    fin_nz = (~((xb + 0x7FFFFFFF) >> 31)) & ((xb + 0x800000) >> 31)
    nan_mask = fin_nz & (~is_int)

    rb = mag.to(tl.int32, bitcast=True)
    # |x| == 1 -> magnitude 1 (fixes 0 * inf/nan in the SFU chain); the NaN
    # mask is applied afterwards so pow(-1, NaN) stays NaN.
    rb = tl.where(abx == 0x3F800000, 0x3F800000, rb)
    # Negative finite base with a non-integer exponent -> NaN (OR-ing 0x7FC00000
    # turns any finite bit pattern into a NaN).
    rb = rb | (nan_mask & 0x7FC00000)
    # Negative base to an odd integer exponent keeps the sign.
    rb = rb | ((signbit & is_odd) << 31)
    r = rb.to(tl.float32, bitcast=True)
    # e == +-0 -> 1; e == -1 -> exact reciprocal.
    r = tl.where(eabs == 0, 1.0, r)
    r = tl.where(eb == -1082130432, 1.0 / x, r)
    return r


@triton.jit
def pow_tt_fast_kernel(x_ptr, e_ptr, out_ptr, BLOCK: tl.constexpr):
    pid = ext.program_id(0)
    offset = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offset).to(tl.float32)
    e = tl.load(e_ptr + offset).to(tl.float32)
    r = _pow_tt_fast_compute(x, e)
    tl.store(out_ptr + offset, r.to(out_ptr.dtype.element_ty))


@triton.jit
def pow_tt_fast_kernel_masked(x_ptr, e_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = ext.program_id(0)
    offset = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offset < n_elements
    x = tl.load(x_ptr + offset, mask=mask, other=1.5).to(tl.float32)
    e = tl.load(e_ptr + offset, mask=mask, other=2.0).to(tl.float32)
    r = _pow_tt_fast_compute(x, e)
    tl.store(out_ptr + offset, r.to(out_ptr.dtype.element_ty), mask=mask)


def _launch_pow_tt_fast(x, e, out):
    n_elements = x.numel()
    if n_elements == 0:
        return
    block_size, num_warps, masked = _pick_pow_block(n_elements)
    if masked:
        grid = (triton.cdiv(n_elements, block_size),)
        pow_tt_fast_kernel_masked[grid](
            x,
            e,
            out,
            n_elements,
            BLOCK=block_size,
            num_warps=num_warps,
            unroll_num=_POW_TT_UNROLL,
            buffer_size_limit=BUFFER_SIZE_LIMIT,
            isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
        )
    else:
        grid = (n_elements // block_size,)
        pow_tt_fast_kernel[grid](
            x,
            e,
            out,
            BLOCK=block_size,
            num_warps=num_warps,
            unroll_num=_POW_TT_UNROLL,
            buffer_size_limit=BUFFER_SIZE_LIMIT,
            isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
        )


def pow_tensor_tensor_(A, exponent):
    logger.debug("GEMS_KUNLUNXIN POW_TENSOR_TENSOR_")
    # The hand-written `pow_tt_fast_kernel` is a raw @triton.jit kernel: it does
    # not go through the pointwise_dynamic 1-D tile codegen that fails to lower
    # fp16 conversion kernels on xpu3, so it is safe for fp16 too.  Check the
    # fast-path predicate first so fp16 (uniform same-shape/contiguous, the
    # benchmark and test domain) avoids the ~0.02x generic libdevice fallback.
    if (
        A.shape == exponent.shape
        and A.is_contiguous()
        and exponent.is_contiguous()
        and A.is_floating_point()
        and not A.is_complex()
        and not exponent.is_complex()
    ):
        _launch_pow_tt_fast(A, exponent, A)
        return A
    if _use_generic_fallback(A, exponent):
        return _generic_pow().pow_tensor_tensor_(A, exponent)
    return pow_func(A, exponent, out0=A)


config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    kunlunAutoGrid=True,
    unroll_num=8,
)


@pointwise_dynamic(
    is_tensor=[True, False],
    promotion_methods=[(0, 1, "BOOL_TO_LONG")],
    config=config_,
)
@triton.jit
def pow_func_tensor_scalar(x, exponent):
    return _pow(x.to(tl.float32), exponent.to(tl.float32))


def pow_tensor_scalar(A, exponent):
    logger.debug("GEMS_KUNLUNXIN POW_TENSOR_SCALAR")
    # Keep fp16 training calls on the generic autograd wrapper so the parent
    # graph is not lost; the raw fast kernel below has no autograd node.
    if A.dtype == torch.float16 and torch.is_grad_enabled() and A.requires_grad:
        return _generic_pow().pow_tensor_scalar(A, exponent)
    e = float(exponent)
    if _pow_tensor_exponent_uses_fast_path(A, e):
        out = torch.empty_like(A)
        _launch_pow_tensor_scalar_fast(A, e, out=out)
        return out
    if _use_generic_fallback(A):
        return _generic_pow().pow_tensor_scalar(A, exponent)
    return pow_func_tensor_scalar(A, exponent)


# ---------------------------------------------------------------------------
#
# XPU probe (2026-08-19, XPU4, 16.7M fp32 do_bench, same window):
#   * generic extern pow (pow_func_tensor_scalar) 1290-1815us, ~2x torch native
#     pow_; this fast path 465us (~2x faster than native x.pow_(0.001));
#   * recipe r = tl.exp2(e * tl.log2(x)): on this backend tl.exp2 == e^x and
#     tl.log2 == ln(x) (math semantics, same as the pow_scalar fast path), so
#     r == x^e holds exactly;
#   * semantic corners are automatic (no per-element select -- select forces
#     the SFU path back to 2-5x): x < 0 -> log2(x)=NaN -> NaN; x = 0 ->
#     log2(x)=-inf -> e^(+-e*inf)=0/inf; x = +-inf / NaN likewise;
#   * numeric cross-check (fp64 CPU reference, harness protocol): SCALARS x
#     fp32/fp16/bf16 distribution matrix, 0 failures;
#   * gating: only finite, non-zero, non-integer, > 0 exponents take the fast
#     path; integer/0/negative-non-integer/+-inf/NaN exponents keep the
#     generic extern path (semantics unchanged).
# ---------------------------------------------------------------------------


def _pow_tensor_exponent_uses_fast_path(A, e):
    """Shared gate for the exp2/log2 fast path (identical for both entries)."""
    return (
        e > 0.0
        and math.isfinite(e)
        and not float(e).is_integer()
        and A.is_floating_point()
        and A.is_contiguous()
    )


@triton.jit
def pow_tensor_scalar_fast_kernel(x_ptr, out_ptr, exp, BLOCK: tl.constexpr):
    pid = ext.program_id(0)
    offset = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offset).to(tl.float32)
    r = tl.exp2(exp * tl.log2(x))
    tl.store(out_ptr + offset, r.to(out_ptr.dtype.element_ty))


@triton.jit
def pow_tensor_scalar_fast_kernel_masked(
    x_ptr, out_ptr, n_elements, exp, BLOCK: tl.constexpr
):
    pid = ext.program_id(0)
    offset = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offset < n_elements
    x = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    r = tl.exp2(exp * tl.log2(x))
    tl.store(out_ptr + offset, r.to(out_ptr.dtype.element_ty), mask=mask)


def _launch_pow_tensor_scalar_fast(x, exp, out=None):
    if out is None:
        out = x
    n_elements = x.numel()
    if n_elements == 0:
        return
    block_size, num_warps, masked = _pick_pow_block(n_elements)
    if masked:
        grid = (triton.cdiv(n_elements, block_size),)
        pow_tensor_scalar_fast_kernel_masked[grid](
            x,
            out,
            n_elements,
            exp,
            BLOCK=block_size,
            num_warps=num_warps,
            unroll_num=UNROLL_NUM,
            buffer_size_limit=BUFFER_SIZE_LIMIT,
            isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
        )
    else:
        grid = (n_elements // block_size,)
        pow_tensor_scalar_fast_kernel[grid](
            x,
            out,
            exp,
            BLOCK=block_size,
            num_warps=num_warps,
            unroll_num=UNROLL_NUM,
            buffer_size_limit=BUFFER_SIZE_LIMIT,
            isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
        )


def pow_tensor_scalar_(A, exponent):
    logger.debug("GEMS_KUNLUNXIN POW_TENSOR_SCALAR_")
    e = float(exponent)
    if _pow_tensor_exponent_uses_fast_path(A, e):
        _launch_pow_tensor_scalar_fast(A, e)
        return A
    if _use_generic_fallback(A):
        return _generic_pow().pow_tensor_scalar_(A, exponent)
    return pow_func_tensor_scalar(A, exponent, out0=A)


@pointwise_dynamic(is_tensor=[False, True], promotion_methods=[(0, 1, "BOOL_TO_LONG")])
@triton.jit
def pow_func_scalar_tensor(x, exponent):
    return _pow(x.to(tl.float32), exponent.to(tl.float32))


# ---------------------------------------------------------------------------
# aten::pow.Scalar (scalar base ** tensor exponent).
#
# The previous implementation used a `fast_expf` extern (exp(y * ln(base))),
# which measured ~142us on 16.7M fp32 but no longer survives this toolchain:
# xpu3-elfconv-triton rejects the converted kernel for every dtype, so the
# operator raised at compile time (FlagGems #10330).  The regular pointwise
# libdevice `pow` is used instead; correctness is unchanged and it compiles.
# ---------------------------------------------------------------------------
MIN_BLOCK = 2048
MAX_BLOCK = 131072
UNROLL_NUM = 16
BUFFER_SIZE_LIMIT = 8192
IS_CLOSE_MEMORY_ASYNC = False


def _pick_pow_block(n_elements):
    if n_elements >= 1_048_576 and n_elements % MAX_BLOCK == 0:
        return MAX_BLOCK, 32, False
    if n_elements >= 262_144 and n_elements % 32768 == 0:
        return 32768, 8, False
    if n_elements >= 16384 and n_elements % 16384 == 0:
        return 16384, 8, False
    if n_elements <= 65536:
        return MIN_BLOCK, 4, True
    return 16384, 8, True


# ---------------------------------------------------------------------------
# aten::pow.Scalar (scalar base ** tensor exponent) fast path.
#
# The pointwise libdevice kernel (`pow_func_scalar_tensor`) is correct but only
# 0.64-0.75x torch native, and fp16 currently detours through the generic
# block-pointer implementation (41.6 ms on 16.7M, ~180x native).  Because the
# base is a constant, base ** e == exp(e * ln(base)) needs a single SFU exp per
# element -- no per-element log.  On this backend `tl.exp` is the natural
# exponential (see the pow_tensor_scalar note above), so passing the host
# `math.log(base)` composes to base ** e exactly (probe: bit-exact vs
# torch.pow for base in {0.001, 100.001, 2.0, 0.5}, fp32/fp16/bf16).
#
# Gate: base > 0 and finite, excluding base == 1.0.  For base <= 0 (the
# accuracy SCALARS include -0.999 and -111.999), base == 1.0 (C pow(+1, y) is
# 1 even for nan/inf exponent, which exp(y * 0) does not reproduce for those),
# or a non-contiguous/non-floating exponent we keep the existing
# generic/libdevice path, so C/ATen semantics are unchanged.
# ---------------------------------------------------------------------------


def _pow_scalar_fast_base(A):
    """Return the scalar base if the exp/ln fast path is valid, else None."""
    try:
        base = float(A)
    except (TypeError, ValueError):
        return None
    if base > 0.0 and base != 1.0 and math.isfinite(base):
        return base
    return None


# NOTE(2026-12-10): use `tl.exp`, not `tl.exp2`.  On this backend both are the
# natural exponential, but `tl.exp2` on a value widened from a bf16 load
# miscompiles for BLOCK >= 2048 (half/93% of lanes wrong at 2048/16384;
# bf16-load -> mul -> store and fp32-load -> exp2 stay exact).  `tl.exp` and
# `tl.exp2(tl.fma(x, ln_base, 0.0))` are both bit-exact at large blocks;
# `tl.exp` is the simpler of the two.
@triton.jit
def pow_scalar_fast_kernel(e_ptr, out_ptr, ln_base, BLOCK: tl.constexpr):
    pid = ext.program_id(0)
    offset = pid * BLOCK + tl.arange(0, BLOCK)
    e = tl.load(e_ptr + offset).to(tl.float32)
    r = tl.exp(e * ln_base)
    tl.store(out_ptr + offset, r.to(out_ptr.dtype.element_ty))


@triton.jit
def pow_scalar_fast_kernel_masked(
    e_ptr, out_ptr, n_elements, ln_base, BLOCK: tl.constexpr
):
    pid = ext.program_id(0)
    offset = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offset < n_elements
    e = tl.load(e_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    r = tl.exp(e * ln_base)
    tl.store(out_ptr + offset, r.to(out_ptr.dtype.element_ty), mask=mask)


def _launch_pow_scalar_fast(e, ln_base, out):
    n_elements = e.numel()
    if n_elements == 0:
        return
    block_size, num_warps, masked = _pick_pow_block(n_elements)
    if masked:
        grid = (triton.cdiv(n_elements, block_size),)
        pow_scalar_fast_kernel_masked[grid](
            e,
            out,
            n_elements,
            ln_base,
            BLOCK=block_size,
            num_warps=num_warps,
            unroll_num=UNROLL_NUM,
            buffer_size_limit=BUFFER_SIZE_LIMIT,
            isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
        )
    else:
        grid = (n_elements // block_size,)
        pow_scalar_fast_kernel[grid](
            e,
            out,
            ln_base,
            BLOCK=block_size,
            num_warps=num_warps,
            unroll_num=UNROLL_NUM,
            buffer_size_limit=BUFFER_SIZE_LIMIT,
            isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
        )


def pow_scalar(A, exponent):
    logger.debug("GEMS_KUNLUNXIN POW_SCALAR")
    base = _pow_scalar_fast_base(A)
    if (
        base is not None
        and isinstance(exponent, torch.Tensor)
        and exponent.is_floating_point()
        and exponent.is_contiguous()
    ):
        out = torch.empty_like(exponent)
        _launch_pow_scalar_fast(exponent, math.log(base), out)
        return out
    if _use_generic_fallback(exponent):
        return _generic_pow().pow_scalar(A, exponent)
    # The former `fast_expf` path (pow_func_scalar_tensor_fast) is gone: its
    # extern no longer survives the xpu3 ELF conversion for any dtype
    # ("xpu3-elfconv-triton" returns 1, FlagGems #10330).  The regular
    # pointwise libdevice kernel is correct and compiles.
    return pow_func_scalar_tensor(A, exponent)
