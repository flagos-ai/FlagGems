import logging
import math
import struct

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from flag_gems.ops.fmod import fmod_scalar as _generic_fmod_scalar
from flag_gems.ops.fmod import fmod_scalar_ as _generic_fmod_scalar_
from flag_gems.ops.fmod import fmod_tensor as _generic_fmod_tensor
from flag_gems.ops.fmod import fmod_tensor_ as _generic_fmod_tensor_
from flag_gems.utils import tl_extra_shim
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.libentry import libentry
from flag_gems.utils.scalar_promotion import promoted_dtypes

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=True,
    kunlunAutoGrid=False,
    unroll_num=8,
)


@triton.jit
def _fix_zero_sign(r, x):
    # fmod's result sign always follows the dividend, including an exact
    # -0.0 remainder that XPU fmod lowering returns as +0.0. Compose
    # (|r|, sign(x)) from raw bits instead of testing r == 0: XPU compares
    # treat fp32 subnormals as zero and would replace a valid subnormal
    # remainder with signed zero.
    rb = r.to(tl.int32, bitcast=True)
    xi = x.to(tl.int32, bitcast=True)
    return ((rb & 0x7FFFFFFF) | (xi & (-2147483648))).to(tl.float32, bitcast=True)


@triton.jit
def _fmod(x, y):
    # Correctly-rounded trunc-based fmod via exact FMA residual + bitwise off-by-one fix.
    #
    # q = trunc(div_rn(x, y)): the correctly-rounded fp32 quotient is truncated toward
    # zero. It differs from trunc(x/y) by +/-1 only when x/y sits within half an ulp of
    # an integer (~1e-5 per-lane rate). In that off-by-one case the exact residual
    # r = fma(-q, y, x) (= x - q*y, single-rounded) is tiny with sign(r) != sign(x).
    # fire (int -1/0) detects it: sign bits differ AND r != 0.
    # o = r + copysign(|y|, x) on fire gives the true remainder exactly.
    # All in int/bitwise ops: cheaper than the float compare/select family on this backend.
    #
    # This is only exact while trunc(x/y) fits fp32 (|x/y| < 2**24); the scalar
    # entry points below guard the divisor/quotient ranges that need it.
    q = tl.div_rn(x, y).to(tl.int32).to(tl.float32)
    r = tl.fma(-q, y, x)
    oi = r.to(tl.int32, bitcast=True)
    xi = x.to(tl.int32, bitcast=True)
    fire = ((oi ^ xi) >> 31) & ((oi | -oi) >> 31)
    cs_i = tl.abs(y).to(tl.int32, bitcast=True) | ((xi >> 31) << 31)
    res = r + (cs_i & fire).to(tl.float32, bitcast=True)
    return _fix_zero_sign(res, x)


@triton.jit
def _fmod_pow2(x, y):
    # Exact fmod for a normal power-of-two divisor y = 2**e (the scalar guard
    # restricts e >= -102 so no subnormal remainder is flushed in fp32).
    #
    # div_rn(x, y) is exact for a power-of-two divisor, so q = trunc(x/y) and
    # the FMA residual is the exact remainder while |x/y| < 2**24. When
    # |x/y| >= 2**24, |x| >= 2**(e+24) implies ulp(x) is a multiple of 2**e,
    # so x is an exact multiple of y and the remainder is zero; no
    # quotient-boundary correction is needed. Subnormal x is below every
    # normal power of two and is returned unchanged (fp32 arithmetic can flush
    # it, so its bits are copied directly); inf/nan x maps to nan.
    xi = x.to(tl.int32, bitcast=True)
    q = tl.div_rn(x, y)
    qf = q.to(tl.int32).to(tl.float32)
    r = tl.fma(-qf, y, x)
    rb = r.to(tl.int32, bitcast=True)
    # fmod carries the dividend sign for a zero remainder; compose the sign
    # bit from xi before the branches so the pow2 scalar path stays vectorized.
    rb = (rb & 0x7FFFFFFF) | (xi & (-2147483648))
    # |q| >= 2**24 via raw float exponent bits (keeps this an integer compare).
    qbig = (q.to(tl.int32, bitcast=True) & 0x7FFFFFFF) >= 0x4B800000
    # Integer bitwise blends instead of tl.where: selects are slow on this backend.
    m = -(qbig.to(tl.int32))
    rb = (rb & ~m) | ((xi & (-2147483648)) & m)  # big quotient -> signed zero
    e = xi & 0x7F800000
    m = -((e == 0).to(tl.int32))
    rb = (rb & ~m) | (xi & m)  # subnormal / zero x -> x
    m = -((e == 0x7F800000).to(tl.int32))
    rb = (rb & ~m) | ((0x7FC00000 | (xi & (-2147483648))) & m)  # inf / nan x -> nan
    return rb.to(tl.float32, bitcast=True)


@pointwise_dynamic(
    is_tensor=[True, True], promotion_methods=[(0, 1, "DEFAULT")], config=config_
)
@triton.jit
def fmod_func(x, y):
    dtype = x.dtype
    if dtype.is_int():
        # C-style truncated remainder; matches ATen for integer tensors and
        # keeps full integer precision (no fp32 roundtrip).
        return (x % y).to(dtype)
    # libdevice fmodf is exact over the full fp32 range; the div_rn/FMA path
    # is only exact while |x/y| < 2**24. This layout fallback is not the
    # benchmarked contiguous path.
    xf = x.to(tl.float32)
    r = tl_extra_shim.fmod(xf, y.to(tl.float32))
    return _fix_zero_sign(r, xf).to(dtype)


@pointwise_dynamic(
    is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")], config=config_
)
@triton.jit
def fmod_func_tensor_scalar(x, y):
    dtype = x.dtype
    return _fmod(x.to(tl.float32), y.to(tl.float32)).to(dtype)


@pointwise_dynamic(
    is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")], config=config_
)
@triton.jit
def fmod_func_tensor_scalar_libdevice(x, y):
    # Exactly-rounded fp32 fmod over the whole dtype range (libdevice fmodf).
    dtype = x.dtype
    xf = x.to(tl.float32)
    r = tl_extra_shim.fmod(xf, y.to(tl.float32))
    return _fix_zero_sign(r, xf).to(dtype)


@pointwise_dynamic(
    is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")], config=config_
)
@triton.jit
def fmod_func_tensor_scalar_pow2(x, y):
    dtype = x.dtype
    return _fmod_pow2(x.to(tl.float32), y.to(tl.float32)).to(dtype)


@triton.jit
def _fmod_fast(a, b):
    # Trunc-based quotient + FMA residual with the quotient-bound correction.
    # Exact for finite normal operands while |a/b| < 2**24; larger quotients
    # are flagged and repaired by the fix pass below.
    qf = tl.div_rn(a, b)
    q = qf.to(tl.int32).to(tl.float32)
    r = tl.fma(-q, b, a)
    oi = r.to(tl.int32, bitcast=True)
    xi = a.to(tl.int32, bitcast=True)
    fire = ((oi ^ xi) & (oi | -oi)) >> 31
    ya = tl.abs(b).to(tl.int32, bitcast=True)
    cs_i = ya | (xi & (-2147483648))
    return r + (cs_i & fire).to(tl.float32, bitcast=True), qf


@pointwise_dynamic(
    is_tensor=[True, True],
    promotion_methods=[(0, 1, "DEFAULT"), (0, 1, "DEFAULT")],
    config=config_,
)
@triton.jit
def fmod_fast_func(x, y):
    a = x.to(tl.float32)
    b = y.to(tl.float32)
    res, qf = _fmod_fast(a, b)
    qbits = qf.to(tl.int32, bitcast=True) & 0x7FFFFFFF
    bad = qbits >= 0x4B800000
    return res.to(x.dtype), bad.to(tl.uint8)


@libentry()
@triton.jit
def _fmod_fast_f32_kernel(
    in0_ptr: tl.tensor,
    in1_ptr: tl.tensor,
    out0_ptr: tl.tensor,
    out1_ptr: tl.tensor,
    in0_stride0: tl.constexpr,
    in1_stride0: tl.constexpr,
    out0_stride0: tl.constexpr,
    out1_stride0: tl.constexpr,
    s0: tl.constexpr,
    num_tasks: tl.constexpr,
    tiles_per_cta: tl.constexpr,
    tile_size: tl.constexpr,
    one_tile_per_cta: tl.constexpr,
    in0_broadcast: tl.constexpr,
    in1_broadcast: tl.constexpr,
):
    # Dense FP32/BF16 fast kernel matching the 1D pointwise tile geometry.
    pid = ext.program_id(0)
    tid = pid * tile_size + tl.arange(0, tile_size)
    mask = tid < num_tasks
    in0 = tl.load(in0_ptr + tid * in0_stride0, mask=mask).to(in0_ptr.type.element_ty)
    in1 = tl.load(in1_ptr + tid * in1_stride0, mask=mask).to(in1_ptr.type.element_ty)
    a = in0.to(tl.float32)
    b = in1.to(tl.float32)
    qf = tl.div_rn(a, b)
    q = qf.to(tl.int32).to(tl.float32)
    r = tl.fma(-q, b, a)
    oi = r.to(tl.int32, bitcast=True)
    xi = a.to(tl.int32, bitcast=True)
    fire = ((oi ^ xi) & (oi | -oi)) >> 31
    ya = tl.abs(b).to(tl.int32, bitcast=True)
    cs_i = ya | (xi & (-2147483648))
    res = r + (cs_i & fire).to(tl.float32, bitcast=True)
    qbits = qf.to(tl.int32, bitcast=True) & 0x7FFFFFFF
    bad = qbits >= 0x4B800000
    tl.store(out0_ptr + tid * out0_stride0, res.to(in0.dtype), mask=mask)
    tl.store(out1_ptr + tid * out1_stride0, bad.to(tl.uint8), mask=mask)


@triton.jit
def _or_reduce(a, b):
    return a | b


@libentry()
@triton.jit
def _fmod_scan_flags(FLAGS32, BF, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(FLAGS32 + offs)
    anyb = tl.reduce(v, 0, _or_reduce)
    tl.store(BF + pid, (anyb != 0).to(tl.uint8))


@libentry()
@triton.jit(do_not_specialize=["N", "NF"])
def _fmod_fix_blocks(
    A,
    B,
    Out,
    BF,
    N,
    NF,
    PARTS: tl.constexpr,
    SUB: tl.constexpr,
    NSUB: tl.constexpr,
):
    # Fan each flagged super-block out across PARTS CTAs (each scans its own
    # BF flag once, so an all-zero flag array stays a cheap early exit).
    pid = tl.program_id(0)
    bid = pid // PARTS
    part = pid - bid * PARTS
    if bid < NF:
        if tl.load(BF + bid) != 0:
            for j in range(NSUB // PARTS):
                s = part + j * PARTS
                offs = (bid * (NSUB * SUB) + s * SUB).to(tl.int32) + tl.arange(0, SUB)
                mask = offs < N
                a = tl.load(A + offs, mask=mask)
                b = tl.load(B + offs, mask=mask)
                af = a.to(tl.float32)
                r = tl_extra_shim.fmod(af, b.to(tl.float32))
                r = _fix_zero_sign(r, af).to(Out.dtype.element_ty)
                tl.store(Out + offs, r, mask=mask)


@libentry()
@triton.jit
def _fmod_small_float(A, B, Out, N: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(A + offs, mask=mask)
    b = tl.load(B + offs, mask=mask)
    af = a.to(tl.float32)
    r = tl_extra_shim.fmod(af, b.to(tl.float32))
    r = _fix_zero_sign(r, af).to(a.dtype)
    tl.store(Out + offs, r, mask=mask)


_FMOD_FAST_SB = 524288
_FMOD_FAST_SUB = 16384
_FMOD_FAST_NSUB = _FMOD_FAST_SB // _FMOD_FAST_SUB
_FMOD_FIX_PARTS = 2
_FMOD_FAST_MIN_N = 65536


def _fmod_fast_run(A, B, out):
    n = A.numel()
    nf = (n + _FMOD_FAST_SB - 1) // _FMOD_FAST_SB
    padded = nf * _FMOD_FAST_SB
    flag_store = torch.empty(padded, dtype=torch.uint8, device=A.device)
    if padded > n:
        # The kernel masks its flag stores at n; zero the tail so the
        # int32/byte block scan never sees uninitialized bytes.
        flag_store[n:].zero_()
    flags = flag_store[:n].view(A.shape)
    if A.dtype == torch.float16:
        fmod_fast_func(A, B, out0=out, out1=flags)
    else:
        tile_size = triton.next_power_of_2((n + 11) // 12)
        if tile_size == 32768:
            tile_size = 16384
            grid = ((n + tile_size - 1) // tile_size, 1, 1)
        else:
            grid = (12, 1, 1)
        _fmod_fast_f32_kernel[grid](
            A,
            B,
            out,
            flags,
            1,
            1,
            1,
            1,
            n,
            n,
            in0_broadcast=False,
            in1_broadcast=False,
            tiles_per_cta=1,
            tile_size=tile_size,
            one_tile_per_cta=True,
            num_warps=16,
            buffer_size_limit=4096,
            isCloseVectorization=True,
            unroll_num=8,
        )
    block_flags = torch.empty(nf, dtype=torch.uint8, device=A.device)
    _fmod_scan_flags[(nf,)](
        flag_store.view(torch.int32),
        block_flags,
        _FMOD_FAST_SB // 4,
        num_warps=8,
    )
    _fmod_fix_blocks[(nf * _FMOD_FIX_PARTS,)](
        A,
        B,
        out,
        block_flags,
        n,
        nf,
        _FMOD_FIX_PARTS,
        _FMOD_FAST_SUB,
        _FMOD_FAST_NSUB,
        num_warps=8,
        buffer_size_limit=4096,
        isCloseVectorization=True,
        unroll_num=8,
    )
    return out


_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

_SCALAR_ROUND_CACHE = {}


def _scalar_exact_in_dtype(b, dtype):
    """Return True when Python float ``b`` is already representable in dtype."""
    if dtype == torch.float64:
        return True
    try:
        if dtype == torch.float32:
            return struct.unpack("<f", struct.pack("<f", b))[0] == b
        if dtype == torch.float16:
            return struct.unpack("<e", struct.pack("<e", b))[0] == b
        if dtype == torch.bfloat16:
            f32 = struct.unpack("<f", struct.pack("<f", b))[0]
            if f32 != b:
                return False
            bits = struct.unpack("<I", struct.pack("<f", f32))[0]
            return (bits & 0xFFFF) == 0
    except (OverflowError, struct.error):
        return False
    return False


def _round_scalar_to_dtype(B, dtype):
    """Round a Python scalar to the tensor storage dtype before opmath.

    ATen promotes a Python scalar into the tensor dtype first (e.g. -0.999
    becomes -1.0 for bfloat16) and only then evaluates fmod in fp32 opmath.
    """
    if not dtype.is_floating_point or not isinstance(B, (bool, int, float)):
        return B
    try:
        b = float(B)
    except OverflowError:
        return B
    if not math.isfinite(b):
        return b
    if _scalar_exact_in_dtype(b, dtype):
        return b
    key = (dtype, b)
    cached = _SCALAR_ROUND_CACHE.get(key)
    if cached is not None:
        return cached
    rounded = torch.tensor(B, dtype=dtype).item()
    if len(_SCALAR_ROUND_CACHE) >= 4096:
        _SCALAR_ROUND_CACHE.clear()
    _SCALAR_ROUND_CACHE[key] = rounded
    return rounded


def _reject_bool(*operands):
    for op in operands:
        if isinstance(op, torch.Tensor) and op.dtype == torch.bool:
            raise NotImplementedError("\"fmod_cuda\" not implemented for 'Bool'")


def fmod_tensor(A, B):
    logger.debug("GEMS FMOD_TENSOR")
    if (
        A.dtype == torch.float64
        or B.dtype == torch.float64
        or (torch.is_grad_enabled() and (A.requires_grad or B.requires_grad))
    ):
        return _generic_fmod_tensor(A, B)
    if (
        isinstance(B, torch.Tensor)
        and A.dtype == B.dtype
        and A.dtype in _FLOAT_DTYPES
        and A.shape == B.shape
        and A.is_contiguous()
        and B.is_contiguous()
    ):
        n = A.numel()
        if n <= _FMOD_FAST_MIN_N:
            if n == 0:
                return A.new_empty(A.shape)
            out = A.new_empty(A.shape)
            _fmod_small_float[((n + 511) >> 9,)](A, B, out, n, 512, num_warps=4)
            return out
        return _fmod_fast_run(A, B, A.new_empty(A.shape))
    if A.dtype == torch.bool or (isinstance(B, torch.Tensor) and B.dtype == torch.bool):
        raise NotImplementedError("\"fmod_cuda\" not implemented for 'Bool'")
    if isinstance(B, torch.Tensor) and A.dtype != B.dtype:
        _, result = promoted_dtypes(A, B, allow_fp8_storage=True)
        if result == torch.bool:
            raise NotImplementedError("\"fmod_cuda\" not implemented for 'Bool'")
        A = A.to(result)
        B = B.to(result)
        if (
            A.dtype in _FLOAT_DTYPES
            and A.shape == B.shape
            and A.is_contiguous()
            and B.is_contiguous()
        ):
            n = A.numel()
            if n <= _FMOD_FAST_MIN_N:
                if n == 0:
                    return A.new_empty(A.shape)
                out = A.new_empty(A.shape)
                _fmod_small_float[((n + 511) >> 9,)](A, B, out, n, 512, num_warps=4)
                return out
            return _fmod_fast_run(A, B, A.new_empty(A.shape))
    return fmod_func(A, B)


def _pow2_divisor(B):
    """Return |B| as an exact normal fp32 power of two, else None."""
    if not isinstance(B, (bool, int, float)):
        return None
    try:
        b = float(B)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(b) or b == 0.0:
        return None
    a = abs(b)
    m, e = math.frexp(a)
    if m != 0.5:  # not a power of two
        return None
    e -= 1
    # _fmod_pow2 requires a normal power-of-two divisor; anything outside the
    # fp32 normal range falls back to libdevice. Very small divisors (e < -102)
    # can yield a subnormal remainder that XPU FMA flushes to zero, so those
    # also take the exact libdevice scalar path.
    if e < -102 or e > 127:
        return None
    return a


def fmod_scalar(A, B):
    logger.debug("GEMS FMOD_SCALAR")
    if A.dtype == torch.float64 or (not A.is_floating_point() and isinstance(B, float)):
        return _generic_fmod_scalar(A, B)
    _reject_bool(A, B)
    if A.dtype in _FLOAT_DTYPES:
        br = _round_scalar_to_dtype(B, A.dtype)
        pw = _pow2_divisor(br)
        if pw is not None:
            # Exact, branch-free fast path for power-of-two divisors (e.g. 0.5).
            return fmod_func_tensor_scalar_pow2(A, pw)
        # Exact over the full dtype range for every other divisor (including
        # non-power-of-two and non-finite scalars).
        return fmod_func_tensor_scalar_libdevice(A, br)
    if not A.is_floating_point():
        _, result = promoted_dtypes(A, B, allow_fp8_storage=False)
        if result == torch.bool:
            raise NotImplementedError("\"fmod_cuda\" not implemented for 'Bool'")
        if result != A.dtype:
            return fmod_scalar(A.to(result), B)
    return fmod_func_tensor_scalar_libdevice(A, B)


def fmod_tensor_(A, B):
    logger.debug("GEMS FMOD_TENSOR_")
    if A.dtype == torch.float64 or B.dtype == torch.float64:
        return _generic_fmod_tensor_(A, B)
    if (
        isinstance(B, torch.Tensor)
        and A.dtype == B.dtype
        and A.dtype in _FLOAT_DTYPES
        and A.shape == B.shape
        and A.is_contiguous()
        and B.is_contiguous()
    ):
        n = A.numel()
        if n <= _FMOD_FAST_MIN_N:
            if n == 0:
                return A
            _fmod_small_float[((n + 511) >> 9,)](A, B, A, n, 512, num_warps=4)
            return A
        tmp = A.new_empty(A.shape)
        _fmod_fast_run(A, B, tmp)
        A.copy_(tmp)
        return A
    if A.dtype == torch.bool or (isinstance(B, torch.Tensor) and B.dtype == torch.bool):
        raise NotImplementedError("\"fmod_cuda\" not implemented for 'Bool'")
    if isinstance(B, torch.Tensor) and A.dtype != B.dtype:
        _, result = promoted_dtypes(A, B, allow_fp8_storage=True)
        if result == torch.bool:
            raise NotImplementedError("\"fmod_cuda\" not implemented for 'Bool'")
        if not torch.can_cast(result, A.dtype):
            raise RuntimeError(f"result type {result} cannot be cast to {A.dtype}")
        if result != A.dtype:
            return _generic_fmod_tensor_(A, B)
        B = B.to(A.dtype)
        if (
            A.dtype in _FLOAT_DTYPES
            and A.shape == B.shape
            and A.is_contiguous()
            and B.is_contiguous()
        ):
            n = A.numel()
            if n <= _FMOD_FAST_MIN_N:
                if n == 0:
                    return A
                _fmod_small_float[((n + 511) >> 9,)](A, B, A, n, 512, num_warps=4)
                return A
            tmp = A.new_empty(A.shape)
            _fmod_fast_run(A, B, tmp)
            A.copy_(tmp)
            return A
    return fmod_func(A, B, out0=A)


def fmod_scalar_(A, B):
    logger.debug("GEMS FMOD_SCALAR_")
    if A.dtype == torch.float64:
        return _generic_fmod_scalar_(A, B)
    _reject_bool(A, B)
    if not A.is_floating_point() or isinstance(B, torch.Tensor):
        _, result = promoted_dtypes(A, B, allow_fp8_storage=isinstance(B, torch.Tensor))
        if result == torch.bool:
            raise NotImplementedError("\"fmod_cuda\" not implemented for 'Bool'")
        if not torch.can_cast(result, A.dtype):
            raise RuntimeError(f"result type {result} cannot be cast to {A.dtype}")
    if A.dtype in _FLOAT_DTYPES:
        br = _round_scalar_to_dtype(B, A.dtype)
        pw = _pow2_divisor(br)
        if pw is not None:
            return fmod_func_tensor_scalar_pow2(A, pw, out0=A)
        return fmod_func_tensor_scalar_libdevice(A, br, out0=A)
    if _p80_candidate_supported(A, B):
        return _p80_fmod_scalar_inplace_run(A, B)
    return fmod_func_tensor_scalar(A, B, out0=A)


# ---------------------------------------------------------------------------
# fmod_scalar_ (aten::fmod_.Scalar, in-place) fast path.
#
# Integrated from the generation166 candidate
# (sha256 7ee7bf945cc7b34fe15e023e0721b884dd2e12ca7512893c56fa829182241f37)
# with two correctness repairs against the accepted `_fmod` above:
#   * quotient-boundary off-by-one: reuse `_fmod` (FMA residual + fire mask)
#     instead of the candidate's bare `a - trunc(div_rn(a, b)) * b`;
#   * premature scalar rounding: keep the divisor at fp32 instead of rounding
#     it to the element dtype, matching the float64 master reference used for
#     fp16/bf16.
# Only this in-place scalar entry point uses the candidate; the tensor and
# non-in-place scalar paths above keep the existing implementation.
# ---------------------------------------------------------------------------

_P80_BLOCK = 16384
_P80_WARPS = 8
_P80_BLOCK_S = 1024
_P80_WARPS_S = 4
_P80_SMALL_N = 16384
_P80_DTYPES = (torch.float16, torch.float32, torch.bfloat16, torch.int8, torch.uint8)


@triton.jit
def _p80_rem(a, braw, IS_INT: tl.constexpr):
    if IS_INT:
        return a % braw.to(a.dtype)
    return _fmod(a.to(tl.float32), braw.to(tl.float32)).to(a.dtype)


@triton.jit
def _p80_fmod_scalar_flat(A, BS, N, IS_INT: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    if base + BLOCK <= N:
        a = tl.load(A + offs)
        tl.store(A + offs, _p80_rem(a, BS, IS_INT))
    else:
        mask = offs < N
        a = tl.load(A + offs, mask=mask)
        tl.store(A + offs, _p80_rem(a, BS, IS_INT), mask=mask)


@triton.jit
def _p80_fmod_scalar_strided(
    A,
    BS,
    N,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    t0,
    t1,
    t2,
    t3,
    t4,
    t5,
    NDIM: tl.constexpr,
    IS_INT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    idx = offs
    off = tl.zeros_like(offs).to(tl.int64)
    if NDIM > 5:
        i5 = idx % s5
        idx = idx // s5
        off += (i5 * t5).to(tl.int64)
    if NDIM > 4:
        i4 = idx % s4
        idx = idx // s4
        off += (i4 * t4).to(tl.int64)
    if NDIM > 3:
        i3 = idx % s3
        idx = idx // s3
        off += (i3 * t3).to(tl.int64)
    if NDIM > 2:
        i2 = idx % s2
        idx = idx // s2
        off += (i2 * t2).to(tl.int64)
    if NDIM > 1:
        i1 = idx % s1
        idx = idx // s1
        off += (i1 * t1).to(tl.int64)
    i0 = idx % s0
    off += (i0 * t0).to(tl.int64)
    a = tl.load(A + off, mask=mask)
    tl.store(A + off, _p80_rem(a, BS, IS_INT), mask=mask)


def _p80_collapse(shape, stride):
    sh, st = [], []
    for s, t in zip(shape, stride):
        if s == 1:
            continue
        if sh and st[-1] == t * s:
            sh[-1] *= s
        else:
            sh.append(s)
            st.append(t)
    return sh, st


def _p80_strided(A, B, is_int):
    sh, st = _p80_collapse(A.shape, A.stride())
    if len(sh) > 6:
        for i in range(sh[0]):
            _p80_strided(A[i], B, is_int)
        return
    n = 1
    for s in sh:
        n *= s
    grid = (max(1, (n + _P80_BLOCK - 1) // _P80_BLOCK),)
    nd = len(sh)
    s = sh + [1] * (6 - nd)
    t = st + [0] * (6 - nd)
    _p80_fmod_scalar_strided[grid](
        A,
        B,
        n,
        s[0],
        s[1],
        s[2],
        s[3],
        s[4],
        s[5],
        t[0],
        t[1],
        t[2],
        t[3],
        t[4],
        t[5],
        nd,
        is_int,
        _P80_BLOCK,
        num_warps=_P80_WARPS,
    )


def _p80_fmod_scalar_inplace_run(A, B):
    """Candidate in-place scalar fmod: writes into A and returns A."""
    if A.is_contiguous():
        n = A.numel()
        if n <= _P80_SMALL_N:
            block, warps = _P80_BLOCK_S, _P80_WARPS_S
        else:
            block, warps = _P80_BLOCK, _P80_WARPS
        is_int = not A.is_floating_point()
        grid = (max(1, (n + block - 1) // block),)
        _p80_fmod_scalar_flat[grid](A, B, n, is_int, block, num_warps=warps)
        return A

    if A.numel() == 0:
        grid = (1,)
        _p80_fmod_scalar_flat[grid](
            A, B, 0, not A.is_floating_point(), _P80_BLOCK, num_warps=_P80_WARPS
        )
        return A
    _p80_strided(A, B, not A.is_floating_point())
    return A


def _p80_candidate_supported(A, B):
    """Accept only the dtype/scalar classes this fast path is verified for.

    Everything else (bool/complex/fp64 tensors, tensor or non-finite/zero
    divisors, out-of-range integer divisors) keeps the pre-existing FlagGems
    implementation, so the candidate adds no new contract surface.
    """
    dtype = A.dtype
    if dtype not in _P80_DTYPES:
        return False
    if isinstance(B, bool) or torch.is_tensor(B):
        return False
    try:
        b = float(B)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(b):
        return False
    if dtype == torch.int8:
        return -128.0 <= b <= 127.0
    if dtype == torch.uint8:
        return 0.0 < b <= 255.0
    return b != 0.0
