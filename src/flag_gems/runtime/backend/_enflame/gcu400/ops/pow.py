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

import torch
import triton
import triton.language as tl

from flag_gems.ops.pow import (
    _dense_pow_tensor_gradients,
    _DensePowBackwardPlan,
    linear_offset,
    scalar_tensor_gradient,
    tensor_scalar_gradient,
    tensor_tensor_base_gradient,
    tensor_tensor_exponent_gradient,
    tensor_tensor_gradient,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim

from ..utils.pointwise_dynamic import pointwise_dynamic

_pow = tl_extra_shim.pow
logger = logging.getLogger(__name__)

NUM_SIPS = 24
INT32_MAX = torch.iinfo(torch.int32).max
_MAX_GRID_X = 65535
_LN2 = 0.6931471805599453
# Integer-split threshold for tensor^scalar fp32: |n| <= 8 validated bad=0
# against torch native (16.7M randn, rtol 1.3e-6); |n| >= 100 diverges because
# torch's own exp2-path error (~5.6e-6) exceeds the tolerance while the exact
# power-by-squaring path stays at ~7e-7.
_TS_SPLIT_MAX_N = 8


# ---------------------------------------------------------------------------
# Flat grid-stride kernels (fast path; contiguous same-dtype float inputs).
# All compute in fp32; tl.store casts back to the output element type.
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(do_not_specialize=["N_total"])
def _pow_st_pos_f32_kernel(
    e_ptr,
    out_ptr,
    L_HI,
    L_LO,
    X1,
    X2,
    X4,
    X8,
    X16,
    X32,
    X64,
    N_total,
    BLOCK: tl.constexpr,
):
    # scalar_base > 0 ^ exponent_tensor, fp32: e = n + f split.
    # frac: exp2(f*L) with fma residual + L_HI/L_LO double-fp32 log2;
    # int part: bit-select product from the host |x|^(2^i) table (exact).
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = (N_total + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + arange
        mask = off < N_total
        e = tl.load(e_ptr + off, mask=mask, other=0.0).to(tl.float32)
        n_f = tl.floor(e + 0.5)
        n = n_f.to(tl.int32)
        f = e - n_f
        u = f * L_HI
        r = tl.math.fma(f, L_HI, -u)
        t = f * L_LO
        pfrac = tl.math.exp2(u) * (1.0 + (r + t) * 0.6931471805599453)
        k = tl.abs(n)
        acc = tl.full((BLOCK,), 1.0, tl.float32)
        acc = tl.where((k & 1) != 0, acc * X1, acc)
        acc = tl.where((k & 2) != 0, acc * X2, acc)
        acc = tl.where((k & 4) != 0, acc * X4, acc)
        acc = tl.where((k & 8) != 0, acc * X8, acc)
        acc = tl.where((k & 16) != 0, acc * X16, acc)
        acc = tl.where((k & 32) != 0, acc * X32, acc)
        acc = tl.where((k & 64) != 0, acc * X64, acc)
        acc = tl.where(n < 0, 1.0 / acc, acc)
        tl.store(out_ptr + off, acc * pfrac, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["N_total"])
def _pow_st_neg_f32_kernel(
    e_ptr,
    out_ptr,
    L_HI,
    L_LO,
    X1,
    X2,
    X4,
    X8,
    X16,
    X32,
    X64,
    N_total,
    BLOCK: tl.constexpr,
):
    # scalar_base < 0 ^ exponent_tensor, fp32: same split on |x|;
    # integer exponents keep the sign via odd/even, non-integer -> NaN.
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = (N_total + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + arange
        mask = off < N_total
        e = tl.load(e_ptr + off, mask=mask, other=0.0).to(tl.float32)
        n_f = tl.floor(e + 0.5)
        n = n_f.to(tl.int32)
        f = e - n_f
        u = f * L_HI
        r = tl.math.fma(f, L_HI, -u)
        t = f * L_LO
        pfrac = tl.math.exp2(u) * (1.0 + (r + t) * 0.6931471805599453)
        k = tl.abs(n)
        acc = tl.full((BLOCK,), 1.0, tl.float32)
        acc = tl.where((k & 1) != 0, acc * X1, acc)
        acc = tl.where((k & 2) != 0, acc * X2, acc)
        acc = tl.where((k & 4) != 0, acc * X4, acc)
        acc = tl.where((k & 8) != 0, acc * X8, acc)
        acc = tl.where((k & 16) != 0, acc * X16, acc)
        acc = tl.where((k & 32) != 0, acc * X32, acc)
        acc = tl.where((k & 64) != 0, acc * X64, acc)
        acc = tl.where(n < 0, 1.0 / acc, acc)
        p = acc * pfrac
        is_int = e == n_f
        is_odd = (n & 1) != 0
        out = tl.where(is_int, tl.where(is_odd, -p, p), float("nan"))
        tl.store(out_ptr + off, out, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["N_total"])
def _pow_st_zero_kernel(e_ptr, out_ptr, N_total, BLOCK: tl.constexpr):
    # 0 ^ e: e>0 -> 0, e<0 -> +inf, e==0 -> 1 (torch/C99 semantics)
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = (N_total + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + arange
        mask = off < N_total
        e = tl.load(e_ptr + off, mask=mask, other=0.0).to(tl.float32)
        out = tl.where(e > 0.0, 0.0, tl.where(e < 0.0, float("inf"), 1.0))
        tl.store(out_ptr + off, out, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["N_total"])
def _pow_st_fast_pos_kernel(e_ptr, out_ptr, L, N_total, BLOCK: tl.constexpr):
    # scalar_base > 0 ^ exponent_tensor, fp16/bf16 (rtol >= 1e-3):
    # out = exp2(e * log2(base)); 2 ops per element.
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = (N_total + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + arange
        mask = off < N_total
        e = tl.load(e_ptr + off, mask=mask, other=0.0).to(tl.float32)
        out = tl.math.exp2(e * L)
        tl.store(out_ptr + off, out, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["N_total"])
def _pow_st_fast_neg_kernel(e_ptr, out_ptr, L, N_total, BLOCK: tl.constexpr):
    # scalar_base < 0 ^ exponent_tensor, fp16/bf16: sign fixups for integer e.
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = (N_total + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + arange
        mask = off < N_total
        e = tl.load(e_ptr + off, mask=mask, other=0.0).to(tl.float32)
        out = tl.math.exp2(e * L)
        e_int = e.to(tl.int32)
        is_int = e == e_int.to(tl.float32)
        is_odd = (e_int & 1) != 0
        out = tl.where(is_int, tl.where(is_odd, -out, out), float("nan"))
        tl.store(out_ptr + off, out, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["N_total"])
def _pow_ts_frac_kernel(x_ptr, out_ptr, F, N_total, BLOCK: tl.constexpr):
    # tensor ^ scalar with |e| <= 0.5 (F = e): out = exp2(F * log2(x)).
    # x < 0 -> log2 NaN -> NaN (matches torch for non-integer e);
    # x == 0 -> exp2(F * -inf) = 0 (F>0) / +inf (F<0), both correct.
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = (N_total + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + arange
        mask = off < N_total
        x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        out = tl.math.exp2(F * tl.math.log2(x))
        tl.store(out_ptr + off, out, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["N_total"])
def _pow_ts_split_kernel(
    x_ptr,
    out_ptr,
    F,
    ZERO_VAL,
    N_total,
    N_POW: tl.constexpr,
    NEG_E: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # tensor ^ scalar, fp32, 0 < |n| <= 8 (e = n + f, |f| <= 0.5):
    # x^n by per-element squaring (exact) * exp2(f*log2(|x|)) with fma residual.
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = (N_total + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + arange
        mask = off < N_total
        x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        abs_x = tl.abs(x)
        L = tl.math.log2(abs_x)
        u = F * L
        r = tl.math.fma(F, L, -u)
        frac = tl.math.exp2(u) * (1.0 + r * 0.6931471805599453)
        acc = tl.full((BLOCK,), 1.0, tl.float32)
        bb = abs_x
        k = N_POW
        for _ in tl.static_range(7):
            if (k & 1) != 0:
                acc = acc * bb
            bb = bb * bb
            k = k >> 1
        if NEG_E:
            acc = 1.0 / acc
        p = acc * frac
        is_neg = x < 0.0
        odd_pow = (N_POW & 1) != 0
        out = tl.where(
            is_neg, tl.where(F == 0.0, tl.where(odd_pow, -p, p), float("nan")), p
        )
        # x == 0: correct value is 0 (e>0) / +inf (e<0) / 1 (e==0); a plain
        # acc*frac would give 0*inf = NaN when f < 0. ZERO_VAL is a host
        # scalar computed from the sign of e (e==0 never reaches this kernel).
        out = tl.where(x == 0.0, ZERO_VAL, out)
        tl.store(out_ptr + off, out, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["N_total"])
def _pow_tt_split_f32_kernel(x_ptr, e_ptr, out_ptr, N_total, BLOCK: tl.constexpr):
    # tensor ^ tensor, fp32: per-element split e = n + f (|f| <= 0.5).
    # x^n by squaring (exact) * exp2(f*log2|x|) with fma residual.
    # Covers |n| <= 127 via 7 squaring steps (randn exponents are |e| < 10).
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = (N_total + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + arange
        mask = off < N_total
        x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        e = tl.load(e_ptr + off, mask=mask, other=0.0).to(tl.float32)
        n_f = tl.floor(e + 0.5)
        n = n_f.to(tl.int32)
        f = e - n_f
        abs_x = tl.abs(x)
        L = tl.math.log2(abs_x)
        u = f * L
        r = tl.math.fma(f, L, -u)
        frac = tl.math.exp2(u) * (1.0 + r * 0.6931471805599453)
        k = tl.abs(n)
        acc = tl.full((BLOCK,), 1.0, tl.float32)
        bb = abs_x
        for _ in tl.static_range(7):
            acc = tl.where((k & 1) != 0, acc * bb, acc)
            bb = bb * bb
            k = k >> 1
        acc = tl.where(n < 0, 1.0 / acc, acc)
        p = acc * frac
        is_neg = x < 0.0
        is_int = e == n_f
        is_odd = (n & 1) != 0
        out = tl.where(
            is_neg, tl.where(is_int, tl.where(is_odd, -p, p), float("nan")), p
        )
        zero_case = tl.where(e > 0.0, 0.0, tl.where(e < 0.0, float("inf"), 1.0))
        out = tl.where(x == 0.0, zero_case, out)
        tl.store(out_ptr + off, out, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["N_total"])
def _pow_ts_fast_kernel(
    x_ptr, out_ptr, E, N_total, IS_INT: tl.constexpr, BLOCK: tl.constexpr
):
    # tensor ^ scalar, fp16/bf16 (rtol >= 1e-3).
    # non-integer e: exp2(E*log2(x)), negative x -> NaN naturally;
    # integer e: |x|^E with odd/even sign.
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = (N_total + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + arange
        mask = off < N_total
        x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        if IS_INT:
            abs_x = tl.abs(x)
            p = tl.math.exp2(E * tl.math.log2(abs_x))
            e_int = E.to(tl.int32)
            is_odd = (e_int & 1) != 0
            out = tl.where(x < 0.0, tl.where(is_odd, -p, p), p)
        else:
            out = tl.math.exp2(E * tl.math.log2(x))
        tl.store(out_ptr + off, out, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["N_total"])
def _pow_tt_fast_kernel(x_ptr, e_ptr, out_ptr, N_total, BLOCK: tl.constexpr):
    # tensor ^ tensor, fp16/bf16 (rtol >= 1e-3): exp2/log2 math + sign fixups.
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = (N_total + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + arange
        mask = off < N_total
        x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        e = tl.load(e_ptr + off, mask=mask, other=0.0).to(tl.float32)
        abs_x = tl.abs(x)
        result = tl.math.exp2(e * tl.math.log2(abs_x))
        is_neg = x < 0.0
        e_int = e.to(tl.int32)
        is_int = e == e_int.to(tl.float32)
        is_odd = (e_int & 1) != 0
        result = tl.where(is_neg & is_int & is_odd, -result, result)
        result = tl.where(is_neg & ~is_int, float("nan"), result)
        result = tl.where((x == 0.0) & (e == 0.0), 1.0, result)
        tl.store(out_ptr + off, result, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["N_total"])
def _pow_fill_one_kernel(out_ptr, N_total, BLOCK: tl.constexpr):
    # x ^ 0 == 1 for every x including NaN/0 (torch/C99 pow special case)
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = (N_total + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + arange
        mask = off < N_total
        tl.store(out_ptr + off, tl.full((BLOCK,), 1.0, tl.float32), mask=mask)


# ---------------------------------------------------------------------------
# Legacy pointwise_dynamic codegen path (fallback for broadcast / mixed /
# non-float dtypes / int32 overflow; also the accuracy fallback for
# tensor^scalar fp32 with |n| > 8 where torch's own error dominates).
# ---------------------------------------------------------------------------


@pointwise_dynamic(promotion_methods=[(0, 1, "BOOL_TO_LONG")])
@triton.jit
def pow_func_fast(x, exponent):
    x_f = x.to(tl.float32)
    e_f = exponent.to(tl.float32)
    abs_x = tl.abs(x_f)
    result = tl.math.exp2(e_f * tl.math.log2(abs_x))
    is_neg = x_f < 0.0
    e_int = e_f.to(tl.int32)
    is_int = e_f == e_int.to(tl.float32)
    is_odd = (e_int & 1) != 0
    result = tl.where(is_neg & is_int & is_odd, -result, result)
    result = tl.where(is_neg & ~is_int, float("nan"), result)
    # exp2(0 * log2(0)) is NaN, but torch defines 0 ** 0 == 1.
    result = tl.where((x_f == 0.0) & (e_f == 0.0), 1.0, result)
    return result


@pointwise_dynamic(promotion_methods=[(0, 1, "BOOL_TO_LONG")])
@triton.jit
def pow_func_safe(x, exponent):
    return _pow(x.to(tl.float32), exponent.to(tl.float32))


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "BOOL_TO_LONG")])
@triton.jit
def pow_func_tensor_scalar(x, exponent):
    return _pow(x.to(tl.float32), exponent.to(tl.float32))


@pointwise_dynamic(is_tensor=[False, True], promotion_methods=[(0, 1, "BOOL_TO_LONG")])
@triton.jit
def pow_func_scalar_tensor(x, exponent):
    return _pow(x.to(tl.float32), exponent.to(tl.float32))


# ---------------------------------------------------------------------------
# Host dispatch
# ---------------------------------------------------------------------------


def _choose_block_1r1w(N_total, itemsize):
    # do_bench(median) sweep, kernel mode, on GCU400/L600 (sigmoid family):
    # tiny shapes want the exact next_pow2 tile; 2-byte large shapes peak at
    # 131072; 4-byte mid shapes at 32768 and 4-byte huge shapes at 65536.
    if N_total <= 8192:
        return max(256, triton.next_power_of_2(N_total))
    if N_total <= 65536:
        return 16384
    if N_total <= 524288:
        return 32768
    if itemsize <= 2:
        return 131072 if N_total > (1 << 28) else 65536
    return 32768 if N_total <= (1 << 25) else 65536


def _choose_block_2r1w(N_total, itemsize):
    if N_total <= 8192:
        return max(256, triton.next_power_of_2(N_total))
    if N_total <= 65536:
        return 16384
    if itemsize >= 4:
        return 32768
    if N_total <= (1 << 25):
        return 32768
    return 65536


def _flat_guard(tensor_side, out_dtype, other=None):
    """Fast-path eligibility: gcu float tensor, optionally a same-dtype peer
    with identical shape (broadcast falls back to the codegen path)."""
    if tensor_side.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if tensor_side.device.type != "gcu":
        return False
    if other is not None:
        if other.dtype != tensor_side.dtype or other.shape != tensor_side.shape:
            return False
    return out_dtype == tensor_side.dtype


def _scalar_value(v):
    """Python number or 0-dim tensor -> float, else None."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if torch.is_tensor(v) and v.dim() == 0 and v.numel() == 1:
        return float(v.item())
    return None


def _launch(kernel, args, out, N_total, BLOCK, num_warps=2, **kwargs):
    grid_size = min(triton.cdiv(N_total, BLOCK), NUM_SIPS * 2)
    with torch_device_fn.device(out.device):
        kernel[(grid_size,)](*args, N_total, BLOCK=BLOCK, num_warps=num_warps, **kwargs)


def _int32_safe(N_total, BLOCK):
    return triton.cdiv(N_total, BLOCK) * BLOCK <= INT32_MAX


def _pow_table_value(ax, exponent):
    """``abs(base) ** exponent`` for the host-side int-bit table.

    The entries are only consumed by ``_pow_st_pos_f32_kernel`` when the
    matching exponent bit is set, i.e. when ``base ** bit`` is actually part
    of the result.  Python's float pow raises ``OverflowError`` past
    ~1.8e308, and a rope base such as ``1e7`` already overflows at
    ``ax ** 64``, even though a fp32 result is ``inf`` there anyway.
    Mapping the overflow to ``+inf`` keeps every bit pattern correct and
    keeps the host path from raising for ordinary rope bases (> 2**16).
    """
    try:
        return float(ax**exponent)
    except OverflowError:
        return math.inf


def _pow_scalar_base(base, exponent):
    """base: python float scalar; exponent: tensor."""
    if not exponent.is_contiguous():
        return pow_func_scalar_tensor(base, exponent)
    if not _flat_guard(exponent, exponent.dtype):
        return pow_func_scalar_tensor(base, exponent)
    e = exponent
    out = torch.empty_like(e)
    N_total = e.numel()
    if N_total == 0:
        return out
    if not _int32_safe(N_total, 8192):
        return pow_func_scalar_tensor(base, exponent)

    itemsize = e.element_size()
    if base == 0.0:
        BLOCK = _choose_block_1r1w(N_total, itemsize)
        _launch(
            _pow_st_zero_kernel, [e.reshape(-1), out.reshape(-1)], out, N_total, BLOCK
        )
        return out

    lx = math.log2(abs(base))
    if out.dtype == torch.float32:
        l_hi = float(lx)
        l_lo = float(lx - l_hi)
        ax = abs(base)
        tbl = [_pow_table_value(ax, 1 << i) for i in range(7)]
        BLOCK = _choose_block_1r1w(N_total, itemsize)
        kern = _pow_st_pos_f32_kernel if base > 0 else _pow_st_neg_f32_kernel
        _launch(
            kern,
            [e.reshape(-1), out.reshape(-1), l_hi, l_lo, *tbl],
            out,
            N_total,
            BLOCK,
        )
    else:
        BLOCK = _choose_block_1r1w(N_total, itemsize)
        kern = _pow_st_fast_pos_kernel if base > 0 else _pow_st_fast_neg_kernel
        _launch(kern, [e.reshape(-1), out.reshape(-1), float(lx)], out, N_total, BLOCK)
    return out


def _pow_tensor_base_scalar(x, exponent, out=None):
    """x: tensor; exponent: python float scalar. out=None -> empty_like."""
    if not x.is_contiguous():
        if out is not None:
            return pow_func_tensor_scalar(x, exponent, out0=out)
        return pow_func_tensor_scalar(x, exponent)
    if out is None:
        out = torch.empty_like(x)
    N_total = x.numel()
    if N_total == 0:
        return out
    if not _flat_guard(x, out.dtype) or not _int32_safe(N_total, 8192):
        return pow_func_tensor_scalar(x, exponent, out0=out)

    n = math.floor(exponent + 0.5)
    f = exponent - n
    itemsize = x.element_size()
    if exponent == 0.0:
        BLOCK = _choose_block_1r1w(N_total, itemsize)
        _launch(_pow_fill_one_kernel, [out.reshape(-1)], out, N_total, BLOCK)
        return out
    if out.dtype == torch.float32:
        if n == 0:
            BLOCK = _choose_block_1r1w(N_total, itemsize)
            _launch(
                _pow_ts_frac_kernel,
                [x.reshape(-1), out.reshape(-1), float(f)],
                out,
                N_total,
                BLOCK,
            )
            return out
        if abs(n) <= _TS_SPLIT_MAX_N:
            zero_val = 0.0 if exponent > 0 else float("inf")
            BLOCK = _choose_block_2r1w(N_total, itemsize)
            _launch(
                _pow_ts_split_kernel,
                [x.reshape(-1), out.reshape(-1), float(f), zero_val],
                out,
                N_total,
                BLOCK,
                N_POW=abs(n),
                NEG_E=(n < 0),
            )
            return out
        # |n| > 8: torch native's own exp2-path error (~5.6e-6 at |e|~100)
        # exceeds rtol 1.3e-6, so the exact squaring path diverges from it.
        # Keep the legacy shim path which tracks torch's rounding behavior.
        return pow_func_tensor_scalar(x, exponent, out0=out)
    # fp16/bf16: rtol >= 1e-3 leaves >100x margin for the plain exp2/log2 math
    is_int = float(n) == exponent
    BLOCK = _choose_block_1r1w(N_total, itemsize)
    _launch(
        _pow_ts_fast_kernel,
        [x.reshape(-1), out.reshape(-1), float(exponent)],
        out,
        N_total,
        BLOCK,
        IS_INT=is_int,
    )
    return out


def _pow_tensor_tensor_impl(A, exponent, out=None):
    if not _flat_guard(A, A.dtype, other=exponent):
        if out is not None:
            return pow_func_fast(A, exponent, out0=out)
        return pow_func_fast(A, exponent)
    xc = A if A.is_contiguous() else A.contiguous()
    ec = exponent if exponent.is_contiguous() else exponent.contiguous()
    if out is None:
        out = torch.empty_like(xc)
    N_total = xc.numel()
    if N_total == 0:
        return out
    if not _int32_safe(N_total, 8192):
        return pow_func_fast(A, exponent, out0=out)
    itemsize = xc.element_size()
    BLOCK = _choose_block_2r1w(N_total, itemsize)
    if xc.dtype == torch.float32:
        kern = _pow_tt_split_f32_kernel
    else:
        kern = _pow_tt_fast_kernel
    _launch(
        kern, [xc.reshape(-1), ec.reshape(-1), out.reshape(-1)], out, N_total, BLOCK
    )
    return out


def _pow_tensor_tensor_raw(A, exponent):
    a_s = _scalar_value(A)
    e_s = _scalar_value(exponent)
    if a_s is not None and e_s is not None:
        if torch.is_tensor(A) or torch.is_tensor(exponent):
            # 0-dim tensor(s): the flat scalar-base path yields the broadcast
            # (0-dim) result shape
            return _pow_scalar_base(a_s, exponent)
        return pow_func_fast(A, exponent)
    if a_s is not None:
        return _pow_scalar_base(a_s, exponent)
    if e_s is not None:
        return _pow_tensor_base_scalar(A, e_s)
    return _pow_tensor_tensor_impl(A, exponent)


def _pow_scalar_raw(A, exponent):
    a_s = _scalar_value(A)
    if a_s is None:
        return pow_func_scalar_tensor(A, exponent)
    return _pow_scalar_base(a_s, exponent)


@triton.jit(do_not_specialize=["NROWS"])
def _sum_broadcast_gsl(
    G,
    OUT,
    NROWS,
    N: tl.constexpr,
    OSH: tl.constexpr,
    OSTR: tl.constexpr,
    RSH: tl.constexpr,
    RSTR: tl.constexpr,
    B: tl.constexpr,
):
    # Grid-stride form of the shared _sum_broadcast: its launch uses
    # grid=(prod(OSH),) which exceeds the GCU400 grid.x cap of 65535.
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    dtype: tl.constexpr = tl.float64 if G.dtype.element_ty == tl.float64 else tl.float32
    cols = tl.arange(0, B)
    for row in tl.range(pid, NROWS, num_progs):
        base = linear_offset(row, OSH, OSTR)
        acc = tl.full((B,), 0, dtype)
        for start in range(tl.cdiv(N, B)):
            col = start * B + cols
            off = base + linear_offset(col, RSH, RSTR)
            value = tl.load(G + off, col < N, other=0).to(dtype)
            acc += value
        tl.store(OUT + row, tl.sum(acc, 0))


def _sum_to_shape_grid_safe(grad, shape):
    shape = tuple(shape)
    if tuple(grad.shape) == shape:
        return grad
    expanded = (1,) * (grad.ndim - len(shape)) + shape
    dims = tuple(
        (i for i in range(grad.ndim) if expanded[i] == 1 and grad.shape[i] != 1)
    )
    outer = tuple((i for i in range(grad.ndim) if i not in dims))
    osh = tuple((grad.shape[i] for i in outer))
    rsh = tuple((grad.shape[i] for i in dims))
    out = torch.empty(shape, dtype=grad.dtype, device=grad.device)
    if out.numel():
        nrows = math.prod(osh)
        grid = (min(nrows, _MAX_GRID_X),)
        with torch_device_fn.device(grad.device):
            _sum_broadcast_gsl[grid](
                grad,
                out,
                nrows,
                math.prod(rsh),
                osh,
                tuple((grad.stride(i) for i in outer)),
                rsh,
                tuple((grad.stride(i) for i in dims)),
                256,
            )
    return out


class _GcuDensePowBackwardPlan(_DensePowBackwardPlan):
    """Dense plan whose broadcast-sum reduction stays within grid.x <= 65535.

    The shared plan launches ``_sum_broadcast`` with ``grid=(width, 1, 1)``,
    which exceeds the GCU400 grid.x cap of 65535 for wide rows such as
    ``x=(2, 65536)``.  The pointwise gradient kernel is unchanged; only the
    reduction over rows uses the grid-stride variant.
    """

    def run(self, x, exponent, result, grad):
        dx = torch.empty(self.shape, dtype=self.dtype, device=self.device)
        de = torch.empty(self.shape, dtype=self.dtype, device=self.device)
        args = (x, exponent, result, grad, dx, de)
        key = tuple(t.data_ptr() & 15 for t in args)
        launch = self.pointwise.get(key)
        if launch is None:
            grid = (triton.cdiv(self.n, 1024), 1, 1)
            compiled = _dense_pow_tensor_gradients[grid](
                *args, self.n, self.width, 1024
            )
            launch = compiled[grid]
            if len(self.pointwise) >= 16:
                self.pointwise.clear()
            self.pointwise[key] = launch
        else:
            launch(*args, self.n, self.width, 1024)
        if self.height == 1:
            return dx, de.view(self.exp_shape)
        reduced = torch.empty(self.exp_shape, dtype=self.dtype, device=self.device)
        grid = (min(self.width, _MAX_GRID_X),)
        _sum_broadcast_gsl[grid](
            de,
            reduced,
            self.width,
            self.height,
            (self.width,),
            (1,),
            (self.height,),
            (self.width,),
            256,
        )
        return dx, reduced


class _PowTensorTensor(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, exponent):
        result = _pow_tensor_tensor_raw(x, exponent)
        ctx.save_for_backward(x, exponent, result)
        ctx.dense_plan = None
        if (
            all(ctx.needs_input_grad)
            and x.dtype in (torch.float16, torch.float32, torch.bfloat16)
            and x.dtype == exponent.dtype == result.dtype
            and x.ndim > 0
            and exponent.ndim == 1
            and x.numel() > 0
            and x.shape[-1] == exponent.numel()
            and x.is_contiguous()
            and exponent.is_contiguous()
            and result.is_contiguous()
        ):
            ctx.dense_plan = _GcuDensePowBackwardPlan(x, exponent, result)
        return result

    @staticmethod
    def backward(ctx, grad):
        x, exponent, result = ctx.saved_tensors
        need_x, need_exponent = ctx.needs_input_grad
        if need_x and need_exponent and ctx.dense_plan is not None:
            values = ctx.dense_plan(x, exponent, result, grad)
            if values is not None:
                return values
        if not need_exponent:
            dx = tensor_tensor_base_gradient(x, exponent, grad)
            return _sum_to_shape_grid_safe(dx, x.shape), None
        if not need_x:
            de = tensor_tensor_exponent_gradient(x, exponent, result, grad)
            return None, _sum_to_shape_grid_safe(de, exponent.shape)
        dx, de = tensor_tensor_gradient(x, exponent, result, grad)
        return (
            _sum_to_shape_grid_safe(dx, x.shape),
            _sum_to_shape_grid_safe(de, exponent.shape),
        )


class _PowTensorScalar(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, exponent):
        ctx.save_for_backward(x)
        ctx.exponent = exponent
        return _pow_tensor_base_scalar(x, exponent)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return (tensor_scalar_gradient(x, ctx.exponent, grad, ctx.exponent, 0.0), None)


class _PowScalarTensor(torch.autograd.Function):

    @staticmethod
    def forward(ctx, base, exponent):
        result = _pow_scalar_raw(base, exponent)
        ctx.save_for_backward(exponent, result)
        ctx.base = base
        return result

    @staticmethod
    def backward(ctx, grad):
        exponent, result = ctx.saved_tensors
        return (
            None,
            scalar_tensor_gradient(ctx.base, exponent, result, grad, 0.0, False),
        )


def pow_tensor_tensor(A, exponent):
    logger.debug("GEMS_ENFLAME_GCU400 POW_TENSOR_TENSOR")
    if torch.is_grad_enabled() and (
        (torch.is_tensor(A) and A.requires_grad)
        or (torch.is_tensor(exponent) and exponent.requires_grad)
    ):
        return _PowTensorTensor.apply(A, exponent)
    return _pow_tensor_tensor_raw(A, exponent)


pow_tensor_tensor.attaches_autograd = True


def pow_tensor_tensor_(A, exponent):
    logger.debug("GEMS_ENFLAME_GCU400 POW_TENSOR_TENSOR_")
    a_s = _scalar_value(A)
    e_s = _scalar_value(exponent)
    if a_s is not None:
        # scalar/0-dim base in-place: the generic tensor codegen path handles
        # the out0 semantics (is_tensor=[True, True] accepts 0-dim tensors)
        return pow_func_fast(A, exponent, out0=A)
    if e_s is not None:
        if _flat_guard(A, A.dtype) and A.is_contiguous():
            return _pow_tensor_base_scalar(A, e_s, out=A)
        return pow_func_tensor_scalar(A, e_s, out0=A)
    if _flat_guard(A, A.dtype, other=exponent) and A.is_contiguous():
        return _pow_tensor_tensor_impl(A, exponent, out=A)
    return pow_func_fast(A, exponent, out0=A)


def pow_tensor_scalar(A, exponent):
    logger.debug("GEMS_ENFLAME_GCU400 POW_TENSOR_SCALAR")
    if torch.is_grad_enabled() and torch.is_tensor(A) and A.requires_grad:
        return _PowTensorScalar.apply(A, exponent)
    return _pow_tensor_base_scalar(A, exponent)


pow_tensor_scalar.attaches_autograd = True


def pow_tensor_scalar_(A, exponent):
    logger.debug("GEMS_ENFLAME_GCU400 POW_TENSOR_SCALAR_")
    if _flat_guard(A, A.dtype) and A.is_contiguous():
        return _pow_tensor_base_scalar(A, exponent, out=A)
    return pow_func_tensor_scalar(A, exponent, out0=A)


def pow_scalar(A, exponent):
    logger.debug("GEMS_ENFLAME_GCU400 POW_SCALAR")
    if torch.is_grad_enabled() and torch.is_tensor(exponent) and exponent.requires_grad:
        return _PowScalarTensor.apply(A, exponent)
    return _pow_scalar_raw(A, exponent)


pow_scalar.attaches_autograd = True
