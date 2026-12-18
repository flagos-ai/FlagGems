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

# Kunlunxin msort.
#
# `msort` sorts along dim 0.  The generic implementation relies on in-register
# element permutation (`tl.sort`, `tl.reshape` + `tl.xor_sum`) and on the global
# decoupled-lookback radix sorter.  None of those compile on this backend:
# every variant fails with an out-of-resources compiler error (this backend has
# no in-register permutation/sort primitive), so the whole operator fails to
# launch.
#
# This implementation expresses the bitonic compare-exchange network as a
# sequence of *element-wise* kernels over a 2D (rows, cols) buffer.  Each launch
# handles one compare-exchange distance `J` of one stage `K` and only performs
# affine strided-block loads/stores (no in-register permutation):
#
#   for k in {2, 4, ..., Rp}:              # Rp = next_pow2(rows)
#       for j in {k/2, ..., 1}:
#           pairs (i, i+j) with bit j of i clear, ascending if (i & k) == 0
#
# Both operands of a pair are read with the same stride-M pattern, keeping the
# accesses on the affine block path instead of the discrete-gather path.
#
# Ordering is a strict total order on the raw bit pattern:
#   * floats: bit-monotonic key (negative -> ~bits, positive -> bits ^ sign) with
#     NaNs mapped to the maximum key so they sort last; the raw bits are the
#     tie-break, which keeps NaN payloads distinct and deterministic.
#   * ints: bits ^ sign bit for signed dtypes, bits otherwise.
# The comparison never touches float values, so it is immune to the XPU fp32
# compare/subnormal flushing behaviour, and NaN payloads are carried verbatim.
#
# Rows are padded to a power of two with the maximum value of the total order
# (all-ones bit pattern = +NaN for floats, dtype max for ints), so the padded
# lanes always sort after every real value.
#
# bfloat16 data is processed through an int16 view: this backend cannot bitcast
# bfloat16 (``Cannot bitcast data-type of size 32 to data-type of size 16``),
# while an int16<->uint16 cast preserves the bit pattern exactly.

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.contiguous import contiguous
from flag_gems.ops.copy import copy_
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@triton.jit
def _mono_key(v, IS_FLOAT: tl.constexpr, IS_BF16: tl.constexpr):
    """Return (key, bits): unsigned total-order key and raw bit pattern."""
    ty = v.dtype
    width: tl.constexpr = ty.primitive_bitwidth
    if IS_FLOAT:
        if width == 64:
            bits = v.to(tl.uint64, bitcast=True)
            sign = tl.full((), 0x8000000000000000, tl.uint64)
            all_bits = tl.full((), 0xFFFFFFFFFFFFFFFF, tl.uint64)
            exp_mask = tl.full((), 0x7FF0000000000000, tl.uint64)
            mant_mask = tl.full((), 0x000FFFFFFFFFFFFF, tl.uint64)
        elif width == 32:
            bits = v.to(tl.uint32, bitcast=True)
            sign = tl.full((), 0x80000000, tl.uint32)
            all_bits = tl.full((), 0xFFFFFFFF, tl.uint32)
            exp_mask = tl.full((), 0x7F800000, tl.uint32)
            mant_mask = tl.full((), 0x007FFFFF, tl.uint32)
        else:
            if ty.is_floating():
                # float16 keeps its native dtype
                bits = v.to(tl.uint16, bitcast=True).to(tl.uint32)
            else:
                # bfloat16 arrives as an int16 view; same-width cast keeps bits
                bits = v.to(tl.uint16).to(tl.uint32)
            sign = tl.full((), 0x8000, tl.uint32)
            all_bits = tl.full((), 0xFFFF, tl.uint32)
            if IS_BF16:
                exp_mask = tl.full((), 0x7F80, tl.uint32)
                mant_mask = tl.full((), 0x007F, tl.uint32)
            else:
                exp_mask = tl.full((), 0x7C00, tl.uint32)
                mant_mask = tl.full((), 0x03FF, tl.uint32)
        is_nan = ((bits & exp_mask) == exp_mask) & ((bits & mant_mask) != 0)
        key = tl.where((bits & sign) != 0, (bits ^ all_bits) & all_bits, bits ^ sign)
        key = tl.where(is_nan, all_bits, key)
    else:
        if width == 64:
            bits = v.to(tl.uint64, bitcast=True)
            if ty.is_int_signed():
                key = bits ^ tl.full((), 0x8000000000000000, tl.uint64)
            else:
                key = bits
        elif width == 8:
            bits = v.to(tl.uint8, bitcast=True).to(tl.uint32)
            if ty.is_int_signed():
                key = bits ^ tl.full((), 0x80, tl.uint32)
            else:
                key = bits
        elif width == 16:
            bits = v.to(tl.uint16, bitcast=True).to(tl.uint32)
            if ty.is_int_signed():
                key = bits ^ tl.full((), 0x8000, tl.uint32)
            else:
                key = bits
        else:
            bits = v.to(tl.uint32, bitcast=True)
            if ty.is_int_signed():
                key = bits ^ tl.full((), 0x80000000, tl.uint32)
            else:
                key = bits
    return key, bits


@triton.jit
def _key_to_bits(
    key, IS_SIGNED: tl.constexpr, IS_FLOAT: tl.constexpr, SIGN_BIT: tl.constexpr
):
    """Inverse of ``_mono_key`` for the dtypes that are sorted key-only.

    ``key`` is the unsigned 64-bit key; ``SIGN_BIT`` is the sign bit of the
    element width (in key space).
    """
    if IS_FLOAT:
        top = tl.full((), 0x8000000000000000, tl.uint64)
        all_bits = tl.full((), 0xFFFFFFFFFFFFFFFF, tl.uint64)
        return tl.where((key & top) != 0, key ^ top, key ^ all_bits)
    if IS_SIGNED:
        return key ^ tl.full((), SIGN_BIT, tl.uint64)
    return key


@libentry()
@triton.jit
def _pack_kernel(
    src,
    wbuf,
    N,
    BLOCK: tl.constexpr,
    IS_FLOAT: tl.constexpr,
    IS_BF16: tl.constexpr,
    PAYLOAD: tl.constexpr,
    WIDE: tl.constexpr,
    IS_SIGNED: tl.constexpr,
):
    # Pack the element into a signed sort word whose *signed* order is the
    # msort total order: (monotone key << payload) | raw bits, XOR 0x80.. so a
    # plain signed `tl.minimum`/`tl.maximum` implements the comparator.
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    v = tl.load(src + off, mask=mask, other=0)
    key, bits = _mono_key(v, IS_FLOAT, IS_BF16)
    if WIDE:
        if PAYLOAD:
            w = (key.to(tl.uint64) << 32) | bits.to(tl.uint64)
        else:
            w = key
        w = w ^ tl.full((), 0x8000000000000000, tl.uint64)
        tl.store(wbuf + off, w.to(tl.int64, bitcast=True), mask=mask)
    else:
        if PAYLOAD:
            w = (key << 16) | bits
        else:
            w = key
        w = w ^ tl.full((), 0x80000000, tl.uint32)
        tl.store(wbuf + off, w.to(tl.int32, bitcast=True), mask=mask)


@libentry()
@triton.jit
def _unpack_kernel(
    wbuf,
    dst,
    N,
    BLOCK: tl.constexpr,
    IS_FLOAT: tl.constexpr,
    IS_BF16: tl.constexpr,
    PAYLOAD: tl.constexpr,
    WIDE: tl.constexpr,
    IS_SIGNED: tl.constexpr,
    SIGN_BIT: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    ty = dst.dtype.element_ty
    if WIDE:
        w = tl.load(wbuf + off, mask=mask).to(tl.uint64, bitcast=True)
        w = w ^ tl.full((), 0x8000000000000000, tl.uint64)
        if PAYLOAD:
            bits = (w & tl.full((), 0xFFFFFFFF, tl.uint64)).to(tl.uint32)
        else:
            bits = _key_to_bits(w, IS_SIGNED, IS_FLOAT, SIGN_BIT)
    else:
        w = tl.load(wbuf + off, mask=mask).to(tl.uint32, bitcast=True)
        w = w ^ tl.full((), 0x80000000, tl.uint32)
        if PAYLOAD:
            bits = w & tl.full((), 0xFFFF, tl.uint32)
        else:
            bits = _key_to_bits(w.to(tl.uint64), IS_SIGNED, IS_FLOAT, SIGN_BIT)

    if ty.is_floating():
        if ty == tl.float32:
            val = bits.to(tl.uint32).to(tl.float32, bitcast=True)
        elif ty == tl.float64:
            val = bits.to(tl.uint64).to(tl.float64, bitcast=True)
        elif ty == tl.float16:
            val = bits.to(tl.uint16).to(tl.float16, bitcast=True)
        else:  # bfloat16 arrives as an int16 view
            val = bits.to(tl.uint16).to(tl.int16)
    else:
        val = bits.to(ty)
    tl.store(dst + off, val, mask=mask)


@libentry()
@triton.jit
def _bitonic_step_kernel(
    buf,
    M,
    J: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    # One launch per compare-exchange distance J of stage K.  `pid0` enumerates
    # the (group, row-in-group) pairs, so both operands of a pair are plain 1D
    # contiguous runs: 2D strided tiles are lowered to the scalar/discrete path
    # on this backend (~1.5 GB/s), while 1D blocks reach the copy ceiling.
    pid0 = tl.program_id(0)
    pid_c = tl.program_id(1)
    group = pid0 // J
    rblk = pid0 % J
    lo0 = group * (2 * J) + rblk

    cols = pid_c * BLOCK + tl.arange(0, BLOCK)
    off = lo0 * M + cols
    if NEED_MASK:
        mask = cols < M
        a = tl.load(buf + off, mask=mask, other=0)
        b = tl.load(buf + off + J * M, mask=mask, other=0)
    else:
        a = tl.load(buf + off)
        b = tl.load(buf + off + J * M)

    lo = tl.minimum(a, b)
    hi = tl.maximum(a, b)
    asc = (lo0 & K) == 0
    lo_v = tl.where(asc, lo, hi)
    hi_v = tl.where(asc, hi, lo)
    if NEED_MASK:
        tl.store(buf + off, lo_v, mask=mask)
        tl.store(buf + off + J * M, hi_v, mask=mask)
    else:
        tl.store(buf + off, lo_v)
        tl.store(buf + off + J * M, hi_v)


def _run_network(buf, M, Rp):
    log_r = Rp.bit_length() - 1
    wide = buf.element_size() >= 8
    block = min(4096 if wide else 8192, max(32, triton.next_power_of_2(max(1, M))))
    need_mask = (M % block) != 0
    grid_c = triton.cdiv(M, block)
    with torch_device_fn.device(buf.device):
        for stage in range(1, log_r + 1):
            k = 1 << stage
            for step in range(stage - 1, -1, -1):
                j = 1 << step
                _bitonic_step_kernel[(Rp // 2, grid_c)](
                    buf,
                    M,
                    J=j,
                    K=k,
                    BLOCK=block,
                    NEED_MASK=need_mask,
                )


def _pack_meta(dtype):
    """(word_dtype, payload, sign_bit) for the packed sort word."""
    if dtype == torch.float64:
        return torch.int64, False, 0x8000000000000000
    if dtype == torch.float32:
        return torch.int64, True, 0x80000000
    if dtype in (torch.float16, torch.bfloat16):
        return torch.int32, True, 0x8000
    if dtype == torch.bool:
        return torch.int32, False, 0
    if dtype == torch.int64:
        return torch.int64, False, 0x8000000000000000
    if dtype == torch.uint8:
        return torch.int32, False, 0
    return (
        torch.int32,
        False,
        {torch.int8: 0x80, torch.int16: 0x8000, torch.int32: 0x80000000}[dtype],
    )


def _msort_words(src, dst, n_rows, n_cols, pad_rows, dtype, is_float, is_bf16):
    word_dtype, payload, sign_bit = _pack_meta(dtype)
    wide = word_dtype == torch.int64
    is_signed = dtype in (torch.int8, torch.int16, torch.int32, torch.int64)
    wbuf = torch.full(
        (pad_rows, n_cols),
        (0x7FFFFFFFFFFFFFFF if wide else 0x7FFFFFFF),
        dtype=word_dtype,
        device=src.device,
    )
    n_total = src.numel()
    block = 8192
    grid = (triton.cdiv(n_total, block),)
    with torch_device_fn.device(src.device):
        _pack_kernel[grid](
            src,
            wbuf,
            n_total,
            BLOCK=block,
            IS_FLOAT=is_float,
            IS_BF16=is_bf16,
            PAYLOAD=payload,
            WIDE=wide,
            IS_SIGNED=is_signed,
        )
    _run_network(wbuf, n_cols, pad_rows)
    n_out = n_rows * n_cols
    grid = (triton.cdiv(n_out, block),)
    with torch_device_fn.device(src.device):
        _unpack_kernel[grid](
            wbuf,
            dst,
            n_out,
            BLOCK=block,
            IS_FLOAT=is_float,
            IS_BF16=is_bf16,
            PAYLOAD=payload,
            WIDE=wide,
            IS_SIGNED=is_signed,
            SIGN_BIT=sign_bit,
        )
    return wbuf


def _msort_contiguous(inp, out):
    if inp.ndim == 0:
        copy_(out, inp)
        return

    n_rows = inp.shape[0]
    if inp.numel() == 0 or n_rows == 1:
        copy_(out, inp)
        return

    n_cols = inp.numel() // n_rows
    pad_rows = triton.next_power_of_2(n_rows)
    is_float = inp.dtype.is_floating_point
    is_bf16 = inp.dtype == torch.bfloat16

    if inp.dtype == torch.bool:
        src, dst = inp.view(torch.uint8), out.view(torch.uint8)
    elif is_bf16:
        src, dst = inp.view(torch.int16), out.view(torch.int16)
    else:
        src, dst = inp, out

    _msort_words(src, dst, n_rows, n_cols, pad_rows, inp.dtype, is_float, is_bf16)


def msort(inp):
    logger.debug("GEMS_KUNLUNXIN MSORT")
    if inp.is_complex():
        raise RuntimeError('"msort" not implemented for complex dtypes')
    out = torch.empty_like(inp, memory_format=torch.preserve_format)
    msort_out(inp, out=out)
    return out


def msort_out(inp, *, out):
    logger.debug("GEMS_KUNLUNXIN MSORT_OUT")
    if inp.is_complex():
        raise RuntimeError('"msort" not implemented for complex dtypes')
    if out.dtype != inp.dtype:
        raise RuntimeError(
            f"Expected out tensor to have dtype {inp.dtype}, but got {out.dtype} instead"
        )
    if out.device != inp.device:
        raise RuntimeError(
            f"Expected out tensor to have device {inp.device}, but got {out.device} instead"
        )
    if (
        inp.numel()
        and inp.untyped_storage().data_ptr() == out.untyped_storage().data_ptr()
    ):
        # Preserve all source values before resize or any cross-program stores.
        source = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
        copy_(source, inp)
        inp = source
    if out.shape != inp.shape:
        out.resize_(inp.shape)

    if inp.is_contiguous() and out.is_contiguous():
        _msort_contiguous(inp, out)
    else:
        contiguous_inp = contiguous(inp)
        contiguous_out = torch.empty_like(contiguous_inp)
        _msort_contiguous(contiguous_inp, contiguous_out)
        copy_(out, contiguous_out)
    return out


__all__ = ["msort", "msort_out"]
