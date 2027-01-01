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

"""Ascend TLE dynamic-shape implementation of ``fmod.Scalar``.

Bulk aligned tiles are staged through explicit UB buffers using FlagTree TLE
primitives (``tle.dsa.alloc``, ``tle.dsa.pipeline`` with ``num_stages=2``,
``tle.dsa.hint(inter_no_alias=True)``, ``tle.dsa.copy``, ``tle.dsa.to_tensor``,
``tle.dsa.to_buffer``), with separate input and output UB buffers so MTE2 and
MTE3 overlap across iterations. Elementwise remainder arithmetic runs in
standard ``tl`` on the staged UB tensor. Because ``tle.dsa.copy`` does not
expose a lane mask and dynamic-extent copies on unaligned float remainders can
drop precision on small tails, the single ragged remainder tile falls back to
masked ``tl.load`` / ``tl.store``.
"""

import logging
import math
import struct

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _reduce_bits(bits, mantissa, exponent):
    # Long division of positive binary32 significands. One subtraction suffices
    # per step since the partial remainder stays below twice the divisor.
    exponent = exponent - 23
    e = bits >> 23
    m = (bits & 0x7FFFFF) | tl.where(e == 0, 0, 0x800000)
    gap = tl.maximum(e, 1) - exponent
    gap = tl.where(e == 255, -1, gap)
    steps = tl.max(gap, 0)
    while steps >= 0:
        sub = tl.where(m >= mantissa, m - mantissa, m)
        m = tl.where(gap >= 0, tl.where(gap > 0, sub + sub, sub), m)
        gap -= 1
        steps -= 1
    # Reconstruct m * 2**(exponent-150) without a subnormal FP32 multiply.
    if exponent <= 1:
        result = m >> (1 - exponent)
    else:
        # Add the scale to the exponent field of the normalized integer.
        # Recover small remainders from their significand, without relying
        # on floating-point arithmetic below the smallest normal.
        normalized = m.to(tl.float32).to(tl.int32, bitcast=True)
        raw = normalized + ((exponent - 150) << 23)
        shift = tl.maximum(1 - (raw >> 23), 0)
        tiny = ((raw & 0x7FFFFF) | 0x800000) >> tl.minimum(shift, 23)
        result = tl.where(normalized == 0, 0, tl.where(raw < 0x800000, tiny, raw))
    return tl.where(e < exponent, bits, result)


@triton.jit
def _float_mod(x, divisor, inv, mantissa, exponent, POWER: tl.constexpr):
    value = x.to(tl.float32)
    raw = value.to(tl.int32, bitcast=True)
    bits = raw & 0x7FFFFFFF
    if POWER:
        # Scaling by an exact power of two is exact until overflow. From
        # 2**23 onwards every binary32 quotient is already integral.
        a = tl.abs(value)
        scaled = a * inv
        rem = a - tl.floor(scaled) * divisor
        r = tl.where(scaled >= 8388608.0, 0, rem.to(tl.int32, bitcast=True))
        r = tl.where(bits < 0x800000, bits, r)
    else:
        r = _reduce_bits(bits, mantissa, exponent)
        r = tl.where(exponent == 278, bits, r)
        r = tl.where(mantissa == 0, 0x7FC00000, r)
    r = tl.where(bits >= 0x7F800000, 0x7FC00000, r)
    return (r | (raw & -2147483648)).to(tl.float32, bitcast=True)


@triton.jit
def _apply_fmod(
    x, divisor, inv, mantissa, exponent, OUT_DTYPE: tl.constexpr, POWER: tl.constexpr
):
    if OUT_DTYPE.is_floating():
        z = _float_mod(x, divisor, inv, mantissa, exponent, POWER)
    elif x.dtype == tl.int64:
        z = x % divisor
    else:
        # aclnnFmodScalar rejects int16. Widen lanes in UB, not in GM.
        z = x.to(tl.int32) % divisor
    return z.to(OUT_DTYPE)


@triton.jit(do_not_specialize=["n", "divisor", "inv", "mantissa", "exponent"])
def _fmod_scalar_kernel(
    X, Y, n, divisor, inv, mantissa, exponent, POWER: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    nfull = n // BLOCK
    offs_tile = tl.arange(0, BLOCK)
    in_ub = tle.dsa.alloc(
        [BLOCK], dtype=X.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )
    out_buf = tle.dsa.alloc(
        [BLOCK], dtype=Y.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )
    nit = (nfull - pid + nprog - 1) // nprog
    for i in tle.dsa.pipeline(0, nit, 1, num_stages=2):
        offs = (pid + i * nprog) * BLOCK + offs_tile
        with tle.dsa.hint(inter_no_alias=True):
            tle.dsa.copy(X + offs, in_ub, [BLOCK])
            x = tle.dsa.to_tensor(in_ub)
            res = _apply_fmod(
                x, divisor, inv, mantissa, exponent, Y.dtype.element_ty, POWER
            )
            out_ub = tle.dsa.to_buffer(res, bind_buffer=out_buf)
            tle.dsa.copy(out_ub, Y + offs, [BLOCK])

    base = nfull * BLOCK
    if (pid == 0) and (base < n):
        idx = base + offs_tile
        mask = idx < n
        x = tl.load(X + idx, mask=mask, other=0)
        res = _apply_fmod(
            x, divisor, inv, mantissa, exponent, Y.dtype.element_ty, POWER
        )
        tl.store(Y + idx, res, mask=mask)


def _params(b):
    b = abs(float(b))
    if not b or math.isnan(b):
        return 1.0, 1.0, 0, 278, False
    if b >= 2.0**128 - 2.0**103:
        return 1.0, 1.0, 1, 278, False
    b = struct.unpack("f", struct.pack("f", b))[0]
    if b == 0:
        return 1.0, 1.0, 0, 278, False
    m, e = math.frexp(b)
    power = m == 0.5 and -125 <= e <= 127
    # Bias by 23 more bits so even subnormal divisors use positive parameters.
    if power:
        return b, 1.0 / b, 0, 0, True
    return 1.0, 1.0, int(m * (1 << 24)), e + 149, False


def _forward(a, b):
    dtype = torch.result_type(a, b)
    if dtype == torch.bool:
        raise RuntimeError("fmod is not implemented for Bool")
    x = a.contiguous()
    out = torch.empty_like(x, dtype=dtype)
    if not x.numel():
        return out
    if dtype == torch.float64:
        from flag_gems.runtime.backend._ascend.fmod_fp64 import (
            SIGNED_FP64_SOURCE_DTYPES,
            scalar_forward,
        )

        if x.dtype == torch.float64 or x.dtype in SIGNED_FP64_SOURCE_DTYPES:
            return scalar_forward(x, b, out)
    if dtype.is_floating_point:
        # Wrapped scalar semantics round the divisor to the promoted storage
        # dtype before the kernel widens it for FP32 arithmetic.  This is
        # observable for BF16/FP16 values such as -0.999 and must happen before
        # _params converts the scalar to its binary32 decomposition.
        if dtype in (torch.float16, torch.bfloat16):
            b = torch.tensor(b, dtype=dtype).item()
        args = _params(b)
    else:
        width = torch.iinfo(dtype).bits
        b = int(b) % (1 << width)
        if dtype != torch.uint8 and b >= 1 << (width - 1):
            b -= 1 << width
        if b == 0:
            raise RuntimeError("ZeroDivisionError")
        args = (1 if b == -1 else b, 1.0, 0, 0, False)
    with torch_device_fn.device(x.device):
        props = triton.runtime.driver.active.utils.get_device_properties(x.device.index)
        cores = props["num_vectorcore"]
        # An eighth of a wave or less benefits from finer parallelism.
        # Long division needs more live UB storage than the scaling path.
        block = 4096 if args[-1] else 2048
        if x.numel() <= cores * (block // 8):
            block = 256
        # Each launch uses signed 32-bit offsets, including the final increment.
        for src, dst in zip(x.view(-1).split(1 << 30), out.view(-1).split(1 << 30)):
            n = src.numel()
            grid = (min(cores, triton.cdiv(n, block)),)
            _fmod_scalar_kernel[grid](src, dst, n, *args, block)
    return out


class _FmodScalar(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        return _forward(x, y)

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def fmod_scalar(A, B):
    """Return the signed remainder of A after division by scalar B."""
    logger.debug("GEMS_ASCEND FMOD_SCALAR")
    if torch.is_grad_enabled() and A.requires_grad:
        return _FmodScalar.apply(A, B)
    return _forward(A, B)
