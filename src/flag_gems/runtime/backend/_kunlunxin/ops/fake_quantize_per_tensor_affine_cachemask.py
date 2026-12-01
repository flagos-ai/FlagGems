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

"""Kunlunxin (XPU) optimized implementation of
``fake_quantize_per_tensor_affine_cachemask`` / ``..._out``.

Semantics are identical to the generic kernel (and to the on-device native,
including the NONFINITE_FIX convention: non-finite inputs quantize to 0 with
mask False).  This file only changes *how* the values are computed.
"""

import logging
import math
import struct

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
)

_MAX_RANK = 8


def _f32(v):
    return struct.unpack("f", struct.pack("f", float(v)))[0]


def _split_scale(scale):
    """Return (float32 scale, float32 reciprocal) exactly as aten does."""
    s = _f32(scale)
    if s == 0.0:
        return s, math.copysign(math.inf, s)
    return s, _f32(1.0 / s)


@triton.jit
def _fq_tensor_kernel(
    x_ptr,
    y_ptr,
    m_ptr,
    n,
    scale,
    inv_scale,
    zp,
    qmin,
    qmax,
    a,
    b,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    act = offs < n
    v = tl.load(x_ptr + offs, mask=act, other=0.0).to(tl.float32)
    sf = scale.to(tl.float32)
    invf = inv_scale.to(tl.float32)
    y = v * invf
    # 1.0 iff y finite, 0.0 iff y is NaN/+-inf (pure fp32 arithmetic).
    w = tl.minimum(tl.maximum(y * 0.0 + 1.0, 0.0), 1.0)
    # Finitize y (NaN/inf -> +-1e38) + FMA-contraction barrier.
    yc = tl.minimum(tl.maximum(y, -1e38), 1e38)
    q = (yc + 12582912.0) - 12582912.0 + zp
    m1 = (q - a) * 1e30
    m1 = tl.minimum(tl.maximum(m1, 0.0), 1.0)
    m2 = (b - q) * 1e30
    m2 = tl.minimum(tl.maximum(m2, 0.0), 1.0)
    cm = m1 * m2 * w
    qc = tl.minimum(tl.maximum(q, qmin), qmax)
    o = (qc - zp) * sf * w
    tl.store(y_ptr + offs, o.to(y_ptr.dtype.element_ty), mask=act)
    tl.store(m_ptr + offs, cm, mask=act)


@triton.jit
def _fq_tensor_strided_kernel(
    x_ptr,
    y_ptr,
    m_ptr,
    n,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    a0,
    a1,
    a2,
    a3,
    a4,
    a5,
    a6,
    a7,
    b0,
    b1,
    b2,
    b3,
    b4,
    b5,
    b6,
    b7,
    scale,
    inv_scale,
    zp,
    qmin,
    qmax,
    a,
    b,
    RANK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    act = offs < n
    xoff = tl.zeros([BLOCK], dtype=tl.int32)
    yoff = tl.zeros([BLOCK], dtype=tl.int32)
    if RANK >= 1:
        xoff += (offs // p0 % s0) * a0
        yoff += (offs // p0 % s0) * b0
    if RANK >= 2:
        xoff += (offs // p1 % s1) * a1
        yoff += (offs // p1 % s1) * b1
    if RANK >= 3:
        xoff += (offs // p2 % s2) * a2
        yoff += (offs // p2 % s2) * b2
    if RANK >= 4:
        xoff += (offs // p3 % s3) * a3
        yoff += (offs // p3 % s3) * b3
    if RANK >= 5:
        xoff += (offs // p4 % s4) * a4
        yoff += (offs // p4 % s4) * b4
    if RANK >= 6:
        xoff += (offs // p5 % s5) * a5
        yoff += (offs // p5 % s5) * b5
    if RANK >= 7:
        xoff += (offs // p6 % s6) * a6
        yoff += (offs // p6 % s6) * b6
    if RANK >= 8:
        xoff += (offs // p7 % s7) * a7
        yoff += (offs // p7 % s7) * b7
    v = tl.load(x_ptr + xoff, mask=act, other=0.0).to(tl.float32)
    sf = scale.to(tl.float32)
    invf = inv_scale.to(tl.float32)
    y = v * invf
    w = tl.minimum(tl.maximum(y * 0.0 + 1.0, 0.0), 1.0)
    yc = tl.minimum(tl.maximum(y, -1e38), 1e38)
    q = (yc + 12582912.0) - 12582912.0 + zp
    m1 = (q - a) * 1e30
    m1 = tl.minimum(tl.maximum(m1, 0.0), 1.0)
    m2 = (b - q) * 1e30
    m2 = tl.minimum(tl.maximum(m2, 0.0), 1.0)
    cm = m1 * m2 * w
    qc = tl.minimum(tl.maximum(q, qmin), qmax)
    o = (qc - zp) * sf * w
    tl.store(y_ptr + yoff, o.to(y_ptr.dtype.element_ty), mask=act)
    tl.store(m_ptr + offs, cm, mask=act)


def _pick_block(n):
    if n <= 8192:
        block = 1024
        while block * 2 <= n and block < 8192:
            block *= 2
        return block, 4
    if n <= 131072:
        return 4096, 4
    return 8192, 4


def _run_contiguous(input, out, mask_fp32, scale_f, inv_scale, zp, qmin, qmax):
    n = input.numel()
    block, num_warps = _pick_block(n)
    grid = (triton.cdiv(n, block),)
    with torch_device_fn.device(input.device):
        _fq_tensor_kernel[grid](
            input,
            out,
            mask_fp32,
            n,
            scale_f,
            inv_scale,
            zp,
            qmin,
            qmax,
            qmin - 1.0,
            qmax + 1.0,
            BLOCK=block,
            num_warps=num_warps,
        )


def _resolve_out(x, out0, out1):
    if out0 is None:
        out0 = torch.empty_like(x)
    if out1 is None:
        out1 = torch.empty_like(x, dtype=torch.bool)
    if out0.dtype != x.dtype:
        raise RuntimeError(
            f"Expected out tensor to have dtype {x.dtype}, but got {out0.dtype} instead"
        )
    if out1.dtype != torch.bool:
        raise RuntimeError(
            f"Expected out tensor to have dtype bool, but got {out1.dtype} instead"
        )
    if out0.shape != x.shape:
        out0.resize_(x.shape)
    if out1.shape != x.shape:
        out1.resize_(x.shape)
    if out0.device != x.device or out1.device != x.device:
        raise RuntimeError("input and out tensors must be on the same device")
    return out0, out1


def _run(x, scale, zero_point, quant_min, quant_max, out0=None, out1=None):
    qmin = float(quant_min)
    qmax = float(quant_max)
    zp = float(zero_point)
    if qmin > qmax:
        raise RuntimeError("quant_min must be less than or equal to quant_max")
    if zp < qmin or zp > qmax:
        raise RuntimeError("zero_point must be between quant_min and quant_max")
    if x.dtype not in _SUPPORTED_DTYPES:
        raise NotImplementedError(
            "fake_quantize_tensor_cachemask_kernel_type_handling "
            "not implemented for %s" % str(x.dtype)
        )
    o0, o1 = _resolve_out(x, out0, out1)
    scale_f, inv_scale = _split_scale(scale)
    n = x.numel()
    if n == 0:
        return o0, o1
    if x.is_contiguous() and o0.is_contiguous() and o1.is_contiguous():
        mask_fp32 = torch.empty_like(o1, dtype=torch.float32)
        _run_contiguous(x, o0, mask_fp32, scale_f, inv_scale, zp, qmin, qmax)
        torch.ops.aten._copy_from(mask_fp32, o1, False)  # torch-ok; allow-torch-compute
        return o0, o1

    # General strided fallback (no layout conversion on the data path).
    rank = x.dim()
    shape = x.shape
    kept = [d for d in range(rank) if shape[d] != 1]
    if len(kept) > _MAX_RANK or not shape:
        for i in range(shape[0] if shape else 0):
            _run(x[i], o0[i], o1[i], scale, zero_point, quant_min, quant_max)
        return o0, o1
    sizes = [int(shape[d]) for d in kept]
    divs = []
    acc = 1
    for s in reversed(sizes):
        divs.append(acc)
        acc *= s
    divs.reverse()
    xs = [int(x.stride(d)) for d in kept]
    ys = [int(o0.stride(d)) for d in kept]
    r = len(kept)
    pad = _MAX_RANK - r
    sizes += [1] * pad
    divs += [1] * pad
    xs += [0] * pad
    ys += [0] * pad
    mask_fp32 = torch.empty(shape, dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(n, 1024),)
    with torch_device_fn.device(x.device):
        _fq_tensor_strided_kernel[grid](
            x,
            o0,
            mask_fp32,
            n,
            *sizes,
            *divs,
            *xs,
            *ys,
            scale_f,
            inv_scale,
            zp,
            qmin,
            qmax,
            qmin - 1.0,
            qmax + 1.0,
            RANK=r,
            BLOCK=1024,
            num_warps=4,
        )
    torch.ops.aten._copy_from(mask_fp32, o1, False)  # torch-ok; allow-torch-compute
    return o0, o1


def fake_quantize_per_tensor_affine_cachemask(
    input, scale, zero_point, quant_min, quant_max
):
    logger.debug("GEMS_KUNLUNXIN FAKE_QUANTIZE_PER_TENSOR_AFFINE_CACHEMASK")
    return _run(input, scale, zero_point, quant_min, quant_max)


def fake_quantize_per_tensor_affine_cachemask_out(
    input,
    scale,
    zero_point,
    quant_min,
    quant_max,
    *,
    out0,
    out1,
):
    logger.debug("GEMS_KUNLUNXIN FAKE_QUANTIZE_PER_TENSOR_AFFINE_CACHEMASK_OUT")
    return _run(input, scale, zero_point, quant_min, quant_max, out0, out1)
