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

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except ImportError:
    TensorDescriptor = None

from flag_gems.fused.matmuladd import matmuladd as default_matmuladd
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(
    f'flag_gems.runtime.backend._mthreads.deprecated.{__name__.split(".")[-1]}'
)

_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}

# EVEN_* flags are computed against these alignment bounds, so every
# BLOCK_M/BLOCK_N/BLOCK_K in the config lists below divides them.
_ALIGN_MN = 128
_ALIGN_K = 128

_CONFIGS_16 = [
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8},
        num_warps=4,
        num_stages=2,
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8},
        num_warps=4,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8},
        num_warps=8,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8},
        num_warps=4,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8},
        num_warps=4,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8},
        num_warps=4,
        num_stages=2,
    ),
    # BLOCK_K=128 with two stages: halves the K-loop iteration count (barriers,
    # pointer updates, shared-memory round trips) per FLOP.
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_M": 8},
        num_warps=4,
        num_stages=2,
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_M": 8},
        num_warps=4,
        num_stages=2,
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 128, "GROUP_M": 8},
        num_warps=4,
        num_stages=2,
    ),
]

_CONFIGS_32 = [
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8},
        num_warps=8,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8},
        num_warps=4,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8},
        num_warps=8,
        num_stages=2,
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8},
        num_warps=4,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8},
        num_warps=4,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8},
        num_warps=4,
        num_stages=2,
    ),
]


@triton.jit
def _matmuladd_kernel(
    a_ptr,
    b_ptr,
    bias_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bm,
    stride_bn_bias,
    BIAS_MODE: tl.constexpr,
    PREC: tl.constexpr,
    CAST_A: tl.constexpr,
    CAST_B: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    out_ty = c_ptr.dtype.element_ty
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            if EVEN_M:
                a = tl.load(a_ptrs)
            else:
                a = tl.load(a_ptrs, mask=offs_m[:, None] < M, other=0.0)
            if EVEN_N:
                b = tl.load(b_ptrs)
            else:
                b = tl.load(b_ptrs, mask=offs_n[None, :] < N, other=0.0)
        else:
            k_rem = K - k * BLOCK_K
            kmask = offs_k < k_rem
            a = tl.load(
                a_ptrs,
                mask=(offs_m[:, None] < M) & kmask[None, :],
                other=0.0,
            )
            b = tl.load(
                b_ptrs,
                mask=kmask[:, None] & (offs_n[None, :] < N),
                other=0.0,
            )
        if CAST_A:
            a = a.to(out_ty)
        if CAST_B:
            b = b.to(out_ty)
        if PREC == 2:
            acc = tl.dot(a, b, acc, input_precision="tf32x3")
        elif PREC == 3:
            acc = tl.dot(a, b, acc, input_precision="tf32")
        else:
            acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    if BIAS_MODE == 0:
        res = acc + tl.load(bias_ptr).to(tl.float32)
    elif BIAS_MODE == 1:
        # Bias depends only on the column: load one vector, not a tile.
        if EVEN_N:
            bv = tl.load(bias_ptr + offs_n * stride_bn_bias)
        else:
            bv = tl.load(bias_ptr + offs_n * stride_bn_bias, mask=offs_n < N, other=0.0)
        res = acc + bv.to(tl.float32)[None, :]
    elif BIAS_MODE == 2:
        if EVEN_M:
            bv = tl.load(bias_ptr + offs_m * stride_bm)
        else:
            bv = tl.load(bias_ptr + offs_m * stride_bm, mask=offs_m < M, other=0.0)
        res = acc + bv.to(tl.float32)[:, None]
    else:
        if EVEN_M and EVEN_N:
            bias = tl.load(
                bias_ptr
                + offs_m[:, None] * stride_bm
                + offs_n[None, :] * stride_bn_bias
            )
        else:
            bias = tl.load(
                bias_ptr
                + offs_m[:, None] * stride_bm
                + offs_n[None, :] * stride_bn_bias,
                mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
                other=0.0,
            )
        res = acc + bias.to(tl.float32)

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    if EVEN_M and EVEN_N:
        tl.store(c_ptrs, res.to(out_ty))
    else:
        tl.store(
            c_ptrs,
            res.to(out_ty),
            mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
        )


@libentry()
@triton.jit
def _bias_fill_kernel(
    bias_ptr,
    c_ptr,
    M,
    N,
    stride_cm,
    stride_cn,
    stride_bm,
    stride_bn_bias,
    BIAS_SCALAR: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    if BIAS_SCALAR:
        val = tl.full((BLOCK_M, BLOCK_N), tl.load(bias_ptr).to(tl.float32), tl.float32)
    else:
        val = tl.load(
            bias_ptr + offs_m[:, None] * stride_bm + offs_n[None, :] * stride_bn_bias,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, val.to(c_ptr.dtype.element_ty), mask=mask)


_mm_16 = libentry()(
    triton.autotune(configs=_CONFIGS_16, key=["M", "N", "K"])(_matmuladd_kernel)
)
_mm_32 = libentry()(
    triton.autotune(configs=_CONFIGS_32, key=["M", "N", "K"])(_matmuladd_kernel)
)

_TMA_BM, _TMA_BN = 128, 128
_TMA_BK_16, _TMA_BK_32 = 64, 32


if TensorDescriptor is not None:

    @triton.jit
    def _matmuladd_tma_kernel(
        a_desc,
        b_desc,
        bias_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_cm,
        stride_cn,
        stride_bm,
        stride_bn_bias,
        BIAS_MODE: tl.constexpr,
        PREC: tl.constexpr,
        EVEN_M: tl.constexpr,
        EVEN_N: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BLOCK_K)):
            a = a_desc.load([pid_m * BLOCK_M, k * BLOCK_K])
            b = b_desc.load([k * BLOCK_K, pid_n * BLOCK_N])
            if PREC == 2:
                acc = tl.dot(a, b, acc, input_precision="tf32x3")
            else:
                acc = tl.dot(a, b, acc)

        out_ty = c_ptr.dtype.element_ty
        if BIAS_MODE == 0:
            res = acc + tl.load(bias_ptr).to(tl.float32)
        elif BIAS_MODE == 1:
            if EVEN_N:
                bv = tl.load(bias_ptr + offs_n * stride_bn_bias)
            else:
                bv = tl.load(
                    bias_ptr + offs_n * stride_bn_bias, mask=offs_n < N, other=0.0
                )
            res = acc + bv.to(tl.float32)[None, :]
        elif BIAS_MODE == 2:
            if EVEN_M:
                bv = tl.load(bias_ptr + offs_m * stride_bm)
            else:
                bv = tl.load(bias_ptr + offs_m * stride_bm, mask=offs_m < M, other=0.0)
            res = acc + bv.to(tl.float32)[:, None]
        else:
            bias = tl.load(
                bias_ptr
                + offs_m[:, None] * stride_bm
                + offs_n[None, :] * stride_bn_bias,
                mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
                other=0.0,
            )
            res = acc + bias.to(tl.float32)

        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        if EVEN_M and EVEN_N:
            tl.store(c_ptrs, res.to(out_ty))
        else:
            tl.store(
                c_ptrs,
                res.to(out_ty),
                mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
            )


_TMA_CONFIGS_16 = [
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": _TMA_BK_16, "GROUP_M": 8},
        num_warps=4,
        num_stages=2,
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": _TMA_BK_16, "GROUP_M": 8},
        num_warps=4,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": _TMA_BK_16, "GROUP_M": 8},
        num_warps=8,
        num_stages=2,
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": _TMA_BK_16, "GROUP_M": 8},
        num_warps=8,
        num_stages=3,
    ),
]
_TMA_CONFIGS_32 = [
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": _TMA_BK_32, "GROUP_M": 8},
        num_warps=8,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": _TMA_BK_32, "GROUP_M": 8},
        num_warps=4,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": _TMA_BK_32, "GROUP_M": 8},
        num_warps=8,
        num_stages=2,
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": _TMA_BK_32, "GROUP_M": 8},
        num_warps=4,
        num_stages=2,
    ),
]


def _make_tma_tuners():
    return (
        libentry()(
            triton.autotune(configs=_TMA_CONFIGS_16, key=["M", "N", "K"])(
                _matmuladd_tma_kernel
            )
        ),
        libentry()(
            triton.autotune(configs=_TMA_CONFIGS_32, key=["M", "N", "K"])(
                _matmuladd_tma_kernel
            )
        ),
    )


if TensorDescriptor is not None:
    _tma_16, _tma_32 = _make_tma_tuners()
else:
    _tma_16 = _tma_32 = None


def _broadcastable_to(shape, target):
    """Same semantics as flag_gems.utils.broadcastable_to."""
    r1 = len(shape)
    if r1 == 0:
        return True
    r2 = len(target)
    if r2 == 0:
        return False
    if r1 > r2:
        return False
    d = r2 - r1
    for i in range(r1):
        if shape[i] == 1 or shape[i] == target[d + i]:
            continue
        return False
    return True


def _bias_layout(bias):
    """Return (mode, stride_m, stride_n) for a bias broadcastable to (M, N).

    mode 0: scalar, 1: column-dependent only (bias[None, :]), 2: row-dependent
    only (bias[:, None]), 3: full matrix.
    """
    if bias is None or bias.numel() == 1:
        return 0, 0, 0
    shape = bias.shape
    if len(shape) == 1:
        return 1, 0, bias.stride(0)
    sm = 0 if shape[-2] == 1 else bias.stride(-2)
    sn = 0 if shape[-1] == 1 else bias.stride(-1)
    if sm == 0 and sn != 0:
        return 1, 0, sn
    if sn == 0 and sm != 0:
        return 2, sm, 0
    return 3, sm, sn


def _specialized_matmuladd(input, other, bias, out=None):
    a = input
    b = other
    assert a.shape[-1] == b.shape[0], "Incompatible dimensions"
    M, K = a.shape
    N = b.shape[1]
    if bias is not None:
        assert _broadcastable_to(bias.shape, (M, N)), "Incompatible input shape"
    if out is None:
        out = torch.empty((M, N), dtype=a.dtype, device=a.device)

    if M == 0 or N == 0:
        return out

    bias_mode, sbm, sbn = _bias_layout(bias)

    if K == 0:
        grid = (triton.cdiv(M, 64), triton.cdiv(N, 64))
        _bias_fill_kernel[grid](
            bias if bias is not None else out,
            out,
            M,
            N,
            out.stride(0),
            out.stride(1),
            sbm,
            sbn,
            BIAS_SCALAR=(bias_mode == 0),
            BLOCK_M=64,
            BLOCK_N=64,
            num_warps=4,
        )
        return out

    a_dtype = a.dtype
    b_dtype = b.dtype
    if a_dtype == b_dtype:
        dot_dtype = a_dtype
    else:
        dot_dtype = out.dtype
    is_f32 = dot_dtype == torch.float32
    prec = 2 if is_f32 else 0

    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
    )
    args = (
        a,
        b,
        bias if bias is not None else out,
        out,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        out.stride(0),
        out.stride(1),
        sbm,
        sbn,
    )
    kwargs = dict(
        BIAS_MODE=bias_mode,
        PREC=prec,
        CAST_A=(a_dtype != dot_dtype),
        CAST_B=(b_dtype != dot_dtype),
        EVEN_M=(M % _ALIGN_MN == 0),
        EVEN_N=(N % _ALIGN_MN == 0),
        EVEN_K=(K % _ALIGN_K == 0),
    )
    tma_bk = _TMA_BK_32 if is_f32 else _TMA_BK_16
    tma_ok = (
        TensorDescriptor is not None
        # tf32x3 dots fed by descriptor loads hit a backend compiler bug
        # ("operand #0 does not dominate this use" in the MUSA pipeline), so
        # the fp32 path stays on pointer loads.
        and not is_f32
        and a_dtype == b_dtype
        and dot_dtype in (torch.float16, torch.bfloat16)
        and M >= _TMA_BM
        and N >= _TMA_BN
        and K >= tma_bk
        and M * N >= (1 << 20)
        and a.is_contiguous()
        and b.is_contiguous()
        # tensor descriptors require 16-byte aligned row strides and base
        and (a.stride(0) * a_dtype.itemsize) % 16 == 0
        and (b.stride(0) * b_dtype.itemsize) % 16 == 0
        and a.data_ptr() % 16 == 0
        and b.data_ptr() % 16 == 0
    )
    if tma_ok:
        a_desc = TensorDescriptor.from_tensor(a, [_TMA_BM, tma_bk])
        b_desc = TensorDescriptor.from_tensor(b, [tma_bk, _TMA_BN])
        grid = (triton.cdiv(M, _TMA_BM) * triton.cdiv(N, _TMA_BN),)
        tuner = _tma_32 if is_f32 else _tma_16
        tuner[grid](
            a_desc,
            b_desc,
            bias if bias is not None else out,
            out,
            M,
            N,
            K,
            out.stride(0),
            out.stride(1),
            sbm,
            sbn,
            BIAS_MODE=bias_mode,
            PREC=prec,
            EVEN_M=(M % _TMA_BM == 0),
            EVEN_N=(N % _TMA_BN == 0),
        )
        return out

    tuner = _mm_32 if is_f32 else _mm_16
    tuner[grid](*args, **kwargs)
    return out


def matmuladd(input, other, bias):
    logger.debug("GEMS_MTHREADS MATMULADD")
    if (
        input.device.type != "musa"
        or input.dtype not in _SUPPORTED_DTYPES
        or input.ndim != 2
        or other.ndim != 2
        or other.device != input.device
        or other.dtype != input.dtype
        or bias.device != input.device
        or bias.dtype != input.dtype
        or input.shape[1] != other.shape[0]
        or not _broadcastable_to(bias.shape, (input.shape[0], other.shape[1]))
        or input.shape[0] == 0
        or other.shape[1] == 0
    ):
        return default_matmuladd(input, other, bias)
    with torch_device_fn.device(input.device):
        return _specialized_matmuladd(input, other, bias)
