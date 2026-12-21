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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_OUT_DTYPES = (*_FP8_DTYPES, *_FLOAT_DTYPES)


@libentry()
@triton.jit
def mm_w8a8_fp8_kernel(
    A,
    B,
    SA,
    SB,
    Bias,
    C,
    M,
    N,
    K,
    AM,
    AK,
    BK,
    BN,
    CM,
    CN,
    ROW_A: tl.constexpr,
    ROW_B: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    EVEN: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # A 1D launch keeps the N tile count off grid.y, which the GCU launcher
    # caps at 255; wide N (e.g. 248320) exceeds that on a 2D grid.
    pid = tl.program_id(0)
    grid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // grid_n
    pid_n = pid % grid_n
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    if EVEN:
        # Tiles divide M/N/K exactly: drop every load/store predicate so the
        # K loop stays a pure load/dot pipeline without per-element masking.
        for start in range(tl.cdiv(K, BLOCK_K)):
            kk = start * BLOCK_K + k
            a = tl.load(A + m[:, None] * AM + kk[None, :] * AK)
            b = tl.load(B + kk[:, None] * BK + n[None, :] * BN)
            acc = tl.dot(a, b, acc)
    else:
        for start in range(tl.cdiv(K, BLOCK_K)):
            kk = start * BLOCK_K + k
            if EVEN_M and EVEN_K:
                a = tl.load(A + m[:, None] * AM + kk[None, :] * AK)
            elif EVEN_M:
                a = tl.load(
                    A + m[:, None] * AM + kk[None, :] * AK,
                    kk[None, :] < K,
                    other=0.0,
                )
            elif EVEN_K:
                a = tl.load(
                    A + m[:, None] * AM + kk[None, :] * AK,
                    m[:, None] < M,
                    other=0.0,
                )
            else:
                a = tl.load(
                    A + m[:, None] * AM + kk[None, :] * AK,
                    (m[:, None] < M) & (kk[None, :] < K),
                    other=0.0,
                )
            if EVEN_N and EVEN_K:
                b = tl.load(B + kk[:, None] * BK + n[None, :] * BN)
            elif EVEN_N:
                b = tl.load(
                    B + kk[:, None] * BK + n[None, :] * BN,
                    kk[:, None] < K,
                    other=0.0,
                )
            elif EVEN_K:
                b = tl.load(
                    B + kk[:, None] * BK + n[None, :] * BN,
                    n[None, :] < N,
                    other=0.0,
                )
            else:
                b = tl.load(
                    B + kk[:, None] * BK + n[None, :] * BN,
                    (kk[:, None] < K) & (n[None, :] < N),
                    other=0.0,
                )
            if not EVEN_K:
                kmask = kk < K
                za = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.uint8)
                zb = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.uint8)
                a = tl.where(kmask[None, :], a.to(tl.uint8, bitcast=True), za).to(
                    A.dtype.element_ty, bitcast=True
                )
                b = tl.where(kmask[:, None], b.to(tl.uint8, bitcast=True), zb).to(
                    B.dtype.element_ty, bitcast=True
                )
            acc = tl.dot(a, b, acc)
    if ROW_A:
        if EVEN_M:
            sa = tl.load(SA + m)
        else:
            sa = tl.load(SA + m, m < M, other=0.0)
        acc = acc * sa[:, None]
    else:
        acc = acc * tl.load(SA)
    if ROW_B:
        if EVEN_N:
            sb = tl.load(SB + n)
        else:
            sb = tl.load(SB + n, n < N, other=0.0)
        acc = acc * sb[None, :]
    else:
        acc = acc * tl.load(SB)
    if HAS_BIAS:
        if EVEN_N:
            acc += tl.load(Bias + n)[None, :].to(tl.float32)
        else:
            acc += tl.load(Bias + n, n < N, other=0.0)[None, :].to(tl.float32)
    if EVEN_M and EVEN_N:
        tl.store(C + m[:, None] * CM + n[None, :] * CN, acc)
    elif EVEN_M:
        tl.store(C + m[:, None] * CM + n[None, :] * CN, acc, n[None, :] < N)
    elif EVEN_N:
        tl.store(C + m[:, None] * CM + n[None, :] * CN, acc, m[:, None] < M)
    else:
        tl.store(
            C + m[:, None] * CM + n[None, :] * CN,
            acc,
            (m[:, None] < M) & (n[None, :] < N),
        )


def _normalize_scale(scale, x, axis, name):
    if not isinstance(scale, torch.Tensor) or scale.dtype != torch.float32:
        raise TypeError(f"{name} must be a float32 tensor")
    if scale.device != x.device:
        raise ValueError(f"{name} must be on the same device as the inputs")
    size = x.shape[axis]
    if scale.numel() == 1 and scale.ndim <= 2:
        return scale.reshape(1), False
    row_shape = (size, 1) if axis == 0 else (1, size)
    if scale.shape == (size,) or scale.shape == row_shape:
        vec = scale.reshape(size)
        return (vec if vec.is_contiguous() else vec.contiguous()), True
    raise ValueError(f"{name} must be a scalar, ({size},), or {row_shape} contiguous")


def _launch(a, b, sa, sb, bias, row_a, row_b, out, m, n, k):
    # FP8 output stores use GCU's m32 matrix-write intrinsic, so its tile must
    # keep BLOCK_M/BLOCK_N at 32/64; float outputs use the larger 64x128 tile.
    if out.dtype in _FP8_DTYPES:
        block_m, block_n, block_k = 32, 64, 32
    else:
        if m <= 16:
            block_m = 16
        elif m <= 32:
            block_m = 32
        elif m <= 64:
            block_m = 64
        else:
            block_m = 128
        if n <= 16:
            block_n = 16
        elif n <= 32:
            block_n = 32
        elif n <= 64:
            block_n = 64
        elif n <= 128:
            block_n = 128
        elif triton.cdiv(m, block_m) * triton.cdiv(n, 128) > 48:
            block_n = 256
        else:
            block_n = 128
        if k >= 1024:
            for candidate in (1024, 512):
                if k % candidate == 0:
                    block_k = candidate
                    break
            else:
                block_k = 1024
            if k >= 4096 and block_m <= 16 and k % 2048 == 0:
                block_k = 2048
        elif k >= 512:
            block_k = 512
        elif k >= 256:
            block_k = 256
        elif k >= 128:
            block_k = 128
        elif k >= 64:
            block_k = 64
        elif k >= 32:
            block_k = 32
        else:
            block_k = 16
    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)
    even_m = m % block_m == 0
    even_n = n % block_n == 0
    even_k = k % block_k == 0
    if not even_k:
        block_k = min(block_k, 256)
        block_n = min(block_n, 128)
        grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)
        even_m = m % block_m == 0
        even_n = n % block_n == 0
        even_k = k % block_k == 0
    even = even_m and even_n and even_k
    # 64-lane fp32 init lowers to tops_tar_store_v0_fp32, which cannot relocate.
    num_warps = 2
    mm_w8a8_fp8_kernel[grid](
        a,
        b,
        sa,
        sb,
        bias,
        out,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        out.stride(0),
        out.stride(1),
        row_a,
        row_b,
        bias is not None,
        even,
        even_m,
        even_n,
        even_k,
        block_m,
        block_n,
        block_k,
        num_warps=num_warps,
    )


def mm_w8a8_fp8(
    input,
    mat2,
    scale_a,
    scale_b,
    bias=None,
    scale_result=None,
    out_dtype=None,
    use_fast_accum=False,
    *,
    out=None,
):
    """FP8 ``[M,K] @ [K,N]`` matmul with external FP32 scales.

    Matches the torch._scaled_mm argument order. Output defaults to the input
    FP8 dtype; scale_result is validated but does not change the result.
    """
    a, b = input, mat2
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("mm_w8a8_fp8 expects two-dimensional inputs")
    if out is None:
        dtype = a.dtype if out_dtype is None else out_dtype
        if dtype not in _OUT_DTYPES:
            raise TypeError("unsupported output dtype")
        out = torch.empty((a.shape[0], b.shape[1]), device=a.device, dtype=dtype)
    return mm_w8a8_fp8_out(
        a,
        b,
        scale_a,
        scale_b,
        bias,
        scale_result,
        out_dtype,
        use_fast_accum,
        out=out,
    )


def mm_w8a8_fp8_out(
    input,
    mat2,
    scale_a,
    scale_b,
    bias=None,
    scale_result=None,
    out_dtype=None,
    use_fast_accum=False,
    *,
    out,
):
    """Out variant with the same required scales and optional arguments."""
    a, b = input, mat2
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("mm_w8a8_fp8 expects compatible two-dimensional inputs")
    if a.device != b.device or a.device != out.device:
        raise ValueError("inputs and out must be on the same device")
    if a.dtype not in _FP8_DTYPES or b.dtype not in _FP8_DTYPES:
        raise TypeError("mm_w8a8_fp8 requires FP8 inputs")
    if out.dtype not in _OUT_DTYPES:
        raise TypeError("unsupported output dtype")
    if out_dtype is not None and out_dtype != out.dtype:
        raise ValueError("out_dtype must match out.dtype")
    if not isinstance(use_fast_accum, bool):
        raise TypeError("use_fast_accum must be a bool")
    sa, row_a = _normalize_scale(scale_a, a, 0, "scale_a")
    sb, row_b = _normalize_scale(scale_b, b, 1, "scale_b")
    if scale_result is not None:
        _normalize_scale(scale_result, a, 0, "scale_result")
        if scale_result.numel() != 1:
            raise ValueError("scale_result must be a float32 scalar")
    if bias is not None:
        if not isinstance(bias, torch.Tensor) or bias.dtype not in (
            torch.float16,
            torch.bfloat16,
        ):
            raise TypeError("bias has an unsupported dtype")
        if bias.device != a.device or bias.numel() != b.shape[1]:
            raise ValueError("bias must contain N elements on the input device")
        bias = bias.reshape(-1)
        if not bias.is_contiguous():
            bias = bias.contiguous()
    if 0 in a.stride():
        a = a.contiguous()
    if 0 in b.stride():
        b = b.contiguous()
    m, k = a.shape
    n = b.shape[1]
    if tuple(out.shape) != (m, n):
        out.resize_(m, n)
    if out.numel() == 0:
        return out
    with torch_device_fn.device(a.device):
        if k == 0:
            out.zero_()
            return out
        store_target = out
        if not out.is_contiguous():
            store_target = torch.empty((m, n), device=a.device, dtype=out.dtype)
        logger.debug("GEMS_ENFLAME_GCU400 MM_W8A8_FP8")
        _launch(a, b, sa, sb, bias, row_a, row_b, store_target, m, n, k)
        if store_target is not out:
            out.copy_(store_target)
    return out


__all__ = ["mm_w8a8_fp8", "mm_w8a8_fp8_out"]
