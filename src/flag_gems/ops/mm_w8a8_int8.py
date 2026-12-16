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

"""W8A8 GEMM for prequantized INT8 inputs with FP32 scales."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as tle

logger = logging.getLogger(__name__)

_SUPPORTED_OUT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
# (-128) * (-128) = 16384, so at most 131071 products fit in INT32.
_MAX_INT32_SAFE_K = 131071


@triton.jit
def _int8_dot(
    A,
    B,
    rows,
    cols,
    M,
    N,
    K,
    start,
    end,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    ks = tl.arange(0, BK)
    a_ptrs = (
        A + rows[:, None] * stride_am + (start + ks[None, :]).to(tl.int64) * stride_ak
    )
    b_ptrs = (
        B + (start + ks[:, None]).to(tl.int64) * stride_bk + cols[None, :] * stride_bn
    )
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for k in range(start, end, BK):
        if EVEN_K:
            if EVEN_M:
                a = tl.load(a_ptrs)
            else:
                a = tl.load(a_ptrs, rows[:, None] < M, other=0)
            if EVEN_N:
                b = tl.load(b_ptrs)
            else:
                b = tl.load(b_ptrs, cols[None, :] < N, other=0)
        else:
            valid = ks < K - k
            a = tl.load(a_ptrs, (rows[:, None] < M) & valid[None, :], other=0)
            b = tl.load(b_ptrs, valid[:, None] & (cols[None, :] < N), other=0)
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
        a_ptrs += BK * tl.cast(stride_ak, tl.int64)
        b_ptrs += BK * tl.cast(stride_bk, tl.int64)
    return acc


@libentry()
@triton.jit
def _mm_w8a8_int8_kernel(
    A,
    B,
    SA,
    SB,
    Bias,
    Out,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    A_SCALAR: tl.constexpr,
    B_SCALAR: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    LONG_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tle.program_id(0)
    grid_m, grid_n = tl.cdiv(M, BM), tl.cdiv(N, BN)
    width = GROUP_M * grid_n
    first_m = pid // width * GROUP_M
    group_size = tl.minimum(grid_m - first_m, GROUP_M)
    pid_m = first_m + (pid % width) % group_size
    pid_n = (pid % width) // group_size
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)

    if LONG_K:
        # Widen the partial sums before combining chunks.
        CHUNK: tl.constexpr = 65536
        acc64 = tl.zeros((BM, BN), dtype=tl.int64)
        for start in range(0, tl.cast(K, tl.int64), CHUNK):
            partial = _int8_dot(
                A,
                B,
                rows,
                cols,
                M,
                N,
                K,
                start,
                tl.minimum(start + CHUNK, K),
                stride_am,
                stride_ak,
                stride_bk,
                stride_bn,
                BM,
                BN,
                BK,
                EVEN_M,
                EVEN_N,
                EVEN_K,
            )
            acc64 += partial.to(tl.int64)
        result = acc64.to(tl.float32)
    else:
        acc = _int8_dot(
            A,
            B,
            rows,
            cols,
            M,
            N,
            K,
            0,
            K,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            BM,
            BN,
            BK,
            EVEN_M,
            EVEN_N,
            EVEN_K,
        )
        result = acc.to(tl.float32)

    if A_SCALAR:
        result *= tl.load(SA)
    else:
        result *= tl.load(SA + rows, rows < M, other=0.0)[:, None]
    if B_SCALAR:
        result *= tl.load(SB)
    else:
        result *= tl.load(SB + cols, cols < N, other=0.0)[None, :]
    if HAS_BIAS:
        bias = tl.load(Bias + cols, cols < N, other=0.0)
        result += bias.to(tl.float32)[None, :]
    offsets = rows[:, None] * N + cols[None, :]
    tl.store(
        Out + offsets,
        result.to(Out.dtype.element_ty),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@libentry()
@triton.jit
def _empty_product(Bias, Out, size, N, HAS_BIAS: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tle.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if HAS_BIAS:
        value = tl.load(Bias + offsets % N, offsets < size, other=0.0)
    else:
        value = tl.zeros((BLOCK,), dtype=Out.dtype.element_ty)
    tl.store(Out + offsets, value, offsets < size)


def _validate_inputs(a, b, scale_a, scale_b, bias, out_dtype):
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise TypeError("A and B must be prequantized torch.int8 tensors")
    if a.dtype != torch.int8 or b.dtype != torch.int8:
        raise TypeError("A and B must be prequantized torch.int8 tensors")
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("A and B must be 2D matrices")
    if a.shape[1] != b.shape[0]:
        raise ValueError(
            f"Incompatible matrix shapes for mm_w8a8_int8: {tuple(a.shape)} and {tuple(b.shape)}"
        )
    if a.device != b.device:
        raise ValueError("A and B must reside on the same device")

    m, k = a.shape
    n = b.shape[1]

    for name, scale, dim in (("scale_a", scale_a, m), ("scale_b", scale_b, n)):
        if not isinstance(scale, torch.Tensor):
            raise TypeError(f"{name} must be a torch.float32 tensor")
        if scale.dtype != torch.float32:
            raise TypeError(f"{name} must have dtype torch.float32")
        if scale.device != a.device:
            raise ValueError(f"{name} must reside on the same device as A and B")
        if not scale.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        expected_shapes = (
            ((dim,), (dim, 1)) if name == "scale_a" else ((dim,), (1, dim))
        )
        if scale.ndim > 2 or (
            scale.numel() != 1 and scale.shape not in expected_shapes
        ):
            raise ValueError(
                f"{name} must be a scalar or have shape in {expected_shapes}, got {tuple(scale.shape)}"
            )

    if out_dtype not in _SUPPORTED_OUT_DTYPES:
        raise TypeError(
            "out_dtype must be torch.float16, torch.bfloat16, or torch.float32"
        )

    if bias is not None:
        if not isinstance(bias, torch.Tensor):
            raise TypeError("bias must be a torch.Tensor")
        if bias.device != a.device:
            raise ValueError("bias must reside on the same device as A and B")
        if bias.ndim != 1 or bias.shape[0] != n or not bias.is_contiguous():
            raise ValueError(f"bias must be a contiguous 1D tensor of shape ({n},)")
        if bias.dtype != out_dtype:
            raise TypeError("bias dtype must match out_dtype")

    return m, n, k


def _select_tile_config(m, n, k):
    # Small M needs more parallelism along N.
    if k > _MAX_INT32_SAFE_K:
        return (16 if m <= 16 else 32), 32, 64, 4, 2
    if m <= 32 and n <= 256:
        return 16, 32, (128 if k >= 128 else 64), 2, 3
    if m <= 16:
        wide = n >= 8192
        return (
            16,
            (128 if wide else 64),
            (128 if k >= 512 else 64),
            4,
            (4 if wide else 3),
        )
    if m <= 128:
        bm = triton.next_power_of_2(m)
        return bm, 64, (128 if k >= 512 else 64), (8 if bm == 128 else 4), 3
    return (128 if m >= 1024 else 64), (128 if n >= 128 else 64), 64, 4, 3


def _launch_mm_w8a8_int8(a, b, scale_a, scale_b, bias, out, m, n, k):
    if not m or not n:
        return out
    with torch_device_fn.device(a.device):
        if k == 0:
            _empty_product[(triton.cdiv(m * n, 256),)](
                bias, out, m * n, n, HAS_BIAS=bias is not None, BLOCK=256
            )
            return out
        bm, bn, bk, warps, stages = _select_tile_config(m, n, k)
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
        options = {}
        if runtime.device.vendor_name != "iluvatar":
            options["num_stages"] = stages
        if runtime.device.vendor_name == "nvidia" and bias is not None:
            # Fusing the bias add changes rounding after the second scale.
            options["enable_fp_fusion"] = False
        _mm_w8a8_int8_kernel[grid](
            a,
            b,
            scale_a,
            scale_b,
            bias,
            out,
            m,
            n,
            k,
            *a.stride(),
            *b.stride(),
            A_SCALAR=scale_a.numel() == 1,
            B_SCALAR=scale_b.numel() == 1,
            HAS_BIAS=bias is not None,
            BM=bm,
            BN=bn,
            BK=bk,
            EVEN_M=m % bm == 0,
            EVEN_N=n % bn == 0,
            EVEN_K=k % bk == 0,
            LONG_K=k > _MAX_INT32_SAFE_K,
            GROUP_M=8,
            num_warps=warps,
            **options,
        )
    return out


def mm_w8a8_int8(
    a,
    b,
    scale_a,
    scale_b,
    out_dtype=torch.bfloat16,
    bias=None,
):
    """Return (A @ B) * scale_a * scale_b + bias for prequantized INT8 inputs.

    Scales are contiguous FP32 scalars or vectors along M and N respectively.
    Optional bias is a contiguous length-N vector in the output dtype.
    """
    logger.debug("GEMS MM_W8A8_INT8")
    m, n, k = _validate_inputs(a, b, scale_a, scale_b, bias, out_dtype)
    out = torch.empty((m, n), device=a.device, dtype=out_dtype)
    return _launch_mm_w8a8_int8(a, b, scale_a, scale_b, bias, out, m, n, k)


def mm_w8a8_int8_out(
    a,
    b,
    scale_a,
    scale_b,
    *,
    out,
    bias=None,
):
    """Write the scaled product to a contiguous, non-aliasing output tensor."""
    logger.debug("GEMS MM_W8A8_INT8_OUT")
    if not isinstance(out, torch.Tensor) or out.dtype not in _SUPPORTED_OUT_DTYPES:
        raise TypeError(
            "out must be a torch.float16, torch.bfloat16, or torch.float32 tensor"
        )
    m, n, k = _validate_inputs(a, b, scale_a, scale_b, bias, out.dtype)
    if out.device != a.device or out.shape != (m, n) or not out.is_contiguous():
        raise ValueError(f"out must be a contiguous ({m}, {n}) tensor on {a.device}")
    if out.numel() > 0:
        out_storage_ptr = out.untyped_storage().data_ptr()
        for arg in (a, b, scale_a, scale_b, bias):
            if (
                arg is not None
                and arg.numel() > 0
                and arg.untyped_storage().data_ptr() == out_storage_ptr
            ):
                raise ValueError("out must not alias input, scale, or bias storage")
    return _launch_mm_w8a8_int8(a, b, scale_a, scale_b, bias, out, m, n, k)


__all__ = ["mm_w8a8_int8", "mm_w8a8_int8_out"]
