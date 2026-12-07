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

"""FP8 w8a8 GEMM for Hygon gfx938 (BW1101)."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

_FLOATS = (torch.float16, torch.bfloat16, torch.float32)
_FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)

# Tile/stage search space. num_stages=1 variants matter on gfx938: the K loop
# stages both operands through one 16 KiB LDS region, and deeper pipelining only
# adds LDS traffic. Fixed-config sweep on BW1101 (M=1024,N=5120,K=8192):
#   128x128x128 nw4: ns=1 335.0us / ns=2 438.1us / ns=3 688.1us
# so the table spans stages both down and up instead of only up.
def _configs():
    out = []
    for bm, bn, bk, ns, nw in [
        # small M: keep BLOCK_M small to avoid padding waste
        (16, 128, 128, 2, 4),
        (16, 256, 128, 2, 4),
        (32, 128, 128, 2, 4),
        (64, 128, 128, 2, 4),
        (64, 256, 64, 2, 8),
        (128, 128, 128, 2, 4),
        (128, 128, 64, 2, 4),
        (128, 128, 64, 2, 8),
        (128, 256, 64, 2, 4),
        (128, 256, 64, 2, 8),
        (256, 128, 64, 2, 4),
        (256, 128, 64, 2, 8),
        (256, 256, 64, 2, 8),
        (256, 256, 32, 2, 8),
        (256, 256, 64, 2, 4),
        (256, 128, 32, 2, 4),
        (128, 128, 128, 2, 8),
        # shallow-K / small-N shapes: raise the tile count instead of the tile size
        (16, 64, 128, 2, 4),
        (32, 64, 128, 2, 4),
        (16, 64, 64, 2, 4),
        (64, 64, 64, 2, 4),
        (16, 32, 128, 2, 4),
        (32, 32, 128, 2, 4),
        (16, 32, 64, 2, 4),
        # small M with spare smem: deeper pipeline still wins there
        (16, 64, 128, 4, 4),
        (16, 128, 64, 4, 4),
        (32, 64, 128, 4, 4),
        (16, 64, 64, 4, 4),
        # single-stage variants (see the note above)
        (128, 128, 128, 1, 4),
        (128, 128, 128, 1, 8),
        (64, 128, 128, 1, 4),
        (256, 128, 128, 1, 4),
        (128, 256, 64, 1, 4),
        (256, 256, 64, 1, 4),
        (16, 128, 128, 1, 4),
        (32, 128, 128, 1, 4),
    ]:
        out.append(
            triton.Config(
                {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": 8},
                num_stages=ns,
                num_warps=nw,
            )
        )
    return out


@triton.autotune(configs=_configs(), key=["M", "N", "K"])
@triton.jit
def _mm_w8a8_fp8_kernel(
    A, B, SA, SB, C,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_K: tl.constexpr,
    SA_SCALAR: tl.constexpr,
    SB_SCALAR: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    # grouped ordering: adjacent workgroups share a B tile in L2
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    # A is [M,K]; B is read as [K,N] whatever its strides (column-major [K,N]
    # and row-major [N,K] both reduce to the same index arithmetic).
    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
        else:
            k_remain = K - k0 * BLOCK_K
            mask_k = offs_k < k_remain
            a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=mask_n[None, :] & mask_k[:, None], other=0.0)
        acc += tl.dot(a, b, out_dtype=tl.float32)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # per-token / per-channel scale folded into the epilogue
    if SA_SCALAR:
        sa = tl.load(SA).to(tl.float32)
    else:
        sa = tl.load(SA + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    if SB_SCALAR:
        sb = tl.load(SB).to(tl.float32)
    else:
        sb = tl.load(SB + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc = acc * sa * sb

    c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


def _validate(a, b, scale_a, scale_b):
    if not all(isinstance(x, torch.Tensor) for x in (a, b, scale_a, scale_b)):
        raise TypeError("A, B and scales must be tensors")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("expected A[M,K] and B[K,N]")
    if a.dtype not in _FP8 or b.dtype not in _FP8:
        raise TypeError("A and B must be prequantized FP8")
    if a.device.type != "cuda" or any(
        x.device != a.device for x in (b, scale_a, scale_b)
    ):
        raise ValueError("inputs and scales must be on the same Hygon device")
    m, k = a.shape
    n = b.shape[1]
    for scale, size, name in ((scale_a, m, "A"), (scale_b, n, "B")):
        if scale.numel() != 1 and scale.numel() != size:
            raise ValueError(f"expected scalar or per-{name} scale, got {tuple(scale.shape)}")
        if scale.dtype != torch.float32:
            raise ValueError("scales must be FP32 tensors")
    return m, n, k


def _run(a, b, scale_a, scale_b, out, m, n, k):
    sa = scale_a.reshape(-1)
    sb = scale_b.reshape(-1)
    grid = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),)
    with torch_device_fn.device(a.device):
        _mm_w8a8_fp8_kernel[grid](
            a, b, sa, sb, out, m, n, k,
            a.stride(0), a.stride(1),
            b.stride(1), b.stride(0),
            out.stride(0), out.stride(1),
            EVEN_K=(k % 128 == 0),
            SA_SCALAR=(sa.numel() == 1),
            SB_SCALAR=(sb.numel() == 1),
        )
    return out


def mm_w8a8_fp8(a, b, scale_a, scale_b, out_dtype=torch.bfloat16):
    """Compute (A @ B) * scale_a * scale_b from prequantized FP8 inputs.

    A is [M,K] and B is [K,N] in any stride order that keeps one of them
    contiguous along K. Scales are FP32 and may be scalar or per-token ([M])
    / per-channel ([N]). Quantization is the caller's responsibility.
    """
    m, n, k = _validate(a, b, scale_a, scale_b)
    if out_dtype not in _FLOATS:
        raise TypeError("unsupported output dtype")
    out = torch.empty((m, n), device=a.device, dtype=out_dtype)
    return _run(a, b, scale_a, scale_b, out, m, n, k)


def mm_w8a8_fp8_out(a, b, scale_a, scale_b, *, out):
    """``torch._scaled_mm.out``-compatible variant with a caller-owned output."""
    m, n, k = _validate(a, b, scale_a, scale_b)
    if not isinstance(out, torch.Tensor) or out.dtype not in _FLOATS:
        raise TypeError("out must be an FP16/BF16/FP32 tensor")
    if out.shape != (m, n) or out.device != a.device or not out.is_contiguous():
        raise ValueError("out must be contiguous [M,N] on the input device")
    return _run(a, b, scale_a, scale_b, out, m, n, k)
