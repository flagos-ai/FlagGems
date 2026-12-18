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

from flag_gems.ops.copy import copy_
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import broadcastable_to, libentry
from flag_gems.utils import triton_lang_extension as ext

from .add import add
from .mm import mm

logger = logging.getLogger(__name__)

# dtype codes handed to the kernel (plain int runtime args, so _tile_config
# can branch on the input dtype the same way addmm branches on BLOCK_K_CHOICE).
_FP16, _BF16, _FP32 = 0, 1, 2


def _dtype_code(dtype):
    return {torch.float16: _FP16, torch.bfloat16: _BF16, torch.float32: _FP32}[dtype]


# Tile rules (P800 / XPU3, swept 2026-09-05 on the official core shapes):
#   * small square (M,N <= 512) keeps the 128-tile warps=4 config, as addmm does.
#   * large fp16/fp32 prefer a wide-N tile (BM=256, BN=512): fp16 4096^3
#     0.94ms -> 0.79ms, fp32 4096^3 2.27ms -> 1.22ms; the addmm default square
#     256-tile is ~1.2-1.9x slower on this backend.
#   * large bf16 keeps the square 256-tile (BN=512 regresses bf16, and BN=512
#     w=16 has a catastrophic compile on this backend - 369ms on 2048^3).
#   * fp32 wide-N needs num_warps=16 (the same tile at warps=8 is a 1254ms
#     mis-compile on 4096^3 - a sharp cliff, never route fp32 wide-N to w=8).
def _tile_config(M, N, dtype):
    """(BLOCK_M, BLOCK_N, BLOCK_K, num_warps) for the rules above."""
    code = _dtype_code(dtype)
    bm = 128 if M <= 512 else 256
    if N <= 512:
        bn = 128
    else:
        bn = 256 if code == _BF16 else 512
    bk = 256 if code == _FP16 else 128
    if M <= 512 and N <= 512:
        warps = 4
    else:
        warps = 16 if code == _FP32 else 8
    return bm, bn, bk, warps


def _lacks_unit_inner_stride(x):
    """True when a rank-2 operand's inner stride is not 1.

    ``matmuladd_kernel`` keeps every stride out of the specialization set, so a
    unit stride that sits on the *outer* axis is never folded into a constant
    and the tile handed to ``tl.dot`` is mis-compiled. Only the inner axis can
    carry the unit stride here. A size-1 axis does not exempt the operand: the
    tile is still loaded at full width, so a size-1 axis with an inner stride
    of 2 reads past the operand.
    """
    return x.stride(1) != 1


@libentry()
@triton.jit
def _matmuladd_gather_2d(
    src,
    dst,
    rows,
    cols,
    src_stride0,
    src_stride1,
    BLOCK: tl.constexpr,
):
    """Gather a logical rank-2 view into contiguous storage."""
    pid = ext.program_id(axis=0)
    offsets = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    count = tl.cast(rows, tl.int64) * cols
    mask = offsets < count
    row = offsets // cols
    col = offsets - row * cols
    values = tl.load(
        src + row * src_stride0 + col * src_stride1,
        mask=mask,
        other=0,
    )
    tl.store(dst + offsets, values, mask=mask)


def _materialise_contiguous_2d(x):
    """Return a contiguous copy of a rank-2 tensor."""
    rows, cols = x.shape
    out = torch.empty((rows, cols), dtype=x.dtype, device=x.device)
    if rows and cols:
        block = 1024
        grid = (triton.cdiv(rows * cols, block),)
        with torch_device_fn.device(x.device):
            _matmuladd_gather_2d[grid](
                x,
                out,
                rows,
                cols,
                x.stride(0),
                x.stride(1),
                BLOCK=block,
            )
    return out


@libentry()
@triton.jit(
    # alpha/beta stay unspecialized (they are the kernels' tuning knobs), and
    # so do the runtime dims / strides: a runtime scalar equal to 1 is folded
    # into a constant and dropped from the launcher argument sequence, which
    # collapses the positional layout the XPU handlers decode (upstream #6415).
    do_not_specialize=[
        "alpha",
        "beta",
        "M",
        "N",
        "K",
        "stride_am",
        "stride_ak",
        "stride_bk",
        "stride_bn",
        "stride_im",
        "stride_in",
        "stride_cm",
        "stride_cn",
    ]
)
def matmuladd_kernel(
    a_ptr,
    b_ptr,
    i_ptr,
    c_ptr,
    alpha,
    beta,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_im,
    stride_in,
    stride_cm,
    stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    DTYPE_CODE,
    ALIGNED: tl.constexpr,
):
    # Same GEMM structure as the kunlunxin addmm kernel: 1-D grid with GROUP_M
    # swizzle, masked K loop, fp32 accumulator.
    if ALIGNED:
        # do_not_specialize took the divisibility hints away; give them back
        # when the host verified M/N/K are multiples of 16 (mask elision).
        tl.assume(M % 16 == 0)
        tl.assume(N % 16 == 0)
        tl.assume(K % 16 == 0)
    pid = ext.program_id(0)
    if GROUP_M > 1:
        grid_m = tl.cdiv(M, BLOCK_SIZE_M)
        grid_n = tl.cdiv(N, BLOCK_SIZE_N)
        width = GROUP_M * grid_n
        group_id = pid // width
        group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
        pid_m = group_id * GROUP_M + (pid % group_size)
        pid_n = (pid % width) // group_size
    else:
        pid_m = ext.program_id(1)
        pid_n = ext.program_id(2)

    offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(
            a_ptrs,
            mask=(offs_am[:, None] < M) & (offs_k[None, :] < K - k * BLOCK_SIZE_K),
            other=0.0,
        )
        b = tl.load(
            b_ptrs,
            mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K) & (offs_bn[None, :] < N),
            other=0.0,
        )
        accumulator += tl.dot(a, b, allow_tf32=False)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    i_ptrs = i_ptr + stride_im * offs_cm[:, None] + stride_in * offs_cn[None, :]
    bias = tl.load(i_ptrs, mask=c_mask, other=0.0)

    accumulator = accumulator * alpha + bias * beta
    # Let tl.store convert to the output pointer dtype (fp32 out with fp16/bf16
    # inputs is allowed).
    tl.store(c_ptrs, accumulator, mask=c_mask)


def _matmuladd(input, other, bias):
    assert input.shape[1] == other.shape[0], "Incompatible dimensions"
    assert broadcastable_to(
        bias.shape, (input.shape[0], other.shape[1])
    ), "Incompatible input shape"
    M, K = input.shape
    _, N = other.shape
    out = torch.empty((M, N), device=input.device, dtype=input.dtype)
    if out.numel() == 0:
        return out

    if K == 0:
        # matmul over an empty reduction is zero, leaving just the bias.
        copy_(out, bias.broadcast_to((M, N)))
        return out

    # Bias stays a broadcast view: when its inner stride is 1 (the 1-D [N] /
    # row-broadcast case has stride_im == 0, a contiguous 2-D bias has stride
    # (N, 1)) the kernel reads it directly through its real stride pair. Any
    # other layout (column broadcast, transposed, step-2, scalar) is gathered
    # into contiguous (M, N) storage by the device gather kernel.
    bias = bias.broadcast_to((M, N))
    if bias.stride(1) != 1:
        bias = _materialise_contiguous_2d(bias)

    # Large regular GEMMs use the vendor mm kernel plus a broadcast add.
    large_regular = (
        M >= 2048
        and N >= 2048
        and K >= 64
        and M % 64 == 0
        and N % 64 == 0
        and K % 64 == 0
        and input.is_contiguous()
        and other.is_contiguous()
        and bias.dtype == input.dtype
        and other.dtype == input.dtype
    )
    if large_regular:
        return add(mm(input, other), bias)

    if _lacks_unit_inner_stride(input):
        input = _materialise_contiguous_2d(input)
    if _lacks_unit_inner_stride(other):
        other = _materialise_contiguous_2d(other)

    bm, bn, bk, warps = _tile_config(M, N, input.dtype)
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    with torch_device_fn.device(input.device):
        matmuladd_kernel[grid](
            input,
            other,
            bias,
            out,
            1.0,
            1.0,
            M,
            N,
            K,
            input.stride(0),
            input.stride(1),
            other.stride(0),
            other.stride(1),
            bias.stride(0),
            bias.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_SIZE_M=bm,
            BLOCK_SIZE_N=bn,
            BLOCK_SIZE_K=bk,
            GROUP_M=8,
            DTYPE_CODE=_dtype_code(input.dtype),
            ALIGNED=(M % 16 == 0 and N % 16 == 0 and K % 16 == 0),
            num_warps=warps,
            num_stages=3,
        )
    return out


def matmuladd(input, other, bias):
    """
    Matrix multiplication with addition: output = matmul(input, other) + bias

    Vendor kernel with the same GEMM structure as the kunlunxin addmm, but a
    dtype/shape-adaptive tile (see _tile_config above) that is measurably faster
    than addmm's fixed square tile on the P800/XPU3 core shapes.

    The bias is read directly by the kernel through its (stride_im, stride_in)
    pair when its inner stride is 1 (a 1-D or row-broadcast bias carries
    stride_im == 0), so no host-side materialisation of the broadcast is
    needed; other bias layouts are gathered on device. Large regular contiguous
    GEMMs go through the vendor mm kernel plus a FlagGems broadcast add.
    """
    logger.debug("GEMS_KUNLUNXIN MATMULADD")
    return _matmuladd(input, other, bias)
