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
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

import flag_gems.ops
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import broadcastable_to, libentry

from .add import _launch_add_flat

logger = logging.getLogger(__name__)

GCU_MAX_GRID_Y = 255
_SPLIT_BIAS_EPILOGUE_WORK_THRESHOLD = 1 << 36

# Two programs share one SIP's DSM; a larger live tile is silently corrupted once the grid
# needs more than one wave of programs.
_DSM_BUDGET_BYTES = {2: 224 * 1024, 4: 128 * 1024}


def _fit_dsm_budget(block_m, block_n, block_k, num_warps, num_stages, dtype):
    """Shrink the K tile (then M) until one program fits the per-SIP DSM budget."""
    elem_bytes = 4 if dtype == torch.float32 else 2
    budget = _DSM_BUDGET_BYTES.get(elem_bytes)
    if budget is None:
        return block_m, block_n, block_k, num_warps, num_stages
    while (
        block_m * block_n * 4
        + num_stages * (block_m * block_k + block_k * block_n) * elem_bytes
        > budget
    ):
        if block_k > 64:
            block_k //= 2
        elif block_m > 16:
            block_m //= 2
        else:
            break
    return block_m, block_n, block_k, num_warps, num_stages


# Reusable empty context: when the device already matches, it replaces the construction/destruction overhead of
# torch_device_fn.device(...)
_NULL_CONTEXT = nullcontext()
# Tile-dispatch cache: _select_addmm_config is a pure function, saving ~2us per call on the host side
_CONFIG_CACHE = {}
_STATIC_CONFIG_CACHE = {}


def _select_addmm_vector_bias_config(M, N, K, dtype):
    """Large 16-bit vector-bias GEMMs: BK=512 stays within DSM limits because the bias tile is 1-D."""
    if dtype not in (torch.float16, torch.bfloat16):
        return None
    if K <= 1024 or M % 256 != 0 or N % 128 != 0 or K % 512 != 0:
        return None
    if K // 512 > 32 or (M // 256) * (N // 128) > 65535:
        return None
    return 256, 128, 512, 2, 1


def _select_addmm_static_config(M, N, K, dtype):
    """Tile and K-loop mode for the 16-bit fast path; None otherwise."""
    if dtype not in (torch.float16, torch.bfloat16):
        return None
    if M < 64 or N < 128 or K <= 0:
        return None
    if K > 128 and K <= 512 and M % 256 != 0 and M % 64 == 0 and N % 128 == 0:
        return 64, 128, 512, 1, 1, True
    if M < 128 or N < 128 or K < 128:
        return None
    if M % 256 == 0 and N % 128 == 0 and K % 256 == 0 and K // 256 <= 32:
        return 256, 128, 256, 2, 1, False
    if M % 256 == 0 and N % 128 == 0 and K % 128 == 0 and K // 128 <= 32:
        return 256, 128, 128, 2, 1, True
    if M % 64 == 0 and N % 128 == 0 and K % 128 == 0 and K // 128 <= 32:
        return 64, 128, 128, 1, 1, True
    return None


def _cached_static_config(M, N, K, dtype):
    key = (M, N, K, dtype)
    if key not in _STATIC_CONFIG_CACHE:
        _STATIC_CONFIG_CACHE[key] = _select_addmm_static_config(M, N, K, dtype)
    return _STATIC_CONFIG_CACHE[key]


def _select_addmm_config(M, N, K, dtype):
    """Deterministically picks the GEMM tile from shape and dtype; avoids autotune cross-dtype misjudgement.

    Large-matrix arm (2026-11-16 addmm perf round, the large-matrix Triton tier):
      - 16-bit: BK=512 single-segment tile covers the whole band with K<=512 (384^3 class),
        per the concurrent mm/router_gemm measurements, winner (128,128,512,w2,s2) 384^3 7.4us
        (this round's same-shape baseline 13.8us); K>512 keeps K%256==0 -> 256 half-depth blocks;
        num_warps 4 -> 2 across all tiers (linear/tensordot precedent: GCU400 large tiles prefer w2
        over w4, 2048^3 same tile w4 750us -> w2 -15%). DSM budget (128,128,512,16bit) is
        ~320KB < the 448KB two-program line.
      - fp32: when M/N/K are divisible use the 64-row small tile (64,128,128) (linear same-source
        scan measured 384^3 fp32 11.2us 1.59x, this round's baseline 15.3us); otherwise keep the
        128-row large block.
    """
    if K <= 64 or M <= 64 or N <= 64:
        if K <= 64 or N <= 16:
            # Short K / very narrow N: a small tile suffices, avoiding lots of masked-out useless computation
            block_m, block_n, block_k = 32, 64, 32 if K <= 32 else 64
            num_warps = 4
            num_stages = 3
        else:
            # Small M/N but long K on the other side: BK=64 inflates the tile iteration count by K/64; measured
            # 64x384x7168 at 175us; switching to a deep block of 256 + a narrow column block of 64 gives 56-60us.
            # Keeping the column block at 64
            # still fills enough programs when N is only 128~512 (BN=128 was measured to regress
            # to 108us at N=384).
            block_m, block_n = 64, 64
            block_k = 128 if K <= 128 else 256
            num_warps = 4
            num_stages = 2
    else:
        block_m = 128
        # When N is within 512, a column block of 128 evenly divides common shapes, enabling the EVEN fast path
        block_n = 128 if N <= 512 else 256
        if dtype != torch.float32:
            if K <= 128:
                block_k = 128
            elif K <= 512:
                block_k = 512
            elif K % 256 == 0:
                block_k = 256
            else:
                block_k = 128
            # Large GEMMs favor 2 warps; small ones need 4 to keep the grid occupied.
            num_warps = 2 if M * N * K >= 5 * 10**8 else 4
            num_stages = 2
        else:
            if M % 64 == 0 and N % 128 == 0 and K % 128 == 0:
                block_m, block_n, block_k = 64, 128, 128
            else:
                block_k = 128
            num_warps = 2
            num_stages = 3

    grid_n = triton.cdiv(N, block_n)
    if grid_n > GCU_MAX_GRID_Y:
        block_n = triton.cdiv(N, GCU_MAX_GRID_Y)
        block_n = max(triton.next_power_of_2(block_n), 16)

    return _fit_dsm_budget(block_m, block_n, block_k, num_warps, num_stages, dtype)


def _classify_bias(bias, m, n):
    """Route the bias to a 1-D or scalar addressing arm whenever a broadcast
    stride collapses to zero, and materialize nothing on the host.

    The matrix arm must never receive a zero stride: a 0-stride scalar used in
    the 2-D bias-load addressing lowers to an out-of-bounds access that trips a
    device RAS interrupt and kills the process (one-shot repro in
    compiler_issues, addmm zero-stride bias load). Returns
    (bias, stride_im, stride_in, is_vector, is_scalar, is_colvec).
    """
    if bias.numel() == 1:
        return bias, 0, 0, False, True, False
    if bias.ndim == 1:
        return bias, 0, bias.stride(0), True, False, False
    # Common fast path: bias shape exactly matches out with non-zero strides, so skip broadcast_to
    if bias.shape[0] == m and bias.shape[1] == n:
        bias_stride_m, bias_stride_n = bias.stride()
        if bias_stride_m != 0 and bias_stride_n != 0:
            return bias, bias_stride_m, bias_stride_n, False, False, False
    bias_view = bias.broadcast_to((m, n))
    stride_im = bias_view.stride(0)
    stride_in = bias_view.stride(1)
    if stride_im == 0:
        return bias, 0, stride_in, True, False, False
    if stride_in == 0:
        return bias, stride_im, 0, False, False, True
    return bias_view, stride_im, stride_in, False, False, False


def _select_addmm_out_config(M, N, K, dtype):
    """Tile dispatch for addmm_out; out is supplied by the caller.

    2026-11-16 perf round consolidated this onto _select_addmm_config (linalg_matmul criterion:
    a sibling variant building its own tile table is a structural drift source), where the base
    config measured better than the old override tiers --
    384^3 16-bit old (128,256,512,w2,s2) 10.2-11.1us vs base (128,128,512,w2,s2) 7.9-8.9us
    (BN=256 costs +29%); fp32 384^3 15.1us vs 13.5us. Kept only because addmm_dtype/addmm_ import its symbol.
    """
    return _select_addmm_config(M, N, K, dtype)


def _cached_config(config_fn, M, N, K, dtype):
    """Caches the tile dispatch result by (config_fn, M, N, K, dtype).

    Dispatch itself is a pure function, and a cache hit saves ~2us/call of host time; on host-bound
    small shapes (device only 10-30us) that is a real share of the latency.
    """
    key = (config_fn, M, N, K, dtype)
    config = _CONFIG_CACHE.get(key)
    if config is None:
        config = config_fn(M, N, K, dtype)
        _CONFIG_CACHE[key] = config
    return config


@libentry()
@triton.jit(do_not_specialize=["alpha", "beta"])
def addmm_kernel(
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
    EVEN: tl.constexpr,
    BIAS_IS_VECTOR: tl.constexpr = False,
    BIAS_IS_SCALAR: tl.constexpr = False,
    BIAS_IS_COLVEC: tl.constexpr = False,
    SKIP_BIAS: tl.constexpr = False,
    UNIT_SCALE: tl.constexpr = False,
    SINGLE_K: tl.constexpr = False,
    K_BLOCKS: tl.constexpr = 0,
    STATIC_K: tl.constexpr = False,
    PERSISTENT: tl.constexpr = False,
    NUM_PROGRAMS: tl.constexpr = 0,
):
    pid0 = tl.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_SIZE_M)
    grid_n = tl.cdiv(N, BLOCK_SIZE_N)

    if PERSISTENT:
        num_tiles = tl.cdiv(grid_m * grid_n - pid0, NUM_PROGRAMS)
        tile_step = NUM_PROGRAMS
    else:
        num_tiles = 1
        tile_step = 1
    for tile in range(0, num_tiles):
        pid = pid0 + tile * tile_step
        width = GROUP_M * grid_n
        group_id = pid // width
        group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
        pid_m = group_id * GROUP_M + (pid % group_size)
        pid_n = (pid % width) // group_size

        offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        offs_k = tl.arange(0, BLOCK_SIZE_K)

        a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        if STATIC_K:
            # Unrolled trip count: the dynamic loop miscompiles the loop-carried fp32 tl.dot accumulator.
            for k in tl.static_range(K_BLOCKS):
                if EVEN:
                    a = tl.load(a_ptrs)
                    b = tl.load(b_ptrs)
                else:
                    k_remaining = K - k * BLOCK_SIZE_K
                    a = tl.load(
                        a_ptrs,
                        mask=(offs_am[:, None] < M) & (offs_k[None, :] < k_remaining),
                        other=0.0,
                    )
                    b = tl.load(
                        b_ptrs,
                        mask=(offs_k[:, None] < k_remaining) & (offs_bn[None, :] < N),
                        other=0.0,
                    )
                accumulator += tl.dot(a, b, allow_tf32=False)
                a_ptrs += BLOCK_SIZE_K * stride_ak
                b_ptrs += BLOCK_SIZE_K * stride_bk
        else:
            if K_BLOCKS > 0:
                k_bound = K_BLOCKS
            elif SINGLE_K:
                k_bound = 1
            else:
                k_bound = tl.cdiv(K, BLOCK_SIZE_K)
            for k in range(0, k_bound):
                if EVEN:
                    # When all three dimensions are divisible by the tile, no out-of-bounds
                    # elements exist, so compile time keeps only the unmasked dot pipeline
                    a = tl.load(a_ptrs)
                    b = tl.load(b_ptrs)
                else:
                    k_remaining = K - k * BLOCK_SIZE_K
                    a = tl.load(
                        a_ptrs,
                        mask=(offs_am[:, None] < M) & (offs_k[None, :] < k_remaining),
                        other=0.0,
                    )
                    b = tl.load(
                        b_ptrs,
                        mask=(offs_k[:, None] < k_remaining) & (offs_bn[None, :] < N),
                        other=0.0,
                    )
                accumulator += tl.dot(a, b, allow_tf32=False)
                a_ptrs += BLOCK_SIZE_K * stride_ak
                b_ptrs += BLOCK_SIZE_K * stride_bk

        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
        # PyTorch ignores bias, including NaN and Inf values, when beta is zero.
        if SKIP_BIAS:
            accumulator = accumulator * alpha
        else:
            if BIAS_IS_VECTOR:
                if EVEN:
                    bias = tl.load(i_ptr + offs_cn * stride_in)[None, :]
                else:
                    bias = tl.load(
                        i_ptr + offs_cn * stride_in, mask=offs_cn < N, other=0.0
                    )[None, :]
            elif BIAS_IS_COLVEC:
                if EVEN:
                    bias = tl.load(i_ptr + offs_cm * stride_im)[:, None]
                else:
                    bias = tl.load(
                        i_ptr + offs_cm * stride_im, mask=offs_cm < M, other=0.0
                    )[:, None]
            elif BIAS_IS_SCALAR:
                bias = tl.load(i_ptr)
            else:
                i_ptrs = (
                    i_ptr + stride_im * offs_cm[:, None] + stride_in * offs_cn[None, :]
                )
                if EVEN:
                    bias = tl.load(i_ptrs)
                else:
                    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
                    bias = tl.load(i_ptrs, mask=c_mask, other=0.0)
            if UNIT_SCALE and (
                EVEN or not (BIAS_IS_VECTOR or BIAS_IS_SCALAR or BIAS_IS_COLVEC)
            ):
                accumulator = accumulator + bias
            elif UNIT_SCALE and BIAS_IS_VECTOR:
                vector_bias = bias.to(tl.float32) + tl.zeros(
                    (BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32
                )
                accumulator = accumulator + vector_bias
            elif UNIT_SCALE and BIAS_IS_COLVEC:
                col_bias = tl.load(
                    i_ptr + offs_cm[:, None] * stride_im + offs_cn[None, :] * 0,
                    mask=(offs_cm[:, None] < M) & (offs_cn[None, :] < N),
                    other=0.0,
                )
                accumulator = accumulator + col_bias.to(tl.float32)
            elif UNIT_SCALE:
                scalar_bias = tl.load(i_ptr).to(tl.float32) + tl.zeros(
                    (BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32
                )
                accumulator = accumulator + scalar_bias
            else:
                accumulator = accumulator * alpha + bias * beta
        c = accumulator.to(c_ptr.dtype.element_ty)
        if EVEN:
            tl.store(c_ptrs, c)
        else:
            c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
            tl.store(c_ptrs, c, mask=c_mask)


@libentry()
@triton.jit(do_not_specialize=["alpha", "beta"])
def addmm_n1_kernel(
    a_ptr,
    b_ptr,
    i_ptr,
    c_ptr,
    alpha,
    beta,
    M,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_cm,
    stride_im,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    SKIP_BIAS: tl.constexpr = False,
    BIAS_IS_SCALAR: tl.constexpr = False,
):
    """Dedicated reduction kernel for N == 1 (matrix-vector product).

    With N == 1 the generic GEMM tile has a single valid column and the 2-D masked dot/store
    degrades to a per-column element-wise path (measured 1x1x2048 1.71ms, 2048x1x1024 5.57ms);
    this kernel drops the N dim entirely: each program owns BLOCK_SIZE_M rows, accumulates an
    fp32 reduction vector along K, and keeps only 1-D masked accesses.

    BIAS_IS_SCALAR covers bias as a scalar / (1,1) / (1,) expansion (column broadcast); every
    other legal N==1 bias shape is (M,1), addressed by row stride_im.
    """
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    m_mask = offs_m < M
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    acc = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    for k_block in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        k_offs = k_block * BLOCK_SIZE_K + offs_k
        k_mask = k_offs < K
        a = tl.load(
            a_ptr + offs_m[:, None] * stride_am + k_offs[None, :] * stride_ak,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        b = tl.load(b_ptr + k_offs * stride_bk, mask=k_mask, other=0.0)
        acc += tl.sum(a.to(tl.float32) * b[None, :].to(tl.float32), axis=1)

    if SKIP_BIAS:
        acc = acc * alpha
    else:
        if BIAS_IS_SCALAR:
            bias_value = tl.load(i_ptr).to(tl.float32)
        else:
            bias_value = tl.load(i_ptr + offs_m * stride_im, mask=m_mask, other=0.0).to(
                tl.float32
            )
        acc = acc * alpha + bias_value * beta

    tl.store(
        c_ptr + offs_m * stride_cm,
        acc.to(c_ptr.dtype.element_ty),
        mask=m_mask,
    )


def _select_addmm_n1_config(M, K):
    """Blocking for the N == 1 reduction kernel: parallel over row blocks, deep K blocks to saturate bandwidth."""
    block_m = 64 if M >= 64 else max(triton.next_power_of_2(M), 16)
    block_k = 256 if K >= 256 else max(triton.next_power_of_2(K), 16)
    return block_m, block_k, 4, 2


def _launch_addmm_n1(bias, mat1, mat2, out, beta, alpha):
    """N == 1 branch: goes through addmm_n1_kernel, avoiding the generic GEMM tile column degradation."""
    M, K = mat1.shape
    bias, bias_sm, bias_sn, is_vector, is_scalar, is_colvec = _classify_bias(bias, M, 1)
    # When N == 1, the column direction (is_vector) can only reach column 0, equivalent to scalar broadcast.
    bias_is_scalar = is_scalar or is_vector

    block_m, block_k, num_warps, num_stages = _select_addmm_n1_config(M, K)
    grid = (triton.cdiv(M, block_m),)
    with torch_device_fn.device(mat1.device):
        addmm_n1_kernel[grid](
            mat1,
            mat2,
            bias,
            out,
            alpha,
            beta,
            M,
            K,
            mat1.stride(0),
            mat1.stride(1),
            mat2.stride(0),
            out.stride(0),
            bias_sm,
            BLOCK_SIZE_M=block_m,
            BLOCK_SIZE_K=block_k,
            SKIP_BIAS=bool(beta == 0),
            BIAS_IS_SCALAR=bias_is_scalar,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out


def _launch_addmm_split_bias(
    mat1, mat2, bias, out, M, N, K, stride_am, stride_ak, stride_bk, stride_bn
):
    # Large 16-bit GEMMs: a separate flat bias add keeps the BK=512 mainloop fast (fused bias loses occupancy).
    block_m, block_n, block_k = 256, 128, 512
    grid = (triton.cdiv(M, block_m) * triton.cdiv(N, block_n),)
    device_scope = (
        _NULL_CONTEXT
        if mat1.device.index == torch_device_fn.current_device()
        else torch_device_fn.device(mat1.device)
    )
    with device_scope:
        addmm_kernel[grid](
            mat1,
            mat2,
            bias,
            out,
            1,
            1,
            M,
            N,
            K,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            0,
            0,
            out.stride(0),
            out.stride(1),
            BLOCK_SIZE_M=block_m,
            BLOCK_SIZE_N=block_n,
            BLOCK_SIZE_K=block_k,
            GROUP_M=6,
            EVEN=True,
            BIAS_IS_VECTOR=False,
            BIAS_IS_SCALAR=False,
            BIAS_IS_COLVEC=False,
            SKIP_BIAS=True,
            UNIT_SCALE=True,
            K_BLOCKS=K // block_k,
            STATIC_K=False,
            num_warps=2,
            num_stages=1,
        )
    _launch_add_flat(out, bias, out, 1.0)
    return out


def _launch_addmm(
    bias, mat1, mat2, out, beta, alpha, config_fn, group_m=None, unit_scale=None
):
    M, K = mat1.shape
    _, N = mat2.shape

    if N == 1:
        return _launch_addmm_n1(bias, mat1, mat2, out, beta, alpha)

    stride_am, stride_ak = mat1.stride()
    stride_bk, stride_bn = mat2.stride()
    if stride_am > 1 and stride_ak > 1:
        mat1 = mat1.contiguous()
        stride_am, stride_ak = mat1.stride()
    if stride_bk > 1 and stride_bn > 1:
        mat2 = mat2.contiguous()
        stride_bk, stride_bn = mat2.stride()

    bias, bias_sm, bias_sn, is_vector, is_scalar, is_colvec = _classify_bias(bias, M, N)

    if (
        alpha == 1
        and beta == 1
        and mat1.dtype in (torch.float16, torch.bfloat16)
        and out.dtype == mat1.dtype
        and bias.dtype == mat1.dtype
        and bias.shape == (M, N)
        and bias.stride(1) == 1
        and bias.stride(0) == N
        and out.stride(1) == 1
        and out.stride(0) == N
        and not (is_vector or is_scalar or is_colvec)
        and M % 256 == 0
        and N % 128 == 0
        and K % 512 == 0
        and M * N <= (1 << 31) - 1
        and M * N * K >= _SPLIT_BIAS_EPILOGUE_WORK_THRESHOLD
    ):
        return _launch_addmm_split_bias(
            mat1, mat2, bias, out, M, N, K, stride_am, stride_ak, stride_bk, stride_bn
        )

    vector_config = (
        _select_addmm_vector_bias_config(M, N, K, mat1.dtype) if is_vector else None
    )
    persistent = False
    num_programs = 0
    if vector_config is not None:
        BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages = vector_config
        even = True
        static_k = False
        k_blocks = triton.cdiv(K, BLOCK_K)
        default_group_m = 3 if M >= 2048 else 8
        total_tiles = triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N)
        # Persistent 48-program grid keeps the swizzled tile window synchronized across resident programs.
        persistent = total_tiles >= 48
        num_programs = 48 if persistent else 0
    else:
        static_config = _cached_static_config(M, N, K, mat1.dtype)
        if static_config is not None:
            BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages, static_k = static_config
            even = (M % BLOCK_M == 0) and (N % BLOCK_N == 0) and (K % BLOCK_K == 0)
            k_blocks = triton.cdiv(K, BLOCK_K)
            # Swizzle group size tuned for L2 tile reuse on the 16-bit static tier.
            default_group_m = 6 if M >= 4096 else 2 if M >= 2048 else 8
        else:
            BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages = _cached_config(
                config_fn, M, N, K, mat1.dtype
            )
            even = (M % BLOCK_M == 0) and (N % BLOCK_N == 0) and (K % BLOCK_K == 0)
            static_k = False
            k_blocks = 0
            default_group_m = 8
    if group_m is None:
        group_m = default_group_m
    if unit_scale is None:
        unit_scale = bool(alpha == 1 and beta == 1)
    single_k = 0 < K <= BLOCK_K

    # A non-row-major out (e.g. a .t() view) under "masked + row-contiguous" vectorized stores would only write
    # the tile's first row; here we fall back to the safe path: write into a contiguous temporary buffer, then copy back
    # to out.
    store_out = out
    need_copy_back = out.stride(1) != 1
    if need_copy_back:
        store_out = torch.empty((M, N), device=out.device, dtype=out.dtype)
    stride_cm, stride_cn = store_out.stride()

    total_tiles = triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N)
    grid = (min(num_programs, total_tiles),) if persistent else (total_tiles,)
    # When the current device already matches, skip one context switch (~2-3us/call, same as arange)
    device_scope = (
        _NULL_CONTEXT
        if mat1.device.index == torch_device_fn.current_device()
        else torch_device_fn.device(mat1.device)
    )
    with device_scope:
        addmm_kernel[grid](
            mat1,
            mat2,
            bias,
            store_out,
            alpha,
            beta,
            M,
            N,
            K,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            bias_sm,
            bias_sn,
            stride_cm,
            stride_cn,
            BLOCK_SIZE_M=BLOCK_M,
            BLOCK_SIZE_N=BLOCK_N,
            BLOCK_SIZE_K=BLOCK_K,
            GROUP_M=group_m,
            EVEN=even,
            BIAS_IS_VECTOR=is_vector,
            BIAS_IS_SCALAR=is_scalar,
            BIAS_IS_COLVEC=is_colvec,
            SKIP_BIAS=bool(beta == 0),
            UNIT_SCALE=unit_scale,
            SINGLE_K=single_k,
            K_BLOCKS=k_blocks,
            STATIC_K=static_k,
            PERSISTENT=persistent,
            NUM_PROGRAMS=num_programs,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        if need_copy_back:
            out.copy_(store_out)
    return out


@libentry()
@triton.jit(do_not_specialize=["alpha", "beta"])
def addmm_backward_strided_kernel(
    g_ptr,
    a_ptr,
    b_ptr,
    gs_ptr,
    da_ptr,
    db_ptr,
    alpha,
    beta,
    M,
    N,
    K,
    sgm,
    sgn,
    sa0,
    sa1,
    sb0,
    sb1,
    sgs0,
    sgs1,
    sda0,
    sda1,
    sdb0,
    sdb1,
    NUM_SELF_TILES: tl.constexpr,
    NUM_A_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    KB_N: tl.constexpr,
    KB_M: tl.constexpr,
    EVEN_SELF: tl.constexpr,
    EVEN_A: tl.constexpr,
    EVEN_B: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < NUM_SELF_TILES:
        self_grid_n = tl.cdiv(N, BLOCK_N)
        self_pid_m = pid // self_grid_n
        self_pid_n = pid % self_grid_n
        self_rm = self_pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        self_rn = self_pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        self_g_ptrs = g_ptr + self_rm[:, None] * sgm + self_rn[None, :] * sgn
        self_o_ptrs = gs_ptr + self_rm[:, None] * sgs0 + self_rn[None, :] * sgs1
        if EVEN_SELF:
            self_g = tl.load(self_g_ptrs)
            tl.store(
                self_o_ptrs,
                (self_g.to(tl.float32) * beta).to(gs_ptr.dtype.element_ty),
            )
        else:
            self_mask = (self_rm[:, None] < M) & (self_rn[None, :] < N)
            self_g = tl.load(self_g_ptrs, mask=self_mask, other=0.0)
            tl.store(
                self_o_ptrs,
                (self_g.to(tl.float32) * beta).to(gs_ptr.dtype.element_ty),
                mask=self_mask,
            )
    elif pid < NUM_SELF_TILES + NUM_A_TILES:
        a_pid = pid - NUM_SELF_TILES
        a_grid_m = tl.cdiv(M, BLOCK_M)
        a_grid_k = tl.cdiv(K, BLOCK_N)
        a_width = GROUP_M * a_grid_k
        a_group_id = a_pid // a_width
        a_group_size = min(a_grid_m - a_group_id * GROUP_M, GROUP_M)
        a_pid_m = a_group_id * GROUP_M + (a_pid % a_group_size)
        a_pid_k = (a_pid % a_width) // a_group_size

        a_rm = a_pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        a_rk = a_pid_k * BLOCK_N + tl.arange(0, BLOCK_N)
        a_rn = tl.arange(0, BLOCK_K)
        a1_ptrs = g_ptr + a_rm[:, None] * sgm + a_rn[None, :] * sgn
        b1_ptrs = b_ptr + a_rn[:, None] * sb1 + a_rk[None, :] * sb0
        a_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for a_kk in tl.static_range(KB_N):
            if EVEN_A:
                a_val = tl.load(a1_ptrs)
                b1_val = tl.load(b1_ptrs)
            else:
                a_koff = a_kk * BLOCK_K + a_rn
                a_mask_a = (a_rm[:, None] < M) & (a_koff[None, :] < N)
                a_mask_b = (a_koff[:, None] < N) & (a_rk[None, :] < K)
                a_val = tl.load(a1_ptrs, mask=a_mask_a, other=0.0)
                b1_val = tl.load(b1_ptrs, mask=a_mask_b, other=0.0)
            a_acc += tl.dot(a_val, b1_val, allow_tf32=False)
            a1_ptrs += BLOCK_K * sgn
            b1_ptrs += BLOCK_K * sb1
        a_out_ptrs = da_ptr + a_rm[:, None] * sda0 + a_rk[None, :] * sda1
        a_out = (a_acc * alpha).to(da_ptr.dtype.element_ty)
        if EVEN_A:
            tl.store(a_out_ptrs, a_out)
        else:
            a_mask_o = (a_rm[:, None] < M) & (a_rk[None, :] < K)
            tl.store(a_out_ptrs, a_out, mask=a_mask_o)
    else:
        b_pid = pid - NUM_SELF_TILES - NUM_A_TILES
        b_grid_k = tl.cdiv(K, BLOCK_M)
        b_grid_n = tl.cdiv(N, BLOCK_N)
        b_width = GROUP_M * b_grid_n
        b_group_id = b_pid // b_width
        b_group_size = min(b_grid_k - b_group_id * GROUP_M, GROUP_M)
        b_pid_k = b_group_id * GROUP_M + (b_pid % b_group_size)
        b_pid_n = (b_pid % b_width) // b_group_size

        b_rk = b_pid_k * BLOCK_M + tl.arange(0, BLOCK_M)
        b_rn = b_pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        b_rm = tl.arange(0, BLOCK_K)
        a2_ptrs = a_ptr + b_rk[:, None] * sa1 + b_rm[None, :] * sa0
        b2_ptrs = g_ptr + b_rm[:, None] * sgm + b_rn[None, :] * sgn
        b_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for b_kk in tl.static_range(KB_M):
            if EVEN_B:
                a2_val = tl.load(a2_ptrs)
                b2_val = tl.load(b2_ptrs)
            else:
                b_moff = b_kk * BLOCK_K + b_rm
                b_mask_a = (b_rk[:, None] < K) & (b_moff[None, :] < M)
                b_mask_b = (b_moff[:, None] < M) & (b_rn[None, :] < N)
                a2_val = tl.load(a2_ptrs, mask=b_mask_a, other=0.0)
                b2_val = tl.load(b2_ptrs, mask=b_mask_b, other=0.0)
            b_acc += tl.dot(a2_val, b2_val, allow_tf32=False)
            a2_ptrs += BLOCK_K * sa0
            b2_ptrs += BLOCK_K * sgm
        b_out_ptrs = db_ptr + b_rk[:, None] * sdb0 + b_rn[None, :] * sdb1
        b_out = (b_acc * alpha).to(db_ptr.dtype.element_ty)
        if EVEN_B:
            tl.store(b_out_ptrs, b_out)
        else:
            b_mask_o = (b_rk[:, None] < K) & (b_rn[None, :] < N)
            tl.store(b_out_ptrs, b_out, mask=b_mask_o)


@libentry()
@triton.jit(do_not_specialize=["alpha", "beta"])
def addmm_backward_contig_kernel(
    g_ptr,
    a_ptr,
    b_ptr,
    out_ptr,
    alpha,
    beta,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_self_tiles: tl.constexpr = ((M + BLOCK_M - 1) // BLOCK_M) * (
        (N + BLOCK_N - 1) // BLOCK_N
    )
    num_a_tiles: tl.constexpr = ((M + BLOCK_M - 1) // BLOCK_M) * (
        (K + BLOCK_N - 1) // BLOCK_N
    )
    kb_n: tl.constexpr = (N + BLOCK_K - 1) // BLOCK_K
    kb_m: tl.constexpr = (M + BLOCK_K - 1) // BLOCK_K
    even_self: tl.constexpr = (M % BLOCK_M == 0) and (N % BLOCK_N == 0)
    even_a: tl.constexpr = (
        (M % BLOCK_M == 0) and (K % BLOCK_N == 0) and (N % BLOCK_K == 0)
    )
    even_b: tl.constexpr = (
        (K % BLOCK_M == 0) and (N % BLOCK_N == 0) and (M % BLOCK_K == 0)
    )
    if pid < num_self_tiles:
        self_grid_n = tl.cdiv(N, BLOCK_N)
        self_pid_m = pid // self_grid_n
        self_pid_n = pid % self_grid_n
        self_rm = self_pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        self_rn = self_pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        self_g_ptrs = g_ptr + self_rm[:, None] * N + self_rn[None, :]
        self_o_ptrs = out_ptr + self_rm[:, None] * N + self_rn[None, :]
        if even_self:
            self_g = tl.load(self_g_ptrs)
            tl.store(
                self_o_ptrs,
                (self_g.to(tl.float32) * beta).to(out_ptr.dtype.element_ty),
            )
        else:
            self_mask = (self_rm[:, None] < M) & (self_rn[None, :] < N)
            self_g = tl.load(self_g_ptrs, mask=self_mask, other=0.0)
            tl.store(
                self_o_ptrs,
                (self_g.to(tl.float32) * beta).to(out_ptr.dtype.element_ty),
                mask=self_mask,
            )
    elif pid < num_self_tiles + num_a_tiles:
        a_pid = pid - num_self_tiles
        a_grid_m = tl.cdiv(M, BLOCK_M)
        a_grid_k = tl.cdiv(K, BLOCK_N)
        a_width = 8 * a_grid_k
        a_group_id = a_pid // a_width
        a_group_size = min(a_grid_m - a_group_id * 8, 8)
        a_pid_m = a_group_id * 8 + (a_pid % a_group_size)
        a_pid_k = (a_pid % a_width) // a_group_size

        a_rm = a_pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        a_rk = a_pid_k * BLOCK_N + tl.arange(0, BLOCK_N)
        a_rn = tl.arange(0, BLOCK_K)
        a1_ptrs = g_ptr + a_rm[:, None] * N + a_rn[None, :]
        b1_ptrs = b_ptr + a_rn[:, None] + a_rk[None, :] * N
        a_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for a_kk in tl.static_range(kb_n):
            if even_a:
                a_val = tl.load(a1_ptrs)
                b1_val = tl.load(b1_ptrs)
            else:
                a_koff = a_kk * BLOCK_K + a_rn
                a_mask_a = (a_rm[:, None] < M) & (a_koff[None, :] < N)
                a_mask_b = (a_koff[:, None] < N) & (a_rk[None, :] < K)
                a_val = tl.load(a1_ptrs, mask=a_mask_a, other=0.0)
                b1_val = tl.load(b1_ptrs, mask=a_mask_b, other=0.0)
            a_acc += tl.dot(a_val, b1_val, allow_tf32=False)
            a1_ptrs += BLOCK_K
            b1_ptrs += BLOCK_K
        a_out_ptrs = out_ptr + M * N + a_rm[:, None] * K + a_rk[None, :]
        a_out = (a_acc * alpha).to(out_ptr.dtype.element_ty)
        if even_a:
            tl.store(a_out_ptrs, a_out)
        else:
            a_mask_o = (a_rm[:, None] < M) & (a_rk[None, :] < K)
            tl.store(a_out_ptrs, a_out, mask=a_mask_o)
    else:
        b_pid = pid - num_self_tiles - num_a_tiles
        b_grid_k = tl.cdiv(K, BLOCK_M)
        b_grid_n = tl.cdiv(N, BLOCK_N)
        b_width = 8 * b_grid_n
        b_group_id = b_pid // b_width
        b_group_size = min(b_grid_k - b_group_id * 8, 8)
        b_pid_k = b_group_id * 8 + (b_pid % b_group_size)
        b_pid_n = (b_pid % b_width) // b_group_size

        b_rk = b_pid_k * BLOCK_M + tl.arange(0, BLOCK_M)
        b_rn = b_pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        b_rm = tl.arange(0, BLOCK_K)
        a2_ptrs = a_ptr + b_rk[:, None] + b_rm[None, :] * K
        b2_ptrs = g_ptr + b_rm[:, None] * N + b_rn[None, :]
        b_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for b_kk in tl.static_range(kb_m):
            if even_b:
                a2_val = tl.load(a2_ptrs)
                b2_val = tl.load(b2_ptrs)
            else:
                b_moff = b_kk * BLOCK_K + b_rm
                b_mask_a = (b_rk[:, None] < K) & (b_moff[None, :] < M)
                b_mask_b = (b_moff[:, None] < M) & (b_rn[None, :] < N)
                a2_val = tl.load(a2_ptrs, mask=b_mask_a, other=0.0)
                b2_val = tl.load(b2_ptrs, mask=b_mask_b, other=0.0)
            b_acc += tl.dot(a2_val, b2_val, allow_tf32=False)
            a2_ptrs += BLOCK_K * K
            b2_ptrs += BLOCK_K * N
        b_out_ptrs = out_ptr + M * N + M * K + b_rk[:, None] * N + b_rn[None, :]
        b_out = (b_acc * alpha).to(out_ptr.dtype.element_ty)
        if even_b:
            tl.store(b_out_ptrs, b_out)
        else:
            b_mask_o = (b_rk[:, None] < K) & (b_rn[None, :] < N)
            tl.store(b_out_ptrs, b_out, mask=b_mask_o)


_ADDMM_BACKWARD_CONFIG_CACHE = {}


def _select_addmm_backward_config(M, N, K, dtype):
    """Tile selection for the fused backward GEMMs (same DSM budget as addmm)."""
    key = (M, N, K, dtype)
    config = _ADDMM_BACKWARD_CONFIG_CACHE.get(key)
    if config is None:
        config = _fit_dsm_budget(128, 128, 128, 2, 2, dtype)
        _ADDMM_BACKWARD_CONFIG_CACHE[key] = config
    return config


def _addmm_backward_strided(grad_output, mat1, mat2, beta, alpha):
    M, N = grad_output.shape
    K = mat1.shape[1]
    grad_self = torch.empty((M, N), device=grad_output.device, dtype=grad_output.dtype)
    grad_mat1 = torch.empty((M, K), device=grad_output.device, dtype=grad_output.dtype)
    grad_mat2 = torch.empty((K, N), device=grad_output.device, dtype=grad_output.dtype)
    if M == 0 or N == 0:
        if M == 0 and K > 0 and N > 0:
            grad_mat2 = torch.zeros(
                (K, N), device=grad_output.device, dtype=grad_output.dtype
            )
        if N == 0 and M > 0 and K > 0:
            grad_mat1 = torch.zeros(
                (M, K), device=grad_output.device, dtype=grad_output.dtype
            )
        return grad_self, grad_mat1, grad_mat2
    block_m, block_n, block_k, num_warps, num_stages = _select_addmm_backward_config(
        M, N, K, grad_output.dtype
    )
    kb_n = triton.cdiv(N, block_k)
    kb_m = triton.cdiv(M, block_k)
    if kb_n > 64 or kb_m > 64:
        from flag_gems.ops.addmm import addmm_backward as _generic_addmm_backward

        return _generic_addmm_backward(grad_output, mat1, mat2, beta=beta, alpha=alpha)
    num_self = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
    num_a = triton.cdiv(M, block_m) * triton.cdiv(K, block_n)
    num_b = triton.cdiv(K, block_m) * triton.cdiv(N, block_n)
    grid = (num_self + num_a + num_b,)
    even_self = (M % block_m == 0) and (N % block_n == 0)
    even_a = (M % block_m == 0) and (K % block_n == 0) and (N % block_k == 0)
    even_b = (K % block_m == 0) and (N % block_n == 0) and (M % block_k == 0)
    device_scope = (
        _NULL_CONTEXT
        if grad_output.device.index == torch_device_fn.current_device()
        else torch_device_fn.device(grad_output.device)
    )
    with device_scope:
        addmm_backward_strided_kernel[grid](
            grad_output,
            mat1,
            mat2,
            grad_self,
            grad_mat1,
            grad_mat2,
            alpha,
            beta,
            M,
            N,
            K,
            grad_output.stride(0),
            grad_output.stride(1),
            mat1.stride(0),
            mat1.stride(1),
            mat2.stride(0),
            mat2.stride(1),
            grad_self.stride(0),
            grad_self.stride(1),
            grad_mat1.stride(0),
            grad_mat1.stride(1),
            grad_mat2.stride(0),
            grad_mat2.stride(1),
            NUM_SELF_TILES=num_self,
            NUM_A_TILES=num_a,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_M=8,
            KB_N=kb_n,
            KB_M=kb_m,
            EVEN_SELF=even_self,
            EVEN_A=even_a,
            EVEN_B=even_b,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return grad_self, grad_mat1, grad_mat2


def addmm_backward(grad_output, mat1, mat2, beta=1.0, alpha=1.0):
    logger.debug("GEMS_ENFLAME_GCU400 ADDMM_BACKWARD")
    dtype = grad_output.dtype
    if dtype == torch.float64:
        from flag_gems.ops.addmm import addmm_backward as _generic_addmm_backward

        return _generic_addmm_backward(grad_output, mat1, mat2, beta=beta, alpha=alpha)
    M, N = grad_output.shape
    K = mat1.shape[1]
    if (
        M == 0
        or N == 0
        or not grad_output.is_contiguous()
        or not mat1.is_contiguous()
        or not mat2.is_contiguous()
    ):
        return _addmm_backward_strided(grad_output, mat1, mat2, beta, alpha)
    block_m, block_n, block_k, num_warps, num_stages = _select_addmm_backward_config(
        M, N, K, dtype
    )
    kb_n = triton.cdiv(N, block_k)
    kb_m = triton.cdiv(M, block_k)
    if kb_n > 64 or kb_m > 64:
        from flag_gems.ops.addmm import addmm_backward as _generic_addmm_backward

        return _generic_addmm_backward(grad_output, mat1, mat2, beta=beta, alpha=alpha)
    num_self = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
    num_a = triton.cdiv(M, block_m) * triton.cdiv(K, block_n)
    num_b = triton.cdiv(K, block_m) * triton.cdiv(N, block_n)
    grid = (num_self + num_a + num_b,)
    size_self = M * N
    size_a = M * K
    out_buf = torch.empty(
        (size_self + size_a + K * N), device=grad_output.device, dtype=dtype
    )
    grad_self = out_buf.as_strided((M, N), (N, 1), 0)
    grad_mat1 = out_buf.as_strided((M, K), (K, 1), size_self)
    grad_mat2 = out_buf.as_strided((K, N), (N, 1), size_self + size_a)
    device_scope = (
        _NULL_CONTEXT
        if grad_output.device.index == torch_device_fn.current_device()
        else torch_device_fn.device(grad_output.device)
    )
    with device_scope:
        addmm_backward_contig_kernel[grid](
            grad_output,
            mat1,
            mat2,
            out_buf,
            alpha,
            beta,
            M=M,
            N=N,
            K=K,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return grad_self, grad_mat1, grad_mat2


class AddmmFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bias, mat1, mat2, beta, alpha):
        ctx.save_for_backward(mat1, mat2)
        ctx.beta = beta
        ctx.alpha = alpha
        out = mat1.new_empty((mat1.shape[0], mat2.shape[1]))
        return _launch_addmm(bias, mat1, mat2, out, beta, alpha, _select_addmm_config)

    @staticmethod
    def backward(ctx, grad_output):
        mat1, mat2 = ctx.saved_tensors
        grad_self, grad_mat1, grad_mat2 = addmm_backward(
            grad_output, mat1, mat2, beta=ctx.beta, alpha=ctx.alpha
        )
        return grad_self, grad_mat1, grad_mat2, None, None


def addmm(bias, mat1, mat2, *, beta=1, alpha=1):
    logger.debug("GEMS_ENFLAME_GCU400 ADDMM")
    assert mat1.shape[1] == mat2.shape[0], "Incompatible dimensions"
    if bias.numel() != 1 and bias.shape != (mat1.shape[0], mat2.shape[1]):
        # Common fast path (bias shape already equals out) skips one broadcastable_to call
        assert broadcastable_to(
            bias.shape, (mat1.shape[0], mat2.shape[1])
        ), "Incompatible input shape"
    if torch.is_grad_enabled() and (
        bias.requires_grad or mat1.requires_grad or mat2.requires_grad
    ):
        return AddmmFunction.apply(bias, mat1, mat2, beta, alpha)
    # new_empty reuses an existing tensor's device/dtype, saving one
    # device/dtype resolution versus torch.empty(device=...) (this round's A/B: 85us -> 81us)
    out = mat1.new_empty((mat1.shape[0], mat2.shape[1]))
    return _launch_addmm(bias, mat1, mat2, out, beta, alpha, _select_addmm_config)


addmm.attaches_autograd = True

# Publish the override at the generic path so the _FULL_CONFIG addmm entry keeps its Autograd fallthrough.
flag_gems.ops.addmm = addmm


def addmm_out(bias, mat1, mat2, *, beta=1, alpha=1, out=None):
    logger.debug("GEMS_ENFLAME_GCU400 ADDMM_OUT")
    assert mat1.shape[1] == mat2.shape[0], "Incompatible dimensions"
    if bias.numel() != 1 and bias.shape != (mat1.shape[0], mat2.shape[1]):
        # Common fast path (bias shape already equals out) skips one broadcastable_to call
        assert broadcastable_to(
            bias.shape, (mat1.shape[0], mat2.shape[1])
        ), "Incompatible input shape"
    if out is None:
        out = mat1.new_empty((mat1.shape[0], mat2.shape[1]))
    else:
        assert out.shape == (mat1.shape[0], mat2.shape[1]), "Incompatible output shape"
    return _launch_addmm(bias, mat1, mat2, out, beta, alpha, _select_addmm_out_config)
