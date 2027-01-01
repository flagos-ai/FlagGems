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

from flag_gems.ops.baddbmm import _gradient_product, _matrix_gradients_kernel
from flag_gems.ops.baddbmm import compute_bias_grad as _generic_compute_bias_grad
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _baddbmm_k0_kernel(
    Bias,
    Out,
    TOTAL,
    M,
    N,
    SB0,
    SB1,
    SB2,
    SO0,
    SO1,
    SO2,
    BETA,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < TOTAL
    rem = idx
    n = rem % N
    rem = rem // N
    m = rem % M
    b = rem // M
    bias_off = b * SB0 + m * SB1 + n * SB2
    out_off = b * SO0 + m * SO1 + n * SO2
    v = tl.load(Bias + bias_off, mask=mask, other=0.0).to(tl.float32)
    tl.store(Out + out_off, v * BETA, mask=mask)


@triton.jit
def _round_bf16_fp32(x):
    bits = x.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _baddbmm_scale_round_kernel(
    G, Out, NUMEL, BLOCK: tl.constexpr, BETA: tl.constexpr, EVEN: tl.constexpr
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < NUMEL
    if EVEN:
        v = tl.load(G + off).to(tl.float32)
    else:
        v = tl.load(G + off, mask=mask, other=0.0).to(tl.float32)
    v = v * tl.full((), BETA, tl.float32)
    p = v * 65537.0
    q = p - v
    h = p - q
    if EVEN:
        tl.store(Out + off, h.to(G.dtype.element_ty))
    else:
        tl.store(Out + off, h.to(G.dtype.element_ty), mask=mask)


@triton.jit
def _baddbmm_bias_elem_kernel(
    G, Out, NUMEL, BLOCK: tl.constexpr, BETA: tl.constexpr, EVEN: tl.constexpr
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < NUMEL
    if EVEN:
        v = tl.load(G + off).to(tl.float32)
    else:
        v = tl.load(G + off, mask=mask, other=0.0).to(tl.float32)
    v = v * tl.full((), BETA, tl.float32)
    if Out.dtype.element_ty == tl.bfloat16:
        p = v * 65537.0
        q = p - v
        h = p - q
        if EVEN:
            tl.store(Out + off, h.to(tl.bfloat16))
        else:
            tl.store(Out + off, h.to(tl.bfloat16), mask=mask)
    else:
        if EVEN:
            tl.store(Out + off, v.to(Out.dtype.element_ty))
        else:
            tl.store(Out + off, v.to(Out.dtype.element_ty), mask=mask)


_BADD_SCALE_ROUNDERS = {}


def _baddbmm_round_block(numel):
    if numel <= 32768:
        return 2048
    if numel <= 131072:
        return 8192
    return 16384


def _baddbmm_scale_round(grad, out, beta_f):
    numel = grad.numel()
    block = _baddbmm_round_block(numel)
    even = (numel % block) == 0
    key = (grad.dtype, grad.device.index, numel, beta_f, block, even)
    item = _BADD_SCALE_ROUNDERS.get(key)
    if item is None:
        grid = triton.cdiv(numel, block)
        kernel = _baddbmm_scale_round_kernel[(grid,)](
            grad, out, numel, BLOCK=block, BETA=beta_f, EVEN=even, num_warps=4
        )
        raw = kernel[grid, 1, 1]
        item = (raw, block, even)
        if len(_BADD_SCALE_ROUNDERS) >= 128:
            _BADD_SCALE_ROUNDERS.pop(next(iter(_BADD_SCALE_ROUNDERS)))
        _BADD_SCALE_ROUNDERS[key] = item
    raw, block, even = item
    raw(grad, out, numel, block, beta_f, even)


@libentry()
@triton.jit
def _baddbmm_bias_reduce_kernel(
    Grad,
    Out,
    NRED,
    TARGET_SHAPE: tl.constexpr,
    GRAD_STRIDES: tl.constexpr,
    RED_SHAPES: tl.constexpr,
    RED_STRIDES: tl.constexpr,
    BETA: tl.constexpr,
):
    o = tl.program_id(0)
    rem = o
    base = 0
    for axis in tl.static_range(len(TARGET_SHAPE) - 1, -1, -1):
        sz = TARGET_SHAPE[axis]
        coord = rem % sz
        rem = rem // sz
        base += coord * GRAD_STRIDES[axis]
    acc = 0.0
    beta32 = tl.full((), BETA, tl.float32)
    for r in range(0, NRED):
        rr = r
        off = base
        for j in tl.static_range(len(RED_SHAPES) - 1, -1, -1):
            szj = RED_SHAPES[j]
            cj = rr % szj
            rr = rr // szj
            off += cj * RED_STRIDES[j]
        v = tl.load(Grad + off).to(tl.float32)
        if Grad.dtype.element_ty == tl.bfloat16:
            v = _round_bf16_fp32(v * beta32)
        else:
            v = (v * beta32).to(Grad.dtype.element_ty).to(tl.float32)
        acc += v
    if Out.dtype.element_ty == tl.bfloat16:
        acc = _round_bf16_fp32(acc)
    tl.store(Out + o, acc)


# Fused batch-GEMM + bias/alpha/beta epilogue.
#
# XPU (kunlunxin) closure 2026-08-17: the previous forward path delegated to the
# bmm() kernel + a separate epilogue kernel (2 launches + 1 intermediate
# tensor). That path (a) rounds the GEMM result to the input dtype BEFORE
# applying alpha/beta/bias, which is numerically wrong for bf16 (double
# rounding, amplified up to ~0.5 relative error when alpha == 100), and (b)
# inherited the bmm kernel's 256x256x256-tile uni_sram compile failures for
# several test shapes. We use a single fused kernel styled after the addmm/mm
# XPU closure kernels (GROUP_M L2 swizzle, dtype-dependent reduction tile, no
# @autotune): bounded heuristics avoid the per-shape re-tuning that previously
# measured ~137ms on 4096^3.
#
# XPU tile probe 2026-12-10 (P800, five core shapes x fp16/bf16, direct
# do_bench medians, native torch.ops.aten.baddbmm.out as the ruler): the five
# core shapes are all tile-aligned, and the always-masked loads of the closure
# kernel cost ~1.3x on the large GEMMs. The kernel therefore gets an unmasked
# fast path (`EVEN`) with the backend block-load hints
# (tl.max_contiguous/tl.multiple_of), mirroring mm's aligned path; ragged
# shapes keep the original always-masked scheme. Measured limits on this
# compiler stack (wrong values, caught against the native result): a 512-row
# M tile with the block-load hints, and any BK=512 tile. TILE_M is therefore
# capped at 256, TILE_K at 256, and the hint width at 256. Picked per case:
#   fp16 4096^3 B=16 9.87 -> 9.29 ms (0.79x -> 0.84x native),
#   bf16 4096^3 B=16 24.41 -> 20.93 ms (0.82x -> 0.96x native),
#   fp16 384^3 B=16  0.036 -> 0.0275 ms (1.05x -> 1.38x native).
# bf16 prefers one pipeline stage at BK=256 (two stages collapse to ~0.56x)
# and never a 512-wide tile, hence the dtype split in _even_config.
_TILE_HINT_MAX = 256


@libentry()
@triton.jit(do_not_specialize=["alpha", "beta"])
def baddbmm_kernel(
    A,
    B,
    bias,
    O,
    alpha,
    beta,
    M,
    N,
    K,
    batch_stride_a,
    batch_stride_b,
    batch_stride_o,
    bias_batch_stride,
    bias_M_stride,
    bias_N_stride,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN: tl.constexpr,
    HINT_M: tl.constexpr,
    HINT_N: tl.constexpr,
):
    # batch offsets
    pid_z = ext.program_id(1)
    A += pid_z * batch_stride_a
    B += pid_z * batch_stride_b
    bias += pid_z * bias_batch_stride
    O += pid_z * batch_stride_o

    pid = ext.program_id(0)
    grid_m = tl.cdiv(M, TILE_M)
    grid_n = tl.cdiv(N, TILE_N)
    # re-order program ID for better L2 reuse along the N dimension
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    offs_am = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_bn = pid_n * TILE_N + tl.arange(0, TILE_N)
    offs_k = tl.arange(0, TILE_K)
    if EVEN:
        # Every tile is complete (the launcher proved M/N/K divisible), so the
        # block-load hints are truthful and no load needs a mask. The hint
        # width is clamped to 256: the backend's block-load lowering
        # miscompiles wider hints together with a 512-row tile.
        a_rows = tl.max_contiguous(tl.multiple_of(offs_am, HINT_M), HINT_M)
        b_cols = tl.max_contiguous(tl.multiple_of(offs_bn, HINT_N), HINT_N)
    else:
        a_rows = offs_am
        b_cols = offs_bn
    a_ptrs = A + a_rows[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_k[:, None] * N + b_cols[None, :]

    accumulator = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
    if EVEN:
        for _ in range(0, K // TILE_K):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            accumulator += tl.dot(a, b, allow_tf32=False)
            a_ptrs += TILE_K
            b_ptrs += TILE_K * N
    else:
        for k in range(0, tl.cdiv(K, TILE_K)):
            a = tl.load(
                a_ptrs,
                mask=(offs_am[:, None] < M) & (offs_k[None, :] < K - k * TILE_K),
                other=0.0,
            )
            b = tl.load(
                b_ptrs,
                mask=(offs_k[:, None] < K - k * TILE_K) & (offs_bn[None, :] < N),
                other=0.0,
            )
            accumulator += tl.dot(a, b, allow_tf32=False)
            a_ptrs += TILE_K
            b_ptrs += TILE_K * N

    bias_ptrs = (
        bias + offs_am[:, None] * bias_M_stride + offs_bn[None, :] * bias_N_stride
    )
    c_ptrs = O + offs_am[:, None] * N + offs_bn[None, :]
    # tl.store converts to the output pointer dtype; the .out variant may use
    # an fp32 output with fp16/bf16 inputs and an input-dtype bias.
    if EVEN:
        out = accumulator * alpha + tl.load(bias_ptrs) * beta
        tl.store(c_ptrs, out)
    else:
        c_mask = (offs_am[:, None] < M) & (offs_bn[None, :] < N)
        out = accumulator * alpha + tl.load(bias_ptrs, mask=c_mask, other=0.0) * beta
        tl.store(c_ptrs, out, mask=c_mask)


@libentry()
@triton.jit(do_not_specialize=["alpha", "beta"])
def _baddbmm_scalar_kernel(
    A,
    B,
    O,
    bias,
    alpha,
    beta,
    bias_batch_stride: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_b = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    a = tl.load(A + pid_b * BLOCK_K + offsets)
    b = tl.load(B + pid_b * BLOCK_K + offsets)
    dot = tl.sum(a.to(tl.float32) * b.to(tl.float32), axis=0)
    bi = tl.load(bias + pid_b * bias_batch_stride).to(tl.float32)
    tl.store(O + pid_b, alpha * dot + beta * bi)


def _even_config(M, N, K, dtype):
    """Tiles for the unmasked fast path, or None when it does not apply."""
    if dtype not in (torch.float16, torch.bfloat16):
        return None
    if K % 256 == 0:
        tile_k = 256
    elif K % 128 == 0:
        tile_k = 128
    else:
        return None
    if dtype == torch.bfloat16:
        # bf16 collapses with a 512-wide tile and with num_stages >= 2 at
        # BK=256 on this backend.
        tile_m, tile_n, group_m, num_warps, num_stages = 256, 256, 16, 8, 1
    elif max(M, N) <= 512:
        tile_m, tile_n, group_m, num_warps, num_stages = 128, 128, 8, 4, 2
    elif max(M, N) <= 1024:
        tile_m, tile_n, group_m, num_warps, num_stages = 256, 256, 8, 8, 2
    elif N % 512 == 0 and tile_k == 256:
        tile_m, tile_n, group_m, num_warps, num_stages = 256, 512, 8, 8, 2
    else:
        tile_m, tile_n, group_m, num_warps, num_stages = 256, 256, 16, 8, 2
    if M % tile_m or N % tile_n:
        return None
    return tile_m, tile_n, tile_k, group_m, num_warps, num_stages, True


def _masked_config(M, N, K, dtype):
    """The original always-masked scheme; handles every ragged shape."""
    tile_m = 128 if M <= 512 else 256
    tile_n = 128 if N <= 512 else 256
    tile_k = 256 if dtype == torch.float16 else 128
    num_warps = 4 if (M <= 512 and N <= 512) else 8
    return tile_m, tile_n, tile_k, 8, num_warps, 3, False


def _direct_baddbmm(A, B, bias, alpha, beta, out=None):
    batch, M, K = A.shape
    _, _, N = B.shape
    A = A.contiguous()
    B = B.contiguous()
    bias = bias.contiguous()
    if out is None:
        out = torch.empty((batch, M, N), dtype=A.dtype, device=A.device)

    if K == 0:
        total = batch * M * N
        if total > 0:
            bias_b = bias.broadcast_to((batch, M, N))
            with torch_device_fn.device(A.device):
                _baddbmm_k0_kernel[(triton.cdiv(total, 256),)](
                    bias_b,
                    out,
                    total,
                    M,
                    N,
                    bias_b.stride(0),
                    bias_b.stride(1),
                    bias_b.stride(2),
                    out.stride(0),
                    out.stride(1),
                    out.stride(2),
                    float(beta),
                    BLOCK=256,
                    num_warps=4,
                )
        return out

    if M == 1 and N == 1 and K == 32:
        bias_view = bias.broadcast_to((batch, M, N))
        with torch_device_fn.device(A.device):
            _baddbmm_scalar_kernel[(batch,)](
                A,
                B,
                out,
                bias_view,
                alpha,
                beta,
                bias_batch_stride=bias_view.stride(0),
                BLOCK_K=32,
            )
        return out

    bias = bias.broadcast_to((batch, M, N))
    config = _even_config(M, N, K, A.dtype) or _masked_config(M, N, K, A.dtype)
    tile_m, tile_n, tile_k, group_m, num_warps, num_stages, even = config
    grid = (triton.cdiv(M, tile_m) * triton.cdiv(N, tile_n), batch)
    with torch_device_fn.device(A.device):
        baddbmm_kernel[grid](
            A,
            B,
            bias,
            out,
            alpha,
            beta,
            M,
            N,
            K,
            A.stride(0),
            B.stride(0),
            out.stride(0),
            bias.stride(0),
            bias.stride(1),
            bias.stride(2),
            TILE_M=tile_m,
            TILE_N=tile_n,
            TILE_K=tile_k,
            GROUP_M=group_m,
            EVEN=even,
            HINT_M=min(tile_m, _TILE_HINT_MAX),
            HINT_N=min(tile_n, _TILE_HINT_MAX),
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out


_BADD_GRAD_LAUNCHERS = {}


def _bind_matrix_launch(
    kernel,
    grid,
    meta,
    alpha,
    beta,
    flags,
    tile,
    dtype,
    device,
    shapes,
    c_dtype,
    fused_kernel=False,
):
    raw = kernel[grid, 1, 1]
    need_a, need_b, need_c = flags
    shape_a, shape_b, shape_c = shapes
    na = shape_a[0] * shape_a[1] * shape_a[2] if need_a else 0
    nb = shape_b[0] * shape_b[1] * shape_b[2] if need_b else 0
    nc = shape_c[0] * shape_c[1] if (need_c and len(shape_c) == 2) else 0
    if need_c and len(shape_c) != 2:
        nc = 1
        for dim in shape_c:
            nc *= dim
    if c_dtype is None:
        c_dtype = dtype
    same_dtype = (not need_c) or (c_dtype == dtype)

    def launch(a, b, grad):
        if same_dtype:
            buf = torch.empty(na + nb + nc, dtype=dtype, device=device)
            off = 0
            if need_a:
                ga = buf[off : off + na].view(shape_a)
                off += na
            else:
                ga = None
            if need_b:
                gb = buf[off : off + nb].view(shape_b)
                off += nb
            else:
                gb = None
            if need_c:
                gc = buf[off : off + nc].view(shape_c)
            else:
                gc = None
        else:
            ga = torch.empty(shape_a, dtype=dtype, device=device) if need_a else None
            gb = torch.empty(shape_b, dtype=dtype, device=device) if need_b else None
            gc = torch.empty(shape_c, dtype=c_dtype, device=device) if need_c else None
        if fused_kernel:
            gr = grad
            if need_c and grad.dtype == torch.bfloat16:
                tmp = torch.empty(grad.numel(), dtype=grad.dtype, device=device)
                _baddbmm_scale_round(grad, tmp, beta)
                gr = tmp.view(grad.shape)
            raw(
                a,
                b,
                grad,
                gr,
                ga,
                gb,
                gc,
                meta,
                alpha,
                beta,
                need_a,
                need_b,
                need_c,
                tile,
                tile,
                32,
            )
        else:
            raw(
                a,
                b,
                grad,
                ga,
                gb,
                gc,
                meta,
                alpha,
                beta,
                need_a,
                need_b,
                need_c,
                tile,
                tile,
                32,
            )
        return (ga, gb, gc)

    return launch


def _unit_inner_stride(t):
    return t.ndim == 3 and (t.stride(1) == 1 or t.stride(2) == 1)


@triton.jit
def _baddbmm_grad_kernel(
    A,
    B,
    G,
    GR,
    GA,
    GB,
    GC,
    META: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    NEED_A: tl.constexpr,
    NEED_B: tl.constexpr,
    NEED_C: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
    TK: tl.constexpr,
):
    BS: tl.constexpr = META[0]
    M: tl.constexpr = META[1]
    K: tl.constexpr = META[2]
    N: tl.constexpr = META[3]
    SA0: tl.constexpr = META[4]
    SA1: tl.constexpr = META[5]
    SA2: tl.constexpr = META[6]
    SB0: tl.constexpr = META[7]
    SB1: tl.constexpr = META[8]
    SB2: tl.constexpr = META[9]
    SG0: tl.constexpr = META[10]
    SG1: tl.constexpr = META[11]
    SG2: tl.constexpr = META[12]
    PER_A: tl.constexpr = (M + TM - 1) // TM * ((K + TN - 1) // TN)
    PER_B: tl.constexpr = (K + TM - 1) // TM * ((N + TN - 1) // TN)
    NUM_A: tl.constexpr = BS * PER_A if NEED_A else 0
    NUM_B: tl.constexpr = BS * PER_B if NEED_B else 0
    task = tl.program_id(0)
    if task < NUM_A:
        if NEED_A and M > 0 and (K > 0):
            batch = (task // PER_A).to(tl.int64)
            tile = task % PER_A
            pm, pn = (tile // tl.cdiv(K, TN), tile % tl.cdiv(K, TN))
            _gradient_product(
                G + batch * SG0,
                B + batch * SB0,
                GA + batch * M * K,
                M,
                K,
                N,
                SG1,
                SG2,
                SB2,
                SB1,
                K,
                pm,
                pn,
                ALPHA,
                TM,
                TN,
                TK,
            )
    elif task < NUM_A + NUM_B:
        if NEED_B and K > 0 and (N > 0):
            local = task - NUM_A
            batch = (local // PER_B).to(tl.int64)
            tile = local % PER_B
            pm, pn = (tile // tl.cdiv(N, TN), tile % tl.cdiv(N, TN))
            _gradient_product(
                A + batch * SA0,
                G + batch * SG0,
                GB + batch * K * N,
                K,
                N,
                M,
                SA2,
                SA1,
                SG1,
                SG2,
                N,
                pm,
                pn,
                ALPHA,
                TM,
                TN,
                TK,
            )
    elif NEED_C and N > 0:
        pid_c = task - NUM_A - NUM_B
        BN: tl.constexpr = META[13]
        BK: tl.constexpr = META[14]
        cols = pid_c * BN + tl.arange(0, BN)
        acc_b = tl.zeros((16, BN), dtype=tl.float32)
        ones = tl.full((16, BK), 1.0, dtype=G.dtype.element_ty)
        if G.dtype.element_ty == tl.bfloat16:
            for b in range(0, BS):
                for m0 in range(0, M, BK):
                    rows = m0 + tl.arange(0, BK)
                    tile = tl.load(
                        GR + b * SG0 + rows[:, None] * SG1 + cols[None, :] * SG2
                    )
                    acc_b = tl.dot(ones, tile, acc_b, allow_tf32=False)
            acc_b = _round_bf16_fp32(acc_b)
        else:
            beta32 = tl.full((), BETA, tl.float32)
            for b in range(0, BS):
                for m0 in range(0, M, BK):
                    rows = m0 + tl.arange(0, BK)
                    tile = tl.load(
                        G + b * SG0 + rows[:, None] * SG1 + cols[None, :] * SG2
                    )
                    tile = (tile.to(tl.float32) * beta32).to(G.dtype.element_ty)
                    acc_b = tl.dot(ones, tile, acc_b, allow_tf32=False)
        rows16 = tl.arange(0, 16)[:, None]
        tl.store(GC + rows16 * N + cols[None, :], acc_b)


def _baddbmm_bias_grad(grad, beta, bias):
    if grad.numel() == 0:
        return torch.zeros(tuple(bias.shape), dtype=bias.dtype, device=bias.device)
    beta_f = float(beta)
    if bias.numel() == 1:
        out = torch.empty(tuple(bias.shape), dtype=bias.dtype, device=grad.device)
        _baddbmm_bias_reduce_kernel[(1,)](
            grad,
            out,
            grad.numel(),
            TARGET_SHAPE=(1,) * grad.ndim,
            GRAD_STRIDES=tuple(grad.stride()),
            RED_SHAPES=tuple(grad.shape),
            RED_STRIDES=tuple(grad.stride()),
            BETA=beta_f,
            num_warps=1,
        )
        return out
    target_shape = (
        (1,) * (grad.ndim - bias.ndim) + tuple(bias.shape)
        if bias.ndim <= grad.ndim
        else None
    )
    if target_shape is not None and tuple(grad.shape) == target_shape:
        out = torch.empty(tuple(bias.shape), dtype=bias.dtype, device=grad.device)
        if out.numel() == 0:
            return out
        if not grad.is_contiguous():
            return _generic_compute_bias_grad(grad, beta, bias)
        block = 1024
        even = (out.numel() % block) == 0
        grid = triton.cdiv(out.numel(), block)
        _baddbmm_bias_elem_kernel[(grid,)](
            grad,
            out,
            out.numel(),
            BLOCK=block,
            BETA=beta_f,
            EVEN=even,
            num_warps=4,
        )
        return out
    if bias.ndim > grad.ndim:
        return _generic_compute_bias_grad(grad, beta, bias)
    target_shape = (1,) * (grad.ndim - bias.ndim) + tuple(bias.shape)
    grad_strides = tuple(grad.stride())
    red_shapes = []
    red_strides = []
    for axis in range(grad.ndim):
        if grad.shape[axis] != target_shape[axis]:
            red_shapes.append(grad.shape[axis])
            red_strides.append(grad_strides[axis])
    nred = 1
    for size in red_shapes:
        nred *= size
    out = torch.empty(tuple(bias.shape), dtype=bias.dtype, device=grad.device)
    if out.numel() == 0:
        return out
    _baddbmm_bias_reduce_kernel[(out.numel(),)](
        grad,
        out,
        nred,
        TARGET_SHAPE=target_shape,
        GRAD_STRIDES=grad_strides,
        RED_SHAPES=tuple(red_shapes),
        RED_STRIDES=tuple(red_strides),
        BETA=beta_f,
        num_warps=1,
    )
    return out


def baddbmm_backward(
    grad_output,
    bias,
    A,
    B,
    beta=1.0,
    alpha=1.0,
    needs_input_grad=(True, True, True),
):
    logger.debug("GEMS_KUNLUNXIN BADDBMM_BACKWARD")
    need_bias, need_a, need_b = needs_input_grad
    n = B.shape[2]
    m = A.shape[1]
    bias_bn = 0
    bias_bk = 0
    if need_bias and bias.numel() == n and bias.dtype == grad_output.dtype:
        if grad_output.is_contiguous() and A.shape[0] > 0 and m > 0:
            if m % 64 == 0 and n % 64 == 0:
                bias_bn, bias_bk = 64, 64
            elif m % 16 == 0 and n % 8 == 0:
                bias_bn, bias_bk = 8, 16
    fused_bias = bias_bn != 0
    grad_a, grad_b, grad_c = _baddbmm_matrix_grad(
        A,
        B,
        grad_output,
        alpha,
        beta,
        bool(need_a),
        bool(need_b),
        fused_bias,
        (16, n) if fused_bias else None,
        bias.dtype if fused_bias else None,
        bias_bn or 64,
        bias_bk or 64,
    )
    grad_bias = None
    if fused_bias:
        grad_bias = grad_c[0]
        if bias.ndim != 1:
            grad_bias = grad_bias.view(bias.shape)
    elif need_bias:
        grad_bias = _baddbmm_bias_grad(grad_output, beta, bias)
    grad_a = grad_a if need_a else None
    grad_b = grad_b if need_b else None
    return grad_bias, grad_a, grad_b


class BaddbmmFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bias, A, B, beta, alpha):
        logger.debug("GEMS_KUNLUNXIN BADDBMM_FORWARD")
        ctx.save_for_backward(A, B, bias)
        ctx.alpha = alpha
        ctx.beta = beta
        return _direct_baddbmm(A, B, bias, alpha, beta)

    @staticmethod
    def backward(ctx, grad_output):
        A, B, bias = ctx.saved_tensors
        grad_bias, grad_a, grad_b = baddbmm_backward(
            grad_output,
            bias,
            A,
            B,
            beta=ctx.beta,
            alpha=ctx.alpha,
            needs_input_grad=ctx.needs_input_grad[0:3],
        )
        return grad_bias, grad_a, grad_b, None, None


_BADD_FAST_PLANS = {}


def _baddbmm_fast_plan(A, B, grad, alpha_f, beta_f, bias_bn, bias_bk, key):
    batch, m, k = A.shape
    n = B.shape[2]
    tile = 256 if min(m, k, n) >= 256 else 128
    num_warps = 8 if tile == 256 else 4
    grid = (
        batch
        * (
            triton.cdiv(m, tile) * triton.cdiv(k, tile)
            + triton.cdiv(k, tile) * triton.cdiv(n, tile)
        )
        + n // bias_bn
    )
    meta = (
        batch,
        m,
        k,
        n,
        m * k,
        k,
        1,
        k * n,
        n,
        1,
        m * n,
        n,
        1,
        bias_bn,
        bias_bk,
    )
    shape_a = (batch, m, k)
    shape_b = (batch, k, n)
    shape_c = (16, n)
    dtype = A.dtype
    device = A.device
    na = batch * m * k
    nb = batch * k * n
    nc = 16 * n
    ng = batch * m * n
    shape_grad = (batch, m, n)
    ga_t = torch.empty(shape_a, dtype=dtype, device=device)
    gb_t = torch.empty(shape_b, dtype=dtype, device=device)
    gc_t = torch.empty(shape_c, dtype=dtype, device=device)
    stage0_raw = None
    block0 = 0
    even0 = False
    if dtype == torch.bfloat16:
        gr_t = torch.empty(shape_grad, dtype=dtype, device=device)
        block0 = _baddbmm_round_block(ng)
        even0 = (ng % block0) == 0
        grid0 = triton.cdiv(ng, block0)
        kernel0 = _baddbmm_scale_round_kernel[(grid0,)](
            grad,
            gr_t,
            ng,
            BLOCK=block0,
            BETA=beta_f,
            EVEN=even0,
            num_warps=4,
        )
        stage0_raw = kernel0[grid0, 1, 1]
    else:
        gr_t = grad
    kernel = _baddbmm_grad_kernel[(grid,)](
        A,
        B,
        grad,
        gr_t,
        ga_t,
        gb_t,
        gc_t,
        meta,
        alpha_f,
        beta_f,
        True,
        True,
        True,
        tile,
        tile,
        32,
        num_warps=num_warps,
        num_stages=2,
    )
    raw = kernel[grid, 1, 1]
    plan = (
        raw,
        meta,
        alpha_f,
        beta_f,
        tile,
        shape_a,
        shape_b,
        shape_c,
        na,
        nb,
        nc,
        dtype,
        device,
        stage0_raw,
        block0,
        even0,
        ng,
        shape_grad,
    )
    if len(_BADD_FAST_PLANS) >= 256:
        _BADD_FAST_PLANS.pop(next(iter(_BADD_FAST_PLANS)))
    _BADD_FAST_PLANS[key] = plan
    return plan


def _baddbmm_matrix_grad(
    A,
    B,
    grad,
    alpha,
    beta,
    need_a,
    need_b,
    need_c,
    c_shape,
    c_dtype,
    bias_bn=64,
    bias_bk=64,
):
    batch, m, k = A.shape
    n = B.shape[2]
    if (
        need_a
        and need_b
        and need_c
        and c_dtype == A.dtype
        and A.is_contiguous()
        and B.is_contiguous()
        and grad.is_contiguous()
        and A.numel() > 0
        and B.numel() > 0
        and grad.numel() > 0
    ):
        alpha_f = float(alpha)
        beta_f = float(beta)
        key = (
            A.dtype,
            batch,
            m,
            k,
            n,
            alpha_f,
            beta_f,
            bias_bn,
            bias_bk,
        )
        plan = _BADD_FAST_PLANS.get(key)
        if plan is None:
            plan = _baddbmm_fast_plan(
                A, B, grad, alpha_f, beta_f, bias_bn, bias_bk, key
            )
        (
            raw,
            meta,
            alpha_f,
            beta_f,
            tile,
            shape_a,
            shape_b,
            shape_c,
            na,
            nb,
            nc,
            dtype,
            device,
            stage0_raw,
            block0,
            even0,
            ng,
            shape_grad,
        ) = plan
        ga = torch.empty(shape_a, dtype=dtype, device=device)
        gb = torch.empty(shape_b, dtype=dtype, device=device)
        gc = torch.empty(shape_c, dtype=dtype, device=device)
        if stage0_raw is None:
            gr = grad
        else:
            gr = torch.empty(shape_grad, dtype=dtype, device=device)
            stage0_raw(grad, gr, ng, block0, beta_f, even0)
        raw(
            A,
            B,
            grad,
            gr,
            ga,
            gb,
            gc,
            meta,
            alpha_f,
            beta_f,
            True,
            True,
            True,
            tile,
            tile,
            32,
        )
        return ga, gb, gc
    ga = None
    gb = None
    gc = None
    want_a = bool(need_a)
    want_b = bool(need_b)
    want_c = bool(need_c)

    if want_a:
        if A.numel() == 0:
            ga = torch.empty(A.shape, dtype=A.dtype, device=A.device)
            want_a = False
        elif grad.shape[2] == 0:
            ga = torch.zeros(A.shape, dtype=A.dtype, device=A.device)
            want_a = False
    if want_b:
        if B.numel() == 0:
            gb = torch.empty(B.shape, dtype=B.dtype, device=B.device)
            want_b = False
        elif grad.shape[1] == 0:
            gb = torch.zeros(B.shape, dtype=B.dtype, device=B.device)
            want_b = False

    if not (want_a or want_b or want_c):
        return ga, gb, gc

    if not (
        _unit_inner_stride(A) and _unit_inner_stride(B) and _unit_inner_stride(grad)
    ):
        A = A.detach().contiguous()
        B = B.detach().contiguous()
        grad = grad.detach().contiguous()
        batch, m, k = A.shape
        n = B.shape[2]

    tile = 32 if max(m, k, n) <= 64 else 64
    num_warps = 4
    num_stages = 2
    alpha_f = float(alpha)
    beta_f = float(beta)
    meta = (batch, m, k, n, *A.stride(), *B.stride(), *grad.stride())
    shape_a = (batch, m, k)
    shape_b = (batch, k, n)

    def _get_launch(flags_i, grid_i, meta_i, shape_c_i, c_dtype_i):
        key = (
            A.dtype,
            A.device.index,
            meta_i,
            flags_i,
            tile,
            num_warps,
            num_stages,
            alpha_f,
            beta_f,
            shape_c_i if flags_i[2] else None,
            c_dtype_i if flags_i[2] else None,
        )
        launch_i = _BADD_GRAD_LAUNCHERS.get(key)
        if launch_i is None:
            need_c_i = flags_i[2]
            ga_t = torch.empty(shape_a, dtype=A.dtype, device=A.device)
            gb_t = torch.empty(shape_b, dtype=B.dtype, device=B.device)
            gc_t = (
                torch.empty(shape_c_i, dtype=c_dtype_i, device=A.device)
                if need_c_i
                else None
            )
            if need_c_i:
                gr_t = torch.empty(grad.shape, dtype=grad.dtype, device=grad.device)
                kernel = _baddbmm_grad_kernel[(grid_i,)](
                    A,
                    B,
                    grad,
                    gr_t,
                    ga_t,
                    gb_t,
                    gc_t,
                    meta_i,
                    alpha_f,
                    beta_f,
                    flags_i[0],
                    flags_i[1],
                    flags_i[2],
                    tile,
                    tile,
                    32,
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
            else:
                kernel = _matrix_gradients_kernel[(grid_i,)](
                    A,
                    B,
                    grad,
                    ga_t,
                    gb_t,
                    gc_t,
                    meta_i,
                    alpha_f,
                    beta_f,
                    flags_i[0],
                    flags_i[1],
                    flags_i[2],
                    tile,
                    tile,
                    32,
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
            launch_i = _bind_matrix_launch(
                kernel,
                grid_i,
                meta_i,
                alpha_f,
                beta_f,
                flags_i,
                tile,
                A.dtype,
                A.device,
                (shape_a, shape_b, shape_c_i),
                c_dtype_i if need_c_i else None,
                fused_kernel=need_c_i,
            )
            if len(_BADD_GRAD_LAUNCHERS) >= 256:
                _BADD_GRAD_LAUNCHERS.pop(next(iter(_BADD_GRAD_LAUNCHERS)))
            _BADD_GRAD_LAUNCHERS[key] = launch_i
        return launch_i

    if want_a:
        grid_a = batch * triton.cdiv(m, tile) * triton.cdiv(k, tile)
        if grid_a:
            launch_a = _get_launch((True, False, False), grid_a, meta, None, None)
            ga = launch_a(A, B, grad)[0]
    if want_b:
        grid_b = batch * triton.cdiv(k, tile) * triton.cdiv(n, tile)
        if grid_b:
            launch_b = _get_launch((False, True, False), grid_b, meta, None, None)
            gb = launch_b(A, B, grad)[1]
    if want_c:
        grid_c = n // bias_bn
        if grid_c:
            meta_c = (*meta, bias_bn, bias_bk)
            launch_c = _get_launch(
                (False, False, True), grid_c, meta_c, c_shape, c_dtype
            )
            gc = launch_c(A, B, grad)[2]
        else:
            gc = torch.empty(c_shape, dtype=c_dtype, device=A.device)
    return ga, gb, gc


def baddbmm(bias, A, B, beta=1.0, alpha=1.0):
    logger.debug("GEMS_KUNLUNXIN BADDBMM")
    return BaddbmmFunction.apply(bias, A.contiguous(), B.contiguous(), beta, alpha)


def baddbmm_(self, batch1, batch2, *, beta=1.0, alpha=1.0):
    logger.debug("GEMS_KUNLUNXIN BADDBMM_")
    # In-place on the bias: write directly into self via the vendor-tuned out
    # variant, avoiding the generic addmm_+copy_ style path (the previous
    # generic baddbmm_ chained the generic baddbmm + copy_, which crashed in
    # bmm's 256-tile uni_sram compile on this backend).
    return baddbmm_out(self, batch1, batch2, beta=beta, alpha=alpha, out=self)


def baddbmm_out(bias, A, B, beta=1.0, alpha=1.0, *, out):
    output_shape = (A.shape[0], A.shape[1], B.shape[2])
    if tuple(out.shape) != output_shape:
        out.resize_(output_shape)
    return _direct_baddbmm(A, B, bias, alpha, beta, out=out)
