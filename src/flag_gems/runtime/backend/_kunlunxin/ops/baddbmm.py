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
    from triton import knobs
    from triton.runtime.driver import driver
except ImportError:
    knobs = None
    driver = None

from flag_gems.ops.baddbmm import compute_bias_grad as _fused_bias_grad
from flag_gems.ops.baddbmm import copy_tensor as _triton_copy
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

from .mul import mul

logger = logging.getLogger(__name__)


def _as_contiguous(tensor, dtype=None):
    """Contiguous copy through the Triton copy kernel.

    Native torch strided copies (``transpose().contiguous()`` and friends) can
    hang the XPU device when autograd runs the backward on a non-default
    stream, so non-contiguous operands use the shared Triton strided copy.
    The optional dtype is only used for exact widening (16-bit to fp32).
    """
    if dtype is None and tensor.is_contiguous():
        return tensor
    return _triton_copy(tensor, dtype)


def _compress_dims(inp, dims):
    """``dim_compress`` with a Triton permute-copy instead of a native copy."""
    if isinstance(dims, int):
        dims = [dims]
    dim = inp.ndim
    stride = inp.stride()
    batch_dim = [i for i in range(dim) if i not in dims]
    sorted_reduction_dim = sorted(dims, key=lambda x: stride[x], reverse=True)
    order = batch_dim + sorted_reduction_dim
    return _as_contiguous(inp.permute(order))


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
    A = _as_contiguous(A)
    B = _as_contiguous(B)
    # XPU miscomputes the masked bias load when the broadcast keeps a non-unit
    # last-dim stride (e.g. a stride-2 view of shape (N,)); the epilogue then
    # reads the wrong bias elements. A compact copy is O(N) and is a no-op for
    # the usual contiguous bias.
    if not bias.is_contiguous():
        bias = _as_contiguous(bias)
    if out is None:
        out = torch.empty((batch, M, N), dtype=A.dtype, device=A.device)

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

    if K == 0:
        # XPU leaves the accumulator of the zero-trip reduction undefined; the
        # product term is exactly zero, so the epilogue reduces to beta * bias.
        if out.numel():
            bias_view = bias.broadcast_to(out.shape)
            src = bias_view if float(beta) == 1.0 else mul(bias_view, beta)
            if not src.is_contiguous():
                src = _as_contiguous(src)
            out.copy_(src)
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


def _zero_or_empty(tensor, zero):
    # A gradient that reduces over an empty axis is exactly zero; an empty
    # buffer is only correct when the gradient itself has no elements.
    if zero and tensor.numel():
        return _fill_tensor(tensor.shape, tensor.dtype, 0.0, tensor.device)
    return torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)


# Bias-gradient reduction. The generic sum_dim's 2-D axis-0 tl.sum does not
# lower on XPU, so this mirrors the vendor sum row kernel: a persisted
# [BLOCK_M, BLOCK_N] accumulator with one inner-axis reduce after the loop
# (a 1-D cross-lane tl.sum instead costs ~12us per program). beta is applied
# per element in fp32 and rounded back to the 16-bit input dtype with explicit
# round-to-nearest-even: the native order the CPU reference produces is
# scale-then-sum, and XPU's float32->16-bit store truncates, which biases the
# reduced sum.
@triton.jit
def _bias_row_reduce(
    IN,
    OUT,
    M,
    N,
    BETA: tl.constexpr,
    RSHIFT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    x = IN + rows * N
    acc = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        if NEED_MASK:
            mask = (rows < M) & (cols < N)
            a = tl.load(x + cols, mask, other=0.0)
        else:
            a = tl.load(x + cols)
        v = a.to(tl.float32)
        if BETA != 1.0:
            v = v * BETA
            if NEED_MASK:
                # Padding lanes are loaded as 0; 0 * inf is NaN, so re-zero
                # them after scaling (the shared scalar path does the same).
                v = tl.where((rows < M) & (cols < N), v, 0.0)
        if RSHIFT > 0:
            bits = v.to(tl.int32, bitcast=True)
            half = 1 << (RSHIFT - 1)
            bits = (bits + (half - 1) + ((bits >> RSHIFT) & 1)) & ~(2 * half - 1)
            v = bits.to(tl.float32, bitcast=True)
        acc += v
    res = tl.sum(acc, axis=1)[:, None]
    if RSHIFT > 0:
        bits = res.to(tl.int32, bitcast=True)
        half = 1 << (RSHIFT - 1)
        bits = (bits + (half - 1) + ((bits >> RSHIFT) & 1)) & ~(2 * half - 1)
        res = bits.to(tl.float32, bitcast=True)
    if NEED_MASK:
        tl.store(OUT + rows, res, rows < M)
    else:
        tl.store(OUT + rows, res)


_BIAS_LAUNCHERS = {}


def _reduce_rows(rows, out, m, n, beta, rshift):
    block_n = min(triton.next_power_of_2(n), 2048)
    block_m = max(1, min(triton.next_power_of_2(m), 65536 // block_n))
    need_mask = (m % block_m != 0) or (n % block_n != 0)
    beta = float(beta)
    grid = triton.cdiv(m, block_m)
    key = (out.device, out.dtype, m, n, beta, rshift, block_m, block_n, need_mask)
    raw = _BIAS_LAUNCHERS.get(key)
    if raw is None:
        kernel = _bias_row_reduce[(grid,)](
            rows,
            out,
            m,
            n,
            beta,
            rshift,
            block_m,
            block_n,
            need_mask,
            buffer_size_limit=2048,
        )
        # Cache the compiled runner: a per-call JIT dispatch would add ~15us
        # of host time to a backward whose device time is a few microseconds.
        raw = kernel[grid, 1, 1]
        if len(_BIAS_LAUNCHERS) >= 256:
            _BIAS_LAUNCHERS.pop(next(iter(_BIAS_LAUNCHERS)))
        _BIAS_LAUNCHERS[key] = raw
        return
    raw(rows, out, m, n, beta, rshift, block_m, block_n, need_mask)


def _bias_grad(grad, beta, bias):
    """Reduce an incoming gradient back to the broadcast bias shape."""
    if grad.numel() == 0:
        # Only the empty-reduction zero fill is shared.
        return _fused_bias_grad(grad, beta, bias)

    target = list(bias.shape)
    orig_shape = list(grad.shape)
    ndim = grad.dim()
    leading = ndim - len(target)
    reduce_dims = list(range(leading))
    for i in range(leading, ndim):
        if target[i - leading] == 1 and orig_shape[i] != 1:
            reduce_dims.append(i)
    if not reduce_dims:
        return (mul(grad, beta) if beta != 1 else grad).reshape(target)

    kept_dims = [d for d in range(ndim) if d not in reduce_dims]
    r = 1
    for d in reduce_dims:
        r *= orig_shape[d]
    k = grad.numel() // r
    # Keep the unreduced dims leading and the reduced ones trailing/contiguous,
    # so every output element is one contiguous run of R values.
    rows = _compress_dims(grad, reduce_dims)
    out = torch.empty((k,), dtype=grad.dtype, device=grad.device)
    rshift = {torch.bfloat16: 16, torch.float16: 13}.get(grad.dtype, 0)
    _reduce_rows(rows, out, k, r, beta, rshift)
    kept_shape = [orig_shape[d] for d in kept_dims]
    return out.reshape(kept_shape).reshape(target)


# Fused single-launch backward for the common broadcast-bias layout.
#
# The core backward shapes are tiny (native backward 10-70 us), so a second
# kernel launch, a dim_compress copy and the per-program cross-lane tl.sum of
# the reduction kernels dominate the device time. This kernel computes grad_A
# and grad_B in the same launch as grad_bias:
#   - grad_A / grad_B reuse the shared gradient GEMM tiling (128x128x64 for the
#     large shapes, 64^3 / 32^3 for the small ones), which is 4-5x faster than
#     the default 64x64x32 tile on XPU.
#   - grad_bias accumulates the fp32 column sums with a 16-row `ones @ G` dot
#     (a plain fp32 accumulate over the reduction rows without the ~12 us
#     cross-lane tl.sum), applies beta per element in fp32 and rounds with
#     explicit round-to-nearest-even bit math (XPU 16-bit stores truncate).
#     The dot keeps MD duplicate result rows written unmasked to a padded
#     scratch buffer; a masked 2-D store of a dot result is unreliable on XPU.
@triton.jit
def _rne16(v, RSHIFT: tl.constexpr):
    bits = v.to(tl.int32, bitcast=True)
    half = 1 << (RSHIFT - 1)
    bits = (bits + (half - 1) + ((bits >> RSHIFT) & 1)) & ~(2 * half - 1)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _cast_rne_kernel(X, Y, N, RSHIFT: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(X + offsets, offsets < N, other=0.0).to(tl.float32)
    v = _rne16(v, RSHIFT)
    tl.store(Y + offsets, v, offsets < N)


def _cast_down(x, dtype):
    """fp32 -> fp16/bf16 cast with explicit RNE, avoiding a native cast op.

    The generic backward can run on a non-default stream (autograd follows the
    forward stream), and native torch_xmlir TensorIterator copies/casts have
    been observed to hang the P800 context there. This keeps the cast on the
    Triton path with the same round-to-nearest-even semantics.
    """
    if x.dtype is dtype:
        return x
    rshift = {torch.bfloat16: 16, torch.float16: 13}.get(dtype)
    if x.dtype is not torch.float32 or rshift is None:
        return x.to(dtype)
    out = torch.empty(x.shape, dtype=dtype, device=x.device)
    if x.numel():
        with torch_device_fn.device(x.device):
            _cast_rne_kernel[(triton.cdiv(x.numel(), 1024),)](
                x, out, x.numel(), RSHIFT=rshift, BLOCK=1024
            )
    return out


@triton.jit
def _fill_value_kernel(OUT, N, VALUE: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    val = tl.zeros((BLOCK,), tl.float32) + VALUE
    tl.store(OUT + offsets, val, offsets < N)


def _fill_tensor(shape, dtype, value, device):
    """Create an exact-constant tensor through Triton.

    Native torch_xmlir fill kernels (torch.zeros/ones) can hang the P800
    context when autograd runs the backward on a non-default stream; keep the
    backward path purely on Triton kernels.
    """
    out = torch.empty(shape, dtype=dtype, device=device)
    n = out.numel()
    if n:
        with torch_device_fn.device(device):
            _fill_value_kernel[(triton.cdiv(n, 1024),)](
                out, n, VALUE=float(value), BLOCK=1024
            )
    return out


@triton.jit
def _bwd_grad_product(
    X,
    Y,
    O,
    M: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    SX0: tl.constexpr,
    SX1: tl.constexpr,
    SY0: tl.constexpr,
    SY1: tl.constexpr,
    SO0: tl.constexpr,
    PM,
    PN,
    ALPHA,
    TM: tl.constexpr,
    TN: tl.constexpr,
    TK: tl.constexpr,
):
    rows = PM * TM + tl.arange(0, TM)
    cols = PN * TN + tl.arange(0, TN)
    inner = tl.arange(0, TK)
    acc = tl.zeros((TM, TN), tl.float32)
    for start in range(0, R, TK):
        kk = start + inner
        x = tl.load(
            X + rows[:, None] * SX0 + kk[None, :] * SX1,
            (rows[:, None] < M) & (kk[None, :] < R),
            other=0.0,
        )
        y = tl.load(
            Y + kk[:, None] * SY0 + cols[None, :] * SY1,
            (kk[:, None] < R) & (cols[None, :] < N),
            other=0.0,
        )
        acc += tl.dot(x, y, allow_tf32=False)
    value = acc.to(O.dtype.element_ty).to(tl.float32) * ALPHA
    tl.store(
        O + rows[:, None] * SO0 + cols[None, :],
        value,
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit
def _baddbmm_bwd_kernel(
    A,
    B,
    G,
    ONES,
    GA,
    GB,
    GCB,
    ALPHA,
    BETA,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BS: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
    TK: tl.constexpr,
    BC: tl.constexpr,
    BR: tl.constexpr,
    MD: tl.constexpr,
    PADN: tl.constexpr,
    RSHIFT: tl.constexpr,
    SCALE: tl.constexpr,
    NEED_COL_MASK: tl.constexpr,
    DTYPE: tl.constexpr,
    NEED_ROW_MASK: tl.constexpr,
):
    PA: tl.constexpr = ((M + TM - 1) // TM) * ((K + TN - 1) // TN)
    PB: tl.constexpr = ((K + TM - 1) // TM) * ((N + TN - 1) // TN)
    NUM_A: tl.constexpr = BS * PA
    NUM_B: tl.constexpr = BS * PB
    task = tl.program_id(0)
    if task < NUM_A:
        batch = task // PA
        tile = task % PA
        pm = tile // ((K + TN - 1) // TN)
        pn = tile % ((K + TN - 1) // TN)
        _bwd_grad_product(
            G + batch * M * N,
            B + batch * K * N,
            GA + batch * M * K,
            M,
            K,
            N,
            N,
            1,
            1,
            N,
            K,
            pm,
            pn,
            ALPHA,
            TM,
            TN,
            TK,
        )
    elif task < NUM_A + NUM_B:
        local = task - NUM_A
        batch = local // PB
        tile = local % PB
        pm = tile // ((N + TN - 1) // TN)
        pn = tile % ((N + TN - 1) // TN)
        _bwd_grad_product(
            A + batch * M * K,
            G + batch * M * N,
            GB + batch * K * N,
            K,
            N,
            M,
            1,
            K,
            N,
            1,
            N,
            pm,
            pn,
            ALPHA,
            TM,
            TN,
            TK,
        )
    else:
        pid_b = task - NUM_A - NUM_B
        cols = pid_b * BC + tl.arange(0, BC)
        acc = tl.zeros((MD, BC), tl.float32)
        orow = tl.arange(0, MD)[:, None]
        ocol = tl.arange(0, BR)[None, :]
        ones = tl.load(ONES + orow * BR + ocol)
        R: tl.constexpr = BS * M
        for off in range(0, R, BR):
            rows = off + tl.arange(0, BR)
            ptr = G + rows[:, None] * N + cols[None, :]
            if NEED_ROW_MASK:
                rm = rows[:, None] < R
                if NEED_COL_MASK:
                    a = tl.load(ptr, mask=rm & (cols[None, :] < N), other=0.0)
                else:
                    a = tl.load(ptr, mask=rm, other=0.0)
            elif NEED_COL_MASK:
                cm = cols[None, :] < N
                a = tl.load(ptr, mask=cm, other=0.0)
            else:
                a = tl.load(ptr)
            if SCALE:
                v = a.to(tl.float32) * BETA
                # Padding columns are loaded as zero and only feed the padded
                # columns of the scratch result, which gc_full[:n] drops. A
                # tl.where re-zero here lowers to sdnn.ew rect_select, which is
                # unsupported on arch3 and aborts the whole kernel compile.
                if RSHIFT > 0:
                    v = _rne16(v, RSHIFT)
                x = v.to(DTYPE)
            else:
                x = a
            acc += tl.dot(ones, x, allow_tf32=False)
        if RSHIFT > 0:
            acc = _rne16(acc, RSHIFT)
        r_idx = tl.arange(0, MD)[:, None]
        tl.store(GCB + r_idx * PADN + cols[None, :], acc)


_FUSED_ONES = {}
_FUSED_LAUNCHERS = {}


def _fast_plan(A, B, bias, alpha, beta):
    """Static fast-path plan, or None when the generic path must be used."""
    if A.dim() != 3 or B.dim() != 3 or bias.dim() != 1:
        return None
    if not (A.is_contiguous() and B.is_contiguous()):
        return None
    dtype = A.dtype
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    if B.dtype is not dtype or bias.dtype is not dtype:
        return None
    if A.device != B.device or A.device != bias.device:
        return None
    batch, m, k = A.shape
    if B.shape[0] != batch or B.shape[1] != k:
        return None
    n = B.shape[2]
    if bias.shape[0] != n:
        return None
    if 0 in (batch, m, k, n):
        return None
    r = batch * m
    lowbit = r & -r
    br = lowbit if lowbit < 256 else 256
    if br < 32:
        # dot reductions on this backend need a >=32 reduction width for
        # 16-bit inputs; mask the tail iteration for smaller batch*m instead
        # of rejecting the layout.
        br = 32
    need_row_mask = (r % br) != 0
    bc = min(triton.next_power_of_2(n), 64)
    if bc < 16:
        return None
    mx = max(m, k, n)
    if mx <= 32:
        tm = tn = tk = 32
    elif mx <= 64:
        tm = tn = tk = 64
    else:
        tm = tn = 128
        tk = 64
    md = 16
    nb = (n + bc - 1) // bc
    padn = nb * bc
    need_col_mask = (n % bc) != 0
    rshift = {torch.bfloat16: 16, torch.float16: 13}.get(dtype, 0)
    tldt = {
        torch.float16: tl.float16,
        torch.bfloat16: tl.bfloat16,
        torch.float32: tl.float32,
    }[dtype]
    ptr_a = A.data_ptr()
    ptr_b = B.data_ptr()
    if (ptr_a | ptr_b) & 15:
        return None
    pa = ((m + tm - 1) // tm) * ((k + tn - 1) // tn)
    pb = ((k + tm - 1) // tm) * ((n + tn - 1) // tn)
    grid = batch * (pa + pb) + nb
    return (
        batch,
        m,
        k,
        n,
        tm,
        tn,
        tk,
        bc,
        br,
        md,
        padn,
        rshift,
        tldt,
        need_col_mask,
        float(alpha),
        float(beta),
        float(beta) != 1.0,
        A.shape,
        B.shape,
        md * padn,
        ptr_a,
        ptr_b,
        dtype,
        A.device,
        grid,
        need_row_mask,
    )


def _fast_backward(ctx, fast, A, B, grad_output):
    (
        batch,
        m,
        k,
        n,
        tm,
        tn,
        tk,
        bc,
        br,
        md,
        padn,
        rshift,
        tldt,
        need_col_mask,
        alpha,
        beta,
        scale,
        a_shape,
        b_shape,
        gc_len,
        _ptr_a,
        _ptr_b,
        dtype,
        device,
        grid,
        need_row_mask,
    ) = fast
    ga = torch.empty(a_shape, dtype=dtype, device=device)
    gb = torch.empty(b_shape, dtype=dtype, device=device)
    gc_full = torch.empty((gc_len,), dtype=dtype, device=device)
    raw = ctx._fast_raw
    if raw is None:
        needs = ctx.needs_input_grad
        if not (needs[0] and needs[1] and needs[2]):
            ctx._fast = None
            return None
        ones_key = (device, dtype, br, md)
        ones = _FUSED_ONES.get(ones_key)
        if ones is None:
            ones = _fill_tensor((md, br), dtype, 1.0, device)
            _FUSED_ONES[ones_key] = ones
        args = (
            A,
            B,
            grad_output,
            ones,
            ga,
            gb,
            gc_full,
            alpha,
            beta,
            m,
            k,
            n,
            batch,
            tm,
            tn,
            tk,
            bc,
            br,
            md,
            padn,
            rshift,
            scale,
            need_col_mask,
            tldt,
            need_row_mask,
        )
        key = (
            device,
            dtype,
            m,
            k,
            n,
            batch,
            tm,
            tn,
            tk,
            bc,
            br,
            md,
            padn,
            rshift,
            scale,
            need_col_mask,
            need_row_mask,
        )
        try:
            entry = _FUSED_LAUNCHERS.get(key)
            if entry is None:
                kernel = _baddbmm_bwd_kernel[(grid,)](*args, num_warps=4, num_stages=2)
                raw = kernel[grid, 1, 1]
                entry = (raw, kernel.run, kernel.function, kernel.packed_metadata)
                if len(_FUSED_LAUNCHERS) >= 256:
                    _FUSED_LAUNCHERS.pop(next(iter(_FUSED_LAUNCHERS)))
                _FUSED_LAUNCHERS[key] = entry
            else:
                raw = entry[0]
                raw(*args)
        except Exception:
            # Unexpected tile/shape: let the generic path handle it.
            ctx._fast = None
            return None
        ctx._fast_raw = raw
        ctx._fast_run = entry[1]
        ctx._fast_function = entry[2]
        ctx._fast_packed = entry[3]
        ctx._fast_ones = ones
        ctx._fast_grid = grid
        ctx._fast_devidx = device.index or 0
        ctx._fast_tail = (
            alpha,
            beta,
            m,
            k,
            n,
            batch,
            tm,
            tn,
            tk,
            bc,
            br,
            md,
            padn,
            rshift,
            scale,
            need_col_mask,
            tldt,
            need_row_mask,
        )
        return (gc_full[:n], ga, gb, None, None)
    # Direct kernel launch skips the Triton binder's per-call
    # get_current_device()/launch_metadata work; the stream is still queried
    # each call, and the normal runner is used when a profiling hook is live.
    hook_in = knobs.runtime.launch_enter_hook if knobs is not None else True
    hook_out = knobs.runtime.launch_exit_hook if knobs is not None else None
    hook_active = (hook_in is not None and getattr(hook_in, "calls", True)) or (
        hook_out is not None and getattr(hook_out, "calls", True)
    )
    if driver is None or hook_active:
        raw(A, B, grad_output, ctx._fast_ones, ga, gb, gc_full, *ctx._fast_tail)
    else:
        stream = driver.active.get_current_stream(ctx._fast_devidx)
        ctx._fast_run(
            ctx._fast_grid,
            1,
            1,
            stream,
            ctx._fast_function,
            ctx._fast_packed,
            None,
            None,
            None,
            A,
            B,
            grad_output,
            ctx._fast_ones,
            ga,
            gb,
            gc_full,
            *ctx._fast_tail,
        )
    return (gc_full[:n], ga, gb, None, None)


def _chunked_bmm(lhs, rhs, scale):
    batch, M, N = lhs.shape[0], lhs.shape[1], rhs.shape[2]
    bias = _fill_tensor((batch, M, N), lhs.dtype, 0.0, lhs.device)
    return _direct_baddbmm(lhs, rhs, bias, scale, 0.0)


def _matrix_gradients_fallback(A, B, grad_output, alpha, need_a, need_b):
    grad_A = None
    grad_B = None
    if need_a:
        out_dtype = B.dtype
        B_T = B.transpose(1, 2)
        d_out = grad_output
        if out_dtype in (torch.float16, torch.bfloat16):
            B_T = _as_contiguous(B_T, torch.float32)
            d_out = _as_contiguous(d_out, torch.float32)
        else:
            B_T = _as_contiguous(B_T)
            d_out = _as_contiguous(d_out)
        grad_A = _cast_down(_chunked_bmm(d_out, B_T, alpha), out_dtype)
    if need_b:
        out_dtype = A.dtype
        A_T = A.transpose(1, 2)
        d_out = grad_output
        if out_dtype in (torch.float16, torch.bfloat16):
            A_T = _as_contiguous(A_T, torch.float32)
            d_out = _as_contiguous(d_out, torch.float32)
        else:
            A_T = _as_contiguous(A_T)
            d_out = _as_contiguous(d_out)
        grad_B = _cast_down(_chunked_bmm(A_T, d_out, alpha), out_dtype)
    return grad_A, grad_B


class BaddbmmFunction(torch.autograd.Function):
    """Vendor fused forward with a fused single-launch XPU backward.

    The forward stays on the vendor-tuned GEMM + epilogue kernel. The backward
    uses the fused `_baddbmm_bwd_kernel` fast path for the common contiguous
    broadcast-bias layout (grad_A, grad_B and grad_bias in one launch) and
    falls back to the vendor baddbmm kernel + row bias reduction for strided,
    hooked, zero-size and other bias-layout inputs.
    """

    @staticmethod
    def forward(ctx, bias, A, B, beta, alpha):
        logger.debug("GEMS_KUNLUNXIN BADDBMM_FORWARD")
        BaddbmmFunction._save_context(ctx, bias, A, B, beta, alpha)
        return _direct_baddbmm(A, B, bias, alpha, beta)

    @staticmethod
    def _save_context(ctx, bias, A, B, beta, alpha):
        ctx.save_for_backward(A, B, bias)
        ctx.alpha = alpha
        ctx.beta = beta
        ctx._fast = _fast_plan(A, B, bias, alpha, beta)
        ctx._fast_raw = None

    @staticmethod
    def backward(ctx, grad_output):
        logger.debug("GEMS_KUNLUNXIN BADDBMM_BACKWARD")
        A, B, bias = ctx.saved_tensors
        fast = ctx._fast
        if fast is not None:
            ptr_a = fast[20]
            ptr_b = fast[21]
            if (
                grad_output.is_contiguous()
                and A.is_contiguous()
                and B.is_contiguous()
                and grad_output.dtype is fast[22]
                and grad_output.device == fast[23]
                and A.data_ptr() == ptr_a
                and B.data_ptr() == ptr_b
                and not ((grad_output.data_ptr() | ptr_a | ptr_b) & 15)
            ):
                res = _fast_backward(ctx, fast, A, B, grad_output)
                if res is not None:
                    return res
        return BaddbmmFunction._backward_impl(ctx, grad_output, A, B, bias)

    @staticmethod
    def _backward_impl(ctx, grad_output, A, B, bias):
        # XPU dot-operand loads require unit-stride operands. Autograd may
        # hand back an incoming gradient that is a strided view, and
        # saved_tensors_hooks may restore the saved matrices as views with the
        # layout they had at forward time.
        if not grad_output.is_contiguous():
            grad_output = _as_contiguous(grad_output)
        if not A.is_contiguous():
            A = _as_contiguous(A)
        if not B.is_contiguous():
            B = _as_contiguous(B)
        batch, m, k = A.shape
        n = B.shape[2]
        if 0 in (batch, m, k, n):
            # The fused kernel does not compile for zero-size shapes on XPU;
            # the gradients follow the reduction identities instead.
            grad_A = _zero_or_empty(A, n == 0) if ctx.needs_input_grad[1] else None
            grad_B = _zero_or_empty(B, m == 0) if ctx.needs_input_grad[2] else None
            grad_bias = (
                _bias_grad(grad_output, ctx.beta, bias)
                if ctx.needs_input_grad[0]
                else None
            )
            return (grad_bias, grad_A, grad_B, None, None)
        grad_A, grad_B = _matrix_gradients_fallback(
            A,
            B,
            grad_output,
            ctx.alpha,
            ctx.needs_input_grad[1],
            ctx.needs_input_grad[2],
        )
        grad_bias = (
            _bias_grad(grad_output, ctx.beta, bias) if ctx.needs_input_grad[0] else None
        )
        return (grad_bias, grad_A, grad_B, None, None)


# The registered backward is the autograd rule, with its saved forward context.
baddbmm_backward = BaddbmmFunction.backward


def baddbmm(bias, A, B, beta=1.0, alpha=1.0):
    logger.debug("GEMS_KUNLUNXIN BADDBMM")
    # Pass the caller's tensors to the Function so autograd keeps the edge to
    # the original (possibly strided) inputs; the forward and generic backward
    # make contiguous Triton copies internally where the kernels need them.
    return BaddbmmFunction.apply(bias, A, B, beta, alpha)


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
