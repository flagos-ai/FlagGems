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

from flag_gems.ops.baddbmm import compute_bias_grad as _fused_bias_grad
from flag_gems.ops.baddbmm import matrix_gradients, matrix_plan
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils import triton_lang_extension as ext

from .mul import mul

logger = logging.getLogger(__name__)


# Fused batch-GEMM + bias/alpha/beta epilogue.
#
# XPU (kunlunxin) closure 2026-08-17: the previous forward path delegated to the
# bmm() kernel + a separate epilogue kernel (2 launches + 1 intermediate
# tensor). That path (a) rounds the GEMM result to the input dtype BEFORE
# applying alpha/beta/bias, which is numerically wrong for bf16 (double
# rounding, amplified up to ~0.5 relative error when alpha == 100), and (b)
# inherited the bmm kernel's 256x256x256-tile uni_sram compile failures for
# several test shapes. We now use a single fused kernel styled after the
# addmm/mm XPU closure kernels (always-masked loads other=0.0, GROUP_M L2
# swizzle, dtype-dependent reduction tile, no @autotune): bounded heuristics
# avoid the per-shape re-tuning that previously measured ~137ms on 4096^3.
def heur_tile_m(args):
    M = args["M"]
    if M <= 512:
        return 128
    return 256


def heur_tile_n(args):
    N = args["N"]
    if N <= 512:
        return 128
    return 256


def heur_tile_k(args):
    # addmm closure probe: on this backend fp16 prefers BK=256 while
    # bf16/fp32 prefer BK=128 (fp32 BK=256 collapses on 4096^3).
    if args.get("TILE_K_CHOICE", 128) == 256:
        return 256
    return 128


def heur_num_warps(args):
    if args["M"] <= 512 and args["N"] <= 512:
        return 4
    return 8


@libentry()
@triton.heuristics(
    {
        "TILE_M": heur_tile_m,
        "TILE_N": heur_tile_n,
        "TILE_K": heur_tile_k,
        "num_warps": heur_num_warps,
    }
)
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
    TILE_K_CHOICE,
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
    a_ptrs = A + offs_am[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_k[:, None] * N + offs_bn[None, :]

    accumulator = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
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

    offs_cm = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_cn = pid_n * TILE_N + tl.arange(0, TILE_N)
    c_ptrs = O + offs_cm[:, None] * N + offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    bias_ptrs = (
        bias + offs_cm[:, None] * bias_M_stride + offs_cn[None, :] * bias_N_stride
    )
    bias_value = tl.load(bias_ptrs, mask=c_mask, other=0.0)

    out = accumulator * alpha + bias_value * beta
    # tl.store converts to the output pointer dtype; the .out variant may use
    # an fp32 output with fp16/bf16 inputs and an input-dtype bias.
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


def _direct_baddbmm(A, B, bias, alpha, beta, out=None):
    batch, M, K = A.shape
    _, _, N = B.shape
    A = A.contiguous()
    B = B.contiguous()
    # XPU miscomputes the masked bias load when the broadcast keeps a non-unit
    # last-dim stride (e.g. a stride-2 view of shape (N,)); the epilogue then
    # reads the wrong bias elements. A compact copy is O(N) and is a no-op for
    # the usual contiguous bias.
    if not bias.is_contiguous():
        bias = bias.contiguous()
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
            out.copy_(bias_view if float(beta) == 1.0 else mul(bias_view, beta))
        return out

    bias = bias.broadcast_to((batch, M, N))
    tile_k_choice = 256 if A.dtype == torch.float16 else 128
    grid_fn = lambda meta: (
        triton.cdiv(M, meta["TILE_M"]) * triton.cdiv(N, meta["TILE_N"]),
        batch,
    )
    with torch_device_fn.device(A.device):
        baddbmm_kernel[grid_fn](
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
            GROUP_M=8,
            TILE_K_CHOICE=tile_k_choice,
            num_stages=3,
        )
    return out


def _zero_or_empty(tensor, zero):
    # A gradient that reduces over an empty axis is exactly zero; an empty
    # buffer is only correct when the gradient itself has no elements.
    if zero and tensor.numel():
        return torch.zeros(tensor.shape, dtype=tensor.dtype, device=tensor.device)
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
    rows = dim_compress(grad, reduce_dims)
    out = torch.empty((k,), dtype=grad.dtype, device=grad.device)
    rshift = {torch.bfloat16: 16, torch.float16: 13}.get(grad.dtype, 0)
    _reduce_rows(rows, out, k, r, beta, rshift)
    kept_shape = [orig_shape[d] for d in kept_dims]
    return out.reshape(kept_shape).reshape(target)


class BaddbmmFunction(torch.autograd.Function):
    """Vendor fused forward with the shared fused backward.

    The forward stays on the vendor-tuned GEMM + epilogue kernel. The backward
    reuses the generic single-launch gradient kernel: it reads the saved
    dtype tensors directly and accumulates in fp32, avoiding the fp32 copies,
    zero-bias allocation and extra GEMMs of the previous
    transpose + chunked-bmm path on XPU.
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
        # XPU miscompiles the shared kernel's in-kernel bias reduction (a 2-D
        # axis-0 tl.sum) for bfloat16, so the matrix kernel only produces the
        # two GEMM gradients and the bias is reduced separately in _bias_grad.
        ctx.matrix_plan = matrix_plan(
            A, B, ctx.needs_input_grad[1:3], alpha, beta, bias, False
        )

    @staticmethod
    def backward(ctx, grad_output):
        logger.debug("GEMS_KUNLUNXIN BADDBMM_BACKWARD")
        if torch.is_grad_enabled():
            return BaddbmmFunction._backward_once(ctx, grad_output)
        return BaddbmmFunction._backward_impl(ctx, grad_output)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def _backward_once(ctx, grad_output):
        return BaddbmmFunction._backward_impl(ctx, grad_output)

    @staticmethod
    def _backward_impl(ctx, grad_output):
        A, B, bias = ctx.saved_tensors
        # XPU dot-operand loads require unit-stride operands. Autograd may
        # hand back an incoming gradient that is a strided view, and
        # saved_tensors_hooks may restore the saved matrices as views with the
        # layout they had at forward time.
        if not grad_output.is_contiguous():
            grad_output = grad_output.contiguous()
        if not A.is_contiguous():
            A = A.contiguous()
        if not B.is_contiguous():
            B = B.contiguous()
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
        grad_A, grad_B, _ = matrix_gradients(ctx.matrix_plan, A, B, grad_output)
        grad_bias = (
            _bias_grad(grad_output, ctx.beta, bias) if ctx.needs_input_grad[0] else None
        )
        return (grad_bias, grad_A, grad_B, None, None)


def baddbmm(bias, A, B, beta=1.0, alpha=1.0):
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
