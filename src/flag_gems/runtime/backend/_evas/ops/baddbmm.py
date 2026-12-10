import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.mul import mul
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.tensor_wrapper import StridedBuffer

from ..utils.double_die import is_double_die_enabled
from ..utils.entry import libentry
from ..utils.readonly_data import preserve_readonly_contiguous
from .bmm import _prepare_bmm_input, _select_bmm_tiles, bmm

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(do_not_specialize=["alpha", "beta"])
def baddbmm_kernel(
    A,
    B,
    O,
    bias,
    alpha,
    beta,
    M,
    N,
    K,
    stride_ab,
    stride_am,
    stride_ak,
    stride_bb,
    stride_bk,
    stride_bn,
    stride_ob,
    stride_om,
    stride_on,
    bias_batch_stride,
    bias_M_stride,
    bias_N_stride,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    USE_BIAS: tl.constexpr = True,
    IS_FP64: tl.constexpr = False,
):
    pid_n = ext.program_id(0)
    pid_m = ext.program_id(1)
    pid_b = ext.program_id(2)

    A_batch = A + pid_b * stride_ab
    B_batch = B + pid_b * stride_bb
    O_batch = O + pid_b * stride_ob

    offs_m = (pid_m * TILE_M + tl.arange(0, TILE_M)).to(tl.int32)
    offs_n = (pid_n * TILE_N + tl.arange(0, TILE_N)).to(tl.int32)
    mask_m = offs_m < M
    mask_n = offs_n < N

    if IS_FP64:
        accumulator = tl.zeros((TILE_M, TILE_N), dtype=tl.float64)
    else:
        accumulator = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)

    for start_k in range(0, K, TILE_K):
        offs_k = (start_k + tl.arange(0, TILE_K)).to(tl.int32)
        mask_k = offs_k < K
        a = tl.load(
            A_batch + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak),
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        b = tl.load(
            B_batch + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn),
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        if IS_FP64:
            accumulator += tl.dot(a, b, allow_tf32=False)
        else:
            accumulator += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)

    mask_c = mask_m[:, None] & mask_n[None, :]
    out = accumulator * alpha
    if USE_BIAS:
        bias_batch = bias + pid_b * bias_batch_stride
        bias_ptrs = (
            bias_batch
            + offs_m[:, None] * bias_M_stride
            + offs_n[None, :] * bias_N_stride
        )
        bi = tl.load(bias_ptrs, mask=mask_c, other=0.0)
        out = out + bi.to(accumulator.dtype) * beta

    o_ptrs = O_batch + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(o_ptrs, out.to(O.dtype.element_ty), mask=mask_c)


def _baddbmm_launch(bias, A, B, beta, alpha, out):
    batch, M, K = A.shape
    _, _, N = B.shape
    if batch == 0 or M == 0 or N == 0:
        return
    A = _prepare_bmm_input(A)
    B = _prepare_bmm_input(B)
    use_bias = beta != 0
    if use_bias:
        bias_owner = preserve_readonly_contiguous(bias)
        bias_view = torch.broadcast_to(bias_owner, (batch, M, N))
        bias_arg = StridedBuffer(
            bias_owner, shape=bias_view.shape, strides=bias_view.stride()
        )
        b_sb, b_sm, b_sn = bias_view.stride()
    else:
        bias_arg = out
        b_sb = b_sm = b_sn = 0

    tile_m, tile_n, tile_k = _select_bmm_tiles(batch, M, N)
    grid = (triton.cdiv(N, tile_n), triton.cdiv(M, tile_m), batch)
    with torch_device_fn.device(A.device):
        baddbmm_kernel[grid](
            A,
            B,
            out,
            bias_arg,
            alpha,
            beta,
            M,
            N,
            K,
            A.stride(0),
            A.stride(1),
            A.stride(2),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            b_sb,
            b_sm,
            b_sn,
            TILE_M=tile_m,
            TILE_N=tile_n,
            TILE_K=tile_k,
            USE_BIAS=use_bias,
            IS_FP64=A.dtype == torch.float64,
            num_warps=1,
            num_stages=1,
        )


class BaddbmmFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bias, A, B, beta, alpha):
        logger.debug("GEMS_EVAS BADDBMM_FORWARD")

        ctx.save_for_backward(A, B, bias)
        ctx.alpha = alpha
        ctx.beta = beta

        batch, M, _ = A.shape
        _, _, N = B.shape
        if is_double_die_enabled():
            out = torch.ops.lpu.empty_with_format(
                (batch, M, N),
                dtype=A.dtype,
                device=A.device,
                split_dim=0 if batch > 1 else None,
                die_affinity=0,
            )
        else:
            out = torch.empty((batch, M, N), dtype=A.dtype, device=A.device)
        _baddbmm_launch(bias, A, B, beta, alpha, out)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        logger.debug("GEMS_EVAS BADDBMM_BACKWARD")
        A, B, bias = ctx.saved_tensors

        grad_A = None
        grad_B = None
        grad_bias = None
        if ctx.needs_input_grad[0]:
            grad_bias = compute_bias_grad(grad_output, ctx.beta, bias)
        if ctx.needs_input_grad[1]:
            grad_A = compute_A_grad(grad_output, B, ctx.alpha)
        if ctx.needs_input_grad[2]:
            grad_B = compute_B_grad(A, grad_output, ctx.alpha)

        return grad_bias, grad_A, grad_B, None, None


def compute_bias_grad(d_output, beta, bias):
    grad_bias = mul(d_output, beta)
    if grad_bias.shape != bias.shape:
        while grad_bias.dim() > bias.dim():
            grad_bias = grad_bias.sum(dim=0)
        for i in range(bias.dim()):
            if bias.shape[i] == 1 and grad_bias.shape[i] > 1:
                grad_bias = grad_bias.sum(dim=i, keepdim=True)
    return grad_bias.view(bias.shape)


def compute_A_grad(d_output, B, alpha):
    B_T = B.transpose(1, 2)
    if B.dtype == torch.float16:
        mul1 = bmm(d_output.to(torch.float32), B_T.to(torch.float32))
        return mul(mul1, alpha).to(torch.float16)
    return mul(bmm(d_output, B_T), alpha)


def compute_B_grad(A, d_output, alpha):
    A_T = A.transpose(1, 2)
    if A.dtype == torch.float16:
        mul2 = bmm(A_T.to(torch.float32), d_output.to(torch.float32))
        return mul(mul2, alpha).to(torch.float16)
    return mul(bmm(A_T, d_output), alpha)


def baddbmm_out(bias, A, B, *, beta=1.0, alpha=1.0, out):
    logger.debug("GEMS_EVAS BADDBMM_OUT")
    batch, M, _ = A.shape
    _, _, N = B.shape
    assert (
        out.shape == (batch, M, N) and out.dtype == A.dtype
    ), "Incompatible output shape or dtype for baddbmm.out"
    _baddbmm_launch(bias, A, B, beta, alpha, out)
    return out


def baddbmm(bias, A, B, beta=1.0, alpha=1.0):
    logger.debug("GEMS_EVAS BADDBMM")
    return BaddbmmFunction.apply(bias, A, B, beta, alpha)
