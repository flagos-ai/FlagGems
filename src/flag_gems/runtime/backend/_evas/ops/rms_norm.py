import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.normalization_helpers import (
    dense_norm_operand,
    resolve_norm_operand,
)

from ..utils.entry import libentry
from ..utils.readonly_data import prepare_shared_readonly, preserve_readonly_contiguous

logger = logging.getLogger(__name__)


@triton.jit
def prev_multiple_of(a, b):
    return tl.cdiv(a, b) * b - b


@triton.jit
def _rms_norm_kernel_body(
    pid,
    out_ptr,  # pointer to the output
    INV_RMS,  # pointer to inverse rms
    in_ptr,  # pointer to the input
    w_ptr,  # pointer to the weights
    y_stride_r,
    y_stride_c,
    x_stride_r,  # how much to increase the pointer when moving by 1 row
    x_stride_c,  # how much to increase the pointer when moving by 1 col
    N,  # number of columns in X
    eps,  # epsilon to avoid division by zero
    BLOCK_SIZE: tl.constexpr,
):
    if tl.constexpr(in_ptr.dtype.element_ty == tl.float16) or tl.constexpr(
        in_ptr.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = in_ptr.dtype.element_ty

    out_ptr += pid * y_stride_r
    in_ptr += pid * x_stride_r

    mask = tl.arange(0, BLOCK_SIZE) < N
    cols = tl.arange(0, BLOCK_SIZE)
    x = tl.load(in_ptr + cols * x_stride_c, mask, other=0.0).to(cdtype)

    var = tl.sum(x * x, axis=0) / N
    rrms = 1 / tl.sqrt(var + eps)

    y = x * rrms
    if w_ptr is not None:
        w = tl.load(w_ptr + tl.arange(0, BLOCK_SIZE), mask=mask, other=0.0)
        y = y * w
    y = y.to(cdtype)
    tl.store(out_ptr + cols * y_stride_c, y, mask=mask)
    tl.store(INV_RMS + pid, rrms)


@libentry()
@triton.jit(do_not_specialize=["eps"])
def rms_norm_kernel(
    out_ptr,  # pointer to the output
    INV_RMS,  # pointer to inverse rms
    in_ptr,  # pointer to the input
    w_ptr,  # pointer to the weights
    y_stride_r,
    y_stride_c,
    x_stride_r,  # how much to increase the pointer when moving by 1 row
    x_stride_c,  # how much to increase the pointer when moving by 1 col
    N,  # number of columns in X
    eps,  # epsilon to avoid division by zero
    BLOCK_SIZE: tl.constexpr,
):
    _rms_norm_kernel_body(
        tl.program_id(0),
        out_ptr,
        INV_RMS,
        in_ptr,
        w_ptr,
        y_stride_r,
        y_stride_c,
        x_stride_r,
        x_stride_c,
        N,
        eps,
        BLOCK_SIZE,
    )


@triton.jit
def _rms_norm_loop_kernel_body(
    pid,
    out_ptr,
    INV_RMS,
    in_ptr,
    w_ptr,
    N,
    eps,
    TILE_N: tl.constexpr,
):
    pid = pid.to(tl.int32)
    if tl.constexpr(in_ptr.dtype.element_ty == tl.float16) or tl.constexpr(
        in_ptr.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = in_ptr.dtype.element_ty

    # Pass 1: compute sum(x^2) in chunks
    acc = tl.zeros((TILE_N,), dtype=tl.float32)
    num_steps = tl.cdiv(N, TILE_N)

    for step in range(0, num_steps - 1):
        start_n = step * TILE_N
        n_offsets = start_n + tl.arange(0, TILE_N)
        x = tl.load(in_ptr + pid * N + n_offsets).to(tl.float32)
        acc += x * x

    # last step with mask
    start_n = (num_steps - 1) * TILE_N
    n_offsets = start_n + tl.arange(0, TILE_N)
    mask = n_offsets < N
    x = tl.load(in_ptr + pid * N + n_offsets, mask=mask, other=0.0).to(tl.float32)
    acc += x * x

    var = tl.sum(acc) / N
    rrms = 1 / tl.sqrt(var + eps)
    tl.store(INV_RMS + pid, rrms)

    # Pass 2: normalize in reverse order (better L2 cache reuse)
    prev_multiple = prev_multiple_of(N, TILE_N)

    # first reverse step with mask
    for start_n in range(0, TILE_N, TILE_N):
        n_offsets = (prev_multiple - start_n) + tl.arange(0, TILE_N)
        mask = n_offsets < N
        x = tl.load(
            in_ptr + pid * N + n_offsets,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(cdtype)
        y = x * rrms
        if w_ptr is not None:
            w = tl.load(w_ptr + n_offsets, mask=mask, other=0.0)
            y = y * w
        y = y.to(cdtype)
        tl.store(out_ptr + pid * N + n_offsets, y, mask=mask)

    for start_n in range(TILE_N, N, TILE_N):
        n_offsets = (prev_multiple - start_n) + tl.arange(0, TILE_N)
        x = tl.load(
            in_ptr + pid * N + n_offsets,
            eviction_policy="evict_first",
        ).to(cdtype)
        y = x * rrms
        if w_ptr is not None:
            w = tl.load(w_ptr + n_offsets)
            y = y * w
        y = y.to(cdtype)
        tl.store(out_ptr + pid * N + n_offsets, y)


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("rms_norm_loop"),
    key=["N"],
)
@triton.jit(do_not_specialize=["eps"])
def rms_norm_loop_kernel(
    out_ptr,
    INV_RMS,
    in_ptr,
    w_ptr,
    N,
    eps,
    TILE_N: tl.constexpr,
):
    _rms_norm_loop_kernel_body(
        tl.program_id(0), out_ptr, INV_RMS, in_ptr, w_ptr, N, eps, TILE_N
    )


@triton.jit
def _rms_norm_grad_dx_kernel_body(
    pid,
    X,  # pointer to the input
    DY,
    INV_RMS,  # pointer to inverse rms
    DX,  # pointer to the output
    W,  # pointer to the weights
    dx_stride_r,
    dx_stride_c,
    x_stride_r,  # how much to increase the pointer when moving by 1 row
    x_stride_c,  # how much to increase the pointer when moving by 1 col
    N,  # number of columns in X
    eps,  # epsilon to avoid division by zero
    BLOCK_SIZE: tl.constexpr,
):
    pid = pid.to(tl.int32)
    DX += pid * dx_stride_r
    X += pid * x_stride_r
    DY += pid * x_stride_r
    INV_RMS += pid

    mask = tl.arange(0, BLOCK_SIZE) < N
    cols = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + cols * x_stride_c, mask, other=0.0).to(tl.float32)
    inv_rms = tl.load(INV_RMS).to(tl.float32)
    dy = tl.load(DY + cols * x_stride_c, mask, other=0.0).to(tl.float32)
    if W is not None:
        w = tl.load(W + tl.arange(0, BLOCK_SIZE), mask=mask, other=0.0)
        dy = dy * w

    normalized_buf = x * inv_rms
    row_sum_stats = tl.sum(normalized_buf * dy, axis=0)

    norm_val = normalized_buf / N
    dx = (dy - norm_val * row_sum_stats) * inv_rms

    tl.store(DX + cols * dx_stride_c, dx, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["eps"])
def rms_norm_grad_dx_kernel(
    X,  # pointer to the input
    DY,
    INV_RMS,  # pointer to inverse rms
    DX,  # pointer to the output
    W,  # pointer to the weights
    dx_stride_r,
    dx_stride_c,
    x_stride_r,  # how much to increase the pointer when moving by 1 row
    x_stride_c,  # how much to increase the pointer when moving by 1 col
    N,  # number of columns in X
    eps,  # epsilon to avoid division by zero
    BLOCK_SIZE: tl.constexpr,
):
    _rms_norm_grad_dx_kernel_body(
        tl.program_id(0),
        X,
        DY,
        INV_RMS,
        DX,
        W,
        dx_stride_r,
        dx_stride_c,
        x_stride_r,
        x_stride_c,
        N,
        eps,
        BLOCK_SIZE,
    )


@triton.jit
def _rms_norm_grad_dx_loop_kernel_body(
    pid,
    X,  # pointer to the input
    DY,
    INV_RMS,  # pointer to inverse rms
    DX,  # pointer to the output
    W,  # pointer to the weights
    N,  # number of columns in X
    TILE_N: tl.constexpr,
):
    # Chunked counterpart of _rms_norm_grad_dx_kernel_body for rows too wide for
    # one block. The program still owns the entire row: row_sum_stats is reduced
    # in its own registers, so nothing is merged across programs.
    pid = pid.to(tl.int32)
    inv_rms = tl.load(INV_RMS + pid).to(tl.float32)

    # Pass 1: accumulate row_sum_stats in chunks
    acc = tl.zeros((TILE_N,), dtype=tl.float32)
    num_steps = tl.cdiv(N, TILE_N)

    for step in range(0, num_steps - 1):
        n_offsets = step * TILE_N + tl.arange(0, TILE_N)
        x = tl.load(X + pid * N + n_offsets).to(tl.float32)
        dy = tl.load(DY + pid * N + n_offsets).to(tl.float32)
        if W is not None:
            w = tl.load(W + n_offsets)
            dy = dy * w
        acc += (x * inv_rms) * dy

    # last step with mask
    n_offsets = (num_steps - 1) * TILE_N + tl.arange(0, TILE_N)
    mask = n_offsets < N
    x = tl.load(X + pid * N + n_offsets, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(DY + pid * N + n_offsets, mask=mask, other=0.0).to(tl.float32)
    if W is not None:
        w = tl.load(W + n_offsets, mask=mask, other=0.0)
        dy = dy * w
    acc += (x * inv_rms) * dy

    row_sum_stats = tl.sum(acc)

    # Pass 2: normalize in reverse order (better L2 cache reuse)
    prev_multiple = prev_multiple_of(N, TILE_N)

    # first reverse step with mask
    for start_n in range(0, TILE_N, TILE_N):
        n_offsets = (prev_multiple - start_n) + tl.arange(0, TILE_N)
        mask = n_offsets < N
        x = tl.load(
            X + pid * N + n_offsets,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        dy = tl.load(
            DY + pid * N + n_offsets,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        if W is not None:
            w = tl.load(W + n_offsets, mask=mask, other=0.0)
            dy = dy * w
        normalized_buf = x * inv_rms
        norm_val = normalized_buf / N
        dx = (dy - norm_val * row_sum_stats) * inv_rms
        tl.store(DX + pid * N + n_offsets, dx, mask=mask)

    for start_n in range(TILE_N, N, TILE_N):
        n_offsets = (prev_multiple - start_n) + tl.arange(0, TILE_N)
        x = tl.load(
            X + pid * N + n_offsets,
            eviction_policy="evict_first",
        ).to(tl.float32)
        dy = tl.load(
            DY + pid * N + n_offsets,
            eviction_policy="evict_first",
        ).to(tl.float32)
        if W is not None:
            w = tl.load(W + n_offsets)
            dy = dy * w
        normalized_buf = x * inv_rms
        norm_val = normalized_buf / N
        dx = (dy - norm_val * row_sum_stats) * inv_rms
        tl.store(DX + pid * N + n_offsets, dx)


@libentry()
@triton.jit
def rms_norm_grad_dx_loop_kernel(
    X,
    DY,
    INV_RMS,
    DX,
    W,
    N,
    TILE_N: tl.constexpr,
):
    _rms_norm_grad_dx_loop_kernel_body(
        tl.program_id(0), X, DY, INV_RMS, DX, W, N, TILE_N
    )


def rms_norm_out(result, x, normalized_shape, weight=None, eps=1e-5):
    logger.debug("GEMS_EVAS RMS_NORM_OUT")
    y, _ = rms_norm_forward(x, normalized_shape, weight, eps=eps)
    result.copy_(y)
    return result


def rms_norm_forward(x, normalized_shape, weight=None, eps=1e-5):
    logger.debug("GEMS_EVAS RMS_NORM_FORWARD")
    dim = x.ndim - len(normalized_shape)
    M = math.prod(x.shape[:dim])
    N = math.prod(normalized_shape)

    x = resolve_norm_operand(x).contiguous()
    weight = resolve_norm_operand(weight)
    y = torch.empty_like(x)
    inv_rms = torch.empty((M,), device=x.device, dtype=torch.float32)
    if M == 0 or N == 0:
        return y, inv_rms

    with torch_device_fn.device(x.device):
        if N <= 4096:
            weight = preserve_readonly_contiguous(weight)
            BLOCK_SIZE = triton.next_power_of_2(N)
            rms_norm_kernel[M,](y, inv_rms, x, weight, N, 1, N, 1, N, eps, BLOCK_SIZE)
        else:
            if weight is not None:
                weight = prepare_shared_readonly(weight, name="weight")
                if not weight.is_contiguous():
                    weight = weight.contiguous()
            rms_norm_loop_kernel[M,](y, inv_rms, x, weight, N, eps)

    return y, inv_rms


def rms_norm_backward(dy, x, inv_rms, normalized_shape, weight=None, eps=1e-5):
    logger.debug("GEMS_EVAS RMS_NORM_BACKWARD")
    dim = x.ndim - len(normalized_shape)
    M = math.prod(x.shape[:dim])
    N = math.prod(normalized_shape)

    inv_rms = dense_norm_operand(inv_rms)
    x = resolve_norm_operand(x).contiguous()
    dy = resolve_norm_operand(dy).contiguous()
    weight = resolve_norm_operand(weight).contiguous() if weight is not None else None
    dx = torch.empty_like(x)
    if M == 0 or N == 0:
        dw = torch.zeros_like(weight) if weight is not None else None
        return dx, dw

    with torch_device_fn.device(x.device):
        if N <= 4096:
            BLOCK_SIZE = triton.next_power_of_2(N)
            rms_norm_grad_dx_kernel[M,](
                x, dy, inv_rms, dx, weight, N, 1, N, 1, N, eps, BLOCK_SIZE
            )
        else:
            rms_norm_grad_dx_loop_kernel[M,](x, dy, inv_rms, dx, weight, N, 1024)

    if weight is None:
        return dx, None

    # Import lazily: backend ops can be loaded before public ops finish importing.
    from flag_gems.ops.rms_norm import rms_norm_grad_dw_kernel

    ROW_BLOCK_SIZE = 16
    COL_BLOCK_SIZE = 256
    row_block_num = triton.cdiv(M, ROW_BLOCK_SIZE)
    col_block_num = triton.cdiv(N, COL_BLOCK_SIZE)

    partial_buffer = torch.empty(
        (row_block_num, N), dtype=torch.float32, device=x.device
    )

    with torch_device_fn.device(x.device):
        rms_norm_grad_dw_kernel[row_block_num, col_block_num](
            x,
            dy,
            inv_rms,
            partial_buffer,
            N,
            1,
            N,
            1,
            M,
            N,
            ROW_BLOCK_SIZE,
            COL_BLOCK_SIZE,
        )
        dw = (
            torch.sum(  # allow-torch-compute: partial reduction via FlagGems
                partial_buffer, dim=0, dtype=torch.float32
            )
            .to(x.dtype)
            .reshape(weight.shape)
        )

    return dx, dw


class RmsNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, normalized_shape, weight=None, eps=1e-5):
        y, inv_rms = rms_norm_forward(x, normalized_shape, weight, eps)
        ctx.save_for_backward(x, inv_rms, weight)
        ctx.normalized_shape = normalized_shape
        ctx.eps = eps
        return y

    @staticmethod
    def backward(ctx, dy):
        x, inv_rms, weight = ctx.saved_tensors
        normalized_shape = ctx.normalized_shape
        eps = ctx.eps

        dx, dw = rms_norm_backward(dy, x, inv_rms, normalized_shape, weight, eps)
        return dx, None, dw, None


def rms_norm(x, normalized_shape, weight=None, eps=1e-5):
    logger.debug("GEMS_EVAS RMS_NORM")
    if not torch.is_grad_enabled() or not (
        x.requires_grad or (weight is not None and weight.requires_grad)
    ):
        return rms_norm_forward(x, normalized_shape, weight, eps)[0]
    return RmsNorm.apply(x, normalized_shape, weight, eps)
