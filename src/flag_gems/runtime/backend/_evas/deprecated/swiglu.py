import logging
from typing import Any, Optional

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

from ..utils.entry import libentry

logger = logging.getLogger(__name__)


@triton.jit
def _swiglu_local(
    x_ptr,
    y_ptr,
    M,
    N: tl.constexpr,
    stride_x_m,
    stride_x_n,
    stride_y_m,
    stride_y_n,
    pid_m,
    pid_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    x_ptr_a = x_ptr + offs_m[:, None] * stride_x_m + offs_n[None, :] * stride_x_n
    x_ptr_b = x_ptr + offs_m[:, None] * stride_x_m + (offs_n[None, :] + N) * stride_x_n
    y_ptr = y_ptr + offs_m[:, None] * stride_y_m + offs_n[None, :] * stride_y_n
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    block_a = tl.load(x_ptr_a, mask=mask, other=0.0).to(tl.float32)
    block_b = tl.load(x_ptr_b, mask=mask, other=0.0).to(tl.float32)
    gate = block_a * tl.sigmoid(block_a)
    output = gate * block_b
    tl.store(y_ptr, output, mask=mask)


@libentry()
@triton.jit
def swiglu_kernel(
    x_ptr,
    y_ptr,
    M,
    N: tl.constexpr,
    stride_x_m,
    stride_x_n,
    stride_y_m,
    stride_y_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    _swiglu_local(
        x_ptr,
        y_ptr,
        M,
        N,
        stride_x_m,
        stride_x_n,
        stride_y_m,
        stride_y_n,
        tl.program_id(0),
        tl.program_id(1),
        BLOCK_M,
        BLOCK_N,
    )


@triton.jit
def _dswiglu_local(
    grad_ptr,
    x_ptr,
    dx_ptr,
    M,
    N: tl.constexpr,
    stride_grad_m,
    stride_grad_n,
    stride_x_m,
    stride_x_n,
    stride_dx_m,
    stride_dx_n,
    pid_m,
    pid_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    grad_ptr = (
        grad_ptr + offs_m[:, None] * stride_grad_m + offs_n[None, :] * stride_grad_n
    )
    x_ptr_a = x_ptr + offs_m[:, None] * stride_x_m + offs_n[None, :] * stride_x_n
    x_ptr_b = x_ptr + offs_m[:, None] * stride_x_m + (offs_n[None, :] + N) * stride_x_n
    dx_ptr_a = dx_ptr + offs_m[:, None] * stride_dx_m + offs_n[None, :] * stride_dx_n
    dx_ptr_b = (
        dx_ptr + offs_m[:, None] * stride_dx_m + (offs_n[None, :] + N) * stride_dx_n
    )
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    grad = tl.load(grad_ptr, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(x_ptr_a, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(x_ptr_b, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(a)
    gate = a * sig
    d_gate = sig + a * sig * (1.0 - sig)
    grad_a = grad * b * d_gate
    grad_b = grad * gate
    tl.store(dx_ptr_a, grad_a, mask=mask)
    tl.store(dx_ptr_b, grad_b, mask=mask)


@libentry()
@triton.jit
def dswiglu_kernel(
    grad_ptr,
    x_ptr,
    dx_ptr,
    M,
    N: tl.constexpr,
    stride_grad_m,
    stride_grad_n,
    stride_x_m,
    stride_x_n,
    stride_dx_m,
    stride_dx_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    _dswiglu_local(
        grad_ptr,
        x_ptr,
        dx_ptr,
        M,
        N,
        stride_grad_m,
        stride_grad_n,
        stride_x_m,
        stride_x_n,
        stride_dx_m,
        stride_dx_n,
        tl.program_id(0),
        tl.program_id(1),
        BLOCK_M,
        BLOCK_N,
    )


def _launch_swiglu(input_tensor):
    output_shape = (*input_tensor.shape[:-1], input_tensor.shape[-1] // 2)
    output = torch.empty(
        output_shape, dtype=input_tensor.dtype, device=input_tensor.device
    )
    if output.numel() == 0:
        return output

    N = output_shape[-1]
    x = input_tensor.contiguous().reshape(-1, 2 * N)
    y_kernel = output.reshape(-1, N)
    M = y_kernel.shape[0]
    block_m = 1
    block_n = 256
    with torch_device_fn.device(input_tensor.device):
        swiglu_kernel[(triton.cdiv(M, block_m), triton.cdiv(N, block_n))](
            x,
            y_kernel,
            M,
            N=N,
            stride_x_m=x.stride(0),
            stride_x_n=x.stride(1),
            stride_y_m=y_kernel.stride(0),
            stride_y_n=y_kernel.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=1,
            num_stages=1,
        )
    return output


def _launch_dswiglu(grad_output, input_tensor):
    grad_input = torch.empty_like(input_tensor, memory_format=torch.contiguous_format)
    if grad_input.numel() == 0:
        return grad_input

    N = grad_output.shape[-1]
    g = grad_output.contiguous().reshape(-1, N)
    x = input_tensor.contiguous().reshape(-1, 2 * N)
    dx_kernel = grad_input.view(-1, 2 * N)
    M = g.shape[0]
    block_m = 1
    block_n = 256
    with torch_device_fn.device(input_tensor.device):
        dswiglu_kernel[(triton.cdiv(M, block_m), triton.cdiv(N, block_n))](
            g,
            x,
            dx_kernel,
            M,
            N=N,
            stride_grad_m=g.stride(0),
            stride_grad_n=g.stride(1),
            stride_x_m=x.stride(0),
            stride_x_n=x.stride(1),
            stride_dx_m=dx_kernel.stride(0),
            stride_dx_n=dx_kernel.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=1,
            num_stages=1,
        )
    return grad_input


def swiglu(input_tensor: torch.Tensor, quantizer: Optional[Any] = None) -> torch.Tensor:
    logger.debug("GEMS_EVAS SWIGLU")
    if input_tensor.ndim < 1:
        raise ValueError("Input tensor must have at least 1 dimension.")
    if input_tensor.shape[-1] % 2:
        raise ValueError(
            "The last dimension of the input tensor must be even, "
            f"but got {input_tensor.shape[-1]}."
        )
    return _launch_swiglu(input_tensor)


def dswiglu(
    grad_output: torch.Tensor,
    input_tensor: torch.Tensor,
    quantizer: Optional[Any] = None,
) -> torch.Tensor:
    logger.debug("GEMS_EVAS DSWIGLU")
    if input_tensor.ndim < 1 or grad_output.ndim < 1:
        raise ValueError("Input and grad_output must have at least 1 dimension.")
    if (
        input_tensor.shape[:-1] != grad_output.shape[:-1]
        or input_tensor.shape[-1] != 2 * grad_output.shape[-1]
    ):
        raise ValueError(
            f"Shape mismatch: input {input_tensor.shape} vs grad_output {grad_output.shape}"
        )
    if input_tensor.device != grad_output.device:
        raise ValueError("Input and grad_output must be on the same device.")
    return _launch_dswiglu(grad_output, input_tensor)
