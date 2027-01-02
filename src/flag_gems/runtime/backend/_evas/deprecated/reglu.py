import logging
from typing import Any, Optional

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

from ..utils.entry import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def reglu_kernel(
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
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    x_ptr_a = x_ptr + offs_m[:, None] * stride_x_m + offs_n[None, :] * stride_x_n
    x_ptr_b = x_ptr + offs_m[:, None] * stride_x_m + (offs_n[None, :] + N) * stride_x_n
    y_ptr = y_ptr + offs_m[:, None] * stride_y_m + offs_n[None, :] * stride_y_n
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    block_a = tl.load(x_ptr_a, mask=mask, other=0.0).to(tl.float32)
    block_b = tl.load(x_ptr_b, mask=mask, other=0.0).to(tl.float32)
    output = tl.where(block_a > 0.0, block_a, 0.0) * block_b
    tl.store(y_ptr, output.to(y_ptr.dtype.element_ty), mask=mask)


@libentry()
@triton.jit
def dreglu_kernel(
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
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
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
    grad_a = grad * tl.where(a > 0.0, 1.0, 0.0) * b
    grad_b = grad * tl.maximum(a, 0.0)
    tl.store(dx_ptr_a, grad_a.to(dx_ptr.dtype.element_ty), mask=mask)
    tl.store(dx_ptr_b, grad_b.to(dx_ptr.dtype.element_ty), mask=mask)


def _launch_reglu(input_tensor):
    if input_tensor.device.type != "lpu":
        raise RuntimeError("EVAS ReGLU requires an LPU tensor.")

    output_shape = (*input_tensor.shape[:-1], input_tensor.shape[-1] // 2)
    output = torch.empty(
        output_shape, dtype=input_tensor.dtype, device=input_tensor.device
    )
    if output.numel() == 0:
        return output

    N = output_shape[-1]
    x_contig = input_tensor.contiguous()
    x_2d = x_contig.view(-1, 2 * N)
    y_2d = output.view(-1, N)
    M = y_2d.shape[0]
    block_m = 1
    block_n = 256
    with torch_device_fn.device(input_tensor.device):
        reglu_kernel[(triton.cdiv(M, block_m), triton.cdiv(N, block_n))](
            x_2d,
            y_2d,
            M,
            N=N,
            stride_x_m=x_2d.stride(0),
            stride_x_n=x_2d.stride(1),
            stride_y_m=y_2d.stride(0),
            stride_y_n=y_2d.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=1,
            num_stages=1,
        )
    return output


def _launch_dreglu(grad_output, input_tensor):
    if input_tensor.device.type != "lpu":
        raise RuntimeError("EVAS dReGLU requires an LPU tensor.")

    grad_input = torch.empty_like(input_tensor, memory_format=torch.contiguous_format)
    if grad_input.numel() == 0:
        return grad_input

    N = grad_output.shape[-1]
    g_contig = grad_output.contiguous()
    x_contig = input_tensor.contiguous()
    g_2d = g_contig.view(-1, N)
    x_2d = x_contig.view(-1, 2 * N)
    dx_2d = grad_input.view(-1, 2 * N)
    M = g_2d.shape[0]
    block_m = 1
    block_n = 256
    with torch_device_fn.device(input_tensor.device):
        dreglu_kernel[(triton.cdiv(M, block_m), triton.cdiv(N, block_n))](
            g_2d,
            x_2d,
            dx_2d,
            M,
            N=N,
            stride_grad_m=g_2d.stride(0),
            stride_grad_n=g_2d.stride(1),
            stride_x_m=x_2d.stride(0),
            stride_x_n=x_2d.stride(1),
            stride_dx_m=dx_2d.stride(0),
            stride_dx_n=dx_2d.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=1,
            num_stages=1,
        )
    return grad_input


def reglu(input_tensor: torch.Tensor, quantizer: Optional[Any] = None) -> torch.Tensor:
    logger.debug("GEMS_EVAS REGLU")
    if input_tensor.ndim < 1:
        raise ValueError("Input tensor must have at least 1 dimension.")
    if input_tensor.shape[-1] % 2:
        raise ValueError(
            "The last dimension of the input tensor must be even, "
            f"but got {input_tensor.shape[-1]}."
        )
    return _launch_reglu(input_tensor)


def dreglu(
    grad_output: torch.Tensor,
    input_tensor: torch.Tensor,
    quantizer: Optional[Any] = None,
) -> torch.Tensor:
    logger.debug("GEMS_EVAS DREGLU")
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
    return _launch_dreglu(grad_output, input_tensor)
