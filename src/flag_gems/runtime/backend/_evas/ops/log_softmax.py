"""EVAS log-softmax (forward + backward) with zero-padding masks and layout packing."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.to import _to_copy_func
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.tensor_wrapper import StridedBuffer

from ..utils.entry import libentry
from .wide_arithmetic import _buffer, _launch

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _evas_log_softmax_kernel(
    output_ptr,
    input_ptr,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = ext.program_id(0)
    pid_k = ext.program_id(1)
    m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offset < M

    m = tl.full([BLOCK_M, BLOCK_N], value=float("-inf"), dtype=tl.float32)
    z = tl.full([BLOCK_M, BLOCK_N], value=0.0, dtype=tl.float32)
    for start_n in range(0, N, BLOCK_N):
        n_offset = start_n + tl.arange(0, BLOCK_N)
        offset = m_offset[:, None] * N * K + n_offset[None, :] * K + pid_k
        mask = m_mask[:, None] & (n_offset[None, :] < N)
        inp = tl.load(input_ptr + offset, mask=mask, other=-float("inf")).to(tl.float32)
        m_new = tl.maximum(inp, m)
        all_neg_inf = m_new == float("-inf")
        z = tl.where(all_neg_inf, z, z * tl.exp(m - m_new) + tl.exp(inp - m_new))
        m = m_new

    m_reduced = tl.max(m, 1)
    z = tl.sum(z * tl.exp(m - m_reduced[:, None]), 1)
    m = m_reduced

    for start_n in range(0, N, BLOCK_N):
        n_offset = start_n + tl.arange(0, BLOCK_N)
        offset = m_offset[:, None] * N * K + n_offset[None, :] * K + pid_k
        mask = m_mask[:, None] & (n_offset[None, :] < N)
        inp = tl.load(input_ptr + offset, mask=mask, other=-float("inf")).to(tl.float32)
        o = inp - m[:, None] - tl.log(z[:, None])
        tl.store(output_ptr + offset, o, mask=mask)


@libentry()
@triton.jit
def _evas_log_softmax_backward_kernel(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = ext.program_id(0)
    pid_k = ext.program_id(1)
    m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offset < M

    scale = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for start_n in range(0, N, BLOCK_N):
        n_offset = start_n + tl.arange(0, BLOCK_N)
        offsets = m_offset[:, None] * N * K + n_offset[None, :] * K + pid_k
        mask = m_mask[:, None] & (n_offset[None, :] < N)
        out_grad = tl.load(out_grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        scale += out_grad
    scale = tl.sum(scale, 1)

    for start_n in range(0, N, BLOCK_N):
        n_offset = start_n + tl.arange(0, BLOCK_N)
        offsets = m_offset[:, None] * N * K + n_offset[None, :] * K + pid_k
        mask = m_mask[:, None] & (n_offset[None, :] < N)
        out = tl.load(out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        out_grad = tl.load(out_grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        in_grad = out_grad - tl.exp(out) * scale[:, None]
        tl.store(in_grad_ptr + offsets, in_grad, mask=mask)


def _tile_mn(M, N):
    block_m = min(8, max(1, triton.next_power_of_2(M)))
    block_n = min(1024, max(16, triton.next_power_of_2(N)))
    return block_m, block_n


def _packed_log_softmax(out, inp, M, N, K):
    shape = (M, K, N)
    packed_input = torch.empty(shape, device=inp.device, dtype=inp.dtype)
    packed_output = torch.empty(shape, device=out.device, dtype=out.dtype)
    source = StridedBuffer(inp, shape=shape, strides=(N * K, 1, K))
    _launch(_to_copy_func, [source], (), [_buffer(packed_input, shape)], shape)
    block_m, block_n = _tile_mn(M * K, N)
    grid = (triton.cdiv(M * K, block_m), 1)
    with torch_device_fn.device(inp.device):
        _evas_log_softmax_kernel[grid](
            packed_output,
            packed_input,
            M * K,
            N,
            1,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=1,
            num_stages=1,
        )
    destination = StridedBuffer(out, shape=shape, strides=(N * K, 1, K))
    _launch(_to_copy_func, [_buffer(packed_output, shape)], (), [destination], shape)
    return out


def _packed_log_softmax_backward(out, grad_output, output, M, N, K):
    shape = (M, K, N)
    packed_out = torch.empty(shape, device=output.device, dtype=output.dtype)
    packed_grad = torch.empty(shape, device=grad_output.device, dtype=grad_output.dtype)
    packed_in_grad = torch.empty(shape, device=out.device, dtype=out.dtype)
    _launch(
        _to_copy_func,
        [StridedBuffer(output, shape=shape, strides=(N * K, 1, K))],
        (),
        [_buffer(packed_out, shape)],
        shape,
    )
    _launch(
        _to_copy_func,
        [StridedBuffer(grad_output, shape=shape, strides=(N * K, 1, K))],
        (),
        [_buffer(packed_grad, shape)],
        shape,
    )
    block_m, block_n = _tile_mn(M * K, N)
    grid = (triton.cdiv(M * K, block_m), 1)
    with torch_device_fn.device(out.device):
        _evas_log_softmax_backward_kernel[grid](
            packed_out,
            packed_grad,
            packed_in_grad,
            M * K,
            N,
            1,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=1,
            num_stages=1,
        )
    destination = StridedBuffer(out, shape=shape, strides=(N * K, 1, K))
    _launch(_to_copy_func, [_buffer(packed_in_grad, shape)], (), [destination], shape)
    return out


def log_softmax_out(self, dim, half_to_float=False, *, out):
    logger.debug("GEMS_EVAS LOG_SOFTMAX_OUT")

    assert dim >= -self.ndim and dim < self.ndim, "Invalid dim"
    dim = dim % self.ndim
    M = 1
    N = self.shape[dim]
    for i in range(dim):
        M *= self.shape[i]
    inp = self.contiguous()
    if half_to_float:
        dtype = torch.float32
    else:
        dtype = self.dtype
    if tuple(out.shape) != tuple(inp.shape):
        out.resize_(inp.shape)
    if out.dtype != dtype:
        raise RuntimeError(
            f"_log_softmax.out: expected out dtype {dtype}, got {out.dtype}"
        )
    K = inp.numel() // M // N
    if (
        K > 1
        and out.is_contiguous()
        and inp.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return _packed_log_softmax(out, inp, M, N, K)

    block_m, block_n = _tile_mn(M, N)
    grid = (triton.cdiv(M, block_m), K)
    with torch_device_fn.device(inp.device):
        _evas_log_softmax_kernel[grid](
            out,
            inp,
            M,
            N,
            K,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=1,
            num_stages=1,
        )
    return out


def log_softmax(self, dim, half_to_float=False):
    logger.debug("GEMS_EVAS LOG_SOFTMAX")
    assert dim >= -self.ndim and dim < self.ndim, "Invalid dim"
    dim = dim % self.ndim
    dtype = torch.float32 if half_to_float else self.dtype
    out = torch.empty_like(self.contiguous(), dtype=dtype)
    return log_softmax_out(self, dim, half_to_float, out=out)


def log_softmax_backward_out(grad_output, output, dim, input_dtype, *, out):
    logger.debug("GEMS_EVAS LOG_SOFTMAX_BACKWARD_OUT")

    assert dim >= -output.ndim and dim < output.ndim, "Invalid dim"
    dim = dim % output.ndim
    M = 1
    N = output.shape[dim]
    for i in range(dim):
        M *= output.shape[i]

    output = output.contiguous()
    grad_output = grad_output.contiguous()
    if tuple(out.shape) != tuple(output.shape):
        out.resize_(output.shape)
    if out.dtype != input_dtype:
        raise RuntimeError(
            f"_log_softmax_backward_data.out: expected out dtype {input_dtype}, got {out.dtype}"
        )
    K = output.numel() // M // N
    if (
        K > 1
        and out.is_contiguous()
        and output.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return _packed_log_softmax_backward(out, grad_output, output, M, N, K)

    block_m, block_n = _tile_mn(M, N)
    grid = (triton.cdiv(M, block_m), K)
    with torch_device_fn.device(out.device):
        _evas_log_softmax_backward_kernel[grid](
            output,
            grad_output,
            out,
            M,
            N,
            K,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=1,
            num_stages=1,
        )
    return out


def log_softmax_backward(grad_output, output, dim, input_dtype):
    logger.debug("GEMS_EVAS LOG_SOFTMAX_BACKWARD")
    in_grad = torch.empty_like(output, dtype=input_dtype)
    return log_softmax_backward_out(grad_output, output, dim, input_dtype, out=in_grad)
