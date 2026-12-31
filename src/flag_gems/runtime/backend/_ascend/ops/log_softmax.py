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

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.codegen_config_utils import get_codegen_config

logger = logging.getLogger(__name__)

# Cap the launch grid at the backend's program budget (on Ascend the vector
# core count); the kernels grid-stride over (row-block, k) tiles so large
# shapes stay under the coreDim limit.
_MAX_GRID = get_codegen_config().max_grid_size[0]


def _launch_grid(M, K, block_m):
    tiles = triton.cdiv(M, block_m) * K
    return (min(tiles, _MAX_GRID),)


@libentry()
@triton.autotune(configs=runtime.get_tuned_config("log_softmax"), key=["M", "N"])
@triton.jit
def log_softmax_kernel(
    output_ptr,
    input_ptr,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    num_m_blocks = tl.cdiv(M, BLOCK_M)
    total_blocks = num_m_blocks * K
    for block in range(tl.program_id(0), total_blocks, tl.num_programs(0)):
        pid_m = block // K
        pid_k = block % K
        m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

        # TODO(chenfeiyu): consider float64 add add a utility function to get accumulator type
        m = tl.full([BLOCK_M, BLOCK_N], value=float("-inf"), dtype=tl.float32)
        z = tl.full([BLOCK_M, BLOCK_N], value=0.0, dtype=tl.float32)
        for start_n in range(0, N, BLOCK_N):
            n_offset = start_n + tl.arange(0, BLOCK_N)
            offset = m_offset[:, None] * N * K + n_offset[None, :] * K + pid_k
            mask = m_offset[:, None] < M and n_offset[None, :] < N
            input_ptrs = input_ptr + offset
            inp = tl.load(input_ptrs, mask=mask, other=-float("inf")).to(tl.float32)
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
            mask = m_offset[:, None] < M and n_offset[None, :] < N
            input_ptrs = input_ptr + offset
            inp = tl.load(input_ptrs, mask=mask, other=-float("inf")).to(tl.float32)
            o = inp - m[:, None] - tl.log(z[:, None])
            tl.store(output_ptr + offset, o, mask=mask)


@libentry()
@triton.autotune(configs=runtime.get_tuned_config("log_softmax"), key=["M", "N"])
@triton.jit
def log_softmax_backward_kernel(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    num_m_blocks = tl.cdiv(M, BLOCK_M)
    total_blocks = num_m_blocks * K
    for block in range(tl.program_id(0), total_blocks, tl.num_programs(0)):
        pid_m = block // K
        pid_k = block % K
        m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

        scale = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for start_n in range(0, N, BLOCK_N):
            n_offset = start_n + tl.arange(0, BLOCK_N)
            offsets = m_offset[:, None] * N * K + n_offset[None, :] * K + pid_k
            mask = m_offset[:, None] < M and n_offset[None, :] < N
            out_grad_ptrs = out_grad_ptr + offsets
            out_grad = tl.load(out_grad_ptrs, mask=mask).to(tl.float32)
            scale += out_grad
        scale = tl.sum(scale, 1)

        for start_n in range(0, N, BLOCK_N):
            n_offset = start_n + tl.arange(0, BLOCK_N)
            offsets = m_offset[:, None] * N * K + n_offset[None, :] * K + pid_k
            mask = m_offset[:, None] < M and n_offset[None, :] < N
            out_ptrs = out_ptr + offsets
            out = tl.load(out_ptrs, mask=mask).to(tl.float32)
            out_grad_ptrs = out_grad_ptr + offsets
            out_grad = tl.load(out_grad_ptrs, mask=mask).to(tl.float32)
            in_grad = out_grad - tl.exp(out) * scale[:, None]
            in_grad_ptrs = in_grad_ptr + offsets
            tl.store(in_grad_ptrs, in_grad, mask=mask)


def log_softmax(self, dim, half_to_float=False):
    logger.debug("GEMS_ASCEND LOG_SOFTMAX")

    assert dim >= -self.ndim and dim < self.ndim, "Invalid dim"
    dim = dim % self.ndim
    if self.ndim > 1 and dim != self.ndim - 1:
        # Only the contiguous last-dim path streams full vectors; a strided
        # reduction over a non-last dim is an order of magnitude slower, so
        # transpose to the last dim, reduce, and transpose back.
        moved = self.movedim(dim, -1).contiguous()
        out = log_softmax(moved, -1, half_to_float)
        return out.movedim(-1, dim).contiguous()
    M = 1
    N = self.shape[dim]
    for i in range(dim):
        M *= self.shape[i]
    inp = self.contiguous()
    if half_to_float:
        dtype = torch.float32
    else:
        dtype = self.dtype
    out = torch.empty_like(inp, dtype=dtype)
    K = inp.numel() // M // N

    grid = lambda meta: _launch_grid(M, K, meta["BLOCK_M"])
    with torch_device_fn.device(inp.device):
        log_softmax_kernel[grid](
            out,
            inp,
            M,
            N,
            K,
        )
    return out


def log_softmax_out(self, dim, half_to_float=False, *, out):
    logger.debug("GEMS_ASCEND LOG_SOFTMAX_OUT")

    assert dim >= -self.ndim and dim < self.ndim, "Invalid dim"
    dim = dim % self.ndim
    if self.ndim > 1 and dim != self.ndim - 1:
        out.copy_(log_softmax(self, dim, half_to_float))
        return out
    M = 1
    N = self.shape[dim]
    for i in range(dim):
        M *= self.shape[i]
    inp = self.contiguous()
    K = inp.numel() // M // N

    grid = lambda meta: _launch_grid(M, K, meta["BLOCK_M"])
    with torch_device_fn.device(inp.device):
        log_softmax_kernel[grid](
            out,
            inp,
            M,
            N,
            K,
        )
    return out


def log_softmax_backward(grad_output, output, dim, input_dtype):
    logger.debug("GEMS_ASCEND LOG_SOFTMAX_VJP")

    assert dim >= -output.ndim and dim < output.ndim, "Invalid dim"
    dim = dim % output.ndim
    if output.ndim > 1 and dim != output.ndim - 1:
        res = log_softmax_backward(
            grad_output.movedim(dim, -1).contiguous(),
            output.movedim(dim, -1).contiguous(),
            -1,
            input_dtype,
        )
        return res.movedim(-1, dim).contiguous()
    M = 1
    N = output.shape[dim]
    for i in range(dim):
        M *= output.shape[i]

    grad_output = grad_output.contiguous()
    in_grad = torch.empty_like(output, dtype=input_dtype)
    K = output.numel() // M // N

    grid = lambda meta: _launch_grid(M, K, meta["BLOCK_M"])
    with torch_device_fn.device(in_grad.device):
        log_softmax_backward_kernel[grid](
            output,
            grad_output,
            in_grad,
            M,
            N,
            K,
        )
    return in_grad
