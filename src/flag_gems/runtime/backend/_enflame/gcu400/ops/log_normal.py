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

from flag_gems.ops.log_normal import log_normal_backward_ as _common_backward
from flag_gems.ops.randn import pair_uniform_to_normal_fast
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.random_utils import (
    philox_backend_seed_offset,
    uint_to_uniform_float,
)

logger = logging.getLogger(__name__)
UNROLL = 4

_SMALL_N_THRESHOLD = 65536
_SMALL_BLOCK = tl.constexpr(256)
# GCU400 hard limit is grid.x <= 65535 and the boundary value itself is a
# proven hazard (P19), so large-N launches cap the grid at half the limit
# and stride each program over blocks instead of one program per block.
_MAX_GRID_X = 32768


@triton.jit(do_not_specialize=["philox_seed", "philox_offset", "N", "mean", "std"])
def _log_normal_kernel_impl(
    out_ptr,
    N,
    mean,
    std,
    philox_seed,
    philox_offset,
    BLOCK: tl.constexpr,
):
    philox_seed = philox_seed.to(tl.int64)
    philox_offset = philox_offset.to(tl.int64)
    base_c0 = (philox_offset & 0xFFFFFFFF).to(tl.uint32)
    c1 = ((philox_offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    # Grid-stride loop so grid_x can be capped while still covering every
    # block; each block_id maps to the same philox counter range as the
    # original one-block-per-program version, so results are unchanged.
    num_blocks = (N + BLOCK * 4 - 1) // (BLOCK * 4)
    for block_id in tl.range(pid, num_blocks, num_pids):
        c0 = base_c0 + block_id * BLOCK + arange
        _O = c0 * 0
        r0, r1, r2, r3 = tl.philox(philox_seed, c0, c1, _O, _O)

        f0 = uint_to_uniform_float(r0)
        f1 = uint_to_uniform_float(r1)
        f2 = uint_to_uniform_float(r2)
        f3 = uint_to_uniform_float(r3)

        n0, n1 = pair_uniform_to_normal_fast(f0, f1)
        n2, n3 = pair_uniform_to_normal_fast(f2, f3)

        y0 = tl.exp(n0 * std + mean)
        y1 = tl.exp(n1 * std + mean)
        y2 = tl.exp(n2 * std + mean)
        y3 = tl.exp(n3 * std + mean)

        off_0 = block_id * BLOCK * 4 + arange
        off_1 = off_0 + BLOCK
        off_2 = off_1 + BLOCK
        off_3 = off_2 + BLOCK

        tl.store(out_ptr + off_0, y0, mask=off_0 < N, eviction_policy="evict_first")
        tl.store(out_ptr + off_1, y1, mask=off_1 < N, eviction_policy="evict_first")
        tl.store(out_ptr + off_2, y2, mask=off_2 < N, eviction_policy="evict_first")
        tl.store(out_ptr + off_3, y3, mask=off_3 < N, eviction_policy="evict_first")


configs = [
    triton.Config({"BLOCK": 256}, num_warps=8, num_stages=2),
    triton.Config({"BLOCK": 512}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK": 512}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK": 1024}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK": 1024}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK": 1024}, num_warps=8, num_stages=4),
]


@triton.autotune(configs=configs, key=["N"])
@triton.jit(do_not_specialize=["philox_seed", "philox_offset", "N", "mean", "std"])
def log_normal_kernel(
    out_ptr,
    N,
    mean,
    std,
    philox_seed,
    philox_offset,
    BLOCK: tl.constexpr,
):
    _log_normal_kernel_impl(
        out_ptr, N, mean, std, philox_seed, philox_offset, BLOCK=BLOCK
    )


@triton.jit(do_not_specialize=["philox_seed", "philox_offset", "N", "mean", "std"])
def log_normal_kernel_small(
    out_ptr,
    N,
    mean,
    std,
    philox_seed,
    philox_offset,
):
    _log_normal_kernel_impl(
        out_ptr, N, mean, std, philox_seed, philox_offset, BLOCK=_SMALL_BLOCK
    )


def _log_normal_forward(x, mean, std, generator):
    dtype = x.dtype
    device = x.device
    assert dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)

    N = x.numel()
    res = torch.empty(x.shape, dtype=dtype, device=device)
    if N == 0:
        return res

    increment = triton.cdiv(N, UNROLL)
    philox_seed, philox_offset = philox_backend_seed_offset(
        increment, generator=generator
    )
    with torch_device_fn.device(device):
        if N <= _SMALL_N_THRESHOLD:
            grid = (triton.cdiv(N, _SMALL_BLOCK * UNROLL),)
            log_normal_kernel_small[grid](
                res, N, mean, std, philox_seed, philox_offset, num_warps=8
            )
        else:
            grid_fn = lambda meta: (
                min(triton.cdiv(N, meta["BLOCK"] * UNROLL), _MAX_GRID_X),
            )
            log_normal_kernel[grid_fn](res, N, mean, std, philox_seed, philox_offset)
    return res


def log_normal_backward_(grad_output, x=None, *, _ctx=None):
    logger.debug("GEMS_ENFLAME_GCU400 LOG_NORMAL_BACKWARD_")
    return _common_backward(grad_output, x, _ctx=_ctx)


class _LogNormalFunction(torch.autograd.Function):
    """Autograd bridge for ``log_normal`` matching native zero input gradient."""

    @staticmethod
    def forward(ctx, x, mean, std, generator):
        return _log_normal_forward(x, mean, std, generator)

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        return log_normal_backward_(grad_output), None, None, None


def log_normal(x, mean=1.0, std=2.0, *, generator=None):
    logger.debug("GEMS_ENFLAME_GCU400 LOG_NORMAL")
    if isinstance(x, torch.Tensor) and x.requires_grad and torch.is_grad_enabled():
        return _LogNormalFunction.apply(x, mean, std, generator)
    return _log_normal_forward(x, mean, std, generator)
