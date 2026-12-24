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

from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend import heuristics_config_utils as _hcu
from flag_gems.utils.random_utils import (
    philox_backend_seed_offset,
    uint_to_uniform_float,
)

logger = logging.getLogger(__name__)


@triton.jit(do_not_specialize=["philox_seed", "philox_offset", "N"])
def fused_exponential_kernel(
    out_ptr,
    N,
    is_double,
    lambd,
    eps,
    philox_seed,
    philox_offset,
    UNROLL,
    BLOCK: tl.constexpr,
):
    n_workers = tl.num_programs(0)
    pid = tl.program_id(0)
    n_tasks = tl.cdiv(N, BLOCK * UNROLL)
    tasks_per_worker = tl.cdiv(n_tasks, n_workers)

    for task_index in range(tasks_per_worker):
        task_id = pid + task_index * n_workers
        philox_seed_64 = philox_seed.to(tl.int64)
        tile_offset = task_id.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        counter = philox_offset.to(tl.int64) + tile_offset
        c0 = (counter & 0xFFFFFFFF).to(tl.uint32)
        c1 = ((counter >> 32) & 0xFFFFFFFF).to(tl.uint32)
        _O = c0 * 0
        r0, r1, r2, r3 = tl.philox(philox_seed_64, c0, c1, _O, _O)
        if is_double:
            d0 = uint_to_uniform_float(paste_u64(r0, r2))
            d1 = uint_to_uniform_float(paste_u64(r1, r3))
            y0 = transform_exponential(d0, lambd, eps)
            y1 = transform_exponential(d1, lambd, eps)
            # UNROLLL = 2
            start = task_id.to(tl.int64) * BLOCK * 2
            off_0 = start + tl.arange(0, BLOCK)
            off_1 = off_0 + BLOCK
            tl.store(out_ptr + off_0, y0, mask=off_0 < N, eviction_policy="evict_first")
            tl.store(out_ptr + off_1, y1, mask=off_1 < N, eviction_policy="evict_first")
        else:
            f0 = uint_to_uniform_float(r0)
            f1 = uint_to_uniform_float(r1)
            f2 = uint_to_uniform_float(r2)
            f3 = uint_to_uniform_float(r3)
            y0 = transform_exponential(f0, lambd, eps)
            y1 = transform_exponential(f1, lambd, eps)
            y2 = transform_exponential(f2, lambd, eps)
            y3 = transform_exponential(f3, lambd, eps)
            # UNROLLL = 4
            start = task_id.to(tl.int64) * BLOCK * 4
            off_0 = start + tl.arange(0, BLOCK)
            off_1 = off_0 + BLOCK
            off_2 = off_1 + BLOCK
            off_3 = off_2 + BLOCK
            tl.store(out_ptr + off_0, y0, mask=off_0 < N, eviction_policy="evict_first")
            tl.store(out_ptr + off_1, y1, mask=off_1 < N, eviction_policy="evict_first")
            tl.store(out_ptr + off_2, y2, mask=off_2 < N, eviction_policy="evict_first")
            tl.store(out_ptr + off_3, y3, mask=off_3 < N, eviction_policy="evict_first")


@triton.jit
def paste_u64(hi: tl.uint32, lo: tl.uint32):
    hi = hi.to(tl.uint64) << 32
    x = hi | lo.to(tl.uint64)
    return x


@triton.jit
def transform_exponential(u, lambd, eps):
    eps1 = -0.5 * eps
    is_min = u >= 1.0 + eps1
    log = tl.where(is_min, eps1, tl.math.log(u))
    v = -1.0 / lambd * log
    return v


class _ExponentialInplace(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd, generator):
        ctx.mark_dirty(x)
        return _exponential_impl(x, lambd, generator=generator)

    @staticmethod
    def backward(ctx, grad_output):
        return torch.zeros_like(grad_output), None, None


def exponential_(x, lambd: float = 1.0, *, generator=None, gen=None):
    logger.debug("GEMS_ASCEND EXPONENTIAL_")
    if gen is not None:
        if generator is not None:
            raise TypeError("Specify only one of generator and gen")
        generator = gen
    if torch.is_grad_enabled() and x.requires_grad:
        return _ExponentialInplace.apply(x, lambd, generator)
    result = _exponential_impl(x, lambd, generator=generator)
    torch.autograd.graph.increment_version(x)
    return result


def _exponential_impl(x, lambd: float, *, generator=None):
    logger.debug("GEMS_ASCEND EXPONENTIAL_")
    dtype = x.dtype
    device = x.device
    inplace = x.is_contiguous()
    assert dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    is_double = dtype in (torch.float64,)
    UNROLL = 2 if is_double else 4
    N = x.numel()
    if N == 0:
        return x

    block = _hcu.exponential_heur_block({"N": N})
    num_warps = _hcu.exponential_heur_num_warps({"N": N})
    tile_count = triton.cdiv(N, block * UNROLL)
    eps = torch.finfo(dtype).eps
    x_ = x if inplace else torch.empty(x.size(), dtype=dtype, device=device)
    with torch_device_fn.device(device):
        philox_seed, philox_offset = philox_backend_seed_offset(
            tile_count * block, generator=generator
        )
        fused_exponential_kernel[(min(tile_count, 240),)](
            x_,
            N,
            is_double,
            lambd,
            eps,
            philox_seed,
            philox_offset,
            UNROLL,
            BLOCK=block,
            num_warps=num_warps,
        )
    if not inplace:
        x.copy_(x_)
    return x
