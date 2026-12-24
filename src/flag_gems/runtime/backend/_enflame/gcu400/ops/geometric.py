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
from flag_gems.utils.random_utils import (
    philox_backend_seed_offset,
    uint_to_uniform_float,
)
from flag_gems.utils.shape_utils import volume

from .flip import copy_func

logger = logging.getLogger(__name__)


@triton.jit(do_not_specialize=["philox_seed", "philox_offset", "p"])
def geometric_kernel(
    out_ptr,
    N,
    p,
    philox_seed,
    philox_offset,
    BLOCK: tl.constexpr,
):
    philox_seed = philox_seed.to(tl.int64)
    philox_offset = philox_offset.to(tl.int64)
    c0 = (philox_offset & 0xFFFFFFFF).to(tl.uint32)
    c1 = ((philox_offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    i4 = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    c0 += i4
    _O = c0 * 0
    r0, r1, r2, r3 = tl.philox(philox_seed, c0, c1, _O, _O)

    # Convert random uint32 to uniform float in [0, 1)
    u0 = uint_to_uniform_float(r0)
    u1 = uint_to_uniform_float(r1)
    u2 = uint_to_uniform_float(r2)
    u3 = uint_to_uniform_float(r3)

    # Geometric: ceil(log2(u) * (1 / log2(1-p))); the reciprocal is loop-invariant.
    inv_log2_1mp = 1.0 / tl.math.log2(1.0 - p)
    y0 = tl.ceil(tl.math.log2(u0) * inv_log2_1mp)
    y1 = tl.ceil(tl.math.log2(u1) * inv_log2_1mp)
    y2 = tl.ceil(tl.math.log2(u2) * inv_log2_1mp)
    y3 = tl.ceil(tl.math.log2(u3) * inv_log2_1mp)

    off_0 = tl.program_id(0) * BLOCK * 4 + tl.arange(0, BLOCK)
    off_1 = off_0 + BLOCK
    off_2 = off_1 + BLOCK
    off_3 = off_2 + BLOCK

    tl.store(out_ptr + off_0, y0, mask=off_0 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_1, y1, mask=off_1 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_2, y2, mask=off_2 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_3, y3, mask=off_3 < N, eviction_policy="evict_first")


UNROLL = 4
NUM_WARPS = 2
MAX_GRID_X = 65535


def _pick_block(n):
    if n <= 512:
        return 512
    # Match the tile to the real work so small inputs do not pay masked lanes.
    block = triton.next_power_of_2(triton.cdiv(n, UNROLL))
    block = max(512, min(4096, block))
    # The single-axis launch must stay within the grid.x hardware cap; enlarge
    # the tile instead of shrinking the block when n overflows it.
    while triton.cdiv(n, block * UNROLL) > MAX_GRID_X:
        block *= 2
    return block


class _GeometricInplace(torch.autograd.Function):
    """Autograd record for the in-place geometric sampler.

    ``geometric_`` draws values that do not depend on the incoming data, so the
    ATen backward is an all-zero gradient. A bare kernel launch leaves autograd
    to see the mutation as opaque (identity backward, no version bump), hence the
    differentiable path is routed through this Function and the plain path bumps
    the version counter itself.
    """

    @staticmethod
    def forward(ctx, self, p, generator):
        ctx.mark_dirty(self)
        return _geometric_impl(self, p, generator=generator)

    @staticmethod
    def backward(ctx, grad_output):
        return torch.zeros_like(grad_output), None, None


def geometric_(self, p=0.5, *, generator=None):
    logger.debug("GEMS_ENFLAME_GCU400 GEOMETRIC_")
    if torch.is_grad_enabled() and self.requires_grad:
        return _GeometricInplace.apply(self, p, generator)
    result = _geometric_impl(self, p, generator=generator)
    torch.autograd.graph.increment_version(self)
    return result


def _geometric_impl(self, p, *, generator=None):
    logger.debug("GEMS_ENFLAME_GCU400 GEOMETRIC_")
    N = volume(self.shape)
    if N == 0:
        return self
    block = _pick_block(N)
    grid = (triton.cdiv(N, block * UNROLL),)

    # The kernel writes flat offsets; use a temporary for strided receivers.
    out = (
        self
        if self.is_contiguous()
        else torch.empty(self.shape, dtype=self.dtype, device=self.device)
    )
    increment = triton.cdiv(N, UNROLL)
    philox_seed, philox_offset = philox_backend_seed_offset(
        increment, generator=generator
    )
    with torch_device_fn.device(self.device):
        geometric_kernel[grid](
            out, N, p, philox_seed, philox_offset, BLOCK=block, num_warps=NUM_WARPS
        )
        if out is not self:
            copy_func(out, out0=self)
    return self


def geometric(self, p=0.5, *, generator=None):
    logger.debug("GEMS_ENFLAME_GCU400 GEOMETRIC")
    out = torch.empty_like(self)
    N = volume(out.shape)
    block = _pick_block(N)
    grid = (triton.cdiv(N, block * UNROLL),)

    increment = triton.cdiv(N, UNROLL)
    philox_seed, philox_offset = philox_backend_seed_offset(
        increment, generator=generator
    )
    with torch_device_fn.device(self.device):
        geometric_kernel[grid](
            out, N, p, philox_seed, philox_offset, BLOCK=block, num_warps=NUM_WARPS
        )
    return out
