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
from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils import tl_extra_shim
from flag_gems.utils.random_utils import (
    philox_backend_seed_offset,
    uint_to_uniform_float,
)
from flag_gems.utils.shape_utils import volume

logger = logging.getLogger(__name__)

PI = tl.constexpr(3.14159265358979323846)


@triton.jit
def uniform_to_cauchy(u, median, sigma):
    # Transform uniform [0, 1) to Cauchy using inverse CDF
    # X = median + sigma * tan(PI * (u - 0.5))
    # Clamp u to avoid tan(±PI/2) which is undefined
    u = tl.maximum(1.0e-7, u)
    u = tl.minimum(1.0 - 1.0e-7, u)
    # tan(x) = sin(x) / cos(x)
    angle = PI * (u - 0.5)
    return median + sigma * (tl.sin(angle) / tl.cos(angle))


@triton.jit
def uniform_to_cauchy_tan(u, median, sigma):
    u = tl.maximum(1.0e-7, u)
    u = tl.minimum(1.0 - 1.0e-7, u)
    return median + sigma * tl_extra_shim.tan(PI * (u - 0.5))


configs = [
    triton.Config({"BLOCK": 256}, num_warps=8, num_stages=2),
    triton.Config({"BLOCK": 512}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK": 512}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK": 1024}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK": 1024}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK": 1024}, num_warps=8, num_stages=4),
]


# CoreX includes changing Philox offsets in autotune cache keys, so each call
# would retune; its libdevice tan is also faster than separate sin and cos.
if device.vendor_name == "iluvatar":
    _uniform_to_cauchy = uniform_to_cauchy_tan
    _cauchy_kernel_config = triton.heuristics(runtime.get_heuristic_config("cauchy"))
else:
    _uniform_to_cauchy = uniform_to_cauchy
    _cauchy_kernel_config = triton.autotune(configs=configs, key=["N"])


@_cauchy_kernel_config
@triton.jit(do_not_specialize=["philox_seed", "philox_offset", "median", "sigma"])
def cauchy_kernel(
    out_ptr,
    N,
    median,
    sigma,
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
    r0 = uint_to_uniform_float(r0)
    r1 = uint_to_uniform_float(r1)
    r2 = uint_to_uniform_float(r2)
    r3 = uint_to_uniform_float(r3)
    c0 = _uniform_to_cauchy(r0, median, sigma)
    c1 = _uniform_to_cauchy(r1, median, sigma)
    c2 = _uniform_to_cauchy(r2, median, sigma)
    c3 = _uniform_to_cauchy(r3, median, sigma)
    off_0 = tl.program_id(0) * BLOCK * 4 + tl.arange(0, BLOCK)
    off_1 = off_0 + BLOCK
    off_2 = off_1 + BLOCK
    off_3 = off_2 + BLOCK

    tl.store(out_ptr + off_0, c0, mask=off_0 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_1, c1, mask=off_1 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_2, c2, mask=off_2 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_3, c3, mask=off_3 < N, eviction_policy="evict_first")


UNROLL = 4


def cauchy_(self, median=0, sigma=1, *, generator=None):
    """
    In-place Cauchy distribution sampler.

    Fills self with elements drawn from the Cauchy distribution:
    f(x) = 1 / (π * sigma * (1 + ((x - median) / sigma)^2))

    Uses inverse transform sampling: X = median + sigma * tan(π * (U - 0.5))
    where U ~ Uniform(0, 1).
    """
    logger.debug("GEMS CAUCHY_")
    shape = self.shape
    device = self.device
    N = volume(shape)
    if N == 0:
        return self
    grid_fn = lambda meta: (triton.cdiv(N, meta["BLOCK"] * UNROLL),)
    increment = triton.cdiv(N, UNROLL)
    philox_seed, philox_offset = philox_backend_seed_offset(
        increment, generator=generator
    )
    with torch_device_fn.device(device):
        cauchy_kernel[grid_fn](self, N, median, sigma, philox_seed, philox_offset)
    return self


def cauchy(self, median=0, sigma=1, *, generator=None):
    """
    Out-of-place Cauchy distribution sampler.

    Returns a new tensor with elements drawn from the Cauchy distribution.
    """
    logger.debug("GEMS CAUCHY")
    out = torch.empty_like(self)
    cauchy_(out, median, sigma, generator=generator)
    return out


@triton.jit
def _inverse_cdf(u):
    u = tl.maximum(1.0e-7, tl.minimum(u, 1.0 - 1.0e-7))
    x = 2.0 * u - 1.0
    y = x * x
    # tan(pi*x/2)/x = 4/(pi*(1-x*x)) + R(x*x). R is smooth on [0, 1].
    # Evaluate the pole using u*(1-u) to retain both tails in float32.
    remainder = (
        (0.000248661712 * y + 0.00180789515) * y + 0.0186965208
    ) * y + 0.297556386
    return x * (0.3183098861837907 / (u * (1.0 - u)) + remainder)


@triton.jit(do_not_specialize=["seed", "offset", "median", "sigma"])
def _cauchy_kernel(
    out,
    n,
    median,
    sigma,
    seed,
    offset,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    BLOCK: tl.constexpr,
    EVICTION: tl.constexpr,
):
    start = tl.program_id(0).to(tl.int64) * BLOCK
    counter = offset.to(tl.uint64) + start + tl.arange(0, BLOCK)
    r0, r1, r2, r3 = tl.rand4x(seed, counter)
    # Adjacent groups consume one counter each, even in a partial tile.
    u = tl.interleave(tl.interleave(r0, r2), tl.interleave(r1, r3))
    values = median + sigma * _inverse_cdf(u)

    logical = start * 4 + tl.arange(0, 4 * BLOCK)
    physical = logical
    if len(SHAPE) > 0:
        remaining = logical
        physical = tl.full((4 * BLOCK,), 0, tl.int64)
        for dim in tl.static_range(len(SHAPE) - 1, -1, -1):
            physical += remaining % SHAPE[dim] * STRIDES[dim]
            remaining //= SHAPE[dim]
    tl.store(out + physical, values, logical < n, eviction_policy=EVICTION)


def sample_cauchy_(self, median, sigma, generator, block, num_warps, eviction=""):
    logger.debug("GEMS CAUCHY_")
    n = self.numel()
    if n == 0:
        return self
    shape = strides = ()
    if not self.is_contiguous():
        shape, strides = tuple(self.shape), self.stride()
        if any(size > 1 and stride == 0 for size, stride in zip(shape, strides)):
            raise RuntimeError(
                "unsupported operation: more than one element of the written-to "
                "tensor refers to a single memory location"
            )
    with torch_device_fn.device(self.device):
        seed, offset = philox_backend_seed_offset(
            triton.cdiv(n, 4), generator=generator
        )
        _cauchy_kernel[(triton.cdiv(n, 4 * block),)](
            self,
            n,
            median,
            sigma,
            seed,
            offset,
            shape,
            strides,
            block,
            eviction,
            num_warps=num_warps,
        )
    return self
