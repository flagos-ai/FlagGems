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
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import tl_extra_shim
from flag_gems.utils.random_utils import philox_backend_seed_offset
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping

logger = logging.getLogger(__name__)


@triton.jit(do_not_specialize=["seed", "offset", "coefficient"])
def _geometric_kernel(
    out,
    n,
    seed,
    offset,
    coefficient: tl.float64,
    WIDE: tl.constexpr,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    start = tl.program_id(0).to(tl.int64) * BLOCK
    counter = offset.to(tl.uint64) + (start + tl.arange(0, BLOCK)).to(tl.uint64)
    r0, r1, r2, r3 = tl.randint4x(seed, counter)
    # Keep each counter's four samples adjacent so partial tiles use ceil(n/4) counters.
    bits = tl.interleave(tl.interleave(r0, r2), tl.interleave(r1, r3)).to(tl.uint32)
    # Midpoints exclude zero. Rounding to u=1 in fp32 still yields a sample of one.
    if WIDE:
        u = (bits.to(tl.float64) + 0.5) * 2.3283064365386963e-10
        values = tl.floor(tl.log(u) / coefficient) + 1.0
    else:
        u = (bits.to(tl.float32) + 0.5) * 2.3283064365386963e-10
        values = (
            tl.floor(tl_extra_shim.fast_log2f(u) * coefficient.to(tl.float32)) + 1.0
        )

    index = start * 4 + tl.arange(0, 4 * BLOCK)
    physical = index
    if len(SHAPE) > 0:
        remaining = index
        physical = tl.full((4 * BLOCK,), 0, tl.int64)
        for dim in tl.static_range(len(SHAPE) - 1, -1, -1):
            physical += (remaining % SHAPE[dim]) * STRIDES[dim]
            remaining //= SHAPE[dim]
    tl.store(out + physical, values, index < n)


def geometric_(self, p=0.5, *, generator=None):
    logger.debug("GEMS_THEAD GEOMETRIC_")
    if not 0.0 < p < 1.0:
        raise RuntimeError("geometric_ expects p to be in (0, 1)")
    if self.dtype == torch.bool or self.is_complex():
        raise RuntimeError("geometric_ is not implemented for this dtype")
    n = self.numel()
    if n == 0:
        return self

    overlap = has_internal_overlapping(self)
    if overlap == MemOverlap.Yes:
        raise RuntimeError("unsupported operation: tensor has internal overlap")
    shape = strides = ()
    if overlap == MemOverlap.TooHard:
        shape, strides = tuple(self.shape), self.stride()
    if generator is not None and generator.device.type != self.device.type:
        raise RuntimeError(f"Expected a {self.device.type} generator")

    log_q = math.log1p(-p)
    # Keep a tiny denominator in double precision when its reciprocal may overflow.
    wide = self.dtype == torch.float64 or p < 2.0**-126
    coefficient = log_q if wide else math.log(2.0) / log_q
    block, warps = (64, 2) if n <= 4096 else (1024, 4)
    with torch_device_fn.device(self.device):
        seed, offset = philox_backend_seed_offset(
            triton.cdiv(n, 4), generator=generator
        )
        _geometric_kernel[(triton.cdiv(n, 4 * block),)](
            self,
            n,
            seed,
            offset,
            coefficient,
            wide,
            shape,
            strides,
            BLOCK=block,
            num_warps=warps,
        )
    return self
