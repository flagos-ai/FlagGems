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

"""log_normal_: in-place log-normal sampling on Ascend.

aten::log_normal_ fills ``self`` with samples from
``LogNormal(mean, std)``, i.e. ``exp(N(mean, std))``.  ``self`` is only read
for its shape, dtype and device: the values come from the generator.

The generic implementation routes every element through ``tl.philox``, whose
lowering on this target costs far more than the surrounding memory traffic
(the same observation that makes ``uniform_`` hash its counters instead).  This
backend implementation reuses the hand-written 4x32-10 Philox of the Ascend
``log_normal`` forward and writes straight into ``self``, so the in-place
operator pays neither the ``tl.philox`` cost nor a temporary allocation.

Contract notes:
  * An empty ``self`` touches no kernel: the Ascend driver rejects a
    zero-sized launch grid (``coreDim`` must be non-zero) and leaves the
    stream unusable for later kernels.  Native ``aten::log_normal_`` also
    leaves the generator untouched for an empty tensor, so no seed is drawn.
  * The version counter is bumped on every path, including the empty one,
    matching native in-place semantics.
  * Non-contiguous tensors are filled through a contiguous staging buffer and
    copied back, so strided views/overlapping slices never get flat writes.
"""

import logging

import torch
import triton

from flag_gems.ops.log_normal_ import log_normal_ as default_log_normal_
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend import heuristics_config_utils as _hcu
from flag_gems.utils.random_utils import philox_backend_seed_offset

from .log_normal import log_normal_kernel

logger = logging.getLogger(__name__)

# The vector kernels sample fp32 and store through a typed pointer; fp64 is
# staged in fp32 (see ``_log_normal_impl``).  Any other dtype is not a valid
# log_normal_ input in ATen, so it keeps whatever the generic wrapper does
# rather than gaining a new behaviour here.
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)

UNROLL = 4
# Ascend rejects a launch grid wider than the core-dimension limit.
_MAX_GRID_X = 240


class _LogNormalInplace(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mean, std, generator):
        ctx.mark_dirty(x)
        return _log_normal_impl(x, mean, std, generator)

    @staticmethod
    def backward(ctx, grad_output):
        # The sample values come from the generator; ``self`` only supplies the
        # shape/dtype/device, so the input gradient is zero.
        return torch.zeros_like(grad_output), None, None, None


def log_normal_(self, mean=1.0, std=2.0, *, generator=None):
    logger.debug("GEMS_ASCEND LOG_NORMAL_")
    if not isinstance(self, torch.Tensor) or self.dtype not in _FLOAT_DTYPES:
        return default_log_normal_(self, mean=mean, std=std, generator=generator)
    if torch.is_grad_enabled() and self.requires_grad:
        return _LogNormalInplace.apply(self, mean, std, generator)
    result = _log_normal_impl(self, mean, std, generator)
    torch.autograd.graph.increment_version(self)
    return result


def _log_normal_impl(self, mean, std, generator=None):
    logger.debug("GEMS_ASCEND LOG_NORMAL_")
    N = self.numel()
    if N == 0:
        return self

    # ``out`` is what the kernel writes flat, so it must be contiguous:
    # empty_like would preserve a strided layout.  Strided or overlapping
    # ``self`` is filled through a contiguous staging buffer and copied back.
    # fp64 has no vector support here, so it always stages in fp32 and the copy
    # back widens the samples.
    out = self
    if self.dtype == torch.float64:
        out = torch.empty(self.shape, dtype=torch.float32, device=self.device)
    elif not self.is_contiguous():
        out = torch.empty(self.shape, dtype=self.dtype, device=self.device)

    BLOCK = _hcu.log_normal_heur_block({"N": N})

    def grid_fn(meta):
        return (min(triton.cdiv(N, meta["BLOCK"] * UNROLL), _MAX_GRID_X),)

    # The kernel draws one Philox counter per lane of every BLOCK-sized task and
    # covers BLOCK * UNROLL elements per task, so a launch consumes exactly
    # ``n_tasks * BLOCK`` counters -- reserve that, including the tail tile, so
    # a follow-up launch never re-draws the same counters.
    increment = triton.cdiv(N, BLOCK * UNROLL) * BLOCK
    philox_seed, philox_offset = philox_backend_seed_offset(
        increment, generator=generator
    )
    with torch_device_fn.device(self.device):
        log_normal_kernel[grid_fn](
            out, N, float(mean), float(std), philox_seed, philox_offset, UNROLL
        )
    if out is not self:
        self.copy_(out)
    return self
