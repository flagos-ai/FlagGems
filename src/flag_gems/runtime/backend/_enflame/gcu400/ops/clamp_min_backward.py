# Copyright 2026, The FlagOS Contributors.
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
"""Backward kernel for ``clamp_min``.

There is no ``aten::clamp_min_backward`` operator, so this kernel is not
registered with the dispatcher. It is reached through the autograd of the
forward ``flag_gems.clamp_min`` (see ``ClampMinFunction``).
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

NUM_SIPS = 24
_FLAT_GRID_CAP = NUM_SIPS * 2
_FLAT_MAX_ELEMS = 1 << 31  # int32 flat offsets must stay < 2**31


@libentry()
@triton.jit(do_not_specialize=["n_elements", "min_value", "max_value"])
def _clamp_min_bwd_flat_kernel(
    grad_ptr,
    self_ptr,
    out_ptr,
    n_elements,
    min_value,
    max_value,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    OFF64: tl.constexpr,
    HAS_MAX: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = (n_elements + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        if OFF64:
            offs = block_id.to(tl.int64) * BLOCK + arange.to(tl.int64)
        else:
            offs = block_id * BLOCK + arange
        if EVEN:
            g = tl.load(grad_ptr + offs)
            x = tl.load(self_ptr + offs)
            if HAS_MAX:
                keep = (x >= min_value) & (x <= max_value)
            else:
                keep = x >= min_value
            out = tl.where(keep, g, 0.0)
            tl.store(out_ptr + offs, out)
        else:
            mask = offs < n_elements
            g = tl.load(grad_ptr + offs, mask=mask, other=0.0)
            x = tl.load(self_ptr + offs, mask=mask, other=0.0)
            if HAS_MAX:
                keep = (x >= min_value) & (x <= max_value)
            else:
                keep = x >= min_value
            out = tl.where(keep, g, 0.0)
            tl.store(out_ptr + offs, out, mask=mask)


def _choose_cfg(n_total, itemsize):
    # Sized so the 48-program grid stays filled until one wave covers the
    # shape, then widened to the DSM budget (65536 lanes 2B / 32768 lanes fp32).
    if n_total <= 1024:
        return max(triton.next_power_of_2(n_total), 256), 2
    if n_total <= 8192:
        return 2048, 2
    if n_total <= 65536:
        return 4096, 4
    if n_total <= 524288:
        return 8192, 4
    if n_total <= 2097152:
        if itemsize <= 2:
            return 16384, 4
        return 8192, 4
    if n_total <= 7864320:
        return 32768, 2
    if itemsize <= 2:
        return 65536, 2
    return 32768, 2


def clamp_min_backward(grad_output, self, min_value):
    """Gradient of ``clamp_min`` w.r.t. its input.

    Returns ``grad_output`` where ``self >= min_value`` and zero elsewhere.
    """
    logger.debug("GEMS_ENFLAME_GCU400 CLAMP_MIN_BACKWARD")
    # Both inputs are read as a flat contiguous run; an expanded or permuted
    # upstream gradient (the common case for broadcast backward) would
    # otherwise be indexed linearly and silently produce wrong values.
    g = grad_output if grad_output.is_contiguous() else grad_output.contiguous()
    x = self if self.is_contiguous() else self.contiguous()
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    n = out.numel()
    if n == 0:
        return out
    # Bound rounded to element dtype on host (ATen parity); integer scalars
    # would otherwise be specialized to compile-time constants by Triton.
    min_value = torch.tensor(min_value, dtype=x.dtype, device="cpu").item()
    if x.dtype.is_floating_point:
        block, num_warps = _choose_cfg(n, x.element_size())
    else:
        block, num_warps = 1024, 4
    grid = (min(triton.cdiv(n, block), _FLAT_GRID_CAP),)
    with torch_device_fn.device(x.device):
        _clamp_min_bwd_flat_kernel[grid](
            g,
            x,
            out,
            n,
            min_value,
            0.0,
            BLOCK=block,
            EVEN=n % block == 0,
            OFF64=n >= _FLAT_MAX_ELEMS,
            HAS_MAX=False,
            num_warps=num_warps,
        )
    return out


def clamp_minmax_backward(grad_output, self, min_value, max_value):
    """Gradient of two-sided ``clamp`` w.r.t. its input.

    Returns ``grad_output`` where ``min_value <= self <= max_value`` and zero
    elsewhere, in a single fused pass over the two inputs.
    """
    logger.debug("GEMS_ENFLAME_GCU400 CLAMP_MINMAX_BACKWARD")
    g = grad_output if grad_output.is_contiguous() else grad_output.contiguous()
    x = self if self.is_contiguous() else self.contiguous()
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    n = out.numel()
    if n == 0:
        return out
    min_value = torch.tensor(min_value, dtype=x.dtype, device="cpu").item()
    max_value = torch.tensor(max_value, dtype=x.dtype, device="cpu").item()
    if x.dtype.is_floating_point:
        block, num_warps = _choose_cfg(n, x.element_size())
    else:
        block, num_warps = 1024, 4
    grid = (min(triton.cdiv(n, block), _FLAT_GRID_CAP),)
    with torch_device_fn.device(x.device):
        _clamp_min_bwd_flat_kernel[grid](
            g,
            x,
            out,
            n,
            min_value,
            max_value,
            BLOCK=block,
            EVEN=n % block == 0,
            OFF64=n >= _FLAT_MAX_ELEMS,
            HAS_MAX=True,
            num_warps=num_warps,
        )
    return out
