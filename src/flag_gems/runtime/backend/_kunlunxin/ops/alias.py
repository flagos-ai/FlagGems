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

"""Kunlunxin (XPU) alias / alias_backward.

``aten::alias`` is a differentiable view, so its backward materializes the
gradient.  The generic implementation does that with ``pointwise_dynamic``,
whose XPU geometry hands each program a whole multi-megabyte tile.  A tile that
large does not fit local memory and spills: a 4096x4096 fp16 copy measured
40.1 ms against 0.034 ms for ``aten::clone`` (0.001x).  A copy is a pure move,
so the tile/TMA path already used for ``alias_copy`` is the right engine here:
the same tensor moves in 0.037 ms, level with ``aten::clone``, and a 64x64 copy
stays at the event-timer floor (0.0051 ms vs 0.0052 ms).

Layouts the tile path cannot express go back to the generic pointwise kernel,
which keeps its strided/masked semantics; contiguous sizes whose run is not a
whole number of tiles take a flat masked copy instead.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.alias import alias_backward as _generic_alias_backward
from flag_gems.runtime import torch_device_fn

from ..utils.tle_copy import _TL_DTYPE, CORE_NUM, LM_BYTES_PER_CORE, tle_dma_available

logger = logging.getLogger(__name__)

try:
    import triton.experimental.tle.language as tle
    from triton.tools.tensor_descriptor import TensorDescriptor

    _HAS_TLE = hasattr(tle, "gpu") and all(
        hasattr(tle.gpu, attr) for attr in ("alloc", "lmem", "copy")
    )
except ImportError:  # triton without the XPU tile-language extension
    _HAS_TLE = False

# Below this a move is dominated by launch latency, and the flat masked copy
# is just as fast as a one-program tile.
_TILE_MIN_ELEMS = 65536
# Elements per flat-copy program. 16384 is where the XPU copy kernel saturates;
# larger tiles measure the same.
_FLAT_BLOCK = 16384


@triton.jit
def alias_backward_kernel(src_desc, dst_desc, BLOCK: tl.constexpr, DTYPE: tl.constexpr):
    """Contiguous same-dtype copy: one TMA tile through local memory."""
    pid = tl.program_id(0)
    buf = tle.gpu.alloc([BLOCK], dtype=DTYPE, layout=None, scope=tle.gpu.lmem)
    tle.gpu.copy(src_desc, buf, [BLOCK], [pid * BLOCK])
    tle.gpu.copy(buf, dst_desc, [BLOCK], [pid * BLOCK])


@triton.jit
def alias_backward_flat_kernel(
    src_ptr, dst_ptr, n_elements, BLOCK: tl.constexpr, NEGATE: tl.constexpr
):
    pid = tl.program_id(0)
    offsets = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    value = tl.load(src_ptr + offsets, mask=mask)
    if NEGATE:
        value = -value
    tl.store(dst_ptr + offsets, value, mask=mask)


def _tile_block(x: torch.Tensor, out: torch.Tensor):
    """Elements per TMA tile, or None when the tile path cannot serve the copy.

    The descriptor has no tail clamp on this backend: a block that does not
    divide the run, or that is larger than it, overruns the allocation and
    faults the device. Keep the exact-multiple case only.
    """
    if not _HAS_TLE or not tle_dma_available():
        return None
    if x.dtype not in _TL_DTYPE or not x.is_contiguous():
        return None
    n = x.numel()
    if n < _TILE_MIN_ELEMS:
        return None
    # The TMA descriptor needs a 16-byte aligned base on both sides.
    if x.data_ptr() % 16 or out.data_ptr() % 16:
        return None
    block = LM_BYTES_PER_CORE // x.element_size() * CORE_NUM
    block = min(block, triton.next_power_of_2(n))
    if block <= 0 or n % block:
        return None
    return block


def alias_backward(grad_output):
    """Materialize the alias input gradient as a fresh contiguous tensor."""
    logger.debug("GEMS_KUNLUNXIN ALIAS_BACKWARD")
    out = torch.empty(
        grad_output.shape, dtype=grad_output.dtype, device=grad_output.device
    )
    n = grad_output.numel()
    if n == 0:
        return out
    with torch_device_fn.device(grad_output.device):
        negative = grad_output.is_neg()
        block = None if negative else _tile_block(grad_output, out)
        if block is not None:
            alias_backward_kernel[(n // block,)](
                TensorDescriptor.from_tensor(grad_output.view(-1), [block]),
                TensorDescriptor.from_tensor(out.view(-1), [block]),
                block,
                _TL_DTYPE[grad_output.dtype],
            )
            return out
        if grad_output.is_contiguous() and grad_output.dtype in _TL_DTYPE:
            flat_block = min(_FLAT_BLOCK, triton.next_power_of_2(n))
            alias_backward_flat_kernel[(triton.cdiv(n, flat_block),)](
                grad_output.view(-1), out.view(-1), n, BLOCK=flat_block, NEGATE=negative
            )
            return out
    return _generic_alias_backward(grad_output.resolve_neg())


class AliasFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, self):
        # Returning an input from a custom Function creates the same
        # differentiable aliasing view as aten::alias without moving any data.
        return self

    @staticmethod
    def backward(ctx, grad_output):
        return alias_backward(grad_output)


def alias(self):
    logger.debug("GEMS_KUNLUNXIN ALIAS")
    if torch.is_grad_enabled() and self.requires_grad:
        return AliasFunction.apply(self)
    # aten::alias returns a distinct view object even when autograd is disabled.
    return self.as_strided(self.shape, self.stride(), self.storage_offset())
