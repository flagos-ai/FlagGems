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
"""Kunlunxin (XPU) override of the ``clamp_max`` VJP.

There is no ``aten::clamp_max_backward`` operator, so this module is not
registered with the dispatcher: it is reached only from
``ClampMaxFunction.backward`` in ``_kunlunxin/ops/clamp.py``.

The generic kernel builds the keep-mask with ``tl.where(x <= max_value, g,
0.0)``. On the P800/FlagTree lowering that float comparison (and every boolean
select, integer bit operation or transcendental applied per lane) is emitted
as a scalar loop: copying 16.7M fp16 elements takes 0.067 ms, the same two
loads plus ``add`` take 0.078 ms, but the comparison alone costs ~0.43 ms.
A plain min/max/multiply chain stays vectorized, so the mask below is built
with float arithmetic only:

* ``q = x - bound`` (bound pre-rounded to the element dtype, as ATen does);
* ``h = max(q, 0)`` is 0 for ``x <= bound`` and positive for ``x > bound``;
* ``min(h * B^3, 1)`` is the 0/1 "x > bound" step. Three staged ``1e19``
  factors reach 1 for every positive float32 ``q`` including the smallest
  subnormal; one factor silently underflows for tiny differences;
* NaN must drop the gradient (ATen's predicate is false for NaN) while
  ``-inf`` must keep it. min/max return the non-NaN operand when NaN
  propagation is disabled, so ``u * v - q`` with ``u = min(q, 1)`` and
  ``v = max(q, 1)`` is 0 for finite ``q`` and NaN for NaN/+-inf, and
  ``u - v`` is negative/infinite exactly for the infinities. Combining them
  isolates NaN without a comparison:
  ``max(min(u * v - q, 1) + min(u - v, 1), 0)``.

Measured on 16.7M elements (P800): 0.100 ms fp16, 0.116 ms fp32, 0.121 ms bf16
versus 0.50-0.72 ms for comparison/select based variants and 2.1 ms for the
generic int64-offset kernel. Large tensors use the vendor pointwise auto-grid
geometry (12 CTAs, one next_pow2(ceil(n / 12)) contiguous masked tile each,
16 warps, unroll 8): bf16 only reaches the stream ceiling with exactly that
launch shape, and it is also the best measured geometry for fp16/fp32.
"""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

# Large-tensor launch geometry (see module docstring). Below the threshold the
# huge per-CTA tile wastes work on small inputs, so a plain 1-D tile is used.
_VENDOR_CTAS = 12
_VENDOR_MIN_ELEMS = 1 << 13
_VENDOR_OPTS = {"buffer_size_limit": 4096, "unroll_num": 8}
_SMALL_BLOCK = 4096
_MAX_WARPS = 8
# Above int32 indexing range the fast kernel cannot address the tensor.
_INT32_MAX = 2**31


@triton.jit
def _clamp_max_bwd_kernel(
    grad_ptr,
    self_ptr,
    out_ptr,
    n_elements,
    bound,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    g = tl.load(grad_ptr + offs, mask=mask)
    x = tl.load(self_ptr + offs, mask=mask)
    q = x.to(tl.float32) - bound
    h = tl.maximum(q, 0.0)
    drop = tl.minimum(((h * 1e19) * 1e19) * 1e19, 1.0)
    u = tl.minimum(q, 1.0)
    v = tl.maximum(q, 1.0)
    # min/max do not propagate NaN, so this is 1 for NaN, 0 for finite/+-inf.
    nan_only = tl.maximum(tl.minimum(u * v - q, 1.0) + tl.minimum(u - v, 1.0), 0.0)
    keep = (1.0 - tl.maximum(drop, nan_only)).to(x.dtype)
    tl.store(out_ptr + offs, g * keep, mask=mask)


def _next_pow2(value):
    if value <= 1:
        return 1
    return 1 << (value - 1).bit_length()


def clamp_max_backward(grad_output, self, max_value, bound=None):
    """Gradient of ``clamp_max`` w.r.t. its input.

    Returns ``grad_output`` where ``self <= max_value`` and zero elsewhere
    (NaN inputs included), matching ATen's VJP. ``bound`` may carry the
    already dtype-rounded scalar from the forward to avoid a host-side
    conversion on every backward call.
    """
    logger.debug("GEMS_KUNLUNXIN CLAMP_MAX_BACKWARD")
    # Both inputs are read as a flat contiguous run; an expanded or permuted
    # upstream gradient (the common case for broadcast backward) would
    # otherwise be indexed linearly and silently produce wrong values.
    g = grad_output if grad_output.is_contiguous() else grad_output.contiguous()
    x = self if self.is_contiguous() else self.contiguous()
    n = x.numel()
    if n == 0:
        return torch.empty_like(x, memory_format=torch.contiguous_format)
    if bound is None:
        # The forward converts the Scalar to ``self.dtype``, so the VJP
        # predicate is evaluated against the rounded value.
        bound = torch.tensor(max_value, dtype=x.dtype).item()
    if n >= _INT32_MAX or not x.is_floating_point() or math.isinf(bound):
        # Out of the fast kernel's addressing/arithmetic range, or an infinite
        # bound: the fast mask derives its NaN guard from q = x - bound, which
        # is NaN for x == bound == +-inf and would wrongly drop the gradient at
        # that inclusive boundary. Defer to the portable implementation.
        from flag_gems.ops.clamp_max_backward import (
            clamp_max_backward as generic_clamp_max_backward,
        )

        return generic_clamp_max_backward(grad_output, self, max_value)
    out = torch.empty_like(x)
    with torch_device_fn.device(x.device):
        if n >= _VENDOR_MIN_ELEMS:
            _clamp_max_bwd_kernel[(_VENDOR_CTAS, 1, 1)](
                g,
                x,
                out,
                n,
                bound,
                BLOCK=_next_pow2(triton.cdiv(n, _VENDOR_CTAS)),
                num_warps=16,
                **_VENDOR_OPTS,
            )
        else:
            block = min(_next_pow2(n), _SMALL_BLOCK)
            _clamp_max_bwd_kernel[(triton.cdiv(n, block),)](
                g,
                x,
                out,
                n,
                bound,
                BLOCK=block,
                num_warps=min(_MAX_WARPS, max(1, block // 32)),
            )
    return out
