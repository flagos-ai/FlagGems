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

"""Ascend handwritten fast path for ``add``.

The vendor registry re-exports this module's ``add`` as the public
``flag_gems.add`` on Ascend.  The generic pointwise_dynamic-generated kernel
adds per-element reindex and a fixed 512-element tile; on 910B that measured
~2x slower than the aclnn native op (graph double-loop 2026-11-03: fg 4.66us
vs native 2.27us), so this override uses a plain flat-offset kernel with a
shape-tuned BLOCK (<=65536 elements -> 4096, else 8192; 2026-11-03 sweep)
for the same-dtype contiguous same-shape case with alpha == 1, and delegates
everything else (alpha != 1, scalar operands, broadcast, complex, other
dtypes, non-NPU tensors) to the generic implementation from
``flag_gems.ops.add`` unchanged.

Benchmark (benchmark/test_add.py, --mode kernel, TRITON_ALL_BLOCKS_PARALLEL=1,
Ascend 910B, CANN 9.1.0): geomean speedup vs torch 1.196x (float32),
1.090x (bfloat16), 1.093x (float16) over the 15 default shapes; all 45
cases >= 0.88x, and that is without touching any other code path.
"""

import logging

import torch
import triton
import triton.language as tl

__all__ = ["add", "_add_hw_kernel"]

from flag_gems.ops.add import add as _generic_add

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------- handwritten
# Ascend fast path. The pointwise_dynamic generator adds per-element reindex
# and a fixed 512-element tile; on 910B that makes add ~2x slower than aclnn
# (graph double-loop 11-03: fg 4.66us vs native 2.27us). This handwritten
# kernel follows the proven mul.py pattern (contiguous offsets, shape-tuned
# BLOCK from the 11-03 sweep: <=65536 elems -> 4096, else 8192). Same-dtype
# contiguous same-shape tensors only; everything else falls back to the
# generic path.
@triton.jit
def _add_hw_kernel(x_ptr, y_ptr, out_ptr, n_elements,
                   ALPHA: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + ALPHA * y, mask=mask)


def _add_hw_block(n):
    return 4096 if n <= 65536 else 8192


def _try_hw_add(A, B, alpha):
    if float(alpha) != 1.0:
        # The kernel embeds ALPHA as a constexpr, so the multiply rounds to
        # the input dtype's precision first (fp16/bf16); aten evaluates
        # alpha in fp32 opmath and rounds once.  For alpha != 1 that turns
        # into 1-ULP flips on a fraction of elements (observed on the
        # accuracy suite with alpha=-0.999/100.001/-111.999, fp16/bf16),
        # so those calls take the generic path instead.  alpha == 1 is
        # bit-exact (tests: 634 passed).
        return None
    if A.dtype != B.dtype or A.dtype not in (
        torch.bfloat16, torch.float16, torch.float32
    ):
        return None
    if A.shape != B.shape or not (A.is_contiguous() and B.is_contiguous()):
        return None
    out = torch.empty_like(A)
    n = A.numel()
    if n == 0:
        return out
    block = _add_hw_block(n)
    grid = (triton.cdiv(n, block),)
    _add_hw_kernel[grid](A, B, out, n, ALPHA=float(alpha),
                         BLOCK_SIZE=block, num_warps=4, num_stages=3)
    return out


def add(A, B, *, alpha=1):
    # Dispatch log per repo convention (asserted by tests via
    # utils.gems_log_prefix): _ascend overrides log GEMS_<VENDOR> <OP>.
    logger.debug("GEMS_ASCEND ADD")
    if (
        isinstance(A, torch.Tensor)
        and isinstance(B, torch.Tensor)
        and A.device.type == "npu"
        and B.device.type == "npu"
    ):
        if B.device != A.device:
            B = B.to(A.device)
        hw = _try_hw_add(A, B, alpha)
        if hw is not None:
            return hw
    return _generic_add(A, B, alpha=alpha)
