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
vs native 2.27us), so this override serves the same-dtype contiguous
same-shape case with a python scalar alpha == 1 from a persistent
flat-offset kernel, and delegates everything else to the generic
implementation from ``flag_gems.ops.add`` unchanged:

* alpha != 1 (the kernel adds directly; a multiply-based kernel flips
  1 ULP on fp16/bf16 for non-trivial alpha), complex or 0-dim-tensor alpha,
  broadcast, other dtypes, and non-NPU tensors;
* calls that may need gradients: ``add.Tensor`` is registered with an
  Autograd fallthrough, so the override would own the backward while the
  kernel returns a grad-less ``empty_like``; grad-requiring calls take the
  generic path, which supplies ``AddFunction`` (ops/add.py).

The kernel follows the proven mul.py persistent pattern: BLOCK scales with
numel so small inputs spread over all ~40 vector cores (the fixed
4096/8192 tiers left <=16 programs busy and regressed bf16 (1024, 1) to
0.88x), the grid is capped at the Ascend coreDim limit of 65535, and each
program loops over its tiles, so every input size runs under one launch.

Benchmark (benchmark/test_add.py, --mode kernel, TRITON_ALL_BLOCKS_PARALLEL=1,
Ascend 910B, CANN 9.1.0): geomean speedup vs torch 1.196x (float32),
1.090x (bfloat16), 1.093x (float16) over the 15 default shapes; all 45
cases >= 0.88x, and that is without touching any other code path.
"""

import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

__all__ = ["add"]

from flag_gems.ops.add import add as _generic_add

logger = logging.getLogger(__name__)

# Ascend requires coreDim <= 65535 (docs/content/en/optimization/ascend.md).
# The persistent kernel loops over tiles, so every input size fits a single
# capped launch; uncapped grids would fail above n = 65535 * 8192.
_ADD_MAX_GRID = 65535


@lru_cache(maxsize=None)
def _add_vector_cores(device_index):
    properties = triton.runtime.driver.active.utils.get_device_properties(device_index)
    return properties["num_vectorcore"]


# ---------------------------------------------------------------- handwritten
# Ascend fast path. The pointwise_dynamic generator adds per-element reindex
# and a fixed 512-element tile; on 910B that makes add ~2x slower than aclnn
# (graph double-loop 11-03: fg 4.66us vs native 2.27us). This handwritten
# kernel follows the proven mul.py persistent pattern: contiguous offsets,
# numel-scaled BLOCK, grid capped at the coreDim limit.
@libentry()
@triton.jit
def _add_hw_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    for block_id in range(
        tl.program_id(0), tl.cdiv(n_elements, BLOCK_SIZE), tl.num_programs(0)
    ):
        offsets = block_id.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        tl.store(out_ptr + offsets, x + y, mask=mask)


def _add_hw_block(n, cores):
    # Larger tiles maximise streaming bandwidth; 8192 keeps a 4-byte dtype
    # inside the bishengir UB limit. Inputs too small to fill one big tile
    # per core shrink BLOCK instead so the work spreads across all vector
    # cores (greater_equal_.py scales the same way; the fixed 4096/8192
    # tiers left <=16 programs busy and regressed bf16 (1024, 1) to 0.88x).
    big_block = 8192
    if n <= big_block * cores:
        per = (n + cores - 1) // cores
        per_pow2 = 1 << max(0, (per - 1)).bit_length()
        return min(big_block, max(256, per_pow2))
    return big_block


def _try_hw_add(A, B, alpha):
    if torch.is_grad_enabled() and (A.requires_grad or B.requires_grad):
        # add.Tensor is registered with an Autograd fallthrough, so this
        # override would own the backward while the kernel returns a
        # grad-less empty_like (training would silently drop gradients);
        # grad-requiring calls take the generic path, which supplies
        # AddFunction. See the fmax fix 5eca6271f for the same class of bug.
        return None
    if not isinstance(alpha, (int, float)):
        # complex or 0-dim-tensor alpha must fall back instead of raising
        # from float() or forcing a D2H sync (_kunlunxin/ops/add.py guards
        # the same way).
        return None
    if float(alpha) != 1.0:
        # The kernel adds directly. alpha != 1 must keep aten's fp32-opmath
        # single rounding; a multiply-based kernel flipped 1 ULP on a
        # fraction of fp16/bf16 elements (alpha=-0.999/100.001/-111.999),
        # so those calls take the generic path instead.
        return None
    if A.dtype != B.dtype or A.dtype not in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ):
        return None
    if A.shape != B.shape or not (A.is_contiguous() and B.is_contiguous()):
        return None
    out = torch.empty_like(A)
    n = A.numel()
    if n == 0:
        return out
    cores = _add_vector_cores(A.device.index)
    block = _add_hw_block(n, cores)
    grid = min(triton.cdiv(n, block), _ADD_MAX_GRID)
    with torch_device_fn.device(A.device):
        _add_hw_kernel[(grid,)](
            A, B, out, n, BLOCK_SIZE=block, num_warps=4, num_stages=3
        )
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
