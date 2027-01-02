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

from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)

# Store-only generation kernel: the whole value is exp(idx * a + b) with the
# base/log arithmetic folded on the host, so each lane does one fma and one
# exp.  The previous chained exponent/base expression, int64 program index and
# 256-lane tile ran ~15x slower than native on the large benchmark shapes.
#
# The geometry follows the other KLX generation/store kernels: small shapes are
# launch-bound and prefer a narrow tile, large shapes need a wide unmasked tile
# (65536/32 plus the backend unroll/buffer launch options) to saturate the
# store path.  16-bit outputs take a deeper unroll than fp32.
_BLOCK_SMALL = 1024
_WARPS_SMALL = 4
_BLOCK_MED = 4096
_WARPS_MED = 8
_BLOCK_LARGE = 65536
_WARPS_LARGE = 32
_SMALL_MAX = 8192
_MED_MAX = 262144


@libentry()
@triton.jit
def logspace_kernel(
    out_ptr,
    a,
    b,
    steps,
    BLOCK_SIZE: tl.constexpr,
    NEED_MASK: tl.constexpr,
    USE_I64_INDEX: tl.constexpr,
):
    # ext.program_id widens to int64; on this backend the int64 arithmetic and
    # the int64 -> f32 index cast cost ~2x on large shapes.  Keep the wide path
    # only for tensors that cannot be indexed in int32.
    if USE_I64_INDEX:
        pid = ext.program_id(0)
    else:
        pid = tl.program_id(0)
    base_idx = pid * BLOCK_SIZE
    cols = tl.arange(0, BLOCK_SIZE)
    idx = base_idx + cols

    x = idx.to(tl.float32) * a + b
    vals = tl.exp(x).to(out_ptr.dtype.element_ty)

    if NEED_MASK:
        tl.store(out_ptr + idx, vals, mask=idx < steps)
    else:
        tl.store(out_ptr + idx, vals)


def _block_config(steps):
    if steps <= _SMALL_MAX:
        return _BLOCK_SMALL, _WARPS_SMALL
    if steps <= _MED_MAX:
        return _BLOCK_MED, _WARPS_MED
    return _BLOCK_LARGE, _WARPS_LARGE


def logspace(
    start,
    end,
    steps,
    base=10.0,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
) -> torch.Tensor:
    logger.debug("GEMS_KUNLUNXIN LOGSPACE")
    assert steps >= 0, "number of steps must be non-negative"
    out_dtype = dtype if dtype is not None else torch.get_default_dtype()
    out = torch.empty(
        steps,
        dtype=out_dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
    )
    if steps == 0:
        pass
    elif steps == 1:
        if isinstance(start, torch.Tensor):
            start = start.item()
        out = torch.fill(out, base**start)
    else:
        if isinstance(start, torch.Tensor):
            start = start.item()
        if isinstance(end, torch.Tensor):
            end = end.item()
        start = float(start)
        end = float(end)
        step_size = (end - start) / (steps - 1)
        # base ** (start + idx * step_size)
        #   = exp(ln(2) * log2(base) * (start + idx * step_size))
        #   = exp(idx * a + b), with a and b rounded once on the host.
        ln2_log2_base = 0.69314718056 * math.log2(float(base))
        a = step_size * ln2_log2_base
        b = start * ln2_log2_base
        block_size, num_warps = _block_config(steps)
        need_mask = (steps % block_size) != 0
        grid = (triton.cdiv(steps, block_size),)
        logspace_kernel[grid](
            out,
            a,
            b,
            steps,
            BLOCK_SIZE=block_size,
            NEED_MASK=need_mask,
            USE_I64_INDEX=steps > (1 << 31) - 1,
            num_warps=num_warps,
            unroll_num=32 if out.element_size() == 2 else 16,
            buffer_size_limit=8192,
            isCloseMemoryAsync=False,
        )

    return out
