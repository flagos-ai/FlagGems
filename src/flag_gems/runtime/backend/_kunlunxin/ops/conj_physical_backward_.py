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

from flag_gems.ops.conj_physical_backward_ import (
    conj_physical_backward_ as _generic_conj_physical_backward,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def conj_physical_backward__kernel(
    in_ptr, out_ptr, n_real_elements, BLOCK_SIZE: tl.constexpr, EVEN: tl.constexpr
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if EVEN:
        x = tl.load(in_ptr + offsets)
        # even offsets are real parts (kept), odd offsets are imag parts (negated)
        y = tl.where((offsets & 1) == 1, -x, x)
        tl.store(out_ptr + offsets, y)
    else:
        mask = offsets < n_real_elements
        x = tl.load(in_ptr + offsets, mask=mask)
        # even offsets are real parts (kept), odd offsets are imag parts (negated)
        y = tl.where((offsets & 1) == 1, -x, x)
        tl.store(out_ptr + offsets, y, mask=mask)


def conj_physical_backward_(grad_output, self):
    """Gradient of ``conj_physical``: ``conj(grad_output)``.

    ``conj_physical`` is its own derivative, so the VJP is a pure element-wise
    physical conjugation of the upstream gradient.  A dense complex buffer is
    visited as a flat interleaved (re, im, ...) lane stream: keep the even lanes
    and negate the odd ones.  Lazy conjugate/negative bits, real dtypes and
    exotic layouts keep the generic implementation, which already handles them.
    """
    logger.debug("GEMS_KUNLUNXIN CONJ_PHYSICAL_BACKWARD_")
    g = grad_output
    if not g.is_complex() or g.is_conj() or g.is_neg() or not g.is_contiguous():
        return _generic_conj_physical_backward(grad_output, self)

    n_elem = g.numel()
    out = torch.empty_like(g)
    if n_elem == 0:
        return out

    # view complex64/128 as a flat float32/64 buffer of 2 * numel elements
    lane_dtype = torch.float32 if g.dtype == torch.complex64 else torch.float64
    src = g.view(lane_dtype)
    dst = out.view(lane_dtype)
    n = n_elem * 2

    BLOCK_SIZE = 8192
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    with torch_device_fn.device(g.device):
        conj_physical_backward__kernel[grid](
            src,
            dst,
            n,
            BLOCK_SIZE=BLOCK_SIZE,
            EVEN=(n % BLOCK_SIZE) == 0,
            num_warps=8,
        )

    return out
