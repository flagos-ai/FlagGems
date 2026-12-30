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
"""Zero-gradient helper for the in-place ``ge_`` backward on Kunlunxin.

The generic ``comparison_backward`` kernel launches one masked 1024-lane
program per block and writes both gradients with independent masks.  On XPU
that leaves 1024x1024 gradients far below the fill bandwidth (~59 us vs ~9 us
native for tensor backward) and its combined two-mask store skips ``DY``
entirely when ``NX`` is zero (e.g. an empty receiver with a 3-element
broadcast operand).  This backend version launches a dtype-sized 32 KiB tile
with the vendor dtype-convert codegen option, drops the mask when the tile
divides the numel, and shares one launch for equal-shaped same-dtype
gradients.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.kernel_utils import PreparedLaunch

_TILE_BYTES = 32768
_MAX_BLOCK = 32768
_PLANS = {}
_PLANS_MAX = 512

logger = logging.getLogger(__name__)


@triton.jit
def _zero_one_kernel(
    out_ptr,
    numel,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    I64: tl.constexpr,
):
    pid = tl.program_id(0)
    if I64:
        pid = pid.to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    zeros = tl.zeros([BLOCK], dtype=out_ptr.dtype.element_ty)
    if EVEN:
        tl.store(out_ptr + offs, zeros)
    else:
        tl.store(out_ptr + offs, zeros, mask=offs < numel)


@triton.jit
def _zero_two_kernel(
    out_a,
    out_b,
    numel,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    I64: tl.constexpr,
):
    pid = tl.program_id(0)
    if I64:
        pid = pid.to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    zeros = tl.zeros([BLOCK], dtype=out_a.dtype.element_ty)
    if EVEN:
        tl.store(out_a + offs, zeros)
        tl.store(out_b + offs, zeros)
    else:
        mask = offs < numel
        tl.store(out_a + offs, zeros, mask=mask)
        tl.store(out_b + offs, zeros, mask=mask)


def _make_plan(kind, device, dtype, numel):
    elem_size = torch.empty((), dtype=dtype).element_size()
    block = _TILE_BYTES // elem_size
    cap = max(1024, triton.next_power_of_2(numel))
    if block > cap:
        block = cap
    if block > _MAX_BLOCK:
        block = _MAX_BLOCK
    even = numel % block == 0
    i64 = numel >= 2**31
    kernel = _zero_two_kernel if kind == 2 else _zero_one_kernel
    return PreparedLaunch(
        kernel,
        triton.cdiv(numel, block),
        (numel, block, even, i64),
        {"isCloseDtypeConvert": True},
    )


def _launch_one(tensor, numel):
    key = (1, tensor.device, tensor.dtype, numel)
    plan = _PLANS.get(key)
    if plan is None:
        plan = _make_plan(1, tensor.device, tensor.dtype, numel)
        if len(_PLANS) < _PLANS_MAX:
            _PLANS[key] = plan
    plan(tensor)


def _launch_two(out_a, out_b, numel):
    key = (2, out_a.device, out_a.dtype, numel)
    plan = _PLANS.get(key)
    if plan is None:
        plan = _make_plan(2, out_a.device, out_a.dtype, numel)
        if len(_PLANS) < _PLANS_MAX:
            _PLANS[key] = plan
    plan(out_a, out_b)


def ge_backward_(grad_output, other_shape=None, *, other_dtype=None, need_self=True):
    """Return zero gradients for ``ge_()``; a broadcast operand keeps its shape."""
    logger.debug("GEMS_KUNLUNXIN GE_BACKWARD_")
    device = grad_output.device
    dx = (
        torch.empty_like(grad_output, memory_format=torch.contiguous_format)
        if need_self
        else None
    )
    dy = None
    if other_shape is not None:
        dy = torch.empty(
            other_shape, device=device, dtype=other_dtype or grad_output.dtype
        )
    nx = 0 if dx is None else dx.numel()
    ny = 0 if dy is None else dy.numel()
    if nx or ny:
        with torch_device_fn.device(device):
            if nx and ny and nx == ny and dx.dtype == dy.dtype:
                _launch_two(dx, dy, nx)
            else:
                if nx:
                    _launch_one(dx, nx)
                if ny:
                    _launch_one(dy, ny)
    return dx, dy
