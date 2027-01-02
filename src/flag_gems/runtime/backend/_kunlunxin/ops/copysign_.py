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
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from flag_gems.ops.copysign_ import copysign_ as _generic_copysign_
from flag_gems.utils import libentry

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

_INT_VIEW = {2: torch.int16, 4: torch.int32, 8: torch.int64}
_FAST_DTYPES = {torch.float16, torch.bfloat16, torch.float32}

config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=2048,
    isCloseVectorization=True,
    kunlunAutoGrid=True,
    unroll_num=8,
)


@triton.jit
def _sign_f32(a, b):
    # Same-width fp32 -> int32 bitcast only; u16 bitcasts trip
    # TritonXPUDtypeConvert on this backend.
    af = tl.abs(a.to(tl.float32))
    bneg = b.to(tl.float32).to(tl.int32, bitcast=True) < 0
    return tl.where(bneg, -af, af)


@pointwise_dynamic(
    is_tensor=[True, True],
    promotion_methods=[(0, 1, "DEFAULT")],
    config=config_,
)
@triton.jit
def copysign_inplace_func(input, other):
    return _sign_f32(input, other).to(input.dtype)


@pointwise_dynamic(
    is_tensor=[True, False],
    promotion_methods=[(0, 1, "DEFAULT")],
    config=config_,
)
@triton.jit
def copysign_inplace_func_scalar(input, other):
    # Python scalar `other`; -0.0 is negative through its sign bit.
    return _sign_f32(input, other).to(input.dtype)


@libentry()
@triton.jit(do_not_specialize=["num_tasks"])
def _copysign_inplace_kernel(
    A,
    B,
    num_tasks,
    TILE: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,
    ONE_TILE: tl.constexpr,
):
    ity = A.type.element_ty
    num_bits: tl.constexpr = ity.primitive_bitwidth
    sign_mask: tl.constexpr = -(1 << (num_bits - 1))
    clear_mask: tl.constexpr = (1 << (num_bits - 1)) - 1

    pid = tl.program_id(0)
    if ONE_TILE:
        tid = pid * TILE + tl.arange(0, TILE)
        mask = tid < num_tasks
        a_bits = tl.load(A + tid, mask=mask)
        b_bits = tl.load(B + tid, mask=mask)
        out_bits = (a_bits & clear_mask) | (b_bits & sign_mask)
        tl.store(A + tid, out_bits, mask=mask)
    else:
        num_ctas = tl.num_programs(0)
        for j in range(0, TILES_PER_CTA):
            tile_id = pid + j * num_ctas
            tid = tile_id * TILE + tl.arange(0, TILE)
            mask = tid < num_tasks
            a_bits = tl.load(A + tid, mask=mask)
            b_bits = tl.load(B + tid, mask=mask)
            out_bits = (a_bits & clear_mask) | (b_bits & sign_mask)
            tl.store(A + tid, out_bits, mask=mask)


def _copysign_run(input, other):
    num_tasks = input.numel()
    if num_tasks == 0:
        return input
    ity = _INT_VIEW[input.element_size()]
    a = input.view(ity)
    b = (
        other.view(ity)
        if other.dtype == input.dtype
        else other.to(input.dtype).view(ity)
    )
    num_ctas = 12
    num_tiles = num_ctas
    tile = triton.next_power_of_2(triton.cdiv(num_tasks, num_tiles))
    tiles_per_cta = triton.cdiv(num_tiles, num_ctas)
    _copysign_inplace_kernel[(num_ctas, 1, 1)](
        a,
        b,
        num_tasks,
        TILE=tile,
        TILES_PER_CTA=tiles_per_cta,
        ONE_TILE=tiles_per_cta == 1,
    )
    return input


def copysign_(input, other):
    """In-place copysign specialized for XPU: integer sign-bit kernel."""
    logger.debug("GEMS_KUNLUNXIN COPYSIGN_")
    if input.dtype not in _FAST_DTYPES:
        # fp64/integral in-place: keep the generic contract (integral raises).
        return _generic_copysign_(input, other)
    if (
        isinstance(other, torch.Tensor)
        and other.shape == input.shape
        and input.is_contiguous()
        and other.is_contiguous()
    ):
        return _copysign_run(input, other)

    # Scalar / broadcast / non-contiguous operand: pointwise fallback with the
    # same KLX-safe fp32 sign test. The fixed-CTA kernel can only index
    # identical flat shapes.
    if isinstance(other, torch.Tensor):
        oth = other if other.dtype == input.dtype else other.to(input.dtype)
        copysign_inplace_func(input, oth, out0=input)
    else:
        copysign_inplace_func_scalar(input, other, out0=input)
    return input
