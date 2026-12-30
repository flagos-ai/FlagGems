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
from _kunlunxin.utils.bf16_fast_store import bf16_fast_store

from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)

# arctan(x) = sign(x) * (pi/4 + atan(t)), t = (|x| - 1) / (|x| + 1).
# Written as t = 1 - 2 / (|x| + 1) so that |x| = inf gives t = 1 exactly
# (no inf/inf NaN) and NaN propagates through the arithmetic itself; min/max
# clamps are avoided because propagate_nan is unreliable on this backend.
# atan(t) on [-1, 1] is a degree-13 odd polynomial t * Q(t^2) fitted by least
# squares with Q(1) pinned to pi/4 (max abs error ~1.1e-6, well inside the
# fp32 atol 1e-4 and the fp16/bf16 tolerances).  The sign is applied with a
# select (cheaper than min/max scaling on XPU), and exact +-0 is restored from
# the input with one more select so -0 keeps its sign bit.
#
# Tile policy: 32768-lane tiles for the benchmark-sized multiples of 32768,
# 8192 for the remaining larger tensors, and 2048/4 warps for launch-bound
# small shapes.  Unmasked whenever the size divides the tile (the masked
# memory path costs about 2x on XPU).  bf16 stores use the scoped fast
# f32->bf16 lowering (see _kunlunxin.utils.bf16_fast_store).

_PI4 = tl.constexpr(0.7853981633974483)

_UNROLL_NUM = 8
_BUFFER_SIZE_LIMIT = 8192
_IS_CLOSE_MEMORY_ASYNC = False


def _pick_block(n_elements):
    if n_elements >= 1048576 and n_elements % 32768 == 0:
        return 32768, 8, True
    if n_elements >= 8192 and n_elements % 8192 == 0:
        return 8192, 8, True
    if n_elements <= 65536:
        return 2048, 4, n_elements % 2048 == 0
    return 8192, 8, False


@triton.jit
def _arctan_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if EVEN:
        x = tl.load(x_ptr + offset).to(tl.float32)
    else:
        mask = offset < n_elements
        x = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    a = tl.abs(x)
    t = 1.0 - 2.0 / (a + 1.0)
    t2 = t * t
    q = 0.00782548263669014
    q = q * t2 + -0.03689862787723541
    q = q * t2 + 0.08374155312776566
    q = q * t2 + -0.13480405509471893
    q = q * t2 + 0.19879871606826782
    q = q * t2 + -0.3332637548446655
    q = q * t2 + 0.9999988675117493
    y = t * q + _PI4
    r = tl.where(x < 0.0, -y, y)
    r = tl.where(x == 0.0, x, r)
    if EVEN:
        tl.store(out_ptr + offset, r.to(out_ptr.dtype.element_ty))
    else:
        tl.store(out_ptr + offset, r.to(out_ptr.dtype.element_ty), mask=mask)


def _launch(x, out):
    n_elements = x.numel()
    if n_elements == 0:
        return
    block_size, num_warps, even = _pick_block(n_elements)
    grid = (triton.cdiv(n_elements, block_size),)
    with bf16_fast_store(out.dtype):
        _arctan_kernel[grid](
            x,
            out,
            n_elements,
            BLOCK_SIZE=block_size,
            EVEN=even,
            num_warps=num_warps,
            unroll_num=_UNROLL_NUM,
            buffer_size_limit=_BUFFER_SIZE_LIMIT,
            isCloseMemoryAsync=_IS_CLOSE_MEMORY_ASYNC,
        )


def arctan(A):
    logger.debug("GEMS_KUNLUNXIN ARCTAN")
    if not A.is_contiguous():
        A = A.contiguous()
    if A.dtype.is_floating_point:
        out = torch.empty_like(A)
    else:
        # ATen promotes integer/bool inputs (INT_TO_FLOAT) to float32 output.
        out = torch.empty(A.shape, dtype=torch.float32, device=A.device)
    _launch(A, out)
    return out


def arctan_(A):
    logger.debug("GEMS_KUNLUNXIN ARCTAN_")
    # ATen rejects in-place arctan on integer and bool inputs (the float result
    # cannot be cast back into the buffer); mirror that instead of silently
    # truncating.
    if not A.dtype.is_floating_point:
        raise RuntimeError(
            "result type Float can't be cast to the desired output type " f"{A.dtype}"
        )
    if A.is_contiguous():
        _launch(A, A)
        # A raw kernel launch does not touch the version counter; bump it once
        # like the ATen in-place contract so saved-tensor mutations are seen.
        if not A.is_inference():
            torch.autograd.graph.increment_version(A)
        return A
    tmp = A.contiguous()
    _launch(tmp, tmp)
    if A.is_inference():
        A.copy_(tmp)
        return A
    version = A._version
    A.copy_(tmp)
    # Native copy_ bumps the version; a backend copy_ override may not, so
    # make sure the strided receiver is still bumped exactly once.
    if A._version == version:
        torch.autograd.graph.increment_version(A)
    return A
