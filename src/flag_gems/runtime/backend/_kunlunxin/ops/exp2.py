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

from flag_gems.utils import triton_lang_extension as ext

from ..utils.bf16_fast_store import bf16_fast_store
from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

# Direct 1-D kernel for contiguous fp16/bf16/fp32 tensors. The pointwise
# codegen always emits a runtime tail mask plus a per-program stride chain,
# which costs ~2x on the half-dtype large shapes; a lean kernel with an
# unmasked variant (power-of-two divisible sizes -> block DMA) avoids that.
# Geometry and launch options mirror the tuned sibling direct kernels
# (acos.py / arcsin.py). `tl.exp2` is mis-lowered to the natural exponential
# on this backend and the libdevice exp2f extern has no XPU3 device symbol in
# the CI FlagTree build, so 2**x is computed as exp(x * ln 2) with the core
# `tl.exp` (same math as the generic and special_exp2 kernels).
_FAST_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
UNROLL_NUM = 8
BUFFER_SIZE_LIMIT = 8192
IS_CLOSE_MEMORY_ASYNC = False


def _pick_block(n_elements):
    if n_elements >= (1 << 24) and n_elements % 131072 == 0:
        return 131072, 8, False
    if n_elements >= (1 << 19) and n_elements % 32768 == 0:
        return 32768, 8, False
    if n_elements >= (1 << 14) and n_elements % 8192 == 0:
        return 8192, 8, False
    if n_elements <= 16384:
        return 2048, 4, True
    if n_elements % 16384 == 0:
        return 16384, 8, False
    return 16384, 8, True


@triton.jit
def _exp2_body(x):
    return tl.exp(x * 0.6931471805599453)


@triton.jit
def exp2_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    x = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    r = _exp2_body(x)
    tl.store(out_ptr + offset, r.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def exp2_kernel_unmasked(
    x_ptr,
    out_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offset).to(tl.float32)
    r = _exp2_body(x)
    tl.store(out_ptr + offset, r.to(out_ptr.dtype.element_ty))


def _launch(x, out, unroll_num=UNROLL_NUM):
    n_elements = x.numel()
    if n_elements == 0:
        return
    block_size, num_warps, masked = _pick_block(n_elements)
    fast_dtype = out.dtype if n_elements >= (1 << 16) else torch.float32
    with bf16_fast_store(fast_dtype):
        if masked:
            grid = (triton.cdiv(n_elements, block_size),)
            exp2_kernel[grid](
                x,
                out,
                n_elements,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
                unroll_num=unroll_num,
                buffer_size_limit=BUFFER_SIZE_LIMIT,
                isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
            )
        else:
            grid = (n_elements // block_size,)
            exp2_kernel_unmasked[grid](
                x,
                out,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
                unroll_num=unroll_num,
                buffer_size_limit=BUFFER_SIZE_LIMIT,
                isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
            )


def _maybe_sdnn_16bit(x):
    """Large contiguous 16-bit tensors use the SDNN activation-table path.

    Reuses the already qualified special_exp2 implementation (same math and
    tolerance class); returns None when the path is unavailable or fails so
    the caller can fall back to the direct bigcore kernel.
    """
    if x.dtype not in (torch.float16, torch.bfloat16):
        return None
    if not x.is_contiguous():
        return None
    from .special_exp2 import _SDNN_AVAILABLE, _SDNN_MIN_NUMEL, _special_exp2_sdnn

    if not _SDNN_AVAILABLE or x.numel() < _SDNN_MIN_NUMEL:
        return None
    return _special_exp2_sdnn(x, x.numel())


def _maybe_large_fp32(x):
    """Large contiguous fp32 tensors use the deep-unroll pointwise config.

    Reuses the qualified special_exp2 large-fp32 tile (12-CTA monolithic,
    unroll_num=128); returns None when the tensor is outside its window so the
    caller can fall back to the direct kernel.
    """
    if x.dtype is not torch.float32:
        return None
    if not x.is_contiguous():
        return None
    from .special_exp2 import _LARGE_FP32_MIN_NUMEL, _special_exp2_func_large_fp32

    if x.numel() < _LARGE_FP32_MIN_NUMEL:
        return None
    return _special_exp2_func_large_fp32(x)


config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    unroll_num=4,
)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")], config=config_)
@triton.jit
def exp2_func(x):
    LN2 = 0.69314718056
    return tl.exp(x.to(tl.float32) * LN2)


def exp2(A):
    logger.debug("GEMS_KUNLUNXIN EXP2")
    if A.dtype not in _FAST_DTYPES:
        return exp2_func(A)
    x = A if A.is_contiguous() else A.contiguous()
    if x.numel() == 0:
        return torch.empty_like(x)
    sdnn_out = _maybe_sdnn_16bit(x)
    if sdnn_out is not None:
        return sdnn_out
    large_fp32_out = _maybe_large_fp32(x)
    if large_fp32_out is not None:
        return large_fp32_out
    out = torch.empty_like(x)
    _launch(x, out)
    return out


def exp2_(A):
    logger.debug("GEMS_KUNLUNXIN EXP2_")
    return exp2_func(A, out0=A)
