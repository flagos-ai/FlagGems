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
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig
from torch.autograd.function import once_differentiable
from torch.autograd.graph import increment_version

from flag_gems.ops.celu import check_inplace
from flag_gems.runtime import torch_device_fn

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)


config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    isCloseVectorization=True,  # TODO: Wait LLVM FIX
)


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, "DEFAULT")])
@triton.jit
# celu another way: max(0, x) + alpha * (exp(min(0, x) / alpha) - 1), getting smaller instrs.
def celu_forward_kernel(x, alpha):
    inv_alpha = 1.0 / alpha

    pos_part = tl.maximum(0.0, x)

    neg_part_input = x - pos_part

    return pos_part + alpha * (tl.exp(neg_part_input * inv_alpha) - 1.0)


# ---------------------------------------------------------------------------
# Backward
#
# d/dx celu(x) = 1                          if x > 0
#                exp(x / alpha)             otherwise
# When the in-place variant saves its result instead of the input, the same
# branch can be taken on the saved value (y > 0 iff x > 0) and the negative
# branch rewritten as (y + alpha) / alpha, because
#     y = alpha * (exp(x / alpha) - 1)  =>  exp(x / alpha) = (y + alpha) / alpha.
# Computing from the result avoids a second exp() and is what aten does for
# celu_.
# ---------------------------------------------------------------------------

# Flat 1-D geometry for contiguous inputs (the benchmark path): launch-bound
# tiny sizes want a small tile, memory-bound sizes a fat one.  Same tiers as
# the sibling leaky_relu backward on this backend.
_CELU_FLAT_TIERS = (
    (8192, 1024, 4),
    (65536, 2048, 4),
    (524288, 4096, 8),
    (1 << 20, 32768, 8),
    (None, 32768, 8),
)
# GM2LM in-flight window: 512B per core serialises the DMA chain on XPU;
# 8192B lets the transfers overlap (measured on the leaky_relu backward).
_CELU_BSL = 8192
_CELU_FAT_BLOCK = 65536
_CELU_FAT_MIN_NUMEL = 1 << 22
_CELU_FAST_DTYPES = (torch.float16, torch.float32, torch.bfloat16)


@triton.jit
def _celu_backward_flat_kernel(
    g_ptr,
    x_ptr,
    out_ptr,
    n,
    alpha,
    inv_alpha,
    saved_result,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if NEED_MASK:
        mask = offs < n
        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    else:
        g = tl.load(g_ptr + offs)
        x = tl.load(x_ptr + offs)
    dtype: tl.constexpr = x.dtype
    if dtype == tl.float64:
        xf = x
        gf = g
    else:
        xf = x.to(tl.float32)
        gf = g.to(tl.float32)
    if saved_result != 0:
        neg = gf * ((xf + alpha) * inv_alpha)
    else:
        neg = gf * tl.exp(xf * inv_alpha)
    o = tl.where(xf > 0, gf, neg)
    if NEED_MASK:
        tl.store(out_ptr + offs, o.to(x.dtype), mask=mask)
    else:
        tl.store(out_ptr + offs, o.to(x.dtype))


# General (non-contiguous / expanded-gradient / small-n) fallback.  The
# pointwise_dynamic wrapper generates the strided gather for arbitrary input
# and gradient layouts, including zero strides from an expanded gradient.
@pointwise_dynamic(
    is_tensor=[True, True, False, False],
    promotion_methods=[(0, 1, "DEFAULT")],
    config=config_,
)
@triton.jit
def celu_backward_general_kernel(g, x, alpha, saved_result):
    dtype: tl.constexpr = x.dtype
    if dtype == tl.float64:
        xf = x
        gf = g
    else:
        xf = x.to(tl.float32)
        gf = g.to(tl.float32)
    if saved_result != 0:
        neg = gf * ((xf + alpha) / alpha)
    else:
        neg = gf * tl.exp(xf / alpha)
    return tl.where(xf > 0, gf, neg)


def _celu_backward_general(grad, x, alpha, saved_result):
    return celu_backward_general_kernel(grad, x, alpha, 1 if saved_result else 0)


def _flat_geometry(n, dtype):
    block, warps = 16384, 8
    for hi, b, w in _CELU_FLAT_TIERS:
        if hi is None or n <= hi:
            block, warps = b, w
            break
    if dtype in (torch.float16, torch.bfloat16) and n >= _CELU_FAT_MIN_NUMEL:
        block = _CELU_FAT_BLOCK
    return block, warps, n % block != 0


def _make_celu_gradient(device, dtype, n, alpha, saved_result):
    """Build the backward closure for one forward call.

    Everything the backward needs (tile geometry, alpha, the mode flag) is
    fixed at forward time, so the timed backward path only does the launch
    guards plus one kernel launch.  The compiled launcher is bound once and
    reused: the Triton JIT dispatch costs ~18us per call on XPU, which is most
    of a small tensor's backward time.
    """
    alpha = float(alpha)
    inv_alpha = 1.0 / alpha
    saved_flag = 1 if saved_result else 0
    block, warps, need_mask = _flat_geometry(n, dtype)
    grid = (triton.cdiv(n, block), 1, 1)
    fast_dtype = dtype in _CELU_FAST_DTYPES
    bf16 = dtype is torch.bfloat16
    launch = None

    def gradient(x, grad):
        nonlocal launch
        if (
            not fast_dtype
            or x.dtype is not dtype
            or grad.dtype is not dtype
            or x.shape != grad.shape
            or not x.is_contiguous()
            or not grad.is_contiguous()
            # The flat kernel is fully vectorised; keep unaligned storage on
            # the general path (test inputs use as_strided views).
            or x.data_ptr() % 16
            or grad.data_ptr() % 16
        ):
            return _celu_backward_general(grad, x, alpha, saved_flag)
        out = torch.empty(x.shape, dtype=dtype, device=device)
        if n == 0:
            return out
        if launch is None:
            runtime_args = (grad, x, out, n, alpha, inv_alpha, saved_flag)
            if bf16:
                # The fast f32->bf16 store lowering is a compile-time switch.
                with bf16_fast_store(dtype):
                    compiled = _celu_backward_flat_kernel[grid](
                        *runtime_args,
                        BLOCK=block,
                        NEED_MASK=need_mask,
                        num_warps=warps,
                        buffer_size_limit=_CELU_BSL,
                        unroll_num=16,
                    )
            else:
                compiled = _celu_backward_flat_kernel[grid](
                    *runtime_args,
                    BLOCK=block,
                    NEED_MASK=need_mask,
                    num_warps=warps,
                    buffer_size_limit=_CELU_BSL,
                    unroll_num=16,
                )
            launch = compiled[grid]
        else:
            launch(grad, x, out, n, alpha, inv_alpha, saved_flag)
        return out

    return gradient


def _celu_forward(x, alpha, out=None):
    with torch_device_fn.device(x.device):
        if out is None:
            return celu_forward_kernel(x, alpha)
        return celu_forward_kernel(x, alpha, out0=out)


class CeluAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha, inplace):
        ctx.gradient_factory = _make_celu_gradient(
            x.device, x.dtype, x.numel(), alpha, inplace
        )
        result = _celu_forward(x, alpha, out=x if inplace else None)
        ctx.save_for_backward(result if inplace else x)
        ctx.inplace = inplace
        ctx.negative_alpha = alpha < 0
        if inplace:
            ctx.mark_dirty(x)
        return result

    @staticmethod
    def backward(ctx, grad):
        if ctx.inplace and ctx.negative_alpha:
            raise RuntimeError(
                "In-place celu backward is not supported for negative alpha"
            )
        if torch.is_grad_enabled():
            return CeluAutograd._backward_once(ctx, grad)
        # Reading saved_tensors each time preserves version checks and unpack
        # hooks (saved_tensors_hooks may hand back a repacked layout).
        return ctx.gradient_factory(ctx.saved_tensors[0], grad), None, None

    @staticmethod
    @once_differentiable
    def _backward_once(ctx, grad):
        return ctx.gradient_factory(ctx.saved_tensors[0], grad), None, None


def celu(A, alpha=1.0):
    logger.debug("GEMS_KUNLUNXIN CELU")
    if torch.is_grad_enabled() and A.requires_grad:
        return CeluAutograd.apply(A, alpha, False)
    return _celu_forward(A, alpha)


def celu_(A, alpha=1.0):
    logger.debug("GEMS_KUNLUNXIN CELU_")
    check_inplace(A)
    if torch.is_grad_enabled() and A.requires_grad:
        return CeluAutograd.apply(A, alpha, True)
    result = _celu_forward(A, alpha, out=A)
    increment_version(A)
    return result
