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

"""Kunlunxin copysign: same-shape contiguous integer-word fast path.

The fast path comes from the KernelGen candidate. It transfers only the sign
bit through wider integer words (two 16-bit lanes per int32 word for fp16/bf16,
one lane per word for fp32), which is bit-exact with ``aten::copysign`` and
avoids the fp32 abs/compare/select round trip of the pointwise kernel.

Only the common, performance-relevant case -- same dtype, same shape,
contiguous floating tensors -- uses those kernels. Scalar ``other``,
broadcasting, non-contiguous operands, mixed/integral dtypes and autograd use
the following paths:

* the pointwise fallbacks below follow the existing Kunlunxin copysign kernel
  and keep all sign-bit work on fp32->int32, so they avoid the u16 bitcast that
  TritonXPUDtypeConvert rejects on this backend;
* ``_prepare_copysign_args`` (generic FlagGems) owns the ATen dtype/weak-scalar
  promotion rules;
* the autograd wrapper mirrors the generic one, keeping ``copysign``
  differentiable through ``flag_gems.ops.copysign_backward``.
"""

import logging

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from flag_gems.ops.copysign import _copysign_common_dtype, _prepare_copysign_args
from flag_gems.ops.copysign import copysign as _generic_copysign
from flag_gems.ops.copysign import copysign_out as _generic_copysign_out

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

_BLOCK = 1024
_NUM_WARPS = 4

# Per-dtype probe for LARGE inputs: (word mode, BLOCK in words, num_warps).
_BIG_CONFIG = {
    torch.float16: (0, 65536, 4),
    torch.bfloat16: (0, 65536, 4),
    torch.float32: (2, 65536, 4),
}
_WORDS_PER_ELEM = {0: 2, 1: 2, 2: 1}
# Tiny inputs are launch-bound: one program whose block exactly covers the word
# count, so the mask-free EVEN path is used.
_SMALL_WORDS = {
    torch.float16: 2048,
    torch.bfloat16: 2048,
    torch.float32: 4096,
}
# num_warps for the tiny single-program launch (fp16 probes 2; others keep 4).
_SMALL_WARPS = {
    torch.float16: 2,
    torch.bfloat16: 4,
    torch.float32: 4,
}
# Small inputs: one 1024-element tile per program (launch-bound regime).
_SMALL_BLOCK = 1024
_SMALL_LIMIT = 1 << 16

# Same tuned pointwise config as the existing Kunlunxin copysign fallback.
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
    # Same-width fp32 -> int32 bitcast only: the u16 bf16/fp16 bitcast trips
    # TritonXPUDtypeConvert on this backend. -0.0 and NaN keep their sign bit.
    af = tl.abs(a.to(tl.float32))
    bneg = b.to(tl.float32).to(tl.int32, bitcast=True) < 0
    return tl.where(bneg, -af, af)


@triton.jit
def _word_sign(a, b, MODE: tl.constexpr):
    if MODE == 0:
        return (a & 2147450879) | (b & -2147450880)
    elif MODE == 1:
        return (a & 9223372034707292159) | (b & -9223372034707292160)
    else:
        return (a & 2147483647) | (b & -2147483648)


@triton.jit
def _word_kernel(
    self_ptr,
    other_ptr,
    out_ptr,
    m,
    BLOCK: tl.constexpr,
    MODE: tl.constexpr,
    EVEN: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        a = tl.load(self_ptr + offs)
        b = tl.load(other_ptr + offs)
        tl.store(out_ptr + offs, _word_sign(a, b, MODE))
    else:
        mask = offs < m
        a = tl.load(self_ptr + offs, mask=mask)
        b = tl.load(other_ptr + offs, mask=mask)
        tl.store(out_ptr + offs, _word_sign(a, b, MODE), mask=mask)


@triton.jit
def _flat_kernel(
    self_ptr, other_ptr, out_ptr, n, BLOCK: tl.constexpr, EVEN: tl.constexpr
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        a = tl.load(self_ptr + offs)
        b = tl.load(other_ptr + offs)
        tl.store(out_ptr + offs, _sign_f32(a, b))
    else:
        mask = offs < n
        a = tl.load(self_ptr + offs, mask=mask)
        b = tl.load(other_ptr + offs, mask=mask)
        tl.store(out_ptr + offs, _sign_f32(a, b), mask=mask)


@pointwise_dynamic(
    is_tensor=[True, True],
    promotion_methods=[(0, 1, "DEFAULT")],
    config=config_,
)
@triton.jit
def copysign_func(input, other):
    # Broadcast / non-contiguous fallback. All computation is done in fp32 and
    # only same-width int32 bitcasts are used (see _sign_f32).
    return _sign_f32(input, other).to(input.dtype)


@pointwise_dynamic(
    is_tensor=[True, False],
    promotion_methods=[(0, 1, "DEFAULT")],
    config=config_,
)
@triton.jit
def copysign_func_scalar(input, other):
    # Python scalar `other`; -0.0 is negative through its sign bit.
    return _sign_f32(input, other).to(input.dtype)


def _same_dtype_shape_contiguous(input, other):
    if not isinstance(other, torch.Tensor):
        return False
    if input.dtype not in _BIG_CONFIG or other.dtype != input.dtype:
        return False
    if input.shape != other.shape:
        return False
    return input.is_contiguous() and other.is_contiguous()


def _fast_eligible(input, other):
    """Whether the packed-word / flat kernels preserve the ATen contract."""
    if not _same_dtype_shape_contiguous(input, other):
        return False
    # A raw kernel launch would silently drop the backward for a differentiable
    # input; the autograd wrapper below owns that case.
    if torch.is_grad_enabled() and (input.requires_grad or other.requires_grad):
        return False
    return True


def _word_aligned(t, mode):
    """Integer view is only legal when the storage offset/pointer allow it."""
    ratio = _WORDS_PER_ELEM[mode]
    if ratio == 1:
        return True
    return t.data_ptr() % 4 == 0 and t.storage_offset() % ratio == 0


def _launch_words(input, other, out, n, mode, block, warps):
    """Sign transfer through wider integer words (two elements per lane for 16-bit)."""
    a_w = input.view(-1).view(torch.int32)
    b_w = other.view(-1).view(torch.int32)
    o_w = out.view(-1).view(torch.int32)
    m = n // _WORDS_PER_ELEM[mode]
    even = (m % block) == 0
    grid = (triton.cdiv(m, block),)
    _word_kernel[grid](
        a_w, b_w, o_w, m, BLOCK=block, MODE=mode, EVEN=even, num_warps=warps
    )


def _launch_flat(input, other, out, n, block, warps):
    even = (n % block) == 0
    grid = (triton.cdiv(n, block),)
    _flat_kernel[grid](input, other, out, n, BLOCK=block, EVEN=even, num_warps=warps)


def _launch_fast(input, other, out):
    n = input.numel()
    if out is None:
        out = torch.empty_like(input)
    if n == 0:
        return out

    mode, large_block, warps = _BIG_CONFIG[input.dtype]
    wordy = (
        (n % _WORDS_PER_ELEM[mode]) == 0
        and _word_aligned(input, mode)
        and _word_aligned(other, mode)
        and _word_aligned(out, mode)
    )
    if wordy:
        if n > _SMALL_LIMIT:
            block = large_block
        else:
            block = _SMALL_WORDS[input.dtype]
            warps = _SMALL_WARPS.get(input.dtype, warps)
        _launch_words(input, other, out, n, mode, block, warps)
        return out

    block = _SMALL_BLOCK if n <= _SMALL_LIMIT else _BLOCK
    _launch_flat(input, other, out, n, block, _NUM_WARPS)
    return out


def _apply_fallback(input, other, out=None):
    input, other = _prepare_copysign_args(input, other)
    func = copysign_func if isinstance(other, torch.Tensor) else copysign_func_scalar
    if out is None:
        return func(input, other)
    func(input, other, out0=out)
    return out


class CopysignFunction(torch.autograd.Function):
    """Differentiable forward path; mirrors ``flag_gems.ops.copysign``."""

    @staticmethod
    def forward(ctx, input, other):
        ctx.save_for_backward(input)
        ctx.other = other
        input, other = _prepare_copysign_args(input, other)
        func = (
            copysign_func if isinstance(other, torch.Tensor) else copysign_func_scalar
        )
        return func(input, other)

    @staticmethod
    def backward(ctx, grad_output):
        (input,) = ctx.saved_tensors
        from .copysign_backward_klx import copysign_backward

        grad_input = copysign_backward(grad_output, input, ctx.other)
        grad_other = None
        if isinstance(ctx.other, torch.Tensor) and ctx.other.requires_grad:
            grad_other = torch.zeros_like(
                ctx.other, memory_format=torch.contiguous_format
            )
        return grad_input, grad_other


def _needs_autograd(input, other):
    if not torch.is_grad_enabled():
        return False
    return input.requires_grad or (
        isinstance(other, torch.Tensor) and other.requires_grad
    )


def copysign(input, other, *, out=None):
    logger.debug("GEMS_KUNLUNXIN COPYSIGN")
    if out is not None:
        return copysign_out(input, other, out=out)
    if _copysign_common_dtype(input, other) not in _BIG_CONFIG:
        # fp64/other exotic floats: the fp32 sign test below would lose
        # magnitude precision. Keep the generic dtype-width bitcast contract.
        return _generic_copysign(input, other)
    if _needs_autograd(input, other):
        return CopysignFunction.apply(input, other)
    if _fast_eligible(input, other):
        return _launch_fast(input, other, None)
    return _apply_fallback(input, other)


def copysign_out(input, other, *, out=None):
    logger.debug("GEMS_KUNLUNXIN COPYSIGN_OUT")
    if out is None:
        return copysign(input, other)
    if _copysign_common_dtype(input, other) not in _BIG_CONFIG:
        return _generic_copysign_out(input, other, out=out)
    if (
        _fast_eligible(input, other)
        and out.dtype == input.dtype
        and out.shape == input.shape
        and out.is_contiguous()
        and _word_aligned(out, _BIG_CONFIG[input.dtype][0])
    ):
        return _launch_fast(input, other, out)
    return _apply_fallback(input, other, out=out)
