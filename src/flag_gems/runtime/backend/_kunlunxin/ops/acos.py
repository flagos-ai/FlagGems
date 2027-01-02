import logging

import torch
import triton
import triton.language as tl
import triton.language.extra.xpu.libdevice as xpu
from torch.autograd.graph import increment_version

from flag_gems.ops.acos import acos_backward
from flag_gems.utils import triton_lang_extension as ext

from ..utils.bf16_fast_store import bf16_fast_store

logger = logging.getLogger(__name__)

MIN_BLOCK = 2048
UNROLL_NUM = 8
INPLACE_UNROLL_NUM = 2
INPLACE_UNROLL_NUM_BF16 = 4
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
def _acos_body(x):
    t = 0.5 - 0.5 * tl.abs(x)
    s = t * xpu.rsqrt(t + 1e-30)
    p = -493.19885254
    p = p * t + 1060.03149414
    p = p * t + -941.14831543
    p = p * t + 445.70321655
    p = p * t + -121.05153656
    p = p * t + 18.99153519
    p = p * t + -1.44778073
    p = p * t + 0.39646727
    p = p * t + 1.99919987
    y = s * p
    m = tl.minimum(1.0, tl.maximum(0.0, -x * 8.50705917e37))
    return m * 3.1415927 + (1.0 - 2.0 * m) * y


@triton.jit
def acos_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    x = tl.load(x_ptr + offset, mask=mask, other=0).to(tl.float32)
    r = _acos_body(x)
    tl.store(out_ptr + offset, r.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def acos_kernel_unmasked(
    x_ptr,
    out_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offset).to(tl.float32)
    r = _acos_body(x)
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
            acos_kernel[grid](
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
            acos_kernel_unmasked[grid](
                x,
                out,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
                unroll_num=unroll_num,
                buffer_size_limit=BUFFER_SIZE_LIMIT,
                isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
            )


def _inplace_unroll(dtype):
    if dtype == torch.bfloat16:
        return INPLACE_UNROLL_NUM_BF16
    return INPLACE_UNROLL_NUM


class AcosFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        input = input.contiguous()
        ctx.save_for_backward(input)
        out = torch.empty_like(input)
        _launch(input, out)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        (input,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None
        return acos_backward(grad_output, input)


def acos(x):
    logger.debug("GEMS_KUNLUNXIN ACOS")
    if x.requires_grad and torch.is_grad_enabled() and not x.dtype.is_complex:
        return AcosFunction.apply(x)
    x = x.contiguous()
    out = torch.empty_like(x)
    _launch(x, out)
    return out


def acos_(A):
    logger.debug("GEMS_KUNLUNXIN ACOS_")
    x = A.contiguous()
    _launch(x, x, unroll_num=_inplace_unroll(x.dtype))
    if x.data_ptr() != A.data_ptr():
        A.copy_(x.view(A.shape))
    else:
        increment_version(A)
    return A
