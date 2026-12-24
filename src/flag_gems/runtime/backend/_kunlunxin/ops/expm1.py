import logging

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from flag_gems.runtime import torch_device_fn

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=True,
    kunlunAutoGrid=True,
    unroll_num=8,
)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")], config=config_)
@triton.jit
def expm1_func(x):
    return tl.exp(x.to(tl.float32)) - 1.0


@triton.jit
def _expm1_grad(grad_output, output):
    # ATen rounds output + 1 to the output dtype before multiplying.
    scale = (output.to(tl.float32) + 1.0).to(output.dtype)
    return grad_output * scale


_expm1_backward_strided = pointwise_dynamic(
    promotion_methods=[(0, 1, "DEFAULT")], config=config_
)(_expm1_grad)


# Dense (unmasked) tiles: a masked tile costs ~2x on P800 because the predicate
# is carried through every load/store, so the tail is split off instead.  Two
# 16384-element tiles per CTA is the measured sweet spot for fp16/fp32 (fp16
# 82 -> 70 us, fp32 150 -> 119 us at 16.7M elements); bf16 has no ALU on XPU3
# and prefers a single wider-program tile (164 us vs 169 us).
_DENSE_BLOCK = 16384
_DENSE_TILES = 2


@triton.jit
def _expm1_backward_kernel_dense(
    grad_output,
    output,
    grad_input,
    BLOCK: tl.constexpr,
    TILES: tl.constexpr,
    LARGE: tl.constexpr,
):
    pid = tl.program_id(0)
    if LARGE:
        pid = pid.to(tl.int64)
    base = pid * (BLOCK * TILES)
    for i in tl.static_range(TILES):
        offsets = base + i * BLOCK + tl.arange(0, BLOCK)
        grad = tl.load(grad_output + offsets)
        value = tl.load(output + offsets)
        tl.store(grad_input + offsets, _expm1_grad(grad, value))


@triton.jit
def _expm1_backward_kernel_tail(
    grad_output,
    output,
    grad_input,
    start,
    n,
    BLOCK: tl.constexpr,
    LARGE: tl.constexpr,
):
    if LARGE:
        start = start.to(tl.int64)
        n = n.to(tl.int64)
    offsets = start + tl.arange(0, BLOCK)
    mask = offsets < n
    grad = tl.load(grad_output + offsets, mask, other=0)
    value = tl.load(output + offsets, mask, other=0)
    tl.store(grad_input + offsets, _expm1_grad(grad, value), mask)


class Expm1Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        output = expm1_func(x)
        ctx.save_for_backward(output)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        (output,) = ctx.saved_tensors
        if not (output.is_contiguous() and grad_output.is_contiguous()):
            return _expm1_backward_strided(grad_output, output)
        grad_input = torch.empty_like(output)
        n = output.numel()
        if n:
            large = n > 2147483647
            tiles = 1 if output.dtype == torch.bfloat16 else _DENSE_TILES
            span = _DENSE_BLOCK * tiles
            n_full = n // span
            tail = n - n_full * span
            with torch_device_fn.device(output.device):
                if n_full:
                    _expm1_backward_kernel_dense[(n_full,)](
                        grad_output,
                        output,
                        grad_input,
                        BLOCK=_DENSE_BLOCK,
                        TILES=tiles,
                        LARGE=large,
                    )
                if tail:
                    start = n_full * span
                    _expm1_backward_kernel_tail[(1,)](
                        grad_output,
                        output,
                        grad_input,
                        start,
                        n,
                        BLOCK=triton.next_power_of_2(tail),
                        LARGE=large,
                    )
        return grad_input


def expm1(A):
    logger.debug("GEMS_KUNLUNXIN EXPM1")
    if torch.is_grad_enabled() and A.requires_grad:
        return Expm1Function.apply(A)
    return expm1_func(A)


def expm1_(A):
    logger.debug("GEMS_KUNLUNXIN EXPM1_")
    return expm1_func(A, out0=A)


# expm1.out(Tensor self, *, Tensor(a!) out) -> Tensor(a!)
def expm1_out(A, out):
    logger.debug("GEMS_KUNLUNXIN EXPM1_OUT")
    return expm1_func(A, out0=out)
