# Copyright 2026, The FlagOS Contributors.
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
"""Backward kernel for the legacy fused dropout: ``grad_output * mask / p``.

The pinned Torch build registers no standalone ``aten::_fused_dropout_backward``
schema: derivatives.yaml routes ``_fused_dropout``'s input gradient through the
manual autograd function ``_fused_dropout_backward(grad, mask, p)``.  The legacy
fused dropout forward draws ``mask = bernoulli(p)`` with ``p`` the *keep*
probability and scales the output by ``1 / p``, so the backward multiplies the
upstream gradient by the kept positions and the same reciprocal.

Numerics follow ATen bit-exactly:
- fp16/bf16: the product ``grad * mask`` and the reciprocal multiply run in
  float32 opmath, rounding to the input dtype between them, exactly like the
  native chain (mul kernel in opmath, then div-by-cpu-scalar which lowers to a
  reciprocal multiply with an IEEE float32 ``1/p``).
- fp64: everything stays in float64.  The reciprocal is loaded from a
  one-element device tensor because Triton types Python-float scalar arguments
  as float32, which would corrupt the float64 math.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_INV_CACHE = {}

_BLOCK_SIZE = 2048
_NUM_WARPS = 8

# grid.x hardware limit; a flat launch overflows it above 65535 * BLOCK lanes.
_MAX_GRID_X = 65535


def _inv_fp32(p):
    """The IEEE float32 reciprocal ``1.0f / float(p)`` used by ATen div."""
    v = _INV_CACHE.get(p)
    if v is None:
        try:
            import numpy as np

            v = float(np.float32(1.0) / np.float32(p))
        except Exception:
            import struct

            p32 = struct.unpack("f", struct.pack("f", p))[0]
            v = struct.unpack("f", struct.pack("f", 1.0 / p32))[0]
        _INV_CACHE[p] = v
    return v


@libentry()
@triton.jit
def _fused_dropout_backward_kernel(
    grad_ptr,
    mask_ptr,
    out_ptr,
    inv_ptr,
    n_elements,
    inv_p,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    OP64: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_blocks = (n_elements + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_progs):
        offs = block_id * BLOCK + tl.arange(0, BLOCK)
        if EVEN:
            g = tl.load(grad_ptr + offs)
            m = tl.load(mask_ptr + offs)
        else:
            inb = offs < n_elements
            g = tl.load(grad_ptr + offs, mask=inb, other=0)
            m = tl.load(mask_ptr + offs, mask=inb, other=0)
        dt = out_ptr.dtype.element_ty
        if OP64:
            t = g * m
            t = t * tl.load(inv_ptr).to(tl.float64)
        else:
            # ATen ordering: opmath product rounded to the storage dtype, then the
            # float32 reciprocal multiply rounded back to the storage dtype.
            t32 = (g.to(tl.float32) * m.to(tl.float32)).to(dt).to(tl.float32)
            t = (t32 * inv_p).to(dt)
        if EVEN:
            tl.store(out_ptr + offs, t)
        else:
            tl.store(out_ptr + offs, t, mask=inb)


def fused_dropout_backward(grad_output: torch.Tensor, mask: torch.Tensor, p: float):
    """Gradient of the legacy fused dropout w.r.t. its input.

    Args:
        grad_output: Gradient w.r.t. the dropout output.
        mask: The uint8 (0/1) keep mask returned by the forward.
        p: The keep probability handed to the forward.

    Returns:
        Gradient w.r.t. the input, with the same shape and dtype as
        ``grad_output``.
    """
    logger.debug("GEMS_ENFLAME_GCU400 FUSED_DROPOUT_BACKWARD")
    if grad_output.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ):
        raise TypeError(
            f"unsupported dtype for fused_dropout_backward: {grad_output.dtype}"
        )
    if grad_output.shape != mask.shape:
        raise RuntimeError(
            "fused_dropout_backward grad_output and mask shapes differ: "
            f"{tuple(grad_output.shape)} vs {tuple(mask.shape)}"
        )
    if p <= 0:
        # The forward scales by 1/p, so p=0 has no finite backward; native
        # autograd propagates NaN the same way (0 * inf), but a Python float
        # division by zero raises before the kernel can reproduce it.
        raise ValueError("fused_dropout_backward requires a positive keep probability")

    grad = grad_output.contiguous()
    mask_c = mask.contiguous()
    out = torch.empty_like(grad)
    n = grad.numel()
    if n == 0:
        return out
    even = (n % _BLOCK_SIZE) == 0
    op64 = grad.dtype == torch.float64
    if op64:
        inv_tensor = torch.tensor(1.0 / p, dtype=torch.float64, device=grad.device)
        inv_p = 1.0
    else:
        inv_tensor = grad  # unused placeholder pointer
        inv_p = _inv_fp32(p)
    num_blocks = (n + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    grid = (min(num_blocks, _MAX_GRID_X),)
    with torch_device_fn.device(grad.device):
        _fused_dropout_backward_kernel[grid](
            grad,
            mask_c,
            out,
            inv_tensor,
            n,
            inv_p,
            BLOCK=_BLOCK_SIZE,
            EVEN=even,
            OP64=op64,
            num_warps=_NUM_WARPS,
            num_stages=1,
        )
    return out


class FusedDropoutFunction(torch.autograd.Function):
    """Autograd bridge for the legacy fused dropout.

    ``aten::_fused_dropout`` has no dispatcher-visible backward schema on the
    pinned Torch build, so ``flag_gems._fused_dropout`` keeps the native forward
    (identical keep-probability semantics) and this bridge supplies the input
    gradient with the FlagGems kernel above.
    """

    @staticmethod
    def forward(ctx, x, p, generator=None):
        from flag_gems.ops._fused_dropout import _fused_dropout

        out, mask = _fused_dropout(x, p, generator)
        ctx.p = p
        ctx.generator = generator
        ctx.save_for_backward(mask)
        return out, mask

    @staticmethod
    def backward(ctx, grad_out, grad_mask):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        (saved_mask,) = ctx.saved_tensors
        return fused_dropout_backward(grad_out, saved_mask, ctx.p), None, None
