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
#
"""Gradient of the ``_foreach_maximum.Scalar`` / ``_foreach_maximum.ScalarList`` family.

``torch.ops.aten._foreach_maximum_backward`` does not exist in this Torch
build: ``native_functions.yaml`` has no ``_foreach_*_backward`` entry at all.
The gradient is derived by the auto-generated ``ForeachMaximumBackward{0,1}``
autograd nodes from the derivatives recorded for the *forward* operators
(``tools/autograd/derivatives.yaml``):

* ``_foreach_maximum.Scalar``::

      self: at::where(self[i] == scalar, grads[i] / 2, grads[i])
            .masked_fill_(self[i] < scalar, 0)

* ``_foreach_maximum.ScalarList`` (one scalar per tensor)::

      self: at::where(self[i] == scalars[i], grads[i] / 2, grads[i])
            .masked_fill_(self[i] < scalars[i], 0)

Only these two overloads carry derivatives: the ``.List`` overload takes a
second *tensor* list whose operands ATen does not differentiate here, and the
in-place variants return no value.  This module implements exactly those two
forms: a tensor list and scalar(s) in, one gradient list out.

The formula collapses to ``grad * (self >= s)`` with the tie position scaled
by ``1/2`` (the subgradient of ``max``).  Verified bit-exact against
``torch.autograd.grad(torch.ops.aten._foreach_maximum.*)`` on CUDA for
fp16/bf16/fp32/fp64:

* ``grads[i] / 2`` is exact in every float dtype (a power of two), so there is
  no opmath rounding to reproduce -- the whole chain is dtype-local.
* The comparisons use the scalar **cast to the tensor's dtype** first.  A
  Python ``0.3`` against an fp16 tensor compares equal to the fp16 value
  nearest to 0.3, so the kernel must cast the scalar on the host (or to the
  load dtype) instead of comparing in fp32 -- otherwise that tie position
  receives the full gradient where ATen gives half.
* ``masked_fill_`` runs *after* the ``where``, so a non-finite gradient at a
  masked position is overwritten with zero, and a non-finite gradient at or
  above the tie is propagated unchanged.  A NaN scalar never compares equal
  or less, so its gradients pass through untouched -- the kernel keeps the
  same branch structure so all of these fall out naturally.
* Complex is rejected up front the way the forward is (``foreach_binary_op_
  scalar_cuda`` not implemented for complex), and integer/bool tensors cannot
  carry a gradient in the first place.

Because there is no standalone ``aten::_foreach_maximum_backward`` schema to
register a kernel against, the surface here is the explicit entry point plus
a ``torch.autograd.Function`` bridge (same pattern as ``deg2rad_backward``).
"""

import logging
from typing import List, Sequence

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.foreach import check_tensor_list, tl_dtype

logger = logging.getLogger(__name__)

# Floating dtypes that can carry a gradient at all: an integer or bool tensor
# cannot require grad, so the backward never sees one as ``self``.  Complex is
# excluded because the forward itself refuses it.
_GRAD_DTYPES = frozenset((torch.float16, torch.bfloat16, torch.float32, torch.float64))

_FIXED_GRID = 48
_BLOCK_FP32 = 8192
_BLOCK_16BIT = 16384
_NUM_WARPS = 4
_NUM_STAGES = 1


@libentry()
@triton.jit
def foreach_maximum_backward_kernel(
    self_ptr,
    grad_ptr,
    out_ptr,
    N,
    scalar_value: tl.float64,
    DT: tl.constexpr,
    EXACT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Single-tensor 1D grid-stride gradient of ``_foreach_maximum``.

    ``EXACT`` (``N % BLOCK == 0``) drops the per-tile bounds mask; ragged tails
    keep the masked body.  The scalar is cast to ``DT`` before the comparison so
    the tie position matches ATen's cast-then-compare rounding.
    """
    arange = tl.arange(0, BLOCK)
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    if DT == tl.bfloat16:
        # Direct fp64->bf16 cast lowers to __truncdfbf2, which fails to link on GCU.
        s = scalar_value.to(tl.float32).to(DT)
    else:
        s = scalar_value.to(DT)
    num_tiles = tl.cdiv(N, BLOCK).to(tl.int32)
    for block_id in tl.range(pid, num_tiles, num_programs):
        idx = block_id * BLOCK + arange
        if EXACT:
            x = tl.load(self_ptr + idx)
            grad = tl.load(grad_ptr + idx)
            half = grad * 0.5
            out = tl.where(x == s, half, grad)
            out = tl.where(x < s, 0.0, out)
            tl.store(out_ptr + idx, out.to(DT))
        else:
            mask = idx < N
            x = tl.load(self_ptr + idx, mask=mask, other=0.0)
            grad = tl.load(grad_ptr + idx, mask=mask, other=0.0)
            half = grad * 0.5
            out = tl.where(x == s, half, grad)
            out = tl.where(x < s, 0.0, out)
            tl.store(out_ptr + idx, out.to(DT), mask=mask)


def _group_indices(self_list: List[torch.Tensor]):
    """Group positions by ``(device, dtype)`` of the self operand.

    One autograd node saves a uniform dtype for every real chain, so the
    common case is a single group and one launch; mixed-dtype lists fall into
    separate groups.
    """
    groups = {}
    for i, t in enumerate(self_list):
        groups.setdefault((t.device, t.dtype), []).append(i)
    return groups


def _pick_block(n, dtype):
    """``(BLOCK, EXACT)`` keyed on the family tile tiers.

    fp32 uses an 8192 tile and 16-bit a 16384 tile; the mask-free EXACT body is
    used whenever ``n`` divides the tile, and small inputs shrink to the next
    power of two so one program does not mask off most of a wide tile.
    """
    tier = _BLOCK_FP32 if dtype is torch.float32 else _BLOCK_16BIT
    if n <= tier:
        block = min(tier, max(128, triton.next_power_of_2(n)))
    else:
        block = tier
    return block, (n % block == 0)


def _launch_group(indices, self_list, grad_list, scalars, device, dtype):
    """One direct kernel launch per tensor of one ``(device, dtype)`` group.

    Pointers travel straight to the kernel: there is no per-call metadata
    buffer or H2D upload.  The grid is capped at ``_FIXED_GRID`` and the kernel
    strides over the tiles, so the program count stays inside the GCU topology
    for large inputs instead of growing with the element count.
    """
    grad_out: List[torch.Tensor] = [None] * len(indices)
    with torch_device_fn.device(device):
        for pos, i in enumerate(indices):
            x = self_list[i].contiguous()
            g = grad_list[i].contiguous()
            o = torch.empty_like(x)
            grad_out[pos] = o
            n = x.numel()
            if n == 0:
                continue
            block, exact = _pick_block(n, dtype)
            grid = (min(_FIXED_GRID, triton.cdiv(n, block)),)
            foreach_maximum_backward_kernel[grid](
                x,
                g,
                o,
                n,
                float(scalars[i]),
                DT=tl_dtype(dtype),
                EXACT=exact,
                BLOCK=block,
                num_warps=_NUM_WARPS,
                num_stages=_NUM_STAGES,
            )
    return grad_out


def foreach_maximum_backward(
    grad_output: Sequence[torch.Tensor],
    self_: Sequence[torch.Tensor],
    scalars,
) -> List[torch.Tensor]:
    """Gradient of ``torch._foreach_maximum(self, scalar(s))``.

    Args:
        grad_output: Upstream gradients, one per forward output (same shapes
            as ``self_`` -- the scalar overload never changes shape).
        self_: The forward operand tensors.
        scalars: Either one number broadcast to every tensor (the ``.Scalar``
            overload) or one number per tensor (the ``.ScalarList`` overload).

    Returns:
        List of gradients with the shapes and dtypes of ``self_``.

    The argument order follows the derivatives.yaml entry (``grads[i]`` with
    ``self[i]`` and the scalar), grad list first, matching the
    ``div_backward`` / ``deg2rad_backward`` entry point convention.
    """
    logger.debug("GEMS_ENFLAME_GCU400 FOREACH_MAXIMUM_BACKWARD")
    grad_list = list(check_tensor_list(grad_output))
    self_list = list(check_tensor_list(self_))
    if len(grad_list) != len(self_list):
        raise RuntimeError(
            "Tensor list must have same number of elements as grad_output, "
            f"got {len(self_list)} and {len(grad_list)}"
        )
    for t in self_list:
        if t.dtype not in _GRAD_DTYPES:
            raise RuntimeError(
                f"foreach_maximum_backward: gradient dtype {t.dtype} is not "
                "differentiable (only float16, bfloat16, float32, float64 "
                "carry a gradient through _foreach_maximum)"
            )

    if isinstance(scalars, torch.Tensor):
        values = scalars.tolist()
    elif isinstance(scalars, Sequence) and not isinstance(scalars, (str, bytes)):
        values = list(scalars)
    else:
        values = [scalars] * len(self_list)
    if len(values) == 1 and len(self_list) != 1:
        values = values * len(self_list)
    if len(values) != len(self_list):
        raise RuntimeError(
            "Tensor list must have same number of elements as scalar list, "
            f"got {len(self_list)} and {len(values)}"
        )
    scalars = [float(v) for v in values]

    grad_self_out: List[torch.Tensor] = [None] * len(self_list)
    for (device, dtype), indices in _group_indices(self_list).items():
        out = _launch_group(indices, self_list, grad_list, scalars, device, dtype)
        for pos, i in enumerate(indices):
            grad_self_out[i] = out[pos]
    return grad_self_out


class ForeachMaximumFunction(torch.autograd.Function):
    """``_foreach_maximum`` forward paired with the Triton backward above.

    ``aten::_foreach_maximum.Scalar`` drives its own ``ForeachMaximumBackward0``
    node -- not this kernel.  Use ``ForeachMaximumFunction.apply(self, scalar)``
    (or the explicit ``flag_gems.foreach_maximum_backward`` entry) to run the
    whole chain in FlagGems.

    The combined ``forward`` / ``setup_context`` style keeps ``forward``
    signature-clean for ``apply``'s argument binding (the deg2rad / div
    backward pattern).
    """

    @staticmethod
    def forward(self_, scalar):
        from flag_gems.ops._foreach_binary import _foreach_maximum_Scalar

        # The forward returns the one output tensor; autograd needs a Tensor
        # node to hang the graph on, not the wrapper's list.
        return _foreach_maximum_Scalar([self_], scalar)[0]

    @staticmethod
    def setup_context(ctx, inputs, output):
        self_, scalar = inputs
        ctx.save_for_backward(self_)
        ctx._foreach_scalar = scalar

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None, None
        self_, scalar = ctx.saved_tensors[0], ctx._foreach_scalar
        grad_self = foreach_maximum_backward([grad_output], [self_], scalar)[0]
        return (grad_self, None)


__all__ = ["ForeachMaximumFunction", "foreach_maximum_backward"]
