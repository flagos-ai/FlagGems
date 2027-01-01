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

"""Kunlunxin (XPU3) override for ``aten::reshape_as``.

The generic ``ops/reshape_as.py`` fast-paths the materializing branch with
``_tile_copy_kernel`` (a tiled transpose copy) for the "single transposed
pair" layout. That kernel does not compile on XPU3: its ``offs_m``/``offs_n``
indices are used in both a mask compare against a runtime scalar bound and in
two address expressions, which makes the offset-analysis pass promote one
operand to i64 while the bound stays i32, and ``TritonXPULegalize`` then aborts
with ``'arith.addi' op requires the same type for all operands and results``
(same class as ``pattern-xpu3-legalize-rejects-index-ops``).

The tiled transpose kernel is a pure throughput optimisation; the generic
pointwise ``copy_`` already handles arbitrary strides correctly on XPU3. This
override is the generic implementation with ``_tile_copy`` dropped, so the
materializing branch always falls through to ``copy_``.
"""

import logging

import torch

from flag_gems.utils.shape_utils import computeStride

from .conj_physical_ import conj_physical_
from .copy import copy_
from .neg import neg_

# Log under the ``flag_gems`` tree: backend op modules are imported as
# ``_kunlunxin.ops.*``, so ``getLogger(__name__)`` would sit outside the
# ``flag_gems`` logger and never reach its record handler (flag_gems.enable /
# only_enable(record=True) capture only that tree).
logger = logging.getLogger("flag_gems.ops.reshape_as")


class _ReshapeAsMaterialize(torch.autograd.Function):
    """Autograd bridge for the materializing branch (copy of the generic one).

    The gradient is a pure relayout of ``grad_out`` back onto ``self``'s shape;
    ``other`` only supplies the target shape and stays out of the autograd graph.
    """

    @staticmethod
    def forward(ctx, self, self_shape, target_shape):
        out = torch.empty(target_shape, dtype=self.dtype, device=self.device)
        _copy_logical(self, out.view(self_shape))
        ctx.self_shape = self_shape
        ctx.target_shape = target_shape
        return out

    @staticmethod
    def backward(ctx, grad_out):
        grad = torch.empty(ctx.self_shape, dtype=grad_out.dtype, device=grad_out.device)
        _copy_logical(grad_out, grad.view(ctx.target_shape))
        return grad, None, None


def _rebind_view(t):
    """Re-create ``t`` from its storage without lazy conj/neg bits."""
    return torch.empty(0, dtype=t.dtype, device=t.device).set_(
        t.untyped_storage(), t.storage_offset(), t.size(), t.stride()
    )


def _copy_logical(src, dst):
    """Copy logical values of ``src`` into ``dst`` (same logical shape).

    XPU3 override: the tiled transpose kernel is skipped; ``copy_`` covers
    every layout with a single data movement. Complex tensors ride a real view;
    the lazy conj/neg bits are re-applied afterwards.
    """
    if src.is_complex():
        copy_(torch.view_as_real(dst), torch.view_as_real(_rebind_view(src)))
        if src.is_conj():
            conj_physical_(dst)
        if src.is_neg():
            neg_(torch.view_as_real(dst))
    elif src.is_neg():
        copy_(dst, _rebind_view(src))
        neg_(dst)
    else:
        copy_(dst, src)


def reshape_as(self, other):
    logger.debug("GEMS_KUNLUNXIN RESHAPE_AS")
    if not isinstance(self, torch.Tensor):
        raise TypeError("reshape_as expects a torch.Tensor input for 'self'")
    if not isinstance(other, torch.Tensor):
        raise TypeError("reshape_as expects a torch.Tensor input for 'other'")

    target_shape = tuple(other.size())
    if self.numel() != other.numel():
        raise RuntimeError(
            f"shape '{list(target_shape)}' is invalid for input of size {self.numel()}"
        )

    if computeStride(self.shape, self.stride(), target_shape) is not None:
        return self.view(target_shape)

    if self.requires_grad and torch.is_grad_enabled():
        return _ReshapeAsMaterialize.apply(self, tuple(self.shape), target_shape)

    out = torch.empty(target_shape, dtype=self.dtype, device=self.device)
    _copy_logical(self, out.view(self.shape))
    return out
