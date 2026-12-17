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

"""In-place greater-than comparisons and their autograd implementation."""

import logging

import torch

from flag_gems.ops.gt import gt_func, gt_func_scalar
from flag_gems.utils.comparison import check_comparison_write, comparison_backward
from flag_gems.utils.scalar_utils import wrap_scalar_to_dtype

logger = logging.getLogger(__name__)


def gt_backward_(grad_output, other_shape=None, *, other_dtype=None, need_self=True):
    """Compute the zero derivatives of the in-place ATen gt_ comparison.

    The receiver uses the output shape. A broadcast tensor needs a gradient
    in its original shape and dtype. A scalar or frozen operand gets None.
    """
    logger.debug("GEMS GT_BACKWARD_")
    return comparison_backward(grad_output, other_shape, other_dtype, need_self)


def _write_inplace(receiver, other):
    kernel = gt_func if isinstance(other, torch.Tensor) else gt_func_scalar
    kernel(receiver, other, out0=receiver)


class _GtInplace(torch.autograd.Function):
    """Record the in-place write and its zero comparison gradients."""

    @staticmethod
    def forward(ctx, receiver, other, write):
        ctx.mark_dirty(receiver)
        if receiver.numel():
            write(receiver, other)
        # The derivatives are constant, so backward needs no saved input values.
        ctx.other_shape = other.shape if ctx.needs_input_grad[1] else None
        ctx.other_dtype = other.dtype if ctx.needs_input_grad[1] else None
        return receiver

    @staticmethod
    def backward(ctx, grad_output):
        dx, dy = gt_backward_(
            grad_output,
            ctx.other_shape,
            other_dtype=ctx.other_dtype,
            need_self=ctx.needs_input_grad[0],
        )
        return dx, dy, None


def _gt_inplace(receiver, other, *, scalar, write=_write_inplace):
    """Keep validation, autograd and versioning independent of the device writer."""
    if receiver.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        raise NotImplementedError("gt_ is not implemented for fp8 inputs")
    if scalar:
        if isinstance(other, torch.Tensor):
            other = other.item()
        other = wrap_scalar_to_dtype(other, receiver.dtype)
        # Backend scalar kernels use flat offsets. Use indexed writes for views.
        if not receiver.is_contiguous():
            write = _write_inplace
    check_comparison_write(receiver, other)
    if torch.is_grad_enabled() and (
        receiver.requires_grad or (not scalar and other.requires_grad)
    ):
        return _GtInplace.apply(receiver, other, write)

    if receiver.numel():
        write(receiver, other)
    torch.autograd.graph.increment_version(receiver)
    return receiver


def gt_tensor_(A, B):
    logger.debug("GEMS GT_TENSOR_")
    return _gt_inplace(A, B, scalar=False)


def gt_scalar_(A, B):
    logger.debug("GEMS GT_SCALAR_")
    return _gt_inplace(A, B, scalar=True)
