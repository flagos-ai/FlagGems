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

from flag_gems.ops.cos_backward import cos_backward
from flag_gems.utils import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def cos_func(x):
    return tl.cos(x.to(tl.float32))


@pointwise_dynamic(promotion_methods=[(0, 1, 2, "DEFAULT")])
@triton.jit
def _cos_double_backward(x, grad, grad_grad):
    dtype: tl.constexpr = tl.float64 if x.dtype == tl.float64 else tl.float32
    return -tl.cos(x.to(dtype)).to(x.dtype) * (grad * grad_grad)


class _CosBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, grad):
        ctx.save_for_backward(x, grad)
        return cos_backward(grad, x)

    @staticmethod
    def backward(ctx, grad_grad):
        x, grad = ctx.saved_tensors
        dx = _cos_double_backward(x, grad, grad_grad)
        dg = cos_backward(grad_grad, x) if ctx.needs_input_grad[1] else None
        return dx, dg


class CosFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A):
        ctx.save_for_backward(A)
        return cos_func(A)

    @staticmethod
    def backward(ctx, grad_output):
        (A,) = ctx.saved_tensors
        # With create_graph=True, even a constant grad_output needs a path to A.
        if torch.is_grad_enabled():
            return _CosBackward.apply(A, grad_output)
        return cos_backward(grad_output, A)


def cos(A):
    logger.debug("GEMS COS")
    if torch.is_grad_enabled() and A.requires_grad:
        return CosFunction.apply(A)
    return cos_func(A)


# ``_FULL_CONFIG`` registers an Autograd fallthrough for ``cos`` so that
# ``torch.cos`` dispatches through ``CosFunction`` instead of ATen's own
# ``CosBackward0`` (FlagGems registers no ``aten::cos_backward``: the gradient
# is the Triton kernel reached only from ``CosFunction.backward``). A
# fallthrough is untyped, though: it would also swallow the formula for a
# backend override that only publishes a forward (``_kunlunxin/ops/cos.py`` and
# friends), which then returns a tensor with no ``grad_fn`` at all. Those
# overrides rely on ATen's ``CosBackward0``, so tag this implementation; the
# config registers the fallthrough only when the generic ``cos`` is the one in
# force.
cos.attaches_autograd = True


def cos_(A):
    logger.debug("GEMS COS_")
    cos_func(A, out0=A)
    return A
