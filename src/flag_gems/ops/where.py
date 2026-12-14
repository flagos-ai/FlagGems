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

from flag_gems.utils import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(
    is_tensor=[True, True, True],
    promotion_methods=[(1, 2, "NO_OPMATH")],
)
@triton.jit
def where_inner(condition, self, other):
    return tl.where(condition, self, other)


def where_self_out(condition, self, other, out=None):
    logger.debug("GEMS WHERE_SELF_OUT")
    result_type = torch.result_type(self, other)
    if out is not None:
        assert (
            out.dtype == result_type
        ), f"Expected out type to be {result_type}, but got {out.dtype}."

    c, a, b = list(
        map(
            lambda x: x if isinstance(x, torch.Tensor) else torch.tensor(x),
            (condition, self, other),
        )
    )

    if a.dtype != result_type:
        a = a.to(result_type)
    if b.dtype != result_type:
        b = b.to(result_type)

    devices = map(lambda x: x.device, (c, a, b))
    devices = list(filter(lambda k: k.type != "cpu", devices))

    assert len(devices), "CPU only. There seems a mistake to dispatch to here."

    device = devices[0]
    if c.device != device and c.ndim == 0:
        c = c.to(device)
    if a.device != device and a.ndim == 0:
        a = a.to(device)
    if b.device != device and b.ndim == 0:
        b = b.to(device)

    assert (
        len(set(devices)) == 1
    ), f"Expected all tensors to be on the same device, but found at least two devices, {devices}"
    assert (
        c.dtype == torch.bool
    ), f"where expected condition to be a boolean tensor, but got a tensor with dtype {condition.dtype}"

    if out is None:
        out_shape = torch.broadcast_shapes(c.shape, a.shape, b.shape)
        out = torch.empty(out_shape, dtype=result_type, device=device)

    ndim = max(c.ndim, a.ndim, b.ndim)
    where_inner.instantiate(ndim)
    where_inner(c, a, b, out0=out)
    return out


class WhereFunction(torch.autograd.Function):
    """Autograd node for ``torch.where(condition, self, other)``.

    ATen implements this backward as ``WhereBackward0``: both gradients are the
    upstream gradient masked by the condition and then *reduced* back to each
    operand's own shape, because all three operands broadcast. There is no
    ``aten::where_backward`` schema, so the formula lives in
    ``flag_gems.ops.where_backward`` and runs as Triton kernels. The
    ``("where.self", ..., Autograd fallthrough)`` entry in ``_FULL_CONFIG`` is
    what makes ``torch.where`` reach this node instead of ATen's.
    """

    @staticmethod
    def forward(ctx, condition, self, other):
        # ``condition`` is saved whole: the backward needs its shape *and*
        # strides to broadcast it, and it is a bool mask rather than an operand.
        # The two data operands are not needed for their values -- only for the
        # shape each gradient must be reduced to -- so their metadata is kept
        # instead of the tensors. Saving ``other`` here would be dead weight
        # under the square bracket API, which never consumes it.
        ctx.save_for_backward(condition, self, other)
        return where_self_out(condition, self, other)

    @staticmethod
    def backward(ctx, grad_output):
        condition, self_t, other_t = ctx.saved_tensors
        from flag_gems.ops.where_backward import where_backward

        grad_self, grad_other = where_backward(grad_output, condition, self_t, other_t)
        return (
            None,
            _match_operand(grad_self, self_t),
            _match_operand(grad_other, other_t),
        )


def _match_operand(grad, operand):
    """Return ``grad`` unchanged; the free layout-restoring view is unsound.

    The reduction produces a contiguous result in the operand's shape, which is
    exactly what native ``WhereBackward0`` also returns: checked against ATen,
    ``.grad`` comes back contiguous for a transposed operand and for a stride-0
    (broadcast) operand alike. There is therefore no layout to restore.

    An earlier version re-viewed the contiguous grad through the operand's
    strides with ``as_strided`` whenever the operand was *not*
    non-overlapping-and-dense. That is never a pure permutation: any stride
    vector other than the contiguous one -- a stride-0 broadcast axis, an
    overlapping axis, even a plain axis permutation of a compact operand --
    reinterprets the flat buffer under a different ordering, so the readback
    duplicates or permutes elements instead of holding the computed gradient.
    Returning ``grad`` unchanged is both correct and native-matching; the
    ``operand`` argument is kept only to mirror the call sites.
    """
    return grad


def where_self(condition, self, other):
    logger.debug("GEMS WHERE_SELF")
    # Only the tensor-tensor form can carry a gradient; the scalar overloads and
    # conditions that are not boolean tensors stay on the plain path, which also
    # keeps this free of ``torch.is_grad_enabled`` overhead in inference.
    if (
        torch.is_grad_enabled()
        and isinstance(self, torch.Tensor)
        and isinstance(other, torch.Tensor)
        and isinstance(condition, torch.Tensor)
        and (self.requires_grad or other.requires_grad)
    ):
        return WhereFunction.apply(condition, self, other)
    return where_self_out(condition, self, other)


def where_scalar_self(condition, self, other):
    logger.debug("GEMS WHERE_SCALAR_SELF")
    return where_self_out(condition, self, other)


def where_scalar_other(condition, self, other):
    logger.debug("GEMS WHERE_SCALAR_OTHER")
    return where_self_out(condition, self, other)
