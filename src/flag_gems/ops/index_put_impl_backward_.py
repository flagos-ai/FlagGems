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

import logging

import torch

from flag_gems.ops.index_put import _canonicalize_mask_slices, _index_put_backward

logger = logging.getLogger(__name__)


def index_put_impl_backward_(
    grad_output: torch.Tensor,
    self: torch.Tensor,
    indices,
    values: torch.Tensor,
    accumulate: bool = False,
    unsafe: bool = False,
):
    """Input gradients of ``_index_put_impl_``.

    Args:
        grad_output: Gradient w.r.t. the ``index_put`` output, same shape as
            ``self``.
        self: Forward operand (unused by the formula; kept for signature
            parity with the ATen autograd node).
        indices: Index list matching the forward op: tensor elements (int or
            bool) possibly with ``None`` slots, as accepted by
            ``aten::index_put``.
        values: Forward ``values`` operand.
        accumulate: Forward ``accumulate`` flag.  ``True`` forwards
            ``grad_output`` unchanged for ``grad_self``.
        unsafe: Forward bounds-check hint; backward semantics are identical,
            so the parameter is accepted and ignored.

    Returns:
        ``(grad_self, grad_values)`` where ``grad_self`` has the shape of
        ``self`` and ``grad_values`` has the shape of ``values``.
    """
    logger.debug("GEMS INDEX_PUT_IMPL_BACKWARD_")

    indices = list(indices)
    if not any(index is not None for index in indices):
        return grad_output, torch.zeros_like(values)
    indices = _canonicalize_mask_slices(grad_output, indices, values, accumulate)
    grad_self, grad_values = _index_put_backward(grad_output, indices, accumulate)
    if values is not None:
        grad_values = grad_values.sum_to_size(values.shape).to(
            device=values.device, dtype=values.dtype
        )
    return grad_self, grad_values
