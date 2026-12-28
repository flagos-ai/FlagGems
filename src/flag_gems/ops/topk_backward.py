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

from flag_gems.ops.scatter import scatter
from flag_gems.ops.zeros import zeros

logger = logging.getLogger(__name__)


def topk_backward(grad, indices, input_size, dim=None, largest=True, sorted=True):
    """Backward of ``topk``.

    The k selected positions receive the output gradient; every other position
    of the input gradient is zero. The gradient is scattered by the positions
    recorded in ``indices``, so duplicate *values* in the forward input do not
    influence the result — only the positions the forward picked do.

    Args:
        grad: Gradient with respect to the ``values`` output.
        indices: Indices of the selected elements (the second topk output).
        input_size: Shape of the original input tensor.
        dim: The dimension that was reduced (defaults to the last one).
        largest / sorted: Accepted for signature compatibility; the scatter
            does not depend on them.
    """
    logger.debug("GEMS TOPK_BACKWARD")
    assert grad.dtype is not torch.bool, "topk_backward does not support bool gradients"

    if dim is None:
        dim = -1
    ndim = len(input_size)
    if ndim == 0:
        raise RuntimeError("topk_backward: input_size must describe a ranked tensor")
    dim = dim % ndim

    # Normalize grad/indices into the shape of the original input at `dim`:
    # a keepdim=False forward returns (N-1)-D outputs, so the reduced
    # dimension has to be reinserted before the scatter.
    if grad.dim() == ndim:
        grad_view = grad
        index_view = indices
    else:
        grad_view = grad.unsqueeze(dim)
        index_view = indices.unsqueeze(dim)

    return scatter(
        zeros(tuple(input_size), dtype=grad.dtype, device=grad.device),
        dim,
        index_view,
        grad_view,
    )
