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

logger = logging.getLogger(__name__)


def to_sparse_backward(grad_output, input, layout=None, sparse_dim=None):
    """Backward of ``to_sparse``.

    ``to_sparse`` re-wraps the input in a sparse layout without touching the
    stored payload, so the gradient of the sparse result flows back to the
    input unchanged. The gradient of the sparse result is materialised back
    into the dense gradient of the input; values outside the sparse result
    contribute zero.

    Args:
        grad_output: Gradient with respect to the sparse result.
        input: The dense input tensor of the forward ``to_sparse`` call.
        layout / sparse_dim: Accepted for signature compatibility.
    """
    logger.debug("GEMS TO_SPARSE_BACKWARD")
    if grad_output.layout is not torch.strided:
        return grad_output.to_dense()
    return grad_output.clone()
