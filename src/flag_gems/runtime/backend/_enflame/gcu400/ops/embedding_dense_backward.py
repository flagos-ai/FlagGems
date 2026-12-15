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

import flag_gems
from flag_gems.runtime.backend._enflame.gcu400.ops.embedding import embedding_backward

logger = logging.getLogger(__name__)


def embedding_dense_backward(
    grad_output: torch.Tensor,
    indices: torch.Tensor,
    num_weights: int,
    padding_idx: int,
    scale_grad_by_freq: bool,
):
    """Dense backward of Embedding: accumulate grad_output rows into grad_weight.

    ``aten::embedding_backward`` with ``sparse=False`` performs the same dense
    accumulation as ``aten::embedding_dense_backward``, so this reuses the
    Triton-only backward path of the embedding module (deterministic bucket sum
    with an atomic fallback) instead of forwarding to the native kernel.
    """
    logger.debug("GEMS_ENFLAME_GCU400 EMBEDDING_DENSE_BACKWARD")
    assert indices.dtype in (
        torch.int32,
        torch.int64,
    ), "Indices must be int32 or int64."
    if (
        grad_output.device.type != flag_gems.device
        or indices.device.type != flag_gems.device
        or grad_output.device != indices.device
    ):
        raise ValueError(
            f"Inputs must be {flag_gems.device} tensors on the same device."
        )

    assert (
        grad_output.dim() >= 2
    ), "grad_output must have embedding dimension as the last dim."

    return embedding_backward(
        grad_output,
        indices,
        num_weights,
        padding_idx,
        scale_grad_by_freq,
        False,
    )
