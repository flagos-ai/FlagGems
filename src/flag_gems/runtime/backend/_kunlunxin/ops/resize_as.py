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
import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)


def resize_as(
    self: torch.Tensor,
    the_template: torch.Tensor,
    *,
    memory_format: Optional[torch.memory_format] = None,
):
    logger.debug("GEMS_KUNLUNXIN RESIZE_AS")

    # Check if already same shape
    if self.shape == the_template.shape:
        return self

    # Validate element count (PyTorch requires same number of elements for autograd)
    if self.numel() != the_template.numel():
        raise RuntimeError(
            f"requested resize to {tuple(the_template.shape)} ({the_template.numel()} elements in total), "
            f"but the given tensor has a size of {tuple(self.shape)} ({self.numel()} elements in total). "
            f"autograd's resize can only change the shape of a given tensor, while preserving the number of elements."
        )

    # resize_as only reinterprets the element buffer in the template's shape;
    # it never reorders data. The generic implementation allocated a new tensor
    # and launched a pointwise copy kernel, which on XPU costs ~42 ms for a
    # 16.7M-element tensor against ~0.04 ms for the vendor op. `reshape` keeps
    # the raw element order aten would keep: it is a view for a contiguous
    # source (no data movement at all) and a single contiguous materialization
    # for a non-contiguous one, which is also what the previous copy kernel
    # produced.
    #
    # ``memory_format`` is accepted for signature compatibility; like the
    # generic op it does not change the layout of the reinterpreted result.
    return self.reshape(the_template.shape)
