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


def is_same_size(self: torch.Tensor, other: torch.Tensor) -> bool:
    """Implements ``aten::is_same_size(Tensor self, Tensor other) -> bool``.

    Returns whether both tensors have identical shapes. This is a metadata-only
    query: the answer is fully determined by the sizes the host already knows
    and never depends on tensor data. The generic implementation stages the two
    shape vectors to the device, launches a reduction kernel and copies the
    flag back, which costs roughly 100us of round-trip per call on XPU while
    the native ATen operator answers in about 3us. Comparing the sizes on the
    host returns the identical result without any device traffic.
    """
    # The backend package is imported by its short name (`_kunlunxin.ops.*`),
    # and accuracy_utils.gems_log_prefix derives "GEMS_KUNLUNXIN" from it.
    logger.debug("GEMS_KUNLUNXIN IS_SAME_SIZE")

    # torch.Size is a tuple subclass, so this is exactly the elementwise size
    # comparison ATen performs; it also covers rank mismatch and 0-dim tensors.
    return self.shape == other.shape
