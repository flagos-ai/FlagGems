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


def resolve_conj(A: torch.Tensor):
    logger.debug("GEMS_CAMBRICON RESOLVE_CONJ")
    if A.is_conj():
        # A.clone() goes through the dispatcher, and the registered clone of a
        # complex input resolves its conjugate bit through resolve_conj again,
        # which recursed without bound. Materialise the values the view stands
        # for with Tensor.copy_, which applies the bit and cannot re-enter.
        materialised = torch.empty_like(A, memory_format=torch.contiguous_format)
        materialised.copy_(A)
        return materialised
    return A
