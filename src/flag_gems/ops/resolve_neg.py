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

from flag_gems.ops.neg import neg_func
from flag_gems.ops.resolve_conj import _resolve_complex

logger = logging.getLogger(__name__)


def resolve_neg(A: torch.Tensor):
    logger.debug("GEMS RESOLVE_NEG")
    if not A.is_neg():
        return A
    if A.is_complex():
        return _resolve_complex(A)
    return neg_func(A)
