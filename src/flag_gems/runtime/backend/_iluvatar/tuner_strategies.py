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
"""Autotuning keys for Iluvatar GEMMs with variable token counts.

Use fine-grained buckets for decode and powers of two for larger prefill
chunks. The bucket selects a tuned config; the kernel receives the actual M.
"""

import math
from typing import Union

# Above this, switch from 32-granularity to geometric buckets.
# 128 keeps fine resolution across the decode / small-prefill region (the batch
# sizes vLLM actually captures CUDA graphs for) while collapsing the unbounded
# chunked-prefill tail.  Raising it trades more autotunes for finer tile choice.
ALIGN32_GEOMETRIC_THRESHOLD = 128


def align32_geometric(key: Union[int, float]) -> int:
    """Bounded variant of ``align32`` for runtime-varying dimensions.

    * ``key == 0``                -> 0
    * ``key < 32``                -> next power of two (same as ``align32``)
    * ``32 <= key <= T``          -> round up to a multiple of 32 (same as ``align32``)
    * ``key > T``                 -> next power of two (bounds the key space)

    >>> [align32_geometric(k) for k in (1, 33, 100, 128, 1500, 2048)]
    [1, 64, 128, 128, 2048, 2048]
    """
    if key == 0:
        return 0
    if key < 32:
        return 2 ** math.ceil(math.log2(key))
    if key <= ALIGN32_GEOMETRIC_THRESHOLD:
        return math.ceil(key / 32) * 32
    return 2 ** math.ceil(math.log2(key))


__all__ = ["ALIGN32_GEOMETRIC_THRESHOLD", "align32_geometric"]
