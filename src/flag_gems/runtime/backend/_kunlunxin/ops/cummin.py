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
from typing import List, Tuple, Union

import torch

from flag_gems.ops.cummin import cummin as _cummin_generic

logger = logging.getLogger(__name__)


def cummin(
    input: torch.Tensor,
    dim: int,
    *,
    out: Union[torch.Tensor, Tuple[torch.Tensor, ...], List[torch.Tensor], None] = None,
) -> torch.return_types.cummin:
    """Empty tensors return empty (values, indices) without a kernel.

    The generic scan then handles every non-empty shape; its per-row loop was
    replaced by the parallel scan-then-fan path, which is exact on this
    backend (the serial loop's carried minimum went stale and corrupted long
    axes).
    """
    logger.debug("GEMS_KUNLUNXIN CUMMIN")
    if input.numel() == 0:
        return (
            torch.empty_like(input),
            torch.empty_like(input, dtype=torch.int64),
        )
    return _cummin_generic(input, dim, out=out)
