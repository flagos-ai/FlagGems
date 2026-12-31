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

"""MetaX tile: implement through the vendor repeat path.

The generic tile runs a rank-specialized generated kernel that recomputes
per-element source coordinates with div/mod chains. On C550 that measures
geo 0.17 vs eager torch.tile on the benchmark shapes. ``flag_gems.repeat``
(copy blocks along dim 0 plus pointwise copy) already performs on par with
the MACA native repeat, so express tile's semantics through it.
"""

import logging

import torch

import flag_gems

logger = logging.getLogger(__name__)


def tile(inp: torch.Tensor, dims) -> torch.Tensor:
    logger.debug("GEMS_METAX TILE")
    if isinstance(dims, int):
        dims = [dims]
    dims = list(dims)
    if len(dims) < inp.ndim:
        # torch.tile prepends 1s to dims when it is shorter than inp.ndim.
        dims = [1] * (inp.ndim - len(dims)) + dims
    elif len(dims) > inp.ndim:
        # Longer dims prepends 1s to inp.shape.
        inp = inp.reshape((1,) * (len(dims) - inp.ndim) + tuple(inp.shape))
    return flag_gems.repeat(inp, dims)
