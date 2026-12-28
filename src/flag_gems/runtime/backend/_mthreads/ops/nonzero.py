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

from flag_gems.ops.nonzero import nonzero as default_nonzero

from .nonzero_numpy import MAX_NDIM, _nonzero_compact, _shape_scalars

logger = logging.getLogger(__name__)

_REAL_DTYPES = (
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)


def nonzero(inp, *, as_tuple=False):
    logger.debug("GEMS_MTHREADS NONZERO")
    # Reuse the compact coordinate writer already used by nonzero_numpy,
    # rather than scanning one 64-bit prefix per element. The scalar/rank,
    # complex, strided and very wide cases keep the generic contract.
    if (
        not 0 < inp.ndim <= MAX_NDIM
        or not 0 < inp.numel() < 2**31
        or inp.dtype not in _REAL_DTYPES
        or not inp.is_contiguous()
    ):
        return default_nonzero(inp, as_tuple=as_tuple)
    if inp.is_neg():
        inp = inp._neg_view()
    out = _nonzero_compact(inp, inp.numel(), inp.ndim, _shape_scalars(inp))
    return out.unbind(1) if as_tuple else out
