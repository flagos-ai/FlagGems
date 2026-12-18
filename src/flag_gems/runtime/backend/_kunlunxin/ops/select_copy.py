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

"""Kunlunxin override of :func:`flag_gems.select_copy`.

Same kernels as the generic implementation; the launch grid is derived once
from the fixed ``BLOCK_SIZE``.
"""

import logging

import torch
import triton

from flag_gems.ops.select_copy import (
    _BLOCK_SIZE,
    _MAX_RANK,
    _select_copy_contig_kernel,
    _select_copy_strided_kernel,
)
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


def select_copy(self: torch.Tensor, dim: int, index: int):
    logger.debug("GEMS_KUNLUNXIN SELECT_COPY")

    if self.dim() == 0:
        raise RuntimeError("select() cannot be applied to a 0-dim tensor.")

    dim_size = self.size(dim)
    if index < -dim_size or index >= dim_size:
        raise RuntimeError(
            f"select(): index {index} out of range for tensor of size "
            f"[{', '.join(str(s) for s in self.shape)}] at dimension {dim}"
        )
    dim = dim % self.dim()
    index = index % dim_size

    shape = list(self.shape)
    del shape[dim]
    out = torch.empty(shape, dtype=self.dtype, device=self.device)

    n_elements = out.numel()
    if n_elements == 0:
        return out

    src_offset = index * int(self.stride(dim))
    grid = (triton.cdiv(n_elements, _BLOCK_SIZE),)

    if self.is_contiguous() and (dim == 0 or n_elements <= 1):
        with torch_device_fn.device(self.device):
            _select_copy_contig_kernel[grid](
                self.select(dim, index),
                out,
                n_elements,
                BLOCK_SIZE=_BLOCK_SIZE,
            )
        return out

    rank = self.dim()
    if rank > _MAX_RANK:
        raise RuntimeError(
            f"select_copy supports at most {_MAX_RANK} dimensions, got {rank}"
        )
    src_strides = [int(s) for s in self.stride()]
    slice_dims = list(self.shape)
    del src_strides[dim]
    del slice_dims[dim]
    src_strides = src_strides + [0] * (_MAX_RANK - len(src_strides))
    slice_dims = slice_dims + [1] * (_MAX_RANK - len(slice_dims))

    with torch_device_fn.device(self.device):
        _select_copy_strided_kernel[grid](
            self,
            out,
            *src_strides,
            *slice_dims,
            n_elements,
            src_offset,
            RANK=rank,
            BLOCK_SIZE=_BLOCK_SIZE,
        )
    return out
