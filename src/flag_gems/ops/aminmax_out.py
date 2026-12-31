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

logger = logging.getLogger(__name__)


def aminmax_out(self, dim=None, keepdim=False, *, min, max):
    logger.debug("GEMS AMINMAX_OUT")
    rank = self.ndim or 1
    if dim is not None and not -rank <= dim < rank:
        raise IndexError(f"Dimension out of range for aminmax: {dim}")
    if min.dtype != self.dtype or max.dtype != self.dtype:
        raise RuntimeError("aminmax.out: output dtype must match the input")
    if min.device != self.device or max.device != self.device:
        raise RuntimeError("aminmax.out: outputs must be on the input device")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (self, min, max)):
        raise RuntimeError("aminmax.out does not support automatic differentiation")

    if self.ndim == 0:
        dim = None
    if dim is None:
        if self.numel() == 0:
            raise RuntimeError("aminmax(): cannot reduce an empty tensor")
        # CUDA's whole-tensor reduction returns scalars even with keepdim.
        keepdim = keepdim and flag_gems.device != "cuda"
        shape = [1] * self.ndim if keepdim else []
    else:
        if self.size(dim) == 0:
            raise IndexError("aminmax: Expected reduction dim to have non-zero size")
        shape = list(self.shape)
        if keepdim:
            shape[dim] = 1
        else:
            shape.pop(dim)

    outputs = (min, max)
    for dst in outputs:
        if dst.shape != tuple(shape):
            dst.resize_(shape)
    if not min.numel():
        return outputs

    # The reduction writes flat rows. Stage strided destinations so adjacent
    # storage remains untouched, and expose the singleton axis to the kernel.
    buffers = tuple(t if t.is_contiguous() else t.new_empty(shape) for t in outputs)
    stored = buffers
    if dim is not None and not keepdim:
        stored = tuple(t.unsqueeze(dim) for t in buffers)
    # Ascend may lose int64 extrema on the masked tail of a column reduction.
    # Reduce contiguous rows instead, preserving the order of the other axes.
    if (
        self.device.type == "npu"
        and self.dtype == torch.int64
        and dim is not None
        and self.is_contiguous()
        and self.stride(dim) != 1
    ):
        self = self.movedim(dim, -1).contiguous()
        stored = tuple(t.movedim(dim, -1) for t in stored)
        dim = -1
    flag_gems.aminmax(self, dim=dim, keepdim=dim is not None or keepdim, out=stored)
    for dst, buf in zip(outputs, buffers):
        if dst is not buf:
            flag_gems.copy_(dst, buf)
    return outputs
