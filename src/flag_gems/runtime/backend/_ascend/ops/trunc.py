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
import triton
import triton.language as tl
from torch.autograd.forward_ad import unpack_dual

from flag_gems.runtime import torch_device_fn

from ._trunc_inplace import (
    _DMA_ALIGNMENT,
    _INDEX_LIMIT,
    _INT_DTYPES,
    _PAIR_BLOCKS,
    _device_limits,
    _truncate,
    _truncate_pairs,
    _zero_gradient,
)

logger = logging.getLogger(__name__)


@triton.jit(do_not_specialize=["numel", "sizes", "strides"])
def _trunc_out(x, y, numel, sizes, strides, block: tl.constexpr):
    # Map contiguous output lanes to the input, including dense transposes,
    # views with holes and broadcasts.
    pid = tl.program_id(0)
    step = tl.num_programs(0) * block
    for start in range(pid * block, numel.to(tl.int64), step):
        index = start + tl.arange(0, block)
        valid = index < numel
        if len(sizes) == 0:
            source = index
        else:
            source = tl.full((block,), 0, tl.int64)
            remaining = index
            for axis in tl.static_range(len(sizes) - 1, -1, -1):
                size = (sizes[axis] - 3) // 2
                stride = (strides[axis] - 3) // 2
                source += (remaining % size) * stride
                remaining = remaining // size
        value = tl.load(x + source, valid, other=0)
        if not value.dtype.is_int():
            value = _truncate(value)
        tl.store(y + index, value, valid)


def _indexed_out(x, n, cores):
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    if x.is_contiguous():
        sizes, strides = (), ()
    else:
        # As in the in-place indexer, keep alignment and 1 out of JIT keys.
        sizes = tuple(2 * size + 3 for size in x.shape)
        strides = tuple(2 * stride + 3 for stride in x.stride())
    block = 1024
    grid = (min(cores, triton.cdiv(n, block)),)
    with torch_device_fn.device(x.device):
        _trunc_out[grid](x, out, n, sizes, strides, block)
    return out


def _forward(x):
    if x.dtype not in _PAIR_BLOCKS and x.dtype not in _INT_DTYPES:
        raise RuntimeError(f"trunc is not implemented for {x.dtype} on Ascend")
    n = x.numel()
    if not n:
        return torch.empty_like(x)
    block = _PAIR_BLOCKS.get(x.dtype)
    cores, _ = _device_limits(x.device)
    # Paired DMA writes every element to independent storage. The in-place
    # streaming path can skip unchanged fragments and cannot be used here.
    if (
        block
        and x.is_contiguous()
        and x.data_ptr() % _DMA_ALIGNMENT == 0
        and 2 * block * cores <= n < _INDEX_LIMIT - block * cores
    ):
        out = torch.empty_like(x)
        with torch_device_fn.device(x.device):
            _truncate_pairs[(cores,)](x, out, n, block, multibuffer=False)
    else:
        out = _indexed_out(x, n, cores)
    # The kernels see physical storage and truncation is odd.
    return out._neg_view() if x.is_neg() else out


class _TruncFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return _forward(x)

    @staticmethod
    def backward(ctx, grad):
        return _zero_gradient(grad)

    @staticmethod
    def jvp(ctx, tangent):
        return _zero_gradient(tangent)


def trunc(A):
    logger.debug("GEMS_ASCEND TRUNC")
    if (torch.is_grad_enabled() and A.requires_grad) or (
        unpack_dual(A).tangent is not None
    ):
        return _TruncFunction.apply(A)
    return _forward(A)
