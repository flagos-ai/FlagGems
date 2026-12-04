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

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_SINGLE_MAX = 65536
_BLOCK = 8192


@triton.jit
def _any_partial_kernel(
    src,
    partial,
    n,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    CONTIG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    if CONTIG:
        offset = idx
    else:
        rem = idx
        offset = tl.full((BLOCK,), 0, tl.int64)
        for d in tl.static_range(len(SHAPE) - 1, -1, -1):
            offset += (rem % SHAPE[d]) * STRIDES[d]
            rem = rem // SHAPE[d]
    value = tl.load(src.to(tl.pointer_type(tl.int8)) + offset, idx < n, other=0)
    result = tl.max((value != 0).to(tl.int32), 0)
    tl.store(partial + pid, result)


@triton.jit
def _any_final_kernel(partial, dst, nblocks, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    v = tl.load(partial + offs, offs < nblocks, other=0)
    result = tl.max(v, 0)
    tl.store(dst, result.to(tl.int8))


def _is_any_true(self):
    logger.debug("GEMS_KUNLUNXIN _IS_ANY_TRUE")
    if not isinstance(self, torch.Tensor):
        raise TypeError("_is_any_true: self must be a Tensor")
    if self.dtype != torch.bool:
        raise RuntimeError("_is_any_true: input must be a bool tensor")
    n = self.numel()
    if n == 0:
        return torch.zeros((), dtype=torch.bool, device=self.device)
    if n < _SINGLE_MAX:
        from flag_gems.ops._is_any_true import _is_any_true as _generic

        return _generic(self)
    with torch_device_fn.device(self.device):
        nblocks = triton.cdiv(n, _BLOCK)
        partial = torch.empty(nblocks, dtype=torch.int32, device=self.device)
        _any_partial_kernel[(nblocks,)](
            self,
            partial,
            n,
            SHAPE=tuple(self.shape),
            STRIDES=self.stride(),
            CONTIG=self.is_contiguous(),
            BLOCK=_BLOCK,
            num_warps=4,
        )
        out = torch.empty((), dtype=torch.bool, device=self.device)
        fblock = triton.next_power_of_2(nblocks)
        _any_final_kernel[(1,)](partial, out, nblocks, BLOCK=fblock, num_warps=1)
    return out
