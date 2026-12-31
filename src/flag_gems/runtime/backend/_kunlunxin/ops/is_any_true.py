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
import warnings

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)
# The generic large-input path uses a scalar ``tl.atomic_or``; on the XPU
# triton compiler a scalar atomic fed by a reduction fails to tune its buffer
# size or spins during compilation.  Stream tiles inside one program instead
# and store the reduced flag once.  Zero-element inputs also skip the launch:
# an all-false load mask leaves the scalar store unwritten on this backend.
_SINGLE_MAX = 65536
_BLOCK = 8192


@triton.jit
def _any_kernel(
    src,
    dst,
    n,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    CONTIG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.arange(0, BLOCK).to(tl.int64)
    acc = tl.zeros((BLOCK,), tl.int32)
    for start in range(0, n, BLOCK):
        idx = start + lane
        if CONTIG:
            offset = idx
        else:
            rem = idx
            offset = tl.full((BLOCK,), 0, tl.int64)
            for d in tl.static_range(len(SHAPE) - 1, -1, -1):
                offset += (rem % SHAPE[d]) * STRIDES[d]
                rem = rem // SHAPE[d]
        # Bool tensors may contain noncanonical nonzero bytes; interpret every
        # nonzero byte as true, as the native reduction does.
        value = tl.load(src.to(tl.pointer_type(tl.int8)) + offset, idx < n, other=0)
        acc = tl.maximum(acc, (value != 0).to(tl.int32))
    result = tl.max(acc, 0)
    tl.store(dst, result.to(tl.int8))


def is_any_true(self):
    """Reduce every logical boolean element, including arbitrary-rank views."""
    logger.debug("GEMS_KUNLUNXIN IS_ANY_TRUE")
    logger.debug("GEMS KUNLUNXIN _IS_ANY_TRUE")
    if not isinstance(self, torch.Tensor):
        raise TypeError("_is_any_true: self must be a Tensor")
    if self.dtype != torch.bool:
        raise RuntimeError("_is_any_true: input must be a bool tensor")
    n = self.numel()
    with torch_device_fn.device(self.device):
        if n == 0:
            return torch.zeros((), dtype=torch.bool, device=self.device)
        output = torch.empty((), dtype=torch.bool, device=self.device)
        if n > _SINGLE_MAX:
            block, warps = _BLOCK, 4
        else:
            block = max(16, triton.next_power_of_2(n))
            warps = max(1, min(32, block // 256))
        _any_kernel[(1,)](
            self,
            output,
            n,
            SHAPE=tuple(self.shape),
            STRIDES=self.stride(),
            CONTIG=self.is_contiguous(),
            BLOCK=block,
            num_warps=warps,
        )
    return output


def _is_any_true(self):
    warnings.warn(
        "_is_any_true is deprecated and will be removed in a future release; "
        "use is_any_true instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return is_any_true(self)
