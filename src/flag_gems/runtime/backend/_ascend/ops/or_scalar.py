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

"""or_scalar (__or__.Scalar) for Ascend.

The generic ``flag_gems.ops.or_scalar.or_scalar`` wrapper imports
``bitwise_or_scalar`` from ``flag_gems.ops.bitwise_or`` at import time, so on
Ascend it binds the generic pointwise function before the backend override is
installed and never reaches the Ascend kernel (0.28-0.87x of ATen in the
baseline).

Bitwise OR with a constant scalar is bit-granular, so a contiguous tensor can
be processed as 32-bit words: the scalar is replicated into every lane of a
32-bit word on the host (``0x01010101`` for bool, ``s | s << 16`` for int16)
and the kernel streams ``int32`` words through a persistent grid capped at the
vector-core count.  That keeps the narrow dtypes at the memory roofline and
quter-s the DMA/lane count for int16 and bool.  Layouts the packed path cannot
express bit-exactly (non-contiguous, numel not divisible by the packing
factor, out-of-promotion bool scalar, int64) fall back to the existing Ascend
``bitwise_or_scalar`` kernel or the generic pointwise implementation.
"""

import logging

import torch
import torch_npu  # noqa: F401  (must precede triton import on Ascend)
import triton
import triton.language as tl

from flag_gems.ops.or_scalar import or_scalar as _generic_or_scalar

from ..utils import get_vector_core_count
from .bitwise_or_scalar import bitwise_or_scalar as _ascend_bitwise_or_scalar

logger = logging.getLogger(__name__)

_MAX_GRID = 65535
_BLOCK = 4096
_MIN_BLOCK = 64


@triton.jit
def _or_scalar_word_kernel(a_ptr, o_ptr, nw, s, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    nblk = tl.cdiv(nw, BLOCK)
    lane = tl.arange(0, BLOCK)
    for blk in range(pid, nblk, nprog):
        off = blk.to(tl.int64) * BLOCK + lane
        m = off < nw
        x = tl.load(a_ptr + off, mask=m, other=0)
        tl.store(o_ptr + off, x | s, mask=m)


def _pack_scalar(scalar, per):
    """Replicate *scalar* into every lane of a 32-bit word."""
    bits = 32 // per
    v = int(scalar) & ((1 << bits) - 1)
    word = 0
    for i in range(per):
        word |= v << (bits * i)
    if word >= (1 << 31):
        word -= 1 << 32
    return word


def _words(tensor):
    """Zero-copy int32 view of a contiguous tensor plus its packing factor."""
    es = tensor.element_size()
    if es == 4:
        return tensor.reshape(-1), 1
    if es in (1, 2):
        per = 4 // es
        if tensor.numel() % per != 0:
            return None, 0
        return tensor.reshape(-1).view(torch.int32), per
    return None, 0


def _one_shot(a, out):
    nw = a.numel()
    blk = _BLOCK
    if nw < blk:
        blk = _MIN_BLOCK
        while blk < nw:
            blk <<= 1
    cores = get_vector_core_count(a.device, default=0) or _MAX_GRID
    grid = min(triton.cdiv(nw, blk), cores)
    return grid, blk


def or_scalar(self, other):
    logger.debug("GEMS_ASCEND OR_SCALAR")
    if (
        isinstance(self, torch.Tensor)
        and not isinstance(other, torch.Tensor)
        and isinstance(other, (bool, int))
        and self.is_contiguous()
        and self.dtype
        in (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32)
        and not (self.dtype == torch.bool and not isinstance(other, bool))
    ):
        aw, per = _words(self)
        if aw is not None:
            out = torch.empty_like(self)
            ow, _ = _words(out)
            if aw.numel() > 0:
                word = _pack_scalar(other, per)
                grid, blk = _one_shot(aw, ow)
                _or_scalar_word_kernel[(grid,)](aw, ow, aw.numel(), word, BLOCK=blk)
            return out
        if self.dtype != torch.bool:
            return _ascend_bitwise_or_scalar(self, other)
    return _generic_or_scalar(self, other)
