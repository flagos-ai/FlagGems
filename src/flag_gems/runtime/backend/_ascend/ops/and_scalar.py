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

"""and_scalar (__and__.Scalar) for Ascend.

The generic ``flag_gems.ops.and_scalar.and_scalar`` wrapper imports
``bitwise_and_scalar`` from ``flag_gems.ops.bitwise_and`` at import time, so on
Ascend it binds the generic pointwise function before the backend override is
installed and never reaches the Ascend kernel (2.0-4.4x baseline).

Bitwise AND with a constant scalar is bit-granular, so a contiguous tensor can
be processed as 32-bit words: the scalar is replicated into every lane of a
32-bit word on the host (``0x01010101`` for bool, ``s | s << 16`` for int16)
and the kernel streams ``int32`` words through a persistent grid capped at the
vector-core count.  Layouts the packed path cannot express bit-exactly
(non-contiguous, numel not divisible by the packing factor, bool tensor with a
non-bool scalar, int64) fall back to the generic implementation.
"""

import logging

import torch
import torch_npu  # noqa: F401  (must precede triton import on Ascend)
import triton
import triton.language as tl

from flag_gems.ops.and_scalar import and_scalar as _generic_and_scalar

from ..utils import get_vector_core_count

logger = logging.getLogger(__name__)

_MAX_GRID = 65535
_BLOCK = 4096
_MIN_BLOCK = 64

_PACKED_DTYPES = (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32)


@triton.jit
def _and_scalar_word_kernel(a_ptr, o_ptr, nw, s, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    nblk = tl.cdiv(nw, BLOCK)
    lane = tl.arange(0, BLOCK)
    for blk in range(pid, nblk, nprog):
        off = blk.to(tl.int64) * BLOCK + lane
        m = off < nw
        x = tl.load(a_ptr + off, mask=m, other=0)
        tl.store(o_ptr + off, x & s, mask=m)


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


def _launch_packed(a, out, scalar):
    if not a.is_contiguous() or a.dtype not in _PACKED_DTYPES:
        return False
    aw, per = _words(a)
    if aw is None:
        return False
    ow, _ = _words(out)
    nw = aw.numel()
    if nw == 0:
        return True
    word = _pack_scalar(scalar, per)
    blk = _BLOCK
    if nw < blk:
        blk = _MIN_BLOCK
        while blk < nw:
            blk <<= 1
    cores = get_vector_core_count(a.device, default=0) or _MAX_GRID
    grid = min(triton.cdiv(nw, blk), cores)
    _and_scalar_word_kernel[(grid,)](aw, ow, nw, word, BLOCK=blk)
    return True


def and_scalar(self, other):
    logger.debug("GEMS_ASCEND AND_SCALAR")
    if (
        isinstance(self, torch.Tensor)
        and not isinstance(other, torch.Tensor)
        and isinstance(other, (bool, int))
        and not (self.dtype == torch.bool and not isinstance(other, bool))
    ):
        out = torch.empty_like(self)
        if _launch_packed(self, out, other):
            return out
    return _generic_and_scalar(self, other)
