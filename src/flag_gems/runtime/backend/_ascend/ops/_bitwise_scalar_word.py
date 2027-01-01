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

"""Packed 32-bit word kernels for the Ascend bitwise scalar operators.

Bitwise AND / OR / XOR with a constant scalar is bit-granular, so a contiguous
tensor can be streamed as 32-bit words after replicating the scalar into every
lane of a word on the host (``0x01010101`` for bool, ``s | s << 16`` for
int16).  That quartets the DMA and vector-lane count for the narrow dtypes and
keeps the kernels at the memory roofline; the persistent grid is capped at the
vector-core count so the per-program launch cost does not dominate the
mid-size shapes.
"""

import torch
import torch_npu  # noqa: F401  (must precede triton import on Ascend)
import triton
import triton.language as tl

from ..utils import get_vector_core_count

OP_AND = 0
OP_OR = 1
OP_XOR = 2

_MAX_GRID = 65535
_BLOCK = 4096
_MIN_BLOCK = 64

_PACKED_DTYPES = (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32)


@triton.jit
def _bit_scalar_word_kernel(a_ptr, o_ptr, nw, s, BLOCK: tl.constexpr, OP: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    nblk = tl.cdiv(nw, BLOCK)
    lane = tl.arange(0, BLOCK)
    for blk in range(pid, nblk, nprog):
        off = blk.to(tl.int64) * BLOCK + lane
        m = off < nw
        x = tl.load(a_ptr + off, mask=m, other=0)
        if OP == 0:
            r = x & s
        elif OP == 1:
            r = x | s
        else:
            r = x ^ s
        tl.store(o_ptr + off, r, mask=m)


def pack_scalar(scalar, per):
    """Replicate *scalar* into every lane of a 32-bit word."""
    bits = 32 // per
    v = int(scalar) & ((1 << bits) - 1)
    word = 0
    for i in range(per):
        word |= v << (bits * i)
    if word >= (1 << 31):
        word -= 1 << 32
    return word


def words(tensor):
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


def launch_scalar_word(a, out, scalar, op):
    """Run ``out = a OP scalar`` on packed words if expressible, else False."""
    if not a.is_contiguous() or a.dtype not in _PACKED_DTYPES:
        return False
    aw, per = words(a)
    if aw is None:
        return False
    ow, _ = words(out)
    nw = aw.numel()
    if nw == 0:
        return True
    word = pack_scalar(scalar, per)
    blk = _BLOCK
    if nw < blk:
        blk = _MIN_BLOCK
        while blk < nw:
            blk <<= 1
    cores = get_vector_core_count(a.device, default=0) or _MAX_GRID
    grid = min(triton.cdiv(nw, blk), cores)
    _bit_scalar_word_kernel[(grid,)](aw, ow, nw, word, BLOCK=blk, OP=op)
    return True
