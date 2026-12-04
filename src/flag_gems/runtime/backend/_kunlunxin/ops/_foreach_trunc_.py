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

"""Kunlunxin vendor override for ``aten::_foreach_trunc_`` (in-place).

The generic executor visits the list with a masked load/store and reloads each
tensor pointer from a device-side metadata buffer.  For a homogeneous list of
equal, dense tensors that indirection is the whole cost: the native op issues
one kernel per element, and the generic path is launch-bound on the small shapes
used by the foreach benchmark.

This module serves that homogeneous float case with a single 2-D-grid Triton
launch (axis 0 = element tile, axis 1 = list index).  The tensor pointer is a
scalar kernel argument selected by a uniform ``if``/``elif`` chain, so the
backend keeps the wide block-DMA lowering.  The truncation body is selected by
a ``MODE`` constexpr:

* MODE 1 (float32): integer bit masking of the exponent field.
* MODE 2 (float16): the same masking on the 16-bit exponent field.
* MODE 3 (float16, large tensors): two halves ride in one int32 lane, removed by
  a zero-copy ``view(torch.int32)``.
* MODE 0 (bfloat16): ``libdevice.trunc`` in fp32, cast back to bf16.

Both masking modes are bit-exact against ``torch.trunc`` for every finite input,
including ``+-0.0``, subnormals, ``|x| >= 2**23`` and Inf; NaN payloads are
preserved.  ``MODE 0`` is exact for bfloat16 because every bf16 value is exactly
representable in fp32.

Everything the fast path does not cover -- other dtypes (including the integral
dtypes the master table also accepts), mixed dtypes/numerics/devices, views that
are not flat-addressable, tensors with internal overlap, and empty lists --
delegates to the generic executor unchanged, so validation and error messages
stay identical to the master implementation.  The fast path is gated here rather
than in the kernel because the master executor is the reference for every
contract the fast path does not implement; in particular, the integral/fp64
table rows and the staged strided copy are handled there.
"""

import logging

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flag_gems.ops._foreach_unary import apply_unary
from flag_gems.utils.foreach import check_tensor_list, has_internal_overlap

logger = logging.getLogger(f"flag_gems.ops.{__name__.rsplit('.', 1)[-1]}")

BLOCK = 4096
BLOCK_LARGE = 16384
LARGE_NUMEL = 1 << 20
ARITY = 16

# Dtypes served by the fused launch.  float64 is absent on this backend and the
# integral rows keep the generic executor's promotion/casting contract.
_FAST_DTYPES = (torch.float16, torch.float32, torch.bfloat16)


def _pick_block(n):
    """Tile size is numel-keyed: a tile larger than the tensor wastes masked-off
    work on the launch-bound tiny shapes, while the large shapes want more
    elements per program to amortize per-program staging."""
    return BLOCK_LARGE if n >= LARGE_NUMEL else BLOCK


@triton.jit
def _trunc_fused16(
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    p8,
    p9,
    p10,
    p11,
    p12,
    p13,
    p14,
    p15,
    n,
    MODE: tl.constexpr,
    EVEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(1)
    p = p0
    if t == 1:
        p = p1
    elif t == 2:
        p = p2
    elif t == 3:
        p = p3
    elif t == 4:
        p = p4
    elif t == 5:
        p = p5
    elif t == 6:
        p = p6
    elif t == 7:
        p = p7
    elif t == 8:
        p = p8
    elif t == 9:
        p = p9
    elif t == 10:
        p = p10
    elif t == 11:
        p = p11
    elif t == 12:
        p = p12
    elif t == 13:
        p = p13
    elif t == 14:
        p = p14
    elif t == 15:
        p = p15
    offs = tl.max_contiguous(tl.program_id(0) * BLOCK + tl.arange(0, BLOCK), BLOCK)
    if EVEN:
        x = tl.load(p + offs)
    else:
        x = tl.load(p + offs, mask=offs < n, other=0.0)
    if MODE == 1:
        # fraction bits = 150 - e. -1 << c equals ~((1 << c) - 1), so one shift
        # replaces shift/subtract/not; the clamp only has to keep the shift in
        # range. Below exponent field 127 the magnitude is < 1, so the result is
        # +-0.0 and only the sign bit survives.
        u = x.to(tl.int32, bitcast=True)
        e = (u >> 23) & 0xFF
        c = tl.minimum(tl.maximum(150 - e, 0), 31)
        r = u & (-1 << c)
        y = tl.where(e < 127, u & (-2147483648), r).to(tl.float32, bitcast=True)
    elif MODE == 2:
        # float16 exponent field 15, 10 mantissa bits, same construction:
        # fraction bits = 25 - e, result is +-0.0 below exponent field 15.
        b = x.to(tl.uint16, bitcast=True).to(tl.int32)
        e = (b >> 10) & 0x1F
        c = tl.minimum(tl.maximum(25 - e, 0), 31)
        r = b & (-1 << c)
        r = tl.where(e < 15, b & 0x8000, r)
        y = r.to(tl.uint16).to(tl.float16, bitcast=True)
    elif MODE == 3:
        # Two float16 halves ride in one int32 lane (the pointer is a zero-copy
        # int32 view of an fp16 tensor), so the widen/narrow conversion pair that
        # MODE 2 needs -- and that Triton cannot elide, because it promotes every
        # int16 expression to int32 -- disappears entirely.
        # `hi` is deliberately not masked to 16 bits: every use either reads bits
        # 10..14 or 15, or is shifted left by 16 (which discards its high bits).
        # No upper clamp is needed on c because 25 - e <= 25 for a 5-bit exponent.
        u = x.to(tl.int32, bitcast=True)
        lo = u & 0xFFFF
        hi = u >> 16
        elo = (lo >> 10) & 0x1F
        ehi = (hi >> 10) & 0x1F
        cl = tl.maximum(25 - elo, 0)
        ch = tl.maximum(25 - ehi, 0)
        rl = lo & (-1 << cl)
        rh = hi & (-1 << ch)
        rl = tl.where(elo < 15, lo & 0x8000, rl)
        rh = tl.where(ehi < 15, hi & 0x8000, rh)
        y = rl | (rh << 16)
    else:
        y = libdevice.trunc(x.to(tl.float32))
    if EVEN:
        tl.store(p + offs, y.to(x.dtype))
    else:
        tl.store(p + offs, y.to(x.dtype), mask=offs < n)


def _fast_path_ok(tensors):
    """Preconditions the fused launch (and only it) is allowed to assume.

    A mismatch here falls back to the master executor rather than to any of the
    candidate's experimental general paths: in-place must never silently leave a
    tensor unwritten.
    """
    first = tensors[0]
    dtype = first.dtype
    n = first.numel()
    if dtype not in _FAST_DTYPES or n == 0:
        return False
    device = first.device
    for t in tensors:
        if t.dtype is not dtype or t.numel() != n or t.device != device:
            return False
        if not t.is_contiguous() or has_internal_overlap(t):
            return False
    if dtype is torch.float16 and n >= LARGE_NUMEL:
        # MODE 3 views the fp16 tensor as int32, which requires an even trailing
        # dimension on every element (equal numel alone does not imply it).
        if any(t.shape[-1] % 2 for t in tensors):
            return False
    return True


def _run_fast(tensors):
    """One fused launch for a homogeneous contiguous float list (in-place)."""
    first = tensors[0]
    n = first.numel()
    blk = _pick_block(n)
    if first.dtype is torch.float32:
        mode = 1
    elif first.dtype is torch.float16:
        mode = 3 if n >= LARGE_NUMEL else 2
    else:
        mode = 0

    cnt = len(tensors)
    if mode == 3:
        n2 = n >> 1
        even = n2 % blk == 0
        nblk = (n2 + blk - 1) // blk
        views = [t.view(torch.int32) for t in tensors]
        if cnt <= ARITY:
            pad = views + [views[0]] * (ARITY - cnt)
            _trunc_fused16[(nblk, cnt)](*pad, n2, 3, even, BLOCK=blk, num_warps=8)
            return
        for i in range(0, cnt, ARITY):
            chunk = views[i : i + ARITY]
            m = len(chunk)
            pad = chunk + [chunk[0]] * (ARITY - m)
            _trunc_fused16[(nblk, m)](*pad, n2, 3, even, BLOCK=blk, num_warps=8)
        return

    even = n % blk == 0
    nblk = (n + blk - 1) // blk
    if cnt <= ARITY:
        pad = tensors + [first] * (ARITY - cnt)
        _trunc_fused16[(nblk, cnt)](*pad, n, mode, even, BLOCK=blk, num_warps=8)
        return
    for i in range(0, cnt, ARITY):
        chunk = tensors[i : i + ARITY]
        m = len(chunk)
        pad = chunk + [chunk[0]] * (ARITY - m)
        _trunc_fused16[(nblk, m)](*pad, n, mode, even, BLOCK=blk, num_warps=8)


def _foreach_trunc_(self):
    tensors = check_tensor_list(self)
    logger.debug("GEMS_KUNLUNXIN _FOREACH_TRUNC_")
    if _fast_path_ok(tensors):
        _run_fast(tensors)
    else:
        apply_unary("trunc", tensors, inplace=True)
    # The in-place schema is ``-> ()``; returning the list makes the dispatcher
    # reject the kernel.
    return None
