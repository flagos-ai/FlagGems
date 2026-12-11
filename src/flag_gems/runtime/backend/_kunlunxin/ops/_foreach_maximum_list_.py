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

"""foreach_maximum_list_ : in-place elementwise maximum over paired tensor lists.

Dispatch:
  * numel <= _FUSE_LIMIT (launch-bound): one launch per equal-numel group with
    grid = (cdiv(numel, BLOCK), len(group)); axis 1 selects the pair through a
    uniform runtime branch, so every program runs exactly one slot body.
  * numel > _FUSE_LIMIT (bandwidth-bound): one streaming launch per pair, so
    every launch touches a single read/read/write stream triple.
  * heterogeneous numels are grouped by numel so that each launch has exactly one
    size scalar (one mask).

The elementwise selection uses ``(x > y) ? x : y``, the same form the shared
generic executor's pointwise path lowers to, so fast-path numeric semantics
(including NaN and signed zero) match the existing FlagGems implementation.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops._foreach_binary import (
    _foreach_maximum__List as _generic_maximum_list,
)

_BLOCK = 4096
_PAIR_BLOCK = 16384
_PAIR_WARPS = 4
_FUSE_LIMIT = 65536


@triton.jit
def _one(a, b, n, idx, MASKED: tl.constexpr):
    m = idx < n
    if MASKED:
        x = tl.load(a + idx, mask=m)
        y = tl.load(b + idx, mask=m)
    else:
        x = tl.load(a + idx)
        y = tl.load(b + idx)
    r = tl.where(x > y, x, y)
    if MASKED:
        tl.store(a + idx, r, mask=m)
    else:
        tl.store(a + idx, r)


@triton.jit
def _k4(
    a0,
    a1,
    a2,
    a3,
    b0,
    b1,
    b2,
    b3,
    n,
    BLOCK: tl.constexpr,
    NT: tl.constexpr,
    MASKED: tl.constexpr,
):
    j = tl.program_id(1)
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if j == 0:
        _one(a0, b0, n, idx, MASKED)
    if j == 1:
        _one(a1, b1, n, idx, MASKED)
    if j == 2:
        _one(a2, b2, n, idx, MASKED)
    if j == 3:
        _one(a3, b3, n, idx, MASKED)


@triton.jit
def _k16(
    a0,
    a1,
    a2,
    a3,
    a4,
    a5,
    a6,
    a7,
    a8,
    a9,
    a10,
    a11,
    a12,
    a13,
    a14,
    a15,
    b0,
    b1,
    b2,
    b3,
    b4,
    b5,
    b6,
    b7,
    b8,
    b9,
    b10,
    b11,
    b12,
    b13,
    b14,
    b15,
    n,
    BLOCK: tl.constexpr,
    NT: tl.constexpr,
    MASKED: tl.constexpr,
):
    j = tl.program_id(1)
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if j == 0:
        _one(a0, b0, n, idx, MASKED)
    if j == 1:
        _one(a1, b1, n, idx, MASKED)
    if j == 2:
        _one(a2, b2, n, idx, MASKED)
    if j == 3:
        _one(a3, b3, n, idx, MASKED)
    if j == 4:
        _one(a4, b4, n, idx, MASKED)
    if j == 5:
        _one(a5, b5, n, idx, MASKED)
    if j == 6:
        _one(a6, b6, n, idx, MASKED)
    if j == 7:
        _one(a7, b7, n, idx, MASKED)
    if j == 8:
        _one(a8, b8, n, idx, MASKED)
    if j == 9:
        _one(a9, b9, n, idx, MASKED)
    if j == 10:
        _one(a10, b10, n, idx, MASKED)
    if j == 11:
        _one(a11, b11, n, idx, MASKED)
    if j == 12:
        _one(a12, b12, n, idx, MASKED)
    if j == 13:
        _one(a13, b13, n, idx, MASKED)
    if j == 14:
        _one(a14, b14, n, idx, MASKED)
    if j == 15:
        _one(a15, b15, n, idx, MASKED)


@triton.jit
def _pair_full(a, b, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(a + idx)
    y = tl.load(b + idx)
    r = tl.where(x > y, x, y)
    tl.store(a + idx, r)


@triton.jit
def _pair_masked(a, b, n, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = idx < n
    x = tl.load(a + idx, mask=m)
    y = tl.load(b + idx, mask=m)
    r = tl.where(x > y, x, y)
    tl.store(a + idx, r, mask=m)


@triton.jit
def _pair_kernel_scalar(a, val, n, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = idx < n
    x = tl.load(a + idx, mask=m)
    r = tl.where(x > val, x, val)
    tl.store(a + idx, r, mask=m)


def _pair_launch(a, b, numel):
    """One streaming launch per pair (bandwidth-bound bucket)."""
    block = _PAIR_BLOCK
    nw = _PAIR_WARPS
    if numel % block:
        grid = ((numel + block - 1) // block,)
        for j in range(len(a)):
            _pair_masked[grid](a[j], b[j], numel, BLOCK=block, num_warps=nw)
    else:
        grid = (numel // block,)
        for j in range(len(a)):
            _pair_full[grid](a[j], b[j], BLOCK=block, num_warps=nw)


def _group_launch(a, b, numel):
    """One launch for a group of pairs that all share `numel` elements."""
    block = _BLOCK if numel >= _BLOCK else 1 << (numel - 1).bit_length()
    masked = (numel % block) != 0
    tiles = numel // block if not masked else numel // block + 1
    while True:
        k = len(a)
        if k <= 4:
            pad = 4 - k
            aa = a + [a[0]] * pad if pad else a
            bb = b + [b[0]] * pad if pad else b
            _k4[(tiles, k)](*aa, *bb, numel, BLOCK=block, NT=k, MASKED=masked)
            return
        if k <= 16:
            pad = 16 - k
            aa = a + [a[0]] * pad if pad else a
            bb = b + [b[0]] * pad if pad else b
            _k16[(tiles, k)](*aa, *bb, numel, BLOCK=block, NT=k, MASKED=masked)
            return
        _k16[(tiles, 16)](*a[:16], *b[:16], numel, BLOCK=block, NT=16, MASKED=masked)
        a = a[16:]
        b = b[16:]


def run(self, other):
    if not isinstance(self, list):
        self = [self] if not isinstance(self, tuple) else list(self)
    k = len(self)
    if k == 0:
        return None

    if isinstance(other, tuple):
        other = list(other)
    elif not isinstance(other, list):
        other = [other] * k

    if len(other) != k:
        raise RuntimeError(
            "foreach_maximum_list_: self and other must have the same length"
        )

    if not torch.is_tensor(other[0]):
        block = _BLOCK
        for j in range(k):
            s = self[j].numel()
            if s <= 0:
                continue
            _pair_kernel_scalar[((s + block - 1) // block,)](
                self[j], float(other[j]), s, BLOCK=block
            )
        return None

    sizes = [t.numel() for t in self]
    top = 0
    prev = -1
    same = True
    for s in sizes:
        if s > top:
            top = s
        if s != prev:
            if prev >= 0:
                same = False
            prev = s
    if top == 0:
        return None

    if same:
        if top > _FUSE_LIMIT:
            _pair_launch(self, other, top)
        else:
            _group_launch(self, other, top)
        return None

    groups = {}
    for j, s in enumerate(sizes):
        if s:
            groups.setdefault(s, []).append(j)
    for s, js in groups.items():
        a = [self[j] for j in js]
        b = [other[j] for j in js]
        if s > _FUSE_LIMIT:
            _pair_launch(a, b, s)
        else:
            _group_launch(a, b, s)
    return None


logger = logging.getLogger(__name__)

_FAST_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _fast_path_eligible(self, other) -> bool:
    """Only take the flat-index kernel for the layout it was written for.

    The generic executor stages non-contiguous operands to dense logical order
    and validates list length/element types; this candidate addresses memory
    directly, so anything outside equal-shaped contiguous same-dtype tensor
    pairs falls back to it instead of being silently mis-indexed.
    """
    if not isinstance(self, (list, tuple)) or not isinstance(other, (list, tuple)):
        return False
    if len(self) == 0 or len(self) != len(other):
        return False
    for a, b in zip(self, other):
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
            return False
        if a.dtype not in _FAST_DTYPES or b.dtype is not a.dtype:
            return False
        if a.device != b.device or a.numel() != b.numel():
            return False
        if not (a.is_contiguous() and b.is_contiguous()):
            return False
    return True


def _foreach_maximum__List(self, other):
    """XPU fast path for ``aten::_foreach_maximum_.List`` (in-place)."""
    logger.debug("GEMS_KUNLUNXIN _FOREACH_MAXIMUM_")
    if not _fast_path_eligible(self, other):
        return _generic_maximum_list(self, other)
    return run(self, other)
