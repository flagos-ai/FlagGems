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

"""XPU override for ``aten::_foreach_exp_`` (in-place exp over a TensorList).

The fused path is the generated candidate's kernel: a homogeneous list of at
most sixteen contiguous float tensors of one dtype and one element count is
processed by a single launch whose signature carries sixteen direct data
pointers; the 1-D program id selects the member and its tile through
``i = pid // BPT`` and a branch chain.  A partial final tile is masked, so every
element count is fused, including the small shapes where one launch instead of
one launch per member is the whole win.

Everything else keeps the shared ``_foreach_unary`` executor, which owns the
in-place contract: integral/bool promotion refusals, complex and float64,
non-contiguous views (write-through with their own strides), ``expand``-style
internal overlap, and list members that share a storage.  That also avoids the
candidate's per-tensor fallback kernels, which are slower than the grouped
executor on this backend.
"""

import logging

import torch
import triton
import triton.language as tl

from ..utils.foreach import (
    check_tensor_list,
    has_internal_overlap,
    is_flat_addressable,
    tl_dtype,
)
from ._foreach_unary import apply_unary

logger = logging.getLogger(__name__)

# Only the measured float dtypes use the fused kernel.  Integral and bool
# inputs must raise ATen's promotion error, complex keeps the shared executor,
# and float64 has no device support on this backend.
_FAST_DTYPES = frozenset({torch.float16, torch.float32, torch.bfloat16})

_FUSED_MAX = 16
_BLOCK_WIDE = 8192
_BLOCK_NARROW = 4096
_WARPS = 8

# Large homogeneous lists use the unmasked 2D-grid kernel shared by the sibling
# overrides (_foreach_tan_, _foreach_erf, _foreach_expm1): axis 0 selects the
# tensor and axis 1 a chunk inside it, so the accesses lower to block-DMA
# instead of the masked/branching path.  Below this size the branch-chain fused
# launch wins because the call is launch-bound.
_META_MIN_ELEMS = 1 << 18
_META_BLOCK = 131_072
_META_WARPS = 32


@triton.jit
def _exp_meta_kernel(
    meta_ptr,
    NT: tl.constexpr,
    DT: tl.constexpr,
    n,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(0)
    chunk = tl.program_id(1)
    ptr = tl.load(meta_ptr + t).to(tl.pointer_type(DT))
    idx = chunk * BLOCK + tl.arange(0, BLOCK)
    if (chunk + 1) * BLOCK <= n:
        x = tl.load(ptr + idx)
        tl.store(ptr + idx, tl.exp(x.to(tl.float32)).to(DT))
    else:
        mask = idx < n
        x = tl.load(ptr + idx, mask=mask, other=0.0)
        tl.store(ptr + idx, tl.exp(x.to(tl.float32)).to(DT), mask=mask)


@triton.jit
def _exp_body(p, offs, n, NOMASK: tl.constexpr):
    """exp of one tensor's tile; no predication when the tile is full."""
    if NOMASK:
        x = tl.load(p + offs).to(tl.float32)
        tl.store(p + offs, tl.exp(x).to(p.dtype.element_ty))
    else:
        mask = offs < n
        x = tl.load(p + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(p + offs, tl.exp(x).to(p.dtype.element_ty), mask=mask)


@triton.jit
def _exp_fused(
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
    BPT,
    NOMASK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid // BPT
    offs = (pid - i * BPT) * BLOCK + tl.arange(0, BLOCK)
    if i == 0:
        _exp_body(p0, offs, n, NOMASK)
    elif i == 1:
        _exp_body(p1, offs, n, NOMASK)
    elif i == 2:
        _exp_body(p2, offs, n, NOMASK)
    elif i == 3:
        _exp_body(p3, offs, n, NOMASK)
    elif i == 4:
        _exp_body(p4, offs, n, NOMASK)
    elif i == 5:
        _exp_body(p5, offs, n, NOMASK)
    elif i == 6:
        _exp_body(p6, offs, n, NOMASK)
    elif i == 7:
        _exp_body(p7, offs, n, NOMASK)
    elif i == 8:
        _exp_body(p8, offs, n, NOMASK)
    elif i == 9:
        _exp_body(p9, offs, n, NOMASK)
    elif i == 10:
        _exp_body(p10, offs, n, NOMASK)
    elif i == 11:
        _exp_body(p11, offs, n, NOMASK)
    elif i == 12:
        _exp_body(p12, offs, n, NOMASK)
    elif i == 13:
        _exp_body(p13, offs, n, NOMASK)
    elif i == 14:
        _exp_body(p14, offs, n, NOMASK)
    else:
        _exp_body(p15, offs, n, NOMASK)


def _geometry(tensors):
    """Tile width for the fused launch.

    Two tiles exist because the measured program-count response differs: small
    lists are launch-bound and prefer the narrow tile plus more programs, while
    the large shapes saturate bandwidth with the wide tile.  The predicate is
    on element count alone, so every float dtype (including float32) takes the
    fused path at every size; a partial final tile is masked.
    """
    numel = tensors[0].numel()
    return _BLOCK_WIDE if numel >= _BLOCK_WIDE else _BLOCK_NARROW


def _is_fusable(tensors):
    """Whether one fused launch reproduces the per-tensor in-place semantics.

    Requires a non-empty list of at most ``_FUSED_MAX`` contiguous float
    members with one dtype, one element count and one device, no internally
    overlapping view, and pairwise disjoint storages.  Anything else keeps the
    shared executor, which owns those contracts.
    """
    if not tensors or len(tensors) > _FUSED_MAX:
        return False
    first = tensors[0]
    dtype = first.dtype
    n = first.numel()
    device = first.device
    if dtype not in _FAST_DTYPES or n == 0:
        return False
    storages = set()
    for t in tensors:
        if t.dtype is not dtype or t.numel() != n or t.device != device:
            return False
        if not t.is_contiguous() or has_internal_overlap(t):
            return False
        storage = t.untyped_storage().data_ptr()
        if storage in storages:
            # Two members share a storage: in-place ordering is observable.
            return False
        storages.add(storage)
    return True


def _launch_meta(tensors):
    """One unmasked 2D-grid launch over an equal-size contiguous float list."""
    n = tensors[0].numel()
    meta = torch.tensor([t.data_ptr() for t in tensors], dtype=torch.int64).to(
        tensors[0].device, non_blocking=True
    )
    grid = (len(tensors), triton.cdiv(n, _META_BLOCK))
    _exp_meta_kernel[grid](
        meta,
        len(tensors),
        tl_dtype(tensors[0].dtype),
        n,
        BLOCK=_META_BLOCK,
        num_warps=_META_WARPS,
        unroll_num=16,
        buffer_size_limit=8192,
        isCloseMemoryAsync=False,
    )


def _launch_fused(tensors):
    n = len(tensors)
    last = tensors[-1]
    args = (
        tensors[0],
        tensors[1] if n > 1 else last,
        tensors[2] if n > 2 else last,
        tensors[3] if n > 3 else last,
        tensors[4] if n > 4 else last,
        tensors[5] if n > 5 else last,
        tensors[6] if n > 6 else last,
        tensors[7] if n > 7 else last,
        tensors[8] if n > 8 else last,
        tensors[9] if n > 9 else last,
        tensors[10] if n > 10 else last,
        tensors[11] if n > 11 else last,
        tensors[12] if n > 12 else last,
        tensors[13] if n > 13 else last,
        tensors[14] if n > 14 else last,
        last,
    )
    numel = tensors[0].numel()
    block = _geometry(tensors)
    bpt = triton.cdiv(numel, block)
    nomask = (numel % block) == 0
    _exp_fused[(bpt * n,)](
        *args, numel, bpt, NOMASK=nomask, BLOCK=block, num_warps=_WARPS
    )


def _foreach_exp_(self):
    """In-place ``aten::_foreach_exp_`` over a TensorList."""
    logger.debug("GEMS_KUNLUNXIN _FOREACH_EXP_")
    tensors = check_tensor_list(self)
    if _is_fusable(tensors):
        if tensors[0].numel() >= _META_MIN_ELEMS:
            _launch_meta(tensors)
        else:
            _launch_fused(tensors)
        # The kernels write through raw pointers, so the dispatcher does not
        # bump the version counters for the in-place schema.  Match ATen: one
        # bump per list member (a shared counter for views) so saved tensors
        # are invalidated.
        torch.autograd.graph.increment_version(tensors)
    else:
        # The shared executor stages non-flat-addressable views through a
        # contiguous copy and writes them back with ``copy_``, which already
        # bumps their version.  Bump only the members it wrote through a raw
        # pointer, so each list entry gets exactly one bump as in ATen.
        direct = [t for t in tensors if is_flat_addressable(t)]
        apply_unary("exp", tensors, inplace=True)
        if direct:
            torch.autograd.graph.increment_version(direct)
    return None
