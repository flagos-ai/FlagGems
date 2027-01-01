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
import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.index_reduce import (
    REDUCE_AMAX,
    REDUCE_MEAN,
    REDUCE_PROD,
    _index_is_unique,
    _index_reduce_functional,
    _index_reduce_impl,
    _index_reduce_out,
    _index_reduce_unique_kernel,
    _reduce_id,
    _restore_dim,
    _validate_args,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress

logger = logging.getLogger(__name__)

_PROD = tl.constexpr(REDUCE_PROD)
_MEAN = tl.constexpr(REDUCE_MEAN)
_AMAX = tl.constexpr(REDUCE_AMAX)


@triton.jit(debug=True)
def _link_index(Head, Next, Index, N, OUT_N, BLOCK: tl.constexpr):
    src = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    dst = tl.load(Index + src, src < N, other=0)
    in_bounds = (dst >= 0) & (dst < OUT_N)
    tl.device_assert((src >= N) | in_bounds, "index_reduce_: index out of bounds")
    valid = (src < N) & in_bounds
    # One-based positions leave zero available as the end-of-list sentinel.
    previous = tl.atomic_xchg(
        Head + dst.to(tl.int32), src + 1, sem="relaxed", mask=valid
    )
    tl.store(Next + src, previous, valid)


@triton.jit
def _combine(a, b, REDUCE: tl.constexpr):
    if REDUCE == _PROD:
        return a * b
    elif REDUCE == _MEAN:
        return a + b
    elif REDUCE == _AMAX:
        return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)
    else:
        return tl.minimum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _reduce_index_lists(
    Out,
    Src,
    Head,
    Next,
    TOTAL,
    N: tl.constexpr,
    OUT_N: tl.constexpr,
    POST: tl.constexpr,
    REDUCE: tl.constexpr,
    INCLUDE_SELF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = offset // POST % OUT_N
    src_base = offset // (OUT_N * POST) * (N * POST) + offset % POST
    pos = tl.load(Head + col, offset < TOTAL, other=0)
    hit = pos != 0
    acc = tl.load(Src + src_base + (pos - 1) * POST, hit, other=0).to(tl.float32)
    if INCLUDE_SELF:
        original = tl.load(Out + offset, hit, other=0).to(tl.float32)
        acc = _combine(original, acc, REDUCE)

    if REDUCE == _MEAN:
        count = tl.full((BLOCK,), 1 + INCLUDE_SELF, tl.int32)
    pos = tl.load(Next + pos - 1, hit, other=0)
    visited = 1
    while (tl.max(pos, axis=0) > 0) & (visited < N):
        valid = (pos > 0) & (pos <= N)
        value = tl.load(Src + src_base + (pos - 1) * POST, valid, other=0)
        acc = tl.where(valid, _combine(acc, value.to(tl.float32), REDUCE), acc)
        if REDUCE == _MEAN:
            count += valid.to(tl.int32)
        pos = tl.load(Next + pos - 1, valid, other=0)
        visited += 1

    if REDUCE == _MEAN:
        acc = acc / count.to(tl.float32)
    tl.store(Out + offset, acc, hit)


def index_reduce_(inp, dim, index, source, reduce, *, include_self=True):
    logger.debug("GEMS_ILUVATAR INDEX_REDUCE_")

    if -inp.ndim <= dim < 0:
        dim += inp.ndim
    _validate_args(inp, dim, index, source, reduce)
    if index.numel() == 0 or (inp.numel() == 0 and inp.size(dim) != 0):
        return inp

    index = index.contiguous()
    n = index.numel()
    out_n = inp.size(dim)
    if (
        inp.is_contiguous()
        and source.is_contiguous()
        and inp.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and n <= 2**20
        and 0 < out_n <= 2**20
        and inp.numel() < 2**31
        and source.numel() < 2**31
        and inp.untyped_storage().data_ptr() != source.untyped_storage().data_ptr()
    ):
        post = math.prod(inp.shape[dim + 1 :])
        with torch_device_fn.device(inp.device):
            head = torch.zeros(out_n, device=inp.device, dtype=torch.int32)
            links = torch.empty(n, device=inp.device, dtype=torch.int32)
            _link_index[(triton.cdiv(n, 256),)](head, links, index, n, out_n, 256)
            _reduce_index_lists[(triton.cdiv(inp.numel(), 256),)](
                inp,
                source,
                head,
                links,
                inp.numel(),
                n,
                out_n,
                post,
                _reduce_id(reduce),
                include_self,
                256,
            )
        return inp

    if not _index_is_unique(index, out_n):
        return _index_reduce_impl(
            inp,
            dim,
            index,
            source,
            reduce,
            include_self=include_self,
            force_cas=True,
        )

    inp_work = dim_compress(inp, dim)
    source_work = dim_compress(source, dim)
    m = source_work.numel() // n
    out_n = inp_work.size(-1)
    grid = lambda meta: (
        triton.cdiv(m, meta["BLOCK_M"]),
        triton.cdiv(n, meta["BLOCK_N"]),
    )

    with torch_device_fn.device(inp.device):
        _index_reduce_unique_kernel[grid](
            inp_work,
            index,
            source_work,
            m,
            n,
            out_n,
            _reduce_id(reduce),
            include_self,
        )
    return _restore_dim(inp_work, inp, dim)


def index_reduce(inp, dim, index, source, reduce, *, include_self=True):
    logger.debug("GEMS_ILUVATAR INDEX_REDUCE")
    return _index_reduce_functional(
        index_reduce_, inp, dim, index, source, reduce, include_self=include_self
    )


def index_reduce_out(inp, dim, index, source, reduce, *, include_self=True, out=None):
    logger.debug("GEMS_ILUVATAR INDEX_REDUCE_OUT")
    return _index_reduce_out(
        index_reduce_,
        inp,
        dim,
        index,
        source,
        reduce,
        include_self=include_self,
        out=out,
    )
