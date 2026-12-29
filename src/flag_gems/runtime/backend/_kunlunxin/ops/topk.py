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
import triton.language.core as core

try:
    # TODO: Triton 2.1 does not implement _log2.
    # Remove the try-catch block once all vendors upgrade to a newer version of Triton.
    from triton.language.standard import _log2, zeros_like
except ImportError:
    pass

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)
_COMPACT_SCRATCH_ELEMENTS = 1 << 20  # 8 MiB of int64 per compaction round
_MIN_FLOAT32_VAL = tl.constexpr(torch.finfo(torch.float32).min)
_MAX_FLOAT32_VAL = tl.constexpr(torch.finfo(torch.float32).max)
_MIN_FLOAT16_VAL = tl.constexpr(torch.finfo(torch.float16).min)
_MAX_FLOAT16_VAL = tl.constexpr(torch.finfo(torch.float16).max)
_MIN_BFLOAT16_VAL = tl.constexpr(torch.finfo(torch.bfloat16).min)
_MAX_BFLOAT16_VAL = tl.constexpr(torch.finfo(torch.bfloat16).max)
_MIN_INT16_VAL = tl.constexpr(torch.iinfo(torch.int16).min)
_MAX_INT16_VAL = tl.constexpr(torch.iinfo(torch.int16).max)
_MIN_INT32_VAL = tl.constexpr(torch.iinfo(torch.int32).min)
_MAX_INT32_VAL = tl.constexpr(torch.iinfo(torch.int32).max)
_MIN_INT64_VAL = tl.constexpr(torch.iinfo(torch.int64).min)
_MAX_INT64_VAL = tl.constexpr(torch.iinfo(torch.int64).max)


@triton.jit
def _get_finfo_val(
    dtype,
    return_max,
):
    if dtype is tl.float32:
        if return_max:
            return _MAX_FLOAT32_VAL
        else:
            return _MIN_FLOAT32_VAL
    elif dtype is tl.float16:
        if return_max:
            return _MAX_FLOAT16_VAL
        else:
            return _MIN_FLOAT16_VAL
    elif dtype is tl.bfloat16:
        if return_max:
            return _MAX_BFLOAT16_VAL
        else:
            return _MIN_BFLOAT16_VAL


@triton.jit
def _get_iinfo_val(
    dtype,
    return_max,
):
    if dtype is tl.int16:
        if return_max:
            return _MAX_INT16_VAL
        else:
            return _MIN_INT16_VAL
    elif dtype is tl.int32:
        if return_max:
            return _MAX_INT32_VAL
        else:
            return _MIN_INT32_VAL
    elif dtype is tl.int64:
        if return_max:
            return _MAX_INT64_VAL
        else:
            return _MIN_INT64_VAL


@triton.jit
def _compact_topk(packed, valid, k, out, dst, scratch):
    # Find the largest signed key with at least k entries at or above it.
    # A short tail has fewer than k real keys, so its threshold is INT_MIN.
    keys = (packed >> 32).to(tl.int32)
    positive = tl.sum((keys >= 0).to(tl.int32), axis=0)
    threshold = tl.where(positive >= k, 0, _MIN_INT32_VAL)
    for bit in range(31):
        trial = threshold | (1 << (30 - bit))
        count = tl.sum((keys >= trial).to(tl.int32), axis=0)
        threshold = tl.where(count >= k, trial, threshold)

    # Prefix sums preserve column order across rounds, including cutoff ties.
    higher = keys > threshold
    equal = keys == threshold
    needed = k - tl.sum(higher.to(tl.int32), axis=0)
    take = valid & (higher | (equal & (tl.cumsum(equal.to(tl.int32), 0) <= needed)))
    offsets = tl.cumsum(take.to(tl.int32), 0) - 1
    # XPU may issue a scatter even for masked lanes. Send each rejected lane
    # to its own scratch address to avoid overwriting winners or contending.
    tl.store(out + tl.where(take, dst + offsets, scratch), packed)


@libentry()
@triton.jit
def _topk_kernel(
    y_ptr,
    index_ptr,
    x_ptr,
    k,
    first_pid,
    scratch_base,
    N: tl.constexpr,
    OUT_N: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    DESCENDING: tl.constexpr,
    MERGE: tl.constexpr,
    COMPACT: tl.constexpr,
):
    chunks: tl.constexpr = tl.cdiv(N, CHUNK_SIZE)
    local_pid = ext.program_id(0)
    pid = first_pid + local_pid
    row = pid // chunks
    chunk = pid % chunks
    start = chunk * CHUNK_SIZE
    src = row * N + start
    dst = row * OUT_N + chunk * k
    cols = tl.arange(0, CHUNK_SIZE)
    valid = start + cols < N
    # A masked XPU load on a partial tile can pick up other rows' data.
    # Keep every address in this row; the packed-key mask discards padding.
    load_cols = cols
    if N % CHUNK_SIZE != 0:
        load_cols = tl.minimum(cols, N - start - 1)
    data = tl.load(x_ptr + src + load_cols)
    if MERGE:
        packed = data
    else:
        # Signed FP32 order in the high word, smaller original index first
        # in the low word. Canonical NaN sorts above +inf, below INT64_MAX.
        bits = data.to(tl.float32).to(tl.int32, bitcast=True)
        keys = bits ^ tl.where(bits < 0, 0x7FFFFFFF, 0)
        keys = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0x7FC00000, keys)
        if not DESCENDING:
            keys = -keys
        packed = (keys.to(tl.int64) << 32) | (_MAX_INT32_VAL - start - cols).to(
            tl.int64
        )
    packed = tl.where(valid, packed, _MIN_INT64_VAL)

    if COMPACT:
        scratch = scratch_base + local_pid * CHUNK_SIZE + cols
        _compact_topk(packed, valid, k, y_ptr, dst, scratch)
        return

    # Every packed key is unique. Carry only the last winner and avoid
    # scalar indexed loads of values or indices after the reduction.
    prev = _MAX_INT64_VAL
    count = k if N <= CHUNK_SIZE else tl.minimum(k, N - start)
    for rank in range(count):
        best = tl.max(tl.where(packed < prev, packed, _MIN_INT64_VAL), axis=0)
        if index_ptr is None:
            tl.store(y_ptr + dst + rank, best)
        else:
            key = (best >> 32).to(tl.int32)
            if not DESCENDING:
                key = -key
            raw = key ^ tl.where(key < 0, 0x7FFFFFFF, 0)
            tl.store(y_ptr + dst + rank, raw.to(tl.float32, bitcast=True))
            tl.store(index_ptr + dst + rank, _MAX_INT32_VAL - best.to(tl.int32))
        prev = best


"""
Note(Zhengzekang):
Refer from triton2.2 official `sort` implementation:
https://github.com/triton-lang/triton/blob/release/2.2.x/python/triton/language/standard.py#L392-L404
Just add indices to sort with values.
"""


@triton.jit
def _compare_and_swap(x, ids, flip, i: core.constexpr, n_dims: core.constexpr):
    n_outer: core.constexpr = x.numel >> n_dims
    shape: core.constexpr = [n_outer * 2**i, 2, 2 ** (n_dims - i - 1)]

    # tl.device_print("shape is: ", shape)
    y = core.reshape(x, shape)
    y_idx = core.reshape(ids, shape)

    # slice left/right with 'stride' 2**(n_dims - i - 1)
    mask = core.arange(0, 2)[None, :, None]
    left = core.broadcast_to(tl.sum(y * (1 - mask), 1)[:, None, :], shape).to(x.dtype)
    right = core.broadcast_to(tl.sum(y * mask, 1)[:, None, :], shape).to(x.dtype)
    left = core.reshape(left, x.shape)
    right = core.reshape(right, x.shape)

    left_idx = core.broadcast_to(tl.sum(y_idx * (1 - mask), 1)[:, None, :], shape).to(
        ids.dtype
    )
    right_idx = core.broadcast_to(tl.sum(y_idx * mask, 1)[:, None, :], shape).to(
        ids.dtype
    )
    left_idx = core.reshape(left_idx, ids.shape)
    right_idx = core.reshape(right_idx, ids.shape)

    # actual compare-and-swap
    if core.constexpr(x.dtype.primitive_bitwidth) == 8:
        idtype = core.int8
    elif core.constexpr(x.dtype.primitive_bitwidth) == 16:
        idtype = core.int16
    elif core.constexpr(x.dtype.primitive_bitwidth) == 32:
        idtype = core.int32
    elif core.constexpr(x.dtype.primitive_bitwidth) == 64:
        idtype = core.int64
    else:
        raise ValueError("Unsupported dtype")

    ileft = left.to(idtype, bitcast=True)
    iright = right.to(idtype, bitcast=True)
    ix = x.to(idtype, bitcast=True)

    cond = (left > right) ^ flip
    ret = ix ^ core.where(cond, ileft ^ iright, zeros_like(ix))

    if core.constexpr(ids.dtype.primitive_bitwidth) == 8:
        idx_dtype = core.int8
    elif core.constexpr(ids.dtype.primitive_bitwidth) == 16:
        idx_dtype = core.int16
    elif core.constexpr(ids.dtype.primitive_bitwidth) == 32:
        idx_dtype = core.int32
    elif core.constexpr(ids.dtype.primitive_bitwidth) == 64:
        idx_dtype = core.int64
    else:
        raise ValueError("Unsupported dtype")

    ileft_idx = left_idx.to(idx_dtype, bitcast=True)
    iright_idx = right_idx.to(idx_dtype, bitcast=True)
    ix_idx = ids.to(idx_dtype, bitcast=True)
    ret_idx = ix_idx ^ core.where(cond, ileft_idx ^ iright_idx, zeros_like(ix_idx))

    return ret.to(x.dtype, bitcast=True), ret_idx.to(ids.dtype, bitcast=True)


@triton.jit
def _bitonic_merge(
    x, ids, stage: core.constexpr, order: core.constexpr, n_dims: core.constexpr
):
    """
    order_type 0 == ascending
    order_type 1 == descending
    order_type 2 == alternating
    """
    n_outer: core.constexpr = x.numel >> n_dims
    core.static_assert(stage <= n_dims)
    # flip denotes whether to re-arrange sub-sequences of elements in ascending or
    # descending order.
    # if flip = 00000000... then all elements will be re-arranged ascendingly at this stage
    # if flip = 00110011... then all the elements will be re-arranged alternatingly (with
    # a stride of 2) at this stage
    if order == 2:
        shape: core.constexpr = [n_outer * 2 ** (n_dims - 1 - stage), 2, 2**stage]
        flip = core.reshape(
            core.broadcast_to(core.arange(0, 2)[None, :, None], shape), x.shape
        )
    else:
        flip = order
    # perform `stage` rounds of `compare-and-swap`
    for i in core.static_range(stage):
        x, ids = _compare_and_swap(x, ids, flip, i + (n_dims - stage), n_dims)
    return x, ids


@triton.jit
def argsort(x, ids, dim: tl.constexpr, descending: core.constexpr):
    # handle default dimension or check that it is the most minor dim
    _dim: core.constexpr = dim
    n_dims: core.constexpr = _log2(x.shape[_dim])
    for i in core.static_range(1, n_dims + 1):
        x, ids = _bitonic_merge(x, ids, i, 2 if i < n_dims else descending, n_dims)
    return x, ids


def topk(x, k, dim=-1, largest=True, sorted=True):
    logger.debug("GEMS_KUNLUNXIN TOPK")
    # If dim equals to last dim, we set it to -1.
    if dim < 0:
        dim = dim + x.ndim

    assert dim == x.ndim - 1, "Currently only support topk in last dimension"
    assert sorted, "Currently only support sorted == True"

    width = x.shape[-1]
    if not 0 <= k <= width:
        raise RuntimeError("selected index k out of range")
    rows = math.prod(x.shape[:-1])
    if k == 0 or rows == 0:
        shape = x.shape[:-1] + (k,)
        return (
            torch.empty(shape, device=x.device, dtype=x.dtype),
            torch.empty(shape, device=x.device, dtype=torch.int64),
        )

    # Bound the selection tile and avoid narrowing wider types to FP32.
    if k > 2048 or x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        from .sort import radix_sort_low_mem

        values, indices = radix_sort_low_mem(x.contiguous(), descending=largest)
        return values[..., :k].contiguous(), indices[..., :k].contiguous()

    values = x.contiguous()
    merge = False
    with torch_device_fn.device(x.device):
        while True:
            chunk_size = min(4096, max(64, triton.next_power_of_2(width)))
            chunks = triton.cdiv(width, chunk_size)
            tail = width - (chunks - 1) * chunk_size
            out_width = (chunks - 1) * k + min(k, tail)
            # Pay for 32 threshold scans only when they replace at least
            # as many full-tile selections and shrink the candidate set.
            compact = k >= 32 and width >= 4 * k
            final = chunks == 1 and not compact
            shape = x.shape[:-1] + (out_width,)
            # The k best entries of each chunk suffice for the next round.
            # Keep intermediate pairs packed, and unpack only the final row.
            programs = rows * chunks
            batch = programs
            storage_shape = shape
            if compact:
                # Reuse the scratch tail across launches on the same stream.
                batch = min(programs, _COMPACT_SCRATCH_ELEMENTS // chunk_size)
                storage_shape = (rows * out_width + batch * chunk_size,)
            out = torch.empty(
                storage_shape, device=x.device, dtype=x.dtype if final else torch.int64
            )
            out_idx = (
                torch.empty(shape, device=x.device, dtype=torch.int64)
                if final
                else None
            )
            for first in range(0, programs, batch):
                _topk_kernel[min(batch, programs - first),](
                    out,
                    out_idx,
                    values,
                    k,
                    first,
                    rows * out_width,
                    width,
                    out_width,
                    chunk_size,
                    largest,
                    merge,
                    compact,
                )
            if final:
                return out, out_idx
            if compact:
                out = out[: rows * out_width].view(shape)
            values, width, merge = out, out_width, True
