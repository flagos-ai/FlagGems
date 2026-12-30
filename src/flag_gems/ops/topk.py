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

from flag_gems.runtime import device as runtime_device
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as tle
from flag_gems.utils.limits import get_dtype_max, get_dtype_min
from flag_gems.utils.triton_version_utils import HAS_TLE

if HAS_TLE:
    import triton.experimental.tle.language as tle_gpu
else:
    tle_gpu = None

logger = logging.getLogger(__name__)
_MIN_FLOAT32_VAL = tl.constexpr(torch.finfo(torch.float32).min)
_MAX_FLOAT32_VAL = tl.constexpr(torch.finfo(torch.float32).max)
_MIN_FLOAT16_VAL = tl.constexpr(torch.finfo(torch.float16).min)
_MAX_FLOAT16_VAL = tl.constexpr(torch.finfo(torch.float16).max)
_MIN_BFLOAT16_VAL = tl.constexpr(torch.finfo(torch.bfloat16).min)
_MAX_BFLOAT16_VAL = tl.constexpr(torch.finfo(torch.bfloat16).max)
_MIN_INT8_VAL = tl.constexpr(torch.iinfo(torch.int8).min)
_MAX_INT8_VAL = tl.constexpr(torch.iinfo(torch.int8).max)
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
    if return_max:
        return get_dtype_max(dtype)
    else:
        return get_dtype_min(dtype)


@triton.jit
def _topk_single_stage_kernel_impl(
    y_ptr,
    index_ptr,
    x_ptr,
    k,
    N,
    BLOCK_SIZE: tl.constexpr,
    DESCENDING: tl.constexpr,
):
    cur_batch = tle.program_id(0)
    x_ptr += cur_batch * N
    y_ptr += cur_batch * k
    index_ptr += cur_batch * k

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    pad_val = float("-inf") if DESCENDING else float("inf")
    mask_index_val = _MAX_INT32_VAL

    x_val = tl.load(x_ptr + cols, mask=mask, other=pad_val).to(tl.float32)
    idx_val = tl.where(mask, cols, mask_index_val).to(tl.int32)

    sorted_x, sorted_idx = argsort(x_val, idx_val, dim=0, descending=DESCENDING)

    out_mask = cols < k
    out_val = sorted_x.to(tl.load(x_ptr).dtype)

    tl.store(y_ptr + cols, out_val, mask=out_mask)
    tl.store(index_ptr + cols, sorted_idx.to(tl.int64), mask=out_mask)


@libentry()
@triton.jit
def topk_single_stage_kernel(
    y_ptr,
    index_ptr,
    x_ptr,
    k: tl.constexpr,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    DESCENDING: tl.constexpr,
):
    _topk_single_stage_kernel_impl(
        y_ptr,
        index_ptr,
        x_ptr,
        k,
        N,
        BLOCK_SIZE,
        DESCENDING,
    )


@libentry()
@triton.jit(do_not_specialize=["k", "N"])
def _topk_single_stage_kernel_runtime(
    y_ptr,
    index_ptr,
    x_ptr,
    k,
    N,
    BLOCK_SIZE: tl.constexpr,
    DESCENDING: tl.constexpr,
):
    _topk_single_stage_kernel_impl(
        y_ptr,
        index_ptr,
        x_ptr,
        k,
        N,
        BLOCK_SIZE,
        DESCENDING,
    )


@triton.jit
def _topk_stage1_kernel_impl(
    y_ptr,
    index_ptr,
    x_ptr,
    k,
    N,
    CHUNK_SIZE: tl.constexpr,
    DESCENDING: tl.constexpr,
):
    cur_batch = tle.program_id(0)
    cur_chunk_idx = tle.program_id(1)
    chunk_num = tle.num_programs(1)

    y_ptr += cur_batch * chunk_num * k + cur_chunk_idx * k
    index_ptr += cur_batch * chunk_num * k + cur_chunk_idx * k

    chunk_offset = cur_chunk_idx * CHUNK_SIZE
    x_ptr += cur_batch * N + chunk_offset

    cols = tl.arange(0, CHUNK_SIZE)
    mask = (chunk_offset + cols) < N

    mask_val = float("-inf") if DESCENDING else float("inf")
    x_val = tl.load(x_ptr + cols, mask=mask, other=mask_val).to(tl.float32)
    available = mask

    for k_idx in range(k):
        if DESCENDING:
            chunk_select_val = tl.max(x_val)
        else:
            chunk_select_val = tl.min(x_val)
        is_candidate = available & (x_val == chunk_select_val)
        candidate_indices = tl.where(is_candidate, cols, CHUNK_SIZE)
        chunk_select_idx = tl.argmin(candidate_indices, axis=0)

        tl.store(y_ptr + k_idx, chunk_select_val)
        tl.store(index_ptr + k_idx, chunk_select_idx + chunk_offset)
        if DESCENDING:
            x_val = tl.where(cols == chunk_select_idx, float("-inf"), x_val)
        else:
            x_val = tl.where(cols == chunk_select_idx, float("inf"), x_val)
        available = available & (cols != chunk_select_idx)


"""
Note(Zhengzekang):
Refer from triton2.2 official `sort` implementation:
https://github.com/triton-lang/triton/blob/release/2.2.x/python/triton/language/standard.py#L392-L404
Just add indices to sort with values.
"""


@libentry()
@triton.jit
def topk_stage1_kernel(
    y_ptr,
    index_ptr,
    x_ptr,
    k,
    N: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    DESCENDING: tl.constexpr,
):
    _topk_stage1_kernel_impl(
        y_ptr,
        index_ptr,
        x_ptr,
        k,
        N,
        CHUNK_SIZE,
        DESCENDING,
    )


@libentry()
@triton.jit(do_not_specialize=["k", "N"])
def _topk_stage1_kernel_runtime(
    y_ptr,
    index_ptr,
    x_ptr,
    k,
    N,
    CHUNK_SIZE: tl.constexpr,
    DESCENDING: tl.constexpr,
):
    _topk_stage1_kernel_impl(
        y_ptr,
        index_ptr,
        x_ptr,
        k,
        N,
        CHUNK_SIZE,
        DESCENDING,
    )


@triton.jit
def _compare_and_swap(x, ids, flip, i: core.constexpr, n_dims: core.constexpr):
    n_outer: core.constexpr = x.numel >> n_dims
    shape: core.constexpr = [n_outer * 2**i, 2, 2 ** (n_dims - i - 1)]

    # tl.device_print("shape is: ", shape)
    y = core.reshape(x, shape)
    y_idx = core.reshape(ids, shape)

    # slice left/right with 'stride' 2**(n_dims - i - 1)
    mask = core.arange(0, 2)[None, :, None]

    y_left_val = core.where(mask == 0, y, 0.0)
    y_right_val = core.where(mask == 1, y, 0.0)
    left = core.broadcast_to(tl.sum(y_left_val, 1)[:, None, :], shape).to(x.dtype)
    right = core.broadcast_to(tl.sum(y_right_val, 1)[:, None, :], shape).to(x.dtype)
    left = core.reshape(left, x.shape)
    right = core.reshape(right, x.shape)

    idx_left_val = core.where(mask == 0, y_idx, 0)
    idx_right_val = core.where(mask == 1, y_idx, 0)
    left_idx = core.broadcast_to(tl.sum(idx_left_val, 1)[:, None, :], shape).to(
        ids.dtype
    )
    right_idx = core.broadcast_to(tl.sum(idx_right_val, 1)[:, None, :], shape).to(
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

    flip_bool = flip != 0
    cond = core.where(left == right, left_idx > right_idx, (left > right) ^ flip_bool)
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


@triton.jit
def _topk_stage2_kernel_impl(
    y_ptr,
    index_ptr,
    chunk_x,
    chunk_index,
    sort_dim: tl.constexpr,
    k,
    N,
    BLOCK_SIZE: tl.constexpr,
    DESCENDING: tl.constexpr,
):
    cur_batch = tle.program_id(0)
    chunk_x += cur_batch * N
    chunk_index += cur_batch * N
    y_ptr += cur_batch * k
    index_ptr += cur_batch * k
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    pad_val = float("-inf") if DESCENDING else float("inf")
    mask_index_val = _MAX_INT32_VAL

    chunk_x_val = tl.load(chunk_x + cols, mask=mask, other=pad_val).to(tl.float32)
    chunk_index_val = tl.load(chunk_index + cols, mask=mask, other=mask_index_val).to(
        tl.int32
    )

    # Use iterative selection instead of argsort to avoid NaN from -inf * 0
    # in the bitonic sort's compare-and-swap (y * mask where mask has 0).
    available = mask
    for k_idx in range(k):
        if DESCENDING:
            select_val = tl.max(chunk_x_val)
        else:
            select_val = tl.min(chunk_x_val)
        is_candidate = available & (chunk_x_val == select_val)
        candidate_indices = tl.where(is_candidate, cols, BLOCK_SIZE)
        select_idx = tl.argmin(candidate_indices, axis=0)

        tl.store(y_ptr + k_idx, select_val)
        select_global_idx = tl.sum(tl.where(cols == select_idx, chunk_index_val, 0))
        tl.store(index_ptr + k_idx, select_global_idx)
        if DESCENDING:
            chunk_x_val = tl.where(cols == select_idx, float("-inf"), chunk_x_val)
        else:
            chunk_x_val = tl.where(cols == select_idx, float("inf"), chunk_x_val)
        available = available & (cols != select_idx)


@libentry()
@triton.jit
def topk_stage2_kernel(
    y_ptr,
    index_ptr,
    chunk_x,
    chunk_index,
    sort_dim: tl.constexpr,
    k: tl.constexpr,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    DESCENDING: tl.constexpr,
):
    _topk_stage2_kernel_impl(
        y_ptr,
        index_ptr,
        chunk_x,
        chunk_index,
        sort_dim,
        k,
        N,
        BLOCK_SIZE,
        DESCENDING,
    )


@libentry()
@triton.jit(do_not_specialize=["k", "N"])
def _topk_stage2_kernel_runtime(
    y_ptr,
    index_ptr,
    chunk_x,
    chunk_index,
    sort_dim: tl.constexpr,
    k,
    N,
    BLOCK_SIZE: tl.constexpr,
    DESCENDING: tl.constexpr,
):
    _topk_stage2_kernel_impl(
        y_ptr,
        index_ptr,
        chunk_x,
        chunk_index,
        sort_dim,
        k,
        N,
        BLOCK_SIZE,
        DESCENDING,
    )


@triton.jit
def _topk_row_offset(
    row,
    stride_m,
    BATCH_SHAPE: tl.constexpr,
    BATCH_STRIDES: tl.constexpr,
):
    if tl.constexpr(len(BATCH_SHAPE) == 0):
        offset = row.to(tl.int64) * stride_m
    else:
        rem = row.to(tl.int64)
        offset = rem * 0
        for axis in tl.static_range(len(BATCH_SHAPE) - 1, 0, -1):
            dim_size = BATCH_SHAPE[axis]
            coord = rem % dim_size
            rem = rem // dim_size
            offset += coord * BATCH_STRIDES[axis]
        offset += rem * BATCH_STRIDES[0]
    return offset


@triton.jit
def _strided_compare_and_swap(
    x,
    ids,
    flip,
    i: core.constexpr,
    n_dims: core.constexpr,
    valid_count: core.constexpr,
    descending: core.constexpr,
):
    n_outer: core.constexpr = x.numel >> n_dims
    shape: core.constexpr = [n_outer * 2**i, 2, 2 ** (n_dims - i - 1)]

    y = core.reshape(x, shape)
    y_idx = core.reshape(ids, shape)

    mask = core.arange(0, 2)[None, :, None]

    zero_x = zeros_like(y)
    y_left_val = core.where(mask == 0, y, zero_x)
    y_right_val = core.where(mask == 1, y, zero_x)
    left = core.broadcast_to(tl.sum(y_left_val, 1)[:, None, :], shape).to(x.dtype)
    right = core.broadcast_to(tl.sum(y_right_val, 1)[:, None, :], shape).to(x.dtype)
    left = core.reshape(left, x.shape)
    right = core.reshape(right, x.shape)

    idx_left_val = core.where(mask == 0, y_idx, 0)
    idx_right_val = core.where(mask == 1, y_idx, 0)
    left_idx = core.broadcast_to(tl.sum(idx_left_val, 1)[:, None, :], shape).to(
        ids.dtype
    )
    right_idx = core.broadcast_to(tl.sum(idx_right_val, 1)[:, None, :], shape).to(
        ids.dtype
    )
    left_idx = core.reshape(left_idx, ids.shape)
    right_idx = core.reshape(right_idx, ids.shape)

    if core.constexpr(x.dtype.primitive_bitwidth) == 32:
        idtype = core.int32
    elif core.constexpr(x.dtype.primitive_bitwidth) == 64:
        idtype = core.int64
    else:
        raise ValueError("Unsupported dtype")

    ileft = left.to(idtype, bitcast=True)
    iright = right.to(idtype, bitcast=True)
    ix = x.to(idtype, bitcast=True)

    tie_greater = left_idx < right_idx if descending else left_idx > right_idx
    greater = core.where(left == right, tie_greater, left > right)
    if tl.constexpr(x.dtype.is_floating()):
        left_nan = left != left
        right_nan = right != right
        both_nan = left_nan & right_nan
        greater = core.where(
            both_nan,
            tie_greater,
            core.where(left_nan != right_nan, left_nan, greater),
        )
    if valid_count is not None:
        left_valid = left_idx < valid_count
        right_valid = right_idx < valid_count
        valid_first = left_valid if descending else right_valid
        greater = core.where(left_valid != right_valid, valid_first, greater)
    cond = greater ^ (flip != 0)
    ret = ix ^ core.where(cond, ileft ^ iright, zeros_like(ix))

    idx_dtype = core.int32
    ileft_idx = left_idx.to(idx_dtype, bitcast=True)
    iright_idx = right_idx.to(idx_dtype, bitcast=True)
    ix_idx = ids.to(idx_dtype, bitcast=True)
    ret_idx = ix_idx ^ core.where(cond, ileft_idx ^ iright_idx, zeros_like(ix_idx))

    return ret.to(x.dtype, bitcast=True), ret_idx.to(ids.dtype, bitcast=True)


@triton.jit
def _strided_bitonic_merge(
    x,
    ids,
    stage: core.constexpr,
    order: core.constexpr,
    n_dims: core.constexpr,
    valid_count: core.constexpr,
    descending: core.constexpr,
):
    n_outer: core.constexpr = x.numel >> n_dims
    core.static_assert(stage <= n_dims)
    if order == 2:
        shape: core.constexpr = [n_outer * 2 ** (n_dims - 1 - stage), 2, 2**stage]
        flip = core.reshape(
            core.broadcast_to(core.arange(0, 2)[None, :, None], shape), x.shape
        )
    else:
        flip = order
    for i in core.static_range(stage):
        x, ids = _strided_compare_and_swap(
            x, ids, flip, i + (n_dims - stage), n_dims, valid_count, descending
        )
    return x, ids


@triton.jit
def _strided_argsort(
    x,
    ids,
    dim: tl.constexpr,
    descending: core.constexpr,
    valid_count: core.constexpr = None,
):
    _dim: core.constexpr = dim
    n_dims: core.constexpr = _log2(x.shape[_dim])
    for i in core.static_range(1, n_dims + 1):
        x, ids = _strided_bitonic_merge(
            x, ids, i, 2 if i < n_dims else descending, n_dims, valid_count, descending
        )
    return x, ids


@libentry()
@triton.jit
def topk_strided_single_stage_kernel(
    y_ptr,
    index_ptr,
    x_ptr,
    stride_xm,
    stride_xn,
    stride_ym,
    stride_yn,
    k: tl.constexpr,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    DESCENDING: tl.constexpr,
    BATCH_SHAPE: tl.constexpr,
    X_BATCH_STRIDES: tl.constexpr,
    Y_BATCH_STRIDES: tl.constexpr,
):
    cur_batch = tle.program_id(0)
    x_row_offset = _topk_row_offset(cur_batch, stride_xm, BATCH_SHAPE, X_BATCH_STRIDES)
    y_row_offset = _topk_row_offset(cur_batch, stride_ym, BATCH_SHAPE, Y_BATCH_STRIDES)

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    elem_ty: tl.constexpr = x_ptr.dtype.element_ty
    if tl.constexpr(elem_ty == tl.float16) or tl.constexpr(elem_ty == tl.bfloat16):
        compute_ty: tl.constexpr = tl.float32
    elif (
        tl.constexpr(elem_ty == tl.int8)
        or tl.constexpr(elem_ty == tl.uint8)
        or tl.constexpr(elem_ty == tl.int16)
    ):
        compute_ty: tl.constexpr = tl.int32
    else:
        compute_ty: tl.constexpr = elem_ty

    x_ptrs = x_ptr + x_row_offset + cols.to(tl.int64) * stride_xn
    x_val = tl.load(x_ptrs, mask=mask, other=0).to(compute_ty)
    idx_val = cols.to(tl.int32)

    if BLOCK_SIZE > 1:
        sorted_x, sorted_idx = _strided_argsort(
            x_val,
            idx_val,
            dim=0,
            descending=DESCENDING,
            valid_count=N if N < BLOCK_SIZE else None,
        )
    else:
        sorted_x, sorted_idx = x_val, idx_val

    out_mask = cols < k
    out_offsets = y_row_offset + cols.to(tl.int64) * stride_yn
    tl.store(y_ptr + out_offsets, sorted_x.to(elem_ty), mask=out_mask)
    tl.store(index_ptr + out_offsets, sorted_idx.to(tl.int64), mask=out_mask)


@libentry()
@triton.jit
def topk_strided_stage1_kernel(
    y_ptr,
    index_ptr,
    x_ptr,
    stride_xm,
    stride_xn,
    k,
    N: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    DESCENDING: tl.constexpr,
    BATCH_SHAPE: tl.constexpr,
    X_BATCH_STRIDES: tl.constexpr,
):
    cur_batch = tle.program_id(0)
    cur_chunk_idx = tle.program_id(1)
    chunk_num = tle.num_programs(1)

    out_base = (cur_batch.to(tl.int64) * chunk_num + cur_chunk_idx) * k
    y_ptr += out_base
    index_ptr += out_base

    x_row_offset = _topk_row_offset(cur_batch, stride_xm, BATCH_SHAPE, X_BATCH_STRIDES)
    chunk_offset = cur_chunk_idx * CHUNK_SIZE
    cols = tl.arange(0, CHUNK_SIZE)
    col_indices = chunk_offset + cols
    mask = col_indices < N

    elem_ty: tl.constexpr = x_ptr.dtype.element_ty
    if tl.constexpr(elem_ty == tl.float16) or tl.constexpr(elem_ty == tl.bfloat16):
        compute_ty: tl.constexpr = tl.float32
    elif (
        tl.constexpr(elem_ty == tl.int8)
        or tl.constexpr(elem_ty == tl.uint8)
        or tl.constexpr(elem_ty == tl.int16)
    ):
        compute_ty: tl.constexpr = tl.int32
    else:
        compute_ty: tl.constexpr = elem_ty

    if tl.constexpr(compute_ty.is_floating()):
        pad_val = tl.full((), float("-inf") if DESCENDING else float("inf"), compute_ty)
    elif tl.constexpr(compute_ty == tl.int32):
        pad_val = tl.full(
            (), _MIN_INT32_VAL if DESCENDING else _MAX_INT32_VAL, tl.int32
        )
    else:
        pad_val = tl.full(
            (), _MIN_INT64_VAL if DESCENDING else _MAX_INT64_VAL, tl.int64
        )

    x_ptrs = x_ptr + x_row_offset + col_indices.to(tl.int64) * stride_xn
    raw_val = tl.load(x_ptrs, mask=mask, other=0).to(compute_ty)
    x_val = tl.where(mask, raw_val, pad_val)
    available = mask

    for k_idx in range(k):
        if DESCENDING:
            chunk_select_val = tl.max(x_val, axis=0)
        else:
            chunk_select_val = tl.min(x_val, axis=0)
        is_candidate = available & (x_val == chunk_select_val)
        if tl.constexpr(compute_ty.is_floating()) and DESCENDING:
            is_nan_candidate = available & (x_val != x_val)
            has_nan = tl.max(is_nan_candidate.to(tl.int32), axis=0) != 0
            is_candidate = tl.where(has_nan, is_nan_candidate, is_candidate)
        candidate_indices = tl.where(is_candidate, cols, CHUNK_SIZE)
        best_col = tl.min(candidate_indices, axis=0)
        has_valid = best_col < CHUNK_SIZE
        out_idx = tl.where(has_valid, (best_col + chunk_offset).to(tl.int64), -1)
        if tl.constexpr(compute_ty.is_floating()) and DESCENDING:
            nan_val = tl.full((), float("nan"), compute_ty)
            store_val = tl.where(has_nan, nan_val, chunk_select_val)
        else:
            store_val = chunk_select_val

        tl.store(y_ptr + k_idx, store_val.to(elem_ty))
        tl.store(index_ptr + k_idx, out_idx)
        x_val = tl.where(cols == best_col, pad_val, x_val)
        available = available & (cols != best_col)


@libentry()
@triton.jit
def topk_strided_stage2_kernel(
    y_ptr,
    index_ptr,
    chunk_x,
    chunk_index,
    stride_ym,
    stride_yn,
    k,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    DESCENDING: tl.constexpr,
    BATCH_SHAPE: tl.constexpr,
    Y_BATCH_STRIDES: tl.constexpr,
):
    cur_batch = tle.program_id(0)
    chunk_base = cur_batch.to(tl.int64) * N
    chunk_x += chunk_base
    chunk_index += chunk_base
    y_row_offset = _topk_row_offset(cur_batch, stride_ym, BATCH_SHAPE, Y_BATCH_STRIDES)

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    elem_ty: tl.constexpr = chunk_x.dtype.element_ty
    if tl.constexpr(elem_ty == tl.float16) or tl.constexpr(elem_ty == tl.bfloat16):
        compute_ty: tl.constexpr = tl.float32
    elif (
        tl.constexpr(elem_ty == tl.int8)
        or tl.constexpr(elem_ty == tl.uint8)
        or tl.constexpr(elem_ty == tl.int16)
    ):
        compute_ty: tl.constexpr = tl.int32
    else:
        compute_ty: tl.constexpr = elem_ty

    if tl.constexpr(compute_ty.is_floating()):
        pad_val = tl.full((), float("-inf") if DESCENDING else float("inf"), compute_ty)
    elif tl.constexpr(compute_ty == tl.int32):
        pad_val = tl.full(
            (), _MIN_INT32_VAL if DESCENDING else _MAX_INT32_VAL, tl.int32
        )
    else:
        pad_val = tl.full(
            (), _MIN_INT64_VAL if DESCENDING else _MAX_INT64_VAL, tl.int64
        )

    raw_x_val = tl.load(chunk_x + cols, mask=mask, other=0).to(compute_ty)
    chunk_index_val = tl.load(chunk_index + cols, mask=mask, other=-1).to(tl.int64)
    available = mask & (chunk_index_val >= 0)
    chunk_x_val = tl.where(available, raw_x_val, pad_val)
    stride_yn_i64 = tl.full((), stride_yn, tl.int64)

    for k_idx in range(k):
        if DESCENDING:
            select_val = tl.max(chunk_x_val, axis=0)
        else:
            select_val = tl.min(chunk_x_val, axis=0)
        is_candidate = available & (chunk_x_val == select_val)
        if tl.constexpr(compute_ty.is_floating()) and DESCENDING:
            is_nan_candidate = available & (chunk_x_val != chunk_x_val)
            has_nan = tl.max(is_nan_candidate.to(tl.int32), axis=0) != 0
            is_candidate = tl.where(has_nan, is_nan_candidate, is_candidate)
        candidate_indices = tl.where(is_candidate, cols, BLOCK_SIZE)
        select_idx = tl.min(candidate_indices, axis=0)
        if tl.constexpr(compute_ty.is_floating()) and DESCENDING:
            nan_val = tl.full((), float("nan"), compute_ty)
            store_val = tl.where(has_nan, nan_val, select_val)
        else:
            store_val = select_val

        out_offset = y_row_offset + k_idx * stride_yn_i64
        select_global_idx = tl.sum(
            tl.where(cols == select_idx, chunk_index_val, 0), axis=0
        )
        tl.store(y_ptr + out_offset, store_val.to(elem_ty))
        tl.store(index_ptr + out_offset, select_global_idx)
        chunk_x_val = tl.where(cols == select_idx, pad_val, chunk_x_val)
        available = available & (cols != select_idx)


def _prepare_topk_strided_layout(x, y_vals, dim):
    batch_shape = []
    x_batch_strides = []
    y_batch_strides = []
    x_strides = x.stride()
    y_strides = y_vals.stride()
    for i, size in enumerate(x.shape):
        if i == dim or size == 1:
            continue
        s = int(size)
        xs = int(x_strides[i])
        ys = int(y_strides[i])
        if (
            batch_shape
            and x_batch_strides[-1] == s * xs
            and y_batch_strides[-1] == s * ys
        ):
            batch_shape[-1] *= s
            x_batch_strides[-1] = xs
            y_batch_strides[-1] = ys
        else:
            batch_shape.append(s)
            x_batch_strides.append(xs)
            y_batch_strides.append(ys)

    stride_xn = int(x_strides[dim])
    stride_yn = int(y_strides[dim])
    if len(batch_shape) == 0:
        return 0, stride_xn, 0, stride_yn, (), (), ()
    if len(batch_shape) == 1:
        return (
            x_batch_strides[0],
            stride_xn,
            y_batch_strides[0],
            stride_yn,
            (),
            (),
            (),
        )
    kernel_batch_shape = (1,) + tuple(batch_shape[1:])
    return (
        0,
        stride_xn,
        0,
        stride_yn,
        kernel_batch_shape,
        tuple(x_batch_strides),
        tuple(y_batch_strides),
    )


if HAS_TLE:

    @triton.jit
    def _get_topmask_and_fullmask(x):
        tl.static_assert(
            x.dtype.is_int_unsigned(),
            "floating-point value must be passed as bits",
        )
        tm: tl.constexpr = 1 << (-1 + x.dtype.primitive_bitwidth)
        fm: tl.constexpr = (1 << x.dtype.primitive_bitwidth) - 1
        tm_arr = tl.full(x.shape, tm, dtype=x.dtype)
        fm_arr = tl.full(x.shape, fm, dtype=x.dtype)
        return tm_arr, fm_arr

    @triton.jit
    def _fpval_to_key_with_nan(x, x_bits):
        tm, fm = _get_topmask_and_fullmask(x_bits)
        mask = tl.where((x_bits & tm) != 0, fm, tm)
        key = x_bits ^ mask
        return tl.where(x == x, key, fm)

    @triton.jit
    def _key_to_fpval(x):
        tm, fm = _get_topmask_and_fullmask(x)
        mask = tl.where((x & tm) != 0, tm, fm)
        return x ^ mask

    @libentry()
    @triton.jit
    def topk_kernel_radix_tle(
        X,
        Yv,
        Yi,
        stride_xm,
        stride_ym,
        n_cols,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        BLOCK_N: tl.constexpr,
        RADIX_BITS: tl.constexpr,
        stride_xn=1,
        stride_yn=1,
        BATCH_SHAPE: tl.constexpr = (),
        X_BATCH_STRIDES: tl.constexpr = (),
        Y_BATCH_STRIDES: tl.constexpr = (),
    ):
        pid = tl.program_id(0)
        x_row_offset = _topk_row_offset(pid, stride_xm, BATCH_SHAPE, X_BATCH_STRIDES)
        y_row_offset = _topk_row_offset(pid, stride_ym, BATCH_SHAPE, Y_BATCH_STRIDES)
        x_dtype = X.dtype.element_ty
        x_nbits: tl.constexpr = x_dtype.primitive_bitwidth
        if x_nbits < 16:
            y_nbits: tl.constexpr = 32
        else:
            y_nbits: tl.constexpr = x_nbits * 2
        x_utype = tl.dtype(f"uint{x_nbits}")
        x_ultype = tl.dtype(f"uint{y_nbits}")

        RADIX_SIZE: tl.constexpr = 1 << RADIX_BITS
        RADIX_MASK: tl.constexpr = RADIX_SIZE - 1
        bins = tl.arange(0, RADIX_SIZE)
        one = tl.full([BLOCK_N], 1, tl.int32)

        desired = tl.full((), 0, dtype=x_utype)
        desired_mask = tl.full((), 0, dtype=x_utype)
        k_to_find = tl.full((), K, dtype=tl.int32)
        n_tiles = tl.cdiv(n_cols, BLOCK_N)

        smem_counts = tle_gpu.gpu.alloc(
            [RADIX_SIZE],
            dtype=tl.int32,
            layout=None,
            scope=tle_gpu.gpu.smem,
            nv_mma_shared_layout=False,
        )
        smem_count_ptrs = tle_gpu.gpu.local_ptr(smem_counts, (bins,))

        for digit_pos in tl.static_range(x_nbits - RADIX_BITS, -1, -RADIX_BITS):
            tl.store(smem_count_ptrs, tl.zeros([RADIX_SIZE], dtype=tl.int32))
            for t in tl.range(0, n_tiles):
                offs_n = t * BLOCK_N + tl.arange(0, BLOCK_N)
                mask_n = offs_n < n_cols
                x_ptrs = X + x_row_offset + offs_n.to(tl.int64) * stride_xn
                x = tl.load(x_ptrs, mask=mask_n, other=float("-inf"))
                x_bits = x.to(x_utype, bitcast=True)
                x_key = _fpval_to_key_with_nan(x, x_bits)
                matches = (x_key & desired_mask) == desired
                digit = ((x_key >> digit_pos) & RADIX_MASK).to(tl.int32)
                valid = mask_n & matches
                count_addrs = tle_gpu.gpu.local_ptr(smem_counts, (digit,))
                tl.atomic_add(count_addrs, one, mask=valid, sem="relaxed", scope="cta")

            counts = tl.load(smem_count_ptrs)

            cumsum_desc = tl.cumsum(counts, axis=0, reverse=True)
            tl.store(smem_count_ptrs, cumsum_desc)

            selected_scalar = 0
            counts_gt_scalar = 0
            found = 0
            for rev in tl.static_range(RADIX_SIZE):
                d = RADIX_SIZE - 1 - rev
                cum_d = tl.load(tle_gpu.gpu.local_ptr(smem_counts, (d,)))
                if d + 1 < RADIX_SIZE:
                    cum_next = tl.load(tle_gpu.gpu.local_ptr(smem_counts, (d + 1,)))
                else:
                    cum_next = 0
                take = (found == 0) & (cum_d >= k_to_find) & (cum_next < k_to_find)
                selected_scalar = tl.where(take, d, selected_scalar)
                counts_gt_scalar = tl.where(take, cum_next, counts_gt_scalar)
                found = tl.where(take, 1, found)

            selected_u = selected_scalar.to(x_utype)
            desired = desired | (selected_u << digit_pos)
            desired_mask = desired_mask | (
                tl.full((), RADIX_MASK, dtype=x_utype) << digit_pos
            )
            k_to_find = k_to_find - counts_gt_scalar

        thr_key = desired

        min_val = tl.full((), float("-inf"), tl.float32).to(x_dtype)
        min_bits = min_val.to(x_utype, bitcast=True)
        min_key = _fpval_to_key_with_nan(min_val, min_bits)
        min_packed = min_key.to(x_ultype) << 16
        offs_k = tl.arange(0, K_PAD)

        smem_selected = tle_gpu.gpu.alloc(
            [K_PAD],
            dtype=x_ultype,
            layout=None,
            scope=tle_gpu.gpu.smem,
            nv_mma_shared_layout=False,
        )
        smem_selected_ptrs = tle_gpu.gpu.local_ptr(smem_selected, (offs_k,))
        tl.store(smem_selected_ptrs, tl.full([K_PAD], min_packed, dtype=x_ultype))

        smem_write_count = tle_gpu.gpu.alloc(
            [1],
            dtype=tl.int32,
            layout=None,
            scope=tle_gpu.gpu.smem,
            nv_mma_shared_layout=False,
        )
        tl.store(tle_gpu.gpu.local_ptr(smem_write_count, (0,)), 0)
        write_count_ptrs = tle_gpu.gpu.local_ptr(
            smem_write_count, (tl.zeros([BLOCK_N], dtype=tl.int32),)
        )

        for t in tl.range(0, n_tiles):
            offs_n = t * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_n = offs_n < n_cols
            x_ptrs = X + x_row_offset + offs_n.to(tl.int64) * stride_xn
            x = tl.load(x_ptrs, mask=mask_n, other=float("-inf"))
            x_bits = x.to(x_utype, bitcast=True)
            x_key = _fpval_to_key_with_nan(x, x_bits)
            idx_key = (n_cols - offs_n).to(x_ultype)
            packed = (x_key.to(x_ultype) << 16) | idx_key
            take_gt = mask_n & (x_key > thr_key)
            pos = tl.atomic_add(
                write_count_ptrs, one, mask=take_gt, sem="relaxed", scope="cta"
            )
            write_mask = take_gt & (pos < K_PAD)
            dst_ptrs = tle_gpu.gpu.local_ptr(smem_selected, (pos.to(tl.int32),))
            tl.store(dst_ptrs, packed, mask=write_mask)

        for t in tl.range(0, n_tiles):
            offs_n = t * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_n = offs_n < n_cols
            x_ptrs = X + x_row_offset + offs_n.to(tl.int64) * stride_xn
            x = tl.load(x_ptrs, mask=mask_n, other=float("-inf"))
            x_bits = x.to(x_utype, bitcast=True)
            x_key = _fpval_to_key_with_nan(x, x_bits)
            idx_key = (n_cols - offs_n).to(x_ultype)
            packed = (x_key.to(x_ultype) << 16) | idx_key
            take_eq = mask_n & (x_key == thr_key)
            pos = tl.atomic_add(
                write_count_ptrs, one, mask=take_eq, sem="relaxed", scope="cta"
            )
            write_mask = take_eq & (pos < K_PAD)
            dst_ptrs = tle_gpu.gpu.local_ptr(smem_selected, (pos.to(tl.int32),))
            tl.store(dst_ptrs, packed, mask=write_mask)

        selected_packed = tl.load(smem_selected_ptrs)

        topk = tl.sort(selected_packed, dim=0, descending=True)
        idx_mask = tl.full(topk.shape, (1 << 16) - 1, dtype=topk.dtype)
        idx_raw = (topk & idx_mask).to(tl.uint32)
        y_indices = (n_cols - idx_raw.to(tl.int32)).to(tl.int64)
        y_values_raw = (topk >> 16).to(x_utype)
        y_values = _key_to_fpval(y_values_raw).to(x_dtype, bitcast=True)

        mask_k = offs_k < K
        out_offsets = y_row_offset + offs_k.to(tl.int64) * stride_yn
        yv_ptrs = Yv + out_offsets
        yi_ptrs = Yi + out_offsets
        tl.store(yv_ptrs, y_values, mask=mask_k)
        tl.store(yi_ptrs, y_indices, mask=mask_k)


# Measured launch overrides for the radix TLE top-k path, kept as data so they
# are easy to inspect and extend as more shapes are tuned. Keyed by (dtype, k);
# each value lists (min_topk_elem_cnt, (BLOCK_N, RADIX_BITS, num_warps)) rows,
# and the row with the largest matching min_topk_elem_cnt is used, so row order
# does not matter. The base heuristic applies when no row matches. These values
# were tuned on A100; other architectures fall back to the heuristic until they
# are tuned and given their own rows.
_TOPK_RADIX_TLE_TUNED_CONFIGS = {
    # A100: fp32 k=256 rows with >= 32768 elements are faster with a wider 8-bit
    # radix pass over 1024-column tiles.
    (torch.float32, 256): ((32768, (1024, 8, 8)),),
}


def _get_topk_radix_tle_config(x_dtype, topk_elem_cnt, k, k_pad):
    # Base heuristic, used when no measured override applies.
    block_n_radix = max(k_pad, min(512, triton.next_power_of_2(topk_elem_cnt)))
    block_n_radix = min(block_n_radix, 1024)
    radix_bits = 4
    num_warps = 4

    best_min = -1
    for min_elem, config in _TOPK_RADIX_TLE_TUNED_CONFIGS.get((x_dtype, k), ()):
        if min_elem <= topk_elem_cnt and min_elem > best_min:
            best_min = min_elem
            block_n_radix, radix_bits, num_warps = config

    return block_n_radix, radix_bits, num_warps


_dispatch_topk_single_stage_kernel = (
    _topk_single_stage_kernel_runtime
    if runtime_device.vendor_name == "thead"
    else topk_single_stage_kernel
)
_dispatch_topk_stage1_kernel = (
    _topk_stage1_kernel_runtime
    if runtime_device.vendor_name == "thead"
    else topk_stage1_kernel
)
_dispatch_topk_stage2_kernel = (
    _topk_stage2_kernel_runtime
    if runtime_device.vendor_name == "thead"
    else topk_stage2_kernel
)


def topk(x, k, dim=-1, largest=True, sorted=True):
    logger.debug("GEMS TOPK")
    ndim = x.ndim
    rank = max(ndim, 1)
    if dim < -rank or dim >= rank:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-rank}, {rank - 1}], but got {dim})"
        )
    if dim < 0:
        dim = dim + rank

    descending = bool(largest)

    if ndim == 0:
        if k < 0 or k > 1:
            raise RuntimeError("selected index k out of range")
        y_vals = torch.empty((), device=x.device, dtype=x.dtype)
        y_idx = torch.empty((), device=x.device, dtype=torch.int64)
        with torch_device_fn.device(x.device):
            topk_strided_single_stage_kernel[(1,)](
                y_vals,
                y_idx,
                x,
                0,
                0,
                0,
                0,
                1,
                1,
                1,
                descending,
                (),
                (),
                (),
            )
        return (y_vals, y_idx)

    topk_elem_cnt = x.shape[dim]
    if k < 0 or k > topk_elem_cnt:
        raise RuntimeError("selected index k out of range")

    out_shape = tuple(k if i == dim else s for i, s in enumerate(x.shape))

    # Early return for k=0 or empty batch to avoid Triton kernel compilation error.
    # Triton's tl.arange(0, BLOCK_SIZE) requires BLOCK_SIZE > 0.
    if k == 0 or x.numel() == 0:
        return (
            torch.empty(out_shape, device=x.device, dtype=x.dtype),
            torch.empty(out_shape, device=x.device, dtype=torch.int64),
        )

    batch_size = math.prod(x.shape) // topk_elem_cnt
    use_contiguous_last_dim = dim == ndim - 1 and x.is_contiguous()

    if (
        HAS_TLE
        and sorted
        and descending
        and x.is_cuda
        and x.dtype in (torch.float16, torch.float32, torch.bfloat16)
        and k >= 8
        and topk_elem_cnt > 128
        and topk_elem_cnt <= 65535
        and triton.next_power_of_2(k) <= 1024
    ):
        k_pad = triton.next_power_of_2(k)
        y_vals = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        y_idx = torch.empty(out_shape, device=x.device, dtype=torch.int64)
        block_n_radix, radix_bits, num_warps = _get_topk_radix_tle_config(
            x.dtype, topk_elem_cnt, k, k_pad
        )

        if use_contiguous_last_dim:
            stride_xm = topk_elem_cnt
            stride_xn = 1
            stride_ym = k
            stride_yn = 1
            batch_shape = ()
            x_batch_strides = ()
            y_batch_strides = ()
        else:
            (
                stride_xm,
                stride_xn,
                stride_ym,
                stride_yn,
                batch_shape,
                x_batch_strides,
                y_batch_strides,
            ) = _prepare_topk_strided_layout(x, y_vals, dim)

        with torch_device_fn.device(x.device):
            topk_kernel_radix_tle[(batch_size,)](
                x,
                y_vals,
                y_idx,
                stride_xm,
                stride_ym,
                topk_elem_cnt,
                K=k,
                K_PAD=k_pad,
                BLOCK_N=block_n_radix,
                RADIX_BITS=radix_bits,
                stride_xn=stride_xn,
                stride_yn=stride_yn,
                BATCH_SHAPE=batch_shape,
                X_BATCH_STRIDES=x_batch_strides,
                Y_BATCH_STRIDES=y_batch_strides,
                num_warps=num_warps,
                num_stages=1,
            )
        return (y_vals, y_idx)

    if topk_elem_cnt < 4096:
        y_vals = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        y_idx = torch.empty(out_shape, device=x.device, dtype=torch.int64)

        BLOCK_SIZE = triton.next_power_of_2(topk_elem_cnt)

        with torch_device_fn.device(x.device):
            if use_contiguous_last_dim:
                _dispatch_topk_single_stage_kernel[(batch_size,)](
                    y_vals,
                    y_idx,
                    x,
                    k,
                    topk_elem_cnt,
                    BLOCK_SIZE,
                    descending,
                )
            else:
                (
                    stride_xm,
                    stride_xn,
                    stride_ym,
                    stride_yn,
                    batch_shape,
                    x_batch_strides,
                    y_batch_strides,
                ) = _prepare_topk_strided_layout(x, y_vals, dim)
                topk_strided_single_stage_kernel[(batch_size,)](
                    y_vals,
                    y_idx,
                    x,
                    stride_xm,
                    stride_xn,
                    stride_ym,
                    stride_yn,
                    k,
                    topk_elem_cnt,
                    BLOCK_SIZE,
                    descending,
                    batch_shape,
                    x_batch_strides,
                    y_batch_strides,
                )
        return (y_vals, y_idx)

    # Note(Zhengzekang): Maybe we should add a heuristic search in selecting a proper chunk size.
    if topk_elem_cnt < 1024:
        chunk_size = 256
    else:
        chunk_size = 1024

    # Note(Zhengzekang): We should promise chunk_size is larger than k.
    if chunk_size < k:
        chunk_size = triton.next_power_of_2(k)

    chunk_num = triton.cdiv(topk_elem_cnt, chunk_size)

    stage1_out = torch.empty(batch_size * chunk_num * k, device=x.device, dtype=x.dtype)
    stage1_out_idx = torch.empty(
        batch_size * chunk_num * k, device=x.device, dtype=torch.int64
    )

    stage2_out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
    stage2_out_idx = torch.empty(out_shape, device=x.device, dtype=torch.int64)

    stage2_elem_cnt = chunk_num * k
    BLOCK_SIZE = triton.next_power_of_2(stage2_elem_cnt)

    if use_contiguous_last_dim:
        with torch_device_fn.device(x.device):
            _dispatch_topk_stage1_kernel[
                batch_size,
                chunk_num,
            ](
                stage1_out,  # pointer to the output
                stage1_out_idx,  # pointer to the output
                x,  # pointer to the input
                k,
                topk_elem_cnt,
                chunk_size,
                descending,
            )

        with torch_device_fn.device(x.device):
            _dispatch_topk_stage2_kernel[batch_size,](
                stage2_out,
                stage2_out_idx,
                stage1_out,
                stage1_out_idx,
                dim,
                k,
                stage2_elem_cnt,
                BLOCK_SIZE,
                descending,
            )
    else:
        (
            stride_xm,
            stride_xn,
            stride_ym,
            stride_yn,
            batch_shape,
            x_batch_strides,
            y_batch_strides,
        ) = _prepare_topk_strided_layout(x, stage2_out, dim)
        with torch_device_fn.device(x.device):
            topk_strided_stage1_kernel[
                batch_size,
                chunk_num,
            ](
                stage1_out,
                stage1_out_idx,
                x,
                stride_xm,
                stride_xn,
                k,
                topk_elem_cnt,
                chunk_size,
                descending,
                batch_shape,
                x_batch_strides,
            )
            topk_strided_stage2_kernel[batch_size,](
                stage2_out,
                stage2_out_idx,
                stage1_out,
                stage1_out_idx,
                stride_ym,
                stride_yn,
                k,
                stage2_elem_cnt,
                BLOCK_SIZE,
                descending,
                batch_shape,
                y_batch_strides,
            )

    return (stage2_out, stage2_out_idx)
