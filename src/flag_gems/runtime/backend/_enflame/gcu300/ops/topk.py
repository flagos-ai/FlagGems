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
from flag_gems.utils.limits import get_dtype_max, get_dtype_min

from ..utils.config_utils import MAX_GRID_DIM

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


@libentry()
@triton.jit
def topk_stage1_kernel(
    y_ptr,
    index_ptr,
    x_ptr,
    k,
    M: tl.constexpr,
    N: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    DESCENDING: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
):
    for i in range(BLOCK_SIZE_M):
        cur_batch = tl.program_id(0) * BLOCK_SIZE_M + i
        if cur_batch < M:
            cur_chunk_idx = tl.program_id(1)
            chunk_num = tl.num_programs(1)

            y_ptr_cur = y_ptr + cur_batch * chunk_num * k + cur_chunk_idx * k
            index_ptr_cur = index_ptr + cur_batch * chunk_num * k + cur_chunk_idx * k

            chunk_offset = cur_chunk_idx * CHUNK_SIZE
            x_ptr_cur = x_ptr + cur_batch * N + chunk_offset

            cols = tl.arange(0, CHUNK_SIZE)
            mask = (chunk_offset + cols) < N

            mask_val = _get_finfo_val(
                x_ptr_cur.dtype.element_ty, return_max=not DESCENDING
            )
            x_val = tl.load(x_ptr_cur + cols, mask=mask, other=mask_val).to(tl.float32)
            for k_idx in range(k):
                if DESCENDING:
                    chunk_select_val = tl.max(x_val)
                    chunk_select_idx = tl.argmax(x_val, axis=0)
                else:
                    chunk_select_val = tl.min(x_val)
                    chunk_select_idx = tl.argmin(x_val, axis=0)

                tl.store(y_ptr_cur + k_idx, chunk_select_val)
                tl.store(index_ptr_cur + k_idx, chunk_select_idx + chunk_offset)

                if DESCENDING:
                    x_val = tl.where(
                        cols == chunk_select_idx,
                        _get_finfo_val(tl.float32, return_max=False),
                        x_val,
                    )
                else:
                    x_val = tl.where(
                        cols == chunk_select_idx,
                        _get_finfo_val(tl.float32, return_max=True),
                        x_val,
                    )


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
    # elif core.constexpr(x.dtype.primitive_bitwidth) == 64:
    #     idtype = core.int64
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
    # elif core.constexpr(ids.dtype.primitive_bitwidth) == 64:
    #     idx_dtype = core.int64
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


@libentry()
@triton.jit
def topk_stage2_kernel(
    y_ptr,
    index_ptr,
    chunk_x,
    chunk_index,
    sort_dim: tl.constexpr,
    k: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    DESCENDING: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
):
    for i in range(BLOCK_SIZE_M):
        cur_batch = tl.program_id(0) * BLOCK_SIZE_M + i
        if cur_batch < M:
            chunk_x_cur = cur_batch * N + chunk_x
            chunk_index_cur = cur_batch * N + chunk_index
            y_ptr_cur = cur_batch * k + y_ptr
            index_ptr_cur = cur_batch * k + index_ptr

            cols = tl.arange(0, BLOCK_SIZE)
            mask = cols < N

            mask_val = _get_finfo_val(
                chunk_x.dtype.element_ty, return_max=not DESCENDING
            )
            mask_index_val = _MIN_INT32_VAL if DESCENDING else _MAX_INT32_VAL

            chunk_x_val = tl.load(chunk_x_cur + cols, mask=mask, other=mask_val).to(
                tl.float32
            )
            chunk_index_val = tl.load(
                chunk_index_cur + cols, mask=mask, other=mask_index_val
            ).to(tl.int32)

            sorted_chunk_x, sorted_chunk_index = argsort(
                chunk_x_val, chunk_index_val, 0, descending=DESCENDING
            )
            tl.store(y_ptr_cur + cols, sorted_chunk_x, mask=cols < k)
            tl.store(index_ptr_cur + cols, sorted_chunk_index, mask=cols < k)


def topk(x, k, dim=-1, largest=True, sorted=True):
    logger.debug("GEMS_ENFLAME_GCU300 TOPK")
    # k can be 0 and should return empty tensors
    if k == 0:
        if dim < 0:
            dim = dim + x.ndim
        assert dim == x.ndim - 1, "Currently only support topk in last dimension"
        out_shape = x.shape[:-1] + (0,)
        values = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        indices = torch.empty(out_shape, device=x.device, dtype=torch.int64)
        return (values, indices)
    # If dim equals to last dim, we set it to -1.
    if dim < 0:
        dim = dim + x.ndim

    assert dim == x.ndim - 1, "Currently only support topk in last dimension"
    # assert sorted, "Currently only support sorted == True"

    descending = True
    if not largest:
        descending = False

    topk_elem_cnt = x.shape[dim]
    batch_size = math.prod(x.shape) // topk_elem_cnt

    grid_m = batch_size
    BLOCK_SIZE_M = 1
    if batch_size > 65535:
        grid_m = MAX_GRID_DIM
        BLOCK_SIZE_M = (batch_size + MAX_GRID_DIM - 1) // MAX_GRID_DIM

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
        batch_size * chunk_num * k, device=x.device, dtype=torch.int32
    )

    out_shape = x.shape[:-1] + (k,)
    stage2_out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
    stage2_out_idx = torch.empty(out_shape, device=x.device, dtype=torch.int32)

    with torch_device_fn.device(x.device):
        topk_stage1_kernel[
            grid_m,
            chunk_num,
        ](
            stage1_out,  # pointer to the output
            stage1_out_idx,  # pointer to the output
            x,  # pointer to the input
            k,
            batch_size,
            topk_elem_cnt,
            chunk_size,
            descending,
            BLOCK_SIZE_M,
        )
    stage2_elem_cnt = chunk_num * k
    BLOCK_SIZE = triton.next_power_of_2(stage2_elem_cnt)

    with torch_device_fn.device(x.device):
        topk_stage2_kernel[grid_m,](
            stage2_out,
            stage2_out_idx,
            stage1_out,
            stage1_out_idx,
            dim,
            k,
            batch_size,
            stage2_elem_cnt,
            BLOCK_SIZE,
            descending,
            BLOCK_SIZE_M,
        )

    return (stage2_out, stage2_out_idx.to(torch.int64))
