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
from contextlib import nullcontext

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

from flag_gems.ops.argsort import argsort as _argsort_rows
from flag_gems.ops.contiguous import contiguous
from flag_gems.runtime import device as runtime_device
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as tle
from flag_gems.utils.limits import get_dtype_max, get_dtype_min
from flag_gems.utils.triton_launch import compile_aware_launch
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
    mask_index_val = _MIN_INT32_VAL if DESCENDING else _MAX_INT32_VAL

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
    mask_index_val = _MIN_INT32_VAL if DESCENDING else _MAX_INT32_VAL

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
    ):
        pid = tl.program_id(0)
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
                x_ptrs = X + pid * stride_xm + offs_n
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
            x_ptrs = X + pid * stride_xm + offs_n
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
            x_ptrs = X + pid * stride_xm + offs_n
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
        yv_ptrs = Yv + pid * stride_ym + offs_k
        yi_ptrs = Yi + pid * stride_ym + offs_k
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


@triton.jit
def _rank_value(x, DESC: tl.constexpr):
    if x.dtype == tl.bfloat16:
        raw = x.to(tl.uint16, bitcast=True).to(tl.uint32)
        mag = raw & 0x7FFF
        rk = tl.where(raw >= 0x8000, raw ^ 0xFFFF, raw ^ 0x8000)
        rk = tl.where(mag == 0, 0x8000, rk)
        rk = tl.where(mag > 0x7F80, 0xFFFF, rk)
        return tl.where(DESC, rk, rk ^ 0xFFFF).to(tl.uint32)
    if x.dtype.is_floating():
        u = x.to(tl.float32).to(tl.uint32, bitcast=True)
        mag = u & 0x7FFFFFFF
        rk = tl.where((u >> 31) != 0, ~u, u ^ 0x80000000)
        rk = tl.where(mag == 0, 0x80000000, rk)
        rk = tl.where(mag > 0x7F800000, 0xFFFFFFFF, rk).to(tl.uint32)
    elif x.dtype.is_int_signed():
        rk = x.to(tl.int32).to(tl.uint32, bitcast=True) ^ 0x80000000
    else:
        rk = x.to(tl.uint32)
    if not DESC:
        rk = ~rk
    return rk


@triton.jit
def _write(X, V, Ids, rank, r, n, k, slot, mask, ONLY: tl.constexpr):
    ix = (~rank.to(tl.uint32)).to(tl.int64)
    if ONLY:
        selected = tl.max(tl.where(mask & (slot == k - 1), ix, 0), 0)
        tl.store(V + r, tl.load(X + r * n + selected))
        tl.store(Ids + r, selected)
    else:
        x = tl.load(X + r * n + ix, mask, other=0)
        tl.store(V + r * k + slot, x, mask)
        tl.store(Ids + r * k + slot, ix, mask)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["n"])
def _hist(
    X,
    M,
    H,
    n,
    G: tl.constexpr,
    B: tl.constexpr,
    DESC: tl.constexpr,
    SHIFT: tl.constexpr,
    FIRST: tl.constexpr,
    COPIES: tl.constexpr,
):
    shard = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    if FIRST:
        active = 1
        prefix = 0
    else:
        active = tl.load(M + row * 7) == 0
        prefix = tl.load(M + row * 7 + 1).to(tl.uint32, bitcast=True)
    if active:
        lane = tl.arange(0, B)
        if COPIES:
            STORAGE: tl.constexpr = 512 * COPIES
            # Pad each private 256-bin histogram so hot digits in adjacent
            # copies land in different shared-memory banks.
            scratch = tle_gpu.gpu.alloc(
                (STORAGE,),
                tl.int32,
                init_value=tl.full((STORAGE,), 0, tl.int32),
                nv_mma_shared_layout=False,
            )
        else:
            hist = tl.full((256,), 0, tl.int32)
        for base in range(shard * B, n, G * B):
            col = base + lane
            rk = _rank_value(tl.load(X + row * n + col, col < n, other=0), DESC)
            valid = col < n
            if not FIRST:
                valid &= (rk >> (SHIFT + 8)) == prefix
            digit = ((rk >> SHIFT) & 255).to(tl.int32)
            if COPIES:
                private_slot = digit + ((lane & (COPIES - 1)) * 257)
                local = tle_gpu.gpu.local_ptr(scratch, (private_slot,))
                tl.atomic_add(local, 1, valid, sem="relaxed", scope="cta")
            else:
                hist += tl.histogram(tl.where(valid, digit, 256), 256)
        if COPIES:
            i = tl.arange(0, 256 * COPIES)
            padded_slot = i + i // 256
            partial = tl.load(tle_gpu.gpu.local_ptr(scratch, (padded_slot,)))
            hist = tl.sum(tl.reshape(partial, (COPIES, 256)), axis=0)
        lane = tl.arange(0, 256)
        tl.store(H + (row * G + shard) * 256 + lane, hist)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["k"])
def _reduce(
    H,
    M,
    k,
    G: tl.constexpr,
    CAP: tl.constexpr,
    SHIFT: tl.constexpr,
    FIRST: tl.constexpr,
    NVIDIA_LAYOUT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if FIRST:
        active = 1
        prefix = tl.full((), 0, tl.uint32)
        above = 0
    else:
        active = tl.load(M + row * 7) == 0
        prefix = tl.load(M + row * 7 + 1).to(tl.uint32, bitcast=True)
        above = tl.load(M + row * 7 + 2)
    if active:
        g = tl.arange(0, G)
        b = tl.arange(0, 256)
        shards = tl.load(H + row * G * 256 + g[:, None] * 256 + b[None, :])
        if NVIDIA_LAYOUT:
            # Give the reverse scan a fresh 1D layout after the shard reduction.
            hist = tl.sum(shards.reshape(1, G, 256), 1).reshape(256)
        else:
            hist = tl.sum(shards, 0)
        prefix_counts = tl.cumsum(hist, 0, reverse=True) + above
        selected = (prefix_counts >= k) & (prefix_counts - hist < k)
        digit = tl.max(tl.where(selected, b, 0), 0)
        total = tl.max(tl.where(selected, prefix_counts, 0), 0)
        greater = tl.max(tl.where(selected, prefix_counts - hist, 0), 0)
        pref = (prefix << 8) | digit.to(tl.uint32)
        mode = tl.where(total <= CAP, 1, 2 if SHIFT == 0 else 0)
        tl.store(M + row * 7, mode)
        tl.store(M + row * 7 + 1, pref.to(tl.int32, bitcast=True))
        tl.store(M + row * 7 + 2, greater)
        tl.store(M + row * 7 + 3, (pref << SHIFT).to(tl.int32, bitcast=True))
        tl.store(M + row * 7 + 4, 0)
        tl.store(M + row * 7 + 5, 0)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["n", "k"])
def _collect(X, M, S, n, k, CAP: tl.constexpr, B: tl.constexpr, DESC: tl.constexpr):
    r = tl.program_id(1).to(tl.int64)
    col = tl.program_id(0) * B + tl.arange(0, B)
    rk = _rank_value(tl.load(X + r * n + col, col < n, other=0), DESC)
    cut = tl.load(M + r * 7 + 3).to(tl.uint32, bitcast=True)
    mask = (col < n) & (rk >= cut)
    if tl.load(M + r * 7) == 2:
        eq = (col < n) & (rk == cut)
        ec = tl.sum(eq.to(tl.int32), 0)
        if ec > 0:
            before = tl.atomic_add(M + r * 7 + 4, ec, sem="relaxed")
            pos = before + tl.cumsum(eq.to(tl.int32), 0)
            mask = mask & ((~eq) | (pos <= k - tl.load(M + r * 7 + 2)))
    count = tl.sum(mask.to(tl.int32), 0)
    if count > 0:
        before = tl.atomic_add(M + r * 7 + 5, count, sem="relaxed")
        pos = before + tl.cumsum(mask.to(tl.int32), 0) - 1
        key = (rk.to(tl.uint64) << 32) | (~col.to(tl.uint32)).to(tl.uint64)
        tl.store(S + r * CAP + pos, key.to(tl.int64, bitcast=True), mask)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["n", "k"])
def _emit(
    X, M, S, V, Ids, n, k, CAP: tl.constexpr, KP: tl.constexpr, ONLY: tl.constexpr
):
    r = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, CAP)
    count = tl.load(M + r * 7 + 5)
    keys = tl.load(S + r * CAP + lane, lane < count, other=0).to(
        tl.uint64, bitcast=True
    )
    winners = tl.topk(keys, KP)
    slot = tl.arange(0, KP)
    _write(X, V, Ids, winners, r, n, k, slot, slot < k, ONLY)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["n", "k"])
def _emit_compact_bf16(
    X,
    M,
    S,
    V,
    Ids,
    n,
    k,
    CAP: tl.constexpr,
    KP: tl.constexpr,
    SLOT_BITS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, CAP)
    count = tl.load(M + row * 7 + 5)
    valid = lane < count
    source = S + row * CAP
    keys = tl.load(source + lane, valid, other=0).to(tl.uint64, bitcast=True)
    # A candidate's temporary slot fits below the BF16 score key. Ordinary
    # torch.topk leaves the relative ordering of tied indices unspecified.
    rank = (keys >> 32).to(tl.uint32)
    compact = tl.where(valid, (rank << SLOT_BITS) | (CAP - 1 - lane), 0)
    winners = tl.topk(compact.to(tl.uint32), KP)
    slot = (CAP - 1 - (winners & (CAP - 1))).to(tl.int32)
    out = tl.arange(0, KP)
    indices = tle_gpu.gpu.alloc(
        (CAP,), tl.uint32, init_value=~keys.to(tl.uint32), nv_mma_shared_layout=False
    )
    index = tl.load(tle_gpu.gpu.local_ptr(indices, (slot,))).to(tl.int64)
    value = tl.load(X + row * n + index, out < k, other=0)
    tl.store(V + row * k + out, value, out < k)
    tl.store(Ids + row * k + out, index, out < k)


def _radix_row_topk(x, k, largest=True, gs=64, b=512, only=False):
    n = x.shape[-1]
    rows = x.numel() // n
    kp = triton.next_power_of_2(k)
    use_tle = (
        (tle_gpu is not None and hasattr(tle_gpu, "gpu"))
        and x.dtype == torch.bfloat16
        and not only
    )
    large_emit = use_tle and kp >= 1024
    # A second digit resolves an oversized cutoff bin before collection.
    # Keeping only one power-of-two run halves the large final sort.
    cap = max(256, kp if large_emit else kp * 2)
    g = min(gs, triton.next_power_of_2(triton.cdiv(n, b)))
    nvidia_layout = x.device.type == "cuda" and torch.version.hip is None
    h = torch.empty((rows, g, 256), device=x.device, dtype=torch.int32)
    m = torch.empty((rows, 7), device=x.device, dtype=torch.int32)
    s = torch.empty((rows, cap), device=x.device, dtype=torch.int64)
    shape = (*x.shape[:-1], 1 if only else k)
    v = torch.empty(shape, device=x.device, dtype=x.dtype)
    ids = torch.empty(shape, device=x.device, dtype=torch.int64)
    with _row_device_context(x.device):
        shifts = (8, 0) if x.dtype == torch.bfloat16 else (24, 16, 8, 0)
        for shift in shifts:
            first = shift == shifts[0]
            compile_aware_launch(_hist)[(g, rows)](
                x,
                m,
                h,
                n,
                g,
                b,
                largest,
                shift,
                first,
                4 if use_tle else 0,
                num_warps=4,
            )
            compile_aware_launch(_reduce)[(rows,)](
                h, m, k, g, cap, shift, first, nvidia_layout, num_warps=8
            )
        compile_aware_launch(_collect)[(triton.cdiv(n, b), rows)](
            x, m, s, n, k, cap, b, largest, num_warps=4
        )
        if use_tle:
            compile_aware_launch(_emit_compact_bf16)[(rows,)](
                x,
                m,
                s,
                v,
                ids,
                n,
                k,
                cap,
                kp,
                cap.bit_length() - 1,
                num_warps=16 if large_emit else 8,
            )
        else:
            compile_aware_launch(_emit)[(rows,)](
                x, m, s, v, ids, n, k, cap, kp, only, num_warps=8
            )
    return v, ids


@libentry()
@triton.jit(do_not_specialize=["N", "K", "START", "NUMEL"])
def _select_from_order_kernel(
    x, order, values, indices, N, K, START, NUMEL, BLOCK: tl.constexpr
):
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = offset < NUMEL
    row = offset // K
    col = offset % K + START
    index = tl.load(order + row * N + col, valid, other=0).to(tl.int64)
    value = tl.load(x + row * N + index, valid, other=0)
    tl.store(values + offset, value, valid)
    tl.store(indices + offset, index, valid)


def _select_from_order(x, order, start, count):
    shape = x.shape[:-1] + (count,)
    values = torch.empty(shape, dtype=x.dtype, device=x.device)
    indices = torch.empty(shape, dtype=torch.int64, device=x.device)
    if values.numel():
        with _row_device_context(x.device):
            compile_aware_launch(_select_from_order_kernel)[
                (triton.cdiv(values.numel(), 1024),)
            ](
                x,
                order,
                values,
                indices,
                x.shape[-1],
                count,
                start,
                values.numel(),
                BLOCK=1024,
            )
    return values, indices


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["n", "width", "k"])
def _packed_topk_tile(
    X,
    Keys,
    Next,
    Values,
    Ids,
    n,
    width,
    k,
    BLOCK: tl.constexpr,
    KEEP: tl.constexpr,
    MERGE: tl.constexpr,
    FINAL: tl.constexpr,
    LARGEST: tl.constexpr,
    FILTER: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    col = tile * BLOCK + lane
    if MERGE:
        packed = tl.load(Keys + row * width + col, col < width, other=0).to(
            tl.uint64, bitcast=True
        )
    else:
        x = tl.load(X + row * n + col, col < n, other=0)
        if x.dtype.is_floating():
            f = x.to(tl.float32)
            u = f.to(tl.uint32, bitcast=True)
            a = u & 0x7FFFFFFF
            rank = tl.where(u >> 31 != 0, ~u, u ^ 0x80000000)
            rank = tl.where(a == 0, 0x80000000, rank)
            rank = tl.where(a > 0x7F800000, 0xFFFFFFFF, rank).to(tl.uint32)
        elif x.dtype.is_int_signed():
            rank = x.to(tl.int32).to(tl.uint32, bitcast=True) ^ 0x80000000
        else:
            rank = x.to(tl.uint32)
        if not LARGEST:
            rank = ~rank
        packed = (rank.to(tl.uint64) << 32) | (~col.to(tl.uint32)).to(tl.uint64)
        packed = tl.where(col < n, packed, 0)
    slot = tl.arange(0, KEEP)
    if FILTER and not FINAL and KEEP > 1:
        # Intermediate runs need only the winning set. Select 32-bit scores and
        # compact IDs without sorting the 64-bit payload until the final block.
        score = (packed >> 32).to(tl.uint32)
        lower = tl.min(tl.topk(score, KEEP), 0)
        valid = packed != 0
        high = valid & (score > lower)
        equal = valid & (score == lower)
        equal_base = tl.sum(high.to(tl.int32), 0)
        pos = tl.where(
            high,
            tl.cumsum(high.to(tl.int32)) - 1,
            equal_base + tl.cumsum(equal.to(tl.int32)) - 1,
        )
        row_base = (row * tl.num_programs(0) + tile) * KEEP
        tl.store(
            Next + row_base + pos,
            packed.to(tl.int64, bitcast=True),
            (high | equal) & (pos < KEEP),
        )
        used = tl.sum(valid.to(tl.int32), 0)
        tl.store(Next + row_base + slot, 0, slot >= used)
    else:
        if BLOCK == 1:
            winners = packed
        elif KEEP == 1:
            winners = tl.max(packed, 0) + tl.full((1,), 0, tl.uint64)
        else:
            winners = tl.topk(packed, KEEP)
        if FINAL:
            idx = (~winners.to(tl.uint32)).to(tl.int64)
            val = tl.load(X + row * n + idx, slot < k, other=0)
            tl.store(Values + row * k + slot, val, slot < k)
            tl.store(Ids + row * k + slot, idx, slot < k)
        else:
            offset = (row * tl.num_programs(0) + tile) * KEEP + slot
            tl.store(Next + offset, winners.to(tl.int64, bitcast=True))


def _packed_topk(x, k, largest):
    n = x.shape[-1]
    rows = x.numel() // n
    keep = triton.next_power_of_2(k)
    block = min(triton.next_power_of_2(n), max(512, 2 * keep))
    filter_runs = keep >= 64 and n > block
    out_shape = (*x.shape[:-1], k)
    values = torch.empty(out_shape, device=x.device, dtype=x.dtype)
    ids = torch.empty(out_shape, device=x.device, dtype=torch.int64)
    # Every merge sees ordered, unique (score, original column) keys. Padding
    # sorts below even a valid -inf, and final values are reloaded verbatim.
    width = n
    previous = ids
    merging = False
    with _row_device_context(x.device):
        while True:
            size = min(block, triton.next_power_of_2(width))
            tiles = triton.cdiv(width, size)
            final = tiles == 1
            dest = (
                ids
                if final
                else torch.empty(
                    (rows, tiles * keep), device=x.device, dtype=torch.int64
                )
            )
            compile_aware_launch(_packed_topk_tile)[(tiles, rows)](
                x,
                previous,
                dest,
                values,
                ids,
                n,
                width,
                k,
                size,
                keep,
                merging,
                final,
                largest,
                filter_runs,
                num_warps=8 if size >= 4096 else 4,
            )
            if final:
                return values, ids
            previous = dest
            width = tiles * keep
            merging = True


def _row_topk(x, k, dim, largest):
    moved = x.movedim(dim, -1)
    rows = _row_topk_contiguous(moved)
    width = rows.shape[-1]
    if width >= 32768 and 128 <= k <= width // 8:
        values, indices = _radix_row_topk(
            rows, k, largest, gs=128 if width >= 262144 else 64, b=1024
        )
    elif k <= 1024:
        values, indices = _packed_topk(rows, k, largest)
    else:
        order = _argsort_rows(rows, dim=-1, descending=largest)
        values, indices = _select_from_order(rows, order, 0, k)
    return values.movedim(-1, dim), indices.movedim(-1, dim)


def _row_device_context(device):
    return (
        nullcontext()
        if torch.compiler.is_compiling()
        else torch_device_fn.device(device)
    )


@triton.jit
def _row_topk_offset(row, SHAPE: tl.constexpr, STRIDES: tl.constexpr):
    off = tl.full(row.shape, 0, tl.int64)
    for axis in tl.static_range(len(SHAPE) - 2, -1, -1):
        coord = row % SHAPE[axis]
        off += coord.to(tl.int64) * STRIDES[axis]
        row = row // SHAPE[axis]
    return off


@libentry()
@triton.jit(do_not_specialize=["NUMEL"])
def _row_topk_materialize(
    In, Out, NUMEL, SHAPE: tl.constexpr, STRIDES: tl.constexpr, BLOCK: tl.constexpr
):
    p = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = p < NUMEL
    n: tl.constexpr = SHAPE[-1]
    off = _row_topk_offset(p // n, SHAPE, STRIDES) + (p % n) * STRIDES[-1]
    value = tl.load(In + off, valid, other=0)
    tl.store(Out + p, value, valid)


def _row_topk_contiguous(x):
    if not torch.compiler.is_compiling():
        return contiguous(x)
    if x.is_contiguous():
        return x
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if out.numel():
        compile_aware_launch(_row_topk_materialize)[(triton.cdiv(out.numel(), 1024),)](
            x, out, out.numel(), tuple(x.shape), x.stride(), 1024
        )
    return out


@libentry()
@triton.jit(do_not_specialize=["NUMEL"])
def _row_topk_grad_zero(Out, NUMEL, BLOCK: tl.constexpr):
    p = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    tl.store(Out + p, 0, p < NUMEL)


@libentry()
@triton.jit(do_not_specialize=["NUMEL", "N"])
def _row_topk_grad_index(
    Values,
    Indices,
    Out,
    NUMEL,
    N,
    ID_SHAPE: tl.constexpr,
    ID_STRIDES: tl.constexpr,
    VALUE_SHAPE: tl.constexpr,
    VALUE_STRIDES: tl.constexpr,
    GATHER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    p = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = p < NUMEL
    k: tl.constexpr = ID_SHAPE[-1]
    row, slot = p // k, p % k
    id_off = _row_topk_offset(row, ID_SHAPE, ID_STRIDES)
    val_off = _row_topk_offset(row, VALUE_SHAPE, VALUE_STRIDES)
    idx = tl.load(Indices + id_off + slot * ID_STRIDES[-1], valid, other=0)
    valid &= (idx >= 0) & (idx < N)
    if GATHER:
        val = tl.load(Values + val_off + idx * VALUE_STRIDES[-1], valid, other=0)
        tl.store(Out + p, val, valid)
    else:
        val = tl.load(Values + val_off + slot * VALUE_STRIDES[-1], valid, other=0)
        # TopK returns unique indices per row; no scatter atomics or races.
        tl.store(Out + row * N + idx, val, valid)


def _row_topk_grad(values, indices, dim, input_shape, gather):
    ids = indices.movedim(dim, -1)
    vals = values.movedim(dim, -1)
    n = input_shape[dim]
    shape = ids.shape if gather else (*ids.shape[:-1], n)
    out = torch.empty(shape, dtype=values.dtype, device=values.device)
    with _row_device_context(values.device):
        if not gather and out.numel():
            compile_aware_launch(_row_topk_grad_zero)[
                (triton.cdiv(out.numel(), 1024),)
            ](out, out.numel(), 1024)
        if ids.numel():
            compile_aware_launch(_row_topk_grad_index)[
                (triton.cdiv(ids.numel(), 1024),)
            ](
                vals,
                ids,
                out,
                ids.numel(),
                n,
                tuple(ids.shape),
                ids.stride(),
                tuple(vals.shape),
                vals.stride(),
                gather,
                1024,
            )
    return out.movedim(-1, dim)


class _RowTopKScatterGrad(torch.autograd.Function):
    @staticmethod
    def forward(grad_values, indices, dim, shape):
        return _row_topk_grad(grad_values, indices, dim, shape, False)

    @staticmethod
    def setup_context(ctx, inputs, output):
        _, indices, dim, shape = inputs
        ctx.dim = dim
        ctx.shape = shape
        ctx.save_for_backward(indices)

    @staticmethod
    def backward(ctx, grad):
        (indices,) = ctx.saved_tensors
        return (
            _RowTopKGatherGrad.apply(grad, indices, ctx.dim, ctx.shape),
            None,
            None,
            None,
        )


class _RowTopKGatherGrad(torch.autograd.Function):
    @staticmethod
    def forward(grad, indices, dim, shape):
        return _row_topk_grad(grad, indices, dim, shape, True)

    @staticmethod
    def setup_context(ctx, inputs, output):
        _, indices, dim, shape = inputs
        ctx.dim = dim
        ctx.shape = shape
        ctx.save_for_backward(indices)

    @staticmethod
    def backward(ctx, grad):
        (indices,) = ctx.saved_tensors
        return (
            _RowTopKScatterGrad.apply(grad, indices, ctx.dim, ctx.shape),
            None,
            None,
            None,
        )


class _RowTopK(torch.autograd.Function):
    @staticmethod
    def forward(x, k, dim, largest):
        return _row_topk(x, k, dim, largest)

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, _, dim, _ = inputs
        _, indices = output
        ctx.input_shape = tuple(x.shape)
        ctx.dim = dim
        ctx.mark_non_differentiable(indices)
        ctx.save_for_backward(indices)

    @staticmethod
    def backward(ctx, grad_values, unused_indices):
        (indices,) = ctx.saved_tensors
        return (
            _RowTopKScatterGrad.apply(grad_values, indices, ctx.dim, ctx.input_shape),
            None,
            None,
            None,
        )


def _select_rows(x, k, dim, largest, sorted):
    # A sorted result is also valid for the unordered TopK contract.
    if not torch.compiler.is_compiling():
        logger.debug("GEMS TOPK ROW_SELECTION")
    return _RowTopK.apply(x, k, dim, largest)


def topk(x, k, dim=-1, largest=True, sorted=True):
    logger.debug("GEMS TOPK")
    # If dim equals to last dim, we set it to -1.
    if dim < 0:
        dim = dim + x.ndim

    assert dim == x.ndim - 1, "Currently only support topk in last dimension"
    # assert sorted, "Currently only support sorted == True"

    # Early return for k=0 to avoid Triton kernel compilation error.
    # Triton's tl.arange(0, BLOCK_SIZE) requires BLOCK_SIZE > 0.
    # When k=0, stage2_elem_cnt becomes 0, leading to BLOCK_SIZE=0.
    if k == 0:
        out_shape = list(x.shape[:-1]) + [0]
        return (
            torch.empty(out_shape, device=x.device, dtype=x.dtype),
            torch.empty(out_shape, device=x.device, dtype=torch.int64),
        )

    # The kernels below assume a dense (batch, dim) layout: the batch stride is
    # the last-dim size and the last-dim stride is 1. Materialise strided views
    # (e.g. ``x.t().contiguous().t()``) first, otherwise they read elements at
    # the wrong offsets and return wrong values/indices (issue #7829).
    x = x.contiguous()

    descending = True
    if not largest:
        descending = False

    topk_elem_cnt = x.shape[dim]
    batch_size = math.prod(x.shape) // topk_elem_cnt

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
        out_shape = x.shape[:-1] + (k,)
        y_vals = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        y_idx = torch.empty(out_shape, device=x.device, dtype=torch.int64)
        block_n_radix, radix_bits, num_warps = _get_topk_radix_tle_config(
            x.dtype, topk_elem_cnt, k, k_pad
        )

        logger.debug(
            "GEMS TOPK TLE_RADIX block=%d bits=%d warps=%d",
            block_n_radix,
            radix_bits,
            num_warps,
        )
        x_2d = x.reshape(batch_size, topk_elem_cnt)
        y_vals_2d = y_vals.reshape(batch_size, k)
        y_idx_2d = y_idx.reshape(batch_size, k)
        with torch_device_fn.device(x.device):
            topk_kernel_radix_tle[(batch_size,)](
                x_2d,
                y_vals_2d,
                y_idx_2d,
                x_2d.stride(0),
                y_vals_2d.stride(0),
                topk_elem_cnt,
                K=k,
                K_PAD=k_pad,
                BLOCK_N=block_n_radix,
                RADIX_BITS=radix_bits,
                num_warps=num_warps,
                num_stages=1,
            )
        return (y_vals, y_idx)

    if topk_elem_cnt < 4096:
        out_shape = x.shape[:-1] + (k,)

        y_vals = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        y_idx = torch.empty(out_shape, device=x.device, dtype=torch.int64)

        BLOCK_SIZE = triton.next_power_of_2(topk_elem_cnt)

        with torch_device_fn.device(x.device):
            _dispatch_topk_single_stage_kernel[(batch_size,)](
                y_vals,
                y_idx,
                x,
                k,
                topk_elem_cnt,
                BLOCK_SIZE,
                descending,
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

    # The iterative merge reduces every candidate once per winner. Bound that
    # work before allocating either staging buffer. The row selector packs
    # small k, sorts dense selections, and uses radix selection for wide rows.
    stage2_elem_cnt = chunk_num * k
    if (
        (stage2_elem_cnt > 8192 or k > 1024)
        and runtime_device.vendor_name in ("nvidia", "mthreads")
        and x.dtype in (torch.float16, torch.float32, torch.bfloat16)
        and 0 < k <= min(topk_elem_cnt, 4096)
        and topk_elem_cnt <= 1_000_000
        and 0 < batch_size <= 65535
    ):
        return _select_rows(x, k, dim, largest, sorted)

    stage1_out = torch.empty(batch_size * chunk_num * k, device=x.device, dtype=x.dtype)
    stage1_out_idx = torch.empty(
        batch_size * chunk_num * k, device=x.device, dtype=torch.int64
    )

    out_shape = x.shape[:-1] + (k,)
    stage2_out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
    stage2_out_idx = torch.empty(out_shape, device=x.device, dtype=torch.int64)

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
    BLOCK_SIZE = triton.next_power_of_2(stage2_elem_cnt)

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

    return (stage2_out, stage2_out_idx)
