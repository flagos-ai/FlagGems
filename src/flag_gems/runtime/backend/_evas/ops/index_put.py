"""Stable advanced-index slice owners for writes and duplicate accumulation."""

import importlib.util
import logging
import math
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry
from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import write_atomic
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping

from ..utils.int64 import compare_words, scaled_add_words
from .gather import _word_buffer
from .index import _prepare_indices
from .index_add import _sorted_source_positions

logger = logging.getLogger(__name__)


@lru_cache(None)
def _keys_kernel(index_count):
    pointers = ", ".join(f"index{i}" for i in range(index_count))
    body = f"""import triton
import triton.language as tl
from flag_gems.utils import libentry

@libentry()
@triton.jit
def _advanced_keys({pointers}, keys, size,
    shape: tl.constexpr, products: tl.constexpr,
    strides: tl.constexpr, input_strides: tl.constexpr,
    BLOCK: tl.constexpr):
    lanes = tl.arange(0, BLOCK)
    start = tl.program_id(0) * BLOCK
    valid = lanes < size - start
    positions = start + lanes
    key = tl.full((BLOCK,), 0, tl.int64)
"""
    for index in range(index_count):
        body += f"""    offset = tl.full((BLOCK,), 0, tl.int64)
    for axis in tl.static_range(len(shape)):
        coordinate = positions // products[axis] % shape[axis]
        offset += coordinate.to(tl.int64) * strides[{index}][axis]
    selected = tl.load(index{index} + tl.where(valid, offset, 0), valid, other=0)
    key += selected.to(tl.int64) * input_strides[{index}]
"""
    body += """    tl.store(keys + positions, key.to(tl.int32), valid)
"""
    path = code_cache_dir() / f"evas_advanced_keys_{index_count}.py"
    write_atomic(path, body)
    spec = importlib.util.spec_from_file_location(
        f"_evas_advanced_keys_{index_count}", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._advanced_keys


@triton.jit
def _source_base(position, shape: tl.constexpr, strides: tl.constexpr):
    base = tl.full((), 0, tl.int64)
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        coordinate = position % shape[axis]
        position = position // shape[axis]
        base += coordinate.to(tl.int64) * strides[axis]
    return base


@libentry()
@triton.jit
def _put_groups(
    out,
    values,
    keys,
    order,
    size,
    rows,
    basic_shape: tl.constexpr,
    out_basic_strides: tl.constexpr,
    value_basic_strides: tl.constexpr,
    index_shape: tl.constexpr,
    value_index_strides: tl.constexpr,
    WORDS: tl.constexpr,
    ACCUMULATE: tl.constexpr,
    INTEGER: tl.constexpr,
    INT64: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    position = tl.program_id(1)
    original = tl.load(order + position)
    key = tl.load(keys + original)
    previous = tl.load(order + tl.maximum(position - 1, 0))
    previous_key = tl.load(keys + previous)
    first = (position == 0).to(tl.int32)
    different = ((key ^ previous_key) != 0).to(tl.int32)
    if first + different != 0:
        end = position + 1
        if end < size:
            following = tl.load(order + end)
            following_key = tl.load(keys + following)
            if (key ^ following_key) == 0:
                lower = end
                upper = size
                for step in range(SEARCH_STEPS):
                    if lower < upper:
                        middle = lower + (upper - lower) // 2
                        item = tl.load(order + middle)
                        candidate = tl.load(keys + item)
                        zero = tl.full((), 0, tl.uint32)
                        if compare_words(candidate, zero, key, zero, "le"):
                            lower = middle + 1
                        else:
                            upper = middle
                end = lower
        lanes = tl.arange(0, BLOCK)
        start = tl.program_id(0) * BLOCK
        valid = lanes < rows - start
        remaining = start + lanes
        output_offset = tl.full((BLOCK,), 0, tl.int64)
        values_offset = tl.full((BLOCK,), 0, tl.int64)
        for axis in tl.static_range(len(basic_shape) - 1, -1, -1):
            coordinate = remaining % basic_shape[axis]
            remaining = remaining // basic_shape[axis]
            output_offset += coordinate.to(tl.int64) * out_basic_strides[axis]
            values_offset += coordinate.to(tl.int64) * value_basic_strides[axis]
        # The launcher checks the complete output/value word spans. Narrow
        # relative element offsets before selection: SDK where regions cannot
        # keep i64 payloads, while scalar allocation bases remain wide.
        output_offset = tl.where(
            valid, (output_offset + key.to(tl.int64)).to(tl.int32), 0
        )
        if ACCUMULATE:
            if INT64:
                low = tl.load(out + output_offset * 2, valid, other=0).to(tl.uint32)
                high = tl.load(out + output_offset * 2 + 1, valid, other=0).to(
                    tl.uint32
                )
            else:
                if INTEGER:
                    accumulator = tl.load(out + output_offset, valid, other=0).to(
                        tl.int32
                    )
                else:
                    accumulator = tl.load(out + output_offset, valid, other=0).to(
                        tl.float32
                    )
            for item in range(position, end):
                source_position = tl.load(order + item)
                source_base = _source_base(
                    source_position, index_shape, value_index_strides
                )
                source_offset = tl.where(
                    valid, (values_offset + source_base).to(tl.int32), 0
                )
                if INT64:
                    update_low = tl.load(values + source_offset * 2, valid, other=0)
                    update_high = tl.load(
                        values + source_offset * 2 + 1, valid, other=0
                    )
                    low, high = scaled_add_words(
                        low, high, update_low, update_high, 1, 0, False
                    )
                else:
                    update = tl.load(values + source_offset, valid, other=0)
                    if INTEGER:
                        accumulator += update.to(tl.int32)
                    else:
                        accumulator += update.to(tl.float32)
            if INT64:
                tl.store(out + output_offset * 2, low, valid)
                tl.store(out + output_offset * 2 + 1, high, valid)
            else:
                tl.store(out + output_offset, accumulator, valid)
        else:
            source_position = tl.load(order + end - 1)
            source_base = _source_base(
                source_position, index_shape, value_index_strides
            )
            source_offset = tl.where(
                valid, (values_offset + source_base).to(tl.int32), 0
            )
            for word in tl.static_range(WORDS):
                value = tl.load(values + source_offset * WORDS + word, valid, other=0)
                tl.store(out + output_offset * WORDS + word, value, valid)


@libentry()
@triton.jit(do_not_specialize=["M"])
def _check_row_unique_identity(row_ptr, flags_ptr, M, BLOCK: tl.constexpr):
    lanes = tl.arange(0, BLOCK)
    not_inc_vec = tl.zeros((BLOCK,), dtype=tl.int32)
    not_id_vec = tl.zeros((BLOCK,), dtype=tl.int32)
    for start in range(0, M, BLOCK):
        pos = start + lanes
        valid = pos < M
        cur = tl.load(row_ptr + pos, mask=valid, other=0)
        not_id_vec = not_id_vec | (valid & (cur != pos)).to(tl.int32)
        valid_next = (pos + 1) < M
        nxt = tl.load(
            row_ptr + tl.where(valid_next, pos + 1, 0), mask=valid_next, other=0
        )
        not_inc_vec = not_inc_vec | (valid_next & (cur >= nxt)).to(tl.int32)
    tl.store(flags_ptr, (tl.sum(not_inc_vec, axis=0) != 0).to(tl.int32))
    tl.store(flags_ptr + 1, (tl.sum(not_id_vec, axis=0) != 0).to(tl.int32))


@libentry()
@triton.jit(do_not_specialize=["M", "N", "K"])
def _index_put_2d_unique_rows_kernel(
    inp,
    out,
    row_ptr,
    col_ptr,
    val_ptr,
    M,
    N,
    K,
    FUSE_COPY: tl.constexpr,
    VAL_STRIDE_M: tl.constexpr,
    VAL_STRIDE_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    base_m = pid * BLOCK_M
    for i in range(BLOCK_M):
        m = base_m + i
        if m < M:
            dst_r = m if FUSE_COPY else tl.load(row_ptr + m)
            out_row = dst_r * N
            if FUSE_COPY:
                for col_start in range(0, N, BLOCK_N):
                    cols = col_start + tl.arange(0, BLOCK_N)
                    valid_n = cols < N
                    v = tl.load(inp + out_row + cols, mask=valid_n, other=0)
                    tl.store(out + out_row + cols, v, mask=valid_n)
            idx_row = m * K
            for k_start in range(0, K, BLOCK_K):
                ks = k_start + tl.arange(0, BLOCK_K)
                valid_k = ks < K
                dst_cols = tl.load(col_ptr + idx_row + ks, mask=valid_k, other=0)
                v_off = m * VAL_STRIDE_M + ks * VAL_STRIDE_K
                val = tl.load(
                    val_ptr + tl.where(valid_k, v_off, 0), mask=valid_k, other=0
                )
                dst_off = tl.where(valid_k, out_row + dst_cols, 0)
                tl.store(out + dst_off, val, mask=valid_k)


_CLONE_KEY = torch._C.DispatchKeySet(torch._C.DispatchKey.CompositeExplicitAutograd)


def _clone_preserving_layout(inp):
    order = sorted(range(inp.ndim), key=lambda axis: inp.stride(axis), reverse=True)
    if order != list(
        range(inp.ndim)
    ) and torch.ops.aten.is_non_overlapping_and_dense(  # allow-torch-compute: layout/clone helper
        inp
    ):
        # Native preserve-format clones of transposes can have padded physical
        # shard descriptors that do not describe their logical dense storage.
        # Own a contiguous allocation in physical order, then restore the same
        # logical strides without changing the input or the clone's values.
        copied = torch.ops.aten.clone.default.redispatch(  # allow-torch-compute: layout/clone helper
            _CLONE_KEY, inp.permute(order), memory_format=torch.contiguous_format
        )
        return copied.as_strided(inp.shape, inp.stride())
    return torch.ops.aten.clone.default.redispatch(  # allow-torch-compute: layout/clone helper
        _CLONE_KEY, inp
    )


def _index_put(inp, indices, values, accumulate, inplace):
    if not isinstance(values, torch.Tensor) or values.dtype != inp.dtype:
        raise RuntimeError("index_put input and values must have the same dtype")
    if has_internal_overlapping(inp) == MemOverlap.Yes:
        raise RuntimeError("index_put output has internal memory overlap")
    if inplace and torch._C._overlaps(inp, values):
        raise RuntimeError(
            "index_put output and values have unsupported memory overlap"
        )
    inp_view, norm_indices, positions = _prepare_indices(inp, indices)
    if not positions:
        raise ValueError("At least one non-None index tensor is required")

    # Fast path for 2D non-accumulating (row[M,1], col[M,K]) with strictly increasing rows:
    # avoids _advanced_keys, 5-pass radix sort, and 16K-CTA _put_groups.
    if (
        not accumulate
        and inp_view.ndim == 2
        and positions == (0, 1)
        and inp_view.is_contiguous()
        and inp_view.storage_offset() == 0
        and inp_view.element_size() <= 4
        and norm_indices[0].ndim == 2
        and norm_indices[0].stride(1) == 0
        and norm_indices[1].is_contiguous()
        and norm_indices[1].storage_offset() == 0
        and inp_view.numel() <= 2**31 - 1
        and norm_indices[1].numel() <= 2**31 - 1
    ):
        M, K = norm_indices[0].shape
        N = inp_view.shape[1]
        if M > 0 and K > 0 and inp_view.numel() > 0:
            val_dev = values.to(inp_view.device)
            val_bcast = val_dev.broadcast_to((M, K))
            vs_m, vs_k = val_bcast.stride(0), val_bcast.stride(1)
            if (vs_k in (0, 1)) and (vs_m in (0, K)) and val_dev.storage_offset() == 0:
                row_1d = norm_indices[0][:, 0].contiguous()
                flags = torch.empty((2,), dtype=torch.int32, device=inp_view.device)
                blk_chk = min(1024, max(64, triton.next_power_of_2(M)))
                _check_row_unique_identity[(1,)](
                    row_1d, flags, M, BLOCK=blk_chk, num_warps=1, num_stages=1
                )
                not_inc, not_id = flags.cpu().tolist()
                if not_inc == 0:
                    fuse_copy = (
                        (not inplace) and (not_id == 0) and (M == inp_view.shape[0])
                    )
                    if fuse_copy:
                        out = torch.empty_like(inp_view)
                    else:
                        out = (
                            inp_view if inplace else _clone_preserving_layout(inp_view)
                        )
                    block_m = (
                        32
                        if M >= 2048
                        else (16 if M >= 512 else (4 if M >= 128 else 1))
                    )
                    block_n = min(8192, max(64, triton.next_power_of_2(N)))
                    block_k = min(2048, max(64, triton.next_power_of_2(K)))
                    _index_put_2d_unique_rows_kernel[(triton.cdiv(M, block_m),)](
                        inp_view,
                        out,
                        row_1d,
                        norm_indices[1],
                        val_dev,
                        M,
                        N,
                        K,
                        FUSE_COPY=fuse_copy,
                        VAL_STRIDE_M=vs_m,
                        VAL_STRIDE_K=vs_k,
                        BLOCK_M=block_m,
                        BLOCK_N=block_n,
                        BLOCK_K=block_k,
                        num_warps=1,
                        num_stages=1,
                    )
                    return out

    out = inp if inplace else _clone_preserving_layout(inp)
    view = (
        out.as_strided(inp_view.shape, inp_view.stride(), out.storage_offset())
        if out.shape != inp_view.shape
        else out
    )
    indices = norm_indices
    # Broadcast views created below Autograd can lose their owning base.
    # Own the small advanced-coordinate grid before handing it to the launcher.
    tensors = [indices[axis].contiguous() for axis in positions]
    index_shape = tuple(tensors[0].shape)
    basic_axes = tuple(axis for axis in range(view.ndim) if axis not in positions)
    basic_shape = tuple(view.shape[axis] for axis in basic_axes)
    adjacent = positions[-1] - positions[0] + 1 == len(positions)
    insertion = positions[0] if adjacent else 0
    selected_shape = basic_shape[:insertion] + index_shape + basic_shape[insertion:]
    value_base = values.to(out.device)
    values = value_base.broadcast_to(selected_shape)
    size, rows = math.prod(index_shape), math.prod(basic_shape)
    if not size or not rows or not out.numel():
        return out
    if accumulate and (out.dtype.is_complex or out.dtype == torch.float64):
        raise NotImplementedError(
            "EVAS index_put accumulation supports real types up to float32 and int64"
        )
    width = 1 + sum(
        (extent - 1) * stride for extent, stride in zip(view.shape, view.stride())
    )
    words = max(out.element_size() // 4, 1)
    value_width = 1 + sum(
        (extent - 1) * stride for extent, stride in zip(selected_shape, values.stride())
    )
    if width * words > 2**31 or value_width * words > 2**31 or size >= 2**31:
        raise NotImplementedError(
            "EVAS index_put output/value word offsets and source positions "
            "must fit int32"
        )
    keys = torch.empty((size,), dtype=torch.int32, device=out.device)
    _keys_kernel(len(tensors))[(triton.cdiv(size, 512),)](
        *tensors,
        keys,
        size,
        shape=index_shape,
        products=tuple(
            math.prod(index_shape[axis + 1 :]) for axis in range(len(index_shape))
        ),
        strides=tuple(tuple(tensor.stride()) for tensor in tensors),
        input_strides=tuple(view.stride(axis) for axis in positions),
        BLOCK=512,
        num_warps=1,
    )
    order = _sorted_source_positions(keys, width)
    int64 = out.dtype == torch.int64
    raw = not accumulate or int64
    basic_output_axes = tuple(
        axis if axis < insertion else axis + len(index_shape)
        for axis in range(len(basic_axes))
    )
    _put_groups[(triton.cdiv(rows, 512), size)](
        _word_buffer(view, words) if raw else view,
        # Broadcast strides describe reads; the original value tensor owns storage.
        _word_buffer(value_base, words) if raw else value_base,
        keys,
        order,
        size,
        rows,
        basic_shape=basic_shape,
        out_basic_strides=tuple(view.stride(axis) for axis in basic_axes),
        value_basic_strides=tuple(values.stride(axis) for axis in basic_output_axes),
        index_shape=index_shape,
        value_index_strides=tuple(
            values.stride(insertion + axis) for axis in range(len(index_shape))
        ),
        WORDS=words,
        ACCUMULATE=accumulate,
        INTEGER=not out.dtype.is_floating_point,
        INT64=int64,
        SEARCH_STEPS=size.bit_length(),
        BLOCK=512,
        enable_fp_fusion=False,
        num_warps=1,
    )
    return out


def index_put(inp, indices, values, accumulate=False):
    logger.debug("GEMS_EVAS INDEX_PUT")
    return _index_put(inp, indices, values, accumulate, False)


def index_put_(inp, indices, values, accumulate=False):
    logger.debug("GEMS_EVAS INDEX_PUT_")
    return _index_put(inp, indices, values, accumulate, True)


def _index_put_impl_(inp, indices, values, accumulate=False, unsafe=False):
    logger.debug("GEMS_EVAS _INDEX_PUT_IMPL_")
    return _index_put(inp, indices, values, accumulate, True)
