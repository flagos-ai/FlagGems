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
    out = inp if inplace else _clone_preserving_layout(inp)
    if has_internal_overlapping(out) == MemOverlap.Yes:
        raise RuntimeError("index_put output has internal memory overlap")
    if inplace and torch._C._overlaps(out, values):
        raise RuntimeError(
            "index_put output and values have unsupported memory overlap"
        )
    view, indices, positions = _prepare_indices(out, indices)
    if not positions:
        raise ValueError("At least one non-None index tensor is required")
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
