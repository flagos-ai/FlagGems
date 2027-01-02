"""Checked advanced gathers with word-preserving data copies."""

import importlib.util
import logging
import math
from functools import lru_cache

import torch
import triton

from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import write_atomic

from ..utils.advanced_indices import checked_advanced_indices
from .gather import _word_buffer
from .index_select import launch_contiguous_index_select
from .nonzero import nonzero

logger = logging.getLogger(__name__)


def _offsets_fit_i32(shape, strides, words=1):
    """Prove every reachable word offset and stride product fits signed i32."""
    limit = 2**31 - 1
    if any(size == 0 for size in shape):
        return True
    if any(stride < 0 or stride * words > limit for stride in strides):
        return False
    maximum = sum((size - 1) * stride for size, stride in zip(shape, strides))
    return maximum * words + words - 1 <= limit


def _prepare_indices(inp, indices):
    indices = list(indices)
    if not indices:
        raise ValueError("at least one index must be provided")
    consumed = sum(
        (
            index.ndim
            if isinstance(index, torch.Tensor)
            and index.dtype in (torch.bool, torch.uint8, torch.int8)
            else 1
        )
        for index in indices
    )
    if consumed > inp.ndim:
        raise IndexError("too many indices for tensor")
    processed = []
    for index in indices:
        axis = len(processed)
        if index is None:
            if axis >= inp.ndim:
                raise IndexError("too many indices for tensor")
            processed.append(None)
            continue
        if not isinstance(index, torch.Tensor):
            raise TypeError(
                "tensors used as indices must be long, int, byte or bool tensors"
            )
        if index.device != inp.device:
            index = index.to(inp.device)
        if index.dtype in (torch.bool, torch.uint8, torch.int8):
            if index.ndim == 0:
                # A scalar boolean adds an advanced-index axis instead of
                # consuming an input dimension. This is scalar metadata only.
                inp = inp.unsqueeze(axis)
                index = torch.zeros(
                    (int(bool(index.item())),), dtype=torch.int32, device=inp.device
                )
                processed.append(index)
                continue
            if axis + index.ndim > inp.ndim:
                raise IndexError("too many indices for tensor")
            if tuple(index.shape) != tuple(inp.shape[axis : axis + index.ndim]):
                raise IndexError(
                    "The shape of the mask does not match the indexed tensor"
                )
            for coordinate in nonzero(index, as_tuple=True):
                axis = len(processed)
                processed.append(
                    checked_advanced_indices(coordinate, inp.shape[axis], "index")
                )
        else:
            if axis >= inp.ndim:
                raise IndexError("too many indices for tensor")
            processed.append(checked_advanced_indices(index, inp.shape[axis], "index"))
    processed.extend([None] * (inp.ndim - len(processed)))
    positions = tuple(axis for axis, index in enumerate(processed) if index is not None)
    if positions:
        broadcasted = (
            torch.broadcast_tensors(  # allow-torch-compute: pure view broadcast
                *(processed[axis] for axis in positions)
            )
        )
        for axis, index in zip(positions, broadcasted):
            processed[axis] = index
    return inp, processed, positions


@lru_cache(None)
def _gather_kernel(index_count):
    # Separate pointer parameters keep the established EVAS launcher ABI.
    pointers = ", ".join(f"index{i}" for i in range(index_count))
    body = f"""import triton
import triton.language as tl
from flag_gems.utils import libentry

@libentry()
@triton.jit(do_not_specialize=["window_start", "window_end"])
def _advanced_gather(inp, {pointers}, out, numel, window_start, window_end,
    shape: tl.constexpr, products: tl.constexpr, input_strides: tl.constexpr,
    basic_axes: tl.constexpr, basic_output_axes: tl.constexpr,
    index_axes: tl.constexpr, index_strides: tl.constexpr,
    insertion: tl.constexpr, index_rank: tl.constexpr,
    INPUT_WIDE: tl.constexpr, INDEX_WIDE: tl.constexpr,
    WINDOW_INDEX: tl.constexpr, WORDS: tl.constexpr, BLOCK: tl.constexpr):
    lanes = tl.arange(0, BLOCK)
    start = tl.program_id(0) * BLOCK
    valid = lanes < numel - start
    offsets = start + lanes
    input_dtype: tl.constexpr = tl.int64 if INPUT_WIDE else tl.int32
    input_offset = tl.full((BLOCK,), 0, input_dtype)
    for item in tl.static_range(len(basic_axes)):
        coordinate = offsets // products[basic_output_axes[item]] % shape[basic_output_axes[item]]
        input_offset += coordinate.to(input_dtype) * input_strides[basic_axes[item]]
"""
    for index in range(index_count):
        body += f"""    metadata_dtype{index}: tl.constexpr = tl.int64 if INDEX_WIDE[{index}] else tl.int32
    metadata_offset = tl.full((BLOCK,), 0, metadata_dtype{index})
    for axis in tl.static_range(index_rank):
        coordinate = offsets // products[insertion + axis] % shape[insertion + axis]
        metadata_offset += coordinate.to(metadata_dtype{index}) * index_strides[{index}][axis]
    selected = tl.load(index{index} + tl.where(valid, metadata_offset, 0), valid, other=0)
    if WINDOW_INDEX == {index}:
        valid = valid & (selected >= window_start) & (selected < window_end)
        selected = tl.where(valid, selected - window_start, 0)
    input_offset += selected.to(input_dtype) * input_strides[index_axes[{index}]]
"""
    body += """    input_offset = tl.where(valid, input_offset, 0)
    output_offset = tl.where(valid, offsets, 0)
    for word in tl.static_range(WORDS):
        value = tl.load(inp + input_offset * WORDS + word, valid, other=0)
        tl.store(out + output_offset * WORDS + word, value, valid)
"""
    path = code_cache_dir() / f"evas_advanced_gather_{index_count}.py"
    write_atomic(path, body)
    spec = importlib.util.spec_from_file_location(
        f"_evas_advanced_gather_{index_count}", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._advanced_gather


def _gather_windows(inp, positions, words, input_wide, output_size):
    """Keep offsets within i32 by rebasing dense row tables on device views."""
    limit = 2**31 - 1
    if input_wide and output_size * words <= limit:
        for item, axis in enumerate(positions):
            if inp.size(axis) <= 1 or not inp.movedim(axis, 0).is_contiguous():
                continue
            # The indexed axis covers contiguous rows, including the case
            # where a transpose has moved that axis away from dimension 0.
            rows = limit // (inp.stride(axis) * words)
            if 0 < rows < inp.size(axis):
                for start in range(0, inp.size(axis), rows):
                    end = min(start + rows, inp.size(axis))
                    yield inp.narrow(axis, start, end - start), (item, start, end)
                return
    yield inp, (-1, 0, 0)


def index(inp, indices):
    logger.debug("GEMS_EVAS INDEX")
    inp, indices, positions = _prepare_indices(inp, indices)
    if not positions:
        return inp.contiguous()
    tensors = [indices[axis] for axis in positions]
    index_shape = tuple(tensors[0].shape)
    basic_axes = tuple(axis for axis in range(inp.ndim) if axis not in positions)
    adjacent = positions[-1] - positions[0] + 1 == len(positions)
    insertion = positions[0] if adjacent else 0
    basic_shape = tuple(inp.shape[axis] for axis in basic_axes)
    shape = basic_shape[:insertion] + index_shape + basic_shape[insertion:]
    basic_output_axes = tuple(
        axis if axis < insertion else axis + len(index_shape)
        for axis in range(len(basic_axes))
    )
    out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
    if out.numel():
        if (
            len(tensors) == 1
            and tensors[0].ndim == 1
            and launch_contiguous_index_select(inp, positions[0], tensors[0], out)
        ):
            return out
        products = tuple(math.prod(shape[axis + 1 :]) for axis in range(len(shape)))
        words = max(inp.element_size() // 4, 1)
        # Normalized coordinates are nonnegative and within their input axes.
        # Use the SDK's native index width only with a complete address proof,
        # including strided views and the word representation of Long data.
        input_wide = not (
            _offsets_fit_i32(inp.shape, inp.stride(), words)
            and out.numel() <= 2**31 - 1
            and out.numel() * words - 1 <= 2**31 - 1
        )
        index_wide = tuple(
            not _offsets_fit_i32(tensor.shape, tensor.stride()) for tensor in tensors
        )
        for view, (window_index, start, end) in _gather_windows(
            inp, positions, words, input_wide, out.numel()
        ):
            _gather_kernel(len(tensors))[(triton.cdiv(out.numel(), 512),)](
                _word_buffer(view, words),
                *tensors,
                _word_buffer(out, words),
                out.numel(),
                start,
                end,
                shape=shape,
                products=products,
                input_strides=tuple(inp.stride()),
                basic_axes=basic_axes,
                basic_output_axes=basic_output_axes,
                index_axes=positions,
                index_strides=tuple(tuple(tensor.stride()) for tensor in tensors),
                insertion=insertion,
                index_rank=len(index_shape),
                INPUT_WIDE=input_wide and window_index == -1,
                INDEX_WIDE=index_wide,
                WINDOW_INDEX=window_index,
                WORDS=words,
                BLOCK=512,
                num_warps=1,
            )
    return out
