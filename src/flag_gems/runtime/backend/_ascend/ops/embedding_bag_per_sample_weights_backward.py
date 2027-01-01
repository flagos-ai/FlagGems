# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import functools
import logging
import warnings

import torch
import triton
import triton.language as tl
from triton.runtime import driver

from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend.utils import CORE_NUM
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_DENSE_LAUNCHERS = {}
_DENSE_POINTERS = ("grad", "weight", "indices", "offset2bag", "output")


@functools.lru_cache(maxsize=None)
def _num_vectorcore(device_index: int) -> int:
    try:
        props = driver.active.utils.get_device_properties(device_index)
        num_cores = int(props.get("num_vectorcore", 0) or 0)
        if num_cores > 0:
            return num_cores
    except Exception:
        pass
    return int(CORE_NUM)


@libentry(cache_binding=True)
@triton.jit(
    do_not_specialize=(
        "dim",
        "num_offsets",
        "num_samples",
        "grad_row_stride",
        "grad_col_stride",
        "weight_row_stride",
        "weight_col_stride",
        "index_stride",
        "mapping_stride",
        "padding_idx",
        "index_sign",
        "mapping_sign",
        "product_sign",
    ),
    do_not_specialize_on_alignment=("grad", "weight", "indices", "mapping", "output"),
)
def _sample_weight_grad_row(
    grad,
    weight,
    indices,
    mapping,
    output,
    dim,
    num_offsets,
    num_samples,
    grad_row_stride,
    grad_col_stride,
    weight_row_stride,
    weight_col_stride,
    index_stride,
    mapping_stride,
    padding_idx,
    index_sign,
    mapping_sign,
    product_sign,
    COMPUTE_TYPE: tl.constexpr,
    ADDRESS_TYPE: tl.constexpr,
    HAS_MAPPING: tl.constexpr,
    HAS_PADDING: tl.constexpr,
    CHUNKED: tl.constexpr,
    GRID_STRIDE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    first = tl.program_id(0).to(ADDRESS_TYPE)
    step = tl.num_programs(0).to(ADDRESS_TYPE)
    waves = (num_samples - 1 - first) // step + 1 if GRID_STRIDE else 1
    for wave in range(waves):
        sample = first + wave * step
        # Apply lazy negative views before using logical values as addresses.
        index = tl.load(indices + sample * index_stride) * index_sign
        if HAS_MAPPING:
            bag = (tl.load(mapping + sample * mapping_stride) * mapping_sign).to(
                ADDRESS_TYPE
            )
        else:
            # Find the last offset at or before this sample, including after empty bags.
            low = tl.full((), 0, ADDRESS_TYPE)
            high = num_offsets.to(ADDRESS_TYPE)
            while low < high:
                middle = low + (high - low) // 2
                start = tl.load(mapping + middle.to(ADDRESS_TYPE) * mapping_stride)
                before_sample = start * mapping_sign <= sample
                low = tl.where(before_sample, middle + 1, low)
                high = tl.where(before_sample, high, middle)
            bag = (low - 1).to(ADDRESS_TYPE)

        grad_row = grad + bag * grad_row_stride
        weight_row = weight + index.to(ADDRESS_TYPE) * weight_row_stride
        lane = tl.arange(0, BLOCK_D)
        active = index != padding_idx if HAS_PADDING else True
        if CHUNKED:
            product = tl.full((BLOCK_D,), 0, COMPUTE_TYPE)
            for begin in range(0, dim.to(ADDRESS_TYPE), BLOCK_D):
                col = begin + lane
                valid = active & (col < dim)
                g = tl.load(
                    grad_row + col.to(ADDRESS_TYPE) * grad_col_stride, valid, other=0
                )
                w = tl.load(
                    weight_row + col.to(ADDRESS_TYPE) * weight_col_stride,
                    valid,
                    other=0,
                )
                product += g.to(COMPUTE_TYPE) * w.to(COMPUTE_TYPE)
        else:
            valid = active & (lane < dim)
            g = tl.load(
                grad_row + lane.to(ADDRESS_TYPE) * grad_col_stride, valid, other=0
            )
            w = tl.load(
                weight_row + lane.to(ADDRESS_TYPE) * weight_col_stride, valid, other=0
            )
            product = g.to(COMPUTE_TYPE) * w.to(COMPUTE_TYPE)
        result = tl.sum(product, axis=0) * product_sign
        if HAS_PADDING:
            result = tl.where(active, result, 0.0)
        tl.store(output + sample, result)


@triton.jit(
    do_not_specialize=("num_samples", "dim", "padding_idx"),
    do_not_specialize_on_alignment=_DENSE_POINTERS,
)
def _sample_weight_grad_dense_row(
    grad,
    weight,
    indices,
    offset2bag,
    output,
    num_samples,
    dim,
    padding_idx,
    HAS_PADDING: tl.constexpr,
    CHUNKED: tl.constexpr,
    GRID_STRIDE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    first = tl.program_id(0)
    step = tl.num_programs(0)
    waves = (num_samples - 1 - first) // step + 1 if GRID_STRIDE else 1
    lane = tl.arange(0, BLOCK_D)
    for wave in range(waves):
        sample = first + wave * step
        index = tl.load(indices + sample).to(tl.int32)
        bag = tl.load(offset2bag + sample).to(tl.int32)
        active = True
        if HAS_PADDING:
            active = index != padding_idx
        grad_row = grad + bag * dim
        weight_row = weight + index * dim
        if CHUNKED:
            product = tl.full((BLOCK_D,), 0.0, tl.float32)
            for begin in range(0, dim, BLOCK_D):
                col = begin + lane
                valid = active & (col < dim)
                g = tl.load(grad_row + col, valid, other=0)
                w = tl.load(weight_row + col, valid, other=0)
                product += g.to(tl.float32) * w.to(tl.float32)
        else:
            valid = active & (lane < dim)
            g = tl.load(grad_row + lane, valid, other=0)
            w = tl.load(weight_row + lane, valid, other=0)
            product = g.to(tl.float32) * w.to(tl.float32)
        tl.store(output + sample, tl.sum(product, axis=0))


@triton.jit(
    do_not_specialize=("num_samples", "dim", "padding_idx"),
    do_not_specialize_on_alignment=_DENSE_POINTERS,
)
def _sample_weight_grad_tile(
    grad,
    weight,
    indices,
    offset2bag,
    output,
    num_samples,
    dim,
    padding_idx,
    HAS_PADDING: tl.constexpr,
    ALIGNED_ROWS: tl.constexpr,
    GRID_STRIDE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    first = tl.program_id(0)
    step = tl.num_programs(0)
    num_tiles = tl.cdiv(num_samples, BLOCK_S)
    waves = (num_tiles - 1 - first) // step + 1 if GRID_STRIDE else 1
    if ALIGNED_ROWS:
        dim = tl.multiple_of(dim, 16)
    row_offsets = tl.arange(0, BLOCK_S)
    col = tl.arange(0, BLOCK_D)
    for wave in range(waves):
        sample = (first + wave * step) * BLOCK_S + row_offsets
        valid = sample < num_samples
        index = tl.load(indices + sample, valid, other=0).to(tl.int32)
        bag = tl.load(offset2bag + sample, valid, other=0).to(tl.int32)
        if HAS_PADDING:
            active = valid & (index != padding_idx)
        else:
            active = valid
        mask = active[:, None] & (col[None, :] < dim)
        g = tl.load(grad + bag[:, None] * dim + col[None, :], mask, other=0)
        w = tl.load(weight + index[:, None] * dim + col[None, :], mask, other=0)
        result = tl.sum(g.to(tl.float32) * w.to(tl.float32), axis=1)
        tl.store(output + sample, result, valid)


def _launch_dense(kernel, grid, args, device_index, specialization):
    # Only tensor dtypes, device and constexprs specialize these kernels.
    # The integer arguments here are all signed 32-bit, and alignment is left
    # out of compilation so that a differently aligned view can reuse a binary.
    key = (kernel, device_index, specialization)
    compiled = _DENSE_LAUNCHERS.get(key)
    if compiled is None:
        compiled = kernel[(grid,)](*args)
        if len(_DENSE_LAUNCHERS) >= 256:
            _DENSE_LAUNCHERS.clear()
        _DENSE_LAUNCHERS[key] = compiled
        return

    # Use the runtime launcher for profiler hooks and the current stream.
    stream = driver.active.get_current_stream(device_index)
    compiled[(grid, 1, 1)](*args, stream=stream)


def _fits_int32_offsets(tensor):
    span = sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    )
    return span < (1 << 31) and max(tensor.stride()) < (1 << 31)


def embedding_bag_per_sample_weights_backward(
    grad: torch.Tensor,
    weight: torch.Tensor,
    indices: torch.Tensor,
    offsets: torch.Tensor,
    offset2bag: torch.Tensor,
    mode: int,
    padding_idx: int = -1,
) -> torch.Tensor:
    logger.debug("GEMS_ASCEND EMBEDDING_BAG_PER_SAMPLE_WEIGHTS_BACKWARD")
    if mode != 0:
        raise RuntimeError(
            "embedding_bag_backward: per_sample_weights only supported for mode='sum'"
        )
    if grad.ndim != 2 or weight.ndim != 2 or grad.shape[1] != weight.shape[1]:
        raise RuntimeError("grad and weight must be matrices with the same width")
    grad_dtype = grad.dtype
    if grad_dtype != weight.dtype or not grad.is_floating_point():
        raise RuntimeError("grad and weight must have the same floating-point dtype")
    if indices.ndim != 1 or offset2bag.ndim != 1:
        raise RuntimeError("indices and offset2bag must be vectors")
    index_dtype = indices.dtype
    bag_dtype = offset2bag.dtype
    if index_dtype not in (torch.int32, torch.int64) or bag_dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise RuntimeError("indices and offset2bag must have integer index dtype")

    num_samples = indices.numel()
    dim = grad.shape[1]
    device = grad.device
    if (
        weight.device != device
        or indices.device != device
        or offset2bag.device != device
    ):
        raise RuntimeError(
            "grad, weight, indices and offset2bag must be on the same device"
        )
    if num_samples == 0:
        return torch.empty(0, dtype=grad_dtype, device=device)
    if dim == 0:
        return torch.zeros(num_samples, dtype=grad_dtype, device=device)
    has_mapping = offset2bag.numel() != 0
    if has_mapping:
        if offset2bag.numel() != num_samples:
            raise RuntimeError("offset2bag must have one entry per sample")
    elif (
        offsets.ndim != 1
        or offsets.numel() == 0
        or offsets.device != device
        or offsets.dtype
        not in (
            torch.int32,
            torch.int64,
        )
    ):
        raise RuntimeError(
            "missing offset2bag requires a nonempty integer offsets vector on the same device"
        )

    output = torch.empty(num_samples, dtype=grad_dtype, device=device)
    has_padding = 0 <= padding_idx < weight.shape[0]
    padding_idx = padding_idx if has_padding else -1
    block_d = triton.next_power_of_2(min(dim, 1024))
    mapping = offset2bag if has_mapping else offsets
    negate_product = grad.is_neg() != weight.is_neg()
    device_index = (
        torch_device_fn.current_device() if device.index is None else device.index
    )
    max_grid = _num_vectorcore(device_index)
    # Group enough rows to amortize program scheduling while keeping the
    # gathered tile small enough for the vector core's local buffers.
    if dim <= 32 and num_samples >= 24:
        block_s = 4
    elif num_samples >= 128 and dim <= block_d:
        parallel_rows = 16 if num_samples >= 512 else 8 if num_samples >= 256 else 4
        block_s = min(parallel_rows, 4096 // block_d)
    else:
        block_s = 1
    dense = (
        not negate_product
        and not indices.is_neg()
        and not mapping.is_neg()
        and has_mapping
        and grad_dtype != torch.float64
        and max(
            grad.numel() + block_d,
            weight.numel() + block_d,
            num_samples + block_s,
            dim + block_d,
        )
        < (1 << 31)
        and grad.is_contiguous()
        and weight.is_contiguous()
        and indices.is_contiguous()
        and offset2bag.is_contiguous()
    )
    if dense:
        total_blocks = triton.cdiv(num_samples, block_s)
        grid = min(total_blocks, max_grid)
        grid_stride = total_blocks > max_grid
        dtypes = (grad_dtype, index_dtype, bag_dtype)
        chunked = dim > block_d
        if block_s > 1:
            kernel = _sample_weight_grad_tile
            aligned_rows = dim % 16 == 0
            args = (
                grad,
                weight,
                indices,
                offset2bag,
                output,
                num_samples,
                dim,
                padding_idx,
                has_padding,
                aligned_rows,
                grid_stride,
                block_s,
                block_d,
            )
        else:
            aligned_rows = False
            kernel = _sample_weight_grad_dense_row
            args = (
                grad,
                weight,
                indices,
                offset2bag,
                output,
                num_samples,
                dim,
                padding_idx,
                has_padding,
                chunked,
                grid_stride,
                block_d,
            )
        key = (
            dtypes,
            block_s,
            block_d,
            has_padding,
            aligned_rows,
            chunked,
            grid_stride,
        )
        if torch_device_fn.current_device() == device_index:
            _launch_dense(kernel, grid, args, device_index, key)
        else:
            with torch_device_fn.device(device):
                _launch_dense(kernel, grid, args, device_index, key)
        return output

    with torch_device_fn.device(device):
        address_type = (
            tl.int32
            if max(num_samples, mapping.numel(), dim + block_d) < (1 << 31)
            and all(_fits_int32_offsets(t) for t in (grad, weight, indices, mapping))
            else tl.int64
        )
        compute_type = tl.float64 if grad_dtype == torch.float64 else tl.float32
        _sample_weight_grad_row[(min(num_samples, max_grid),)](
            grad,
            weight,
            indices,
            mapping,
            output,
            dim,
            0 if has_mapping else offsets.numel(),
            num_samples,
            grad.stride(0),
            grad.stride(1),
            weight.stride(0),
            weight.stride(1),
            indices.stride(0),
            mapping.stride(0),
            padding_idx,
            -1 if indices.is_neg() else 1,
            -1 if mapping.is_neg() else 1,
            -1 if negate_product else 1,
            COMPUTE_TYPE=compute_type,
            ADDRESS_TYPE=address_type,
            HAS_MAPPING=has_mapping,
            HAS_PADDING=has_padding,
            CHUNKED=dim > block_d,
            GRID_STRIDE=num_samples > max_grid,
            BLOCK_D=block_d,
        )
    return output


def _embedding_bag_per_sample_weights_backward(
    grad: torch.Tensor,
    weight: torch.Tensor,
    indices: torch.Tensor,
    offsets: torch.Tensor,
    offset2bag: torch.Tensor,
    mode: int,
    padding_idx: int = -1,
):
    warnings.warn(
        "_embedding_bag_per_sample_weights_backward is deprecated and will be removed in a future release; "
        "use embedding_bag_per_sample_weights_backward instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return embedding_bag_per_sample_weights_backward(
        grad, weight, indices, offsets, offset2bag, mode, padding_idx
    )
