"""EVAS consecutive unique: original scan math with Int32 temporary metadata."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.unique_consecutive import (
    global_cumsum_consecutive_impl,
    local_ne_consecutive_kernel,
    output_counts_kernel,
    simple_unique_consecutive_flat_kernel,
)
from flag_gems.ops.unique_consecutive import unique_consecutive as _original
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.tensor_wrapper import StridedBuffer

from .t_copy import copy_1d_strided_kernel as _copy_words

logger = logging.getLogger(__name__)


def _finish(data, count, inverse, counts):
    # Complete outputs and die-0 Single prefixes already have usable storage.
    # A sharded prefix can lose its Python base at public dispatch; give it
    # an owner in the public shape, retaining the whole temporary as the
    # source of its raw pointer alias.
    if count == data.numel():
        out = data
    elif (
        data.device.type == "lpu"
        and int(data.split_dim()) == -1
        and int(data.die_affinity()) == 0
    ):
        out = data[:count]
    else:
        size = count * max(data.element_size() // 4, 1)
        if size > 2147483647:
            raise OverflowError(
                "EVAS unique_consecutive value word offsets exceed int32"
            )
        out = torch.empty((count,), dtype=data.dtype, device=data.device)
        word = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int32}[
            data.element_size()
        ]
        source = StridedBuffer(data, shape=(size,), strides=(1,), dtype=word)
        target = StridedBuffer(out, shape=(size,), strides=(1,), dtype=word)
        _copy_words[(triton.cdiv(size, 256),)](
            source, target, 1, 1, size, BLOCK_SIZE=256, num_warps=1, num_stages=1
        )
    # The native cast is exact for these nonnegative Int32 indices/counts,
    # including under the full original use_gems context.
    inverse = inverse.to(torch.int64) if inverse is not None else None
    counts = counts.to(torch.int64) if counts is not None else None
    return out, inverse, counts


@libentry()
@triton.jit
def global_cumsum_consecutive_kernel(
    ne_result_ptr: tl.tensor,
    tile_sum_ptr: tl.tensor,  # in
    data_ptr: tl.tensor,  # in
    data_out_ptr: tl.tensor,
    inverse_indices_ptr: tl.tensor,
    idx_ptr: tl.tensor,  # out
    ctas_num: int,
    global_ctas_num: int,
    next_power_global_ctas_num: tl.constexpr,
    num_tasks: int,
    tiles_per_cta: int,
    tile_size: tl.constexpr,
    one_tile_per_cta: tl.constexpr,
    return_inverse: tl.constexpr,
    return_counts: tl.constexpr,
):
    pid = ext.program_id(0)
    ctas_num = ext.num_programs(0)
    if one_tile_per_cta:
        global_cumsum_consecutive_impl(
            pid,
            0,
            ne_result_ptr,
            tile_sum_ptr,
            data_ptr,
            data_out_ptr,
            inverse_indices_ptr,
            idx_ptr,
            ctas_num,
            global_ctas_num,
            next_power_global_ctas_num,
            num_tasks,
            tile_size,
            return_inverse,
            return_counts,
        )
    else:
        total = tl.zeros([1], dtype=tl.int32)
        for j in range(0, tiles_per_cta):
            global_pid = pid + j * ctas_num
            total = global_cumsum_consecutive_impl(
                global_pid,
                total,
                ne_result_ptr,
                tile_sum_ptr,
                data_ptr,
                data_out_ptr,
                inverse_indices_ptr,
                idx_ptr,
                ctas_num,
                global_ctas_num,
                next_power_global_ctas_num,
                num_tasks,
                tile_size,
                return_inverse,
                return_counts,
            )


def simple_unique_consecutive_flat(
    data: torch.Tensor,
    return_inverse: bool,
    return_counts: bool,
):
    """Handle small inputs with a single kernel launch."""
    num_tasks = data.numel()
    grid = (1, 1, 1)

    # allocate tensors
    data_out = torch.empty_like(data)
    inverse_indices = (
        torch.empty(num_tasks, dtype=torch.int32, device=data.device)
        if return_inverse
        else None
    )
    idx = (
        torch.empty(num_tasks, dtype=torch.int32, device=data.device)
        if return_counts
        else None
    )
    unique_size = torch.empty([1], dtype=torch.int32, device=data.device)

    # launch kernel
    with torch_device_fn.device(data.device.index):
        simple_unique_consecutive_flat_kernel[grid](
            data,
            data_out,
            inverse_indices,
            idx,
            unique_size,
            return_inverse,
            return_counts,
            num_tasks,
            tile_size=triton.next_power_of_2(num_tasks),
            num_warps=1,
            num_stages=1,
        )

    out_size = unique_size.item()
    if not 0 < out_size <= num_tasks:
        raise RuntimeError("EVAS unique_consecutive produced an invalid run count")
    counts = None
    if return_counts:
        idx = StridedBuffer(idx, shape=(out_size,), strides=(1,))
        counts = torch.empty((out_size,), dtype=torch.int32, device=data.device)
        with torch_device_fn.device(data.device.index):
            output_counts_kernel[grid](
                idx,
                num_tasks,
                counts,
                num_tasks=out_size,
                tiles_per_cta=1,
                tile_size=triton.next_power_of_2(out_size),
                num_warps=1,
                num_stages=1,
            )

    return _finish(data_out, out_size, inverse_indices, counts)


def large_unique_consecutive_flat(
    data: torch.Tensor,
    return_inverse: bool,
    return_counts: bool,
):
    """Handle larger inputs with multi-kernel approach."""
    num_tasks = data.numel()
    next_power_num_tasks = triton.next_power_of_2(num_tasks)
    tile_size = min(8192, next_power_num_tasks)
    global_ctas_num = triton.cdiv(num_tasks, tile_size)

    if global_ctas_num <= 8192:
        min_tile_size = 512 if global_ctas_num > 32 else 256
        tile_size = max(
            min_tile_size,
            min(triton.next_power_of_2(global_ctas_num), next_power_num_tasks),
        )
        global_ctas_num = triton.cdiv(num_tasks, tile_size)

    next_power_global_ctas_num = triton.next_power_of_2(global_ctas_num)
    ctas_num = global_ctas_num if global_ctas_num < 32768 else 8192
    tiles_per_cta = triton.cdiv(num_tasks, tile_size * ctas_num)
    num_warps = 1
    grid = (ctas_num, 1, 1)

    # allocate tensors
    ne_result = torch.empty(num_tasks, dtype=torch.bool, device=data.device)
    tile_sum = torch.empty(global_ctas_num, dtype=torch.int32, device=data.device)
    data_out = torch.empty_like(data)
    inverse_indices = (
        torch.empty(num_tasks, dtype=torch.int32, device=data.device)
        if return_inverse
        else None
    )
    idx = (
        torch.empty(num_tasks, dtype=torch.int32, device=data.device)
        if return_counts
        else None
    )

    # launch kernels
    with torch_device_fn.device(data.device.index):
        local_ne_consecutive_kernel[grid](
            data,
            ne_result,
            tile_sum,
            global_ctas_num,
            num_tasks,
            tiles_per_cta=tiles_per_cta,
            tile_size=tile_size,
            num_warps=num_warps,
        )
        global_cumsum_consecutive_kernel[grid](
            ne_result,
            tile_sum,
            data,
            data_out,
            inverse_indices,
            idx,
            ctas_num,
            global_ctas_num,
            next_power_global_ctas_num,
            num_tasks,
            tiles_per_cta=tiles_per_cta,
            tile_size=tile_size,
            one_tile_per_cta=tiles_per_cta == 1,
            return_inverse=return_inverse,
            return_counts=return_counts,
            num_warps=num_warps,
        )
        out_size = tile_sum[-1].item()
        if not 0 < out_size <= num_tasks:
            raise RuntimeError("EVAS unique_consecutive produced an invalid run count")

        counts = None
        if return_counts:
            idx = StridedBuffer(idx, shape=(out_size,), strides=(1,))
            counts = torch.empty((out_size,), dtype=torch.int32, device=data.device)
            output_counts_kernel[grid](
                idx,
                num_tasks,
                counts,
                out_size,
                tiles_per_cta,
                tile_size,
                num_warps=num_warps,
            )

    return _finish(data_out, out_size, inverse_indices, counts)


def unique_consecutive(
    input: torch.Tensor,
    return_inverse: bool = False,
    return_counts: bool = False,
    dim: int = None,
):
    """
    Eliminates all but the first element from every consecutive group of equivalent elements.

    Args:
        input: the input tensor
        return_inverse: Whether to return inverse indices
        return_counts: Whether to return counts for each unique element
        dim: the dimension to apply unique. If None, the unique of the flattened input is returned.

    Returns:
        (Tensor, Tensor (optional), Tensor (optional)): output, inverse_indices, counts
    """
    logger.debug("GEMS_EVAS UNIQUE_CONSECUTIVE")

    if dim is not None:
        # For dim-wise unique_consecutive, fall back to PyTorch for now
        # This could be implemented with a more complex kernel
        return _original(
            input,
            return_inverse=return_inverse,
            return_counts=return_counts,
            dim=dim,
        )

    # Flatten input for the None dim case
    flat_input = input.ravel()
    num_tasks = flat_input.numel()

    if num_tasks > 2147483647:
        return _original(
            input, return_inverse=return_inverse, return_counts=return_counts, dim=dim
        )

    if num_tasks == 0:
        # Handle empty input
        output = torch.empty(0, dtype=input.dtype, device=input.device)
        inverse_indices = (
            torch.empty(input.shape, dtype=torch.int64, device=input.device)
            if return_inverse
            else None
        )
        counts = (
            torch.empty(0, dtype=torch.int64, device=input.device)
            if return_counts
            else None
        )
        return output, inverse_indices, counts

    # Choose algorithm based on input size
    if num_tasks <= 8192:
        output, inverse_indices, counts = simple_unique_consecutive_flat(
            flat_input, return_inverse, return_counts
        )
    else:
        output, inverse_indices, counts = large_unique_consecutive_flat(
            flat_input, return_inverse, return_counts
        )

    # Reshape inverse_indices to match input shape
    if inverse_indices is not None:
        inverse_indices = inverse_indices.view_as(input)

    return output, inverse_indices, counts
