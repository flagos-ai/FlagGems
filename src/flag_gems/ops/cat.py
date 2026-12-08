import logging
import math
from typing import List, Tuple, Union

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.kernel_launch import CUDA_FAST_PATHS, launch
from flag_gems.utils.output_allocation import empty_output

logger = logging.getLogger(__name__)


@triton.jit
def cat_copy_func_kernel_4(
    out_ptr,
    in_ptr_a,
    in_ptr_b,
    in_ptr_c,
    in_ptr_d,
    dim_size_in_a,
    dim_size_in_b,
    dim_size_in_c,
    dim_size_in_d,
    dim_size_out,
    dim_prod_post,
    dim_offset_a,
    dim_offset_b,
    dim_offset_c,
    dim_offset_d,
    total_elements_a,
    total_elements_b,
    total_elements_c,
    total_elements_d,
    BLOCK_X: tl.constexpr,
):
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)

    if pid_y == 0:
        in_ptr = in_ptr_a
        dim_size_in = dim_size_in_a
        dim_offset = dim_offset_a
        total_elements = total_elements_a
    elif pid_y == 1:
        in_ptr = in_ptr_b
        dim_size_in = dim_size_in_b
        dim_offset = dim_offset_b
        total_elements = total_elements_b
    elif pid_y == 2:
        in_ptr = in_ptr_c
        dim_size_in = dim_size_in_c
        dim_offset = dim_offset_c
        total_elements = total_elements_c
    else:
        in_ptr = in_ptr_d
        dim_size_in = dim_size_in_d
        dim_offset = dim_offset_d
        total_elements = total_elements_d

    block_start = pid_x * BLOCK_X
    offsets = tl.arange(0, BLOCK_X)
    mask = block_start + offsets < total_elements

    idx = block_start + offsets

    pre_idx = idx // (dim_size_in * dim_prod_post)
    dim_idx = (idx // dim_prod_post) % dim_size_in
    post_idx = idx % dim_prod_post

    out_idx = (
        pre_idx * dim_size_out * dim_prod_post
        + (dim_idx + dim_offset) * dim_prod_post
        + post_idx
    )

    data = tl.load(in_ptr + idx, mask=mask)
    tl.store(out_ptr + out_idx, data, mask=mask)


def _cat_fallback(
    A: Union[Tuple[torch.Tensor, ...], List[torch.Tensor]], dim: int = 0
) -> torch.Tensor:
    logger.debug("GEMS CAT")
    if len(A) == 0:
        raise RuntimeError("torch.cat(): expected a non-empty list of Tensors")
    if len(A) == 1:
        return A[0]

    # remove torch.Size([0]) tensors
    device = A[0].device
    dtype = A[0].dtype
    A = list(A)
    for i in range(len(A) - 1, -1, -1):
        if A[i].shape == torch.Size([0]):
            A.pop(i)
    if len(A) == 0:
        return torch.tensor([], device=device, dtype=dtype)
    elif len(A) == 1:
        return A[0]

    assert dim >= -A[0].ndim and dim < A[0].ndim, f"Invalid dim: {dim}"
    dim %= A[0].ndim

    # Same rank check
    inp_shapes = [list(_.shape) for _ in A]
    inp0_shape = inp_shapes[0]
    for s in inp_shapes[1:]:
        if len(s) != len(inp0_shape):
            raise RuntimeError(
                f"Tensors must have same number of dimensions: got {len(inp0_shape)} and {len(s)}"
            )
    for tensor_idx, inp_shape in enumerate(inp_shapes):
        for idx, (common_length, length) in enumerate(zip(inp0_shape, inp_shape)):
            if idx != dim and length != common_length:
                raise RuntimeError(
                    f"Sizes of tensors must match except in dimension {dim}. "
                    f"Expected size {common_length} but got size {length} for tensor number "
                    f"{tensor_idx} in the list"
                )

    # Type promotion: find the common dtype for all tensors
    device = A[0].device
    dtypes = [t.dtype for t in A]
    dtype = dtypes[0]
    for dt in dtypes[1:]:
        dtype = torch.promote_types(dtype, dt)
    # Convert all tensors to the common dtype if needed
    A = [t.to(dtype) if t.dtype != dtype else t for t in A]

    shapes = [t.shape for t in A]
    cat_dim_sizes = [s[dim] for s in shapes]
    out_shape = list(shapes[0])
    out_shape[dim] = sum(cat_dim_sizes)
    out = torch.empty(out_shape, dtype=dtype, device=device)

    BLOCK = 1024
    dim_offset = 0

    i = 0
    while i < len(A):
        tensors_in_batch = A[i : i + 4]
        num_tensors_in_batch = len(tensors_in_batch)

        args = []
        total_elements_list = []
        current_dim_offset = dim_offset

        for j in range(4):
            if j < num_tensors_in_batch:
                tensor = tensors_in_batch[j].contiguous()
                shape = tensor.shape
                total_elements = tensor.numel()
                dim_size_in = shape[dim]

                args.extend([tensor, dim_size_in, current_dim_offset, total_elements])
                total_elements_list.append(total_elements)
                current_dim_offset += dim_size_in
            else:
                # Add placeholders for unused tensor slots
                args.extend([tensors_in_batch[0], 0, 0, 0])
                total_elements_list.append(0)

        dim_size_out = out_shape[dim]
        dim_prod_post = 1
        for d in range(dim + 1, A[0].ndim):
            dim_prod_post *= A[0].shape[d]

        grid_y = num_tensors_in_batch
        max_elements_in_batch = max(total_elements_list) if total_elements_list else 0
        grid = (triton.cdiv(max_elements_in_batch, BLOCK), grid_y)

        (
            tensor_a,
            dim_size_in_a,
            dim_offset_a,
            total_elements_a,
            tensor_b,
            dim_size_in_b,
            dim_offset_b,
            total_elements_b,
            tensor_c,
            dim_size_in_c,
            dim_offset_c,
            total_elements_c,
            tensor_d,
            dim_size_in_d,
            dim_offset_d,
            total_elements_d,
        ) = args

        cat_copy_func_kernel_4[grid](
            out,
            tensor_a,
            tensor_b,
            tensor_c,
            tensor_d,
            dim_size_in_a,
            dim_size_in_b,
            dim_size_in_c,
            dim_size_in_d,
            dim_size_out,
            dim_prod_post,
            dim_offset_a,
            dim_offset_b,
            dim_offset_c,
            dim_offset_d,
            total_elements_a,
            total_elements_b,
            total_elements_c,
            total_elements_d,
            BLOCK_X=BLOCK,
        )

        dim_offset = current_dim_offset
        i += num_tensors_in_batch

    return out


@triton.jit
def _cat_strided(
    out,
    inputs,
    shapes: tl.constexpr,
    strides: tl.constexpr,
    sizes: tl.constexpr,
    dim: tl.constexpr,
    offsets: tl.constexpr,
    output_dim: tl.constexpr,
    post: tl.constexpr,
    INDEX64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    block = tl.program_id(0)
    slot = tl.program_id(1)
    if INDEX64:
        index = block.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    else:
        index = block * BLOCK + tl.arange(0, BLOCK)
    for i in tl.static_range(len(sizes)):
        if slot == i:
            if sizes[i] > 0:
                mask = index < sizes[i]
                physical = tl.full((BLOCK,), 0, tl.int64 if INDEX64 else tl.int32)
                divisor = 1
                for d in tl.static_range(len(shapes[i]) - 1, -1, -1):
                    physical += ((index // divisor) % shapes[i][d]) * strides[i][d]
                    divisor *= shapes[i][d]
                axis_size = shapes[i][dim]
                prefix = index // (axis_size * post)
                axis = (index // post) % axis_size
                suffix = index % post
                destination = (
                    prefix * output_dim * post + (axis + offsets[i]) * post + suffix
                )
                value = tl.load(inputs[i] + physical, mask=mask)
                tl.store(out + destination, value, mask=mask)


@triton.jit
def _cat_rows(
    out,
    inputs,
    widths: tl.constexpr,
    pitches: tl.constexpr,
    offsets: tl.constexpr,
    OUT_WIDTH: tl.constexpr,
    N,
    BLOCK: tl.constexpr,
    INDEX64: tl.constexpr,
):
    pid = tl.program_id(0)
    if INDEX64:
        ix = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    else:
        ix = pid * BLOCK + tl.arange(0, BLOCK)
    row = ix // OUT_WIDTH
    col = ix % OUT_WIDTH
    value = tl.full((BLOCK,), 0, out.dtype.element_ty)
    for i in tl.static_range(len(widths)):
        if widths[i] > 0:
            mask = (ix < N) & (col >= offsets[i]) & (col < offsets[i] + widths[i])
            part = tl.load(
                inputs[i] + row * pitches[i] + col - offsets[i], mask=mask, other=0
            )
            value = tl.where(mask, part, value)
    tl.store(out + ix, value, mask=ix < N)


def _row_pitch(tensor, dim, post):
    expected = 1
    for axis in range(tensor.ndim - 1, dim - 1, -1):
        if tensor.shape[axis] > 1 and tensor.stride(axis) != expected:
            return None
        expected *= tensor.shape[axis]
    pitch = None
    expected_outer = 1
    for axis in range(dim - 1, -1, -1):
        if tensor.shape[axis] > 1:
            if pitch is None:
                pitch = tensor.stride(axis)
                expected_outer = pitch
            if tensor.stride(axis) != expected_outer:
                return None
            expected_outer *= tensor.shape[axis]
    return pitch if pitch is not None else tensor.shape[dim] * post


def cat(tensors, dim=0):
    if not CUDA_FAST_PATHS:
        return _cat_fallback(tensors, dim=dim)
    tensors = list(tensors)
    if not tensors:
        raise RuntimeError("torch.cat(): expected a non-empty list of Tensors")
    if any(t.ndim == 0 for t in tensors):
        raise RuntimeError("zero-dimensional tensor cannot be concatenated")
    device = tensors[0].device
    if any(t.device != device for t in tensors):
        raise RuntimeError("Expected all tensors to be on the same device")
    dtype = tensors[0].dtype
    for t in tensors[1:]:
        dtype = torch.promote_types(dtype, t.dtype)
    if dtype.is_complex:
        return _cat_fallback(tensors, dim=dim)
    active = [t for t in tensors if t.shape != torch.Size([0])]
    if not active:
        return torch.empty((0,), dtype=dtype, device=device)
    rank = active[0].ndim
    if not -rank <= dim < rank:
        raise IndexError("Dimension out of range")
    dim %= rank
    shape = list(active[0].shape)
    for t in active:
        if t.ndim != rank:
            raise RuntimeError("Tensors must have same number of dimensions")
        if any(t.shape[d] != shape[d] for d in range(rank) if d != dim):
            raise RuntimeError(
                "Sizes of tensors must match except in concatenation dimension"
            )
    # Empty inputs still participate in validation and dtype promotion.
    combined_dim = sum(t.shape[dim] for t in active)
    active = [t for t in active if t.numel()]
    if not active:
        shape[dim] = combined_dim
        return torch.empty(shape, dtype=dtype, device=device)
    if len(active) == 1:
        # Concatenation must produce independent, contiguous storage.
        if active[0].dtype != dtype:
            return active[0].to(dtype=dtype, memory_format=torch.contiguous_format)
        return active[0].clone(memory_format=torch.contiguous_format)
    active = [t.to(dtype) if t.dtype != dtype else t for t in active]
    post = math.prod(shape[dim + 1 :])
    widths = tuple(t.shape[dim] * post for t in active)
    pitches = tuple(_row_pitch(t, dim, post) for t in active)
    if all(pitch is not None for pitch in pitches):
        output_dim = sum(t.shape[dim] for t in active)
        shape[dim] = output_dim
        output = empty_output(shape, dtype=dtype, device=device)
        n = output.numel()
        if n:
            row_width = sum(widths)
            rows = n // row_width
            offsets = []
            offset = 0
            for width in widths:
                offsets.append(offset)
                offset += width
            index64 = n >= 2**31 or any(
                (rows - 1) * pitch + width >= 2**31
                for pitch, width in zip(pitches, widths)
                if width
            )
            block = 256 if n <= 32768 else 2048
            warps = 4 if block == 256 else 8
            with torch_device_fn.device(device):
                launch(
                    _cat_rows,
                    (triton.cdiv(n, block),),
                    output,
                    tuple(active),
                    widths,
                    pitches,
                    tuple(offsets),
                    row_width,
                    n,
                    block,
                    index64,
                    num_warps=warps,
                )
        return output
    shapes = tuple(tuple(t.shape) for t in active)
    strides = tuple(tuple(t.stride()) for t in active)
    sizes = tuple(t.numel() for t in active)
    offsets = []
    position = 0
    for t in active:
        offsets.append(position)
        position += t.shape[dim]
    shape[dim] = position
    output = empty_output(shape, dtype=dtype, device=device)
    largest = max(sizes)
    if largest == 0:
        return output
    post = math.prod(shape[dim + 1 :])
    index64 = output.numel() >= 2**31 or any(
        sum((s - 1) * st for s, st in zip(t.shape, t.stride())) >= 2**31
        for t in active
        if t.numel()
    )
    with torch_device_fn.device(device):
        launch(
            _cat_strided,
            (triton.cdiv(largest, 1024), len(active)),
            output,
            tuple(active),
            shapes,
            strides,
            sizes,
            dim,
            tuple(offsets),
            position,
            post,
            index64,
            1024,
            num_warps=4,
        )
    return output
