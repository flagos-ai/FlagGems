import logging
import math
from typing import List, Tuple, Union

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend.utils import CORE_NUM
from flag_gems.runtime.backend._ascend.utils.launch_cache import launch
from flag_gems.utils import libentry
from flag_gems.utils.memory_overlap import assert_no_overlap

try:
    from triton.language.extra.cann import extension as _al
except ImportError:
    _al = None


logger = logging.getLogger(__name__)

_ASCEND_MAX_CORE_DIM = 65535


@libentry()
@triton.jit
def _cat_copy_flat_kernel(
    input_ptr,
    output_ptr,
    n_elements,
    OUTPUT_OFFSET: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    lanes = tl.arange(0, BLOCK_SIZE)
    for block in range(
        tl.program_id(0), tl.cdiv(n_elements, BLOCK_SIZE), tl.num_programs(0)
    ):
        offsets = block * BLOCK_SIZE + lanes
        mask = offsets < n_elements

        values = tl.load(
            input_ptr + offsets,
            mask=mask,
        )

        tl.store(
            output_ptr + OUTPUT_OFFSET + offsets,
            values,
            mask=mask,
        )


def _prepare_cat_inputs(A, dim):
    if len(A) == 0:
        raise RuntimeError("torch.cat(): expected a non-empty list of Tensors")

    device = A[0].device

    A = list(A)
    dtype = A[0].dtype
    for tensor in A[1:]:
        dtype = torch.promote_types(dtype, tensor.dtype)

    for i in range(len(A) - 1, -1, -1):
        if A[i].shape == torch.Size([0]):
            A.pop(i)

    if len(A) == 0:
        return A, dim, device, dtype, [0]

    ndim = A[0].ndim

    if not (-ndim <= dim < ndim):
        raise IndexError(
            f"Dimension out of range " f"(expected [-{ndim}, {ndim - 1}], got {dim})"
        )

    dim %= ndim

    shapes = [list(t.shape) for t in A]
    base = shapes[0]

    for tensor_idx, shape in enumerate(shapes):
        if len(shape) != len(base):
            raise RuntimeError("Tensors must have same number of dimensions")

        for axis, (expected, actual) in enumerate(zip(base, shape)):
            if axis == dim:
                continue

            if expected != actual:
                raise RuntimeError(
                    "Sizes of tensors must match except "
                    f"in dimension {dim}: expected {expected}, "
                    f"got {actual} for tensor {tensor_idx}"
                )

    out_shape = list(base)
    out_shape[dim] = sum(s[dim] for s in shapes)

    A = [tensor.to(dtype) if tensor.dtype != dtype else tensor for tensor in A]

    return A, dim, device, dtype, out_shape


@triton.jit
def _cat_rows_kernel(
    a,
    b,
    c,
    out,
    rows,
    W0: tl.constexpr,
    W1: tl.constexpr,
    W2: tl.constexpr,
    TILE: tl.constexpr,
    FULL: tl.constexpr,
):
    # Assemble rows in UB so that short, strided writes become one DMA.
    width: tl.constexpr = W0 + W1 + W2
    if TILE == 1:
        row_id = tl.program_id(0)
        i = tl.arange(0, W0)
        j = tl.arange(0, W1)
        tl.store(out + row_id * width + i, tl.load(a + row_id * W0 + i))
        tl.store(out + row_id * width + W0 + j, tl.load(b + row_id * W1 + j))
        if W2:
            k = tl.arange(0, W2)
            tl.store(out + row_id * width + W0 + W1 + k, tl.load(c + row_id * W2 + k))
        return
    for pid in range(tl.program_id(0), tl.cdiv(rows, TILE), tl.num_programs(0)):
        row = pid * TILE + tl.arange(0, TILE)
        write = row[:, None] * width + tl.arange(0, width)[None, :]
        live = True if FULL else (row[:, None] < rows)
        x = tl.load(a + row[:, None] * W0 + tl.arange(0, W0)[None, :], live, other=0)
        y = tl.load(b + row[:, None] * W1 + tl.arange(0, W1)[None, :], live, other=0)
        merged = tl.full((TILE, width), 0, x.dtype)
        merged = _al.insert_slice(merged, x, (0, 0), (TILE, W0), (1, 1))
        merged = _al.insert_slice(merged, y, (0, W0), (TILE, W1), (1, 1))
        if W2:
            z = tl.load(
                c + row[:, None] * W2 + tl.arange(0, W2)[None, :], live, other=0
            )
            merged = _al.insert_slice(merged, z, (0, W0 + W1), (TILE, W2), (1, 1))
        tl.store(out + write, merged, live)


@triton.jit
def _cat_flat_kernel(a, b, c, out, na, nb, nc, BLOCK: tl.constexpr):
    # Assign programs to inputs rather than masking each load at a seam.
    first = tl.cdiv(na, BLOCK)
    second = first + tl.cdiv(nb, BLOCK)
    total = second + tl.cdiv(nc, BLOCK)
    lane = tl.arange(0, BLOCK)
    for pid in range(tl.program_id(0), total, tl.num_programs(0)):
        if pid < first:
            i = pid * BLOCK + lane
            tl.store(out + i, tl.load(a + i, i < na, other=0), i < na)
        elif pid < second:
            i = (pid - first) * BLOCK + lane
            tl.store(out + na + i, tl.load(b + i, i < nb, other=0), i < nb)
        else:
            i = (pid - second) * BLOCK + lane
            tl.store(out + na + nb + i, tl.load(c + i, i < nc, other=0), i < nc)


def _cat_fill_triton(out, A, dim):
    if len(A) == 0 or out.numel() == 0:
        return

    element_size = out.element_size()
    # Wide tiles amortise the per-block launch cost, but BiShengIR double
    # buffers the loaded tile: keep 2 * BLOCK_SIZE * element_size inside the
    # 192 KB unified buffer (32K fp16 works, 32K fp32 overflows).
    if element_size <= 2:
        flat_block = 32768
    elif element_size <= 4:
        flat_block = 16384
    else:
        flat_block = 8192

    inner_size = math.prod(out.shape[dim + 1 :])

    if inner_size == 0:
        return

    if (
        (len(A) in (2, 3) or (dim == 0 and len(A) > 3))
        and out.numel() < 2**30
        and out.dtype
        in (
            torch.float32,
            torch.float16,
            torch.bfloat16,
            torch.int32,
            torch.int64,
            torch.bool,
        )
        and all(
            t.is_contiguous()
            and t.device == out.device
            and t.dtype == out.dtype
            and t.numel()
            for t in A
        )
    ):
        # A single small row also covers concatenation of flat scalars.
        flat_row = dim == 0 and len(A) <= 3 and out.numel() * element_size <= 2048
        if dim == 0 and (
            not flat_row or not hasattr(_al, "insert_slice") or out.dtype == torch.bool
        ):
            # Batch two or three consecutive inputs per launch, leaving no
            # single-input tail. Flattening is only valid along the first axis.
            block = min(32768 // element_size, 1 << (out.numel() - 1).bit_length())
            # Half-size transfers spread medium int64 copies across the
            # cores more evenly when a short second input ends the batch.
            if (
                out.dtype == torch.int64
                and len(A) == 2
                and A[1].numel() < block * 2
                and out.numel() >= block * CORE_NUM
            ):
                block //= 2
            if out.numel() // block + 3 <= _ASCEND_MAX_CORE_DIM:
                start = offset = 0
                while start < len(A):
                    group = 2 if len(A) - start in (2, 4) else 3
                    a, b = A[start : start + 2]
                    c = A[start + group - 1]
                    sizes = (a.numel(), b.numel(), c.numel() if group == 3 else 0)
                    count = sum((n + block - 1) // block for n in sizes)
                    dest = out if not offset else out[offset:]
                    launch(
                        _cat_flat_kernel,
                        min(count, CORE_NUM),
                        (a, b, c, dest),
                        (*sizes, block),
                    )
                    offset += sum(t.size(0) for t in A[start : start + group])
                    start += group
                return
        elif hasattr(_al, "insert_slice") and out.dtype != torch.bool:
            a, b = A[:2]
            c = A[-1]
            width = out.size(dim) * inner_size
            if width * element_size <= 32768:
                rows = out.numel() // width
                # On full tiles two equal halves fit the larger UB budget.
                # A narrower output can use more rows to amortize each DMA.
                budget = 32768
                if len(A) == 2 and a.shape == b.shape and width * element_size >= 2048:
                    budget = 65536
                limit = 256 if rows <= 8192 else 128
                tile = min(
                    limit, 1 << ((budget // (width * element_size)).bit_length() - 1)
                )
                # Shorten wide full tiles once there is another wave of
                # work, avoiding an oversized double buffer for each core.
                if (
                    budget == 65536
                    and rows >= 2 * CORE_NUM * tile
                    and width * element_size == 4096
                    and tile > 1
                ):
                    tile //= 2
                if rows % tile and budget > 32768:
                    tile //= 2
                if rows <= 8:
                    tile = 1
                elif rows < tile:
                    tile = 1 << (rows - 1).bit_length()
                count = (rows + tile - 1) // tile
                # BiShengIR can fail to lower multi-row insert_slice when a
                # slice is shorter than a DMA block or ends inside one.
                # Single-row programs use direct stores without insert_slice.
                aligned = tile == 1 or all(
                    (t.size(dim) * inner_size * element_size) % 32 == 0 for t in A
                )
                if aligned:
                    w0, w1 = a.size(dim) * inner_size, b.size(dim) * inner_size
                    buffers = (a, b, c, out)
                    # Pack int64 rows as pairs of 32-bit words to use vector
                    # copies for all three slices. No numeric conversion.
                    if out.dtype == torch.int64 and all(
                        t.stride(-1) == 1 for t in buffers
                    ):
                        buffers = tuple(t.view(torch.int32) for t in buffers)
                        w0, w1, width = w0 * 2, w1 * 2, width * 2
                    launch(
                        _cat_rows_kernel,
                        count if tile == 1 else min(count, CORE_NUM),
                        buffers,
                        (rows, w0, w1, width - w0 - w1, tile, rows % tile == 0),
                    )
                    return

    cat_offset = 0

    with torch_device_fn.device(out.device):
        for a in A:
            input_cat_size = a.shape[dim]

            if a.numel() == 0:
                cat_offset += input_cat_size
                continue

            if dim == 0 and a.is_contiguous():
                n_elements = a.numel()
                # CANN limits the flattened launch grid (coreDim) to 65535.
                grid = (min(triton.cdiv(n_elements, flat_block), _ASCEND_MAX_CORE_DIM),)
                output_offset = cat_offset * inner_size

                _cat_copy_flat_kernel[grid](
                    a,
                    out,
                    n_elements,
                    OUTPUT_OFFSET=output_offset,
                    BLOCK_SIZE=flat_block,
                )

            else:
                # dim > 0 (and non-contiguous input for dim == 0): a Triton
                # scatter of inner_size-sized rows is integer-bound and orders
                # of magnitude slower than the vendor layout copy, so write
                # straight into the destination slice.
                out.narrow(dim, cat_offset, input_cat_size).copy_(a)

            cat_offset += input_cat_size


def cat(
    A: Union[
        Tuple[torch.Tensor, ...],
        List[torch.Tensor],
    ],
    dim: int = 0,
):
    logger.debug("GEMS_ASCEND CAT")
    from flag_gems.ops.cat import _needs_graph_op
    from flag_gems.ops.cat import cat as _generic_cat

    if _needs_graph_op(tuple(A)):
        return _generic_cat(A, dim)
    # The raw Triton copy has no autograd history. Reuse the shared CatFunction
    # for gradient-tracked inputs and keep the tuned copy path for inference.
    grad_enabled = torch.is_grad_enabled()
    if any(
        (grad_enabled and t.requires_grad)
        or t.ndim == 0
        or not t.is_contiguous()
        or t.numel() > 2**31 - 1
        or t.dtype != A[0].dtype
        for t in A
    ):
        # Ascend 3.5 can miscopy a strided source with a nonzero storage
        # offset in the shared copy kernel. Materialize such views before
        # CatFunction so autograd still follows the original inputs.
        A = [
            (
                t.contiguous()
                if t.layout == torch.strided
                and not t.is_contiguous()
                and t.storage_offset()
                else t
            )
            for t in A
        ]
        return _generic_cat(A, dim)
    return _cat_impl(A, dim)


def _cat_impl(A, dim):
    A, dim, device, dtype, out_shape = _prepare_cat_inputs(A, dim)

    if len(A) == 0:
        return torch.empty(
            out_shape,
            device=device,
            dtype=dtype,
        )

    out = torch.empty(
        out_shape,
        dtype=dtype,
        device=device,
    )

    _cat_fill_triton(out, A, dim)

    return out


def cat_out(
    A: Union[
        Tuple[torch.Tensor, ...],
        List[torch.Tensor],
    ],
    dim: int = 0,
    *,
    out: torch.Tensor,
):
    from flag_gems.ops.cat import _needs_graph_op

    if (
        _needs_graph_op(list(A), out)
        or not out.is_contiguous()
        or any(
            t.ndim == 0
            or not t.is_contiguous()
            or t.numel() > 2**31 - 1
            or t.device != out.device
            or t.dtype != out.dtype
            or t.dtype != A[0].dtype
            for t in A
        )
    ):
        from flag_gems.ops.cat import cat_out as common_cat_out

        return common_cat_out(A, dim, out=out)

    # Vendor kernels must observe the same write contract as the shared path.
    if any(t.shape != torch.Size([0]) for t in A):
        output_numel = sum(t.numel() for t in A)
        for tensor in A:
            assert_no_overlap(out, tensor)
            if output_numel != out.numel():
                assert_no_overlap(out, tensor, destination_numel=output_numel)
    A, dim, device, dtype, out_shape = _prepare_cat_inputs(A, dim)

    if not torch.can_cast(dtype, out.dtype):
        raise RuntimeError(
            f"torch.cat(): input types can't be cast to the desired output type "
            f"{out.dtype}"
        )

    out.resize_(out_shape)

    if len(A) == 0:
        return out

    if len(A) == 1:
        out.copy_(A[0])
        return out

    if out.is_contiguous():
        _cat_fill_triton(out, A, dim)
    else:
        tmp = torch.empty(
            out_shape,
            dtype=out.dtype,
            device=out.device,
        )

        _cat_fill_triton(tmp, A, dim)
        out.copy_(tmp)

    return out
