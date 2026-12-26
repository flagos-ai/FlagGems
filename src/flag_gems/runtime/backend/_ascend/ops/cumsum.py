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
import triton.runtime.driver as driver

from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.reduction_helpers import (
    accumulation_dtype,
    contiguous_cast,
    copy_to,
    normalize_dims,
    prepare_out,
    reduction_dtype,
)

from .copy import _copy_lazy

logger = logging.getLogger(__name__)


def get_npu_properties():
    device = torch.npu.current_device()
    return driver.active.utils.get_device_properties(device)


device = device.name

# CANN caps the product of the grid dimensions, not just grid.z.
_MAX_SCAN_PROGRAMS = 65535
# A 4096-lane strided scan can exceed the 192 KiB unified buffer on 910C.
# Use the same upper bound for local prefixes, partial sums and carry updates.
_SCAN_TILE = 1024


@libentry()
@triton.jit(do_not_specialize=["n_elements", "part_num"])
def scan_part_sum_kernel(
    inp,
    out,
    partial_sum,
    n_elements,
    part_num,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements

    inp_ptrs = inp + offset
    # Widen before the scan and block sum, not just when storing the prefix.
    inp_vals = tl.load(inp_ptrs, mask=mask, other=0).to(partial_sum.dtype.element_ty)
    result = tl.cumsum(inp_vals, axis=0)

    part_sum_via_sum = tl.sum(inp_vals)

    out_ptrs = out + offset
    tl.store(out_ptrs, result, mask=mask)

    partial_sum_ptrs = partial_sum + pid
    tl.store(partial_sum_ptrs, part_sum_via_sum)


@libentry()
@triton.jit(do_not_specialize=["n_elements", "part_num"])
def add_base_sum_kernel(
    out,
    partial_sum,
    n_elements,
    part_num,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements

    out_ptrs = out + offset
    out_vals = tl.load(out_ptrs, mask=mask)

    if pid > 0:
        partial_sum_ptrs = partial_sum + pid - 1
        last_part_sum_via_sum = tl.load(partial_sum_ptrs)

        final_vals = out_vals + last_part_sum_via_sum
        tl.store(out_ptrs, final_vals.to(out_vals.dtype), mask=mask)


@libentry()
@triton.jit(do_not_specialize=["part_num", "jobs"])
def scan_part_sum_abc_kernel(
    inp,
    out,
    partial_sum,
    B,
    C,
    part_num,
    jobs,
    BLOCK_SIZE: tl.constexpr,
):
    start = ext.program_id(0).to(tl.int64)
    step = ext.num_programs(0).to(tl.int64)
    # Flattening (row, chunk, column) also gives the partial-sum offset.
    for job in range(start, jobs, step):
        row_chunk = job // C
        row = row_chunk // part_num
        chunk = row_chunk % part_num
        col = job % C
        b = chunk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        offset = (row * B + b) * C + col
        mask = b < B
        values = tl.load(inp + offset, mask=mask, other=0).to(
            partial_sum.dtype.element_ty
        )
        tl.store(out + offset, tl.cumsum(values, axis=0), mask=mask)
        tl.store(partial_sum + job, tl.sum(values))


@libentry()
@triton.jit(do_not_specialize=["part_num", "jobs"])
def add_base_sum_abc_kernel(
    out,
    partial_sum,
    B,
    C,
    part_num,
    jobs,
    BLOCK_SIZE: tl.constexpr,
):
    start = ext.program_id(0).to(tl.int64)
    step = ext.num_programs(0).to(tl.int64)
    for job in range(start, jobs, step):
        row_chunk = job // C
        chunk = row_chunk % part_num
        if chunk > 0:
            row = row_chunk // part_num
            col = job % C
            b = chunk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            offset = (row * B + b) * C + col
            mask = b < B
            values = tl.load(out + offset, mask=mask, other=0)
            carry = tl.load(partial_sum + job - C)
            tl.store(out + offset, (values + carry).to(values.dtype), mask=mask)


def scan_then_fan_col(inp, out, n_ele, dtype):
    BLOCK_SIZE = min(_SCAN_TILE, triton.next_power_of_2(n_ele))
    part_num = math.ceil(n_ele / BLOCK_SIZE)
    if part_num > _MAX_SCAN_PROGRAMS:
        return scan_then_fan(inp, out, 1, n_ele, 1, dtype)
    partial_sum = torch.empty(part_num, dtype=dtype, device=inp.device)

    grid = (part_num,)
    with torch_device_fn.device(inp.device):
        scan_part_sum_kernel[grid](inp, out, partial_sum, n_ele, part_num, BLOCK_SIZE)

    if part_num >= 2:
        scan_then_fan_col(partial_sum, partial_sum, part_num, dtype)
        with torch_device_fn.device(inp.device):
            add_base_sum_kernel[grid](out, partial_sum, n_ele, part_num, BLOCK_SIZE)


def scan_then_fan(inp, out, A, B, C, dtype):
    BLOCK_SIZE = min(_SCAN_TILE, triton.next_power_of_2(B))
    part_num = math.ceil(B / BLOCK_SIZE)
    partial_sum = torch.empty(A, part_num, C, dtype=dtype, device=inp.device)

    jobs = A * part_num * C
    grid = (min(jobs, _MAX_SCAN_PROGRAMS),)
    with torch_device_fn.device(inp.device):
        scan_part_sum_abc_kernel[grid](
            inp, out, partial_sum, B, C, part_num, jobs, BLOCK_SIZE
        )

    if part_num >= 2:
        scan_then_fan(partial_sum, partial_sum, A, part_num, C, dtype)
        with torch_device_fn.device(inp.device):
            add_base_sum_abc_kernel[grid](
                out, partial_sum, B, C, part_num, jobs, BLOCK_SIZE
            )


@libentry()
@triton.jit(do_not_specialize=["rows"])
def _scan_short_rows_kernel(
    inp,
    out,
    rows,
    in_row_stride,
    in_col_stride,
    out_row_stride,
    out_col_stride,
    WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    # Adjacent lanes own independent scans. Read the original strides and
    # keep each running total in FP32 until the destination store.
    start = ext.program_id(0).to(tl.int64) * BLOCK_ROWS
    step = ext.num_programs(0).to(tl.int64) * BLOCK_ROWS
    for base in range(start, rows, step):
        row = base + tl.arange(0, BLOCK_ROWS)
        live = row < rows
        total = tl.full((BLOCK_ROWS,), 0.0, tl.float32)
        for col in tl.static_range(0, WIDTH):
            index = tl.full((), col, tl.int64)
            offsets = row * in_row_stride + index * in_col_stride
            value = tl.load(inp + offsets, mask=live, other=0.0)
            total += value.to(tl.float32)
            target = row * out_row_stride + index * out_col_stride
            tl.store(out + target, total, mask=live)


def cumsum_out(inp, dim=1, *, dtype=None, out):
    logger.debug("GEMS_ASCEND CUMSUM_OUT")
    dtype = out.dtype if dtype is None else dtype
    if out.dtype != dtype or out.device != inp.device:
        raise RuntimeError("cumsum out must match the requested dtype and input device")
    # Use the same bounded scan for all three entry points. Finish reading
    # the source before writing an aliased or strided destination.
    result = cumsum(inp, dim, dtype=dtype)
    prepare_out(out, result.shape, dtype, inp.device)
    if (
        not out.numel()
        or dtype == torch.float64
        or (out.is_contiguous() and not out.is_neg())
    ):
        return copy_to(out, result)
    return _copy_lazy(out, result)


def _dense_scan_input(inp):
    # Materialize by logical coordinates. On Ascend, the pointwise copy can
    # silently select adjacent lanes or write zeros for a strided scan view.
    # A dense negative view still points at the unnegated storage.
    if (
        not inp.numel()
        or inp.dtype == torch.float64
        or (inp.is_contiguous() and not inp.is_neg())
    ):
        return inp
    dense = torch.empty(inp.shape, device=inp.device, dtype=inp.dtype)
    return _copy_lazy(dense, inp)


def cumsum_(inp, dim, *, dtype=None):
    logger.debug("GEMS_ASCEND CUMSUM_")
    if dtype is not None and dtype != inp.dtype:
        raise RuntimeError(
            "Bad in-place call: input tensor dtype and output tensor dtype should match"
        )
    return cumsum_out(inp, dim, dtype=inp.dtype, out=inp)


def cumsum(inp, dim=1, *, dtype=None):
    logger.debug("GEMS_ASCEND CUMSUM")
    if not isinstance(dim, int):
        raise TypeError("scan dim must be an integer")
    dims = normalize_dims(inp, dim)
    result_dtype = reduction_dtype(inp, dtype)
    if result_dtype == torch.bool and inp.ndim and inp.numel():
        raise RuntimeError("cumsum is not implemented for nonempty bool outputs")
    if result_dtype == torch.float64:
        from flag_gems.ops.cumsum import cumsum_wrapper

        return cumsum_wrapper(inp, dim, dtype=result_dtype)
    if (
        inp.ndim == 2
        and result_dtype == inp.dtype
        and result_dtype in (torch.float16, torch.bfloat16, torch.float32)
        and not inp.is_neg()
    ):
        axis = dims[0]
        width = inp.shape[axis]
        rows = inp.shape[1 - axis]
        if 0 < width <= 8 and rows >= 1024:
            out = torch.empty(inp.shape, dtype=result_dtype, device=inp.device)
            block_rows = 256
            grid = (min(triton.cdiv(rows, block_rows), _MAX_SCAN_PROGRAMS),)
            with torch_device_fn.device(inp.device):
                _scan_short_rows_kernel[grid](
                    inp,
                    out,
                    rows,
                    inp.stride(1 - axis),
                    inp.stride(axis),
                    out.stride(1 - axis),
                    out.stride(axis),
                    width,
                    block_rows,
                )
            return out
    # Keep the Ascend pre-conversion for widened integer scans: BiSheng
    # cannot lower an in-kernel cast to int64 feeding tl.cumsum.
    if result_dtype == torch.int64:
        dtype = result_dtype
    inp = contiguous_cast(_dense_scan_input(inp), dtype)
    if not inp.numel() or not dims:
        return copy_to(torch.empty_like(inp, dtype=result_dtype), inp)

    dim = dims[0]
    M = math.prod(inp.shape[:dim])
    N = inp.shape[dim]
    K = math.prod(inp.shape[dim + 1 :])
    compute_dtype = accumulation_dtype(result_dtype)
    if result_dtype in (torch.bool, torch.int8, torch.uint8, torch.int16):
        compute_dtype = torch.int32

    # A block-local scan may overflow or round away a low bit even when
    # the carry makes the final prefix exactly representable.
    wide = N > _SCAN_TILE and result_dtype in (torch.float16, torch.bfloat16)
    out = torch.empty_like(inp, dtype=compute_dtype if wide else result_dtype)
    if M == 1 and K == 1:
        scan_then_fan_col(inp, out, N, compute_dtype)
    else:
        scan_then_fan(inp, out, M, N, K, compute_dtype)
    if wide:
        return copy_to(torch.empty_like(inp, dtype=result_dtype), out)
    return out


@libentry()
@triton.jit(do_not_specialize=["K"])
def normed_cumsum_kernel(inp, out, K, BLOCK: tl.constexpr):
    row_start = ext.program_id(0) * K
    row_off = tl.arange(0, BLOCK)
    x = tl.load(inp + row_start + row_off, mask=row_off < K, other=0)
    if x.dtype.is_fp16():
        x = x.to(tl.float32)
    y_sum = tl.sum(x, 0)
    y = tl.cumsum(x, 0)
    y = y / y_sum
    tl.store(out + row_start + row_off, y, mask=row_off < K)


@libentry()
@triton.jit(
    do_not_specialize=[
        "r",
        "t",
        "R",
        "K",
        "r_stride",
        "out_r_stride",
    ]
)
def block_cumsum_kernel(
    inp,
    out,
    sums,
    r,
    t,
    R,
    K,
    r_stride,
    k_stride,
    out_r_stride,
    out_k_stride,
    OUTPUT_SUMS: tl.constexpr,
    NORMALIZE: tl.constexpr,
    HAS_OUT_LAYOUT: tl.constexpr,
    TILE: tl.constexpr,
):
    # One CTA processes a (r, t*tile) chunk
    # rows = [ grid.y, grid.y + r )
    # cols = [ grid.x * t * tile, (grid.x + 1) * t * tile )
    gridx = ext.program_id(0).to(tl.int64)
    gridy = ext.program_id(1).to(tl.int64)
    n_chunks = ext.num_programs(0)

    for row in range(gridy * r, min((gridy + 1) * r, R)):
        curr_cumsum = tl.zeros((1,), tl.float32)
        row_offset = row * r_stride
        cols_base = gridx * t * TILE + tl.arange(0, TILE)
        for ti in range(0, t):
            cols = cols_base + ti * TILE
            cols_offset = cols * k_stride
            x = tl.load(inp + row_offset + cols_offset, mask=cols < K, other=0)
            if x.dtype.is_fp16() | x.dtype.is_bf16():
                x = x.to(tl.float32)
            tile_sum = tl.sum(x, 0)[None]
            tile_cumsum = tl.cumsum(x, 0) + curr_cumsum
            curr_cumsum += tile_sum
            if HAS_OUT_LAYOUT:
                cols_offset = cols * out_k_stride
                row_offset = row * out_r_stride
            tl.store(out + row_offset + cols_offset, tile_cumsum, mask=cols < K)
            if OUTPUT_SUMS:
                tl.store(sums + row * n_chunks + gridx[None], curr_cumsum)
        if NORMALIZE:
            cols_base = gridx * t * TILE + tl.arange(0, TILE)
            for ti in range(0, t):
                cols = cols_base + ti * TILE
                cols_offset = cols * k_stride
                if HAS_OUT_LAYOUT:
                    cols_offset = cols * out_k_stride
                    row_offset = row * out_r_stride
                x = tl.load(out + row_offset + cols_offset, mask=cols < K, other=0)
                if x.dtype.is_fp16() | x.dtype.is_bf16():
                    x = x.to(tl.float32)
                x = x / curr_cumsum
                tl.store(out + row_offset + cols_offset, x, mask=cols < K)


@libentry()
@triton.jit(
    do_not_specialize=[
        "r",
        "t",
        "R",
        "K",
        "r_stride",
        "out_r_stride",
    ]
)
def block_update_kernel(
    inp,
    base,
    rscale_ptr,
    out,
    r,
    t,
    R,
    K,
    r_stride,
    k_stride,
    out_r_stride,
    out_k_stride,
    rscale_stride,
    HAS_OUT_LAYOUT: tl.constexpr,
    TILE: tl.constexpr,
):
    # One CTA processes a (r, t*tile) chunk
    # rows = [ grid.y, grid.y + r )
    # cols = [ grid.x * t * tile, (grid.x + 1) * t * tile )
    gridx = ext.program_id(0).to(tl.int64)
    gridy = ext.program_id(1).to(tl.int64)
    n_gridx = ext.num_programs(1)

    base += gridy * n_gridx + gridx
    rscale_ptr += gridy * rscale_stride

    for row in range(gridy, min(gridy + r, R)):
        d = tl.load(base)
        rscale = tl.load(rscale_ptr)
        base += gridx
        rscale_ptr += rscale_stride
        row_offset = row * r_stride
        cols = gridx * t * TILE + tl.arange(0, TILE)
        for _ in range(0, t):
            cols_offset = cols * k_stride
            x = tl.load(inp + row_offset + cols_offset, mask=cols < K, other=0)
            x += d
            x /= rscale
            if HAS_OUT_LAYOUT:
                cols_offset = cols * out_k_stride
                row_offset = row * out_r_stride
            tl.store(out + row_offset + cols_offset, x, mask=cols < K)
            cols += TILE


GRID_Y_LIMIT = 65535


def normed_cumsum(inp, dim=-1):
    logger.debug("GEMS_ASCEND NORMED_CUMSUM")
    assert inp.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    dim = dim % inp.ndim
    N = inp.numel()
    K = inp.size(dim)
    # inp = inp.contiguous()
    # First and last dims are easier to handle, but transpose the middle dim to the last
    ranked_dims = sorted(range(inp.ndim), key=lambda i: inp.stride(i), reverse=True)
    is_mid_dim = dim not in (ranked_dims[0], ranked_dims[-1])
    if is_mid_dim:
        inp = inp.transpose(dim, -1).contiguous()
        dim = -1
    out = torch.empty_like(inp)
    with torch_device_fn.device(inp.device.index):
        # Pass one, scan a (batch, n_tiles * TILE) sized block within each cta
        num_sms = get_npu_properties()["num_vectorcore"]
        TILE = 2048
        # Each row is split into n_chunks of chunks where each chunk is compised of
        # n_tiles of tiles. Different chunks are assigned to different ctas.
        n_rows = N // K
        n_chunks = min(triton.cdiv(num_sms, n_rows), triton.cdiv(K, TILE))
        n_tiles = triton.cdiv(triton.cdiv(K, TILE), n_chunks)
        k_stride = inp.stride(dim)
        r_stride = inp.size(dim) if k_stride == 1 else 1
        if n_rows > GRID_Y_LIMIT:
            batch = triton.cdiv(n_rows, GRID_Y_LIMIT)
            n_batch = triton.cdiv(n_rows, batch)
        else:
            batch = 1
            n_batch = n_rows

        grid = (n_chunks, n_batch)
        if n_chunks == 1:
            block_cumsum_kernel[grid](
                inp,
                out,
                0,
                batch,
                n_tiles,
                n_rows,
                K,
                r_stride,
                k_stride,
                r_stride,
                k_stride,
                OUTPUT_SUMS=False,
                NORMALIZE=True,
                HAS_OUT_LAYOUT=False,
                TILE=TILE,
            )
            return out

        acc_dtype = torch.float32 if inp.dtype != torch.float64 else torch.float64
        sums = torch.empty((n_rows, n_chunks), dtype=acc_dtype, device=inp.device)
        cumsums = torch.empty_like(sums)
        block_cumsum_kernel[grid](
            inp,
            out,
            sums,
            batch,
            n_tiles,
            n_rows,
            K,
            r_stride,
            k_stride,
            r_stride,
            k_stride,
            OUTPUT_SUMS=True,
            NORMALIZE=False,
            HAS_OUT_LAYOUT=False,
            TILE=TILE,
        )
        # Pass two, scan partial cumsums
        block_cumsum_kernel[(1, n_batch)](
            sums,
            cumsums,
            0,
            batch,
            1,
            n_rows,
            n_chunks,
            n_chunks,
            1,
            n_chunks,
            1,
            OUTPUT_SUMS=False,
            NORMALIZE=False,
            HAS_OUT_LAYOUT=True,
            TILE=TILE,
        )
        # logger.debug(sums)
        rscale = cumsums[..., -1]
        block_update_kernel[grid](
            out,
            cumsums - sums,
            rscale,
            out,
            batch,
            n_tiles,
            n_rows,
            K,
            r_stride,
            k_stride,
            r_stride,
            k_stride,
            n_chunks,
            HAS_OUT_LAYOUT=False,
            TILE=TILE,
        )
        return out
