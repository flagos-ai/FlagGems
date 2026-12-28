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

import torch
import triton
import triton.language as tl

from flag_gems.ops.full import full
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Number of shape/stride slots in the generic kernel signature. Unused slots
# are padded with shape 1 / stride 0. The contiguous 2-D kernel is
# rank-independent, so only strided tensors with rank > _MAX_RANK take the
# materialize-and-fill path in _index_fill_high_rank_fallback.
_MAX_RANK = 8
_BLOCK_SIZE = 512

# Upper bound on the leading launch dimension. Fills whose tile count exceeds
# it launch _MAX_GRID programs and let the kernel stride over the remaining
# tiles, so an oversized fill can never hit a backend grid-dimension limit.
_MAX_GRID = 65535

# GCU tuning: flat-copy block (the 1024-wide original reaches only ~80 GB/s on
# gcu400; 16K-32K-wide blocks stream at ~1.6 TB/s), and the row-parallel /
# last-dim fill kernels that replace the [BLOCK_M, BLOCK_N] tile scatter for
# contiguous tensors (the tile form compiles to per-lane scattered stores and
# plateaus at ~6-8 GB/s regardless of size).
_COPY_BLOCK_MIN = 1024
_COPY_BLOCK_MAX = 32768
_DSM_BUDGET_BYTES = 448 * 1024
_ROWPAR_BLOCK_N_MAX = 2048
_ROWPAR_BLOCK_M_MIN = 4
_ROWPAR_BLOCK_M_MAX = 16
_ROWPAR_TARGET_PROGRAMS = 512
_LASTDIM_INDEX_MIN = 128
_LASTDIM_INDEX_CAP = 4096

# Value-gradient reduction: a flat masked sum over the output gradient, split
# into a fixed number of programs plus a one-program merge. The tile is capped
# so the fp32 accumulator stays inside the DSM budget.
_VALUE_GRAD_BLOCK = 4096
_VALUE_GRAD_GRID = 1024

_FALLBACK_KEYSET = torch._C.DispatchKeySet(
    torch._C.DispatchKey.CompositeExplicitAutograd
)


def _native_clone(inp):
    # Clone without re-dispatching into FlagGems-registered ops.
    return torch.ops.aten.clone.default.redispatch(_FALLBACK_KEYSET, inp)


def _native_copy_(out, src):
    return torch.ops.aten.copy_.default.redispatch(_FALLBACK_KEYSET, out, src, False)


@libentry()
@triton.jit
def index_fill_kernel(
    out,
    index,
    value,
    N,
    index_len,
    dim_size,
    shape_0,
    shape_1,
    shape_2,
    shape_3,
    shape_4,
    shape_5,
    shape_6,
    shape_7,
    stride_0,
    stride_1,
    stride_2,
    stride_3,
    stride_4,
    stride_5,
    stride_6,
    stride_7,
    DIM: tl.constexpr,
    RANK: tl.constexpr,
    VALUE_IS_TENSOR: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Generic strided path: iterate over the fill space, i.e. all coordinates
    # of `out` with the `DIM`-th coordinate replaced by a position in `index`.
    # The launch is capped at _MAX_GRID programs, so each program strides over
    # the tile blocks it does not own.
    pid = tl.program_id(axis=0)
    num_programs = tl.num_programs(axis=0)
    tile_count = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
    shapes = (shape_0, shape_1, shape_2, shape_3, shape_4, shape_5, shape_6, shape_7)
    strides = (
        stride_0,
        stride_1,
        stride_2,
        stride_3,
        stride_4,
        stride_5,
        stride_6,
        stride_7,
    )
    if VALUE_IS_TENSOR:
        fill_value = tl.load(value)
    else:
        fill_value = value
    for tile in tl.range(pid, tile_count, num_programs):
        offsets = tile.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < N
        linear = offsets
        out_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        for i in tl.static_range(RANK):
            size = index_len if i == DIM else shapes[i]
            coord = linear % size
            linear = linear // size
            if i == DIM:
                raw_index = tl.load(index + coord, mask=mask, other=0).to(tl.int64)
                valid_index = (raw_index >= -dim_size) & (raw_index < dim_size)
                coord = tl.where(raw_index < 0, raw_index + dim_size, raw_index)
            out_offsets += coord * strides[i]
        # Out-of-range index entries are skipped silently by the store mask.
        # (PyTorch reports them as an error, but tl.device_assert fails to
        # compile on non-CUDA FlagGems backends, so the check is omitted.)
        tl.store(out + out_offsets, fill_value, mask=mask & valid_index)


@libentry()
@triton.jit
def index_fill_contiguous_kernel(
    out,
    index,
    value,
    outer_index_len,
    index_len,
    dim_size,
    inner_size,
    VALUE_IS_TENSOR: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Contiguous fast path: 2-D grid over (outer x index) rows and inner blocks.
    # The row dimension is capped at _MAX_GRID programs; a program strides over
    # the row blocks beyond its own.
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    num_programs_m = tl.num_programs(axis=0)
    inner_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    inner_mask = inner_offsets < inner_size
    m_block_count = (outer_index_len + BLOCK_M - 1) // BLOCK_M
    if VALUE_IS_TENSOR:
        fill_value = tl.load(value)
    else:
        fill_value = value
    for m_block in tl.range(pid_m, m_block_count, num_programs_m):
        m_offsets = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m_offsets < outer_index_len
        index_coord = m_offsets % index_len
        outer_coord = m_offsets // index_len
        raw_index = tl.load(index + index_coord, mask=m_mask, other=0).to(tl.int64)
        valid_index = (raw_index >= -dim_size) & (raw_index < dim_size)
        normalized_index = tl.where(raw_index < 0, raw_index + dim_size, raw_index)
        out_offsets = outer_coord[:, None] * dim_size * inner_size
        out_offsets += normalized_index[:, None] * inner_size
        out_offsets += inner_offsets[None, :]
        store_mask = m_mask[:, None] & inner_mask[None, :]
        store_mask = store_mask & valid_index[:, None]
        # Out-of-range index entries are skipped silently by the store mask.
        # (PyTorch reports them as an error, but tl.device_assert fails to
        # compile on non-CUDA FlagGems backends, so the check is omitted.)
        tl.store(out + out_offsets, fill_value, mask=store_mask)


@libentry()
@triton.jit
def index_fill_copy_kernel(out, inp, N, BLOCK_SIZE: tl.constexpr):
    # Flat copy for the out-of-place fast path. Inside a fully registered
    # FlagGems context, a native clone routes its internal copy_ to the
    # generic pointwise copy kernel (~2.7 TB/s), while this dedicated kernel
    # reaches ~3.4 TB/s.
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    tl.store(out + offsets, tl.load(inp + offsets, mask=mask), mask=mask)


@libentry()
@triton.jit
def index_fill_rowpar_kernel(
    out,
    index,
    value,
    row_tasks,
    index_len,
    dim_size,
    inner_size,
    VALUE_IS_TENSOR: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # GCU row-parallel path for contiguous tensors with inner_size > 1: each
    # program covers BLOCK_M (outer, index) row-tasks. The index entries are
    # loaded as pipelined scalars and every row is stored as an affine
    # BLOCK_N vector at a scalar row base, which vectorizes on GCU; the 2-D
    # [BLOCK_M, BLOCK_N] tile form with per-lane offsets does not (it
    # degrades to per-lane scattered stores, ~6 GB/s flat).
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    num_programs_m = tl.num_programs(axis=0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < inner_size
    block_count = (row_tasks + BLOCK_M - 1) // BLOCK_M
    if VALUE_IS_TENSOR:
        fill_value = tl.load(value)
    else:
        fill_value = value
    for m_block in tl.range(pid_m, block_count, num_programs_m):
        for i in tl.static_range(BLOCK_M):
            task = (m_block * BLOCK_M + i).to(tl.int64)
            inb = task < row_tasks
            outer = task // index_len
            ipos = task % index_len
            raw_index = tl.load(index + ipos, mask=inb, other=0).to(tl.int64)
            valid_index = (raw_index >= -dim_size) & (raw_index < dim_size) & inb
            normalized = tl.where(raw_index < 0, raw_index + dim_size, raw_index)
            base = (outer * dim_size + normalized) * inner_size
            tl.store(out + base + offs_n, fill_value, mask=mask_n & valid_index)


@libentry()
@triton.jit
def index_fill_lastdim_kernel(
    out,
    index,
    value,
    outer_size,
    index_len,
    dim_size,
    VALUE_IS_TENSOR: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    # GCU last-dim path for contiguous tensors (inner_size == 1,
    # outer_size > 1, _LASTDIM_INDEX_MIN <= index_len <=
    # _LASTDIM_INDEX_CAP): the index vector is loaded once per program and
    # scatter-stored for BLOCK_R consecutive rows, instead of re-gathering
    # `m % index_len` per output element.
    pid = tl.program_id(axis=0)
    num_programs = tl.num_programs(axis=0)
    lanes = tl.arange(0, BLOCK_I)
    imask = lanes < index_len
    raw_index = tl.load(index + lanes, mask=imask, other=0).to(tl.int64)
    valid_index = (raw_index >= -dim_size) & (raw_index < dim_size) & imask
    normalized = tl.where(raw_index < 0, raw_index + dim_size, raw_index)
    row_block_count = (outer_size + BLOCK_R - 1) // BLOCK_R
    if VALUE_IS_TENSOR:
        fill_value = tl.load(value)
    else:
        fill_value = value
    # The launch is capped at _MAX_GRID programs, so a program strides over the
    # remaining row blocks.
    for r_block in tl.range(pid, row_block_count, num_programs):
        for r in tl.static_range(BLOCK_R):
            row = (r_block * BLOCK_R + r).to(tl.int64)
            row_mask = row < outer_size
            tl.store(
                out + row * dim_size + normalized,
                fill_value,
                mask=valid_index & row_mask,
            )


def _index_fill_contiguous_launch(out, dim, index, value, value_is_tensor, fill_numel):
    dim_size = out.size(dim)
    inner_size = 1
    for i in range(dim + 1, out.ndim):
        inner_size *= out.shape[i]
    block_n = 1
    block_m = _BLOCK_SIZE
    if inner_size > 1:
        block_n = min(64, triton.next_power_of_2(inner_size))
        if inner_size <= 4:
            block_m = _BLOCK_SIZE
        else:
            block_m = max(1, _BLOCK_SIZE // block_n)
    outer_index_len = fill_numel // inner_size
    if out.device.type == "gcu":
        # A 512-wide masked block with only a couple of valid rows trips the
        # GCU compiler ("LLVM ERROR: Cannot select: extract_vector_elt") for
        # tiny fills such as a (1, 2) tensor along dim 0.  Size BLOCK_M to the
        # actual number of rows; large fills keep the full 512.
        block_m = min(block_m, triton.next_power_of_2(max(1, outer_index_len)))
    grid = (
        min(triton.cdiv(outer_index_len, block_m), _MAX_GRID),
        triton.cdiv(inner_size, block_n),
    )
    index_fill_contiguous_kernel[grid](
        out,
        index,
        value,
        outer_index_len,
        index.numel(),
        dim_size,
        inner_size,
        VALUE_IS_TENSOR=value_is_tensor,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
    )


def _index_fill_rowpar_launch(
    out, index, value, value_is_tensor, dim_size, inner_size, outer_size, index_len
):
    # Pick BLOCK_M so the launch keeps ~_ROWPAR_TARGET_PROGRAMS programs in
    # flight: too few programs serialize the scalar-index chain, too many
    # re-pay per-program fixed costs (measured on gcu400: bm=16/bn=2048 for
    # 4096 row-tasks beats bm=8 by ~20% and bm=32 by ~25%).
    block_n = min(_ROWPAR_BLOCK_N_MAX, triton.next_power_of_2(max(1, inner_size)))
    grid_n = triton.cdiv(inner_size, block_n)
    row_tasks = outer_size * index_len
    target_m = max(1, _ROWPAR_TARGET_PROGRAMS // grid_n)
    block_m = triton.next_power_of_2(max(1, row_tasks // target_m))
    block_m = min(max(block_m, _ROWPAR_BLOCK_M_MIN), _ROWPAR_BLOCK_M_MAX)
    grid = (min(triton.cdiv(row_tasks, block_m), _MAX_GRID), grid_n)
    index_fill_rowpar_kernel[grid](
        out,
        index,
        value,
        row_tasks,
        index_len,
        dim_size,
        inner_size,
        VALUE_IS_TENSOR=value_is_tensor,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
    )


def _index_fill_lastdim_launch(
    out, index, value, value_is_tensor, outer_size, index_len, dim_size
):
    # Measured on gcu400: uniform br=8/nw=2 is within ~7% of the per-shape
    # optimum across index_len 128..4096. Small index_len (< 128) keeps the
    # generic contiguous kernel: the 16-wide store form regresses ~2.7x
    # there (measured 30us vs 11us at (4096, 256) with index_len 16).
    block_i = triton.next_power_of_2(max(1, index_len))
    grid = (min(triton.cdiv(outer_size, 8), _MAX_GRID),)
    index_fill_lastdim_kernel[grid](
        out,
        index,
        value,
        outer_size,
        index_len,
        dim_size,
        VALUE_IS_TENSOR=value_is_tensor,
        BLOCK_I=block_i,
        BLOCK_R=8,
        num_warps=2,
    )


def _index_fill_high_rank_fallback(out, dim, index, value, value_is_tensor, fill_numel):
    # Rare path: strided tensors whose rank exceeds the number of shape/stride
    # slots of the generic kernel. Materialize a contiguous copy, fill it with
    # the rank-independent 2-D kernel, then write back into the strided view.
    # Native index_fill cannot be used here: its composite implementation
    # dispatches internally, which re-enters our registered kernels and
    # recurses under full registration.
    contig = torch.empty(out.shape, dtype=out.dtype, device=out.device)
    _native_copy_(contig, out)
    _index_fill_contiguous_launch(
        contig, dim, index, value, value_is_tensor, fill_numel
    )
    _native_copy_(out, contig)
    return out


def _index_fill_impl(out, dim, index, value, value_is_tensor):
    if out.numel() == 0 or index.numel() == 0:
        return out

    dim_size = out.size(dim)
    fill_numel = out.numel() // dim_size * index.numel()
    with torch_device_fn.device(out.device):
        if out.is_contiguous():
            # The GCU-specific kernels are rank-independent: inner/outer
            # sizes are computed on the host, so contiguous tensors of any
            # rank take these paths.
            if out.device.type == "gcu":
                inner_size = 1
                for i in range(dim + 1, out.ndim):
                    inner_size *= out.shape[i]
                outer_size = out.numel() // (dim_size * inner_size)
                if inner_size > 1:
                    _index_fill_rowpar_launch(
                        out,
                        index,
                        value,
                        value_is_tensor,
                        dim_size,
                        inner_size,
                        outer_size,
                        index.numel(),
                    )
                    return out
                if (
                    outer_size > 1
                    and _LASTDIM_INDEX_MIN <= index.numel() <= _LASTDIM_INDEX_CAP
                ):
                    _index_fill_lastdim_launch(
                        out,
                        index,
                        value,
                        value_is_tensor,
                        outer_size,
                        index.numel(),
                        dim_size,
                    )
                    return out
            _index_fill_contiguous_launch(
                out, dim, index, value, value_is_tensor, fill_numel
            )
        elif out.ndim > _MAX_RANK:
            return _index_fill_high_rank_fallback(
                out, dim, index, value, value_is_tensor, fill_numel
            )
        else:
            shapes = list(out.shape)
            strides = list(out.stride())
            while len(shapes) < _MAX_RANK:
                shapes.append(1)
                strides.append(0)
            grid = (min(triton.cdiv(fill_numel, _BLOCK_SIZE), _MAX_GRID),)
            index_fill_kernel[grid](
                out,
                index,
                value,
                fill_numel,
                index.numel(),
                dim_size,
                *shapes,
                *strides,
                DIM=dim,
                RANK=out.ndim,
                VALUE_IS_TENSOR=value_is_tensor,
                BLOCK_SIZE=_BLOCK_SIZE,
            )
    return out


def _prepare_index(inp, dim, index):
    if inp.ndim == 0:
        raise IndexError("index_fill expects self to have at least one dimension")
    if dim < -inp.ndim or dim >= inp.ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-inp.ndim}, {inp.ndim - 1}], but got {dim})"
        )
    dim = dim % inp.ndim

    if index.dtype != torch.long:
        raise IndexError("index_fill_(): Expected dtype int64 for index.")
    if index.device != inp.device:
        raise RuntimeError(
            "Expected all tensors to be on the same device, but found at least "
            f"two devices, {inp.device} and {index.device}!"
        )
    if index.ndim > 1:
        raise IndexError("index_fill_(): Index is supposed to be a vector")
    if index.ndim == 0:
        index = index.reshape(1)

    return dim, index


def _prepare_tensor_value(inp, value):
    if value.ndim != 0:
        raise RuntimeError(
            "index_fill_ only supports a 0-dimensional value tensor, "
            f"but got tensor with {value.ndim} dimension(s)."
        )
    if value.device.type == "cpu":
        return False, value.item()
    if value.device != inp.device:
        raise RuntimeError(
            "Expected all tensors to be on the same device, but found at least "
            f"two devices, {inp.device} and {value.device}!"
        )
    return True, value


class IndexFillOpFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, dim, index, value):
        ctx.dim = dim
        ctx.index = index
        ctx.value_is_tensor = isinstance(value, torch.Tensor)
        ctx.save_for_backward(index)
        return _index_fill_forward(inp, dim, index, value)

    @staticmethod
    def backward(ctx, grad_output):
        (index,) = ctx.saved_tensors
        grad_input, grad_value = index_fill_backward(
            grad_output, ctx.dim, index, ctx.value_is_tensor
        )
        return grad_input, None, None, grad_value


@libentry()
@triton.jit
def index_fill_bwd_value_kernel(
    grad,
    positions,
    partial,
    N,
    shape_0,
    shape_1,
    shape_2,
    shape_3,
    shape_4,
    shape_5,
    shape_6,
    shape_7,
    stride_0,
    stride_1,
    stride_2,
    stride_3,
    stride_4,
    stride_5,
    stride_6,
    stride_7,
    DIM: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Sum of grad_output over the positions marked in `positions` (a 0/1 mask
    # along DIM). Marking a position is idempotent, so duplicated entries in
    # `index` contribute once -- which is what aten's index_fill backward does,
    # and what summing grad_output[index] would get wrong.
    # grad may be non-contiguous, so its linear index is rebuilt from the shape
    # and stride slots while the tile index stays contiguous.
    pid = tl.program_id(axis=0)
    num_programs = tl.num_programs(axis=0)
    tile_count = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
    shapes = (shape_0, shape_1, shape_2, shape_3, shape_4, shape_5, shape_6, shape_7)
    strides = (
        stride_0,
        stride_1,
        stride_2,
        stride_3,
        stride_4,
        stride_5,
        stride_6,
        stride_7,
    )
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for tile in tl.range(pid, tile_count, num_programs):
        offsets = tile.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < N
        linear = offsets
        grad_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        hit = tl.zeros((BLOCK_SIZE,), dtype=tl.int1)
        for i in tl.static_range(RANK):
            coord = linear % shapes[i]
            linear = linear // shapes[i]
            if i == DIM:
                hit = tl.load(positions + coord, mask=mask, other=0) != 0
            grad_offsets += coord * strides[i]
        value = tl.load(grad + grad_offsets, mask=mask & hit, other=0.0).to(tl.float32)
        acc += value
    tl.store(partial + pid, tl.sum(acc, axis=0))


@libentry()
@triton.jit
def index_fill_bwd_value_merge_kernel(partial, out, num_partial, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    values = tl.load(partial + offsets, mask=offsets < num_partial, other=0.0)
    tl.store(out, tl.sum(values, axis=0).to(out.dtype.element_ty))


def _value_grad(grad_output, dim, index):
    # aten counts each written position once: with `index=[1, 1]` the gradient
    # of the scalar `value` is grad_output[1], not 2 * grad_output[1]. Build the
    # set of touched positions on the device (the fill writes are idempotent)
    # and reduce against that mask instead of over the index multiset.
    device = grad_output.device
    dim_size = grad_output.size(dim)
    positions = full((dim_size,), 0, dtype=torch.int32, device=device)
    positions = _index_fill_forward(positions, 0, index, 1)
    shapes = list(grad_output.shape)
    strides = list(grad_output.stride())
    while len(shapes) < _MAX_RANK:
        shapes.append(1)
        strides.append(0)
    N = grad_output.numel()
    block = triton.next_power_of_2(min(max(N, 1), _VALUE_GRAD_BLOCK))
    grid = min(triton.cdiv(N, block), _VALUE_GRAD_GRID)
    partial = torch.empty((grid,), dtype=torch.float32, device=device)
    grad_value = torch.empty((), dtype=grad_output.dtype, device=device)
    with torch_device_fn.device(device):
        index_fill_bwd_value_kernel[(grid,)](
            grad_output,
            positions,
            partial,
            N,
            *shapes,
            *strides,
            DIM=dim,
            RANK=grad_output.ndim,
            BLOCK_SIZE=block,
        )
        merge_block = triton.next_power_of_2(grid)
        index_fill_bwd_value_merge_kernel[(1,)](
            partial, grad_value, grid, BLOCK=merge_block
        )
    return grad_value


def index_fill_backward(grad_output, dim, index, value_is_tensor):
    """Backward of ``index_fill``.

    The filled positions are cut out of the ``inp`` gradient, and the ``value``
    gradient sums the output gradient over the filled positions.
    """
    logger.debug("GEMS_ENFLAME_GCU400 INDEX_FILL_BACKWARD")
    if index.numel() == 0:
        grad_value = None
        if value_is_tensor:
            grad_value = full((), 0, dtype=grad_output.dtype, device=grad_output.device)
        return grad_output, grad_value
    grad_input = index_fill(grad_output, dim, index, 0)
    grad_value = None
    if value_is_tensor:
        grad_value = _value_grad(grad_output, dim, index)
    return grad_input, grad_value


def _index_fill_copy_launch(out, inp):
    # Adaptive flat-copy block: gcu400 needs 8K-32K-wide blocks to stream near
    # peak (1024-wide blocks plateau at ~80 GB/s); the block is additionally
    # capped so the load+store staging stays within half the DSM budget,
    # which keeps dual program/SP residency for wide dtypes.
    n = out.numel()
    dsm_cap = _DSM_BUDGET_BYTES // (2 * out.element_size())
    block = triton.next_power_of_2(max(_COPY_BLOCK_MIN, n // 48))
    block = min(block, _COPY_BLOCK_MAX, dsm_cap)
    grid = (triton.cdiv(n, block),)
    index_fill_copy_kernel[grid](out, inp, n, BLOCK_SIZE=block, num_warps=4)


def _index_fill_forward(inp, dim, index, value):
    # Entry for both `index_fill.int_Scalar` and `index_fill.int_Tensor`: the
    # dispatcher routes by value type, so a 0-dimensional tensor value arrives
    # as a Tensor and a plain number as a Python scalar.
    logger.debug("GEMS_ENFLAME_GCU400 INDEX_FILL")
    dim, index = _prepare_index(inp, dim, index)
    if isinstance(value, torch.Tensor):
        value_is_tensor, value = _prepare_tensor_value(inp, value)
    else:
        value_is_tensor = False
    if inp.numel() == 0 or index.numel() == 0:
        return _native_clone(inp)
    if inp.is_contiguous():
        # Fast path: allocate the output and copy `inp` with a dedicated flat
        # copy kernel instead of cloning (see index_fill_copy_kernel), then
        # fill the selected positions. Any rank works here.
        out = torch.empty_like(inp)
        with torch_device_fn.device(inp.device):
            _index_fill_copy_launch(out, inp)
        return _index_fill_impl(out, dim, index, value, value_is_tensor)
    out = _native_clone(inp)
    return _index_fill_impl(out, dim, index, value, value_is_tensor)


def index_fill(inp, dim, index, value):
    logger.debug("GEMS_ENFLAME_GCU400 INDEX_FILL")
    # Functional entry; the autograd.Function supplies the inp/value backward.
    return IndexFillOpFunction.apply(inp, dim, index, value)


def index_fill_(inp, dim, index, value):
    # Entry for both `index_fill_.int_Scalar` and `index_fill_.int_Tensor`.
    logger.debug("GEMS_ENFLAME_GCU400 INDEX_FILL_")
    dim, index = _prepare_index(inp, dim, index)
    if isinstance(value, torch.Tensor):
        value_is_tensor, value = _prepare_tensor_value(inp, value)
    else:
        value_is_tensor = False
    return _index_fill_impl(inp, dim, index, value, value_is_tensor)
