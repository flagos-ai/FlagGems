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
from flag_gems.ops.index_select import index_select
from flag_gems.runtime import device as runtime_device
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Number of shape/stride slots in the generic kernel signature. Unused slots
# are padded with shape 1 / stride 0. The contiguous 2-D kernel is
# rank-independent, so only strided tensors with rank > _MAX_RANK take the
# materialize-and-fill path in _index_fill_high_rank_fallback.
_MAX_RANK = 8
_BLOCK_SIZE = 512
_COPY_BLOCK_SIZE = 1024
_LOOKUP_BLOCK_SIZE = 2048
# Upper bound for a launch's grid.x on the supported backends (Enflame GCU
# reports 65535 as well). The contiguous fill walks its tile blocks with a
# grid-stride loop, so capping the launch here is enough to stay legal.
_MAX_GRID = 65535

_FALLBACK_KEYSET = torch._C.DispatchKeySet(
    torch._C.DispatchKey.CompositeExplicitAutograd
)


def _native_clone(inp):
    # Clone without re-dispatching into FlagGems-registered ops.
    return torch.ops.aten.clone.default.redispatch(_FALLBACK_KEYSET, inp)


def _native_copy_(out, src):
    return torch.ops.aten.copy_.default.redispatch(_FALLBACK_KEYSET, out, src, False)


def _int64_needs_unmasked_store(out):
    # Backends without int64 support (e.g. Enflame GCU300) lower a masked
    # 64-bit store so its inactive lanes still write zeros into neighbouring
    # elements. Keep int64 stores unmasked there and finish the partial block
    # with scalar stores.
    return out.dtype == torch.int64 and not runtime_device.support_int64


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
    INT64_OFFSETS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Generic strided path: iterate over the fill space, i.e. all coordinates
    # of `out` with the `DIM`-th coordinate replaced by a position in `index`.
    # The fill space can exceed the backend's grid.x cap (65535), so the launch
    # is capped at the call site and the blocks are walked with a grid-stride
    # loop; for grids that fit, the loop body runs exactly once.
    pid = tl.program_id(axis=0)
    block_stride = tl.num_programs(axis=0) * BLOCK_SIZE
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
    for block_start in range(pid * BLOCK_SIZE, N, block_stride):
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < N
        # Backends without int64 tensor support (e.g. Enflame GCU300) reject
        # i64 pointer arithmetic, so offsets fall back to int32 there.
        if INT64_OFFSETS:
            linear = offsets.to(tl.int64)
            out_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        else:
            linear = offsets
            out_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
        for i in tl.static_range(RANK):
            size = index_len if i == DIM else shapes[i]
            coord = linear % size
            linear = linear // size
            if i == DIM:
                if INT64_OFFSETS:
                    raw_index = tl.load(index + coord, mask=mask, other=0).to(tl.int64)
                else:
                    raw_index = tl.load(index + coord, mask=mask, other=0)
                valid_index = (raw_index >= -dim_size) & (raw_index < dim_size)
                coord = tl.where(raw_index < 0, raw_index + dim_size, raw_index)
            out_offsets += coord * strides[i]
        # Out-of-range index entries are skipped silently by the store mask.
        # (PyTorch reports them as an error, but tl.device_assert fails to
        # compile on non-CUDA FlagGems backends, so the check is omitted.)
        tl.store(out + out_offsets, fill_value, mask=mask & valid_index)


def _contiguous_entry(kernel):
    # The direct Triton launcher has lower dispatch overhead on Hygon.
    if runtime_device.vendor_name == "hygon":
        return kernel
    return libentry()(kernel)


@_contiguous_entry
@triton.jit
def index_fill_tail_kernel(
    out,
    index,
    value,
    tail_start,
    total,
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
    INT64_OFFSETS: tl.constexpr,
):
    # Finish the fill-space elements that do not fill a whole BLOCK_SIZE block.
    # One program writes one element with an unmasked scalar store; a masked
    # store would be wrong on backends that write zeros into inactive int64
    # lanes. The launch grid is the exact tail size, below BLOCK_SIZE.
    pid = tl.program_id(axis=0)
    linear = tail_start + pid
    if linear < total:
        shapes = (
            shape_0,
            shape_1,
            shape_2,
            shape_3,
            shape_4,
            shape_5,
            shape_6,
            shape_7,
        )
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
        if INT64_OFFSETS:
            linear_wide = linear.to(tl.int64)
        else:
            linear_wide = linear
        # Seed both accumulators with linear_wide's dtype; `valid` is replaced
        # when the DIM coordinate is visited.
        valid = linear_wide >= 0
        out_offset = linear_wide * 0
        for i in tl.static_range(RANK):
            size = index_len if i == DIM else shapes[i]
            coord = linear_wide % size
            linear_wide = linear_wide // size
            if i == DIM:
                if INT64_OFFSETS:
                    raw_index = tl.load(index + coord).to(tl.int64)
                else:
                    raw_index = tl.load(index + coord)
                valid = (raw_index >= -dim_size) & (raw_index < dim_size)
                coord = tl.where(raw_index < 0, raw_index + dim_size, raw_index)
            out_offset += coord * strides[i]
        if valid:
            tl.store(out + out_offset, fill_value)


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
    num_blocks_n,
    total_blocks,
    VALUE_IS_TENSOR: tl.constexpr,
    INT64_OFFSETS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Contiguous fast path: one program instance covers a (BLOCK_M x BLOCK_N)
    # tile of the (outer x index, inner) fill space. The tiles are launched as a
    # flat 1-D grid and walked with a grid-stride loop: a 2-D (m, n) launch can
    # exceed a backend's grid.y limit (255 on Enflame GCU, which a plain
    # large-vocabulary row fill reaches), while the flat grid only has to honor
    # the grid.x limit and is capped at the call site.
    pid = tl.program_id(axis=0)
    num_programs = tl.num_programs(axis=0)
    for block_id in range(pid, total_blocks, num_programs):
        pid_m = block_id // num_blocks_n
        pid_n = block_id % num_blocks_n
        m_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        inner_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = m_offsets < outer_index_len
        index_coord = m_offsets % index_len
        outer_coord = m_offsets // index_len
        if INT64_OFFSETS:
            raw_index = tl.load(index + index_coord, mask=m_mask, other=0).to(tl.int64)
        else:
            # Backends without int64 tensor support (e.g. Enflame GCU300) reject
            # i64 pointer arithmetic, so keep the load and offsets in int32.
            raw_index = tl.load(index + index_coord, mask=m_mask, other=0)
        valid_index = (raw_index >= -dim_size) & (raw_index < dim_size)
        normalized_index = tl.where(raw_index < 0, raw_index + dim_size, raw_index)
        out_offsets = outer_coord[:, None] * dim_size * inner_size
        out_offsets += normalized_index[:, None] * inner_size
        out_offsets += inner_offsets[None, :]
        store_mask = m_mask[:, None] & (inner_offsets[None, :] < inner_size)
        store_mask = store_mask & valid_index[:, None]
        if VALUE_IS_TENSOR:
            fill_value = tl.load(value)
        else:
            fill_value = value
        # Out-of-range index entries are skipped silently by the store mask.
        # (PyTorch reports them as an error, but tl.device_assert fails to
        # compile on non-CUDA FlagGems backends, so the check is omitted.)
        tl.store(out + out_offsets, fill_value, mask=store_mask)


@_contiguous_entry
@triton.jit
def index_fill_copy_kernel(out, inp, N, BLOCK_SIZE: tl.constexpr):
    # Flat copy for the out-of-place fast path. Inside a fully registered
    # FlagGems context, a native clone routes its internal copy_ to the
    # generic pointwise copy kernel (~2.7 TB/s), while this dedicated kernel
    # reaches ~3.4 TB/s. Launches are capped at the call site and walked with
    # a grid-stride loop, like the fill kernels.
    pid = tl.program_id(axis=0)
    block_stride = tl.num_programs(axis=0) * BLOCK_SIZE
    for block_start in range(pid * BLOCK_SIZE, N, block_stride):
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < N
        tl.store(out + offsets, tl.load(inp + offsets, mask=mask), mask=mask)


@libentry()
@triton.jit
def index_fill_copy_tail_kernel(out, inp, tail_start, total):
    # Scalar tail of the 64-bit copy path; see _int64_needs_unmasked_store.
    pid = tl.program_id(axis=0)
    offset = tail_start + pid
    if offset < total:
        tl.store(out + offset, tl.load(inp + offset))


def _launch_fill_with_scalar_tail(
    out,
    index,
    value,
    value_is_tensor,
    fill_numel,
    dim_size,
    shapes,
    strides,
    dim,
    rank,
):
    # Full blocks are launched through the generic kernel with an exact
    # multiple of BLOCK_SIZE as N, so every lane of every store is active.
    # The leftover partial block goes to the scalar tail kernel.
    int64_offsets = bool(runtime_device.support_int64)
    full_numel = fill_numel - fill_numel % _BLOCK_SIZE
    if full_numel:
        grid = (min(full_numel // _BLOCK_SIZE, _MAX_GRID),)
        index_fill_kernel[grid](
            out,
            index,
            value,
            full_numel,
            index.numel(),
            dim_size,
            *shapes,
            *strides,
            DIM=dim,
            RANK=rank,
            VALUE_IS_TENSOR=value_is_tensor,
            INT64_OFFSETS=int64_offsets,
            BLOCK_SIZE=_BLOCK_SIZE,
        )
    tail_numel = fill_numel - full_numel
    if tail_numel:
        index_fill_tail_kernel[(tail_numel,)](
            out,
            index,
            value,
            full_numel,
            fill_numel,
            index.numel(),
            dim_size,
            *shapes,
            *strides,
            DIM=dim,
            RANK=rank,
            VALUE_IS_TENSOR=value_is_tensor,
            INT64_OFFSETS=int64_offsets,
        )


def _launch_copy(out, inp):
    total = out.numel()
    if _int64_needs_unmasked_store(out):
        full = total - total % _COPY_BLOCK_SIZE
        if full:
            grid = (min(full // _COPY_BLOCK_SIZE, _MAX_GRID),)
            index_fill_copy_kernel[grid](out, inp, full, BLOCK_SIZE=_COPY_BLOCK_SIZE)
        tail = total - full
        if tail:
            index_fill_copy_tail_kernel[(tail,)](out, inp, full, total)
        return
    grid = (min(triton.cdiv(total, _COPY_BLOCK_SIZE), _MAX_GRID),)
    index_fill_copy_kernel[grid](out, inp, total, BLOCK_SIZE=_COPY_BLOCK_SIZE)


@triton.jit
def _index_fill_lookup_kernel(
    lookup,
    index,
    index_len,
    dim_size,
    index_stride,
    BINS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)
    raw = tl.load(index + offsets * index_stride, mask=offsets < index_len, other=0)
    valid = (offsets < index_len) & (raw >= -dim_size) & (raw < dim_size)
    normalized = tl.where(raw < 0, raw + dim_size, raw).to(tl.int32)
    counts = tl.histogram(tl.where(valid, normalized, -1), BINS)
    bins = tl.arange(0, BINS)
    tl.store(lookup + bins, counts != 0, mask=bins < dim_size)


@triton.jit
def _index_fill_lookup_apply_kernel(
    out,
    inp,
    lookup,
    value,
    n,
    DIM_SIZE: tl.constexpr,
    INNER: tl.constexpr,
    VALUE_IS_TENSOR: tl.constexpr,
    INPLACE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    selected = tl.load(lookup + (offsets // INNER) % DIM_SIZE, mask=mask, other=0) != 0
    if VALUE_IS_TENSOR:
        fill = tl.load(value)
    else:
        fill = value
    if INPLACE:
        tl.store(out + offsets, fill, mask=mask & selected)
    else:
        original = tl.load(inp + offsets, mask=mask & ~selected, other=0)
        replaced = tl.where(selected, fill.to(original.dtype), original)
        tl.store(out + offsets, replaced, mask=mask)


def _use_index_fill_lookup(inp, dim, index, inplace):
    if runtime_device.vendor_name != "hygon":
        return False
    if inp.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    dim_size = inp.size(dim)
    # A contiguous sweep pays off for large fills with many selected indices.
    # For in-place row fills, the scatter can skip unselected rows entirely.
    return (
        0 < dim_size <= 8192
        and dim_size <= 2 * index.numel() <= 16384
        and 2**23 <= inp.numel() <= _MAX_GRID * _LOOKUP_BLOCK_SIZE
        and (not inplace or dim == inp.ndim - 1)
    )


def _index_fill_lookup(out, inp, dim, index, value, value_is_tensor, inplace):
    dim_size = inp.size(dim)
    n = inp.numel()
    inner = 1
    for size in inp.shape[dim + 1 :]:
        inner *= size
    # Build membership once so the second kernel can use coalesced accesses.
    lookup = torch.empty(dim_size, dtype=torch.uint8, device=inp.device)
    with torch_device_fn.device(inp.device):
        _index_fill_lookup_kernel[(1,)](
            lookup,
            index,
            index.numel(),
            dim_size,
            index.stride(0),
            triton.next_power_of_2(dim_size),
            triton.next_power_of_2(index.numel()),
            num_warps=8,
        )
        _index_fill_lookup_apply_kernel[(triton.cdiv(n, _LOOKUP_BLOCK_SIZE),)](
            out,
            inp,
            lookup,
            value,
            n,
            dim_size,
            inner,
            value_is_tensor,
            inplace,
            _LOOKUP_BLOCK_SIZE,
        )
    return out


def _index_fill_contiguous_launch(out, dim, index, value, value_is_tensor, fill_numel):
    dim_size = out.size(dim)
    inner_size = 1
    for i in range(dim + 1, out.ndim):
        inner_size *= out.shape[i]
    if _int64_needs_unmasked_store(out):
        # Use the generic flat kernel with the innermost dimension varying
        # fastest so the contiguous tensor is still accessed in order, and
        # keep partial blocks out of the int64 store path.
        index_len = index.numel()
        outer_size = out.numel() // (dim_size * inner_size)
        shapes = [inner_size, index_len, outer_size] + [1] * (_MAX_RANK - 3)
        strides = [1, inner_size, dim_size * inner_size] + [0] * (_MAX_RANK - 3)
        _launch_fill_with_scalar_tail(
            out,
            index,
            value,
            value_is_tensor,
            fill_numel,
            dim_size,
            shapes,
            strides,
            1,
            3,
        )
        return
    block_n = 1
    block_m = _BLOCK_SIZE
    if inner_size > 1:
        block_n = min(64, triton.next_power_of_2(inner_size))
        if inner_size <= 4:
            block_m = _BLOCK_SIZE
        else:
            block_m = max(1, _BLOCK_SIZE // block_n)
    outer_index_len = fill_numel // inner_size
    num_blocks_m = triton.cdiv(outer_index_len, block_m)
    num_blocks_n = triton.cdiv(inner_size, block_n)
    total_blocks = num_blocks_m * num_blocks_n
    # Flat launch capped at the grid.x limit; the kernel grid-strides over the
    # remaining tile blocks. This keeps both the grid.x and grid.y limits of the
    # backend (grid.y is only 255 on Enflame GCU) satisfied for every shape.
    grid = (min(total_blocks, _MAX_GRID),)
    index_fill_contiguous_kernel[grid](
        out,
        index,
        value,
        outer_index_len,
        index.numel(),
        dim_size,
        inner_size,
        num_blocks_n,
        total_blocks,
        VALUE_IS_TENSOR=value_is_tensor,
        INT64_OFFSETS=bool(runtime_device.support_int64),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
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
            # The 2-D kernel is rank-independent: inner_size is computed on the
            # host, so contiguous tensors of any rank take this path.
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
            if _int64_needs_unmasked_store(out):
                _launch_fill_with_scalar_tail(
                    out,
                    index,
                    value,
                    value_is_tensor,
                    fill_numel,
                    dim_size,
                    shapes,
                    strides,
                    dim,
                    out.ndim,
                )
            else:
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
                    INT64_OFFSETS=bool(runtime_device.support_int64),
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
    # PyTorch mandates int64 indices, but some backends cannot hand an int64
    # tensor to a kernel at all (Enflame GCU300 rejects i64 pointers at compile
    # time). Downcasting is lossless here: every valid index is bounded by the
    # filled dimension, which fits in int32.
    if index.dtype == torch.int64 and not runtime_device.support_int64:
        index = index.to(torch.int32)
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


@triton.jit
def _index_fill_value_grad_kernel(
    partials,
    grad,
    index,
    n,
    dim_size,
    index_stride,
    INDEX_LEN: tl.constexpr,
    INNER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    rows = offsets // INNER
    raw = tl.load(index + (rows % INDEX_LEN) * index_stride, mask=mask, other=0)
    valid = (raw >= -dim_size) & (raw < dim_size)
    selected = tl.where(raw < 0, raw + dim_size, raw).to(tl.int32)
    grad_offsets = ((rows // INDEX_LEN) * dim_size + selected) * INNER
    grad_offsets += offsets % INNER
    values = tl.load(grad + grad_offsets, mask=mask & valid, other=0).to(tl.float32)
    tl.store(partials + tl.program_id(0), tl.sum(values, 0))


@triton.jit
def _index_fill_value_grad_reduce_kernel(out, partials, n, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    values = tl.load(partials + offsets, mask=offsets < n, other=0)
    tl.store(out, tl.sum(values, 0))


def _index_fill_value_grad(grad, dim, index):
    if (
        runtime_device.vendor_name != "hygon"
        or grad.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not grad.is_contiguous()
        or not index.numel()
        or index.ndim != 1
        or (torch.is_grad_enabled() and grad.requires_grad)
    ):
        return index_select(grad, dim, index).sum()

    # Gather and reduce in one pass without materializing the selected tensor.
    dim %= grad.ndim
    dim_size = grad.size(dim)
    if dim_size == 0 or grad.numel() >= 2**31:
        return index_select(grad, dim, index).sum()
    inner = 1
    for size in grad.shape[dim + 1 :]:
        inner *= size
    n = (grad.numel() // dim_size) * index.numel()
    if not 0 < n <= 2**22:
        return index_select(grad, dim, index).sum()
    block = 2048
    count = triton.cdiv(n, block)
    out = torch.empty((), dtype=grad.dtype, device=grad.device)
    partials = out
    if count > 1:
        partials = torch.empty(count, dtype=torch.float32, device=grad.device)
    with torch_device_fn.device(grad.device):
        _index_fill_value_grad_kernel[(count,)](
            partials,
            grad,
            index,
            n,
            dim_size,
            index.stride(0),
            index.numel(),
            inner,
            block,
        )
        if count > 1:
            _index_fill_value_grad_reduce_kernel[(1,)](
                out,
                partials,
                count,
                triton.next_power_of_2(count),
            )
    return out


class IndexFillOpFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, dim, index, value):
        ctx.dim = dim
        ctx.save_for_backward(index)
        return _index_fill_forward(inp, dim, index, value)

    @staticmethod
    def backward(ctx, grad_output):
        (index,) = ctx.saved_tensors
        grad_input = None
        grad_value = None
        if ctx.needs_input_grad[0]:
            grad_input = index_fill(grad_output, ctx.dim, index, 0)
        if ctx.needs_input_grad[3]:
            grad_value = _index_fill_value_grad(grad_output, ctx.dim, index)
        return grad_input, None, None, grad_value


def index_fill_backward(grad_output, dim, index, value_is_tensor):
    """Backward of ``index_fill``.

    The filled positions are cut out of the ``inp`` gradient, and the ``value``
    gradient sums the output gradient over the filled positions.
    """
    logger.debug("GEMS INDEX_FILL_BACKWARD")
    if index.numel() == 0:
        grad_value = None
        if value_is_tensor:
            grad_value = full((), 0, dtype=grad_output.dtype, device=grad_output.device)
        return grad_output, grad_value
    grad_input = index_fill(grad_output, dim, index, 0)
    grad_value = None
    if value_is_tensor:
        grad_value = _index_fill_value_grad(grad_output, dim, index)
    return grad_input, grad_value


def _index_fill_forward(inp, dim, index, value):
    # Entry for both `index_fill.int_Scalar` and `index_fill.int_Tensor`: the
    # dispatcher routes by value type, so a 0-dimensional tensor value arrives
    # as a Tensor and a plain number as a Python scalar.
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
        if _use_index_fill_lookup(inp, dim, index, inplace=False):
            return _index_fill_lookup(
                out, inp, dim, index, value, value_is_tensor, False
            )
        with torch_device_fn.device(inp.device):
            _launch_copy(out, inp)
        return _index_fill_impl(out, dim, index, value, value_is_tensor)
    out = _native_clone(inp)
    return _index_fill_impl(out, dim, index, value, value_is_tensor)


def index_fill(inp, dim, index, value):
    # Entry for both `index_fill.int_Scalar` and `index_fill.int_Tensor`: the
    # dispatcher routes by value type, so a 0-dimensional tensor value arrives
    # as a Tensor and a plain number as a Python scalar.
    logger.debug("GEMS INDEX_FILL")
    if torch.is_grad_enabled() and (
        inp.requires_grad or (isinstance(value, torch.Tensor) and value.requires_grad)
    ):
        return IndexFillOpFunction.apply(inp, dim, index, value)
    return _index_fill_forward(inp, dim, index, value)


def index_fill_(inp, dim, index, value):
    # Entry for both `index_fill_.int_Scalar` and `index_fill_.int_Tensor`.
    logger.debug("GEMS INDEX_FILL_")
    dim, index = _prepare_index(inp, dim, index)
    if isinstance(value, torch.Tensor):
        value_is_tensor, value = _prepare_tensor_value(inp, value)
    else:
        value_is_tensor = False
    if inp.is_contiguous() and _use_index_fill_lookup(inp, dim, index, inplace=True):
        return _index_fill_lookup(inp, inp, dim, index, value, value_is_tensor, True)
    return _index_fill_impl(inp, dim, index, value, value_is_tensor)
