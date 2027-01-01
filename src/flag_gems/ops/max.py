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

import builtins
import logging
import math
from collections import namedtuple
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry, libtuner
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.limits import get_dtype_min

logger = logging.getLogger(__name__)


@triton.jit
def _maximum_with_nan(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _reduce_max_with_nan(x):
    if x.dtype.is_floating():
        if x.dtype.primitive_bitwidth < 32:
            x = x.to(tl.float32)
        return tl.reduce(x, 0, _maximum_with_nan)
    return tl.max(x, 0)


@libentry()
@triton.jit
def max_kernel_1(
    inp,
    mid,
    M,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    inp_ptrs = inp + offset
    mask = offset < M
    min_value = get_dtype_min(inp.type.element_ty)
    inp_val = tl.load(inp_ptrs, mask=mask, other=min_value)
    max_val = _reduce_max_with_nan(inp_val)
    mid_ptr = mid + pid
    tl.store(mid_ptr, max_val)


@libentry()
@triton.jit
def max_kernel_2(mid, out, mid_size, BLOCK_MID: tl.constexpr):
    offset = tl.arange(0, BLOCK_MID)
    mid_ptrs = mid + offset
    mask = offset < mid_size
    min_value = get_dtype_min(mid.type.element_ty)
    mid_val = tl.load(mid_ptrs, mask=mask, other=min_value)
    max_val = _reduce_max_with_nan(mid_val)
    tl.store(out, max_val)


def heur_block_n(args):
    return triton.next_power_of_2(args["N"])


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("naive_reduction"),
    key=["M", "N"],
)
@triton.jit
def max_kernel(
    inp,
    out_value,
    out_index,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # set offset
    pid_m = ext.program_id(0)
    m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    dtype = inp.type.element_ty
    acc_type = tl.float32 if dtype is tl.bfloat16 else dtype
    min_value = get_dtype_min(dtype)
    result_value = tl.full([BLOCK_M], value=min_value, dtype=acc_type)
    result_index = tl.zeros([BLOCK_M], dtype=tl.int64)
    for i in range(0, N, BLOCK_N):
        n_offset = i + tl.arange(0, BLOCK_N)
        offset = m_offset[:, None] * N + n_offset[None, :]
        # set mask
        mask = m_offset[:, None] < M and n_offset[None, :] < N
        inp_ptrs = inp + offset
        inp_vals = tl.load(inp_ptrs, mask=mask, other=min_value)
        max_value, max_index = tl.max(inp_vals, axis=1, return_indices=True)
        update_mask = max_value > result_value
        result_value = tl.where(update_mask, max_value, result_value)
        result_index = tl.where(update_mask, i + max_index, result_index)
    mask1 = m_offset < M
    offset_index = m_offset
    out_value_ptrs = out_value + offset_index
    out_index_ptrs = out_index + offset_index

    tl.store(out_value_ptrs, result_value, mask=mask1)
    tl.store(out_index_ptrs, result_index, mask=mask1)


def max(inp):
    if torch.is_grad_enabled() and inp.requires_grad:
        return MaxFunction.apply(inp)
    logger.debug("GEMS MAX")
    inp = inp.contiguous()
    M = inp.numel()
    if M == 0:
        raise RuntimeError("max(): expected a non-empty input")
    if runtime.device.vendor_name == "nvidia" and M <= 4096:
        out = torch.empty([], dtype=inp.dtype, device=inp.device)
        with torch_device_fn.device(inp.device):
            max_kernel_1[(1,)](inp, out, M, triton.next_power_of_2(M))
        return out
    block_size = triton.next_power_of_2(math.ceil(math.sqrt(M)))
    mid_size = triton.cdiv(M, block_size)
    block_mid = triton.next_power_of_2(mid_size)

    dtype = inp.dtype
    mid = torch.empty((mid_size,), dtype=dtype, device=inp.device)
    out = torch.empty([], dtype=dtype, device=inp.device)

    with torch_device_fn.device(inp.device):
        max_kernel_1[(mid_size, 1, 1)](inp, mid, M, block_size)
        max_kernel_2[(1, 1, 1)](mid, out, mid_size, block_mid)
    return out


@triton.jit
def _select_extreme(value, index, other, other_index):
    earlier = index < other_index
    choose = (value > other) | ((value == other) & earlier)
    if value.dtype.is_floating():
        a_nan = value != value
        b_nan = other != other
        choose = (choose & ~b_nan) | (a_nan & (~b_nan | earlier))
    return tl.where(choose, value, other), tl.where(choose, index, other_index)


@triton.jit
def _dense_extreme(
    X,
    Values,
    Indices,
    N: tl.constexpr,
    INNER: tl.constexpr,
    TILES: tl.constexpr,
    BI: tl.constexpr,
    BR: tl.constexpr,
    WIDE: tl.constexpr,
    CHUNK: tl.constexpr,
):
    pid = tl.program_id(0)
    outer = pid // TILES
    col = (pid % TILES) * BI + tl.arange(0, BI)
    if WIDE:
        outer = outer.to(tl.int64)
    part = tl.program_id(1)
    r = tl.arange(0, BR)
    sentinel = get_dtype_min(X.dtype.element_ty)
    dtype: tl.constexpr = X.dtype.element_ty
    acc: tl.constexpr = (
        tl.float32 if dtype == tl.bfloat16 or dtype == tl.float16 else dtype
    )
    best = tl.full((BR, BI), sentinel, acc)
    arg = tl.full((BR, BI), N, tl.int32)
    for start in range(part * CHUNK, tl.minimum(N, (part + 1) * CHUNK), BR):
        idx = start + r
        mask = (idx[:, None] < N) & (col[None, :] < INNER)
        val = tl.load(
            X + (outer * N + idx[:, None]) * INNER + col[None, :], mask, sentinel
        ).to(acc)
        best, arg = _select_extreme(
            best, arg, val, tl.broadcast_to(idx[:, None], (BR, BI))
        )
    value, index = tl.reduce((best, arg), 0, _select_extreme)
    dst = (outer * tl.num_programs(1) + part) * INNER + col
    tl.store(Values + dst, value, col < INNER)
    tl.store(Indices + dst, index, col < INNER)


@triton.jit
def _merge_extremes(
    PartValues,
    PartIndices,
    Values,
    Indices,
    PARTS: tl.constexpr,
    INNER: tl.constexpr,
    TILES: tl.constexpr,
    BI: tl.constexpr,
    BP: tl.constexpr,
):
    pid = tl.program_id(0)
    outer = (pid // TILES).to(tl.int64)
    col = (pid % TILES) * BI + tl.arange(0, BI)
    parts = tl.arange(0, BP)
    src = (outer * PARTS + parts[:, None]) * INNER + col[None, :]
    mask = (col[None, :] < INNER) & (parts[:, None] < PARTS)
    v = tl.load(PartValues + src, mask, get_dtype_min(PartValues.dtype.element_ty))
    if v.dtype == tl.float16 or v.dtype == tl.bfloat16:
        v = v.to(tl.float32)
    i = tl.load(PartIndices + src, mask, 2147483647)
    value, index = tl.reduce((v, i), 0, _select_extreme)
    tl.store(Values + outer * INNER + col, value, col < INNER)
    tl.store(Indices + outer * INNER + col, index, col < INNER)


@triton.jit
def _dense_extreme_rows(
    X,
    Values,
    Indices,
    M,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    WIDE: tl.constexpr,
):
    pid = tl.program_id(0)
    if WIDE:
        pid = pid.to(tl.int64)
    row = pid * BM + tl.arange(0, BM)
    col = tl.arange(0, BN)
    sentinel = get_dtype_min(X.dtype.element_ty)
    values = tl.load(
        X + row[:, None] * N + col[None, :],
        (row[:, None] < M) & (col[None, :] < N),
        sentinel,
    )
    if values.dtype == tl.float16 or values.dtype == tl.bfloat16:
        values = values.to(tl.float32)
    reduced, index = tl.reduce(
        (values, tl.broadcast_to(col[None, :], (BM, BN))), 1, _select_extreme
    )
    tl.store(Values + row, reduced, row < M)
    tl.store(Indices + row, index, row < M)


def max_dim(inp, dim=None, keepdim=False):
    if torch.is_grad_enabled() and inp.requires_grad:
        values, indices = MaxDimFunction.apply(inp, dim, keepdim)
        return MaxOut(values, indices)
    logger.debug("GEMS MAX_DIM")
    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
    shape = list(inp.shape)
    dim = dim % inp.ndim
    if (
        runtime.device.vendor_name == "nvidia"
        and inp.is_contiguous()
        and not inp.is_neg()
        and not inp.is_complex()
        and 0 < shape[dim] < 2**31
    ):
        n = shape[dim]
        inner = math.prod(shape[dim + 1 :])
        outer = math.prod(shape[:dim])
        shape[dim] = 1
        values = torch.empty(shape, dtype=inp.dtype, device=inp.device)
        indices = torch.empty(shape, dtype=torch.int64, device=inp.device)
        if values.numel():
            wide = inp.numel() >= 2**31
            with torch_device_fn.device(inp.device):
                if inner == 1 and n <= 8192:
                    bn = triton.next_power_of_2(n)
                    bm = builtins.max(1, builtins.min(32, 1024 // bn))
                    _dense_extreme_rows[(triton.cdiv(outer, bm),)](
                        inp,
                        values,
                        indices,
                        outer,
                        n,
                        bm,
                        bn,
                        wide,
                        num_warps=4,
                    )
                else:
                    bi = builtins.min(64, triton.next_power_of_2(inner))
                    tiles = triton.cdiv(inner, bi)
                    chunk = triton.next_power_of_2(n)
                    if n >= 1024 and (inner > 1 or outer * tiles < 256):
                        target = builtins.max(1, triton.cdiv(512, outer * tiles))
                        chunk = triton.next_power_of_2(
                            builtins.max(128, triton.cdiv(n, target))
                        )
                    parts = triton.cdiv(n, chunk)
                    br = builtins.min(chunk, builtins.max(32, 4096 // bi))
                    part_values, part_indices = values, indices
                    if parts > 1:
                        part_values = torch.empty(
                            (outer, parts, inner), dtype=inp.dtype, device=inp.device
                        )
                        part_indices = torch.empty(
                            (outer, parts, inner), dtype=torch.int32, device=inp.device
                        )
                    _dense_extreme[(outer * tiles, parts)](
                        inp,
                        part_values,
                        part_indices,
                        n,
                        inner,
                        tiles,
                        bi,
                        br,
                        wide,
                        chunk,
                        num_warps=4,
                    )
                    if parts > 1:
                        _merge_extremes[(outer * tiles,)](
                            part_values,
                            part_indices,
                            values,
                            indices,
                            parts,
                            inner,
                            tiles,
                            bi,
                            triton.next_power_of_2(parts),
                            num_warps=4,
                        )
        if not keepdim:
            values, indices = values.squeeze(dim), indices.squeeze(dim)
        return MaxOut(values, indices)
    inp = dim_compress(inp, dim)
    N = shape[dim]
    shape[dim] = 1
    M = inp.numel() // N

    out_value = torch.empty(shape, dtype=inp.dtype, device=inp.device)
    out_index = torch.empty(shape, dtype=torch.int64, device=inp.device)

    if not keepdim:
        out_value = torch.squeeze(out_value, dim)
        out_index = torch.squeeze(out_index, dim)

    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)
    with torch_device_fn.device(inp.device):
        max_kernel[grid](inp, out_value, out_index, M, N)
    Max_out = namedtuple("max", ["values", "indices"])
    out = Max_out(values=out_value, indices=out_index)
    return out


MaxOut = namedtuple("max", ["values", "indices"])


class MaxFunction(torch.autograd.Function):
    """Autograd wrapper for ``torch.max(inp)``.

    The Triton backward is first-order and does not build a graph for a
    further derivative with respect to the incoming gradient.

    ATen's global ``max`` derivative is the C++ helper
    ``evenly_distribute_backward``; it is not a registered ATen operator, so the
    only way to route this backward through a Triton kernel is to carry the
    formula on the Python entry point. ``forward`` keeps the existing reduction
    kernels, and ``backward`` runs :func:`evenly_distribute_backward`.
    """

    @staticmethod
    def forward(ctx, inp):
        inp = inp.contiguous()
        out = max(inp)
        ctx.save_for_backward(inp, out)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None
        inp, result = ctx.saved_tensors
        return evenly_distribute_backward(grad_output, inp, result)


class MaxDimFunction(torch.autograd.Function):
    """Autograd wrapper for ``torch.max(inp, dim, keepdim)``.

    The Triton backward is first-order and does not build a double-backward graph.

    ``indices`` is an integer output and is marked non-differentiable, matching
    the native contract. ``backward`` scatters the values gradient onto the
    argmax positions saved by this forward pass, which is ATen's
    ``max_backward`` formula.
    """

    @staticmethod
    def forward(ctx, inp, dim, keepdim):
        inp = inp.contiguous()
        values, indices = max_dim(inp, dim, keepdim)
        ctx.save_for_backward(inp, values, indices)
        ctx.dim = dim % inp.ndim
        ctx.mark_non_differentiable(indices)
        return values, indices

    @staticmethod
    def backward(ctx, grad_values, grad_indices):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        inp, values, indices = ctx.saved_tensors
        return max_backward(grad_values, inp, values, indices, ctx.dim), None, None


# Tiling used by the gradient of ``torch.max(input, dim)``: one program owns a
# ``_TILE_COLUMNS_MAX``-wide column tile of the contiguously written output slab
# and up to ``_TILE_LANES // _TILE_COLUMNS_MAX`` rows of the reduced axis. The
# split of the reduced axis is capped so the grid stays near
# ``_BACKWARD_TARGET_PROGRAMS`` programs, which is enough to fill the device
# without turning large cases into one-program-per-element launches.
_TILE_COLUMNS_MAX = 1024
_TILE_LANES = 1024
_BACKWARD_TARGET_PROGRAMS = 528

# The two-launch full-reduction path reduces all per-block counts inside one
# tile in the second kernel; beyond this many blocks it switches to the atomic
# count counter so the per-program partial load never becomes quadratic.
_MAX_PARTIALS = 4096


@libentry()
@triton.jit
def max_backward_lastdim_kernel(
    grad_ptr,
    index_ptr,
    out_ptr,
    rows,
    N,
    BLOCK: tl.constexpr,
):
    """Write the whole gradient slab for a reduction over the innermost dim.

    Program ``(pid_row, pid_col)`` walks grid-strided rows and ``BLOCK``-wide
    slices along the reduced axis, writing ``grad[row]`` at ``indices[row]``
    and zero elsewhere so the output is produced in a single pass.
    """
    pid_row = ext.program_id(0).to(tl.int64)
    num_pid_row = tl.num_programs(0).to(tl.int64)
    pid_col = ext.program_id(1).to(tl.int64)
    num_pid_col = tl.num_programs(1).to(tl.int64)
    for row in range(pid_row, rows, num_pid_row):
        grad = tl.load(grad_ptr + row)
        index = tl.load(index_ptr + row)
        zero = tl.zeros_like(grad)
        for col_start in range(pid_col * BLOCK, N, num_pid_col * BLOCK):
            offsets = col_start + tl.arange(0, BLOCK)
            mask = offsets < N
            value = tl.where(offsets == index, grad, zero)
            tl.store(out_ptr + row * N + offsets, value, mask=mask)


@libentry()
@triton.jit
def max_backward_tile_kernel(
    grad_ptr,
    index_ptr,
    out_ptr,
    outer_size,
    reduction,
    inner,
    chunk,
    BJ: tl.constexpr,
    BR: tl.constexpr,
):
    """Write the whole gradient slab when the reduced dim is interior.

    One program owns ``BJ`` columns of the ``outer`` plane and the ``chunk``-long
    slice of the reduced axis starting at ``pid_r * chunk``. The int64 argmax
    index and the upstream gradient are loaded once and reused across the loop,
    so index traffic stays at ``outer * inner`` elements instead of being re-read
    for every reduction step.
    """
    pid_outer = ext.program_id(0).to(tl.int64)
    num_pid_outer = tl.num_programs(0).to(tl.int64)
    pid_j_start = ext.program_id(1).to(tl.int64)
    num_pid_j = tl.num_programs(1).to(tl.int64)
    pid_r_start = ext.program_id(2).to(tl.int64)
    num_pid_r = tl.num_programs(2).to(tl.int64)
    tiles = (inner + BJ - 1) // BJ
    splits = (reduction + chunk - 1) // chunk

    for outer in range(pid_outer, outer_size, num_pid_outer):
        for pid_j in range(pid_j_start, tiles, num_pid_j):
            column = pid_j * BJ + tl.arange(0, BJ)
            column_mask = column < inner
            flat = outer * inner + column
            index = tl.load(index_ptr + flat, mask=column_mask, other=-1)
            grad = tl.load(grad_ptr + flat, mask=column_mask, other=0.0)
            zero = tl.zeros_like(grad)
            base = out_ptr + outer * (reduction * inner) + column
            for pid_r in range(pid_r_start, splits, num_pid_r):
                start = pid_r * chunk
                for offset_r in range(start, start + chunk, BR):
                    rows = offset_r + tl.arange(0, BR)
                    row_mask = rows < reduction
                    hit = (rows[:, None] == index[None, :]) & row_mask[:, None]
                    value = tl.where(hit, grad[None, :], zero[None, :])
                    tl.store(
                        base + rows[:, None] * inner,
                        value,
                        mask=row_mask[:, None] & column_mask[None, :],
                    )


@libentry()
@triton.jit
def evenly_distribute_count_kernel(
    inp_ptr,
    result_ptr,
    count_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = ext.program_id(0).to(tl.int64)
    num_programs = tl.num_programs(0).to(tl.int64)
    result = tl.load(result_ptr)
    result_cmp = result.to(tl.float32) if result.dtype == tl.bfloat16 else result
    nan_result = result_cmp != result_cmp
    for start in range(pid * BLOCK, n_elements, num_programs * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        values = tl.load(inp_ptr + offsets, mask=mask, other=0.0)
        values_cmp = values.to(tl.float32) if values.dtype == tl.bfloat16 else values
        hits = (
            (values_cmp == result_cmp) | ((values_cmp != values_cmp) & nan_result)
        ) & mask
        tl.atomic_add(count_ptr, tl.sum(hits.to(tl.int32), axis=0))


@libentry()
@triton.jit
def evenly_distribute_fill_kernel(
    inp_ptr,
    grad_ptr,
    result_ptr,
    count_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = ext.program_id(0).to(tl.int64)
    num_programs = tl.num_programs(0).to(tl.int64)
    result = tl.load(result_ptr)
    result_cmp = result.to(tl.float32) if result.dtype == tl.bfloat16 else result
    nan_result = result_cmp != result_cmp
    scaled = _even_share(tl.load(grad_ptr), tl.load(count_ptr), out_ptr)
    zero = tl.zeros_like(scaled)
    for start in range(pid * BLOCK, n_elements, num_programs * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        values = tl.load(inp_ptr + offsets, mask=mask, other=0.0)
        values_cmp = values.to(tl.float32) if values.dtype == tl.bfloat16 else values
        match = (
            (values_cmp == result_cmp) | ((values_cmp != values_cmp) & nan_result)
        ) & mask
        tl.store(
            out_ptr + offsets,
            tl.where(match, scaled, zero).to(out_ptr.dtype.element_ty),
            mask=mask,
        )


@triton.jit
def _even_share(grad, count, out_ptr):
    """``grad_output / count`` computed in a wide enough accumulator.

    The quotient of an even split is evaluated in float32 for the 16-bit and
    32-bit dtypes and in float64 for a float64 input, so the result never loses
    precision relative to the element type it is stored as.
    """
    acc_type = tl.float64 if out_ptr.dtype.element_ty is tl.float64 else tl.float32
    return grad.to(acc_type) / count.to(acc_type)


@libentry()
@triton.jit
def evenly_distribute_slab_kernel(
    inp_ptr,
    grad_ptr,
    result_ptr,
    partial_ptr,
    out_ptr,
    n_elements,
    n_partials,
    BLOCK: tl.constexpr,
):
    """First pass that both counts the maxima and writes the gradient slab.

    Each program stores its own match count and the offset of its first match
    (plain ``tl.store``, no atomics and no zero-initialized counter), and writes
    the *unscaled* upstream gradient at the matching positions. The second pass
    therefore never has to read ``inp`` again for the (overwhelmingly common)
    single-match block.
    """
    pid = ext.program_id(0)
    offsets = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    result = tl.load(result_ptr)
    result_cmp = result.to(tl.float32) if result.dtype == tl.bfloat16 else result
    nan_result = result_cmp != result_cmp
    values = tl.load(inp_ptr + offsets, mask=mask, other=0.0)
    values_cmp = values.to(tl.float32) if values.dtype == tl.bfloat16 else values
    hits = (
        (values_cmp == result_cmp) | ((values_cmp != values_cmp) & nan_result)
    ) & mask
    tl.store(partial_ptr + pid, tl.sum(hits.to(tl.int32), axis=0))
    tl.store(
        partial_ptr + n_partials + pid,
        tl.min(tl.where(hits, offsets, n_elements), axis=0),
    )
    grad = tl.load(grad_ptr)
    tl.store(
        out_ptr + offsets,
        tl.where(hits, grad, tl.zeros_like(grad)),
        mask=mask,
    )


@libentry()
@triton.jit
def evenly_distribute_scale_kernel(
    inp_ptr,
    grad_ptr,
    result_ptr,
    partial_ptr,
    out_ptr,
    n_elements,
    n_partials,
    BLOCK: tl.constexpr,
    BLOCK_PARTIALS: tl.constexpr,
):
    """Second pass: replace the matches with ``grad_output / count``.

    A block that holds exactly one match is fixed by a single scalar store using
    the offset recorded by the first pass. A block with several matches is
    rescanned, so every tie pattern stays correct.
    """
    pid = ext.program_id(0)
    partials = tl.arange(0, BLOCK_PARTIALS)
    partial_mask = partials < n_partials
    count = tl.sum(tl.load(partial_ptr + partials, mask=partial_mask, other=0), axis=0)
    scaled = _even_share(tl.load(grad_ptr), count, out_ptr)
    local = tl.load(partial_ptr + pid)
    if local == 1:
        target = tl.load(partial_ptr + n_partials + pid)
        tl.store(out_ptr + target, scaled.to(out_ptr.dtype.element_ty))
    elif local > 1:
        result = tl.load(result_ptr)
        result_cmp = result.to(tl.float32) if result.dtype == tl.bfloat16 else result
        nan_result = result_cmp != result_cmp
        offsets = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        values = tl.load(inp_ptr + offsets, mask=mask, other=0.0)
        values_cmp = values.to(tl.float32) if values.dtype == tl.bfloat16 else values
        match = (
            (values_cmp == result_cmp) | ((values_cmp != values_cmp) & nan_result)
        ) & mask
        tl.store(
            out_ptr + offsets,
            tl.where(match, scaled, tl.zeros_like(scaled)).to(out_ptr.dtype.element_ty),
            mask=mask,
        )


def _device_context(device):
    """Guard for ``device``, skipped when it is already the active device.

    The autograd engine has selected the input's device before it calls
    ``backward``, and launching on the active device needs no guard. Entering one
    unconditionally costs more than the kernel launch itself for small inputs, so
    it is only taken when the tensor really lives on another device.
    """
    index = device.index
    lookup = getattr(torch_device_fn, "current_device", None)
    if index is None or lookup is None:
        return nullcontext()
    return nullcontext() if lookup() == index else torch_device_fn.device(device)


def _bit_length(value):
    """``int.bit_length`` for a non-negative value, without the builtin name."""
    return value.bit_length() if value > 0 else 0


def _backward_geometry(inp, dim):
    """Return ``(outer, reduction, inner)`` of ``dim`` in ``inp``'s layout."""
    ndim = inp.ndim
    dim = dim + ndim if dim < 0 else dim
    assert 0 <= dim < ndim, f"Invalid dim {dim} for a {ndim}-D tensor"
    shape = inp.shape
    outer = math.prod(shape[:dim])
    reduction = shape[dim]
    inner = math.prod(shape[dim + 1 :])
    return outer, reduction, inner


def max_backward(grad_output, self, result, indices=None, dim=None):
    """Gradient of torch.max, with saved indices for the dim overload.

    ``grad_output`` holds the upstream gradient of the values output (already
    squeezed when the forward used ``keepdim=True``) and ``indices`` holds the
    int64 argmax positions saved by the forward pass. The whole gradient slab is
    written by one kernel, which is exactly ATen's
    ``zeros_like(self).scatter_(dim, indices, grad_output)``: ties follow the
    single index the forward selected, negative ``dim`` is normalized, and
    ``result`` belongs to the ATen signature but the backward math never needs
    it. Non-contiguous ``self`` is fine because only its geometry is used and the
    result is freshly allocated in the standard layout.
    """
    if dim is None:
        return evenly_distribute_backward(grad_output, self, result)
    if indices is None:
        raise ValueError("max_backward requires indices when dim is specified")
    logger.debug("GEMS MAX_BACKWARD")
    outer, reduction, inner = _backward_geometry(self, dim)
    dim = dim + self.ndim if dim < 0 else dim
    grad = grad_output.contiguous()
    index = indices.contiguous()
    out = torch.empty(self.shape, dtype=self.dtype, device=self.device)
    if out.numel() == 0:
        return out
    with _device_context(self.device):
        if inner == 1:
            rows = outer * inner
            block = triton.next_power_of_2(reduction)
            if block > 1024:
                block = 1024
            col_blocks = triton.cdiv(reduction, block)
            grid_y = col_blocks if col_blocks <= 65535 else 65535
            grid_y = grid_y if grid_y >= 1 else 1
            max_gx = 65535 // grid_y
            grid_x = rows if rows <= max_gx else max_gx
            grid_x = grid_x if grid_x >= 1 else 1
            grid = (grid_x, grid_y)
            max_backward_lastdim_kernel[grid](grad, index, out, rows, reduction, block)
        else:
            columns = 1 << _bit_length(inner - 1)
            if columns > _TILE_COLUMNS_MAX:
                columns = _TILE_COLUMNS_MAX
            lanes = _TILE_LANES // columns
            lanes = lanes if lanes > 1 else 1
            tiles = triton.cdiv(inner, columns)
            budget = _BACKWARD_TARGET_PROGRAMS // (tiles * outer)
            budget = budget if budget > 1 else 1
            splits = triton.cdiv(reduction, lanes)
            splits = splits if splits < budget else budget
            chunk = triton.cdiv(reduction, splits)
            splits = triton.cdiv(reduction, chunk)
            grid_splits = splits if splits <= 65535 else 65535
            grid_splits = grid_splits if grid_splits >= 1 else 1
            rem_grid = 65535 // grid_splits
            grid_tiles = tiles if tiles <= rem_grid else rem_grid
            grid_tiles = grid_tiles if grid_tiles >= 1 else 1
            max_outer = 65535 // (grid_tiles * grid_splits)
            grid_outer = outer if outer <= max_outer else max_outer
            grid_outer = grid_outer if grid_outer >= 1 else 1
            max_backward_tile_kernel[(grid_outer, grid_tiles, grid_splits)](
                grad,
                index,
                out,
                outer,
                reduction,
                inner,
                chunk,
                columns,
                lanes,
            )
    return out


def evenly_distribute_backward(grad_output, self, result):
    """Gradient of a full reduction such as ``torch.max(self)``.

    Every position holding the maximum receives an equal share of the upstream
    gradient; tie positions and (when the maximum is NaN) every NaN are matched
    with ATen's ``(self == result) | (self.isnan() & result.isnan())`` predicate,
    so the count is exactly the number of matched elements.

    The default two-launch path writes the gradient slab while it counts, so
    ``self`` is read once. For an input so large that the per-block partial
    counts would not fit the second kernel's single-tile reduction, the same
    formula runs as a zero-initialized atomic count followed by a plain fill.
    """
    logger.debug("GEMS EVENLY_DISTRIBUTE_BACKWARD")
    inp = self.contiguous()
    n_elements = inp.numel()
    out = torch.empty_like(inp)
    if n_elements == 0:
        return out
    grad = grad_output.contiguous().reshape(())
    value = result.contiguous().reshape(())
    block = 2048
    n_partials = triton.cdiv(n_elements, block)
    with _device_context(inp.device):
        if n_partials <= _MAX_PARTIALS:
            block_partials = triton.next_power_of_2(n_partials)
            partial = torch.empty(2 * n_partials, dtype=torch.int32, device=inp.device)
            grid = (n_partials,)
            evenly_distribute_slab_kernel[grid](
                inp, grad, value, partial, out, n_elements, n_partials, block
            )
            evenly_distribute_scale_kernel[grid](
                inp,
                grad,
                value,
                partial,
                out,
                n_elements,
                n_partials,
                block,
                block_partials,
            )
        else:
            count_dtype = torch.int64 if n_elements > 2147483647 else torch.int32
            count = torch.zeros([], dtype=count_dtype, device=inp.device)
            capped_grid = n_partials if n_partials <= 65535 else 65535
            grid = (capped_grid,)
            evenly_distribute_count_kernel[grid](inp, value, count, n_elements, block)
            evenly_distribute_fill_kernel[grid](
                inp, grad, value, count, out, n_elements, block
            )
    return out
