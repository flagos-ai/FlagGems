import logging
import math
from collections import namedtuple

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libtuner, tl_extra_shim
from flag_gems.utils.limits import get_dtype_max

from ..utils.double_die import is_double_die_enabled
from ..utils.entry import libentry

logger = logging.getLogger(__name__)


def _cast_i64(inp):
    if inp.dtype == torch.int64:
        return inp.to(torch.int32), torch.int64
    return inp, None


@libentry()
@triton.jit
def _min_all_stage1_kernel(
    inp,
    mid,
    M,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < M
    max_value = get_dtype_max(inp.type.element_ty)
    inp_value = tl.load(inp + offset, mask=mask, other=max_value)
    tl.store(mid + pid, tl.min(inp_value))


@libentry()
@triton.jit
def _min_all_stage2_kernel(
    mid,
    out,
    MID_SIZE,
    BLOCK_MID: tl.constexpr,
):
    offset = tl.arange(0, BLOCK_MID)
    mask = offset < MID_SIZE
    max_value = get_dtype_max(mid.type.element_ty)
    mid_value = tl.load(mid + offset, mask=mask, other=max_value)
    tl.store(out, tl.min(mid_value))


def _min_all(inp: torch.Tensor) -> torch.Tensor:
    inp = inp.contiguous()
    M = inp.numel()
    block_size = triton.next_power_of_2(math.ceil(math.sqrt(M)))
    mid_size = triton.cdiv(M, block_size)
    block_mid = triton.next_power_of_2(mid_size)

    mid = torch.empty((mid_size,), dtype=inp.dtype, device=inp.device)
    out = torch.ops.lpu.empty_with_format(
        [],
        dtype=inp.dtype,
        device=inp.device,
        split_dim=None,
        die_affinity=0,
    )

    with torch_device_fn.device(inp.device):
        _min_all_stage1_kernel[(mid_size, 1, 1)](
            inp,
            mid,
            M,
            block_size,
            num_warps=1,
            num_stages=1,
        )
        _min_all_stage2_kernel[(1, 1, 1)](
            mid,
            out,
            mid_size,
            block_mid,
            num_warps=1,
            num_stages=1,
        )
    return out


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("naive_reduction"),
    key=["M", "N"],
)
@triton.jit
def min_kernel(
    inp,
    out_value,
    out_index,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    dtype = inp.type.element_ty
    if tl.constexpr(dtype.primitive_bitwidth < 32):
        acc_type = tl.float32 if tl.constexpr(dtype.is_floating()) else tl.int32
    else:
        acc_type = dtype
    max_value = get_dtype_max(dtype)
    result_value = tl.full([BLOCK_M], value=max_value, dtype=acc_type)
    result_index = tl.zeros([BLOCK_M], dtype=tl.int32)
    for i in range(0, N, BLOCK_N):
        n_offset = i + tl.arange(0, BLOCK_N)
        offset = m_offset[:, None] * N + n_offset[None, :]
        mask = (m_offset[:, None] < M) & (n_offset[None, :] < N)
        inp_ptrs = inp + offset
        inp_vals = tl.load(inp_ptrs, mask=mask, other=max_value)
        min_value = tl.min(inp_vals, axis=1)
        min_index = tl_extra_shim.argmin(inp_vals, axis=1)
        update_mask = min_value < result_value
        result_value = tl.where(update_mask, min_value, result_value)
        result_index = tl.where(update_mask, (i + min_index).to(tl.int32), result_index)
    mask1 = m_offset < M
    offset_index = m_offset
    out_value_ptrs = out_value + offset_index
    out_index_ptrs = out_index + offset_index

    tl.store(out_value_ptrs, result_value, mask=mask1)
    tl.store(out_index_ptrs, result_index, mask=mask1)


MinOut = namedtuple("min", ["values", "indices"])


def min(inp):
    logger.debug("GEMS_EVAS MIN")
    if torch.is_grad_enabled() and inp.requires_grad and inp.is_floating_point():
        return MinFunction.apply(inp)
    inp, orig_dtype = _cast_i64(inp)
    out = _min_all(inp)
    if orig_dtype is not None:
        out = out.to(orig_dtype)
    return out


def min_dim(inp, dim=None, keepdim=False):
    logger.debug("GEMS_EVAS MIN_DIM")
    if torch.is_grad_enabled() and inp.requires_grad and inp.is_floating_point():
        values, indices = MinDimFunction.apply(inp, dim, keepdim)
        return MinOut(values=values, indices=indices)
    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"

    shape = list(inp.shape)
    dim %= inp.ndim
    N = shape[dim]

    if keepdim:
        out_shape = list(shape)
        out_shape[dim] = 1
    else:
        out_shape = list(shape)
        del out_shape[dim]

    inp, orig_dtype = _cast_i64(inp)
    inp = dim_compress(inp, dim).contiguous()
    M = inp.numel() // N
    if is_double_die_enabled() and inp.ndim >= 2:
        out_split_dim = 1 if dim == 0 and keepdim else 0
        out_value = torch.ops.lpu.empty_with_format(
            out_shape,
            dtype=inp.dtype,
            device=inp.device,
            split_dim=out_split_dim,
        )
        out_index = torch.ops.lpu.empty_with_format(
            out_shape,
            dtype=torch.int32,
            device=inp.device,
            split_dim=out_split_dim,
        )
    else:
        out_value = torch.ops.lpu.empty_with_format(
            out_shape,
            dtype=inp.dtype,
            device=inp.device,
            split_dim=None,
            die_affinity=0,
        )
        out_index = torch.ops.lpu.empty_with_format(
            out_shape,
            dtype=torch.int32,
            device=inp.device,
            split_dim=None,
            die_affinity=0,
        )

    if M == 0:
        out_index = out_index.to(torch.int64)
        if orig_dtype is not None:
            out_value = out_value.to(orig_dtype)
        return MinOut(values=out_value, indices=out_index)

    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)
    with torch_device_fn.device(inp.device):
        min_kernel[grid](
            inp,
            out_value,
            out_index,
            M,
            N,
        )

    out_index = out_index.to(torch.int64)
    if orig_dtype is not None:
        out_value = out_value.to(orig_dtype)

    return MinOut(values=out_value, indices=out_index)


@libentry()
@triton.jit
def min_backward_global_count_kernel(
    inp,
    result,
    partials,
    n_elements,
    NUM_PROGRAMS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    min_value = tl.load(result)
    value_is_nan = min_value != min_value
    total = tl.zeros((1,), dtype=tl.int32)
    for start in range(pid * BLOCK_SIZE, n_elements, NUM_PROGRAMS * BLOCK_SIZE):
        offset = start + tl.arange(0, BLOCK_SIZE)
        mask = offset < n_elements
        value = tl.load(inp + offset, mask=mask, other=0)
        is_min = (value == min_value) | ((value != value) & value_is_nan)
        total += tl.sum((is_min & mask).to(tl.int32))
    tl.store(partials + pid, tl.sum(total, axis=0))


@libentry()
@triton.jit
def min_backward_global_fill_kernel(
    inp,
    grad_output,
    result,
    partials,
    out,
    n_elements,
    NUM_PARTIALS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    dtype = inp.type.element_ty
    min_value = tl.load(result)
    value_is_nan = min_value != min_value
    count = tl.sum(tl.load(partials + tl.arange(0, NUM_PARTIALS)), axis=0)
    scale = tl.load(grad_output).to(tl.float32) / count.to(tl.float32)
    for start in range(pid * BLOCK_SIZE, n_elements, tl.num_programs(0) * BLOCK_SIZE):
        offset = start + tl.arange(0, BLOCK_SIZE)
        mask = offset < n_elements
        value = tl.load(inp + offset, mask=mask, other=0)
        is_min = (value == min_value) | ((value != value) & value_is_nan)
        grad_input = tl.where(is_min, scale, 0.0)
        tl.store(out + offset, grad_input.to(dtype), mask=mask)


@libentry()
@triton.jit
def min_backward_dim_kernel(
    grad_output,
    indices,
    out,
    n_rows,
    N: tl.constexpr,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    n_tiles: tl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    k_tiles: tl.constexpr = (K + BLOCK_K - 1) // BLOCK_K

    pid = tl.program_id(0)
    tile_n = pid % n_tiles
    rest = pid // n_tiles
    tile_k = rest % k_tiles
    first_row = (rest // k_tiles) * ROWS

    dim_offset = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
    inner_offset = tile_k * BLOCK_K + tl.arange(0, BLOCK_K)
    dim_mask = dim_offset < N
    inner_mask = inner_offset < K
    store_mask = dim_mask[:, None] & inner_mask[None, :]

    for step in range(ROWS):
        row = first_row + step
        row_mask = row < n_rows
        reduced_offset = row * K + inner_offset
        load_mask = inner_mask & row_mask
        index = tl.load(indices + reduced_offset, mask=load_mask, other=-1)
        grad = tl.load(grad_output + reduced_offset, mask=load_mask, other=0).to(
            tl.float32
        )
        selected = (dim_offset[:, None] == index[None, :]) & dim_mask[:, None]
        zero = tl.zeros([BLOCK_N, BLOCK_K], dtype=tl.float32)
        grad_input = tl.where(selected, grad[None, :], zero)
        offset = row * (N * K) + dim_offset[:, None] * K + inner_offset[None, :]
        tl.store(
            out + offset,
            grad_input.to(out.dtype.element_ty),
            mask=store_mask & row_mask,
        )


_GLOBAL_PLAN_CACHE = {}
_DIM_PLAN_CACHE = {}
_PLAN_CACHE_LIMIT = 64


def _global_plan(n_elements):
    plan = _GLOBAL_PLAN_CACHE.get(n_elements)
    if plan is None:
        count_block = 4096
        count_grid = triton.next_power_of_2(triton.cdiv(n_elements, count_block))
        if count_grid > 1024:
            count_grid = 1024
        fill_block = 4096
        fill_grid = triton.cdiv(n_elements, fill_block)
        if fill_grid > 65535:
            fill_grid = 65535
        wide = n_elements >= 2147483648
        plan = (count_grid, count_block, fill_grid, fill_block, wide)
        if len(_GLOBAL_PLAN_CACHE) < _PLAN_CACHE_LIMIT:
            _GLOBAL_PLAN_CACHE[n_elements] = plan
    return plan


def _dim_plan(shape, dim):
    plan = _DIM_PLAN_CACHE.get((shape, dim))
    if plan is not None:
        return plan
    n_reduce = shape[dim]
    inner_size = 1
    for size in shape[dim + 1 :]:
        inner_size *= size
    outer_size = 1
    for size in shape[:dim]:
        outer_size *= size
    block_k = triton.next_power_of_2(inner_size)
    if block_k > 256:
        block_k = 256
    elems = 1024
    max_block_n = triton.next_power_of_2(n_reduce)
    block_n = elems // block_k
    if block_n > max_block_n:
        block_n = max_block_n
    if block_n < 1:
        block_n = 1
    rows = elems // (block_n * block_k)
    if rows < 1:
        rows = 1
    n_tiles = triton.cdiv(n_reduce, block_n)
    k_tiles = triton.cdiv(inner_size, block_k)
    while rows > 1 and triton.cdiv(outer_size, rows) * n_tiles * k_tiles < 64:
        rows //= 2
    grid = (triton.cdiv(outer_size, rows) * n_tiles * k_tiles,)
    plan = (grid, rows, block_n, block_k, outer_size, n_reduce, inner_size)
    if len(_DIM_PLAN_CACHE) < _PLAN_CACHE_LIMIT:
        _DIM_PLAN_CACHE[(shape, dim)] = plan
    return plan


def _min_backward_global(grad_output, inp, result):
    n_elements = inp.numel()
    out = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
    if n_elements == 0:
        return out
    source = inp if inp.is_contiguous() else inp.contiguous()
    grad = grad_output.contiguous().reshape(())
    res = result.contiguous().reshape(())
    count_grid, count_block, fill_grid, fill_block, _ = _global_plan(n_elements)
    partials = torch.empty(count_grid, dtype=torch.int32, device=inp.device)
    with torch_device_fn.device(inp.device):
        min_backward_global_count_kernel[(count_grid,)](
            source,
            res,
            partials,
            n_elements,
            NUM_PROGRAMS=count_grid,
            BLOCK_SIZE=count_block,
            num_warps=1,
            num_stages=1,
        )
        min_backward_global_fill_kernel[(fill_grid,)](
            source,
            grad,
            res,
            partials,
            out,
            n_elements,
            NUM_PARTIALS=count_grid,
            BLOCK_SIZE=fill_block,
            num_warps=1,
            num_stages=1,
        )
    return out


def _min_backward_dim(grad_output, inp, indices, dim):
    if dim < 0:
        dim += inp.ndim
    grid, rows, block_n, block_k, outer_size, n_reduce, inner_size = _dim_plan(
        inp.shape, dim
    )
    out = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
    if out.numel() == 0:
        return out
    grad = grad_output if grad_output.is_contiguous() else grad_output.contiguous()
    index = indices.to(torch.int32).contiguous()
    with torch_device_fn.device(inp.device):
        min_backward_dim_kernel[grid](
            grad,
            index,
            out,
            outer_size,
            n_reduce,
            inner_size,
            rows,
            block_n,
            block_k,
            num_warps=1,
            num_stages=1,
        )
    return out


class MinFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp):
        result = min(inp)
        ctx.save_for_backward(inp, result)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return None
        inp, result = ctx.saved_tensors
        return _min_backward_global(grad_output, inp, result)


class MinDimFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, dim, keepdim):
        values, indices = min_dim(inp, dim, keepdim)
        ctx.save_for_backward(inp, indices)
        ctx.dim = dim
        ctx.mark_non_differentiable(indices)
        return values, indices

    @staticmethod
    def backward(ctx, grad_values, grad_indices):
        if grad_values is None:
            return None, None, None
        inp, indices = ctx.saved_tensors
        return _min_backward_dim(grad_values, inp, indices, ctx.dim), None, None
