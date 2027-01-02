import logging
import math
from collections import namedtuple

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libtuner, tl_extra_shim
from flag_gems.utils.limits import get_dtype_min

from ..utils.double_die import is_double_die_enabled
from ..utils.entry import libentry

logger = logging.getLogger(__name__)


def _cast_i64(inp):
    if inp.dtype == torch.int64:
        return inp.to(torch.int32), torch.int64
    return inp, None


@libentry()
@triton.jit
def _max_all_stage1_kernel(
    inp,
    mid,
    M,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < M
    min_value = get_dtype_min(inp.type.element_ty)
    inp_value = tl.load(inp + offset, mask=mask, other=min_value)
    tl.store(mid + pid, tl.max(inp_value))


@libentry()
@triton.jit
def _max_all_stage2_kernel(
    mid,
    out,
    MID_SIZE,
    BLOCK_MID: tl.constexpr,
):
    offset = tl.arange(0, BLOCK_MID)
    mask = offset < MID_SIZE
    min_value = get_dtype_min(mid.type.element_ty)
    mid_value = tl.load(mid + offset, mask=mask, other=min_value)
    tl.store(out, tl.max(mid_value))


def _max_all(inp: torch.Tensor) -> torch.Tensor:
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
        _max_all_stage1_kernel[(mid_size, 1, 1)](
            inp,
            mid,
            M,
            block_size,
            num_warps=1,
            num_stages=1,
        )
        _max_all_stage2_kernel[(1, 1, 1)](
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
def max_kernel(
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
    min_value = get_dtype_min(dtype)
    result_value = tl.full([BLOCK_M], value=min_value, dtype=acc_type)
    result_index = tl.zeros([BLOCK_M], dtype=tl.int32)
    for i in range(0, N, BLOCK_N):
        n_offset = i + tl.arange(0, BLOCK_N)
        offset = m_offset[:, None] * N + n_offset[None, :]
        mask = (m_offset[:, None] < M) & (n_offset[None, :] < N)
        inp_ptrs = inp + offset
        inp_vals = tl.load(inp_ptrs, mask=mask, other=min_value)
        max_value = tl.max(inp_vals, axis=1)
        max_index = tl_extra_shim.argmax(inp_vals, axis=1)
        update_mask = max_value > result_value
        result_value = tl.where(update_mask, max_value, result_value)
        result_index = tl.where(update_mask, (i + max_index).to(tl.int32), result_index)
    mask1 = m_offset < M
    offset_index = m_offset
    out_value_ptrs = out_value + offset_index
    out_index_ptrs = out_index + offset_index
    tl.store(out_value_ptrs, result_value, mask=mask1)
    tl.store(out_index_ptrs, result_index, mask=mask1)


MaxOut = namedtuple("max", ["values", "indices"])


def max(inp):
    logger.debug("GEMS_EVAS MAX")
    if torch.is_grad_enabled() and inp.requires_grad and inp.is_floating_point():
        return MaxFunction.apply(inp)
    inp, orig_dtype = _cast_i64(inp)
    out = _max_all(inp)
    if orig_dtype is not None:
        out = out.to(orig_dtype)
    return out


def max_dim(inp, dim=None, keepdim=False):
    logger.debug("GEMS_EVAS MAX_DIM")
    if torch.is_grad_enabled() and inp.requires_grad and inp.is_floating_point():
        values, indices = MaxDimFunction.apply(inp, dim, keepdim)
        return MaxOut(values=values, indices=indices)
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
        return MaxOut(values=out_value, indices=out_index)

    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)
    with torch_device_fn.device(inp.device):
        max_kernel[grid](
            inp,
            out_value,
            out_index,
            M,
            N,
        )

    out_index = out_index.to(torch.int64)
    if orig_dtype is not None:
        out_value = out_value.to(orig_dtype)

    return MaxOut(values=out_value, indices=out_index)


@libentry()
@triton.jit
def _evas_max_backward_lastdim_kernel(
    grad_ptr,
    index_ptr,
    out_ptr,
    N,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N
    grad = tl.load(grad_ptr + row).to(tl.float32)
    index = tl.load(index_ptr + row)
    value = tl.where(offsets == index, grad, 0.0)
    tl.store(out_ptr + row * N + offsets, value.to(out_ptr.dtype.element_ty), mask=mask)


@libentry()
@triton.jit
def _evas_max_backward_tile_kernel(
    grad_ptr,
    index_ptr,
    out_ptr,
    reduction,
    inner,
    chunk,
    BJ: tl.constexpr,
    BR: tl.constexpr,
):
    outer = tl.program_id(0)
    pid_j = tl.program_id(1)
    pid_r = tl.program_id(2)
    column = pid_j * BJ + tl.arange(0, BJ)
    column_mask = column < inner
    flat = outer * inner + column
    index = tl.load(index_ptr + flat, mask=column_mask, other=-1)
    grad = tl.load(grad_ptr + flat, mask=column_mask, other=0.0).to(tl.float32)
    zero = tl.zeros([BR, BJ], dtype=tl.float32)
    base = out_ptr + outer * (reduction * inner) + column
    start = pid_r * chunk
    for offset_r in range(start, start + chunk, BR):
        rows = offset_r + tl.arange(0, BR)
        row_mask = rows < reduction
        hit = (rows[:, None] == index[None, :]) & row_mask[:, None]
        value = tl.where(hit, grad[None, :], zero)
        tl.store(
            base + rows[:, None] * inner,
            value.to(out_ptr.dtype.element_ty),
            mask=row_mask[:, None] & column_mask[None, :],
        )


@libentry()
@triton.jit
def _evas_evenly_distribute_count_kernel(
    inp_ptr,
    result_ptr,
    partials_ptr,
    n_elements,
    NUM_PROGRAMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    result = tl.load(result_ptr)
    nan_result = result != result
    total = tl.zeros((1,), dtype=tl.int32)
    for start in range(pid * BLOCK, n_elements, NUM_PROGRAMS * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        values = tl.load(inp_ptr + offsets, mask=mask, other=0.0)
        hits = ((values == result) | ((values != values) & nan_result)) & mask
        total += tl.sum(hits.to(tl.int32), axis=0)
    tl.store(partials_ptr + pid, tl.sum(total, axis=0))


@libentry()
@triton.jit
def _evas_evenly_distribute_fill_kernel(
    inp_ptr,
    grad_ptr,
    result_ptr,
    partials_ptr,
    out_ptr,
    n_elements,
    NUM_PARTIALS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    result = tl.load(result_ptr)
    nan_result = result != result
    count = tl.sum(tl.load(partials_ptr + tl.arange(0, NUM_PARTIALS)), axis=0)
    scaled = tl.load(grad_ptr).to(tl.float32) / count.to(tl.float32)
    for start in range(pid * BLOCK, n_elements, tl.num_programs(0) * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        values = tl.load(inp_ptr + offsets, mask=mask, other=0.0)
        match = ((values == result) | ((values != values) & nan_result)) & mask
        tl.store(
            out_ptr + offsets,
            tl.where(match, scaled, 0.0).to(out_ptr.dtype.element_ty),
            mask=mask,
        )


def _backward_geometry(inp, dim):
    ndim = inp.ndim
    dim = dim + ndim if dim < 0 else dim
    assert 0 <= dim < ndim, f"Invalid dim {dim} for a {ndim}-D tensor"
    shape = inp.shape
    outer = math.prod(shape[:dim])
    reduction = shape[dim]
    inner = math.prod(shape[dim + 1 :])
    return outer, reduction, inner


def max_backward(grad_output, self, result, indices, dim):
    logger.debug("GEMS_EVAS MAX_BACKWARD")
    outer, reduction, inner = _backward_geometry(self, dim)
    grad = grad_output.contiguous()
    index = indices.to(torch.int32).contiguous()
    out = torch.empty(self.shape, dtype=self.dtype, device=self.device)
    if out.numel() == 0:
        return out
    with torch_device_fn.device(self.device):
        if inner == 1:
            block = triton.next_power_of_2(reduction)
            if block > 1024:
                block = 1024
            grid = (outer, triton.cdiv(reduction, block))
            _evas_max_backward_lastdim_kernel[grid](
                grad,
                index,
                out,
                reduction,
                block,
                num_warps=1,
                num_stages=1,
            )
        else:
            columns = triton.next_power_of_2(inner)
            if columns > 256:
                columns = 256
            lanes = 512 // columns
            if lanes < 1:
                lanes = 1
            tiles = triton.cdiv(inner, columns)
            budget = 256 // (tiles * outer)
            if budget < 1:
                budget = 1
            splits = triton.cdiv(reduction, lanes)
            if splits > budget:
                splits = budget
            chunk = triton.cdiv(reduction, splits)
            splits = triton.cdiv(reduction, chunk)
            _evas_max_backward_tile_kernel[(outer, tiles, splits)](
                grad,
                index,
                out,
                reduction,
                inner,
                chunk,
                columns,
                lanes,
                num_warps=1,
                num_stages=1,
            )
    return out


def evenly_distribute_backward(grad_output, self, result):
    logger.debug("GEMS_EVAS EVENLY_DISTRIBUTE_BACKWARD")
    inp = self.contiguous()
    n_elements = inp.numel()
    out = torch.empty_like(inp)
    if n_elements == 0:
        return out
    grad = grad_output.contiguous().reshape(())
    value = result.contiguous().reshape(())
    block = 2048
    count_grid = triton.next_power_of_2(triton.cdiv(n_elements, block))
    if count_grid > 1024:
        count_grid = 1024
    fill_grid = triton.cdiv(n_elements, block)
    if fill_grid > 65535:
        fill_grid = 65535
    partials = torch.empty(count_grid, dtype=torch.int32, device=inp.device)
    with torch_device_fn.device(inp.device):
        _evas_evenly_distribute_count_kernel[(count_grid,)](
            inp,
            value,
            partials,
            n_elements,
            NUM_PROGRAMS=count_grid,
            BLOCK=block,
            num_warps=1,
            num_stages=1,
        )
        _evas_evenly_distribute_fill_kernel[(fill_grid,)](
            inp,
            grad,
            value,
            partials,
            out,
            n_elements,
            NUM_PARTIALS=count_grid,
            BLOCK=block,
            num_warps=1,
            num_stages=1,
        )
    return out


class MaxFunction(torch.autograd.Function):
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
        import importlib

        mod = importlib.import_module("flag_gems.ops.max")
        inp, result = ctx.saved_tensors
        return mod.evenly_distribute_backward(grad_output, inp, result)


class MaxDimFunction(torch.autograd.Function):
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
        import importlib

        mod = importlib.import_module("flag_gems.ops.max")
        inp, values, indices = ctx.saved_tensors
        return (
            mod.max_backward(grad_values, inp, values, indices, ctx.dim),
            None,
            None,
        )


def _install_max_backward_override():
    import importlib

    mod = importlib.import_module("flag_gems.ops.max")
    mod.max_backward = max_backward
    mod.evenly_distribute_backward = evenly_distribute_backward


_install_max_backward_override()
