import logging
import math
from collections import namedtuple

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry, libtuner
from flag_gems.utils import triton_lang_extension as tle
from flag_gems.utils.kernel_launch import CUDA_FAST_PATHS, launch
from flag_gems.utils.limits import get_dtype_min
from flag_gems.utils.output_allocation import empty_output

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def max_kernel_1(
    inp,
    mid,
    M,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tle.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    inp_ptrs = inp + offset
    mask = offset < M
    min_value = get_dtype_min(inp.type.element_ty)
    inp_val = tl.load(inp_ptrs, mask=mask, other=min_value)
    max_val = tl.max(inp_val)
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
    max_val = tl.max(mid_val)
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
    pid_m = tle.program_id(0)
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


def _max_fallback(inp):
    logger.debug("GEMS MAX")
    inp = inp.contiguous()
    M = inp.numel()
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


def _max_dim_fallback(inp, dim=None, keepdim=False):
    logger.debug("GEMS MAX DIM")
    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
    shape = list(inp.shape)
    dim = dim % inp.ndim
    inp = dim_compress(inp, dim)
    N = shape[dim]
    shape[dim] = 1
    M = inp.numel() // N

    out_value = torch.empty(shape, dtype=inp.dtype, device=inp.device)
    out_index = empty_output(shape, dtype=torch.int64, device=inp.device)

    if not keepdim:
        out_value = torch.squeeze(out_value, dim)
        out_index = torch.squeeze(out_index, dim)

    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)
    with torch_device_fn.device(inp.device):
        max_kernel[grid](inp, out_value, out_index, M, N)
    Max_out = namedtuple("max", ["values", "indices"])
    out = Max_out(values=out_value, indices=out_index)
    return out


MaxResult = namedtuple("max", ["values", "indices"])


@triton.jit
def _global_max_one(x, output, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    values = tl.load(x + i, mask=i < N, other=get_dtype_min(x.dtype.element_ty))
    result = tl.max(values, 0)
    tl.store(output, result)


@triton.jit
def _partial_max(
    x, values, indices, N: tl.constexpr, PARTS: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    part = tl.program_id(1)
    cols = part * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(
        x + row.to(tl.int64) * N + cols,
        mask=cols < N,
        other=get_dtype_min(x.dtype.element_ty),
    )
    maximum, local = tl.max(v, 0, return_indices=True)
    first_nan = tl.min(tl.where(v != v, cols, 2147483647), 0)
    index = tl.where(first_nan < N, first_nan, part * BLOCK + local)
    maximum = tl.load(x + row.to(tl.int64) * N + index)
    address = row * PARTS + part
    tl.store(values + address, maximum)
    tl.store(indices + address, index)


@triton.jit
def _merge_max(
    values, indices, out_values, out_indices, PARTS: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    p = tl.arange(0, BLOCK)
    v = tl.load(
        values + row * PARTS + p,
        mask=p < PARTS,
        other=get_dtype_min(values.dtype.element_ty),
    )
    ix = tl.load(indices + row * PARTS + p, mask=p < PARTS, other=2147483647)
    first_nan = tl.min(tl.where((v != v) & (p < PARTS), ix, 2147483647), 0)
    finite_max = tl.max(tl.where(v != v, get_dtype_min(values.dtype.element_ty), v), 0)
    best_index = tl.min(tl.where((v == finite_max) & (p < PARTS), ix, 2147483647), 0)
    index = tl.where(first_nan != 2147483647, first_nan, best_index)
    selected_part = tl.min(tl.where((ix == index) & (p < PARTS), p, 2147483647), 0)
    value = tl.load(values + row * PARTS + selected_part)
    tl.store(out_values + row, value)
    tl.store(out_indices + row, index)


def max(inp):
    if not CUDA_FAST_PATHS:
        return _max_fallback(inp)
    n = inp.numel()
    if not n:
        raise RuntimeError("max(): Expected reduction dim for input.numel() == 0")
    if inp.is_contiguous() and n <= 4096 and not inp.is_complex():
        output = empty_output((), dtype=inp.dtype, device=inp.device)
        with torch_device_fn.device(inp.device):
            launch(
                _global_max_one,
                (1,),
                inp,
                output,
                n,
                triton.next_power_of_2(n),
                num_warps=4,
            )
        return output
    return _max_fallback(inp)


def max_dim(inp, dim=None, keepdim=False):
    if not CUDA_FAST_PATHS:
        return _max_dim_fallback(inp, dim=dim, keepdim=keepdim)
    eligible = isinstance(dim, int) and inp.ndim > 0 and -inp.ndim <= dim < inp.ndim
    if not eligible or not inp.is_contiguous() or inp.is_complex():
        return _max_dim_fallback(inp, dim=dim, keepdim=keepdim)
    dim %= inp.ndim
    if dim != inp.ndim - 1:
        return _max_dim_fallback(inp, dim=dim, keepdim=keepdim)
    n = inp.shape[dim]
    if n == 0:
        raise IndexError("max(): Expected reduction dim to have non-zero size")
    if n >= 2**31:
        return _max_dim_fallback(inp, dim=dim, keepdim=keepdim)
    m = inp.numel() // n
    shape = list(inp.shape)
    if keepdim:
        shape[dim] = 1
    else:
        del shape[dim]
    output = empty_output(shape, dtype=inp.dtype, device=inp.device)
    index = empty_output(shape, dtype=torch.int64, device=inp.device)
    if m:
        block = 8192
        warps = 8 if n > 1024 else 4
        parts = triton.cdiv(n, block)
        with torch_device_fn.device(inp.device):
            if parts == 1:
                launch(
                    _partial_max,
                    (m, 1),
                    inp,
                    output,
                    index,
                    n,
                    1,
                    triton.next_power_of_2(n),
                    num_warps=warps,
                )
            else:
                partial = empty_output((m, parts), dtype=inp.dtype, device=inp.device)
                partial_index = empty_output(
                    (m, parts), dtype=torch.int32, device=inp.device
                )
                launch(
                    _partial_max,
                    (m, parts),
                    inp,
                    partial,
                    partial_index,
                    n,
                    parts,
                    block,
                    num_warps=warps,
                )
                launch(
                    _merge_max,
                    (m,),
                    partial,
                    partial_index,
                    output,
                    index,
                    parts,
                    triton.next_power_of_2(parts),
                    num_warps=4,
                )
    return MaxResult(output, index)
