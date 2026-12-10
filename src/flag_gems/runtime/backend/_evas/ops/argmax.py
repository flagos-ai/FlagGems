import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, tl_extra_shim
from flag_gems.utils.limits import get_dtype_min

from ..utils.double_die import is_double_die_enabled
from ..utils.entry import libentry

logger = logging.getLogger(__name__)

MAX_ARGMAX_VS_BLOCK = 8192
MAX_ARGMAX_DIMW_BLOCK = 8192
MAX_ARGMAX_TILE_ELEMENTS = 8192


def _cast_i64(inp):
    return inp.to(torch.int32) if inp.dtype == torch.int64 else inp


def _dim_block_m(M, block_n):
    return min(
        triton.next_power_of_2(M),
        MAX_ARGMAX_DIMW_BLOCK,
        MAX_ARGMAX_TILE_ELEMENTS // block_n,
    )


def _empty_index(out_shape, out_split_dim, device, double_die):
    # Keep the dual layout for a non-splittable output; compute it on die 0
    # and copy the result back after the single-die launch.
    if double_die and out_split_dim < len(out_shape):
        return torch.ops.lpu.empty_with_format(
            out_shape,
            dtype=torch.int32,
            device=device,
            split_dim=out_split_dim,
        )
    return torch.ops.lpu.empty_with_format(
        out_shape,
        dtype=torch.int32,
        device=device,
        split_dim=None,
        die_affinity=0,
    )


@triton.jit
def _argmax_local(
    inp,
    out_index,
    M,
    N,
    pid_m,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offset = tl.arange(0, BLOCK_N)
    offset = m_offset[:, None] * N + n_offset[None, :]
    mask = (m_offset[:, None] < M) & (n_offset[None, :] < N)
    min_value = get_dtype_min(inp.type.element_ty)
    inp_vals = tl.load(inp + offset, mask=mask, other=min_value)
    index = tl_extra_shim.argmax(inp_vals, axis=1)
    tl.store(out_index + m_offset, index.to(tl.int32), mask=m_offset < M)


@triton.jit
def _argmax_dim_partial_local(
    inp,
    mid_value,
    mid_index,
    M,
    N,
    NUM_BLOCKS,
    pid_m,
    pid_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offset = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    inp_offset = m_offset[:, None] * N + n_offset[None, :]
    mask = (m_offset[:, None] < M) & (n_offset[None, :] < N)
    min_value = get_dtype_min(inp.type.element_ty)
    inp_vals = tl.load(inp + inp_offset, mask=mask, other=min_value)
    index = tl_extra_shim.argmax(inp_vals, axis=1)

    index_offset = pid_n * BLOCK_N + index
    max_value = tl.load(
        inp + m_offset * N + index_offset,
        mask=(m_offset < M) & (index_offset < N),
        other=min_value,
    )
    mid_offset = m_offset * NUM_BLOCKS + pid_n
    tl.store(mid_value + mid_offset, max_value, mask=m_offset < M)
    tl.store(
        mid_index + mid_offset,
        index_offset.to(tl.int32),
        mask=m_offset < M,
    )


@triton.jit
def _argmax_dim_finalize_local(
    mid_value,
    mid_index,
    out_index,
    M,
    NUM_BLOCKS,
    pid_m,
    BLOCK_M: tl.constexpr,
    BLOCK_MID: tl.constexpr,
):
    m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    block_offset = tl.arange(0, BLOCK_MID)
    mid_offset = m_offset[:, None] * NUM_BLOCKS + block_offset[None, :]
    mask = (m_offset[:, None] < M) & (block_offset[None, :] < NUM_BLOCKS)
    min_value = get_dtype_min(mid_value.type.element_ty)
    values = tl.load(mid_value + mid_offset, mask=mask, other=min_value)
    block_index = tl_extra_shim.argmax(values, axis=1)
    index = tl.load(mid_index + m_offset * NUM_BLOCKS + block_index)
    tl.store(out_index + m_offset, index, mask=m_offset < M)


@libentry()
@triton.jit
def argmax_kernel(
    inp,
    out_index,
    N,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    n_offset = tl.arange(0, BLOCK_N)
    inp_ptrs = inp + pid * N + n_offset
    mask = n_offset < N
    min_value = get_dtype_min(inp.type.element_ty)
    inp_vals = tl.load(inp_ptrs, mask=mask, other=min_value)
    index = tl_extra_shim.argmax(inp_vals, axis=0, keep_dims=True)
    out_offset = pid + tl.arange(0, 1)
    tl.store(out_index + out_offset, index.to(tl.int32))


@libentry()
@triton.jit
def argmax_partial_kernel(
    inp,
    mid_value,
    mid_index,
    N,
    NUM_BLOCKS,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // NUM_BLOCKS
    block = pid % NUM_BLOCKS
    n_offset = block * BLOCK_N + tl.arange(0, BLOCK_N)
    inp_ptrs = inp + row * N + n_offset
    mask = n_offset < N
    min_value = get_dtype_min(inp.type.element_ty)
    inp_vals = tl.load(inp_ptrs, mask=mask, other=min_value)
    index = tl_extra_shim.argmax(inp_vals, axis=0, keep_dims=True)

    index_offset = block * BLOCK_N + index
    max_value = tl.load(
        inp + row * N + index_offset, mask=index_offset < N, other=min_value
    )
    out_offset = pid + tl.arange(0, 1)
    tl.store(mid_value + out_offset, max_value)
    tl.store(mid_index + out_offset, index_offset.to(tl.int32))


@libentry()
@triton.jit
def argmax_finalize_kernel(
    mid_value,
    mid_index,
    out_index,
    NUM_BLOCKS,
    BLOCK_MID: tl.constexpr,
):
    pid = tl.program_id(0)
    block_offset = tl.arange(0, BLOCK_MID)
    mid_offset = pid * NUM_BLOCKS + block_offset
    mask = block_offset < NUM_BLOCKS
    min_value = get_dtype_min(mid_value.type.element_ty)
    values = tl.load(mid_value + mid_offset, mask=mask, other=min_value)
    block_index = tl_extra_shim.argmax(values, axis=0, keep_dims=True)
    index = tl.load(mid_index + pid * NUM_BLOCKS + block_index)
    out_offset = pid + tl.arange(0, 1)
    tl.store(out_index + out_offset, index)


@libentry()
@triton.jit
def argmax_dim_kernel(
    inp,
    out_index,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    _argmax_local(inp, out_index, M, N, tl.program_id(0), BLOCK_M, BLOCK_N)


@libentry()
@triton.jit
def argmax_dim_partial_kernel(
    inp,
    mid_value,
    mid_index,
    M,
    N,
    NUM_BLOCKS,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_m = pid // NUM_BLOCKS
    pid_n = pid % NUM_BLOCKS
    _argmax_dim_partial_local(
        inp,
        mid_value,
        mid_index,
        M,
        N,
        NUM_BLOCKS,
        pid_m,
        pid_n,
        BLOCK_M,
        BLOCK_N,
    )


@libentry()
@triton.jit
def argmax_dim_finalize_kernel(
    mid_value,
    mid_index,
    out_index,
    M,
    NUM_BLOCKS,
    BLOCK_M: tl.constexpr,
    BLOCK_MID: tl.constexpr,
):
    _argmax_dim_finalize_local(
        mid_value,
        mid_index,
        out_index,
        M,
        NUM_BLOCKS,
        tl.program_id(0),
        BLOCK_M,
        BLOCK_MID,
    )


def _launch_argmax_dim_partial(inp, out_index, M, N):
    num_blocks = triton.cdiv(N, MAX_ARGMAX_DIMW_BLOCK)
    mid_value = torch.empty((M, num_blocks), dtype=inp.dtype, device=inp.device)
    mid_index = torch.empty((M, num_blocks), dtype=torch.int32, device=inp.device)

    block_m = _dim_block_m(M, MAX_ARGMAX_DIMW_BLOCK)
    m_blocks = triton.cdiv(M, block_m)
    argmax_dim_partial_kernel[(m_blocks * num_blocks, 1, 1)](
        inp,
        mid_value,
        mid_index,
        M,
        N,
        num_blocks,
        block_m,
        MAX_ARGMAX_DIMW_BLOCK,
        num_warps=1,
        num_stages=1,
    )

    block_mid = triton.next_power_of_2(num_blocks)
    block_m = _dim_block_m(M, block_mid)
    m_blocks = triton.cdiv(M, block_m)
    argmax_dim_finalize_kernel[(m_blocks, 1, 1)](
        mid_value,
        mid_index,
        out_index,
        M,
        num_blocks,
        block_m,
        block_mid,
        num_warps=1,
        num_stages=1,
    )


def _argmax_all_dual(inp, out_shape, double_die):
    N = inp.numel()
    # torch-lpu cannot represent a scalar as a double-die tensor: its scalar
    # factory path always creates single-die storage.  Do not silently return
    # the wrong layout in this mode.
    need_double_die_layout = double_die and out_shape

    out_index = torch.ops.lpu.empty_with_format(
        out_shape,
        dtype=torch.int32,
        device=inp.device,
        split_dim=0 if need_double_die_layout else None,
        die_affinity=None if need_double_die_layout else 0,
    )
    if N == 0:
        out_index.zero_()
        return out_index.to(torch.int64)

    inp = _cast_i64(inp).contiguous()
    with torch_device_fn.device(inp.device):
        if N <= MAX_ARGMAX_VS_BLOCK:
            argmax_kernel[(1, 1, 1)](
                inp,
                out_index,
                N,
                triton.next_power_of_2(N),
                num_warps=1,
                num_stages=1,
            )
        else:
            num_blocks = triton.cdiv(N, MAX_ARGMAX_VS_BLOCK)
            mid_value = torch.empty((num_blocks,), dtype=inp.dtype, device=inp.device)
            mid_index = torch.empty((num_blocks,), dtype=torch.int32, device=inp.device)
            argmax_partial_kernel[(num_blocks, 1, 1)](
                inp,
                mid_value,
                mid_index,
                N,
                num_blocks,
                MAX_ARGMAX_VS_BLOCK,
                num_warps=1,
                num_stages=1,
            )
            argmax_finalize_kernel[(1, 1, 1)](
                mid_value,
                mid_index,
                out_index,
                num_blocks,
                triton.next_power_of_2(num_blocks),
                num_warps=1,
                num_stages=1,
            )

    return out_index.to(torch.int64)


def _argmax_dim_dual(inp, dim, keepdim, double_die):
    N = inp.shape[dim]
    out_shape = list(inp.shape)
    if keepdim:
        out_shape[dim] = 1
    else:
        del out_shape[dim]

    out_split_dim = 1 if dim == 0 and keepdim else 0
    out_index = _empty_index(out_shape, out_split_dim, inp.device, double_die)
    if inp.numel() == 0:
        out_index.zero_()
        return out_index.to(torch.int64)

    inp = dim_compress(_cast_i64(inp), dim).contiguous()
    M = inp.numel() // N
    with torch_device_fn.device(inp.device):
        if N <= MAX_ARGMAX_DIMW_BLOCK:
            block_n = triton.next_power_of_2(N)
            block_m = _dim_block_m(M, block_n)
            m_blocks = triton.cdiv(M, block_m)
            argmax_dim_kernel[(m_blocks, 1, 1)](
                inp,
                out_index,
                M,
                N,
                block_m,
                block_n,
                num_warps=1,
                num_stages=1,
            )
        else:
            _launch_argmax_dim_partial(inp, out_index, M, N)

    return out_index.to(torch.int64)


def argmax(inp, dim=None, keepdim=False, *, dtype=None):
    logger.debug("GEMS_EVAS ARGMAX")
    double_die = is_double_die_enabled()

    if dim is None:
        out_shape = [1] * inp.ndim if keepdim else []
        return _argmax_all_dual(inp, out_shape, double_die)

    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
    dim %= inp.ndim
    return _argmax_dim_dual(inp, dim, keepdim, double_die)
