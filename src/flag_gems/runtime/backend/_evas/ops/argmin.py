import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.limits import get_dtype_max

logger = logging.getLogger(__name__)


def _cast_i64(inp):
    if inp.dtype == torch.int64:
        return inp.to(torch.int32), torch.int64
    return inp, None


@triton.jit
def _min_with_first_index(values, axis: tl.constexpr):
    value = tl.min(values, axis=axis)
    index = tl_extra_shim.argmin(values, axis=axis)
    if values.dtype.is_floating():
        # The SDK argmin returns the last NaN. ATen selects the first NaN,
        # including across tiles, so reduce its position explicitly.
        positions = tl.arange(0, values.shape[axis])
        for dim in tl.static_range(len(values.shape)):
            if dim != axis:
                positions = tl.expand_dims(positions, dim)
        first_nan = tl.min(tl.where(values != values, positions, 2147483647), axis)
        has_nan = first_nan != 2147483647
        index = tl.where(has_nan, first_nan, index)
        value = tl.where(has_nan, float("nan"), value)
    return value, index


@libentry()
@triton.jit
def argmin_kernel_1(
    inp,
    mid_value,
    mid_index,
    M,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    inp_ptrs = inp + offset
    mask = offset < M

    max_value = get_dtype_max(inp.type.element_ty)
    inp_val = tl.load(inp_ptrs, mask=mask, other=max_value)
    min_val, min_index = _min_with_first_index(inp_val, axis=0)
    min_index = (min_index + pid * BLOCK_SIZE).to(tl.int32)
    mid_value_ptr = mid_value + pid
    min_index_ptr = mid_index + pid
    tl.store(mid_value_ptr, min_val)
    tl.store(min_index_ptr, min_index)


@libentry()
@triton.jit
def argmin_kernel_2(
    mid_value,
    mid_index,
    out,
    mid_size,
    BLOCK_MID: tl.constexpr,
):
    offset = tl.arange(0, BLOCK_MID)
    mid_ptrs = mid_value + offset
    mask = offset < mid_size
    max_value = get_dtype_max(mid_value.type.element_ty)
    mid_val = tl.load(mid_ptrs, mask=mask, other=max_value)
    _, index_val = _min_with_first_index(mid_val, axis=0)
    mid_index_ptrs = mid_index + index_val
    out_val = tl.load(mid_index_ptrs)
    tl.store(out, out_val)


@libentry()
@triton.jit
def argmin_kernel_opt_k1(
    inp,
    out_index,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = ext.program_id(0)
    m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    dtype = inp.type.element_ty
    acc_type = (
        tl.float32
        if dtype == tl.bfloat16 or dtype == tl.float16
        else tl.int32 if dtype.is_int() else dtype
    )
    max_val = get_dtype_max(dtype)

    min_vals = tl.full([BLOCK_M], dtype=acc_type, value=max_val)
    argmin_vals = tl.full([BLOCK_M], dtype=tl.int32, value=0)
    for start_n in range(0, N, BLOCK_N):
        n_offset = start_n + tl.arange(0, BLOCK_N)
        offset = m_offset[:, None] * N + n_offset[None, :]
        valid = (m_offset[:, None] < M) & (n_offset[None, :] < N)
        inp_vals = tl.load(inp + offset, mask=valid, other=max_val)

        local_min, local_argmin = _min_with_first_index(inp_vals, axis=1)
        update = local_min < min_vals
        if dtype.is_floating():
            update |= (local_min != local_min) & (min_vals == min_vals)
        min_vals = tl.where(update, local_min, min_vals)
        argmin_vals = tl.where(
            update, (start_n + local_argmin).to(tl.int32), argmin_vals
        )

    out_ptr = out_index + m_offset
    tl.store(out_ptr, argmin_vals, mask=m_offset < M)


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("argmin_split_k"), key=["M", "N", "K"]
)
@triton.jit
def argmin_split_K_kernel_merged(
    inp,
    out_index,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    dtype: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = ext.program_id(0)
    pid_k = ext.program_id(1)

    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]  # (BLOCK_M, 1)
    k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)[None, :]  # (1, BLOCK_K)

    m_mask = m < M
    k_mask = k < K
    mk_mask = m_mask & k_mask

    compute_dtype = tl.float32 if dtype == tl.bfloat16 else dtype
    max_val = get_dtype_max(compute_dtype)

    global_min = tl.full((BLOCK_M, BLOCK_K), max_val, dtype=compute_dtype)
    global_argmin = tl.full((BLOCK_M, BLOCK_K), 0, dtype=tl.int32)

    for start_n in range(0, N, BLOCK_N):
        n = start_n + tl.arange(0, BLOCK_N)
        n_mask = n < N

        offset = m * N * K + n[:, None, None] * K + k[None, :, :]

        inp_vals = tl.load(
            inp + offset,
            mask=(m_mask & n_mask[:, None, None] & k_mask[None, :, :]),
            other=max_val,
        )
        inp_vals = inp_vals.to(compute_dtype)

        local_min, local_argmin = _min_with_first_index(inp_vals, axis=0)
        local_argmin = (local_argmin + start_n).to(tl.int32)

        mask = local_min < global_min
        if compute_dtype.is_floating():
            mask |= (local_min != local_min) & (global_min == global_min)
        global_min = tl.where(mask, local_min, global_min)
        global_argmin = tl.where(mask, local_argmin, global_argmin)

    out_offset = m * K + k  # (BLOCK_M, BLOCK_K)
    tl.store(out_index + out_offset, global_argmin, mask=mk_mask)


@libentry()
@triton.jit
def argmin_kernel(
    inp,
    out_index,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # set offset
    pid_m = ext.program_id(0)
    pid_k = ext.program_id(1)
    m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    dtype = inp.type.element_ty
    acc_type = (
        tl.float32
        if dtype == tl.bfloat16 or dtype == tl.float16
        else tl.int32 if dtype.is_int() else dtype
    )
    max_value = get_dtype_max(dtype)
    min_values = tl.full([BLOCK_M], dtype=acc_type, value=max_value)
    argmin_values = tl.full([BLOCK_M], dtype=tl.int32, value=0)
    for start_n in range(0, N, BLOCK_N):
        n_offset = start_n + tl.arange(0, BLOCK_N)
        offset = m_offset[:, None] * N * K + n_offset[None, :] * K + pid_k
        mask = (m_offset[:, None] < M) & (n_offset[None, :] < N)
        inp_ptrs = inp + offset
        inp_vals = tl.load(inp_ptrs, mask=mask, other=max_value)
        # tl.bfloat is promoted to tl.float32 by tl.min
        local_min, local_argmin = _min_with_first_index(inp_vals, axis=1)
        update = local_min < min_values
        if dtype.is_floating():
            update |= (local_min != local_min) & (min_values == min_values)
        min_values = tl.where(update, local_min, min_values)
        argmin_values = tl.where(
            update, (start_n + local_argmin).to(tl.int32), argmin_values
        )

    offset_index = m_offset * K + pid_k
    out_index_ptrs = out_index + offset_index
    mask1 = m_offset < M
    tl.store(out_index_ptrs, argmin_values, mask=mask1)


def argmin(inp, dim=None, keepdim=False, *, dtype=None):
    logger.debug("GEMS_EVAS ARGMIN")
    if dim is None:
        M = inp.numel()
        inp, orig_dtype = _cast_i64(inp)
        if dtype is None:
            dtype = inp.dtype
        block_size = triton.next_power_of_2(math.ceil(math.sqrt(M)))
        mid_size = triton.cdiv(M, block_size)
        block_mid = triton.next_power_of_2(mid_size)

        mid_value = torch.empty((mid_size,), dtype=dtype, device=inp.device)
        mid_index = torch.empty((mid_size,), dtype=torch.int32, device=inp.device)
        if keepdim:
            shape = list(inp.shape)
            for i in range(0, inp.dim()):
                shape[i] = 1
            out = torch.empty(shape, dtype=torch.int32, device=inp.device)
        else:
            out = torch.empty([], dtype=torch.int32, device=inp.device)

        with torch_device_fn.device(inp.device):
            argmin_kernel_1[(mid_size, 1, 1)](
                inp,
                mid_value,
                mid_index,
                M,
                block_size,
                num_warps=1,
                num_stages=1,
            )
            argmin_kernel_2[(1, 1, 1)](
                mid_value,
                mid_index,
                out,
                mid_size,
                block_mid,
                num_warps=1,
                num_stages=1,
            )
        return out.to(torch.int64)
    else:
        assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
        shape = inp.shape
        dim = dim % inp.ndim
        inp, orig_dtype = _cast_i64(inp)
        if inp.numel() == 0:
            out_shape = list(shape)
            if keepdim:
                out_shape[dim] = 1
            else:
                del out_shape[dim]
            return torch.zeros(out_shape, dtype=torch.int64, device=inp.device)
        N = shape[dim]
        if N == 1:
            out_shape = list(shape)
            out_shape[dim] = 1
            result = torch.zeros(out_shape, dtype=torch.int32, device=inp.device).to(
                torch.int64
            )
            return result if keepdim else result.squeeze(dim)
        M = math.prod(shape[:dim])
        K = inp.numel() // M // N

        if K != 1:
            # SDK line-copy cannot load an arbitrary unaligned column start.
            # Put the reduced axis last so each program reads contiguous rows.
            inp = inp.movedim(dim, -1)
            M = inp.numel() // N
            K = 1
        inp = inp.contiguous()

        shape_list = list(shape)
        shape_list[dim] = 1
        out_index = torch.empty(shape_list, dtype=torch.int32, device=inp.device)

        block_m = 4 if M < 4096 else 8
        block_n = min(4096, triton.next_power_of_2(N))
        grid = (triton.cdiv(M, block_m), K)
        if K == 1 and inp.dtype != torch.int32 and inp.dtype != torch.int16:
            with torch_device_fn.device(inp.device):
                argmin_kernel_opt_k1[grid](
                    inp,
                    out_index,
                    M,
                    N,
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    num_warps=1,
                    num_stages=1,
                )

        else:
            torch2triton_dtype = {
                torch.float16: tl.float16,
                torch.bfloat16: tl.bfloat16,
                torch.float32: tl.float32,
            }
            # general support for other (N, K)
            if (
                (N % 64 == 0 or N == 512)
                and (K % 32 == 0)
                and M % 8 == 0
                and inp.dtype != torch.int32
                and inp.dtype != torch.int16
            ):
                triton_dtype = torch2triton_dtype[inp.dtype]
                # use default paramerter to calcualte grid
                grid_for_split_K = (triton.cdiv(M, 8), triton.cdiv(K, 32))
                with torch_device_fn.device(inp.device):
                    argmin_split_K_kernel_merged[grid_for_split_K](
                        inp,
                        out_index,
                        M,
                        N,
                        K,
                        dtype=triton_dtype,
                    )
            else:
                with torch_device_fn.device(inp.device):
                    argmin_kernel[grid](
                        inp,
                        out_index,
                        M,
                        N,
                        K,
                        BLOCK_M=block_m,
                        BLOCK_N=block_n,
                        num_warps=1,
                        num_stages=1,
                    )

        result = out_index.to(torch.int64)
        if not keepdim:
            result = torch.squeeze(result, dim)
        return result
