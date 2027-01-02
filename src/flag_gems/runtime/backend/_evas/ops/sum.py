import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress
from flag_gems.utils.tensor_wrapper import StridedBuffer

from ..utils.double_die import is_double_die_enabled
from ..utils.entry import libentry
from ..utils.out_tensor import (
    commit_out_tensor,
    is_direct_writable_dense,
    prepare_out_tensor,
)
from .fill import _fill_int64_inplace
from .fill import fill_scalar_ as _fill_scalar_inplace
from .to_copy import to_copy
from .wide_arithmetic import to_fp32 as _i64_to_fp32

logger = logging.getLogger(__name__)

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_INT_DTYPES = (
    torch.bool,
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
)
_MAX_1D_BLOCK = 4096
_MAX_I64_1D_BLOCK = 1024


@triton.jit
def _add_u64_words(a_lo, a_hi, b_lo, b_hi):
    a_lo = a_lo.to(tl.uint32)
    a_hi = a_hi.to(tl.uint32)
    b_lo = b_lo.to(tl.uint32)
    b_hi = b_hi.to(tl.uint32)
    res_lo = a_lo + b_lo
    carry = ((a_lo & b_lo) | ((a_lo | b_lo) & ~res_lo)) >> 31
    res_hi = a_hi + b_hi + carry
    return res_lo, res_hi


@triton.jit
def _reduce_u64_block_words(val_lo, val_hi):
    # Split each 64-bit word pair into four unsigned 16-bit limbs in [0, 65535].
    # With BLOCK <= 1024, each limb sum <= 1024 * 65535 < 2^26 << 2^31, so
    # standard 32-bit reductions stay exact without any i64 Triton ops.
    s0 = tl.sum((val_lo & 0xFFFF).to(tl.int32), axis=0).to(tl.uint32)
    s1 = tl.sum(((val_lo >> 16) & 0xFFFF).to(tl.int32), axis=0).to(tl.uint32)
    s2 = tl.sum((val_hi & 0xFFFF).to(tl.int32), axis=0).to(tl.uint32)
    s3 = tl.sum(((val_hi >> 16) & 0xFFFF).to(tl.int32), axis=0).to(tl.uint32)
    t1 = s1 + (s0 >> 16)
    tile_lo = (s0 & 0xFFFF) | ((t1 & 0xFFFF) << 16)
    t2 = s2 + (t1 >> 16)
    t3 = s3 + (t2 >> 16)
    tile_hi = (t2 & 0xFFFF) | ((t3 & 0xFFFF) << 16)
    return tile_lo, tile_hi


@libentry()
@triton.jit(do_not_specialize=["M", "N", "K"])
def _sum_dim_non_inner_fp_kernel(
    out_ptr,
    inp_ptr,
    M,
    N,
    K,
    IS_BOOL: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    blocks = tl.cdiv(K, BLOCK_K)
    pid_m = tl.program_id(0) // blocks
    pid_k = tl.program_id(0) % blocks
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < K
    rows = tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for start_n in range(0, N, BLOCK_N):
        n_offs = start_n + rows
        offs = (pid_m * N + n_offs[:, None]) * K + k_offs[None, :]
        mask = (n_offs[:, None] < N) & k_mask[None, :]
        vals = tl.load(inp_ptr + offs, mask=mask, other=0)
        if IS_BOOL:
            vals_f = (vals != 0).to(tl.float32)
        else:
            vals_f = vals.to(tl.float32)
        acc += tl.sum(vals_f, axis=0)
    tl.store(out_ptr + pid_m * K + k_offs, acc, mask=k_mask)


@libentry()
@triton.jit(do_not_specialize=["M", "N"])
def _sum_dim_inner_fp_kernel(
    out_ptr,
    inp_ptr,
    M,
    N,
    IS_BOOL: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    row_base = inp_ptr + pid_m * N
    for start_n in range(0, N, BLOCK_N):
        n_offs = start_n + tl.arange(0, BLOCK_N)
        vals = tl.load(row_base + n_offs, mask=n_offs < N, other=0)
        if IS_BOOL:
            acc += (vals != 0).to(tl.float32)
        else:
            acc += vals.to(tl.float32)
    tl.store(out_ptr + pid_m, tl.sum(acc, axis=0))


@libentry()
@triton.jit(do_not_specialize=["numel"])
def _sum_all_stage1_fp_kernel(
    inp_ptr,
    mid_ptr,
    numel,
    IS_BOOL: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    vals = tl.load(inp_ptr + offs, mask=offs < numel, other=0)
    if IS_BOOL:
        vals_f = (vals != 0).to(tl.float32)
    else:
        vals_f = vals.to(tl.float32)
    tl.store(mid_ptr + pid, tl.sum(vals_f, axis=0))


@libentry()
@triton.jit(do_not_specialize=["mid_size"])
def _sum_all_stage2_fp_kernel(
    mid_ptr,
    out_ptr,
    mid_size,
    BLOCK_MID: tl.constexpr,
):
    acc = tl.zeros((BLOCK_MID,), dtype=tl.float32)
    for start in range(0, mid_size, BLOCK_MID):
        offs = start + tl.arange(0, BLOCK_MID)
        acc += tl.load(mid_ptr + offs, mask=offs < mid_size, other=0.0)
    tl.store(out_ptr, tl.sum(acc, axis=0))


@libentry()
@triton.jit(do_not_specialize=["M", "N", "K"])
def _sum_dim_non_inner_int_kernel(
    out_ptr,
    inp_ptr,
    M,
    N,
    K,
    IS_I64_INP: tl.constexpr,
    IS_BOOL_INP: tl.constexpr,
    IS_I64_OUT: tl.constexpr,
    IS_BOOL_OUT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    blocks = tl.cdiv(K, BLOCK_K)
    pid_m = tl.program_id(0) // blocks
    pid_k = tl.program_id(0) % blocks
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < K
    acc_lo = tl.zeros((BLOCK_K,), dtype=tl.uint32)
    acc_hi = tl.zeros((BLOCK_K,), dtype=tl.uint32)
    rows = tl.arange(0, BLOCK_N)
    for start_n in range(0, N, BLOCK_N):
        n = start_n + rows
        if IS_I64_INP:
            # Load adjacent low/high words together. A two-dimensional
            # stride-2 transfer cannot be lowered as a contiguous tile.
            words = pid_k * (2 * BLOCK_K) + tl.arange(0, 2 * BLOCK_K)
            offsets = (pid_m * N + n[:, None]) * (2 * K) + words[None, :]
            valid = (n[:, None] < N) & (words[None, :] < 2 * K)
            packed = tl.load(inp_ptr + offsets, mask=valid, other=0).to(tl.uint32)
            v_lo, v_hi = tl.split(tl.reshape(packed, (BLOCK_N, BLOCK_K, 2)))
            if IS_BOOL_OUT:
                v_lo = ((v_lo | v_hi) != 0).to(tl.uint32)
                v_hi = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.uint32)
        else:
            elem_offs = (pid_m * N + n[:, None]) * K + k_offs[None, :]
            mask = (n[:, None] < N) & k_mask[None, :]
            raw = tl.load(inp_ptr + elem_offs, mask=mask, other=0)
            if IS_BOOL_INP or IS_BOOL_OUT:
                v_i32 = (raw != 0).to(tl.int32)
            else:
                v_i32 = raw.to(tl.int32)
            v_lo = v_i32.to(tl.uint32)
            v_hi = (v_i32 >> 31).to(tl.uint32)
        tile_lo, tile_hi = _reduce_u64_block_words(v_lo, v_hi)
        acc_lo, acc_hi = _add_u64_words(acc_lo, acc_hi, tile_lo, tile_hi)

    out_offs = pid_m * K + k_offs
    if IS_I64_OUT:
        tl.store(out_ptr + out_offs * 2, acc_lo.to(tl.int32), mask=k_mask)
        tl.store(out_ptr + out_offs * 2 + 1, acc_hi.to(tl.int32), mask=k_mask)
    elif IS_BOOL_OUT:
        tl.store(out_ptr + out_offs, ((acc_lo | acc_hi) != 0).to(tl.uint8), mask=k_mask)
    else:
        tl.store(out_ptr + out_offs, acc_lo.to(tl.int32), mask=k_mask)


@libentry()
@triton.jit(do_not_specialize=["M", "N"])
def _sum_dim_inner_int_kernel(
    out_ptr,
    inp_ptr,
    M,
    N,
    IS_I64_INP: tl.constexpr,
    IS_BOOL_INP: tl.constexpr,
    IS_I64_OUT: tl.constexpr,
    IS_BOOL_OUT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    acc_lo = tl.zeros((), dtype=tl.uint32)
    acc_hi = tl.zeros((), dtype=tl.uint32)
    row_base = pid_m * N
    for start_n in range(0, N, BLOCK_N):
        n_offs = start_n + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        elem_offs = row_base + n_offs
        if IS_I64_INP:
            v_lo = tl.load(inp_ptr + elem_offs * 2, mask=n_mask, other=0).to(tl.uint32)
            v_hi = tl.load(inp_ptr + elem_offs * 2 + 1, mask=n_mask, other=0).to(
                tl.uint32
            )
            if IS_BOOL_OUT:
                v_lo = ((v_lo | v_hi) != 0).to(tl.uint32)
                v_hi = tl.zeros((BLOCK_N,), dtype=tl.uint32)
        else:
            raw = tl.load(inp_ptr + elem_offs, mask=n_mask, other=0)
            if IS_BOOL_INP or IS_BOOL_OUT:
                v_i32 = (raw != 0).to(tl.int32)
            else:
                v_i32 = raw.to(tl.int32)
            v_lo = v_i32.to(tl.uint32)
            v_hi = (v_i32 >> 31).to(tl.uint32)
        tile_lo, tile_hi = _reduce_u64_block_words(v_lo, v_hi)
        acc_lo, acc_hi = _add_u64_words(acc_lo, acc_hi, tile_lo, tile_hi)

    if IS_I64_OUT:
        tl.store(out_ptr + pid_m * 2, acc_lo.to(tl.int32))
        tl.store(out_ptr + pid_m * 2 + 1, acc_hi.to(tl.int32))
    elif IS_BOOL_OUT:
        tl.store(out_ptr + pid_m, ((acc_lo | acc_hi) != 0).to(tl.uint8))
    else:
        tl.store(out_ptr + pid_m, acc_lo.to(tl.int32))


@libentry()
@triton.jit(do_not_specialize=["numel"])
def _sum_all_stage1_int_kernel(
    inp_ptr,
    mid_words_ptr,
    numel,
    IS_I64_INP: tl.constexpr,
    IS_BOOL_INP: tl.constexpr,
    IS_BOOL_OUT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    if IS_I64_INP:
        v_lo = tl.load(inp_ptr + offs * 2, mask=mask, other=0).to(tl.uint32)
        v_hi = tl.load(inp_ptr + offs * 2 + 1, mask=mask, other=0).to(tl.uint32)
        if IS_BOOL_OUT:
            v_lo = ((v_lo | v_hi) != 0).to(tl.uint32)
            v_hi = tl.zeros((BLOCK_SIZE,), dtype=tl.uint32)
    else:
        raw = tl.load(inp_ptr + offs, mask=mask, other=0)
        if IS_BOOL_INP or IS_BOOL_OUT:
            v_i32 = (raw != 0).to(tl.int32)
        else:
            v_i32 = raw.to(tl.int32)
        v_lo = v_i32.to(tl.uint32)
        v_hi = (v_i32 >> 31).to(tl.uint32)
    tile_lo, tile_hi = _reduce_u64_block_words(v_lo, v_hi)
    tl.store(mid_words_ptr + pid * 2, tile_lo.to(tl.int32))
    tl.store(mid_words_ptr + pid * 2 + 1, tile_hi.to(tl.int32))


@libentry()
@triton.jit(do_not_specialize=["mid_size"])
def _sum_all_stage2_int_kernel(
    mid_words_ptr,
    out_ptr,
    mid_size,
    IS_I64_OUT: tl.constexpr,
    IS_BOOL_OUT: tl.constexpr,
    BLOCK_MID: tl.constexpr,
):
    acc_lo = tl.zeros((), dtype=tl.uint32)
    acc_hi = tl.zeros((), dtype=tl.uint32)
    for start in range(0, mid_size, BLOCK_MID):
        offs = start + tl.arange(0, BLOCK_MID)
        mask = offs < mid_size
        v_lo = tl.load(mid_words_ptr + offs * 2, mask=mask, other=0).to(tl.uint32)
        v_hi = tl.load(mid_words_ptr + offs * 2 + 1, mask=mask, other=0).to(tl.uint32)
        tile_lo, tile_hi = _reduce_u64_block_words(v_lo, v_hi)
        acc_lo, acc_hi = _add_u64_words(acc_lo, acc_hi, tile_lo, tile_hi)

    if IS_I64_OUT:
        tl.store(out_ptr, acc_lo.to(tl.int32))
        tl.store(out_ptr + 1, acc_hi.to(tl.int32))
    elif IS_BOOL_OUT:
        tl.store(out_ptr, ((acc_lo | acc_hi) != 0).to(tl.uint8))
    else:
        tl.store(out_ptr, acc_lo.to(tl.int32))


def _resolve_out_dtype(inp: torch.Tensor, dtype, out) -> torch.dtype:
    if dtype is not None:
        return dtype
    if out is not None:
        return out.dtype
    if inp.dtype in _INT_DTYPES:
        return torch.int64
    return inp.dtype


def _prepare_sum_input(inp: torch.Tensor, out_dtype: torch.dtype):
    supported = _FLOAT_DTYPES + _INT_DTYPES
    if (
        inp.device.type != "lpu"
        or inp.dtype not in supported
        or out_dtype not in supported
    ):
        return None
    # ATen casts floats to the requested integer dtype before reduction.
    if inp.dtype in _FLOAT_DTYPES and out_dtype in _INT_DTYPES:
        return to_copy(inp, dtype=out_dtype)
    return inp


def _zero_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.numel() == 0:
        return tensor
    if tensor.dtype == torch.int64 and tensor.device.type == "lpu":
        return _fill_int64_inplace(tensor, 0)
    return _fill_scalar_inplace(tensor, 0)


def _alloc_scalar(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if is_double_die_enabled() and device.type == "lpu":
        return torch.ops.lpu.empty_with_format(
            [],
            dtype=dtype,
            device=device,
            split_dim=None,
            die_affinity=0,
        )
    return torch.empty([], dtype=dtype, device=device)


def _i64_word_buffer(tensor: torch.Tensor) -> StridedBuffer:
    return StridedBuffer(
        tensor, shape=(2 * tensor.numel(),), strides=(1,), dtype=torch.int32
    )


def _as_kernel_view(tensor: torch.Tensor, is_i64: bool, is_bool: bool):
    if is_i64:
        return _i64_word_buffer(tensor)
    if is_bool:
        return StridedBuffer(
            tensor, shape=(tensor.numel(),), strides=(1,), dtype=torch.uint8
        )
    return tensor


def _normalize_dims(ndim: int, dim) -> list[int]:
    if dim is None:
        return list(range(ndim))
    if isinstance(dim, int):
        raw_dims = [dim]
    else:
        raw_dims = list(dim)
    if len(raw_dims) == 0:
        return list(range(ndim))
    if ndim == 0:
        for d in raw_dims:
            if d not in (0, -1):
                raise IndexError(
                    f"Dimension out of range (expected to be in range of [-1, 0], but got {d})"
                )
        if len(raw_dims) > 1:
            raise RuntimeError("dim 0 appears multiple times in the list of dims")
        return []
    seen = set()
    normalized = []
    for d in raw_dims:
        if d < -ndim or d >= ndim:
            raise IndexError(
                f"Dimension out of range (expected to be in range of [{-ndim}, {ndim - 1}], but got {d})"
            )
        norm = d % ndim
        if norm in seen:
            raise RuntimeError(f"dim {norm} appears multiple times in the list of dims")
        seen.add(norm)
        normalized.append(norm)
    return sorted(normalized)


def _alloc_sum_out(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    if len(shape) == 0:
        return _alloc_scalar(dtype, device)
    return torch.empty(shape, dtype=dtype, device=device)


def _can_direct_write_sum_out(tensor: torch.Tensor) -> bool:
    return (
        is_direct_writable_dense(tensor)
        and tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
    )


def _prepare_output(
    out_shape: list[int],
    out_dtype: torch.dtype,
    device: torch.device,
    out,
    *,
    inputs=(),
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Return ``(public_out, write_target, expected_shape)`` via unified EVAS out contract."""
    return prepare_out_tensor(
        out,
        out_shape,
        out_dtype,
        device,
        inputs=inputs,
        alloc_fn=_alloc_sum_out,
        allow_direct_write=_can_direct_write_sum_out,
        reject_overlap=False,
    )


def _run_sum_all(
    inp: torch.Tensor,
    out_shape: list[int],
    out_dtype: torch.dtype,
    out=None,
) -> torch.Tensor:
    public_out, target, expected_shape = _prepare_output(
        out_shape, out_dtype, inp.device, out, inputs=(inp,)
    )
    numel = inp.numel()
    if numel == 0:
        _zero_tensor(target)
        return commit_out_tensor(public_out, target, expected_shape)

    inp_c = inp.contiguous()
    if out_dtype in _FLOAT_DTYPES:
        if inp_c.dtype == torch.int64:
            inp_c = _i64_to_fp32(inp_c)
        is_bool = inp_c.dtype == torch.bool
        inp_view = _as_kernel_view(inp_c, False, is_bool)
        block_size = min(
            _MAX_1D_BLOCK,
            max(64, triton.next_power_of_2(math.ceil(math.sqrt(numel)))),
        )
        mid_size = triton.cdiv(numel, block_size)
        block_mid = min(_MAX_1D_BLOCK, max(64, triton.next_power_of_2(mid_size)))
        mid = torch.empty((mid_size,), dtype=torch.float32, device=inp.device)
        with torch_device_fn.device(inp.device):
            _sum_all_stage1_fp_kernel[(mid_size,)](
                inp_view,
                mid,
                numel,
                IS_BOOL=is_bool,
                BLOCK_SIZE=block_size,
                num_warps=1,
                num_stages=1,
            )
            _sum_all_stage2_fp_kernel[(1,)](
                mid,
                target,
                mid_size,
                BLOCK_MID=block_mid,
                num_warps=1,
                num_stages=1,
            )
    else:
        is_i64_inp = inp_c.dtype == torch.int64
        is_bool_inp = inp_c.dtype == torch.bool
        is_i64_out = out_dtype == torch.int64
        is_bool_out = out_dtype == torch.bool
        inp_view = _as_kernel_view(inp_c, is_i64_inp, is_bool_inp)
        out_view = _as_kernel_view(target, is_i64_out, is_bool_out)
        block_size = min(
            _MAX_I64_1D_BLOCK,
            max(64, triton.next_power_of_2(math.ceil(math.sqrt(numel)))),
        )
        mid_size = triton.cdiv(numel, block_size)
        block_mid = min(_MAX_I64_1D_BLOCK, max(64, triton.next_power_of_2(mid_size)))
        mid_words = torch.empty((2 * mid_size,), dtype=torch.int32, device=inp.device)
        with torch_device_fn.device(inp.device):
            _sum_all_stage1_int_kernel[(mid_size,)](
                inp_view,
                mid_words,
                numel,
                IS_I64_INP=is_i64_inp,
                IS_BOOL_INP=is_bool_inp,
                IS_BOOL_OUT=is_bool_out,
                BLOCK_SIZE=block_size,
                num_warps=1,
                num_stages=1,
            )
            _sum_all_stage2_int_kernel[(1,)](
                mid_words,
                out_view,
                mid_size,
                IS_I64_OUT=is_i64_out,
                IS_BOOL_OUT=is_bool_out,
                BLOCK_MID=block_mid,
                num_warps=1,
                num_stages=1,
            )

    return commit_out_tensor(public_out, target, expected_shape)


def _run_sum_mnk(
    inp_c: torch.Tensor,
    M: int,
    N: int,
    K: int,
    out_shape: list[int],
    out_dtype: torch.dtype,
    out=None,
    *,
    orig_inp: torch.Tensor | None = None,
) -> torch.Tensor:
    alias_inputs = (inp_c,) if orig_inp is None else (inp_c, orig_inp)
    public_out, target, expected_shape = _prepare_output(
        out_shape, out_dtype, inp_c.device, out, inputs=alias_inputs
    )
    if M == 0 or K == 0:
        return commit_out_tensor(public_out, target, expected_shape)
    if N == 0:
        _zero_tensor(target)
        return commit_out_tensor(public_out, target, expected_shape)

    if out_dtype in _FLOAT_DTYPES:
        if inp_c.dtype == torch.int64:
            inp_c = _i64_to_fp32(inp_c)
        is_bool = inp_c.dtype == torch.bool
        inp_view = _as_kernel_view(inp_c, False, is_bool)
        with torch_device_fn.device(inp_c.device):
            if K > 1:
                block_n = min(16, max(2, triton.next_power_of_2(N)))
                max_k = 2048 // block_n
                block_k = min(max_k, max(64, triton.next_power_of_2(K)))
                _sum_dim_non_inner_fp_kernel[(M * triton.cdiv(K, block_k),)](
                    target,
                    inp_view,
                    M,
                    N,
                    K,
                    IS_BOOL=is_bool,
                    BLOCK_N=block_n,
                    BLOCK_K=block_k,
                    num_warps=1,
                    num_stages=1,
                )
            else:
                block_n = min(_MAX_1D_BLOCK, max(64, triton.next_power_of_2(N)))
                _sum_dim_inner_fp_kernel[(M,)](
                    target,
                    inp_view,
                    M,
                    N,
                    IS_BOOL=is_bool,
                    BLOCK_N=block_n,
                    num_warps=1,
                    num_stages=1,
                )
    else:
        is_i64_inp = inp_c.dtype == torch.int64
        is_bool_inp = inp_c.dtype == torch.bool
        is_i64_out = out_dtype == torch.int64
        is_bool_out = out_dtype == torch.bool
        inp_view = _as_kernel_view(inp_c, is_i64_inp, is_bool_inp)
        out_view = _as_kernel_view(target, is_i64_out, is_bool_out)
        with torch_device_fn.device(inp_c.device):
            if K > 1:
                block_n = min(16, max(2, triton.next_power_of_2(N)))
                block_k = min(1024 // block_n, max(64, triton.next_power_of_2(K)))
                _sum_dim_non_inner_int_kernel[(M * triton.cdiv(K, block_k),)](
                    out_view,
                    inp_view,
                    M,
                    N,
                    K,
                    IS_I64_INP=is_i64_inp,
                    IS_BOOL_INP=is_bool_inp,
                    IS_I64_OUT=is_i64_out,
                    IS_BOOL_OUT=is_bool_out,
                    BLOCK_N=block_n,
                    BLOCK_K=block_k,
                    num_warps=1,
                    num_stages=1,
                )
            else:
                block_n = min(_MAX_I64_1D_BLOCK, max(64, triton.next_power_of_2(N)))
                _sum_dim_inner_int_kernel[(M,)](
                    out_view,
                    inp_view,
                    M,
                    N,
                    IS_I64_INP=is_i64_inp,
                    IS_BOOL_INP=is_bool_inp,
                    IS_I64_OUT=is_i64_out,
                    IS_BOOL_OUT=is_bool_out,
                    BLOCK_N=block_n,
                    num_warps=1,
                    num_stages=1,
                )

    return commit_out_tensor(public_out, target, expected_shape)


def _sum_dim_impl(inp, dim=None, keepdim=False, *, dtype=None, out=None):
    out_dtype = _resolve_out_dtype(inp, dtype, out)
    prepared = _prepare_sum_input(inp, out_dtype)
    if prepared is None:
        from flag_gems.ops.sum import sum_dim as common_sum_dim
        from flag_gems.ops.sum import sum_dim_out as common_sum_dim_out

        if out is not None:
            return common_sum_dim_out(
                inp, dim=dim, keepdim=keepdim, dtype=dtype, out=out
            )
        return common_sum_dim(inp, dim=dim, keepdim=keepdim, dtype=dtype)

    inp = prepared
    dims = _normalize_dims(inp.ndim, dim)
    if inp.ndim == 0:
        return _run_sum_all(inp, [], out_dtype, out=out)

    shape = list(inp.shape)
    if keepdim:
        out_shape = [1 if i in dims else s for i, s in enumerate(shape)]
    else:
        out_shape = [s for i, s in enumerate(shape) if i not in dims]

    if len(dims) == inp.ndim:
        return _run_sum_all(inp, out_shape, out_dtype, out=out)

    if inp.numel() == 0:
        public_out, target, expected_shape = _prepare_output(
            out_shape, out_dtype, inp.device, out, inputs=(inp,)
        )
        _zero_tensor(target)
        return commit_out_tensor(public_out, target, expected_shape)

    # Contiguous reduced dims (including every single-dim reduction) map
    # directly onto a single (M, N, K) reduction with zero permute/transpose.
    if dims == list(range(dims[0], dims[-1] + 1)):
        inp_c = inp.contiguous()
        M = math.prod(shape[: dims[0]])
        N = math.prod(shape[dims[0] : dims[-1] + 1])
        K = math.prod(shape[dims[-1] + 1 :])
        return _run_sum_mnk(inp_c, M, N, K, out_shape, out_dtype, out=out, orig_inp=inp)

    # Non-contiguous multi-dim reduction: move reduced dims to the inner axis.
    inp_c = dim_compress(inp, dims).contiguous()
    N = math.prod(shape[d] for d in dims)
    M = inp_c.numel() // N
    return _run_sum_mnk(inp_c, M, N, 1, out_shape, out_dtype, out=out, orig_inp=inp)


def sum(inp, *, dtype=None):
    logger.debug("GEMS_EVAS SUM")
    out_dtype = _resolve_out_dtype(inp, dtype, None)
    prepared = _prepare_sum_input(inp, out_dtype)
    if prepared is None:
        from flag_gems.ops.sum import sum as common_sum

        return common_sum(inp, dtype=dtype)
    return _run_sum_all(prepared, [], out_dtype, out=None)


def sum_out(inp, *, dtype=None, out):
    logger.debug("GEMS_EVAS SUM_OUT")
    out_dtype = _resolve_out_dtype(inp, dtype, out)
    prepared = _prepare_sum_input(inp, out_dtype)
    if prepared is None:
        from flag_gems.ops.sum import sum_out as common_sum_out

        return common_sum_out(inp, dtype=dtype, out=out)
    return _run_sum_all(prepared, [], out_dtype, out=out)


def sum_dim(inp, dim=None, keepdim=False, *, dtype=None):
    logger.debug("GEMS_EVAS SUM_DIM")
    return _sum_dim_impl(inp, dim=dim, keepdim=keepdim, dtype=dtype, out=None)


def sum_dim_out(inp, dim=None, keepdim=False, *, dtype=None, out):
    logger.debug("GEMS_EVAS SUM_DIM_OUT")
    return _sum_dim_impl(inp, dim=dim, keepdim=keepdim, dtype=dtype, out=out)
