"""EVAS membership with integer loop state and exact int64 payload reads."""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.all import reduce_all
from flag_gems.ops.any import reduce_any
from flag_gems.ops.isin import launch_arg
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.libentry import libentry
from flag_gems.utils.tensor_wrapper import StridedBuffer

from ..utils.int64 import compare_words, fp32_from_words
from .unique import _unique2

logger = logging.getLogger(__name__)
__all__ = ["isin"]


def _comparison_config(in0, in1, block_m, block_n):
    # Keep the dimensions here: a zero-dimensional operand follows PyTorch's
    # wrapped-scalar promotion, which can differ from two vector operands.
    common = torch.result_type(in0, in1)
    dtype = {
        torch.bool: tl.int1,
        torch.uint8: tl.uint8,
        torch.int8: tl.int8,
        torch.int16: tl.int16,
        torch.int32: tl.int32,
        torch.int64: tl.int64,
        torch.float16: tl.float16,
        torch.bfloat16: tl.bfloat16,
        torch.float32: tl.float32,
        torch.float64: tl.float64,
    }[common]
    wide0 = in0.dtype == torch.int64 and common != torch.float64
    wide1 = in1.dtype == torch.int64 and common != torch.float64
    # Include padded lanes and the second word in every reachable address.
    address_wide = (
        max(
            (in0.numel() + block_m) * (2 if wide0 else 1),
            (in1.numel() + block_n) * (2 if wide1 else 1),
        )
        >= 2**31
    )
    return dict(
        WIDE0=wide0,
        WIDE1=wide1,
        FLOATING=common.is_floating_point,
        COMMON=dtype,
        ADDRESS_WIDE=address_wide,
    )


def _value_pointer(tensor, wide):
    if not wide:
        return tensor
    return StridedBuffer(
        tensor, shape=(2 * tensor.numel(),), strides=(1,), dtype=torch.int32
    )


@triton.jit
def _load_parts(pointer, offsets, mask, WIDE: tl.constexpr):
    if WIDE:
        # Keep strided word reads one-dimensional. The SDK cannot legalize
        # their two-dimensional subview copies for small membership tiles.
        offsets, mask = tl.broadcast(offsets, mask)
        shape: tl.constexpr = offsets.shape
        offsets = tl.reshape(offsets, (offsets.numel,))
        mask = tl.reshape(mask, (mask.numel,))
        low = tl.load(pointer + 2 * offsets, mask=mask, other=0).to(tl.uint32)
        high = tl.load(pointer + 2 * offsets + 1, mask=mask, other=0).to(tl.uint32)
        low, high = tl.reshape(low, shape), tl.reshape(high, shape)
    else:
        low = tl.load(pointer + offsets, mask=mask, other=0)
        high = tl.full(low.shape, 0, tl.uint32)
    return low, high


@triton.jit
def _compare_parts(
    a0,
    a1,
    b0,
    b1,
    WIDE0: tl.constexpr,
    WIDE1: tl.constexpr,
    FLOATING: tl.constexpr,
    COMMON: tl.constexpr,
    operation: tl.constexpr,
):
    if FLOATING:
        a = fp32_from_words(a0, a1) if WIDE0 else a0
        b = fp32_from_words(b0, b1) if WIDE1 else b0
        a, b = a.to(COMMON), b.to(COMMON)
        if COMMON != tl.float64:
            a, b = a.to(tl.float32), b.to(tl.float32)
        if operation == "eq":
            return a == b
        if operation == "ne":
            return a != b
        if operation == "lt":
            return a < b
        return a > b
    else:
        if COMMON != tl.int64:
            # This is the operation's scalar promotion, including intentional
            # wrapping of zero-dimensional integers; vector int64 stays wide.
            a0, b0 = a0.to(COMMON).to(tl.int32), b0.to(COMMON).to(tl.int32)
            a1, b1 = tl.where(a0 < 0, -1, 0), tl.where(b0 < 0, -1, 0)
        else:
            if not WIDE0:
                a0 = a0.to(tl.int32)
                a1 = tl.where(a0 < 0, -1, 0)
            if not WIDE1:
                b0 = b0.to(tl.int32)
                b1 = tl.where(b0 < 0, -1, 0)
        return compare_words(a0, a1, b0, b1, operation)


@triton.jit
def isin_by_comparation_impl(
    global_pid,
    in0_ravel_ptr,
    in1_ravel_ptr,
    out_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    invert: tl.constexpr,
    WIDE0: tl.constexpr,
    WIDE1: tl.constexpr,
    FLOATING: tl.constexpr,
    COMMON: tl.constexpr,
    ADDRESS_WIDE: tl.constexpr,
):
    offset_dtype: tl.constexpr = tl.int64 if ADDRESS_WIDE else tl.int32
    rows = (
        global_pid.to(offset_dtype) * BLOCK_M
        + tl.arange(0, BLOCK_M).to(offset_dtype)[:, None]
    )
    row_mask = rows < M
    a0, a1 = _load_parts(in0_ravel_ptr, rows, row_mask, WIDE0)
    block = tl.full((BLOCK_M, BLOCK_N), 1 if invert else 0, tl.int32)
    for col_off in range(0, N, BLOCK_N):
        cols = (
            col_off.to(offset_dtype) + tl.arange(0, BLOCK_N).to(offset_dtype)[None, :]
        )
        mask = (rows < M) & (cols < N)
        b0, b1 = _load_parts(in1_ravel_ptr, cols, mask, WIDE1)
        match = _compare_parts(
            a0,
            a1,
            b0,
            b1,
            WIDE0,
            WIDE1,
            FLOATING,
            COMMON,
            "ne" if invert else "eq",
        ).to(tl.int32)
        combined = block & match if invert else block | match
        # A padded last column must retain matches from earlier full tiles.
        block = tl.where(mask, combined, block)
    out = tl.reduce(block != 0, 1, combine_fn=reduce_all if invert else reduce_any)
    tl.store(out_ptr + rows, out[:, None], row_mask)


@libentry()
@triton.jit
def isin_by_comparation_kernel(
    in0_ravel_ptr,
    in1_ravel_ptr,
    out_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    tiles_per_cta,
    invert: tl.constexpr,
    WIDE0: tl.constexpr,
    WIDE1: tl.constexpr,
    FLOATING: tl.constexpr,
    COMMON: tl.constexpr,
    ADDRESS_WIDE: tl.constexpr,
):
    pid = ext.program_id(0)
    ctas_num = ext.num_programs(0)
    for j in range(0, tiles_per_cta):
        global_pid = pid + j * ctas_num
        isin_by_comparation_impl(
            global_pid,
            in0_ravel_ptr,
            in1_ravel_ptr,
            out_ptr,
            M,
            N,
            BLOCK_M,
            BLOCK_N,
            invert,
            WIDE0,
            WIDE1,
            FLOATING,
            COMMON,
            ADDRESS_WIDE,
        )


def isin_by_comparation(in0, in1, invert):
    in0_ravel = in0.contiguous().ravel()
    in1_ravel = in1.contiguous().ravel()
    M, N = in0.numel(), in1.numel()
    if M <= 1024:
        BLOCK_M, BLOCK_N, _ = launch_arg(1, 256, N, 1)
    elif M <= 3072:
        BLOCK_M, BLOCK_N, _ = launch_arg(2, 256, N, 1)
    elif M <= 6144:
        BLOCK_M, BLOCK_N, _ = launch_arg(4, 128, N, 1)
    elif M <= 9216:
        BLOCK_M, BLOCK_N, _ = launch_arg(4, 256, N, 1)
    else:
        BLOCK_M, BLOCK_N, _ = launch_arg(4, 128, N, 1)
    config = _comparison_config(in0, in1, BLOCK_M, BLOCK_N)
    ctas_num = min(65536, triton.cdiv(M, BLOCK_M))
    tiles_per_cta = triton.cdiv(M, BLOCK_M * ctas_num)
    out = torch.empty_like(in0_ravel, dtype=torch.bool)
    with torch_device_fn.device(in0_ravel.device.index):
        isin_by_comparation_kernel[(ctas_num,)](
            _value_pointer(in0_ravel, config["WIDE0"]),
            _value_pointer(in1_ravel, config["WIDE1"]),
            out,
            M,
            N,
            BLOCK_M,
            BLOCK_N,
            tiles_per_cta,
            invert,
            **config,
            num_warps=1,
            num_stages=1,
        )
    return out.view_as(in0)


@triton.jit
def isin_by_search_impl(
    global_pid,
    in0_ravel_ptr: tl.tensor,
    in1_sorted_ptr: tl.tensor,
    out_ptr: tl.tensor,
    M: int,
    N: int,
    log_n: tl.constexpr,
    BLOCK_M: tl.constexpr,
    invert: tl.constexpr,
    WIDE0: tl.constexpr,
    WIDE1: tl.constexpr,
    FLOATING: tl.constexpr,
    COMMON: tl.constexpr,
    ADDRESS_WIDE: tl.constexpr,
):
    offset_dtype: tl.constexpr = tl.int64 if ADDRESS_WIDE else tl.int32
    r = tl.arange(0, BLOCK_M).to(offset_dtype)
    i0 = global_pid.to(offset_dtype) * BLOCK_M + r
    mask = i0 < M
    a0, a1 = _load_parts(in0_ravel_ptr, i0, mask, WIDE0)
    out = tl.zeros_like(r)
    start = tl.zeros_like(r)
    end = start + N
    for i in range(log_n):
        while_mask = start < end
        mid = tl.where(while_mask, start + (end - start) // 2, 0)
        b0, b1 = _load_parts(in1_sorted_ptr, mid, while_mask, WIDE1)
        equal = _compare_parts(b0, b1, a0, a1, WIDE1, WIDE0, FLOATING, COMMON, "eq")
        less = _compare_parts(b0, b1, a0, a1, WIDE1, WIDE0, FLOATING, COMMON, "lt")
        greater = _compare_parts(b0, b1, a0, a1, WIDE1, WIDE0, FLOATING, COMMON, "gt")
        out = out | (while_mask & equal).to(tl.int32)
        start = tl.where(while_mask & less, mid + 1, start)
        end = tl.where(while_mask & greater, mid, end)
    tl.store(out_ptr + i0, out == 0 if invert else out != 0, mask=mask)


@libentry()
@triton.jit
def isin_by_search_kernel(
    in0_ravel_ptr: tl.tensor,
    in1_sorted_ptr: tl.tensor,
    out_ptr: tl.tensor,
    M: int,
    N: int,
    log_n: tl.constexpr,
    BLOCK_M: tl.constexpr,
    tiles_per_cta: int,
    invert: tl.constexpr,
    WIDE0: tl.constexpr,
    WIDE1: tl.constexpr,
    FLOATING: tl.constexpr,
    COMMON: tl.constexpr,
    ADDRESS_WIDE: tl.constexpr,
):
    pid = ext.program_id(0)
    ctas_num = ext.num_programs(0)
    for j in range(0, tiles_per_cta):
        global_pid = pid + j * ctas_num
        isin_by_search_impl(
            global_pid,
            in0_ravel_ptr,
            in1_sorted_ptr,
            out_ptr,
            M,
            N,
            log_n,
            BLOCK_M,
            invert,
            WIDE0,
            WIDE1,
            FLOATING,
            COMMON,
            ADDRESS_WIDE,
        )


def isin_by_search(
    in0: torch.tensor,
    in1: torch.tensor,
    invert: bool,
    unique_in0: bool,
    unique_in1: bool,
):
    if unique_in0:
        in0_ravel, unique_order, _ = _unique2(
            in0, sorted=True, return_inverse=True, return_counts=False
        )
    else:
        in0_ravel = in0.contiguous().ravel()
    if unique_in1:
        in1_ravel, _, _ = _unique2(
            in1, sorted=True, return_inverse=False, return_counts=False
        )
    else:
        in1_ravel, _ = torch.sort(  # allow-torch-compute: dispatched via FlagGems
            in1.ravel()
        )
    M = in0_ravel.numel()
    N = in1_ravel.numel()
    if M <= 1048576:
        _, BLOCK_M, _ = launch_arg(None, 512, M, 1)
    elif M <= 4194304:
        _, BLOCK_M, _ = launch_arg(None, 1024, M, 1)
    elif M <= 8388608:
        _, BLOCK_M, _ = launch_arg(None, 2048, M, 1)
    elif M <= 268435456:
        _, BLOCK_M, _ = launch_arg(None, 4096, M, 1)
    else:
        _, BLOCK_M, _ = launch_arg(None, 2048, M, 1)
    log_n = int(math.log2(N)) + 1
    ctas_num = min(65536, triton.cdiv(M, BLOCK_M))
    tiles_per_cta = triton.cdiv(M, BLOCK_M * ctas_num)
    grid = (ctas_num,)
    config = _comparison_config(in0, in1, BLOCK_M, 1)
    out = torch.empty_like(in0_ravel, dtype=torch.bool)
    with torch_device_fn.device(in0_ravel.device.index):
        isin_by_search_kernel[grid](
            _value_pointer(in0_ravel, config["WIDE0"]),
            _value_pointer(in1_ravel, config["WIDE1"]),
            out,
            M,
            N,
            log_n,
            BLOCK_M,
            tiles_per_cta=tiles_per_cta,
            invert=invert,
            **config,
            num_warps=1,
            num_stages=1,
        )
    if unique_in0:
        out = torch.gather(  # allow-torch-compute: dispatched via FlagGems
            out, 0, unique_order.ravel().to(torch.int64)
        )
    return out.view_as(in0)


def isin(
    in0, in1, *, assume_unique: bool = False, invert: bool = False
) -> torch.Tensor:
    logger.debug("GEMS_EVAS ISIN")
    if not torch.is_tensor(in0):
        assert torch.is_tensor(in1)
        in0 = torch.tensor(in0, device=in1.device)
    elif not torch.is_tensor(in1):
        assert torch.is_tensor(in0)
        in1 = torch.tensor(in1, device=in0.device)
    if in0.numel() == 0 or in1.numel() == 0:
        return torch.full_like(in0, invert, dtype=torch.bool)
    elif in0.numel() <= 12288 and in1.numel() <= 12288:
        return isin_by_comparation(in0, in1, invert)
    elif assume_unique or in1.numel() <= 4194304:
        return isin_by_search(in0, in1, invert, unique_in0=False, unique_in1=False)
    else:
        return isin_by_search(in0, in1, invert, unique_in0=False, unique_in1=True)
