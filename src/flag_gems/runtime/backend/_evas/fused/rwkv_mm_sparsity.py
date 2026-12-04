"""Uninstalled FP32 compensated reduction for the original RWKV dot product."""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)
__all__ = ["rwkv_mm_sparsity"]


@triton.jit
def _rwkv_sum_pair(a_hi, a_lo, b_hi, b_lo):
    total = a_hi + b_hi
    recovered = total - a_hi
    error = (a_hi - (total - recovered)) + (b_hi - recovered)
    tail = (a_lo + b_lo) + error
    high = total + tail
    tail_recovered = high - total
    low = (total - (high - tail_recovered)) + (tail - tail_recovered)
    return high, low


@triton.jit
def rwkv_mm_sparsity_kernel(
    k_ptr,
    v_ptr,
    output_ptr,
    v_cols: tl.constexpr,
    blk_size: tl.constexpr,
    k_size: tl.constexpr,
    block_size: tl.constexpr,
):
    pid = tl.program_id(0)
    col_idx = pid * block_size + tl.arange(0, block_size)
    col_mask = col_idx < v_cols
    acc_hi = tl.zeros((block_size,), dtype=tl.float32)
    acc_lo = tl.zeros((block_size,), dtype=tl.float32)
    plain_acc = tl.zeros((block_size,), dtype=tl.float32)
    for i in range(0, tl.cdiv(k_size, blk_size)):
        k_offset = i * blk_size + tl.arange(0, blk_size)
        k_mask = k_offset < k_size
        k = tl.load(k_ptr + k_offset, mask=k_mask, other=0.0)
        k_nonzero_mask = k != 0
        v_ptr_block = v_ptr + k_offset[:, None] * v_cols + col_idx[None, :]
        v = tl.load(
            v_ptr_block,
            mask=k_mask[:, None] & col_mask[None, :] & k_nonzero_mask[:, None],
            other=0.0,
        )
        k32, v32 = k[:, None].to(tl.float32), v.to(tl.float32)
        product = k32 * v32
        plain_acc += tl.sum(product, axis=0)
        # Split each FP32 significand into two 12-bit parts without scaling
        # overflow. Dekker's product residual needs ordinary FP32 operations;
        # the EVAS SDK does not lower explicit math.fma in this path.
        k_hi = (k32.to(tl.int32, bitcast=True) & -4096).to(tl.float32, bitcast=True)
        v_hi = (v32.to(tl.int32, bitcast=True) & -4096).to(tl.float32, bitcast=True)
        k_lo, v_lo = k32 - k_hi, v32 - v_hi
        error1 = product - k_hi * v_hi
        error2 = error1 - k_lo * v_hi
        error3 = error2 - k_hi * v_lo
        residual = tl.where(tl.abs(product) < float("inf"), k_lo * v_lo - error3, 0.0)
        high, low = product, residual
        tl.static_assert(blk_size == 512)
        for stage in tl.static_range(9):
            a_hi, b_hi = tl.split(
                tl.permute(
                    tl.reshape(high, (512 // (2 ** (stage + 1)), 2, block_size)),
                    (0, 2, 1),
                )
            )
            a_lo, b_lo = tl.split(
                tl.permute(
                    tl.reshape(low, (512 // (2 ** (stage + 1)), 2, block_size)),
                    (0, 2, 1),
                )
            )
            high, low = _rwkv_sum_pair(a_hi, a_lo, b_hi, b_lo)
        high, low = tl.sum(high, axis=0), tl.sum(low, axis=0)
        acc_hi, acc_lo = _rwkv_sum_pair(acc_hi, acc_lo, high, low)
    result = tl.where(tl.abs(plain_acc) < float("inf"), acc_hi + acc_lo, plain_acc)
    tl.store(output_ptr + col_idx, result, mask=col_mask)


def rwkv_mm_sparsity(k: torch.Tensor, v: torch.Tensor):
    logger.debug("GEMS RWKV MM SPARSITY")
    assert k.dim() == 1 and v.dim() == 2
    assert k.size(0) == v.size(0)
    v_cols = v.size(1)
    output = torch.empty(v_cols, device=k.device, dtype=k.dtype)
    blk_size = triton.next_power_of_2(512)
    block_size = triton.next_power_of_2(16)
    k_size = triton.next_power_of_2(k.size(0))
    grid = (triton.cdiv(v_cols, block_size),)
    rwkv_mm_sparsity_kernel[grid](k, v, output, v_cols, blk_size, k_size, block_size)
    return output
