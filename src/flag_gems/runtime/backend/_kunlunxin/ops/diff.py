import logging

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.bf16_fast_store import bf16_fast_store

import flag_gems
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils import triton_lang_extension as tle

logger = logging.getLogger(__name__)

MAX_BLOCK = 16384
# XPU's small-tile fp32->bf16 store lowering does not match round-to-nearest
# (1-ulp differences on ties/random values); the >=4096 block path does.
BF16_MIN_BLOCK = 4096
# Bit-rounding the first-order intermediates in the fused bf16 second-order
# kernel only lowers correctly for blocks up to 1024; larger tiles miscompile.
BF16_SECOND_ORDER_MAX_BLOCK = 1024
BF16_SECOND_ORDER_FUSED_MAX = 100000
INT32_MAX = (1 << 31) - 1


@triton.jit
def _bf16_rne_f32(x):
    rb = x.to(tl.int32, bitcast=True)
    rounded = (rb + 0x7FFF + ((rb >> 16) & 1)) >> 16
    return (rounded << 16).to(tl.float32, bitcast=True)


@libentry()
@triton.jit
def diff_first_order_kernel(
    in0_ptr,
    in1_ptr,
    out_ptr,
    TOTAL,
    L: tl.constexpr,
    BLOCK: tl.constexpr,
    BF16: tl.constexpr,
):
    # The input pointers are passed as x, x[1:] views over the same flat
    # buffer: a single pointer with computed +1 offsets mis-lowers across row
    # boundaries on XPU.
    offs = tle.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < TOTAL
    row = offs // L
    col = offs - row * L
    idx = row * (L + 1) + col
    if BF16:
        a = tl.load(in0_ptr + idx, mask=mask).to(tl.float32)
        b = tl.load(in1_ptr + idx, mask=mask).to(tl.float32)
        d = b - a
    else:
        a = tl.load(in0_ptr + idx, mask=mask)
        b = tl.load(in1_ptr + idx, mask=mask)
        d = b - a
    tl.store(out_ptr + offs, d, mask=mask)


@libentry()
@triton.jit
def diff_second_order_kernel(
    in0_ptr,
    in1_ptr,
    in2_ptr,
    out_ptr,
    TOTAL,
    L: tl.constexpr,
    BLOCK: tl.constexpr,
    BF16: tl.constexpr,
):
    offs = tle.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < TOTAL
    row = offs // L
    col = offs - row * L
    idx = row * (L + 2) + col
    if BF16:
        a0 = tl.load(in0_ptr + idx, mask=mask).to(tl.float32)
        a1 = tl.load(in1_ptr + idx, mask=mask).to(tl.float32)
        a2 = tl.load(in2_ptr + idx, mask=mask).to(tl.float32)
        t1 = _bf16_rne_f32(a1 - a0)
        t2 = _bf16_rne_f32(a2 - a1)
        d = _bf16_rne_f32(t2 - t1)
    else:
        a0 = tl.load(in0_ptr + idx, mask=mask)
        a1 = tl.load(in1_ptr + idx, mask=mask)
        a2 = tl.load(in2_ptr + idx, mask=mask)
        t1 = a1 - a0
        t2 = a2 - a1
        d = t2 - t1
    tl.store(out_ptr + offs, d, mask=mask)


def _pick_launch(total, min_block=16, max_block=MAX_BLOCK):
    block = triton.next_power_of_2(max(total, 16))
    if block > max_block:
        block = max_block
    if block < min_block:
        block = min_block
    if block >= 4096:
        num_warps = 16
    elif block >= 1024:
        num_warps = 8
    else:
        num_warps = 4
    return block, (triton.cdiv(total, block),), num_warps


def _launch_first_order(src, dst, L):
    total = dst.numel()
    bf16 = src.dtype == torch.bfloat16
    block, grid, num_warps = _pick_launch(total, BF16_MIN_BLOCK if bf16 else 16)
    xf = src.reshape(-1)
    of = dst.reshape(-1)
    with torch_device_fn.device(src.device):
        if bf16:
            with bf16_fast_store(torch.bfloat16):
                diff_first_order_kernel[grid](
                    xf,
                    xf[1:],
                    of,
                    total,
                    L=L,
                    BLOCK=block,
                    BF16=True,
                    num_warps=num_warps,
                )
        else:
            diff_first_order_kernel[grid](
                xf,
                xf[1:],
                of,
                total,
                L=L,
                BLOCK=block,
                BF16=False,
                num_warps=num_warps,
            )


def _launch_second_order(x2, out2, bf16=False):
    M, N = x2.shape
    L = N - 2
    total = M * L
    cap = BF16_SECOND_ORDER_MAX_BLOCK if bf16 else MAX_BLOCK
    block, grid, num_warps = _pick_launch(total, max_block=cap)
    xf = x2.reshape(-1)
    of = out2.reshape(-1)
    with torch_device_fn.device(x2.device):
        diff_second_order_kernel[grid](
            xf,
            xf[1:],
            xf[2:],
            of,
            total,
            L=L,
            BLOCK=block,
            BF16=bf16,
            num_warps=num_warps,
        )


def _first_order_sub(x):
    """Gems sub fallback for n >= 3, non-float dtypes and oversized tensors."""
    if x.dtype == torch.bfloat16:
        with bf16_fast_store(torch.bfloat16):
            return flag_gems.sub(x[..., 1:], x[..., :-1])
    return flag_gems.sub(x[..., 1:], x[..., :-1])


def diff(input, n=1, dim=-1, prepend=None, append=None) -> torch.Tensor:
    logger.debug("GEMS_KUNLUNXIN DIFF")

    # ATen checks these before touching prepend/append or normalizing dim.
    if input.ndim == 0:
        raise RuntimeError("diff expects input to be at least one-dimensional")

    if n < 0:
        raise RuntimeError(f"order must be non-negative but got {n}")

    if n == 0:
        return input.clone(memory_format=torch.preserve_format)

    if dim < -input.ndim or dim >= input.ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-input.ndim}, {input.ndim - 1}], but got {dim})"
        )

    if prepend is not None:
        input = torch.cat([prepend, input], dim=dim)
    if append is not None:
        input = torch.cat([input, append], dim=dim)

    shape = list(input.shape)
    dim = dim % input.ndim
    reduce_len = shape[dim]

    if n >= reduce_len:
        empty_tensor = torch.tensor([], dtype=input.dtype, device=input.device)
        return torch.reshape(empty_tensor, shape[:dim] + [0] + shape[(dim + 1) :])

    input = dim_compress(input, dim)
    N = reduce_len
    M = input.numel() // N
    out_shape = list(input.shape)
    out_shape[-1] = N - n

    if M == 0:
        return torch.moveaxis(
            torch.empty(out_shape, device=input.device, dtype=input.dtype),
            -1,
            dim,
        )

    x2 = input.reshape(M, N)
    dtype = input.dtype
    # Keep every flat load/store index (including masked tail lanes) in int32.
    use_custom = input.numel() <= INT32_MAX - MAX_BLOCK

    if dtype in (torch.float16, torch.float32) and use_custom:
        if n == 1:
            out2 = torch.empty((M, N - 1), device=input.device, dtype=dtype)
            _launch_first_order(x2, out2, N - 1)
        elif n == 2:
            out2 = torch.empty((M, N - 2), device=input.device, dtype=dtype)
            _launch_second_order(x2, out2)
        else:
            out2 = x2
            for _ in range(n):
                out2 = _first_order_sub(out2)
        return torch.moveaxis(out2.reshape(out_shape), -1, dim)

    if dtype == torch.bfloat16 and use_custom:
        if n == 1:
            out2 = torch.empty((M, N - 1), device=input.device, dtype=dtype)
            _launch_first_order(x2, out2, N - 1)
            return torch.moveaxis(out2.reshape(out_shape), -1, dim)
        if n == 2:
            if M * (N - 2) <= BF16_SECOND_ORDER_FUSED_MAX:
                out2 = torch.empty((M, N - 2), device=input.device, dtype=dtype)
                _launch_second_order(x2, out2, bf16=True)
            else:
                # Two first-order passes preserve the per-stage bf16 rounding
                # of the native composite without large-tile bit rounding.
                mid = torch.empty((M, N - 1), device=input.device, dtype=dtype)
                _launch_first_order(x2, mid, N - 1)
                out2 = torch.empty((M, N - 2), device=input.device, dtype=dtype)
                _launch_first_order(mid, out2, N - 2)
            return torch.moveaxis(out2.reshape(out_shape), -1, dim)

    out2 = x2
    for _ in range(n):
        out2 = _first_order_sub(out2)
    return torch.moveaxis(out2.reshape(out_shape), -1, dim)
