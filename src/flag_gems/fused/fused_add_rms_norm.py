# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.fast_launcher import int_spec, launch_compiled_kernel

logger = logging.getLogger(__name__)
_GET_DEVICE = getattr(torch._C, "_cuda_getDevice", torch.cuda.current_device)
_ADD_RMS_META = {(w, 1): {"num_warps": w, "num_stages": 1} for w in (1, 2, 4, 8)}


# Single-pass in-place residual addition + RMSNorm kernel (`N <= 8192`):
#   - Accumulates `input + residual` in FP32, writes back updated `residual` in-place,
#     and normalizes in registers without re-reading `residual` from global memory.
#   - `EVEN_N=True` eliminates predicate mask generation when `N == BLOCK_SIZE`, and
#     `(x * rrms * w.to(cdtype)).to(input_dtype)` preserves FP32 multiply precision.
@libentry()
@triton.jit(do_not_specialize=["eps"])
def fused_add_rms_norm_kernel(
    input_ptr,
    residual_ptr,
    w_ptr,
    in_stride_r,
    in_stride_c,
    r_stride_r,
    r_stride_c,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
    EVEN_N: tl.constexpr = False,
):
    """Single-pass in-place residual add + RMSNorm kernel for rows fitting in one CTA."""
    if tl.constexpr(input_ptr.dtype.element_ty == tl.float16) or tl.constexpr(
        input_ptr.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = input_ptr.dtype.element_ty

    # Promote program_id to int64 to avoid 32-bit pointer overflow on large batches.
    pid = tl.program_id(0).to(tl.int64)
    input_ptr += pid * in_stride_r
    residual_ptr += pid * r_stride_r
    cols = tl.arange(0, BLOCK_SIZE)

    if EVEN_N:
        # Unmasked fast path when N is an exact power-of-two matching BLOCK_SIZE.
        x = tl.load(input_ptr + cols * in_stride_c).to(cdtype) + tl.load(
            residual_ptr + cols * r_stride_c
        ).to(cdtype)
        tl.store(residual_ptr + cols * r_stride_c, x.to(residual_ptr.dtype.element_ty))
        rrms = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / N + eps)
        w = tl.load(w_ptr + cols)
        tl.store(
            input_ptr + cols * in_stride_c,
            (x * rrms * w.to(cdtype)).to(input_ptr.dtype.element_ty),
        )
    else:
        mask = cols < N
        x = tl.load(input_ptr + cols * in_stride_c, mask, other=0.0).to(
            cdtype
        ) + tl.load(residual_ptr + cols * r_stride_c, mask, other=0.0).to(cdtype)
        tl.store(
            residual_ptr + cols * r_stride_c,
            x.to(residual_ptr.dtype.element_ty),
            mask=mask,
        )
        rrms = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / N + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0)
        tl.store(
            input_ptr + cols * in_stride_c,
            (x * rrms * w.to(cdtype)).to(input_ptr.dtype.element_ty),
            mask=mask,
        )


@libentry()
@triton.jit(do_not_specialize=["eps"])
def fused_add_rms_norm_loop_kernel(
    input_ptr,
    residual_ptr,
    w_ptr,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    """Two-pass looped in-place residual add + RMSNorm kernel for wide rows (`N > 8192`)."""
    if tl.constexpr(input_ptr.dtype.element_ty == tl.float16) or tl.constexpr(
        input_ptr.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = input_ptr.dtype.element_ty

    pid = tl.program_id(0).to(tl.int64)
    row_start = pid * N
    var_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    num_steps = tl.cdiv(N, BLOCK_SIZE)

    # Pass 1: update residual in-place with `input + residual` and accumulate sum of squares.
    for step in range(0, num_steps):
        cols = step * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(input_ptr + row_start + cols, mask=mask, other=0.0).to(
            cdtype
        ) + tl.load(residual_ptr + row_start + cols, mask=mask, other=0.0).to(cdtype)
        tl.store(
            residual_ptr + row_start + cols,
            x.to(residual_ptr.dtype.element_ty),
            mask=mask,
        )
        var_acc += x * x

    # Pass 2: re-read updated residual, normalize with `rrms`, and write scaled output to input.
    rrms = 1.0 / tl.sqrt(tl.sum(var_acc) / N + eps)
    for step in range(0, num_steps):
        cols = step * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(residual_ptr + row_start + cols, mask=mask, other=0.0).to(cdtype)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0)
        tl.store(
            input_ptr + row_start + cols,
            (x * rrms * w.to(cdtype)).to(input_ptr.dtype.element_ty),
            mask=mask,
        )


def fused_add_rms_norm(x, residual, normalized_shape, weight, eps=1e-5):
    """In-place fused residual addition and RMS normalization.

    Uses a single-pass VGPR-resident kernel launched via `launch_compiled_kernel`
    C-wrapper bypass when `N <= 8192`, falling back to a 2-pass loop kernel for wider rows.
    """
    logger.debug("GEMS FUSED_ADD_RMS_NORM FORWARD")
    dim = x.ndim - len(normalized_shape)
    M, N = math.prod(x.shape[:dim]), math.prod(normalized_shape)
    if M == 0 or N == 0:
        return x, residual
    x = x if x.is_contiguous() else x.contiguous()
    residual = residual if residual.is_contiguous() else residual.contiguous()
    weight = weight if weight.is_contiguous() else weight.contiguous()

    if N <= 8192 and x.is_cuda:
        block_size = max(64, triton.next_power_of_2(N))
        even_n = N == block_size
        num_warps, eps_f = min(max(block_size // 256, 1), 8), float(eps)
        dev_idx = x.device.index if x.device.index is not None else _GET_DEVICE()
        aligned_16 = (
            (x.data_ptr() | residual.data_ptr() | weight.data_ptr()) & 15
        ) == 0
        spec_key = (
            "fused_add_rms_norm",
            dev_idx,
            x.dtype,
            int_spec(N),
            block_size,
            even_n,
            num_warps,
        )
        rt_args = (x, residual, weight, N, 1, N, 1, N, eps_f)
        full_args = (*rt_args, block_size, even_n)
        if launch_compiled_kernel(
            spec_key,
            M,
            dev_idx,
            aligned_16,
            fused_add_rms_norm_kernel,
            rt_args,
            full_args,
            _ADD_RMS_META[(num_warps, 1)],
            disallow_when_profiling=True,
        ):
            return x, residual
        with torch_device_fn.device(x.device):
            fused_add_rms_norm_kernel[(M,)](
                *rt_args,
                BLOCK_SIZE=block_size,
                EVEN_N=even_n,
                num_warps=num_warps,
                num_stages=1,
            )
        return x, residual

    with torch_device_fn.device(x.device):
        fused_add_rms_norm_loop_kernel[(M,)](x, residual, weight, N, float(eps), 2048)
    return x, residual
