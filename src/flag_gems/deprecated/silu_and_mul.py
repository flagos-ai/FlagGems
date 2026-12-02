# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.fast_launcher import int_spec, launch_compiled_kernel

logger = logging.getLogger(__name__)
_GET_DEVICE = getattr(torch._C, "_cuda_getDevice", torch.cuda.current_device)
_SILU_META = {(w, 1): {"num_warps": w, "num_stages": 1} for w in (2, 4)}


# Row-strided 2D `silu(A) * B` kernel bypassing `@pointwise_dynamic`:
# Supports non-contiguous outer row strides (`stride_am`, `stride_bm` != `N`) as long as the
# innermost dimension is unit-strided (`stride(-1) == 1`). This directly handles `gate, up =
# gate_up.chunk(2, dim=-1)` views (`stride(-2) == 2 * N`) with zero `.contiguous()` copies
# and zero `@pointwise_dynamic` Python stride/broadcast inspection overhead.
@triton.jit
def _silu_and_mul_row_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    stride_am,
    stride_bm,
    stride_om,
    N,
    BLOCK_N: tl.constexpr,
):
    """Compute `silu(A) * B` per row over arbitrary outer row strides with unit inner stride."""
    row_id = tl.program_id(0).to(tl.int64)
    for start_n in range(0, N, BLOCK_N):
        cols = start_n + tl.arange(0, BLOCK_N)
        mask = cols < N
        a = tl.load(a_ptr + row_id * stride_am + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        b = tl.load(b_ptr + row_id * stride_bm + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        out_val = ((a * tl.sigmoid(a)) * b).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row_id * stride_om + cols, out_val, mask=mask)


def _as_2d_last_contig(
    t: torch.Tensor, M: int, N: int
) -> tuple[torch.Tensor, int] | None:
    """Collapse leading dimensions into `(M, N)` with uniform `row_stride` if `stride(-1) == 1`."""
    if t.stride(-1) != 1:
        return None
    if t.ndim == 1:
        return t.view(1, N), N
    if t.ndim == 2:
        return t, int(t.stride(0))
    # Verify outer dimensions form a single contiguous progression of `row_stride`.
    row_stride = int(t.stride(-2))
    expected = row_stride
    for dim in range(t.ndim - 3, -1, -1):
        expected *= int(t.shape[dim + 1])
        if int(t.shape[dim]) > 1 and int(t.stride(dim)) != expected:
            return None
    return t.as_strided((M, N), (row_stride, 1)), row_stride


def _try_fast_silu_and_mul(
    A: torch.Tensor, B: torch.Tensor, out: torch.Tensor | None
) -> torch.Tensor | None:
    """Try row-strided 2D `silu(A) * B` C-wrapper fast path; return `None` to fall back."""
    if (
        not A.is_cuda
        or not B.is_cuda
        or A.ndim == 0
        or A.shape != B.shape
        or A.dtype != B.dtype
        or A.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return None
    if A.numel() == 0:
        return out if out is not None else torch.empty_like(A)

    N = int(A.shape[-1])
    M = int(A.numel() // N)
    a_view = _as_2d_last_contig(A, M, N)
    b_view = _as_2d_last_contig(B, M, N)
    if a_view is None or b_view is None:
        return None
    if out is None:
        out = torch.empty(A.shape, dtype=A.dtype, device=A.device)
        o_view: tuple[torch.Tensor, int] | None = (out.view(M, N), N)
    else:
        if out.shape != A.shape or out.dtype != A.dtype or not out.is_cuda:
            return None
        o_view = _as_2d_last_contig(out, M, N)
        if o_view is None:
            return None

    (a_2d, sa), (b_2d, sb), (out_2d, so) = a_view, b_view, o_view
    block_n = 1024 if N >= 1024 else max(64, triton.next_power_of_2(N))
    warps = 4 if block_n >= 512 else 2
    dev_idx = A.device.index if A.device.index is not None else _GET_DEVICE()
    ptr_mask = a_2d.data_ptr() | b_2d.data_ptr() | out_2d.data_ptr()
    spec_key = (
        "silu_and_mul_row",
        dev_idx,
        A.dtype,
        int_spec(sa),
        int_spec(sb),
        int_spec(so),
        int_spec(N),
        block_n,
        warps,
    )
    rt_args = (a_2d, b_2d, out_2d, sa, sb, so, N)
    if not launch_compiled_kernel(
        spec_key,
        M,
        dev_idx,
        (ptr_mask & 15) == 0,
        _silu_and_mul_row_kernel,
        rt_args,
        (*rt_args, block_n),
        _SILU_META[(warps, 1)],
        disallow_when_profiling=True,
    ):
        with torch_device_fn.device(A.device):
            _silu_and_mul_row_kernel[(M,)](
                *rt_args, BLOCK_N=block_n, num_warps=warps, num_stages=1
            )
    return out


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def silu_and_mul_kernel(x, y):
    x_fp32 = x.to(tl.float32)
    x_silu = tl.fdiv(x_fp32, (1.0 + tl.exp(-x_fp32)))
    return x_silu * y


@pointwise_dynamic(
    promotion_methods=[(0, 1, 2, "DEFAULT"), (0, 1, 2, "DEFAULT")], num_outputs=2
)
@triton.jit
def silu_and_mul_grad_kernel(x, y, dgrad):
    x_fp32 = x.to(tl.float32)
    sig = 1 / (1 + tl.exp(-x_fp32))
    x_silu = x_fp32 * sig
    d_x_silu = sig * (1 + x_fp32 * (1 - sig))
    dx = d_x_silu * dgrad * y
    dy = dgrad * x_silu
    return dx, dy


class SiluAndMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, B):
        ctx.save_for_backward(A, B)
        logger.debug("GEMS SILU_AND_MUL_FORWARD")
        return silu_and_mul_kernel(A, B)

    def backward(ctx, grad_output):
        A, B = ctx.saved_tensors
        logger.debug("GEMS SILU_AND_MUL_BACKWARD")
        grad_A, grad_B = silu_and_mul_grad_kernel(A, B, grad_output)
        return grad_A, grad_B


def silu_and_mul(A, B):
    """Compute `silu(A) * B`, using the row-strided fast path during inference."""
    # Bypass autograd Function overhead when neither input requires gradients.
    if not (torch.is_grad_enabled() and (A.requires_grad or B.requires_grad)):
        fast = _try_fast_silu_and_mul(A, B, None)
        if fast is not None:
            return fast
    return SiluAndMul.apply(A, B)


def silu_and_mul_out(A, B, out):
    """Compute `silu(A) * B` into `out`, using the row-strided fast path when eligible."""
    logger.debug("GEMS SILU AND MUL OUT")
    fast = _try_fast_silu_and_mul(A, B, out)
    if fast is not None:
        return fast
    silu_and_mul_kernel(A, B, out0=out)
    return out
