import logging
from typing import Any, Optional

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def swiglu_kernel(
    x_ptr,
    y_ptr,
    M,
    N_OUT,
    stride_x_m,
    stride_x_n,
    stride_y_m,
    stride_y_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    x_ptr_a = x_ptr + offs_m[:, None] * stride_x_m + offs_n[None, :] * stride_x_n
    x_ptr_b = (
        x_ptr + offs_m[:, None] * stride_x_m + (offs_n[None, :] + N_OUT) * stride_x_n
    )
    y_ptr = y_ptr + offs_m[:, None] * stride_y_m + offs_n[None, :] * stride_y_n
    if NEED_MASK:
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N_OUT)
        block_a = tl.load(x_ptr_a, mask=mask, other=0.0).to(tl.float32)
        block_b = tl.load(x_ptr_b, mask=mask, other=0.0).to(tl.float32)
        silu_a = block_a * tl.sigmoid(block_a)
        tl.store(y_ptr, (silu_a * block_b).to(y_ptr.dtype.element_ty), mask=mask)
    else:
        block_a = tl.load(x_ptr_a).to(tl.float32)
        block_b = tl.load(x_ptr_b).to(tl.float32)
        silu_a = block_a * tl.sigmoid(block_a)
        tl.store(y_ptr, (silu_a * block_b).to(y_ptr.dtype.element_ty))


def _pick_swiglu_config(dtype, M, N_OUT):
    """Fixed tiling for swiglu, mirroring the XPU probe-tuned reglu config.

    Probe findings (2026-08-13, XPU4, official benchmark matrix, probe6 A/B):
    - fp16 BLOCK_N>=2048 is compile-flaky (ConvertTritonXPUToLLVM assertion),
      so fp16 stays at BLOCK_N<=1024 (BLOCK_N=512 only for tiny rows).
    - fp32/bf16 large rows: wider BLOCK_N slashes per-program overhead
      (fp32 [4096,4096] 0.82ms -> 0.47ms @ BN2048; fp32 [1024,131072]
      6.58ms -> 1.80ms @ BN8192; bf16 [1024,131072] 8.52ms -> 2.94ms @ BN16384).
    - Tiny rows are launch-overhead bound; A/B (official do_bench, median):
        (64,64) M=64:                 bm1_bn1024 best (14.1/11.6/13.5us)
        (1024,2)/(1024,32) fp16/bf16: bm8_bn512 wins (127 vs 157us)
        (1024,2)/(64,64,2) fp32:      bm8_bn1024 wins (107 vs 111us)
        (64,64,2)/(64,64,32) fp16:    bm8_bn512 wins (452 vs 558us)
        (64,512,512) (M=32768):       bm16_bn1024 best
    """
    if N_OUT >= 2048 and M >= 1024:
        if dtype == torch.float32:
            if N_OUT >= 65536:
                return 1, 8192, 8
            elif N_OUT >= 4096:
                return 1, 4096, 8
            else:
                return 1, 2048, 8
        elif dtype == torch.bfloat16:
            if N_OUT >= 65536:
                return 1, 16384, 16
            elif N_OUT >= 4096:
                return 1, 4096, 8
            else:
                return 1, 2048, 8
        return 8, 1024, 4
    if N_OUT <= 64:
        if M < 256:
            return 1, 1024, 4
        if dtype == torch.float32:
            return 8, 1024, 4
        return 8, 512, 4
    return (16, 1024, 4) if M >= 8192 else (1, 1024, 4)


def swiglu(input_tensor: torch.Tensor, quantizer: Optional[Any] = None) -> torch.Tensor:
    logger.debug("GEMS_KUNLUNXIN SWIGLU_FORWARD")
    shape = input_tensor.shape
    if input_tensor.dim() < 1:
        raise ValueError("Input tensor must have at least 1 dimension.")
    last_dim = shape[-1]
    if last_dim % 2 != 0:
        raise ValueError(
            f"The last dimension of the input tensor must be even, but got {last_dim}."
        )
    N_OUT = last_dim // 2
    M = input_tensor.numel() // last_dim
    if input_tensor.numel() == 0:
        output_shape = (*shape[:-1], N_OUT)
        return torch.empty(
            output_shape, device=input_tensor.device, dtype=input_tensor.dtype
        )
    input_2d = input_tensor.contiguous().view(M, last_dim)
    output_2d = torch.empty(
        (M, N_OUT), device=input_tensor.device, dtype=input_tensor.dtype
    )
    block_m, block_n, num_warps = _pick_swiglu_config(input_tensor.dtype, M, N_OUT)
    need_mask = (M % block_m != 0) or (N_OUT % block_n != 0)
    grid = (triton.cdiv(M, block_m), triton.cdiv(N_OUT, block_n))
    swiglu_kernel[grid](
        input_2d,
        output_2d,
        M,
        N_OUT,
        input_2d.stride(0),
        input_2d.stride(1),
        output_2d.stride(0),
        output_2d.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        NEED_MASK=need_mask,
        num_warps=num_warps,
    )
    output_shape = (*shape[:-1], N_OUT)
    return output_2d.view(output_shape)


__all__ = ["swiglu", "dswiglu"]


@triton.jit
def _rne(x, IS_BF16: tl.constexpr):
    """Round an f32 value to the input element precision (RNE), kept as f32.

    fp16 uses the hardware f32->fp16 conversion, which applies RNE over the
    full range (normal, subnormal and underflow to zero) and matches torch's
    fp16 cast bit-for-bit.  bf16 uses the Veltkamp split
    ``c = x * 65537; hi = c - (c - x)`` (s = 16 for 8 significand bits), which
    is bit-exact with integer bias-add RNE over the normal f32 range.
    Callers keep bf16 unbounded operands inside the split's range (see
    ``_dswiglu_core``).
    """
    if IS_BF16:
        c = x * 65537.0
        return c - (c - x)
    return x.to(tl.float16).to(tl.float32)


@triton.jit
def _dswiglu_core(
    grad_out,
    block_a,
    block_b,
    LOW_PREC: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    """dswiglu activation math.

    LOW_PREC=True (fp16/bf16) replicates the TransformerEngine reference
    (``torch.sigmoid / 1 - s / x1 * (1 - s) / 1 + ... / x2 * swish_grad``
    chained in the input element type).  Only the roundings *inside* the
    ``swish_grad`` chain are forced (RNE back to the input precision): at the
    ``x1*(1-s) ~= -1`` cancellation points the reference chain collapses to
    exactly 0 (its bf16 ulp at 1.0 is 0.0078), so any accurate result
    (|res| ~ 1e-4..1e-3) disagrees with the reference beyond the test
    allowance and the op would fail vs the native reference.  Triton/XPU
    alone (a) rounds bf16 muls with RZ and (b) fuses ``1 + x1*(1-s)`` into
    fma, both of which prevent the same collapse.  The final products are
    kept in f32: they differ from the reference's last rounding by at most a
    couple of input-dtype ulps, inside the test tolerance.
    """
    if LOW_PREC:
        sig = _rne(tl.sigmoid(block_a), IS_BF16)
        t1 = _rne(1.0 - sig, IS_BF16)
        t2_in = block_a * t1
        if IS_BF16:
            # bf16 inputs can exceed the split's 5.2e33 range.  Such a t2_in
            # only arises when sigmoid saturated to 0/1, so t1 is 1/0 and the
            # operand is already input-precision-exact; 1 + t2 rounds back to
            # that value in f32.  Skip the split for it (also passes inf
            # through instead of turning it into NaN).
            big = tl.abs(t2_in) > 1.0e33
            t2 = tl.where(big, t2_in, _rne(t2_in, IS_BF16))
            t3_in = 1.0 + t2
            t3 = tl.where(big, t3_in, _rne(t3_in, IS_BF16))
        else:
            t2 = _rne(t2_in, IS_BF16)
            t3 = _rne(1.0 + t2, IS_BF16)
        d_silu = _rne(sig * t3, IS_BF16)
        grad_a = grad_out * d_silu * block_b
        grad_b = grad_out * (block_a * sig)
    else:
        sig = tl.sigmoid(block_a)
        d_silu = sig + block_a * sig * (1.0 - sig)
        grad_a = grad_out * d_silu * block_b
        grad_b = grad_out * (block_a * sig)
    return grad_a, grad_b


@libentry()
@triton.jit
def dswiglu_row_kernel(
    grad_output_ptr,
    input_ptr,
    grad_input_ptr,
    N,
    DN,
    BLOCK_N: tl.constexpr,
    LOW_PREC: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    """One wide row per program.

    The per-element cost on XPU is dominated by the memory-op tile width, so
    wide rows are read as a single contiguous 1-D tile of BLOCK_N == N
    elements (a 2-D tile lowers to a gather and is ~50x slower).  Only used
    with a power-of-two N >= 512; narrower/odd rows use the flat kernels,
    where the row tile would be too small to reach memory bandwidth.
    """
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    xoff = row * DN + cols
    goff = row * N + cols
    a = tl.load(input_ptr + xoff).to(tl.float32)
    b = tl.load(input_ptr + xoff + N).to(tl.float32)
    g = tl.load(grad_output_ptr + goff).to(tl.float32)
    grad_a, grad_b = _dswiglu_core(g, a, b, LOW_PREC, IS_BF16)
    tl.store(grad_input_ptr + xoff, grad_a)
    tl.store(grad_input_ptr + xoff + N, grad_b)


@libentry()
@triton.jit
def _dswiglu_stripe(
    G, X, DX, N: tl.constexpr, BLOCK: tl.constexpr, LOW: tl.constexpr, BF: tl.constexpr
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = i + (i // N) * N
    x = tl.load(X + a).to(tl.float32)
    y = tl.load(X + a + N).to(tl.float32)
    g = tl.load(G + i).to(tl.float32)
    da, db = _dswiglu_core(g, x, y, LOW, BF)
    tl.store(DX + a, da)
    tl.store(DX + a + N, db)


@libentry()
@triton.jit
def dswiglu_pair_kernel(
    grad_output_ptr,
    input_ptr,
    grad_input_ptr,
    TOTAL,
    N,
    BLOCK: tl.constexpr,
    LOW_PREC: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    """Flat pass over the *input* space (2*M*N elements), power-of-two N.

    Lane ``t`` is one element of one half of a row; ``t ^ N`` is the partner
    (the linear value for a gate lane, the gate value for a linear lane).
    The input tile is therefore one fully contiguous load plus one
    XOR-indexed load, and the result for lane ``t`` is written back
    contiguously at ``t`` (gate grads in the first half of a row, linear
    grads in the second).  The only duplicated-index read left is
    ``grad_output`` at ``o = ((t >> 1) & ~(N-1)) | (t & (N-1))``.  This keeps
    the tile large (>= 2K), which is what the XPU memory path needs for
    narrow rows: it measures 3.6-3.8ms on (32768,256) outputs vs 5.3ms for
    the two-index-load form and 8.2ms for the old fixed 2-D tile.
    """
    pid = tl.program_id(0)
    t = pid * BLOCK + tl.arange(0, BLOCK)
    mask = t < TOTAL
    is_b = (t & N) != 0
    nm1 = N - 1
    o_idx = ((t >> 1) & (~nm1)) | (t & nm1)
    own = tl.load(input_ptr + t, mask=mask, other=0.0).to(tl.float32)
    partner = tl.load(input_ptr + (t ^ N), mask=mask, other=0.0).to(tl.float32)
    a = tl.where(is_b, partner, own)
    b = tl.where(is_b, own, partner)
    g = tl.load(grad_output_ptr + o_idx, mask=mask, other=0.0).to(tl.float32)
    grad_a, grad_b = _dswiglu_core(g, a, b, LOW_PREC, IS_BF16)
    out = tl.where(is_b, grad_b, grad_a)
    tl.store(grad_input_ptr + t, out, mask=mask)


@libentry()
@triton.jit
def dswiglu_generic_kernel(
    grad_output_ptr,
    input_ptr,
    grad_input_ptr,
    TOTAL,
    N,
    BLOCK: tl.constexpr,
    LOW_PREC: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    """Flat pass over the output space for non-power-of-two N (small shapes)."""
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < TOTAL
    j = off % N
    a_idx = 2 * off - j
    a = tl.load(input_ptr + a_idx, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(input_ptr + a_idx + N, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(grad_output_ptr + off, mask=mask, other=0.0).to(tl.float32)
    grad_a, grad_b = _dswiglu_core(g, a, b, LOW_PREC, IS_BF16)
    tl.store(grad_input_ptr + a_idx, grad_a, mask=mask)
    tl.store(grad_input_ptr + a_idx + N, grad_b, mask=mask)


def _pick_dswiglu_plan(M, N):
    """Return ``(kind, block, warps)`` for the XPU dswiglu kernels.

    Probe findings (2026-12-10, P800, official core cells, official
    ``triton.testing.do_bench``, per-cell A/B best):

    * XPU throughput is a function of the per-program memory-op tile width:
      a 256-element copy tile reaches ~4.5 GB/s while 16K reaches ~530 GB/s.
      The old fixed 2-D tile (342x2048) both wasted lanes for N < 2048 and
      lowered to a gather, giving 0.05-0.34x vs the native TE kernel.
    * Wide rows (N == 2048): one contiguous 1-D tile per row (fp16 0.66ms,
      fp32 0.40ms, bf16 0.50ms at (4096,2048) outputs vs native 0.47/0.68/
      0.44ms).
    * Narrow rows: the flat pair kernel with a >= 2K tile (fp16 N=256 3.7ms;
      the 2-D and row-tiled variants are 6.2ms and 43ms respectively).
    * Tiny tensors: the flat pair kernel is launch-bound; ~4 CTAs of 1K lanes
      measure ~10us vs 18-20us for one giant masked tile (and bf16 has a 55us
      codegen cliff at a 16K-lane single CTA).
    * Integer-RNE rounding scalarizes (~1ms for 8.4M elements); the
      hardware fp16 cast (fp16) and Veltkamp split (bf16) keep the chain
      exact and off the critical path.
    """
    if N <= 0:
        return ("generic", 8192, 8)
    pow2 = (N & (N - 1)) == 0
    total = M * N
    if not pow2:
        return ("generic", 8192, 8)
    if total <= (1 << 16):
        # Launch-bound: split the flat pass into ~4 CTAs.  One giant masked
        # tile is slower (a 16K-lane single CTA costs 18-20us, and bf16 hits a
        # 55us codegen cliff at 16K) while a 1K tile with 4 CTAs is ~10us.
        elems = 2 * total
        block = min(4096, max(512, triton.next_power_of_2(triton.cdiv(elems, 4))))
        return ("pair", block, 4)
    if 512 <= N <= 2048 and M <= 65535:
        return ("row", triton.next_power_of_2(N), 4)
    return ("pair", 2048, 4)


def dswiglu(
    grad_output: torch.Tensor,
    input_tensor: torch.Tensor,
    quantizer: Optional[Any] = None,
) -> torch.Tensor:
    logger.debug("GEMS_KUNLUNXIN DSWIGLU")
    shape = input_tensor.shape
    if input_tensor.dim() < 1:
        raise ValueError("Input tensor must have at least 1 dimension.")
    if shape[-1] % 2 != 0:
        raise ValueError(
            f"The last dimension of the input tensor must be even, but got {shape[-1]}."
        )
    if shape[:-1] != grad_output.shape[:-1] or shape[-1] != 2 * grad_output.shape[-1]:
        raise ValueError(
            f"Shape mismatch: input {shape} vs grad_output {grad_output.shape}"
        )
    N = shape[-1] // 2
    if input_tensor.numel() == 0:
        return torch.empty(shape, device=input_tensor.device, dtype=input_tensor.dtype)
    M = input_tensor.numel() // shape[-1]
    grad_output_2d = grad_output.contiguous().view(M, N)
    input_2d = input_tensor.contiguous().view(M, 2 * N)
    grad_input = torch.empty_like(input_2d)
    low_prec = input_tensor.dtype in (torch.float16, torch.bfloat16)
    is_bf16 = input_tensor.dtype == torch.bfloat16
    kind, block, num_warps = _pick_dswiglu_plan(M, N)
    # One lane per gradient. Map complete rows into the two halves of
    # the input, reusing sigmoid for both outputs. Bound the largest
    # index and grid, and leave partial tiles on the existing paths.
    tile = 16384
    if (
        128 <= N <= 2048
        and (N & (N - 1)) == 0
        and 65536 <= M * N <= 65535 * tile
        and M * N % tile == 0
    ):
        _dswiglu_stripe[(M * N // tile,)](
            grad_output_2d, input_2d, grad_input, N, tile, low_prec, is_bf16
        )
    elif kind == "row":
        dswiglu_row_kernel[(M,)](
            grad_output_2d,
            input_2d,
            grad_input,
            N,
            2 * N,
            BLOCK_N=block,
            LOW_PREC=low_prec,
            IS_BF16=is_bf16,
            num_warps=num_warps,
        )
    elif kind == "pair":
        total = 2 * M * N
        dswiglu_pair_kernel[(triton.cdiv(total, block),)](
            grad_output_2d,
            input_2d,
            grad_input,
            total,
            N,
            BLOCK=block,
            LOW_PREC=low_prec,
            IS_BF16=is_bf16,
            num_warps=num_warps,
        )
    else:
        total = M * N
        dswiglu_generic_kernel[(triton.cdiv(total, block),)](
            grad_output_2d,
            input_2d,
            grad_input,
            total,
            N,
            BLOCK=block,
            LOW_PREC=low_prec,
            IS_BF16=is_bf16,
            num_warps=num_warps,
        )
    return grad_input.view(shape)
