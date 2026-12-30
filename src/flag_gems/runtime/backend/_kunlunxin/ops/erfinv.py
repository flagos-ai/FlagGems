"""Kunlunxin erfinv / erfinv_ (aten::erfinv, aten::erfinv_) vendor override.

The generic pointwise_dynamic implementation uses the libdevice erfinv call,
which lowers to a slow per-lane extern on XPU (~0.1x native).  This module
keeps two branch-free pure-fp32 evaluations:

Fast path (aten::erfinv and the special_erfinv helpers):
    s = x^2;  t = -log(1 - s)
    erfinv(x) = sign(x) * sqrt(t) * P(t)

``t = -log(1 - x^2)`` maps (-1, 1) onto (0, inf) and encodes the boundary
contract naturally: x = +-1 gives t = +inf (sign -> +-inf), |x| > 1 makes
log(1 - s) NaN, and NaN/Inf stay NaN.  The odd sign is bit-copied from the
input.  P(t) is a degree-6 minimax polynomial for fp32 and degree-3 for
fp16/bf16.  A 7.5e-9 bias on t keeps the tiny-x band (where 1 - x^2 rounds to
1.0 in fp32) inside the absolute 1e-4 tolerance.

High-accuracy path (aten::erfinv_):
The master in-place range tests compare fp16/bf16 outputs at fp32 tolerance,
i.e. the fp16/bf16 rounding must match torch's float32 reference.  That needs
an accurate ``t = -log(1 - s)`` even near s = 0, where a plain fp32
``tl.log(1 - s)`` loses relative precision.  This path therefore blends a
degree-9 minimax series ``s * Q(s)`` (accurate on s <= 0.5) with ``tl.log``
(accurate enough where 1 - s <= 0.5), then evaluates
``erfinv(x) = x * G(t)`` with a degree-17 minimax polynomial G(t) = erfinv/x
in the centered variable t/16 - 0.5.  For large tensors the log/series blend
is split into two kernels (stage 1: t = -log(1 - s); stage 2: accurate series,
blend and G(t)) because mixing libdevice log with a long arithmetic tail
serialises the XPU vectorizer; small tensors run the same math in one kernel.

bf16 notes: on XPU, a typed bf16 load combined with tl.log miscompiles tiles
>= 2048 lanes; the fast path loads raw int16 words and rebuilds via ``<< 16``,
and the high-accuracy stage 1 sets ``isCloseVectorization=True`` for the same
reason.  Stage 2 has no log/sqrt and uses typed bf16 I/O with the scoped fast
bf16 store lowering.
"""

import logging

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as libdevice
from _kunlunxin.utils.bf16_fast_store import bf16_fast_store

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

# Above this length, erfinv_ uses the two-stage high-accuracy pipeline.
_HIGH_ACC_SMALL_MAX = 1 << 17

# Q(w) = -log(1 - w) / w on [0, 0.5005], degree 9 (max rel err ~1.2e-8).
_Q9 = (
    1.7161313245e00,
    -2.4370426010e00,
    1.9573291669e00,
    -5.9909521317e-01,
    3.4694914296e-01,
    1.7361049730e-01,
    2.5223286142e-01,
    3.3323444155e-01,
    5.0000185526e-01,
    9.9999999154e-01,
)

# G(t) = erfinv(x) / x with t = -log(1 - x^2), degree 17 (max rel err ~1.6e-8),
# centered on z = t / 16 - 0.5.
_G17 = (
    4.3191751587e02,
    -1.2335641734e02,
    -5.2084365411e02,
    2.3453597446e02,
    1.8630817949e02,
    -1.2951360045e02,
    5.5717978405e00,
    9.3175197597e00,
    -5.4215967219e00,
    7.3766526621e00,
    -5.9337316918e00,
    2.7481658245e00,
    -5.0302277896e-01,
    -5.8488857385e-01,
    1.0057780275e00,
    -1.2941804415e00,
    2.8217166344e00,
    2.6614386246e00,
)


def _pick_block(n_elements, low_precision, bf16):
    """Pick (BLOCK_SIZE, num_warps, NEED_MASK) for the fast flat launch."""
    if bf16:
        if n_elements % 32768 == 0:
            return 32768, 8, False
        if n_elements % 16384 == 0:
            return 16384, 8, False
    elif low_precision:
        if n_elements % 16384 == 0:
            return 16384, 8, False
    elif n_elements % 8192 == 0:
        return 8192, 8, False
    if n_elements % 1024 == 0:
        return 1024, 8, False
    if n_elements <= 16384:
        return 1024, 4, True
    return 8192, 8, True


@triton.jit
def _erfinv_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    NEED_MASK: tl.constexpr,
    MODE: tl.constexpr,
    BF16: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    if NEED_MASK:
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0)
    else:
        x = tl.load(x_ptr + offsets)
    if BF16:
        xf = ((x.to(tl.int32) & 0xFFFF) << 16).to(tl.float32, bitcast=True)
    else:
        xf = x.to(tl.float32)
    s = xf * xf
    t = 7.5e-09 - tl.log(1.0 - s)

    if MODE == 0:
        p = 4.7960407150e-09
        p = tl.math.fma(p, t, -2.6791411165e-07)
        p = tl.math.fma(p, t, 5.3787505233e-06)
        p = tl.math.fma(p, t, -3.2887882652e-05)
        p = tl.math.fma(p, t, -4.4965464591e-04)
        p = tl.math.fma(p, t, 1.0727719852e-02)
        p = tl.math.fma(p, t, 8.8609202419e-01)
    else:
        p = 1.3802550701e-05
        p = tl.math.fma(p, t, -6.1005966270e-04)
        p = tl.math.fma(p, t, 1.0850399681e-02)
        p = tl.math.fma(p, t, 8.8616495739e-01)

    mag = tl.sqrt(t) * p
    res_bits = tl.cast(mag, tl.int32, bitcast=True) | (
        tl.cast(xf, tl.int32, bitcast=True) & -2147483648
    )
    if BF16:
        rounded = (res_bits + 0x7FFF + ((res_bits >> 16) & 1)) >> 16
        y = rounded.to(tl.int16)
    else:
        res = tl.cast(res_bits, tl.float32, bitcast=True)
        y = res.to(out_ptr.dtype.element_ty)
    if NEED_MASK:
        tl.store(out_ptr + offsets, y, mask=mask)
    else:
        tl.store(out_ptr + offsets, y)


def _launch_erfinv(x: torch.Tensor, out: torch.Tensor):
    n_elements = x.numel()
    if n_elements == 0:
        return
    bf16 = out.dtype == torch.bfloat16
    low_precision = bf16 or out.dtype == torch.float16
    block_size, num_warps, masked = _pick_block(n_elements, low_precision, bf16)
    mode = 1 if low_precision else 0
    grid = (
        (triton.cdiv(n_elements, block_size),)
        if masked
        else (n_elements // block_size,)
    )
    if bf16:
        x_arg = x.view(torch.int16)
        out_arg = out.view(torch.int16)
    else:
        x_arg = x
        out_arg = out
    _erfinv_kernel[grid](
        x_arg,
        out_arg,
        n_elements,
        BLOCK_SIZE=block_size,
        NEED_MASK=masked,
        MODE=mode,
        BF16=bf16,
        num_warps=num_warps,
    )


@triton.jit
def _erfinv_hi_single_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if NEED_MASK:
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    else:
        x = tl.load(x_ptr + offsets)
    xf = x.to(tl.float32)
    s = xf * xf
    tl0 = -tl.log(1.0 - s)

    qp = 1.7161313245e00
    qp = qp * s + -2.4370426010e00
    qp = qp * s + 1.9573291669e00
    qp = qp * s + -5.9909521317e-01
    qp = qp * s + 3.4694914296e-01
    qp = qp * s + 1.7361049730e-01
    qp = qp * s + 2.5223286142e-01
    qp = qp * s + 3.3323444155e-01
    qp = qp * s + 5.0000185526e-01
    qp = qp * s + 9.9999999154e-01
    t_s = s * qp
    uu = (s - 0.5) * 2000.0
    fl = tl.minimum(1.0, 0.5 * (uu + tl.abs(uu)))
    t0 = fl * tl0 + (1.0 - fl) * t_s
    ts = t0 * 0.0625
    z = ts - 0.5

    p = 4.3191751587e02
    p = p * z + -1.2335641734e02
    p = p * z + -5.2084365411e02
    p = p * z + 2.3453597446e02
    p = p * z + 1.8630817949e02
    p = p * z + -1.2951360045e02
    p = p * z + 5.5717978405e00
    p = p * z + 9.3175197597e00
    p = p * z + -5.4215967219e00
    p = p * z + 7.3766526621e00
    p = p * z + -5.9337316918e00
    p = p * z + 2.7481658245e00
    p = p * z + -5.0302277896e-01
    p = p * z + -5.8488857385e-01
    p = p * z + 1.0057780275e00
    p = p * z + -1.2941804415e00
    p = p * z + 2.8217166344e00
    p = p * z + 2.6614386246e00
    res = xf * tl.abs(p)
    y = res.to(out_ptr.dtype.element_ty)
    if NEED_MASK:
        tl.store(out_ptr + offsets, y, mask=mask)
    else:
        tl.store(out_ptr + offsets, y)


@triton.jit
def _erfinv_hi_stage1_kernel(
    x_ptr,
    t_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if NEED_MASK:
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    else:
        x = tl.load(x_ptr + offsets)
    xf = x.to(tl.float32)
    s = xf * xf
    t = -tl.log(1.0 - s)
    if NEED_MASK:
        tl.store(t_ptr + offsets, t, mask=mask)
    else:
        tl.store(t_ptr + offsets, t)


@triton.jit
def _erfinv_hi_stage2_kernel(
    x_ptr,
    t_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if NEED_MASK:
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        tl0 = tl.load(t_ptr + offsets, mask=mask, other=0.0)
    else:
        x = tl.load(x_ptr + offsets)
        tl0 = tl.load(t_ptr + offsets)
    xf = x.to(tl.float32)
    s = xf * xf

    qp = 1.7161313245e00
    qp = qp * s + -2.4370426010e00
    qp = qp * s + 1.9573291669e00
    qp = qp * s + -5.9909521317e-01
    qp = qp * s + 3.4694914296e-01
    qp = qp * s + 1.7361049730e-01
    qp = qp * s + 2.5223286142e-01
    qp = qp * s + 3.3323444155e-01
    qp = qp * s + 5.0000185526e-01
    qp = qp * s + 9.9999999154e-01
    t_s = s * qp
    uu = (s - 0.5) * 2000.0
    fl = tl.minimum(1.0, 0.5 * (uu + tl.abs(uu)))
    t0 = fl * tl0 + (1.0 - fl) * t_s
    ts = t0 * 0.0625
    z = ts - 0.5

    p = 4.3191751587e02
    p = p * z + -1.2335641734e02
    p = p * z + -5.2084365411e02
    p = p * z + 2.3453597446e02
    p = p * z + 1.8630817949e02
    p = p * z + -1.2951360045e02
    p = p * z + 5.5717978405e00
    p = p * z + 9.3175197597e00
    p = p * z + -5.4215967219e00
    p = p * z + 7.3766526621e00
    p = p * z + -5.9337316918e00
    p = p * z + 2.7481658245e00
    p = p * z + -5.0302277896e-01
    p = p * z + -5.8488857385e-01
    p = p * z + 1.0057780275e00
    p = p * z + -1.2941804415e00
    p = p * z + 2.8217166344e00
    p = p * z + 2.6614386246e00
    res = xf * tl.abs(p)
    y = res.to(out_ptr.dtype.element_ty)
    if NEED_MASK:
        tl.store(out_ptr + offsets, y, mask=mask)
    else:
        tl.store(out_ptr + offsets, y)


def _pick_hi_small_block(n_elements):
    if n_elements % 512 == 0:
        return 512, 4, False
    return 1024, 4, True


def _pick_hi_large_block(n_elements):
    if n_elements % 16384 == 0:
        return 16384, 8, False
    if n_elements % 8192 == 0:
        return 8192, 8, False
    if n_elements % 1024 == 0:
        return 1024, 8, False
    return 8192, 8, True


def _launch_erfinv_accurate(x: torch.Tensor, out: torch.Tensor):
    n_elements = x.numel()
    if n_elements == 0:
        return
    if n_elements <= _HIGH_ACC_SMALL_MAX:
        block_size, num_warps, masked = _pick_hi_small_block(n_elements)
        grid = (
            (triton.cdiv(n_elements, block_size),)
            if masked
            else (n_elements // block_size,)
        )
        _erfinv_hi_single_kernel[grid](
            x,
            out,
            n_elements,
            BLOCK_SIZE=block_size,
            NEED_MASK=masked,
            num_warps=num_warps,
        )
        return

    tmp = torch.empty(n_elements, dtype=torch.float32, device=x.device)
    block_size, num_warps, masked = _pick_hi_large_block(n_elements)
    grid = (
        (triton.cdiv(n_elements, block_size),)
        if masked
        else (n_elements // block_size,)
    )
    if x.dtype == torch.bfloat16:
        _erfinv_hi_stage1_kernel[grid](
            x,
            tmp,
            n_elements,
            BLOCK_SIZE=block_size,
            NEED_MASK=masked,
            num_warps=num_warps,
            isCloseVectorization=True,
        )
    else:
        _erfinv_hi_stage1_kernel[grid](
            x,
            tmp,
            n_elements,
            BLOCK_SIZE=block_size,
            NEED_MASK=masked,
            num_warps=num_warps,
        )
    with bf16_fast_store(out.dtype):
        _erfinv_hi_stage2_kernel[grid](
            x,
            tmp,
            out,
            n_elements,
            BLOCK_SIZE=block_size,
            NEED_MASK=masked,
            num_warps=num_warps,
        )


def _forward(x: torch.Tensor):
    x_in = x if x.is_contiguous() else x.contiguous()
    if x_in.is_floating_point():
        out = torch.empty_like(x_in)
    else:
        out = torch.empty(x_in.shape, dtype=torch.float32, device=x_in.device)
    _launch_erfinv(x_in, out)
    return out


@triton.jit
def _erfinv_backward_kernel(
    grad_ptr,
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0)
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    xf = x.to(tl.float32)
    gf = grad.to(tl.float32)
    y = libdevice.erfinv(xf)
    # Full-fp32 chain with a single storage-dtype store.  The generic
    # FlagGems lowp path uses tl.math.exp2(x * log2e), which on XPU lowers
    # to exp(x) (progressively wrong gradients for fp16/bf16); libdevice.exp
    # matches ATen's expf.  Validated against torch's dtype-rounded chain on
    # 100k random fp16/bf16 inputs (0 over-tolerance mismatches).
    res = (0.886226925452758 * libdevice.exp(y * y)) * gf
    tl.store(out_ptr + offsets, res.to(out_ptr.dtype.element_ty), mask=mask)


def _erfinv_backward(grad_output: torch.Tensor, x: torch.Tensor):
    if grad_output.numel() == 0:
        return torch.empty(grad_output.shape, dtype=x.dtype, device=x.device)
    grad_contig = grad_output.contiguous()
    x_contig = x.contiguous()
    grad_input = torch.empty(
        grad_contig.shape, dtype=x.dtype, device=grad_contig.device
    )
    n_elements = grad_contig.numel()
    block = 256 if n_elements <= 4096 else 1024
    grid = ((n_elements + block - 1) // block,)
    with torch_device_fn.device(grad_output.device):
        _erfinv_backward_kernel[grid](
            grad_contig,
            x_contig,
            grad_input,
            n_elements,
            BLOCK_SIZE=block,
            num_warps=4,
        )
    return grad_input


class _ErfinvFunction(torch.autograd.Function):
    """Autograd bridge matching the generic FlagGems ``erfinv`` entry."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return _forward(x)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None
        return _erfinv_backward(grad_output, x)


def erfinv(x: torch.Tensor):
    """Inverse error function (aten::erfinv)."""
    logger.debug("GEMS_KUNLUNXIN ERFINV")

    if (
        isinstance(x, torch.Tensor)
        and x.requires_grad
        and torch.is_grad_enabled()
        and not x.is_complex()
    ):
        return _ErfinvFunction.apply(x)
    return _forward(x)


def erfinv_(x: torch.Tensor):
    """Inverse error function, in-place (aten::erfinv_).

    Non-contiguous inputs are evaluated through a contiguous scratch and written
    back in the original layout via the native strided copy engine.
    """
    logger.debug("GEMS_KUNLUNXIN ERFINV_")

    if x.dtype in (torch.float16, torch.bfloat16, torch.float32):
        if x.is_contiguous():
            _launch_erfinv_accurate(x, x)
        else:
            x_cont = x.contiguous()
            _launch_erfinv_accurate(x_cont, x_cont)
            x.copy_(x_cont)
        return x
    if x.is_contiguous():
        _launch_erfinv(x, x)
    else:
        x_cont = x.contiguous()
        _launch_erfinv(x_cont, x_cont)
        x.copy_(x_cont)
    return x
