"""Per-tensor affine fake quantization (FlagGems candidate, Triton).

Semantics reproduced exactly (verified bit-exact against
torch.fake_quantize_per_tensor_affine on this target):
  y = x(fp32) * (1.0f / scale)          # fp32 reciprocal, fp32 multiply
  q = rint_ties_to_even(y) + zero_point # ties-to-EVEN rounding
  q = min(max(q, quant_min), quant_max) # clamp AFTER adding zero_point
  out = (q - zero_point) * scale        # narrowed to the input dtype

Measured latency at the benchmarked shapes is dominated by per-invocation
overhead (a ~3.3 us size-invariant device launch floor plus host dispatch), so
the quant bounds are compile-time constants and the per-call Python work is kept
minimal: 5 runtime kernel arguments (x, out, numel, inv_scale, scale).
"""

import logging

import numpy as np
import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_ONE_F32 = np.float32(1.0)


@triton.jit
def _fq_apply(
    x, inv_scale, scale, ZP: tl.constexpr, QMIN: tl.constexpr, QMAX: tl.constexpr
):
    """Elementwise affine fake-quant math in fp32 (ties-to-even rounding)."""
    y = x.to(tl.float32) * inv_scale.to(tl.float32)
    # Single-instruction round-half-to-EVEN (libdevice rint == std::nearbyint);
    # debug-verified bit-identical to the floor formula on exact ties.
    r = tl.extra.cuda.libdevice.rint(y)
    q = tl.minimum(tl.maximum(r + ZP, QMIN), QMAX)
    return (q - ZP) * scale.to(tl.float32)


@triton.jit
def _fq_flat_kernel(
    x_ptr,
    out_ptr,
    numel,
    inv_scale,
    scale,
    ZP: tl.constexpr,
    QMIN: tl.constexpr,
    QMAX: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        x = tl.load(x_ptr + offs)
        out = _fq_apply(x, inv_scale, scale, ZP, QMIN, QMAX)
        tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty))
    else:
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        out = _fq_apply(x, inv_scale, scale, ZP, QMIN, QMAX)
        tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


def _collapse(shape, stride):
    """Collapse adjacent contiguous dims (minor-first merge), drop size-1 dims."""
    shp = []
    strd = []
    for s, t in zip(reversed(tuple(shape)), reversed(tuple(stride))):
        if s == 1:
            continue
        if shp and strd[-1] * shp[-1] == t:
            shp[-1] *= s
        else:
            shp.append(s)
            strd.append(t)
    shp.reverse()
    strd.reverse()
    return shp, strd


@triton.jit
def _fq_strided_kernel(
    x_ptr,
    out_ptr,
    shp_ptr,
    str_ptr,
    numel,
    inv_scale,
    scale,
    ZP: tl.constexpr,
    QMIN: tl.constexpr,
    QMAX: tl.constexpr,
    NDIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < numel
    rem = offs
    src = tl.zeros([BLOCK], tl.int64)
    for k in tl.static_range(0, NDIM):
        j = NDIM - 1 - k
        sz = tl.load(shp_ptr + j).to(tl.int64)
        st = tl.load(str_ptr + j).to(tl.int64)
        src += (rem % sz) * st
        rem = rem // sz
    x = tl.load(x_ptr + src, mask=mask, other=0.0)
    out = _fq_apply(x, inv_scale, scale, ZP, QMIN, QMAX)
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


def fake_quantize_per_tensor_affine(input, scale, zero_point, quant_min, quant_max):
    logger.debug("GEMS_METAX FAKE_QUANTIZE_PER_TENSOR_AFFINE")
    # Unwrap optional 0-dim tensor qparams (metadata/scalar reads only).
    if isinstance(scale, torch.Tensor):
        scale = scale.item()
    if isinstance(zero_point, torch.Tensor):
        zero_point = zero_point.item()
    if isinstance(quant_min, torch.Tensor):
        quant_min = quant_min.item()
    if isinstance(quant_max, torch.Tensor):
        quant_max = quant_max.item()
    zp = int(zero_point)
    qmin = int(quant_min)
    qmax = int(quant_max)
    # Scalar-only validation, mirroring the reference's error contract.
    if qmin > qmax:
        raise RuntimeError("`quant_min` should be less than or equal to `quant_max`.")
    if zp < qmin or zp > qmax:
        raise RuntimeError("`zero_point` must be between `quant_min` and `quant_max`.")
    if not scale > 0.0:
        raise RuntimeError("`scale` must be greater than zero.")

    # Exactly rounded fp32 reciprocal, as the reference hoists 1.0f/scale.
    scale_f32 = np.float32(scale)
    inv_scale = float(_ONE_F32 / scale_f32)
    scale_arg = float(scale_f32)

    numel = input.numel()
    if input.is_contiguous():
        out = torch.empty_like(input)
        if numel == 0:
            return out
        BLOCK = 1024
        _fq_flat_kernel[((numel + BLOCK - 1) // BLOCK,)](
            input,
            out,
            numel,
            inv_scale,
            scale_arg,
            ZP=zp,
            QMIN=qmin,
            QMAX=qmax,
            BLOCK=BLOCK,
            EVEN=(numel & (BLOCK - 1)) == 0,
            num_warps=4,
        )
        return out

    out = torch.empty(input.shape, dtype=input.dtype, device=input.device)
    if numel == 0:
        return out
    shp, strd = _collapse(input.shape, input.stride())
    dev = input.device
    shp_t = torch.tensor(shp, dtype=torch.int64, device=dev)
    str_t = torch.tensor(strd, dtype=torch.int64, device=dev)
    BLOCK = 1024
    _fq_strided_kernel[((numel + BLOCK - 1) // BLOCK,)](
        input,
        out,
        shp_t,
        str_t,
        numel,
        inv_scale,
        scale_arg,
        ZP=zp,
        QMIN=qmin,
        QMAX=qmax,
        NDIM=len(shp),
        BLOCK=BLOCK,
        num_warps=4,
    )
    return out
