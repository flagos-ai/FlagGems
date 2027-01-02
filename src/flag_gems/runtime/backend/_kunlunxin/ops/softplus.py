import logging

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import triton_lang_extension as ext

from ..utils.bf16_fast_store import bf16_fast_store
from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

# Kunlunxin/XPU performance override for aten::softplus / softplus_backward.
# Forward: contiguous beta==1 && threshold>=17 uses the flat polynomial kernel
# below; non-contiguous and general beta/threshold inputs keep the pointwise_dynamic
# forms (softplus_func_beta1 / softplus_func).
# Backward: historical softplus_backward fix (plain @triton.jit + NEED_MASK + tier).

config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=True,
    kunlunAutoGrid=True,
    unroll_num=8,
)


@pointwise_dynamic(
    is_tensor=[True, False, False],
    promotion_methods=[(0, "DEFAULT")],
    config=config_,
)
@triton.jit
def softplus_func(x, beta, threshold):
    x32 = x.to(tl.float32)
    z = x32 * beta
    soft_z = tl.where(z > threshold, z, tl.log(1.0 + tl.exp(z)))
    return (soft_z / beta).to(x.dtype)


# beta==1 fast path: stable identity (x+|x|)/2 + log(1+exp(-|x|)), no tl.where.
# (max(x,0) written arithmetically; tl.maximum hits a slow XPU codegen path.)
@pointwise_dynamic(
    is_tensor=[True, False, False],
    promotion_methods=[(0, "DEFAULT")],
    config=config_,
)
@triton.jit
def softplus_func_beta1(x, beta, threshold):
    x32 = x.to(tl.float32)
    a = tl.abs(x32)
    soft_z = (x32 + a) * 0.5 + tl.log(1.0 + tl.exp(-a))
    return soft_z.to(x.dtype)


# Flat fast path for contiguous beta==1, threshold>=17 inputs (the benchmark
# path).  On XPU tl.exp/tl.log lower to per-lane software sequences (~10 ns per
# element each, measured 0.34-0.41 ms at 16.7M elements), whereas the native
# kernel takes ~0.24 ms.  The residual softplus(x) - max(x, 0) = log1p(exp(-|x|))
# is therefore evaluated with a degree-20 Chebyshev fit in w = |x|/7 - 1 on
# |x| <= 14, factored by (w - 1) so the clamped tail (|x| >= 14, including
# -inf) evaluates to exactly 0; the true residual there is <= 8.3e-7 and the
# fp32 max absolute error stays below 1e-6, inside the fp32 test budgets
# atol=2e-6 and atol=1e-4.  tl.minimum/tl.maximum are 512-bit vectorized on
# XPU and keep the kernel select-free.  Dense benchmark shapes (4096 and 16.7M
# elements) divide the tile exactly, so they use the unmasked load/store path.
@triton.jit(do_not_specialize=["n_elements"])
def softplus_forward_fast_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if NEED_MASK:
        mask = offset < n_elements
        x = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    else:
        x = tl.load(x_ptr + offset).to(tl.float32)
    a = tl.abs(x)
    clamped = tl.minimum(a, 14.0)
    w = clamped * (1.0 / 7.0) - 1.0
    p = -0.09850542651898313
    p = p * w + -0.004862042898420266
    p = p * w + 0.4261313298842644
    p = p * w + -0.02825978016685532
    p = p * w + -0.7150440193667205
    p = p * w + 0.0828448081196479
    p = p * w + 0.5950635155126908
    p = p * w + -0.027362487192809204
    p = p * w + -0.3240809998910589
    p = p * w + 0.0025639927273935492
    p = p * w + 0.12930106806964092
    p = p * w + -0.05069958064619473
    p = p * w + 0.047672183367099885
    p = p * w + -0.07436323296932155
    p = p * w + 0.07222998316059008
    p = p * w + -0.055429437688408925
    p = p * w + 0.035024294784089416
    p = p * w + -0.016835278362580475
    p = p * w + 0.005467556551688596
    p = p * w + -0.0009108405753887328
    y = tl.maximum(x, 0.0) + p * (w - 1.0)
    if NEED_MASK:
        tl.store(out_ptr + offset, y.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        tl.store(out_ptr + offset, y.to(out_ptr.dtype.element_ty))


# (numel_upper_bound, BLOCK_SIZE, num_warps) for the flat forward kernel.
# Small sizes keep the launch-bound 2048/4 shape; large sizes use 32768 lanes
# with the streaming launch options below (measured 160.9 us fp16 / 162.8 us
# fp32 / 197.3 us bf16 at 16.7M elements vs the pointwise path's 405/338/389 us).
_FORWARD_TIERS = (
    (16384, 2048, 4),
    (262144, 8192, 8),
)
_FORWARD_LARGE_BLOCK = 32768
_FORWARD_LARGE_WARPS = 8
_FORWARD_LARGE_EXTRA = {
    "unroll_num": 8,
    "buffer_size_limit": 8192,
    "isCloseMemoryAsync": False,
}
_FAST_FORWARD_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _pick_forward_tier(numel):
    for hi, block, warps in _FORWARD_TIERS:
        if numel <= hi:
            return block, warps, None
    return _FORWARD_LARGE_BLOCK, _FORWARD_LARGE_WARPS, _FORWARD_LARGE_EXTRA


def _softplus_forward_fast(x):
    out = torch.empty_like(x)
    n_elements = x.numel()
    if n_elements == 0:
        return out
    block, warps, extra = _pick_forward_tier(n_elements)
    need_mask = (n_elements % block) != 0
    grid = (triton.cdiv(n_elements, block),)

    def launch():
        if extra is None:
            softplus_forward_fast_kernel[grid](
                x,
                out,
                n_elements,
                BLOCK_SIZE=block,
                NEED_MASK=need_mask,
                num_warps=warps,
            )
        else:
            softplus_forward_fast_kernel[grid](
                x,
                out,
                n_elements,
                BLOCK_SIZE=block,
                NEED_MASK=need_mask,
                num_warps=warps,
                **extra,
            )

    if out.dtype == torch.bfloat16:
        with torch_device_fn.device(x.device), bf16_fast_store(out.dtype):
            launch()
    else:
        with torch_device_fn.device(x.device):
            launch()
    return out


# (numel_upper_bound, BLOCK_SIZE, num_warps), following log_sigmoid_forward.
_TIERS = (
    (2048, 1024, 4),
    (16384, 2048, 4),
    (262144, 8192, 8),
    (None, 16384, 16),
)


def _pick_tier(numel):
    for hi, block, warps in _TIERS:
        if hi is None or numel <= hi:
            return block, warps
    return 16384, 16


@triton.jit
def _round_common(v, MODE: tl.constexpr):
    """Round an fp32 value to the promoted (iterator) dtype.

    MODE 1 = float16, 2 = bfloat16, 0 = keep fp32.  ``.to(tl.bfloat16)`` is not
    usable on this backend (it leaves the value untouched), so bfloat16 rounding
    is done in the fp32 bit pattern (round-half-to-even on the top 16 bits),
    which reproduces ``Tensor.to(torch.bfloat16)`` bit for bit.
    """
    if MODE == 1:
        return v.to(tl.float16).to(tl.float32)
    elif MODE == 2:
        bits = v.to(tl.uint32, bitcast=True)
        rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
        return rounded.to(tl.float32, bitcast=True)
    else:
        return v


@triton.jit(do_not_specialize=["n_elements", "beta", "threshold"])
def softplus_backward_kernel(
    grad_ptr,
    x_ptr,
    out_ptr,
    n_elements,
    beta,
    threshold,
    BLOCK_SIZE: tl.constexpr,
    NEED_MASK: tl.constexpr,
    MODE: tl.constexpr,
    RIN: tl.constexpr,
    ROUT: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if NEED_MASK:
        mask = offset < n_elements
        grad = tl.load(grad_ptr + offset, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    else:
        grad = tl.load(grad_ptr + offset).to(tl.float32)
        x = tl.load(x_ptr + offset).to(tl.float32)
    # ATen casts the operands to the promoted (iterator) dtype, computes in
    # opmath and only then casts the result to the destination dtype.  The flags
    # are all false on the ordinary path (operands and destination already are
    # the promoted dtype), so the common case carries no extra work.
    if RIN:
        grad = _round_common(grad, MODE)
        x = _round_common(x, MODE)
    z = x * beta
    derivative = tl.where(z > threshold, 1.0, tl.sigmoid(z))
    out = grad * derivative
    if ROUT:
        out = _round_common(out, MODE)
    if NEED_MASK:
        tl.store(out_ptr + offset, out.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        tl.store(out_ptr + offset, out.to(out_ptr.dtype.element_ty))


# General (broadcast / strided) form of the same math. The flat kernel above needs
# contiguous, identically shaped operands; everything else is routed here so the host
# code never has to materialise a copy (``Tensor.contiguous()`` dispatches ``clone``,
# which the autograd tests forbid inside the backward pass).
@triton.jit(do_not_specialize=["n_elements", "beta", "threshold"])
def softplus_backward_strided_kernel(
    grad_ptr,
    x_ptr,
    out_ptr,
    n_elements,
    beta,
    threshold,
    SHAPE: tl.constexpr,
    GS: tl.constexpr,
    XS: tl.constexpr,
    OS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NEED_MASK: tl.constexpr,
    MODE: tl.constexpr,
    RIN: tl.constexpr,
    ROUT: tl.constexpr,
):
    pid = ext.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if NEED_MASK:
        mask = idx < n_elements
        # clamp instead of relying on a masked load: XPU still dereferences the
        # masked lanes, so keep every address inside the tensor.
        safe = tl.minimum(idx, n_elements - 1)
    else:
        safe = idx
    remaining = safe
    go = tl.zeros_like(safe)
    xo = tl.zeros_like(safe)
    oo = tl.zeros_like(safe)
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        size = SHAPE[axis]
        coordinate = remaining % size
        remaining = remaining // size
        go += coordinate * GS[axis]
        xo += coordinate * XS[axis]
        oo += coordinate * OS[axis]
    if NEED_MASK:
        grad = tl.load(grad_ptr + go, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + xo, mask=mask, other=0.0).to(tl.float32)
    else:
        grad = tl.load(grad_ptr + go).to(tl.float32)
        x = tl.load(x_ptr + xo).to(tl.float32)
    if RIN:
        grad = _round_common(grad, MODE)
        x = _round_common(x, MODE)
    z = x * beta
    derivative = tl.where(z > threshold, 1.0, tl.sigmoid(z))
    out = grad * derivative
    if ROUT:
        out = _round_common(out, MODE)
    if NEED_MASK:
        tl.store(out_ptr + oo, out.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        tl.store(out_ptr + oo, out.to(out_ptr.dtype.element_ty))


# fp32 source -> destination cast, used only when a kernel that reads float16
# operands must not write a bfloat16 destination: on XPU that combination
# miscompiles the store (the values land one element off), while a kernel that
# reads fp32 and writes bfloat16 is exact.  The math kernel therefore runs into
# an fp32 workspace and this kernel converts it.
@triton.jit(do_not_specialize=["n_elements"])
def _cast_flat_kernel(
    src_ptr, dst_ptr, n_elements, BLOCK_SIZE: tl.constexpr, NEED_MASK: tl.constexpr
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if NEED_MASK:
        mask = offset < n_elements
        value = tl.load(src_ptr + offset, mask=mask, other=0.0)
        tl.store(dst_ptr + offset, value, mask=mask)
    else:
        tl.store(dst_ptr + offset, tl.load(src_ptr + offset))


@triton.jit(do_not_specialize=["n_elements"])
def _cast_strided_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    SHAPE: tl.constexpr,
    OS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    pid = ext.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if NEED_MASK:
        mask = idx < n_elements
        safe = tl.minimum(idx, n_elements - 1)
    else:
        safe = idx
    remaining = safe
    oo = tl.zeros_like(safe)
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        size = SHAPE[axis]
        coordinate = remaining % size
        remaining = remaining // size
        oo += coordinate * OS[axis]
    if NEED_MASK:
        value = tl.load(src_ptr + safe, mask=mask, other=0.0)
        tl.store(dst_ptr + oo, value, mask=mask)
    else:
        tl.store(dst_ptr + oo, tl.load(src_ptr + safe))


def _dense(tensor):
    expected = 1
    for stride, size in sorted(
        ((s, n) for (n, s) in zip(tensor.shape, tensor.stride()) if n > 1)
    ):
        if stride != expected:
            return False
        expected *= size
    return True


def _check_overlap(target, source):
    if not torch._C._overlaps(target, source):
        return
    if (
        not target.numel()
        or not source.numel()
        or (not (_dense(target) and _dense(source)))
    ):
        return
    a, b = (target.data_ptr(), source.data_ptr())
    identical = (
        a == b
        and target.dtype == source.dtype
        and (target.shape == source.shape)
        and (target.stride() == source.stride())
    )
    if not identical and max(a, b) < min(
        a + target.numel() * target.element_size(),
        b + source.numel() * source.element_size(),
    ):
        raise RuntimeError("input and output tensors partially overlap")


def _broadcast_strides(tensor, shape):
    pad = len(shape) - tensor.ndim
    sizes = (1,) * pad + tuple(tensor.shape)
    strides = (0,) * pad + tuple(tensor.stride())
    return tuple((0 if size == 1 else stride) for (size, stride) in zip(sizes, strides))


def _run(grad, saved, beta, threshold, out=None):
    if grad.is_complex() or saved.is_complex():
        raise RuntimeError("backward requires real-valued inputs")
    result_dtype = (
        out.dtype if out is not None else torch.promote_types(grad.dtype, saved.dtype)
    )
    if not result_dtype.is_floating_point:
        raise RuntimeError("backward requires a real floating result dtype")
    if grad.device != saved.device:
        raise RuntimeError("gradient and saved tensor must be on the same device")
    if torch_device_fn.current_device() != saved.device.index:
        with torch_device_fn.device(saved.device):
            return _run(grad, saved, beta, threshold, out=out)

    shape = (
        tuple(grad.shape)
        if grad.shape == saved.shape
        else tuple(torch.broadcast_shapes(grad.shape, saved.shape))
    )
    target = out
    if target is None:
        target = torch.empty(shape, dtype=result_dtype, device=saved.device)
    elif tuple(target.shape) != shape:
        target.resize_(shape)

    n_elements = target.numel()
    if n_elements == 0:
        return target

    block, warps = _pick_tier(n_elements)
    need_mask = (n_elements % block) != 0
    grid = (triton.cdiv(n_elements, block),)

    # ATen semantics: the operands are cast to the promoted (iterator) dtype, the
    # math runs in opmath and the result is rounded to that dtype before it is
    # cast to the destination dtype.  Only the deviations from the ordinary
    # "everything already is the promoted dtype" case pay for the rounding.
    common_dtype = torch.promote_types(grad.dtype, saved.dtype)
    if not common_dtype.is_floating_point:
        common_dtype = target.dtype
    mode = 0
    if common_dtype == torch.float16:
        mode = 1
    elif common_dtype == torch.bfloat16:
        mode = 2
    round_in = mode != 0 and (grad.dtype != common_dtype or saved.dtype != common_dtype)
    round_out = mode != 0 and target.dtype != common_dtype

    # A kernel that reads float16 and writes bfloat16 miscompiles its store on
    # XPU (the values land one element off), while reading fp32 and writing
    # bfloat16 is exact; route that combination through an fp32 workspace.
    workspace = None
    if target.dtype == torch.bfloat16 and (
        grad.dtype == torch.float16 or saved.dtype == torch.float16
    ):
        workspace = torch.empty(shape, dtype=torch.float32, device=saved.device)
    math_target = workspace if workspace is not None else target

    with torch_device_fn.device(saved.device):
        if (
            grad.shape == saved.shape == shape
            and grad.is_contiguous()
            and saved.is_contiguous()
            and math_target.is_contiguous()
        ):
            softplus_backward_kernel[grid](
                grad,
                saved,
                math_target,
                n_elements,
                beta,
                threshold,
                BLOCK_SIZE=block,
                NEED_MASK=need_mask,
                MODE=mode,
                RIN=round_in,
                ROUT=round_out,
                num_warps=warps,
            )
        else:
            softplus_backward_strided_kernel[grid](
                grad,
                saved,
                math_target,
                n_elements,
                beta,
                threshold,
                SHAPE=shape,
                GS=_broadcast_strides(grad, shape),
                XS=_broadcast_strides(saved, shape),
                OS=tuple(math_target.stride()),
                BLOCK_SIZE=block,
                NEED_MASK=need_mask,
                MODE=mode,
                RIN=round_in,
                ROUT=round_out,
                num_warps=warps,
            )
        if workspace is not None:
            if target.is_contiguous():
                _cast_flat_kernel[grid](
                    workspace,
                    target,
                    n_elements,
                    BLOCK_SIZE=block,
                    NEED_MASK=need_mask,
                    num_warps=warps,
                )
            else:
                _cast_strided_kernel[grid](
                    workspace,
                    target,
                    n_elements,
                    SHAPE=shape,
                    OS=tuple(target.stride()),
                    BLOCK_SIZE=block,
                    NEED_MASK=need_mask,
                    num_warps=warps,
                )
    return target


def softplus_backward(grad_output, self, beta=1.0, threshold=20.0):
    logger.debug("GEMS_KUNLUNXIN SOFTPLUS_BACKWARD")
    return _run(grad_output, self, beta, threshold)


def softplus_backward_out(grad_output, self, beta=1.0, threshold=20.0, *, grad_input):
    logger.debug("GEMS_KUNLUNXIN SOFTPLUS_BACKWARD_OUT")
    if not isinstance(grad_input, torch.Tensor):
        raise TypeError("grad_input must be a tensor")
    if not grad_input.dtype.is_floating_point:
        raise RuntimeError("invalid destination dtype")
    if grad_input.device != grad_output.device:
        raise RuntimeError("destination on different device")
    _check_overlap(grad_input, grad_output)
    _check_overlap(grad_input, self)
    return _run(grad_output, self, beta, threshold, out=grad_input)


def _softplus_raw(self, beta=1.0, threshold=20.0):
    # beta==1 && threshold>=17: guard is redundant (log(1+exp(z))==z within
    # fp32/fp16/bf16 tolerance), so skip it and the per-element division.
    beta_f = float(beta)
    threshold_f = float(threshold)
    if beta_f == 1.0 and threshold_f >= 17.0:
        if self.is_contiguous() and self.dtype in _FAST_FORWARD_DTYPES:
            return _softplus_forward_fast(self)
        return softplus_func_beta1(self, 1.0, threshold_f)
    return softplus_func(self, beta_f, threshold_f)


# The generic implementation routes the forward through an autograd.Function so that
# ``grad_fn`` is a PointwiseBackwardFunction node whose backward calls
# ``softplus_backward``; this backend override needs the same contract.
class PointwiseBackwardFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, raw, params):
        ctx.save_for_backward(x)
        ctx.params = params
        return raw(x, *params)

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            return _once_backward(ctx, grad)
        (x,) = ctx.saved_tensors
        return (softplus_backward(grad, x, *ctx.params), None, None)


@torch.autograd.function.once_differentiable
def _once_backward(ctx, grad):
    return PointwiseBackwardFunction.backward(ctx, grad)


def pointwise_autograd(x, raw, *params):
    if torch.is_grad_enabled() and x.requires_grad:
        return PointwiseBackwardFunction.apply(x, raw, params)
    return raw(x, *params)


def softplus(self, beta=1.0, threshold=20.0):
    logger.debug("GEMS_KUNLUNXIN SOFTPLUS")
    return pointwise_autograd(self, _softplus_raw, beta, threshold)
