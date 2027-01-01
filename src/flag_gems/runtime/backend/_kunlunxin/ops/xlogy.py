import logging
import math

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from flag_gems.ops.as_strided_copy import _launch_as_strided_copy
from flag_gems.ops.copy import copy_ as _gems_copy_
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.type_utils import ELEMENTWISE_TYPE_PROMOTION_KIND, type_promotion

from ..utils.pointwise_dynamic import pointwise_dynamic
from .expand_copy import _launch_bcast

logger = logging.getLogger(__name__)

_PROMOTION = ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT

_GATE = 1_048_576

# The XPU ``tl.log`` absolute error (~3e-8) stays below the fp32 tolerance once
# multiplied by a scalar of this magnitude or smaller (3e-8 * 1024 ~ 3e-5 <
# 1e-4 atol).  Above it the fp32-output scalar-tensor kernels use the
# range-reduced polynomial ``_xlogy_accurate_log`` so huge scalars (e.g. int64
# boundaries) keep their relative accuracy near y == 1.  16-bit outputs stay on
# the fast path: their quantization step (~4e-3 bf16, ~1e-3 fp16) is already
# coarser than the fast log's ~1e-4 relative error near y == 1.
_ACCURATE_LOG_X_THRESHOLD = 1024.0

# `pointwise_dynamic` derives its 1-D tile as ``next_power_of_2(numel // 12)`` and
# specialises the generated kernel on ``numel`` (``num_tasks`` is a
# ``tl.constexpr``), so its compile cost grows with the tensor size (one compile
# per distinct numel).  That is accepted for the main fast path -- measured 4.4x
# faster than the raw kernels at 16.7M elements -- but a *broadcast* call would
# additionally have to go through the general ndim codegen, so an oversized
# broadcast is materialised instead and then computed with the 1-D
# `pointwise_dynamic` kernel (measured 2.0 s for x(1,) vs y(2**28,)).
_BROADCAST_MATERIALIZE_MAX = 12_582_912  # -> pw 1-D tile <= 1 << 20

# The flat broadcast-gather kernel behind ``_launch_bcast`` addresses six
# dimensions; a deeper broadcast layout falls back to the rank-general gems
# copy kernel instead.
_MAX_FLAT_DIM = 6

config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=8192,
    isCloseVectorization=True,
    kunlunAutoGrid=False,
    unroll_num=16,
)


@pointwise_dynamic(promotion_methods=[(0, 1, "INT_TO_FLOAT")], config=config_)
@triton.jit
def _xlogy_fast(x, y):
    # Same precedence as the raw kernels / ATen:
    #   NaN if y is NaN; 0 if x == 0; otherwise x * log(y).
    # This path is also the broadcast / non-contiguous-out fallback, so it must
    # be bit-exact for every input, not only for the positive-y benchmark data
    # (x == 0 with y <= 0 / y == +-inf otherwise returns NaN instead of 0).
    x_f32 = x.to(tl.float32)
    y_f32 = y.to(tl.float32)
    prod = x_f32 * tl.log(1.0000000000000000 * y_f32)
    # x == 0 with a non-NaN y must return 0 (ATen), but x == 0 with y == NaN
    # must return NaN.  `prod` is already NaN whenever y is NaN (0 * NaN == NaN),
    # so restore `prod` on the NaN lanes instead of the 0 clamp.  Two plain
    # float comparisons vectorize on XPU3; an int bitcast / compound `&` mask
    # collapses the fast memory path (~0.26x), so avoid both.
    res = tl.where(x_f32 == 0.0, 0.0, prod)
    res = tl.where(y_f32 != y_f32, prod, res)
    return res


MIN_BLOCK = 2048
UNROLL_NUM = 16
BUFFER_SIZE_LIMIT = 8192
IS_CLOSE_MEMORY_ASYNC = False
_MASKED_FALLBACK_BLOCK = 8192


def _pick_block(n_elements):
    # NOTE on reachability: the tensor x tensor entry point (`_launch`) never
    # reaches the two >= 1M branches below, because it early-returns into
    # `pointwise_dynamic` at n >= _GATE.  The two *scalar* launchers do reach
    # them: `_launch_tensor_scalar` / `_launch_scalar_tensor` only short-circuit
    # for a 1-element Tensor operand and then hand any n to this function, so
    # `torch.xlogy` with a tensor/scalar pair and n >= 1M lowers to the plain
    # masked/unmasked scalar kernels here.  Dropping these branches therefore
    # silently regressed those two paths (measured on XPU: fp32 n=16.7M
    # 0.078 -> 0.131 ms, fp16 n=2**30 2.51 -> 7.54 ms), so they are kept.
    #
    # On the >= 65536-lane tiles: the "32768 is a known-bad tile width" note
    # that the `trunc` override carries does NOT reproduce for this operator --
    # it is a different codegen path (masked/unmasked scalar body, not trunc's).
    # Measured here, 65536/num_warps=16 is the fastest and 32768 is the
    # second-best tile (see solution/xlogy/README.md section 3/9), so those
    # widths are deliberately used for the large-n cells.
    if n_elements >= 16_777_216 and n_elements % 65536 == 0:
        return 65536, 16, False
    if n_elements >= 1_048_576:
        for tile in (32768, 16384, 8192, 4096, 2048):
            if n_elements % tile == 0:
                return tile, 4, False
    if n_elements >= 65_536 and n_elements % 8192 == 0:
        return 8192, 4, False
    if n_elements <= 65_536:
        return MIN_BLOCK, 4, True
    return _MASKED_FALLBACK_BLOCK, 4, True


@triton.jit
def xlogy_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    EXACT: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    x = tl.load(x_ptr + offset, mask=mask, other=0).to(tl.float32)
    y = tl.load(y_ptr + offset, mask=mask, other=1).to(tl.float32)
    if EXACT:
        prod = x * tl.log(y)
        res = tl.where(x == 0.0, 0.0, prod)
        res = tl.where(y != y, prod, res)
        tl.store(out_ptr + offset, res.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        res = x * tl.log(y)
        tl.store(out_ptr + offset, res.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def xlogy_kernel_unmasked(
    x_ptr,
    y_ptr,
    out_ptr,
    BLOCK_SIZE: tl.constexpr,
    EXACT: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offset).to(tl.float32)
    y = tl.load(y_ptr + offset).to(tl.float32)
    if EXACT:
        prod = x * tl.log(y)
        res = tl.where(x == 0.0, 0.0, prod)
        res = tl.where(y != y, prod, res)
        tl.store(out_ptr + offset, res.to(out_ptr.dtype.element_ty))
    else:
        res = x * tl.log(y)
        tl.store(out_ptr + offset, res.to(out_ptr.dtype.element_ty))


@triton.jit
def xlogy_tensor_scalar_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    y_val,
    BLOCK_SIZE: tl.constexpr,
    EXACT: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    x = tl.load(x_ptr + offset, mask=mask, other=0).to(tl.float32)
    y = y_val.to(tl.float32)
    if EXACT:
        prod = x * tl.log(y)
        res = tl.where(x == 0.0, 0.0, prod)
        res = tl.where(y != y, prod, res)
        tl.store(out_ptr + offset, res.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        res = x * tl.log(y)
        tl.store(out_ptr + offset, res.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def xlogy_tensor_scalar_kernel_unmasked(
    x_ptr,
    out_ptr,
    y_val,
    BLOCK_SIZE: tl.constexpr,
    EXACT: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offset).to(tl.float32)
    y = y_val.to(tl.float32)
    if EXACT:
        prod = x * tl.log(y)
        res = tl.where(x == 0.0, 0.0, prod)
        res = tl.where(y != y, prod, res)
        tl.store(out_ptr + offset, res.to(out_ptr.dtype.element_ty))
    else:
        res = x * tl.log(y)
        tl.store(out_ptr + offset, res.to(out_ptr.dtype.element_ty))


@triton.jit
def xlogy_tensor_scalar_ptr_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    EXACT: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    x = tl.load(x_ptr + offset, mask=mask, other=0).to(tl.float32)
    y = tl.load(y_ptr).to(tl.float32)
    if EXACT:
        prod = x * tl.log(y)
        res = tl.where(x == 0.0, 0.0, prod)
        res = tl.where(y != y, prod, res)
        tl.store(out_ptr + offset, res.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        res = x * tl.log(y)
        tl.store(out_ptr + offset, res.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def xlogy_tensor_scalar_ptr_kernel_unmasked(
    x_ptr,
    y_ptr,
    out_ptr,
    BLOCK_SIZE: tl.constexpr,
    EXACT: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offset).to(tl.float32)
    y = tl.load(y_ptr).to(tl.float32)
    if EXACT:
        prod = x * tl.log(y)
        res = tl.where(x == 0.0, 0.0, prod)
        res = tl.where(y != y, prod, res)
        tl.store(out_ptr + offset, res.to(out_ptr.dtype.element_ty))
    else:
        res = x * tl.log(y)
        tl.store(out_ptr + offset, res.to(out_ptr.dtype.element_ty))


@triton.jit
def _xlogy_accurate_log(y):
    # Mantissa polynomial log for fp32 inputs.  The XPU ``tl.log`` is accurate
    # in absolute terms (~3e-8) but loses relative precision near y == 1
    # (e.g. log(0.9935) is off by ~5e-6 relative).  That absolute error is
    # invisible once multiplied by a small scalar, but a huge scalar
    # (|x| > ~3e3) turns it into an output error above the fp32 tolerance, so
    # the scalar-tensor kernels switch to this range-reduced polynomial when
    # |x| is large.  Range reduction m in [0.707, 1.414] with
    # t = (m - 1) / (m + 1) keeps |t| <= 0.172 and the 9th-order atanh series
    # relative error below ~1e-7 all the way to y == 1.
    bits = y.to(tl.int32, bitcast=True)
    abs_bits = bits & 0x7FFFFFFF
    is_nan = abs_bits > 0x7F800000
    neg = (bits < 0) & (abs_bits != 0)
    is_zero = abs_bits == 0
    is_pos_inf = abs_bits == 0x7F800000
    subnormal = (abs_bits > 0) & (abs_bits < 0x00800000)
    yv = tl.where(subnormal, y * 16777216.0, y)
    ybits = yv.to(tl.int32, bitcast=True)
    e = ((ybits >> 23) & 0xFF) - 127
    e = tl.where(subnormal, e - 24, e)
    m = ((ybits & 0x007FFFFF) | 0x3F800000).to(tl.float32, bitcast=True)
    big = m > 1.4142135623730951
    m = tl.where(big, m * 0.5, m)
    e = tl.where(big, e + 1, e)
    t = (m - 1.0) / (m + 1.0)
    t2 = t * t
    poly = (
        2.0
        * t
        * (
            1.0
            + t2 * (1.0 / 3.0 + t2 * (1.0 / 5.0 + t2 * (1.0 / 7.0 + t2 * (1.0 / 9.0))))
        )
    )
    e_f = e.to(tl.float32)
    r = e_f * 0.693145751953125 + (poly + e_f * 1.428606765330187e-06)
    r = tl.where(is_pos_inf, float("inf"), r)
    r = tl.where(is_zero, float("-inf"), r)
    return tl.where(neg | is_nan, float("nan"), r)


@triton.jit
def xlogy_scalar_tensor_kernel(
    y_ptr,
    out_ptr,
    n_elements,
    x_val,
    BLOCK_SIZE: tl.constexpr,
    EXACT: tl.constexpr,
    ACCURATE_LOG: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    y = tl.load(y_ptr + offset, mask=mask, other=1).to(tl.float32)
    x = x_val.to(tl.float32)
    if ACCURATE_LOG:
        log_y = _xlogy_accurate_log(y)
    else:
        log_y = tl.log(y)
    if EXACT:
        prod = x * log_y
        res = tl.where(x == 0.0, 0.0, prod)
        res = tl.where(y != y, prod, res)
        tl.store(out_ptr + offset, res.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        res = x * log_y
        tl.store(out_ptr + offset, res.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def xlogy_scalar_tensor_kernel_unmasked(
    y_ptr,
    out_ptr,
    x_val,
    BLOCK_SIZE: tl.constexpr,
    EXACT: tl.constexpr,
    ACCURATE_LOG: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    y = tl.load(y_ptr + offset).to(tl.float32)
    x = x_val.to(tl.float32)
    if ACCURATE_LOG:
        log_y = _xlogy_accurate_log(y)
    else:
        log_y = tl.log(y)
    if EXACT:
        prod = x * log_y
        res = tl.where(x == 0.0, 0.0, prod)
        res = tl.where(y != y, prod, res)
        tl.store(out_ptr + offset, res.to(out_ptr.dtype.element_ty))
    else:
        res = x * log_y
        tl.store(out_ptr + offset, res.to(out_ptr.dtype.element_ty))


@triton.jit
def xlogy_scalar_tensor_ptr_kernel(
    y_ptr,
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    EXACT: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    y = tl.load(y_ptr + offset, mask=mask, other=1).to(tl.float32)
    x = tl.load(x_ptr).to(tl.float32)
    if EXACT:
        prod = x * tl.log(y)
        res = tl.where(x == 0.0, 0.0, prod)
        res = tl.where(y != y, prod, res)
        tl.store(out_ptr + offset, res.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        res = x * tl.log(y)
        tl.store(out_ptr + offset, res.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def xlogy_scalar_tensor_ptr_kernel_unmasked(
    y_ptr,
    x_ptr,
    out_ptr,
    BLOCK_SIZE: tl.constexpr,
    EXACT: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    y = tl.load(y_ptr + offset).to(tl.float32)
    x = tl.load(x_ptr).to(tl.float32)
    if EXACT:
        prod = x * tl.log(y)
        res = tl.where(x == 0.0, 0.0, prod)
        res = tl.where(y != y, prod, res)
        tl.store(out_ptr + offset, res.to(out_ptr.dtype.element_ty))
    else:
        res = x * tl.log(y)
        tl.store(out_ptr + offset, res.to(out_ptr.dtype.element_ty))


def _exact_tensor_scalar(n_elements, y_val):
    return n_elements < _GATE or not (0.0 < y_val and math.isfinite(y_val))


def _exact_scalar_tensor(n_elements, x_val):
    return n_elements < _GATE or x_val == 0.0


def _launch(x, y, out):
    n_elements = x.numel()
    if n_elements == 0:
        return
    # The exact `pointwise_dynamic` kernel (`_xlogy_fast`) collapses to ~0.26x on
    # large tensors because its generated body does not vectorize the two
    # `tl.where` clamps.  The hand-tuned raw kernels below express the identical
    # exact math but keep XPU3's fast vectorized memory path (~0.85-1.3x), so the
    # same-shape contiguous path (this launcher) always uses them, at every size.
    # `_xlogy_fast` stays the correctness fallback for the broadcast / strided-out
    # path in `_launch_broadcast`, where flat indexing is not valid.
    block_size, num_warps, masked = _pick_block(n_elements)
    # The tensor-tensor body has to be exact for every size: the inexact
    # `x * log(y)` form returns NaN instead of 0 whenever x == 0 and y <= 0
    # (or y == +-inf), which ATen never does.
    exact = True
    if masked:
        grid = (triton.cdiv(n_elements, block_size),)
        xlogy_kernel[grid](
            x,
            y,
            out,
            n_elements,
            BLOCK_SIZE=block_size,
            EXACT=exact,
            num_warps=num_warps,
            unroll_num=UNROLL_NUM,
            buffer_size_limit=BUFFER_SIZE_LIMIT,
            isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
        )
    else:
        grid = (n_elements // block_size,)
        xlogy_kernel_unmasked[grid](
            x,
            y,
            out,
            BLOCK_SIZE=block_size,
            EXACT=exact,
            num_warps=num_warps,
            unroll_num=UNROLL_NUM,
            buffer_size_limit=BUFFER_SIZE_LIMIT,
            isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
        )


def _launch_tensor_scalar(x, out, y_val):
    n_elements = x.numel()
    if n_elements == 0:
        return
    if isinstance(y_val, torch.Tensor) and y_val.numel() == 1 and n_elements < _GATE:
        block_size, num_warps, masked = _pick_block(n_elements)
        if masked:
            grid = (triton.cdiv(n_elements, block_size),)
            xlogy_tensor_scalar_ptr_kernel[grid](
                x,
                y_val,
                out,
                n_elements,
                BLOCK_SIZE=block_size,
                EXACT=True,
                num_warps=num_warps,
                unroll_num=UNROLL_NUM,
                buffer_size_limit=BUFFER_SIZE_LIMIT,
                isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
            )
        else:
            grid = (n_elements // block_size,)
            xlogy_tensor_scalar_ptr_kernel_unmasked[grid](
                x,
                y_val,
                out,
                BLOCK_SIZE=block_size,
                EXACT=True,
                num_warps=num_warps,
                unroll_num=UNROLL_NUM,
                buffer_size_limit=BUFFER_SIZE_LIMIT,
                isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
            )
        return
    y_val = float(y_val)
    block_size, num_warps, masked = _pick_block(n_elements)
    exact = _exact_tensor_scalar(n_elements, y_val)
    if masked:
        grid = (triton.cdiv(n_elements, block_size),)
        xlogy_tensor_scalar_kernel[grid](
            x,
            out,
            n_elements,
            y_val,
            BLOCK_SIZE=block_size,
            EXACT=exact,
            num_warps=num_warps,
            unroll_num=UNROLL_NUM,
            buffer_size_limit=BUFFER_SIZE_LIMIT,
            isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
        )
    else:
        grid = (n_elements // block_size,)
        xlogy_tensor_scalar_kernel_unmasked[grid](
            x,
            out,
            y_val,
            BLOCK_SIZE=block_size,
            EXACT=exact,
            num_warps=num_warps,
            unroll_num=UNROLL_NUM,
            buffer_size_limit=BUFFER_SIZE_LIMIT,
            isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
        )


def _launch_scalar_tensor(y, out, x_val):
    n_elements = y.numel()
    if n_elements == 0:
        return
    if isinstance(x_val, torch.Tensor) and x_val.numel() == 1 and n_elements < _GATE:
        block_size, num_warps, masked = _pick_block(n_elements)
        if masked:
            grid = (triton.cdiv(n_elements, block_size),)
            xlogy_scalar_tensor_ptr_kernel[grid](
                y,
                x_val,
                out,
                n_elements,
                BLOCK_SIZE=block_size,
                EXACT=True,
                num_warps=num_warps,
                unroll_num=UNROLL_NUM,
                buffer_size_limit=BUFFER_SIZE_LIMIT,
                isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
            )
        else:
            grid = (n_elements // block_size,)
            xlogy_scalar_tensor_ptr_kernel_unmasked[grid](
                y,
                x_val,
                out,
                BLOCK_SIZE=block_size,
                EXACT=True,
                num_warps=num_warps,
                unroll_num=UNROLL_NUM,
                buffer_size_limit=BUFFER_SIZE_LIMIT,
                isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
            )
        return
    x_val = float(x_val)
    block_size, num_warps, masked = _pick_block(n_elements)
    exact = _exact_scalar_tensor(n_elements, x_val)
    accurate_log = out.dtype == torch.float32 and abs(x_val) > _ACCURATE_LOG_X_THRESHOLD
    if masked:
        grid = (triton.cdiv(n_elements, block_size),)
        xlogy_scalar_tensor_kernel[grid](
            y,
            out,
            n_elements,
            x_val,
            BLOCK_SIZE=block_size,
            EXACT=exact,
            ACCURATE_LOG=accurate_log,
            num_warps=num_warps,
            unroll_num=UNROLL_NUM,
            buffer_size_limit=BUFFER_SIZE_LIMIT,
            isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
        )
    else:
        grid = (n_elements // block_size,)
        xlogy_scalar_tensor_kernel_unmasked[grid](
            y,
            out,
            x_val,
            BLOCK_SIZE=block_size,
            EXACT=exact,
            ACCURATE_LOG=accurate_log,
            num_warps=num_warps,
            unroll_num=UNROLL_NUM,
            buffer_size_limit=BUFFER_SIZE_LIMIT,
            isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
        )


def _flat_kernels_usable(x, y, out):
    """The raw kernels index ``x``/``y``/``out`` with one flat offset, i.e. they
    are only valid when all three tensors share the same shape and ``out`` is
    contiguous.  ATen instead broadcasts ``other`` and honours the strides of an
    ``out=`` tensor (and rejects an ``out`` of the wrong shape), so those cases
    have to go through the broadcast/stride aware pointwise kernel."""
    return x.shape == y.shape and out.shape == x.shape and out.is_contiguous()


def _out_shape_error(name, expected, out):
    return RuntimeError(
        f"xlogy out tensor shape is invalid, should be {tuple(expected)} "
        f"but is {tuple(out.shape)}!"
    )


def _materialize_broadcast(t, shape):
    """Contiguous copy of ``t`` broadcast to ``shape``, on gems Triton kernels.

    ``t.expand(shape).contiguous()`` must not be used here: inside ``use_gems``
    the materialising copy leaves the operator (and the vendor ``copy_`` is a
    plain aten path whose strided ``copy_slice`` branch faults).  ``_launch_bcast``
    is the flat, block-tiled gather that backs ``expand_copy``: it decodes the
    flat destination index against the expanded view's *real* strides -- 0 on
    the broadcast dims -- so nothing has to be normalised first, and its store
    side stays contiguous (block DMA).  Only the rank-general gems copy kernel
    is used beyond the six dimensions that kernel addresses.
    """
    if tuple(t.shape) == tuple(shape) and t.is_contiguous():
        return t
    view = t.expand(tuple(shape))
    dst = torch.empty(tuple(shape), dtype=t.dtype, device=t.device)
    if dst.numel() == 0:
        return dst
    if view.dim() <= _MAX_FLAT_DIM:
        _launch_bcast(view.shape, view.stride(), view, dst, dst.numel())
    else:
        _gems_copy_(dst, view)
    return dst


def _write_back(dst, src):
    """``dst[...] = src`` through ``dst``'s own shape and strides, on gems
    Triton kernels.

    ``dst.copy_(src)`` may not be used here: inside ``use_gems`` it leaves the
    operator (and the vendor ``copy_`` is a plain aten path).  The scratch is
    always allocated in ``dst``'s dtype, because the compute kernels cast to the
    output element type on store -- so this reproduces ``dst.copy_(src)``'s cast
    without a second pass.  ``_launch_as_strided_copy`` is the generic gems
    Triton strided-copy launcher: it reads ``src`` flat and stores through
    ``dst``'s real strides, so a transposed / strided destination is written
    element by element instead of as a single flat run.
    """
    if src.dtype != dst.dtype:
        raise NotImplementedError(
            "xlogy: a strided out tensor must have the result dtype "
            f"({src.dtype}), but got {dst.dtype}"
        )
    if src.layout != torch.strided or dst.layout != torch.strided:
        raise NotImplementedError("xlogy: only strided tensors are supported as out")
    if dst.numel() == 0:
        return dst
    _launch_as_strided_copy(src, dst)
    return dst


def _launch_broadcast(x, y, out=None):
    """Exact result for broadcasting operands and/or a strided ``out``.

    ``pointwise_dynamic`` is the only kernel here that understands broadcasting
    and arbitrary ``out`` strides (the raw kernels index every tensor with one
    flat offset); it also validates the ``out`` shape and rejects internally
    overlapping operands, like ATen.  Above ``_BROADCAST_MATERIALIZE_MAX`` the
    broadcast is materialised first and the result is then produced by the 1-D
    ``pointwise_dynamic`` kernel, to avoid paying the general ndim codegen for
    an oversized broadcast.  (Materialised sizes always exceed ``_GATE``, so
    ``_launch`` routes them to the 1-D pw kernel, not to the raw kernels.)
    """
    shape = torch.broadcast_shapes(x.shape, y.shape)
    n_elements = 1
    for dim in shape:
        n_elements *= dim
    if n_elements <= _BROADCAST_MATERIALIZE_MAX:
        if out is None:
            return _xlogy_fast(x, y)
        _xlogy_fast(x, y, out0=out)
        return out
    if out is not None and tuple(out.shape) != tuple(shape):
        raise _out_shape_error("xlogy", shape, out)
    xb = _materialize_broadcast(x, shape)
    yb = _materialize_broadcast(y, shape)
    _, result_dtype = type_promotion(xb, yb, type_promotion=_PROMOTION)
    if out is not None:
        # the compute kernels cast on store, so computing straight into the
        # destination's dtype is what ``out.copy_(res)`` used to do
        result_dtype = out.dtype
    res = torch.empty(shape, dtype=result_dtype, device=xb.device)
    _launch(xb, yb, res)
    if out is None:
        return res
    _write_back(out, res)
    return out


def xlogy(self, other):
    logger.debug("GEMS_KUNLUNXIN XLOGY")
    x = self.contiguous()
    y = other.contiguous()
    if x.shape != y.shape:
        # ATen broadcasts ``other``; the raw kernels would index it flatly.
        return _launch_broadcast(x, y)
    _, result_dtype = type_promotion(x, y, type_promotion=_PROMOTION)
    out = torch.empty_like(x, dtype=result_dtype)
    _launch(x, y, out)
    return out


def xlogy_out(self, other, out):
    logger.debug("GEMS_KUNLUNXIN XLOGY_OUT")
    x = self.contiguous()
    y = other.contiguous()
    if not _flat_kernels_usable(x, y, out):
        # handles broadcasting, strided ``out`` and raises on a bad out shape
        return _launch_broadcast(x, y, out)
    _launch(x, y, out)
    return out


def xlogy_(self, other):
    logger.debug("GEMS_KUNLUNXIN XLOGY_")
    x = self.contiguous()
    y = other.contiguous()
    if x.shape != y.shape:
        # ATen requires ``other`` to broadcast onto ``self``; compute the
        # broadcast result straight through ``self``'s layout (``_launch_broadcast``
        # validates that the broadcast fits ``self`` and writes with its strides).
        return _launch_broadcast(x, y, out=self)
    _launch(x, y, x)
    if x.data_ptr() != self.data_ptr():
        self.copy_(x.view(self.shape))
    return self


def xlogy_tensor_scalar(self, other):
    logger.debug("GEMS_KUNLUNXIN XLOGY_TENSOR_SCALAR")
    # The flat kernels index the operand with one linear offset, so a
    # non-contiguous input is materialised first; ATen also returns a fresh
    # contiguous result for this overload.
    x = self if self.is_contiguous() else self.contiguous()
    if isinstance(other, torch.Tensor):
        other = other.item()
    return _xlogy_ts_run(x, other)


def xlogy_tensor_scalar_out(self, other, out):
    logger.debug("GEMS_KUNLUNXIN XLOGY_TENSOR_SCALAR_OUT")
    x = self.contiguous()
    if out.shape != x.shape:
        raise _out_shape_error("xlogy", x.shape, out)
    if not out.is_contiguous():
        # compute on a contiguous buffer, then scatter with ``out``'s strides
        res = torch.empty_like(x, dtype=out.dtype)
        _launch_tensor_scalar(x, res, other)
        _write_back(out, res)
        return out
    _launch_tensor_scalar(x, out, other)
    return out


def xlogy_tensor_scalar_(self, other):
    logger.debug("GEMS_KUNLUNXIN XLOGY_TENSOR_SCALAR_")
    x = self.contiguous()
    _launch_tensor_scalar(x, x, float(other))
    if x.data_ptr() != self.data_ptr():
        self.copy_(x.view(self.shape))
    return self


def xlogy_scalar_tensor(self, other):
    logger.debug("GEMS_KUNLUNXIN XLOGY_SCALAR_TENSOR")
    y = other.contiguous()
    _, result_dtype = type_promotion(self, other, type_promotion=_PROMOTION)
    out = torch.empty_like(y, dtype=result_dtype)
    _launch_scalar_tensor(y, out, self)
    return out


def xlogy_scalar_tensor_out(self, other, out):
    logger.debug("GEMS_KUNLUNXIN XLOGY_SCALAR_TENSOR_OUT")
    y = other.contiguous()
    if out.shape != y.shape:
        raise _out_shape_error("xlogy", y.shape, out)
    if not out.is_contiguous():
        # compute on a contiguous buffer, then scatter with ``out``'s strides
        res = torch.empty_like(y, dtype=out.dtype)
        _launch_scalar_tensor(y, res, self)
        _write_back(out, res)
        return out
    _launch_scalar_tensor(y, out, self)
    return out


# ---------------------------------------------------------------------------
# xlogy(tensor, scalar) flat kernels.
#
# The scalar is constant for the whole launch, so log(y) is hoisted out of the
# vector body.  A mask-free "even" kernel is used whenever the element count
# divides the tile; otherwise the masked kernel handles the tail.  The zero
# branch (x == 0 -> 0, matching ATen) is only emitted when it can differ from
# ``x * log(y)``; for finite positive y the multiply already yields a zero.
# ---------------------------------------------------------------------------


@triton.jit
def _xlogy_ts_masked(
    x_ptr,
    o_ptr,
    n_elements,
    y_val,
    BLOCK: tl.constexpr,
    ZERO_SEL: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    lb = tl.log(y_val)
    if ZERO_SEL:
        r = tl.where(x == 0.0, 0.0, x * lb)
    else:
        r = x * lb
    tl.store(o_ptr + offs, r.to(o_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _xlogy_ts_even(
    x_ptr,
    o_ptr,
    y_val,
    BLOCK: tl.constexpr,
    ZERO_SEL: tl.constexpr,
    NATIVE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    lb = tl.log(y_val)
    # ZERO_SEL can be dropped when y is finite positive (x * lb already yields
    # a (possibly signed) zero for x == 0, and the multiply is bit-identical for
    # x != 0) or when y is NaN (0 * NaN must stay NaN, matching ATen's NaN
    # precedence); it is required for y == 0, y < 0 and y == +-inf.
    # NATIVE keeps the multiply in the input dtype (only bfloat16, whose rtol of
    # 0.016 leaves ~3.3x headroom over the double-rounding bound), which removes
    # the two per-element widen/narrow conversions; every other dtype widens to
    # float32 and rounds once at the store.
    if NATIVE:
        lbn = lb.to(o_ptr.dtype.element_ty)
        r = x * lbn
    else:
        xf = x.to(tl.float32)
        if ZERO_SEL:
            r = tl.where(xf == 0.0, 0.0, xf * lb).to(o_ptr.dtype.element_ty)
        else:
            r = (xf * lb).to(o_ptr.dtype.element_ty)
    tl.store(o_ptr + offs, r)


# Fat-program geometry for the large, evenly divisible shapes.  The two dtype
# groups have different measured optima, so bytes per program are chosen per
# width: 524288 bytes for float32 (BLOCK=131072) and 262144 for the 2-byte
# dtypes (BLOCK=131072), both at 512 lanes (num_warps=16).  Grid is always a
# plain integer tuple: this backend bakes the launch grid into the compile
# options, so a per-call callable grid would recompile on every invocation.
_XLOGY_TS_PROGRAM_BYTES = 524288
_XLOGY_TS_PROGRAM_BYTES_16 = 262144
_XLOGY_TS_BIG_WARPS = 16
# This flagtree build exposes unroll_num / buffer_size_limit as real XPUOptions
# compilation fields (defaults 2 and 512); the vendor xlogy launchers use 16 and
# 8192 on every launch, so test the same codegen settings here.
_XLOGY_TS_UNROLL_NUM = 16
_XLOGY_TS_BUFFER_SIZE_LIMIT = 8192
# Small-path tile.  The 4096-element workload is per-launch dispatch bound, so
# it uses the same mask-free kernel as a plain n // block grid when the element
# count divides evenly, which keeps the mask compare and predicated load/store
# out of the kernel.  The tile is chosen so every dtype moves 16 bytes per lane
# at the 128 lanes of num_warps=4: 512 elements for float32 and 1024 for the
# 2-byte dtypes.
_XLOGY_TS_SMALL_BYTES = 2048
_XLOGY_TS_INF = float("inf")


def _xlogy_ts_run(x, other):
    if x.dtype.is_floating_point:
        out = torch.empty_like(x)
    else:
        _, result_dtype = type_promotion(x, other, type_promotion=_PROMOTION)
        out = torch.empty_like(x, dtype=result_dtype)
    n = x.numel()
    if n == 0:
        return out
    y = float(other)
    esize = x.element_size()
    fin = 0.0 < y < _XLOGY_TS_INF
    zero_sel = not fin and y == y
    if n >= 65536:
        if esize == 4:
            block = _XLOGY_TS_PROGRAM_BYTES // esize
        else:
            block = _XLOGY_TS_PROGRAM_BYTES_16 // esize
        if n % block == 0:
            _xlogy_ts_even[(n // block,)](
                x,
                out,
                y,
                BLOCK=block,
                ZERO_SEL=zero_sel,
                NATIVE=fin and esize == 2 and x.dtype == torch.bfloat16,
                num_warps=_XLOGY_TS_BIG_WARPS,
                unroll_num=_XLOGY_TS_UNROLL_NUM,
                buffer_size_limit=_XLOGY_TS_BUFFER_SIZE_LIMIT,
            )
            return out
    small = _XLOGY_TS_SMALL_BYTES // esize
    if n % small == 0:
        _xlogy_ts_even[(n // small,)](
            x,
            out,
            y,
            BLOCK=small,
            ZERO_SEL=zero_sel,
            NATIVE=False,
            num_warps=4,
            unroll_num=_XLOGY_TS_UNROLL_NUM,
            buffer_size_limit=_XLOGY_TS_BUFFER_SIZE_LIMIT,
        )
    else:
        _xlogy_ts_masked[((n + small - 1) // small,)](
            x, out, n, y, BLOCK=small, ZERO_SEL=zero_sel, num_warps=4
        )
    return out
