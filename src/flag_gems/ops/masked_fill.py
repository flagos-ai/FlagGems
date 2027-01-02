# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import math
import struct

import torch
import triton
import triton.language as tl

from flag_gems.ops.clone import clone
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import broadcastable_to, pointwise_dynamic

logger = logging.getLogger(__name__)

# One 128-bit transaction per thread: 4 warps over 1024 elements is 8 elements
# per thread for 16-bit dtypes. The mid-size class prefers fewer, fatter
# programs because its kernel run is too short to amortize the launch.
_FLAT_BLOCK = 1024
_FLAT_WARPS = 4
_MID_BLOCK = 4096
_MID_WARPS = 8
_MID_MIN_NUMEL = 1 << 17
_MID_MAX_NUMEL = 1 << 28
_INT32_MAX = 1 << 31


@pointwise_dynamic(
    is_tensor=[True, True, False, False],
    dtypes=[None, None, None, tl.constexpr],
    promotion_methods=[(0, "NO_OPMATH")],
)
@triton.jit
def masked_fill_kernel(inp, mask, value, VALUE_IS_FP64_BITS: tl.constexpr):
    if VALUE_IS_FP64_BITS:
        value = tl.cast(value, tl.int64).to(tl.float64, bitcast=True)
    return tl.where(mask, tl.cast(value, inp.dtype), inp)


@pointwise_dynamic(is_tensor=[True, True, True], promotion_methods=[(0, "NO_OPMATH")])
@triton.jit
def masked_fill_tensor_kernel(inp, mask, value):
    # Convert the fill before selection so untouched int64 elements never pass
    # through a floating-point common type. The value remains on the device.
    return tl.where(mask, tl.cast(value, inp.dtype), inp)


@pointwise_dynamic(
    is_tensor=[True, True, True, False, False, False, False, False],
    dtypes=[None, None, None, None, None, tl.constexpr, tl.constexpr, tl.constexpr],
    num_outputs=2,
    promotion_methods=[(0, "NO_OPMATH"), (1, "NO_OPMATH")],
)
@triton.jit
def masked_fill_complex_scalar_kernel(
    real,
    imag,
    mask,
    value_real,
    value_imag,
    VALUE_IS_FP64_BITS: tl.constexpr,
    NEGATE_REAL: tl.constexpr,
    NEGATE_IMAG: tl.constexpr,
):
    if NEGATE_REAL:
        real = -real
    if NEGATE_IMAG:
        imag = -imag
    if VALUE_IS_FP64_BITS:
        value_real = tl.cast(value_real, tl.int64).to(tl.float64, bitcast=True)
        value_imag = tl.cast(value_imag, tl.int64).to(tl.float64, bitcast=True)
    return (
        tl.where(mask, tl.cast(value_real, real.dtype), real),
        tl.where(mask, tl.cast(value_imag, imag.dtype), imag),
    )


@pointwise_dynamic(
    is_tensor=[True, True, True, True, True, False, False, False, False, False],
    dtypes=[None, None, None, None, None] + [tl.constexpr] * 5,
    num_outputs=2,
    promotion_methods=[(0, "NO_OPMATH"), (1, "NO_OPMATH")],
)
@triton.jit
def masked_fill_complex_tensor_kernel(
    real,
    imag,
    mask,
    value_real,
    value_imag,
    VALUE_IS_COMPLEX: tl.constexpr,
    NEGATE_REAL: tl.constexpr,
    NEGATE_IMAG: tl.constexpr,
    NEGATE_VALUE_REAL: tl.constexpr,
    NEGATE_VALUE_IMAG: tl.constexpr,
):
    if NEGATE_REAL:
        real = -real
    if NEGATE_IMAG:
        imag = -imag
    filled_real = tl.cast(value_real, real.dtype)
    filled_imag = (
        tl.cast(value_imag, imag.dtype)
        if VALUE_IS_COMPLEX
        else tl.cast(0.0, imag.dtype)
    )
    if NEGATE_VALUE_REAL:
        filled_real = -filled_real
    if NEGATE_VALUE_IMAG:
        filled_imag = -filled_imag
    return (
        tl.where(mask, filled_real, real),
        tl.where(mask, filled_imag, imag),
    )


def _scalar_payload(value, dtype):
    if not isinstance(value, (bool, int, float, complex)):
        raise TypeError("masked_fill requires a scalar or a scalar tensor")
    if dtype == torch.bool:
        return bool(value), False
    if isinstance(value, complex):
        if value.imag != 0:
            raise RuntimeError("a complex value cannot fill a real tensor")
        value = value.real
    if not dtype.is_floating_point:
        info = torch.iinfo(dtype)
        if isinstance(value, float) and not math.isfinite(value):
            raise RuntimeError(f"value cannot be converted to {dtype} without overflow")
        minimum = (
            -info.max if dtype == torch.uint8 and isinstance(value, int) else info.min
        )
        if value < minimum or value > info.max:
            raise RuntimeError(f"value cannot be converted to {dtype} without overflow")
        return (int(value) % 256 if dtype == torch.uint8 else int(value)), False
    if math.isfinite(value) and abs(value) > torch.finfo(dtype).max:
        raise RuntimeError(f"value cannot be converted to {dtype} without overflow")
    if dtype == torch.float64:
        # The ordinary Python-float kernel ABI is FP32. Send the original bits
        # as an integer argument instead of allocating a scalar device tensor.
        return struct.unpack("q", struct.pack("d", float(value)))[0], True
    return value, False


def _device_scalar_needs_checked_conversion(source, target):
    """Return whether a tensor's values can exceed Scalar conversion's range."""
    if source == target or source == torch.bool:
        return False
    if source.is_complex:
        if not target.is_complex:
            # A zero imaginary part is legal, so dtype alone cannot reject it.
            return True
        source = torch.float32 if source == torch.complex64 else torch.float64
    if target == torch.bool:
        return False
    if target.is_complex:
        target = torch.float32 if target == torch.complex64 else torch.float64
    if target.is_floating_point:
        maximum = torch.finfo(target).max
        if source.is_floating_point:
            return torch.finfo(source).max > maximum
        info = torch.iinfo(source)
        return max(abs(info.min), info.max) > maximum
    if source.is_floating_point:
        # Includes NaN/Inf and negative floating values for unsigned outputs.
        return True
    source_info, target_info = torch.iinfo(source), torch.iinfo(target)
    minimum = -target_info.max if target == torch.uint8 else target_info.min
    return source_info.min < minimum or source_info.max > target_info.max


def _masked_fill(inp, mask, value, *, out=None):
    if mask.dtype != torch.bool:
        raise RuntimeError("masked_fill only supports boolean masks")
    if mask.device != inp.device:
        raise RuntimeError("masked_fill requires input and mask on the same device")
    if out is not None and not broadcastable_to(mask.shape, inp.shape):
        raise RuntimeError("masked_fill_ cannot expand the input shape")
    out_args = {} if out is None else {"out0": out}
    if isinstance(value, torch.Tensor):
        if value.ndim != 0:
            raise RuntimeError("masked_fill only supports a 0-dimensional value tensor")
        if value.device.type == "cpu" or _device_scalar_needs_checked_conversion(
            value.dtype, inp.dtype
        ):
            # ATen's Tensor overload converts through Scalar. Only source
            # dtypes whose entire range is safe may skip that checked path.
            # This synchronization is necessary for narrowing conversions in
            # eager mode; that value-dependent path is not graph-capturable.
            if value.device.type != "cpu":
                is_capturing = getattr(
                    torch_device_fn, "is_current_stream_capturing", None
                )
                with torch_device_fn.device(inp.device):
                    if is_capturing is not None and is_capturing():
                        raise RuntimeError(
                            "masked_fill checked device-scalar conversion is not "
                            "supported during graph capture; use a scalar tensor "
                            "whose dtype range is contained in the input dtype"
                        )
            value = value.item()
        else:
            if value.device != inp.device:
                value = value.to(inp.device, non_blocking=True)
            if inp.is_complex():
                return _masked_fill_complex(inp, mask, value, out=out)
            return masked_fill_tensor_kernel(inp, mask, value, **out_args)
    if inp.is_complex():
        return _masked_fill_complex(inp, mask, value, out=out)
    payload, bits = _scalar_payload(value, inp.dtype)
    return masked_fill_kernel(inp, mask, payload, bits, **out_args)


def _physical_view(tensor):
    # Clear flags on a new metadata-only view, never on the caller's object.
    # Do not call conj/resolve_conj: those may be registered compute operators.
    conjugate, negative = tensor.is_conj(), tensor.is_neg()
    if conjugate or negative:
        tensor = tensor.as_strided(
            tensor.shape, tensor.stride(), tensor.storage_offset()
        )
        torch._C._set_conj(tensor, False)
        torch._C._set_neg(tensor, False)
    return tensor, conjugate, negative


def _masked_fill_complex(inp, mask, value, *, out=None):
    shape = torch.broadcast_shapes(inp.shape, mask.shape)
    if out is None:
        out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
    result = out
    inp, inp_conj, inp_neg = _physical_view(inp)
    out, out_conj, out_neg = _physical_view(out)
    # Untouched in-place elements keep their physical bits without two negations.
    negate_real = inp_neg != out_neg
    negate_imag = (inp_conj != inp_neg) != (out_conj != out_neg)
    real_inp, real_out = torch.view_as_real(inp), torch.view_as_real(out)
    real, imag = real_inp[..., 0], real_inp[..., 1]
    out_real, out_imag = real_out[..., 0], real_out[..., 1]
    if isinstance(value, torch.Tensor):
        value, value_conj, value_neg = _physical_view(value)
        is_complex = value.is_complex()
        aliases_output = torch._C._is_alias_of(out, value)
        if is_complex:
            parts = torch.view_as_real(value)
            if aliases_output:
                # ATen reads the Tensor overload through Scalar before writes.
                # Snapshot physical components once, before any output CTA.
                parts = clone(parts)
            value_real, value_imag = parts[0], parts[1]
        else:
            if aliases_output:
                value = clone(value)
            value_real = value_imag = value
        masked_fill_complex_tensor_kernel(
            real,
            imag,
            mask,
            value_real,
            value_imag,
            is_complex,
            negate_real,
            negate_imag,
            value_neg != out_neg,
            ((value_conj != value_neg) if is_complex else False)
            != (out_conj != out_neg),
            out0=out_real,
            out1=out_imag,
        )
    else:
        value = complex(value)
        if out_conj:
            value = value.conjugate()
        if out_neg:
            value = -value
        payload_real, bits = _scalar_payload(value.real, real.dtype)
        payload_imag, _ = _scalar_payload(value.imag, real.dtype)
        masked_fill_complex_scalar_kernel(
            real,
            imag,
            mask,
            payload_real,
            payload_imag,
            bits,
            negate_real,
            negate_imag,
            out0=out_real,
            out1=out_imag,
        )
    return result


@pointwise_dynamic(is_tensor=[True, True, False], promotion_methods=[(0, "NO_OPMATH")])
@triton.jit
def masked_fill_backward_kernel(grad_output, expand_mask, zero):
    # d/d input of ``where(mask, value, input)``: the upstream gradient is
    # propagated unchanged wherever the mask is false and is zeroed out on
    # every selected position. ``zero`` keeps the output dtype identical to
    # ``grad_output`` for every supported floating dtype. This generic path
    # covers arbitrary rank, non-contiguous inputs and every broadcast mask.
    return tl.where(expand_mask == 1, zero, grad_output)


@pointwise_dynamic(is_tensor=[True, True, False], promotion_methods=[(0, "NO_OPMATH")])
@triton.jit
def masked_fill_value_grad_kernel(grad_output, expand_mask, zero):
    # d/d value of ``where(mask, value, input)`` with a 0-dim value broadcast
    # over the masked positions: keep the upstream gradient only where the
    # mask is true. The reduction to a 0-dim tensor happens in ``sum``.
    return tl.where(expand_mask == 1, grad_output, zero)


_MAX_GRID = 65535


@triton.jit
def masked_fill_backward_flat_kernel(
    grad_ptr,
    mask_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    INT64: tl.constexpr,
):
    """Flat ``grad_output`` with a mask of the same shape and layout."""
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    num_blocks = tl.cdiv(n_elements, BLOCK)
    for block_idx in range(pid, num_blocks, stride):
        if INT64:
            offs = block_idx.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        else:
            offs = block_idx * BLOCK + tl.arange(0, BLOCK)
        if EVEN:
            grad = tl.load(grad_ptr + offs)
            keep = tl.load(mask_ptr + offs)
            tl.store(
                out_ptr + offs, tl.where(keep, tl.zeros((BLOCK,), grad.dtype), grad)
            )
        else:
            in_bounds = offs < n_elements
            grad = tl.load(grad_ptr + offs, mask=in_bounds, other=0.0)
            keep = tl.load(mask_ptr + offs, mask=in_bounds, other=0)
            tl.store(
                out_ptr + offs,
                tl.where(keep, tl.zeros((BLOCK,), grad.dtype), grad),
                mask=in_bounds,
            )


@triton.jit
def masked_fill_backward_wrap_kernel(
    grad_ptr,
    mask_ptr,
    out_ptr,
    n_elements,
    MASK_N: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    INT64: tl.constexpr,
):
    """Flat ``grad_output`` with a mask that repeats every ``MASK_N`` elements.

    Only leading dimensions may be broadcast: the mask is contiguous and its
    trailing run is a suffix of ``grad_output.shape``.
    """
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    num_blocks = tl.cdiv(n_elements, BLOCK)
    for block_idx in range(pid, num_blocks, stride):
        if INT64:
            offs = block_idx.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        else:
            offs = block_idx * BLOCK + tl.arange(0, BLOCK)
        if EVEN:
            grad = tl.load(grad_ptr + offs)
            keep = tl.load(mask_ptr + (offs % MASK_N))
            tl.store(
                out_ptr + offs, tl.where(keep, tl.zeros((BLOCK,), grad.dtype), grad)
            )
        else:
            in_bounds = offs < n_elements
            grad = tl.load(grad_ptr + offs, mask=in_bounds, other=0.0)
            keep = tl.load(mask_ptr + (offs % MASK_N), mask=in_bounds, other=0)
            tl.store(
                out_ptr + offs,
                tl.where(keep, tl.zeros((BLOCK,), grad.dtype), grad),
                mask=in_bounds,
            )


@triton.jit
def masked_fill_backward_sum_flat_kernel(
    grad_ptr,
    mask_ptr,
    part_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    INT64: tl.constexpr,
):
    """Partial sums of the upstream gradient over the selected positions."""
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    num_blocks = tl.cdiv(n_elements, BLOCK)
    acc_dtype = tl.float64 if grad_ptr.dtype.element_ty == tl.float64 else tl.float32
    acc = tl.zeros((BLOCK,), dtype=acc_dtype)
    for block_idx in range(pid, num_blocks, stride):
        if INT64:
            offs = block_idx.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        else:
            offs = block_idx * BLOCK + tl.arange(0, BLOCK)
        in_bounds = offs < n_elements
        grad = tl.load(grad_ptr + offs, mask=in_bounds, other=0.0)
        keep = tl.load(mask_ptr + offs, mask=in_bounds, other=0)
        acc += tl.where(keep, grad.to(acc_dtype), 0.0)
    tl.store(part_ptr + pid, tl.sum(acc))


@triton.jit
def masked_fill_backward_sum_wrap_kernel(
    grad_ptr,
    mask_ptr,
    part_ptr,
    n_elements,
    MASK_N: tl.constexpr,
    BLOCK: tl.constexpr,
    INT64: tl.constexpr,
):
    """Partial sums with a mask that repeats every ``MASK_N`` elements."""
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    num_blocks = tl.cdiv(n_elements, BLOCK)
    acc_dtype = tl.float64 if grad_ptr.dtype.element_ty == tl.float64 else tl.float32
    acc = tl.zeros((BLOCK,), dtype=acc_dtype)
    for block_idx in range(pid, num_blocks, stride):
        if INT64:
            offs = block_idx.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        else:
            offs = block_idx * BLOCK + tl.arange(0, BLOCK)
        in_bounds = offs < n_elements
        grad = tl.load(grad_ptr + offs, mask=in_bounds, other=0.0)
        keep = tl.load(mask_ptr + (offs % MASK_N), mask=in_bounds, other=0)
        acc += tl.where(keep, grad.to(acc_dtype), 0.0)
    tl.store(part_ptr + pid, tl.sum(acc))


def masked_fill(inp, mask, value):
    logger.debug("GEMS MASKED_FILL")
    if torch.is_grad_enabled() and (
        inp.requires_grad or (torch.is_tensor(value) and value.requires_grad)
    ):
        return MaskedFillFunction.apply(inp, mask, value)
    # pointwise_dynamic performs the mutual broadcast; functional masked_fill
    # may expand the input, unlike the inplace entry.
    return _masked_fill(inp, mask, value)


def _masked_fill_forward(inp, mask, value):
    """Reuse the shared functional forward (including mutual broadcasting)."""
    return _masked_fill(
        inp.detach(), mask, value.detach() if torch.is_tensor(value) else value
    )


def _flat_run_length(grad_shape, mask_shape):
    """Trailing run length over which a contiguous mask repeats.

    Returns ``None`` when the mask cannot be addressed by a single modulo of
    the flat ``grad_output`` index, i.e. when some leading dimension of
    ``grad_output`` is not broadcast or the mask is not a suffix of its shape.
    """
    rank = len(grad_shape)
    if len(mask_shape) > rank:
        return None
    padded = (1,) * (rank - len(mask_shape)) + tuple(mask_shape)
    run = 1
    dim = rank - 1
    while dim >= 0 and padded[dim] == grad_shape[dim]:
        run *= grad_shape[dim]
        dim -= 1
    for leading in range(dim + 1):
        if padded[leading] != 1:
            return None
    return run


def _flat_tile(numel):
    if _MID_MIN_NUMEL < numel < _MID_MAX_NUMEL:
        return _MID_BLOCK, _MID_WARPS
    return _FLAT_BLOCK, _FLAT_WARPS


def _flat_ready(grad_output, mask, out):
    """Vector-wide alignment of every pointer in the flat fast path."""
    mask_ptr = 0 if mask is None else mask.data_ptr()
    return ((grad_output.data_ptr() | out.data_ptr() | mask_ptr) & 15) == 0


def _masked_fill_input_grad(grad_output, mask):
    """Gradient with respect to ``input``: zero on masked positions."""
    if grad_output.is_complex():
        grad_real = torch.view_as_real(grad_output)
        mask_real = mask.expand(grad_output.shape).unsqueeze(-1).expand_as(grad_real)
        out_real = _masked_fill_input_grad(grad_real, mask_real)
        return torch.view_as_complex(out_real.contiguous())
    numel = grad_output.numel()
    if grad_output.ndim == 0:
        # A 0-dim input has a single element: the mask either zeroes it or
        # propagates it unchanged.
        return masked_fill_backward_kernel(grad_output, mask, 0)
    if numel == 0:
        return torch.empty_like(grad_output)

    out = None
    wrap = None
    if grad_output.is_contiguous() and mask.is_contiguous():
        if grad_output.shape == mask.shape:
            wrap = 0
        else:
            wrap = _flat_run_length(grad_output.shape, mask.shape)

    if wrap is not None and numel > 0:
        out = torch.empty_like(grad_output)
        if _flat_ready(grad_output, mask, out):
            block, warps = _flat_tile(numel)
            even = (numel % block) == 0
            int64 = numel >= _INT32_MAX
            logger.debug("GEMS MASKED_FILL_BACKWARD")
            if wrap == 0:
                kernel = masked_fill_backward_flat_kernel
            else:
                kernel = masked_fill_backward_wrap_kernel
            # constexpr order follows the kernel signature:
            # ``(MASK_N, BLOCK, EVEN, INT64)`` for the wrapped variant and
            # ``(BLOCK, EVEN, INT64)`` otherwise.
            consts = (wrap, block, even, int64) if wrap else (block, even, int64)
            with torch_device_fn.device(grad_output.device):
                kernel[(min(triton.cdiv(numel, block), _MAX_GRID),)](
                    grad_output, mask, out, numel, *consts, num_warps=warps
                )
            return out

    expand_mask = mask.expand(grad_output.shape)
    logger.debug("GEMS MASKED_FILL_BACKWARD")
    return masked_fill_backward_kernel(grad_output, expand_mask, 0)


def _masked_fill_value_grad(grad_output, mask):
    """Gradient with respect to a 0-dim differentiable ``value`` tensor.

    ``value`` is broadcast over every selected element, so its gradient is the
    sum of the upstream gradients at the masked positions
    (``ATen``: ``grad.masked_select(mask).sum()``).
    """
    if grad_output.is_complex():
        grad_real = torch.view_as_real(grad_output)
        g_re = _masked_fill_value_grad(grad_real[..., 0].contiguous(), mask)
        g_im = _masked_fill_value_grad(grad_real[..., 1].contiguous(), mask)
        return torch.view_as_complex(
            torch.cat((g_re.unsqueeze(-1), g_im.unsqueeze(-1)), dim=-1)
        )
    numel = grad_output.numel()
    if grad_output.ndim == 0:
        # The single element is either fully replaced by ``value`` or not
        # reached by the broadcast at all.
        return masked_fill_value_grad_kernel(grad_output, mask, 0)

    from flag_gems.ops.sum import sum as _sum

    if numel == 0:
        return torch.zeros([], dtype=torch.float32, device=grad_output.device)

    wrap = None
    if grad_output.is_contiguous() and mask.is_contiguous():
        if grad_output.shape == mask.shape:
            wrap = 0
        else:
            wrap = _flat_run_length(grad_output.shape, mask.shape)

    if wrap is not None and numel > 0:
        block, warps = _flat_tile(numel)
        num_parts = min(triton.cdiv(numel, block), _MAX_GRID)
        acc_dtype = (
            torch.float64 if grad_output.dtype == torch.float64 else torch.float32
        )
        parts = torch.empty(num_parts, dtype=acc_dtype, device=grad_output.device)
        if _flat_ready(grad_output, mask, parts):
            int64 = numel >= _INT32_MAX
            logger.debug("GEMS MASKED_FILL_VALUE_BACKWARD")
            if wrap == 0:
                kernel = masked_fill_backward_sum_flat_kernel
                consts = (block, int64)
            else:
                kernel = masked_fill_backward_sum_wrap_kernel
                consts = (wrap, block, int64)
            with torch_device_fn.device(grad_output.device):
                kernel[(num_parts,)](
                    grad_output, mask, parts, numel, *consts, num_warps=warps
                )
            # ATen accumulates the selected elements in float32; the partial sums
            # above are already float32, so the final reduction keeps that dtype.
            return _sum(parts)

    logger.debug("GEMS MASKED_FILL_VALUE_BACKWARD")
    masked_grad = masked_fill_value_grad_kernel(
        grad_output, mask.expand(grad_output.shape), 0
    )
    acc_dtype = torch.float64 if grad_output.dtype == torch.float64 else torch.float32
    return _sum(masked_grad, dtype=acc_dtype)


class MaskedFillFunction(torch.autograd.Function):
    """Autograd wrapper around the Triton ``masked_fill`` kernel.

    ``torch.masked_fill`` has no standalone ``aten::masked_fill_backward``
    schema: ATen derives the backward from ``derivatives.yaml`` as
    ``grad_input = grad.masked_fill(mask, 0)`` and, for the ``.Tensor``
    overload, ``grad_value = grad.masked_select(mask).sum()``. This wrapper
    keeps the FlagGems entry differentiable with a fused Triton kernel for the
    input gradient and a fused masked reduction for a 0-dim ``value``.

    The ATen-generated formula stays in place for the ``torch.masked_fill``
    dispatch path: its input gradient is itself ``masked_fill``, so it
    redispatches into the FlagGems kernel below. Only the direct FlagGems
    entry can also replace the ``masked_select().sum()`` value gradient.
    """

    @staticmethod
    def forward(ctx, inp, mask, value):
        logger.debug("GEMS MASKED_FILL_FORWARD")
        ctx.save_for_backward(mask)
        ctx.inp_shape = tuple(inp.shape)
        ctx.value_dtype = value.dtype if torch.is_tensor(value) else None
        ctx.value_device = value.device if torch.is_tensor(value) else None
        return _masked_fill_forward(inp, mask, value)

    @staticmethod
    def backward(ctx, grad_output):
        logger.debug("GEMS MASKED_FILL_AUTOGRAD_BACKWARD")
        (mask,) = ctx.saved_tensors

        grad_inp = None
        if ctx.needs_input_grad[0]:
            grad_inp = _masked_fill_input_grad(grad_output, mask)
            if tuple(grad_inp.shape) != ctx.inp_shape:
                if grad_inp.numel() == 0:
                    grad_inp = torch.zeros(
                        ctx.inp_shape, dtype=grad_inp.dtype, device=grad_inp.device
                    )
                else:
                    from flag_gems.ops.sum_to_size import sum_to_size

                    if grad_inp.is_complex():
                        grad_inp = torch.view_as_complex(
                            sum_to_size(
                                torch.view_as_real(grad_inp), ctx.inp_shape + (2,)
                            ).contiguous()
                        )
                    else:
                        grad_inp = sum_to_size(grad_inp, ctx.inp_shape)

        grad_value = None
        if ctx.needs_input_grad[2]:
            grad_value = _masked_fill_value_grad(grad_output, mask)
            if ctx.value_dtype is not None:
                if grad_value.is_complex() and not ctx.value_dtype.is_complex:
                    grad_value = grad_value.real
                if (
                    grad_value.dtype != ctx.value_dtype
                    or grad_value.device != ctx.value_device
                ):
                    grad_value = grad_value.to(
                        device=ctx.value_device, dtype=ctx.value_dtype
                    )

        return grad_inp, None, grad_value


def masked_fill_(inp, mask, value):
    logger.debug("GEMS MASKED_FILL_")
    return _masked_fill(inp, mask, value, out=inp)


def masked_fill_backward(
    grad_output, mask, value=None, *, needs_input_grad=(True, True)
):
    """Return the input gradient and, for a tensor fill value, its scalar gradient."""
    need_input, need_value = needs_input_grad
    grad_input = _masked_fill_input_grad(grad_output, mask) if need_input else None
    grad_value = None
    if need_value and torch.is_tensor(value):
        grad_value = _masked_fill_value_grad(grad_output, mask)
        if grad_value.is_complex() and not value.dtype.is_complex:
            grad_value = grad_value.real
        grad_value = grad_value.to(device=value.device, dtype=value.dtype)
    return grad_input, grad_value
