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

import torch
import triton
import triton.language as tl

from flag_gems.runtime import device, torch_device_fn

from ..utils.codegen_config_utils import CodeGenConfig
from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)
device = device.name


@triton.jit
def _maximum_values(X, Y):
    # bfloat16 has no native compare on this target, and llc cannot select the
    # ordered fp16 compare that the NaN check below lowers to; evaluate both
    # narrow types in fp32.  The casts are exact, so raising to fp32 cannot
    # change ties or signed zeros, and the wrapper casts the result back.
    if X.dtype == tl.bfloat16 or X.dtype == tl.float16:
        X = X.to(tl.float32)
        Y = Y.to(tl.float32)
    r = tl.maximum(X, Y)
    # The XPU compiler ignores ``tl.maximum``'s ``propagate_nan`` flag
    # (``max(1.0, NaN)`` returned 1.0), so select a NaN operand explicitly.
    # ATen's maximum propagates NaN from either side.
    if X.dtype.is_floating():
        # One NaN test covers both operands. Taking absolute values first
        # keeps opposite infinities from generating a spurious NaN.
        magnitude = tl.abs(X) + tl.abs(Y)
        r = tl.where(magnitude == magnitude, r, magnitude)
    return r


@pointwise_dynamic(
    is_tensor=[True, True],
    promotion_methods=[(0, 1, "DEFAULT")],
    config=CodeGenConfig(
        512,
        (65536, 65536, 65536),
        32,
        True,
        prefer_1d_tile=True,
        unroll_num=16,
        buffer_size_limit=4096,
    ),
)
@triton.jit
def maximum_kernel(X, Y):
    return _maximum_values(X, Y)


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def maximum_kernel_tensor_scalar(X, Y):
    return _maximum_values(X, Y.to(X.dtype))


@triton.jit
def _maximum_grad_values(X, Y, dOut, IS_SELF: tl.constexpr):
    """ATen's element-wise maximum gradient, evaluated in one pass.

    ATen derives both operands from ``where(self == other, grad / 2, grad)`` and
    then zeroes the strictly smaller side: ties split the upstream gradient,
    equal values therefore receive ``grad / 2`` from both directions, and NaN
    operands keep the whole gradient on both sides because ``==``, ``<`` and
    ``>`` are all false for them.  ``dOut * 0.5`` is bit-identical to ATen's
    ``grad / 2`` because half of a binary float is exact.
    """
    grad = tl.where(X == Y, dOut * 0.5, dOut)
    if IS_SELF:
        loser = X < Y
    else:
        loser = X > Y
    return tl.where(loser, tl.zeros_like(grad), grad)


# The two gradients share the comparisons above, so the common case where both
# operands require grad is a single kernel with two outputs.  Pointwise
# broadcasting is resolved by the generated wrapper, and the caller reduces
# broadcast operands afterwards.
@pointwise_dynamic(
    promotion_methods=[(0, 1, 2, "DEFAULT"), (0, 1, 2, "DEFAULT")], num_outputs=2
)
@triton.jit
def maximum_backward_kernel(X, Y, dOut):
    return _maximum_grad_values(X, Y, dOut, True), _maximum_grad_values(
        X, Y, dOut, False
    )


@pointwise_dynamic(promotion_methods=[(0, 1, 2, "DEFAULT")])
@triton.jit
def maximum_backward_self_kernel(X, Y, dOut):
    return _maximum_grad_values(X, Y, dOut, True)


@pointwise_dynamic(promotion_methods=[(0, 1, 2, "DEFAULT")])
@triton.jit
def maximum_backward_other_kernel(X, Y, dOut):
    return _maximum_grad_values(X, Y, dOut, False)


# Dense fast-path launch geometry.  Measured on P800 (4096,4096), fp16:
# a pure 5-stream copy is 0.11 ms (~1.5 TB/s), the compare/select formulation
# 1.14 ms, and the compare-free formulation below 0.16 ms; adding the NaN guard
# costs 0.08 ms.  BLOCK=1024 launches 16384 programs and is 2x slower even for
# the copy, so the tile is bounded at 16384 and shrunk for small tensors.
_MAXIMUM_BACKWARD_BLOCK = 16384
_MAXIMUM_BACKWARD_BLOCK_MIN = 256
_MAXIMUM_BACKWARD_WARPS = 4


@triton.jit
def _nan01(v):
    """1.0 where ``v`` is NaN, else 0.0, using only min/max/mul.

    A float ``setcc`` (fp or int) is pathologically slow in this Triton
    lowering: one ordered compare costs ~0.6 ms on 16M elements and the
    two-compare NaN self-tests blew up to 7-13 ms.  ``tl.minimum``/``tl.maximum``
    ignore NaN on XPU, so for a NaN ``min(v, 1e30) - max(v, -1e30)`` is
    ``2e30`` while every real value, including +-inf, gives a non-positive
    residual.  Scaling by 1e-30 (a *normal* constant; using the subnormal 1e-38
    here silently reverted to a scalar path and cost 25 ms) and clamping yields
    the 0/1 indicator without a single setcc.
    """
    hi = tl.minimum(v, 1e30)
    lo = tl.maximum(v, -1e30)
    return tl.minimum(tl.maximum((hi - lo) * 1e-30, 0.0), 1.0)


@triton.jit
def _maximum_backward_flat_kernel(
    X,
    Y,
    dOut,
    gX,
    gY,
    n_elements,
    SELF_GRAD: tl.constexpr,
    OTHER_GRAD: tl.constexpr,
    BLOCK: tl.constexpr,
    LARGE: tl.constexpr,
):
    """One flat pass over already-contiguous operands of identical shape.

    ``SELF_GRAD``/``OTHER_GRAD`` are constexpr so a single-sided graph compiles a
    kernel that never stores through the unused output pointer.

    ATen's gradient is ``where(x == y, g/2, g)`` with the strictly smaller side
    zeroed.  Writing ``pos = step(x - y)`` and ``neg = step(y - x)`` (each 1/0,
    both 0 on ties), the scales are ``0.5 + 0.5*pos - 0.5*neg`` and
    ``0.5 - 0.5*pos + 0.5*neg``: ties get half on both sides.  When either input
    is NaN both indicators are 0, which would look like a tie, so the NaN
    indicator restores the full gradient on both sides.
    """
    pid = tl.program_id(0)
    if LARGE:
        pid = pid.to(tl.int64)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(Y + offsets, mask=mask, other=0.0).to(tl.float32)
    grad = tl.load(dOut + offsets, mask=mask, other=0.0).to(tl.float32)
    d = x - y
    pos = tl.minimum(tl.maximum(d * 1e30 * 1e30, 0.0), 1.0)
    neg = tl.minimum(tl.maximum(-d * 1e30 * 1e30, 0.0), 1.0)
    scale_x = 0.5 + 0.5 * pos - 0.5 * neg
    scale_y = 0.5 - 0.5 * pos + 0.5 * neg
    nanf = tl.minimum(_nan01(x) + _nan01(y), 1.0)
    scale_x = scale_x * (1.0 - nanf) + nanf
    scale_y = scale_y * (1.0 - nanf) + nanf
    if SELF_GRAD:
        tl.store(gX + offsets, (grad * scale_x).to(gX.dtype.element_ty), mask=mask)
    if OTHER_GRAD:
        tl.store(gY + offsets, (grad * scale_y).to(gY.dtype.element_ty), mask=mask)


def _maximum_backward_block(n_elements):
    block = triton.next_power_of_2(max(n_elements, _MAXIMUM_BACKWARD_BLOCK_MIN))
    return min(block, _MAXIMUM_BACKWARD_BLOCK)


def _flat_maximum_grad(grad_output, X, Y, needs_X, needs_Y):
    grad_X = (
        torch.empty_like(X, memory_format=torch.contiguous_format) if needs_X else None
    )
    grad_Y = (
        torch.empty_like(Y, memory_format=torch.contiguous_format) if needs_Y else None
    )
    n_elements = X.numel()
    if n_elements:
        block = _maximum_backward_block(n_elements)
        grid = ((n_elements + block - 1) // block,)
        # An unused output slot reuses an input pointer; the constexpr guard keeps
        # the kernel from ever storing through it.
        _maximum_backward_flat_kernel[grid](
            X,
            Y,
            grad_output,
            grad_X if needs_X else X,
            grad_Y if needs_Y else Y,
            n_elements,
            SELF_GRAD=needs_X,
            OTHER_GRAD=needs_Y,
            BLOCK=block,
            LARGE=n_elements > 2147483647,
            num_warps=_MAXIMUM_BACKWARD_WARPS,
        )
    return grad_X, grad_Y


def _flat_maximum_grad_applicable(grad_output, X, Y):
    return (
        X.shape == Y.shape == grad_output.shape
        and X.dtype == Y.dtype == grad_output.dtype
        and X.is_contiguous()
        and Y.is_contiguous()
        and grad_output.is_contiguous()
    )


# ---------------------------------------------------------------------------
# Broadcast-gradient reduction
#
# The generic sum_to_size routes a partial reduction through flag_gems' generic
# sum_dim, whose axis-0 tile is rejected by the XPU compiler ("axis must not be
# 0 for 2D+ shapes"), and this backend's sum_dim launch-faulted on a tiny
# (4, 3) fp16 reduction.  A maximum backward only needs a sum over the operand's
# broadcast dimensions, so reduce it here as a row sum: permute the kept
# dimensions in front, flatten the reduced ones into a single trailing axis and
# sum each row.  Tiles are single-shot and capped at 8192 lanes, the only
# reduction geometry the XPU lowering handles exactly; wider rows are staged
# through fp32 partial sums.
_ROW_SUM_BLOCK = 8192
_ROW_SUM_CHUNK = 4096


@triton.jit
def _row_sum_kernel(inp, out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    values = tl.load(inp + row * N + offsets, mask=offsets < N, other=0.0)
    acc = tl.sum(values.to(tl.float32), axis=0)
    tl.store(out + row, acc.to(out.dtype.element_ty))


@triton.jit
def _row_sum_partial_kernel(inp, part, N, nchunks, CHUNK: tl.constexpr):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    offsets = chunk * CHUNK + tl.arange(0, CHUNK)
    values = tl.load(inp + row * N + offsets, mask=offsets < N, other=0.0)
    acc = tl.sum(values.to(tl.float32), axis=0)
    tl.store(part + row * nchunks + chunk, acc)


def _row_sum_2d(flat, M, N, out_dtype):
    """Sum the contiguous (M, N) view along its trailing axis."""
    if N <= _ROW_SUM_BLOCK:
        out = torch.empty(M, dtype=out_dtype, device=flat.device)
        if M:
            _row_sum_kernel[(M,)](flat, out, N, BLOCK=triton.next_power_of_2(max(N, 1)))
        return out
    nchunks = triton.cdiv(N, _ROW_SUM_CHUNK)
    part = torch.empty((M, nchunks), dtype=torch.float32, device=flat.device)
    _row_sum_partial_kernel[(M, nchunks)](flat, part, N, nchunks, CHUNK=_ROW_SUM_CHUNK)
    return _row_sum_2d(part, M, nchunks, out_dtype)


def _sum_to_size(grad, *target_shape):
    """Sum ``grad`` down to an operand's broadcast shape."""
    target = tuple(target_shape)
    gshape = grad.shape
    leading = grad.ndim - len(target)
    reduce_dims = list(range(leading))
    for i in range(leading, grad.ndim):
        if target[i - leading] == 1 and gshape[i] != 1:
            reduce_dims.append(i)
    if not reduce_dims:
        return grad.reshape(target)

    kept = [i for i in range(grad.ndim) if i not in set(reduce_dims)]
    M = 1
    for i in kept:
        M *= gshape[i]
    N = grad.numel() // M
    if not grad.is_contiguous() or kept != list(range(len(kept))):
        grad = grad.permute(kept + reduce_dims).contiguous()
    flat = grad.reshape(M, N)
    return _row_sum_2d(flat, M, N, grad.dtype).reshape(target)


def _match_operand(grad, operand):
    """Reduce a broadcast gradient and restore the operand's dtype."""
    if grad is None:
        return None
    if grad.shape != operand.shape:
        if grad.numel() == 0:
            return torch.zeros_like(operand)
        grad = _sum_to_size(grad, *operand.shape)
    if grad.dtype != operand.dtype:
        grad = grad.to(operand.dtype)
    return grad


@triton.jit
def _maximum_dense_kernel(X, Y, Out, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(X + offsets)
    b = tl.load(Y + offsets)
    tl.store(Out + offsets, _maximum_values(a, b))


def _maximum_forward(X, Y):
    # For small contiguous tensors avoid setting up a masked tile on each
    # of the 12 clusters. Use whole tiles and leave tails to the generic path.
    n = X.numel()
    if (
        0 < n <= 16384
        and n % 2048 == 0
        and X.dtype == Y.dtype
        and X.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and X.shape == Y.shape
        and X.is_contiguous()
        and Y.is_contiguous()
    ):
        out = torch.empty_like(X)
        block = 4096 if X.dtype == torch.float32 and n % 4096 == 0 else 2048
        with torch_device_fn.device(X.device):
            _maximum_dense_kernel[(n // block,)](
                X, Y, out, block, num_warps=16, buffer_size_limit=2048
            )
        return out
    return maximum_kernel(X, Y)


class MaximumFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, Y):
        ctx.save_for_backward(X, Y)
        return _maximum_forward(X, Y)

    @staticmethod
    def backward(ctx, grad_output):
        X, Y = ctx.saved_tensors
        return maximum_backward(grad_output, X, Y, ctx.needs_input_grad)


def _check_backend(tensor):
    if tensor.device.type != device:
        raise RuntimeError(
            f"maximum(): expected a tensor on the {device} backend, but got "
            f"{tensor.device}"
        )


def _is_cpu_0d_tensor(tensor):
    return tensor.dim() == 0 and tensor.device.type == "cpu"


def _host_scalar(scalar, result_dtype):
    # Keep integral scalars as Python ints so int64/int32 values reach the
    # kernel without a detour through fp32.
    value = scalar.item()
    if result_dtype is torch.bool:
        return bool(value)
    if not scalar.dtype.is_floating_point:
        return int(value)
    return float(value)


def _maximum_with_cpu_scalar(scalar, tensor):
    _check_backend(tensor)
    # ATen treats a 0-dim operand as a wrapped scalar, so promotion must use
    # the original tensor, not the Python scalar.
    result_dtype = torch.result_type(scalar, tensor)
    # The scalar kernel promotes against a plain Python value, which no longer
    # carries the wrapped scalar's dtype; align the tensor with the already
    # resolved result dtype first.
    if tensor.dtype != result_dtype:
        tensor = tensor.to(result_dtype)
    # Python floats reach Triton as fp32. Materialise an fp64 scalar on the
    # device so its low mantissa bits survive.
    if scalar.dtype == torch.float64:
        return maximum_kernel(tensor, scalar.to(tensor))
    return maximum_kernel_tensor_scalar(tensor, _host_scalar(scalar, result_dtype))


def maximum(X, Y):
    logger.debug("GEMS_KUNLUNXIN MAXIMUM")
    if X.device == Y.device:
        _check_backend(X)
        # The backward kernels are only defined for floating-point operands of
        # the same device; anything else (mixed int/float, wrapped CPU scalars)
        # keeps the forward-only path it had before.
        if (
            torch.is_grad_enabled()
            and (X.requires_grad or Y.requires_grad)
            and X.is_floating_point()
            and Y.is_floating_point()
        ):
            return MaximumFunction.apply(X, Y)
        return _maximum_forward(X, Y)
    if _is_cpu_0d_tensor(X):
        return _maximum_with_cpu_scalar(X, Y)
    if _is_cpu_0d_tensor(Y):
        return _maximum_with_cpu_scalar(Y, X)
    raise RuntimeError(
        "Expected all tensors to be on the same device, but found at least "
        f"two devices, {X.device} and {Y.device}!"
    )


def maximum_backward(grad_output, X, Y, needs_input_grad=(True, True)):
    """Return first-order gradients for the requested maximum operands."""
    needs_X, needs_Y = needs_input_grad
    if not needs_X and not needs_Y:
        return None, None
    grad_X = grad_Y = None
    if _flat_maximum_grad_applicable(grad_output, X, Y):
        grad_X, grad_Y = _flat_maximum_grad(grad_output, X, Y, needs_X, needs_Y)
    elif needs_X and needs_Y:
        grad_X, grad_Y = maximum_backward_kernel(X, Y, grad_output)
    elif needs_X:
        grad_X = maximum_backward_self_kernel(X, Y, grad_output)
    else:
        grad_Y = maximum_backward_other_kernel(X, Y, grad_output)
    return _match_operand(grad_X, X), _match_operand(grad_Y, Y)
