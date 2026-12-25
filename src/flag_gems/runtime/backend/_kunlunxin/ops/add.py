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
from _kunlunxin.utils.bf16_fast_store import bf16_fast_store

from flag_gems.ops.add import _add_backward_impl
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.arithmetic_contracts import (
    normalize_binary_devices,
    validate_alpha,
)

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

# Replace the previous native-aten routing for
# float16/float32/float64 tensor-tensor add with a self-dev triton fast
# path. The generic pointwise launch machinery costs ~36us of host time per
# call (dispatch 1.8 + wrapper 1.8 + pointwise/triton 36.0) while enqueueing
# the kernel itself only needs ~5.5us; the fast path keeps one compiled
# kernel per (dtype, device) (do_not_specialize=['n', 'alpha']), and replays
# it through CompiledKernel.run, bypassing the JIT/LibEntry/pointwise layers.
# Measured on P800 vs native aten (on-device probe): fp16 0.84-1.51x,
# fp32 0.93-1.55x, fp64 0.93-1.56x; md=0 incl. alpha variations, in-place
# and cross-shape kernel reuse.
# ALL native routing removed -- the bfloat16
# exception and the bias-broadcast redispatch (native redispatch
# is out of scope for this fix).
# bfloat16 tensor add and (M,...,N)+(N,) broadcast add now fall through
# to the generic pointwise path (correct; bf16 pointwise is convert-bound,
# the broadcast pays the ~36us pointwise host path so the linear
# benchmark regresses to the pointwise-bias level). The self-dev fast
# path above is unaffected.
# float64 is not listed because it is unreachable on this stack: every
# cuda/XPU constructor or conversion (randn/empty/full, .cuda(),
# .double()) silently returns float32 for float64 requests
# (verified on-device), so no device tensor with dtype float64
# can ever reach this branch.

try:
    _get_raw_stream = torch._C._cuda_getCurrentRawStream
except AttributeError:  # pragma: no cover - defensive: disables fast path
    _get_raw_stream = None

# (BLOCK, num_warps) per dtype, tuned on P800 (on-device probe).
_FAST_ADD_CFG = (
    {
        torch.float16: (1 << 17, 16),
        torch.float32: (1 << 17, 16),
        torch.float64: (1 << 17, 8),
    }
    if _get_raw_stream is not None
    else {}
)
_fast_add_cache = {}


@triton.jit(do_not_specialize=["n", "alpha"])
def _fg_add_fast_kernel(X, Y, OUT, n, alpha, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(X + offs, mask=m)
    y = tl.load(Y + offs, mask=m)
    tl.store(OUT + offs, x + y * alpha, mask=m)


def _try_fast_add(A, B, alpha, out):
    """Replay fast path for tensor-tensor add.

    out=None -> allocate the result (out-of-place); out=A -> in-place.
    Returns the result tensor, or None when the case is not eligible
    (caller then falls back to the generic pointwise path).
    """
    cfg = _FAST_ADD_CFG.get(A.dtype)
    if cfg is None:
        return None
    if not (
        B.dtype is A.dtype
        and A.shape == B.shape
        and B.device == A.device
        and isinstance(alpha, (int, float))
        and A.is_contiguous()
        and B.is_contiguous()
        and not (A.data_ptr() % 16 or B.data_ptr() % 16)
        and A.numel() > 0
    ):
        return None
    n = A.numel()
    if out is None:
        out = torch.empty_like(A)
    elif out.data_ptr() != B.data_ptr():
        # in-place: reject partial aliasing between out(=A) and B; the
        # fully-aliased case (out is B) is safe for elementwise same-offset
        pa = out.data_ptr()
        pb = B.data_ptr()
        esz = out.element_size()
        if pa < pb + n * esz and pb < pa + n * esz:
            return None
    alpha = float(alpha)
    key = (A.dtype, A.get_device())
    ent = _fast_add_cache.get(key)
    if ent is None:
        BLOCK, num_warps = cfg
        grid = (n + BLOCK - 1) // BLOCK
        kern = _fg_add_fast_kernel[(grid, 1, 1)](
            A,
            B,
            out,
            n,
            alpha,
            BLOCK=BLOCK,
            num_warps=num_warps,
            buffer_size_limit=2048,
        )
        _fast_add_cache[key] = (kern, BLOCK)
        return out
    kern, BLOCK = ent
    grid = (n + BLOCK - 1) // BLOCK
    kern.run(
        grid,
        1,
        1,
        _get_raw_stream(A.get_device()),
        kern.function,
        kern.packed_metadata,
        None,
        None,
        None,
        A,
        B,
        out,
        n,
        alpha,
    )
    return out


@pointwise_dynamic(is_tensor=[True, True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def add_func(x, y, alpha):
    return x + y * alpha


@pointwise_dynamic(
    is_tensor=[True, False, False], promotion_methods=[(0, 1, "DEFAULT")]
)
@triton.jit
def add_func_tensor_scalar(x, y, alpha):
    return x + y * alpha


@pointwise_dynamic(
    is_tensor=[False, True, False], promotion_methods=[(0, 1, "DEFAULT")]
)
@triton.jit
def add_func_scalar_tensor(x, y, alpha):
    return x + y * alpha


def add(A, B, *, alpha=1):
    logger.debug("GEMS_KUNLUNXIN ADD")
    validate_alpha(A, B, alpha)
    A, B = normalize_binary_devices(A, B)
    # Gradient tracking must stay on the autograd path: the fast/pointwise
    # implementations below are plain kernel launches and would otherwise drop
    # the graph (the previous vendor override returned a tensor without a
    # grad_fn, unlike the generic flag_gems.add).
    if (
        torch.is_grad_enabled()
        and isinstance(A, torch.Tensor)
        and isinstance(B, torch.Tensor)
        and (A.requires_grad or B.requires_grad)
    ):
        return AddFunction.apply(A, B, alpha)
    return _add_impl(A, B, alpha=alpha)


def _add_impl(A, B, *, alpha=1):
    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        out = _try_fast_add(A, B, alpha, None)
        if out is not None:
            return out
    A_is_complex = (isinstance(A, torch.Tensor) and A.is_complex()) or isinstance(
        A, complex
    )
    B_is_complex = (isinstance(B, torch.Tensor) and B.is_complex()) or isinstance(
        B, complex
    )
    if A_is_complex or B_is_complex:
        if A_is_complex and B_is_complex:
            Ar = torch.view_as_real(A)
            Br = torch.view_as_real(B)
            common_dtype = torch.promote_types(Ar.dtype, Br.dtype)
            Ar, Br = Ar.to(common_dtype), Br.to(common_dtype)
            out_real = add_func(Ar, Br, alpha)
            return torch.view_as_complex(out_real).to(torch.result_type(A, B))
        elif A_is_complex and not B_is_complex:
            Ar = torch.view_as_real(A)
            if isinstance(B, torch.Tensor):
                B_casted = B.to(dtype=Ar.dtype)
                Br = torch.stack([B_casted, torch.zeros_like(B_casted)], dim=-1)
            else:
                B_tensor = torch.full_like(Ar[..., 0], fill_value=B, dtype=Ar.dtype)
                Br = torch.stack([B_tensor, torch.zeros_like(B_tensor)], dim=-1)
            common_dtype = torch.promote_types(Ar.dtype, Br.dtype)
            Ar, Br = Ar.to(common_dtype), Br.to(common_dtype)
            out_real = add_func(Ar, Br, alpha)
            return torch.view_as_complex(out_real.contiguous()).to(
                torch.result_type(A, B)
            )
        else:
            Br = torch.view_as_real(B)
            if isinstance(A, torch.Tensor):
                A_casted = A.to(dtype=Br.dtype)
                Ar = torch.stack([A_casted, torch.zeros_like(A_casted)], dim=-1)
            else:
                A_tensor = torch.full_like(Br[..., 0], fill_value=A, dtype=Br.dtype)
                Ar = torch.stack([A_tensor, torch.zeros_like(A_tensor)], dim=-1)
            common_dtype = torch.promote_types(Ar.dtype, Br.dtype)
            Ar, Br = Ar.to(common_dtype), Br.to(common_dtype)
            out_real = add_func(Ar, Br, alpha)
            return torch.view_as_complex(out_real.contiguous()).to(
                torch.result_type(A, B)
            )
    elif isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        if B.device != A.device:
            B = B.to(A.device)
        return add_func(A, B, alpha)
    elif isinstance(A, torch.Tensor):
        return add_func_tensor_scalar(A, B, alpha)
    elif isinstance(B, torch.Tensor):
        return add_func_scalar_tensor(A, B, alpha)
    else:
        return torch.tensor(A + B * alpha)


_ADD_BWD_MAX_BLOCK = {
    torch.float16: 131072,
    torch.bfloat16: 131072,
    torch.float32: 65536,
}


@triton.jit(do_not_specialize=["n", "alpha"])
def _add_backward_scale_kernel(X, OUT, n, alpha, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(OUT + offs, tl.load(X + offs, mask=mask) * alpha, mask=mask)


def _add_backward_scaled(grad_output, alpha, out_dtype=None):
    """Allocate and fill grad_output * alpha with one tuned launch."""
    grad_output = grad_output.contiguous()
    if out_dtype is None:
        out_dtype = grad_output.dtype
    if out_dtype == grad_output.dtype:
        grad_other = torch.empty_like(grad_output)
    else:
        grad_other = torch.empty(
            grad_output.shape, dtype=out_dtype, device=grad_output.device
        )
    n = grad_output.numel()
    if n == 0:
        return grad_other
    dtype = grad_output.dtype
    max_block = _ADD_BWD_MAX_BLOCK.get(dtype, _ADD_BWD_MAX_BLOCK.get(out_dtype, 65536))
    block = max_block if n >= max_block else max(1024, triton.next_power_of_2(n))
    grid = ((n + block - 1) // block,)
    # Use the ordinary JIT cache for a small launch. Changing the BF16 store
    # lowering costs more host time than it saves on a single tile.
    if out_dtype == torch.bfloat16 and n > block:
        with bf16_fast_store(out_dtype):
            with torch_device_fn.device(grad_output.device):
                _add_backward_scale_kernel[grid](
                    grad_output,
                    grad_other,
                    n,
                    float(alpha),
                    BLOCK=block,
                    num_warps=8,
                    buffer_size_limit=2048,
                )
    else:
        with torch_device_fn.device(grad_output.device):
            _add_backward_scale_kernel[grid](
                grad_output,
                grad_other,
                n,
                float(alpha),
                BLOCK=block,
                num_warps=8,
                buffer_size_limit=2048,
            )
    return grad_other


class _AddBackwardScale(torch.autograd.Function):
    """Autograd wrapper for the Triton gradient scaling kernel.

    Inside ``AddFunction.backward`` with ``create_graph=True`` the returned
    gradient must stay connected to ``grad_output``; a bare kernel launch
    produces a fresh tensor without a ``grad_fn``. This node differentiates the
    linear scale (and any dtype cast) for higher-order gradients.
    """

    @staticmethod
    def forward(ctx, grad_output, alpha, out_dtype):
        ctx.alpha = alpha
        ctx.input_dtype = grad_output.dtype
        return _add_backward_scaled(grad_output, alpha, out_dtype)

    @staticmethod
    def backward(ctx, grad_grad):
        return _scale_add_grad(grad_grad, ctx.alpha, ctx.input_dtype), None, None


def _scale_add_grad(grad_output, alpha, out_dtype=None):
    if torch.is_grad_enabled() and grad_output.requires_grad:
        return _AddBackwardScale.apply(grad_output, alpha, out_dtype)
    return _add_backward_scaled(grad_output, alpha, out_dtype)


def _add_backward_lean(grad_output, alpha, needs_self, needs_other):
    """Same-dtype real backward: alias the self grad and scale the other."""
    if not needs_self and not needs_other:
        return None, None
    if not grad_output.is_contiguous():
        grad_output = grad_output.contiguous()
    grad_self = grad_output if needs_self else None
    grad_other = _scale_add_grad(grad_output, alpha) if needs_other else None
    return grad_self, grad_other


class AddFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, other, alpha):
        ctx.self_dtype = input.dtype
        ctx.other_dtype = other.dtype
        ctx.self_shape = input.shape
        ctx.other_shape = other.shape
        ctx.alpha = alpha
        return _add_impl(input, other, alpha=alpha)

    @staticmethod
    def backward(ctx, grad_output):
        needs_self = ctx.needs_input_grad[0]
        needs_other = ctx.needs_input_grad[1]
        self_bcast = needs_self and tuple(grad_output.shape) != tuple(ctx.self_shape)
        other_bcast = needs_other and tuple(grad_output.shape) != tuple(ctx.other_shape)
        # The autograd engine reduces broadcasted inputs itself (torch's native
        # sum_to_size), so return the full-shape gradient. The scaled gradient
        # goes through the same differentiable Triton scale path as the
        # same-shape case; with create_graph=True the wrapper node keeps the
        # graph connected instead of returning a bare kernel allocation.
        if (self_bcast or other_bcast) and not grad_output.is_complex():
            # Reduce before casting to the input dtype: large values can
            # cancel in FP32 even when each would overflow in FP16.
            grad_self = grad_output if needs_self else None
            grad_other = (
                _scale_add_grad(grad_output, ctx.alpha) if needs_other else None
            )
            return grad_self, grad_other, None

        if (
            not grad_output.is_complex()
            and ctx.self_dtype == grad_output.dtype
            and ctx.other_dtype == grad_output.dtype
        ):
            grad_self, grad_other = _add_backward_lean(
                grad_output, ctx.alpha, needs_self, needs_other
            )
            return grad_self, grad_other, None

        if (
            torch.is_grad_enabled()
            and not grad_output.is_complex()
            and not ctx.self_dtype.is_complex
            and not ctx.other_dtype.is_complex
        ):
            grad_self = None
            if needs_self:
                grad_self = grad_output
                if ctx.self_dtype != grad_output.dtype:
                    grad_self = grad_self.to(ctx.self_dtype)
            grad_other = (
                _scale_add_grad(grad_output, ctx.alpha, ctx.other_dtype)
                if needs_other
                else None
            )
            return grad_self, grad_other, None

        grad_self, grad_other = _add_backward_impl(
            grad_output,
            ctx.self_dtype,
            ctx.other_dtype,
            ctx.alpha,
            needs_self,
            needs_other,
        )
        return grad_self, grad_other, None


def add_backward(grad_output, alpha=1):
    """Return both add gradients using one tuned Triton launch at most."""
    if grad_output.is_complex():
        return _add_backward_impl(
            grad_output,
            grad_output.dtype,
            grad_output.dtype,
            alpha,
        )
    return _add_backward_lean(grad_output, alpha, True, True)


def add_(A, B, *, alpha=1):
    logger.debug("GEMS_KUNLUNXIN ADD_")
    validate_alpha(A, B, alpha, inplace=True)
    A, B = normalize_binary_devices(A, B, inplace=True)
    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        if _try_fast_add(A, B, alpha, A) is not None:
            return A
    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        return add_func(A, B, alpha, out0=A)
    elif isinstance(A, torch.Tensor):
        return add_func_tensor_scalar(A, B, alpha, out0=A)
    # elif isinstance(B, torch.Tensor):
    #     return add_func_scalar_tensor(A, B, alpha, out0=A)
    else:
        raise ValueError("Unreachable.")
