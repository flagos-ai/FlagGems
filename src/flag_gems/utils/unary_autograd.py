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
"""Input gradients of unary operators that ATen declares CompositeImplicitAutograd.

ATen computes the gradient of such an operator from the smaller operators of its
decomposition. A FlagGems kernel registered at the device key replaces the
decomposition and records no node, so the input gradient stays None. The entry
points made here record it: the forward is the FlagGems kernel and the backward
is the derivative of the operator. The gradients are first order.
"""

import functools

import torch
from torch.autograd.function import once_differentiable
from torch.autograd.graph import increment_version

# The tensor the derivative reads: the input of the operator or its output.
INPUT = "input"
OUTPUT = "output"


def check_inplace(x):
    """The errors ATen raises for an in-place operator on a tensor of the graph."""
    if x.is_inference() and not torch._C.is_inference_mode_enabled():
        raise RuntimeError(
            "Inplace update to inference tensor outside InferenceMode is not allowed."
        )
    if torch.is_grad_enabled() and x.requires_grad:
        if x._base is not None:
            # mark_dirty would report the view only after the kernel wrote it.
            autograd = torch._C._autograd
            meta = autograd._get_creation_meta(x)
            creation = autograd.CreationMeta
            if meta == creation.MULTI_OUTPUT_NODE:
                raise RuntimeError(
                    "A view from a function that returns multiple views "
                    "cannot be modified inplace."
                )
            if meta in (creation.NO_GRAD_MODE, creation.INFERENCE_MODE):
                mode = "no_grad" if meta == creation.NO_GRAD_MODE else "inference"
                raise RuntimeError(
                    f"A view was created in {mode} mode and is being modified "
                    "inplace with grad mode enabled."
                )
            if meta == creation.IN_CUSTOM_FUNCTION:
                raise RuntimeError(
                    "Modifying a view created inside a custom Function inplace "
                    "would override its custom backward."
                )
        if x.is_leaf:
            raise RuntimeError(
                "a leaf Variable that requires grad is being used in an in-place operation."
            )
        if x._base is not None and x._base.is_leaf and x._base.requires_grad:
            raise RuntimeError(
                "a view of a leaf Variable that requires grad is being used in an in-place operation."
            )
    if x.numel() and any(
        size > 1 and stride == 0 for size, stride in zip(x.shape, x.stride())
    ):
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to tensor "
            "refers to a single memory location. Please clone() the tensor before "
            "performing the operation."
        )


def _operand(args, kwargs):
    """The tensor the kernel works on: its first positional argument, else the one given under a keyword.

    None when the first positional argument is not a tensor, so the kernel reports it.
    """
    if args:
        return args[0] if isinstance(args[0], torch.Tensor) else None
    tensors = [value for value in kwargs.values() if isinstance(value, torch.Tensor)]
    return tensors[0] if len(tensors) == 1 else None


class UnaryFunction(torch.autograd.Function):
    """``kernel(*args, **kwargs)`` on the tensor ``x``; the input gradient is
    ``derivative(grad_output, saved)``."""

    @staticmethod
    def forward(ctx, x, kernel, derivative, saved, args, kwargs):
        ctx.derivative = derivative
        out = kernel(*args, **kwargs)
        if saved == INPUT:
            ctx.save_for_backward(x)
        elif saved == OUTPUT:
            ctx.save_for_backward(out)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None
        saved = ctx.saved_tensors[0] if ctx.saved_tensors else None
        return ctx.derivative(grad_output, saved), None, None, None, None, None


class UnaryInPlaceFunction(torch.autograd.Function):
    """``kernel(*args, **kwargs)`` in place on the tensor ``x``; the input gradient
    is ``derivative(grad_output, x)`` for the new value of ``x``, the result of the
    operator."""

    @staticmethod
    def forward(ctx, x, kernel, derivative, saved, args, kwargs):
        ctx.derivative = derivative
        ctx.mark_dirty(x)
        if saved:
            ctx.save_for_backward(x)
        return kernel(*args, **kwargs)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None
        saved = ctx.saved_tensors[0] if ctx.saved_tensors else None
        return ctx.derivative(grad_output, saved), None, None, None, None, None


def out_of_place(kernel, derivative, saved):
    """The entry point of an out-of-place ``kernel`` that records its node."""
    if saved not in (INPUT, OUTPUT, None):
        raise ValueError(f"unknown tensor to save: {saved}")

    @functools.wraps(kernel)
    def entry(*args, **kwargs):
        x = _operand(args, kwargs)
        if x is not None and torch.is_grad_enabled() and x.requires_grad:
            return UnaryFunction.apply(x, kernel, derivative, saved, args, kwargs)
        return kernel(*args, **kwargs)

    # Only this wrapper builds the autograd node the entries declare with their
    # Autograd fallthrough.
    entry.attaches_autograd = True
    return entry


def in_place(kernel, derivative, saved=INPUT):
    """The entry point of an in-place ``kernel`` that records its node. ``saved`` is
    None for a derivative that reads no tensor: nothing is saved then, so a later
    in-place operator on the tensor is not an error."""

    @functools.wraps(kernel)
    def entry(*args, **kwargs):
        x = _operand(args, kwargs)
        if x is None:
            return kernel(*args, **kwargs)
        check_inplace(x)
        if torch.is_grad_enabled() and x.requires_grad:
            return UnaryInPlaceFunction.apply(
                x, kernel, derivative, saved, args, kwargs
            )
        out = kernel(*args, **kwargs)
        increment_version(x)
        return out

    entry.attaches_autograd = True
    return entry
