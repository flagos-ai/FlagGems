# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Metadata-only contracts shared by add and sub entry points."""

import numbers

import torch


def validate_alpha(a, b, alpha, *, inplace=False, subtract=False):
    if subtract and any(
        (
            value.dtype == torch.bool
            if isinstance(value, torch.Tensor)
            else isinstance(value, bool)
        )
        for value in (a, b)
    ):
        raise RuntimeError("Subtraction with a bool operand is not supported")
    if not isinstance(alpha, numbers.Number):
        raise TypeError("alpha must be a number")
    dtype = torch.result_type(a, b)
    if isinstance(alpha, bool) and dtype != torch.bool:
        raise RuntimeError("Boolean alpha only supported for Boolean results")
    if not (dtype.is_floating_point or dtype.is_complex) and not isinstance(
        alpha, numbers.Integral
    ):
        raise RuntimeError("For integral input tensors, alpha must be an integer")
    if (
        not dtype.is_complex
        and isinstance(alpha, numbers.Complex)
        and not isinstance(alpha, numbers.Real)
    ):
        raise RuntimeError("For non-complex input tensors, alpha must not be complex")
    if inplace and not torch.can_cast(dtype, a.dtype):
        raise RuntimeError(
            f"result type {dtype} cannot be cast to inplace dtype {a.dtype}"
        )


def normalize_binary_devices(a, b, *, inplace=False):
    if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
        return a, b
    if a.device == b.device:
        return a, b
    # Native TensorIterator accepts a CPU scalar alongside an accelerator input,
    # but never silently copies a full tensor between different devices.
    if b.device.type == "cpu" and b.ndim == 0 and a.device.type != "cpu":
        return a, b.to(a.device)
    if (
        not inplace
        and a.device.type == "cpu"
        and a.ndim == 0
        and b.device.type != "cpu"
    ):
        return a.to(b.device), b
    raise RuntimeError("all non-scalar operands must be on the same device")
