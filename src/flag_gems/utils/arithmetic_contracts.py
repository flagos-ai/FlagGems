# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Metadata-only contracts shared by add and sub entry points."""

import numbers

import torch


def validate_alpha(a, b, alpha, *, inplace=False, subtract=False):
    # Python integers must first fit ATen's Scalar ABI, regardless of the
    # computation dtype. This also precedes the bool-subtraction check.
    if isinstance(alpha, numbers.Integral) and (alpha < -(2**63) or alpha > 2**64 - 1):
        raise OverflowError("alpha overflow: outside the ATen Scalar integer range")
    if subtract:
        bool_operands = sum(
            (
                value.dtype == torch.bool
                if isinstance(value, torch.Tensor)
                else isinstance(value, bool)
            )
            for value in (a, b)
        )
        if bool_operands == 2:
            raise NotImplementedError(
                "Subtraction, the `-` operator, with two bool tensors is not "
                "supported. Use the `^` or `logical_xor()` operator instead."
            )
        if bool_operands:
            raise NotImplementedError(
                "Subtraction, the `-` operator, with a bool tensor is not supported. "
                "If you are trying to invert a mask, use the `~` or "
                "`logical_not()` operator instead."
            )
    if not isinstance(alpha, numbers.Number):
        raise TypeError("alpha must be a number")
    dtype = torch.result_type(a, b)
    if isinstance(alpha, bool) and dtype != torch.bool:
        raise RuntimeError("Boolean alpha only supported for Boolean results")
    if not (dtype.is_floating_point or dtype.is_complex) and not isinstance(
        alpha, numbers.Integral
    ):
        raise RuntimeError(
            "For integral input tensors, argument alpha must not be a floating "
            "point number."
        )
    if (
        not dtype.is_complex
        and isinstance(alpha, numbers.Complex)
        and not isinstance(alpha, numbers.Real)
    ):
        raise RuntimeError("For non-complex input tensors, alpha must not be complex")
    if dtype != torch.bool and not (dtype.is_floating_point or dtype.is_complex):
        info = torch.iinfo(dtype)
        # ATen permits negative integral scalars to wrap for uint8. Floating
        # alpha was rejected above, so this is an integral conversion check.
        minimum = -info.max if dtype == torch.uint8 else info.min
        # ATen sub_out calls add_stub with -alpha. Scalar negation uses its
        # 64-bit integral payload, including two's-complement wrap at INT64_MIN.
        effective_alpha = ((-int(alpha) + 2**63) % 2**64) - 2**63 if subtract else alpha
        if effective_alpha < minimum or effective_alpha > info.max:
            raise RuntimeError(
                f"value cannot be converted to type {dtype} without overflow"
            )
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
