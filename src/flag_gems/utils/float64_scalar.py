# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Python numbers in the arithmetic of float64 tensors.

The launcher of a Triton kernel hands a Python float over as float32, whatever the tensors of the
kernel are: next to a float64 tensor ``x * 0.1`` multiplies by the float32 nearest to 0.1 and
``x * 1e100`` by infinity. A Python int is handed over untouched. So a kernel whose tiles are
float64 is given the IEEE 754 bits of each such number and rebuilds it with ``double_from_bits``.

A device without a usable float64 (``fp64_enabled`` is False in its descriptor) is left out: its
kernels are handed the numbers as before, in float32.
"""

import numbers
import struct

import torch
import triton
import triton.language as tl

from flag_gems.runtime import device as runtime_device

SUPPORTS_FP64 = runtime_device.support_fp64
# The same flag for the kernels, which read it when they are compiled.
HAS_FP64 = tl.constexpr(SUPPORTS_FP64)


@triton.jit
def double_from_bits(bits):
    """The float64 that ``bits`` holds; the number itself where the device has no float64."""
    if HAS_FP64:
        return bits.to(tl.int64).to(tl.float64, bitcast=True)
    else:
        return bits


def kernel_numbers(dtype, *values):
    """``values`` the way a kernel takes them next to tiles of ``dtype``.

    Next to float64 tiles each real number is given as its bits, next to every other dtype
    unchanged. A device without a usable float64 always gets them unchanged.
    """
    if dtype != torch.float64 or not SUPPORTS_FP64:
        return values
    return [
        (
            struct.unpack("=q", struct.pack("=d", float(v)))[0]
            if isinstance(v, numbers.Real)
            else v
        )
        for v in values
    ]
