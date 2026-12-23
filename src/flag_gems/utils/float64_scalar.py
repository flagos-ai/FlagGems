# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Python numbers in the arithmetic of float64 tensors.

The launcher of a Triton kernel hands a Python float over as float32, whatever the tensors of the
kernel are: next to a float64 tensor ``x * 0.1`` multiplies by the float32 nearest to 0.1 and
``x * 1e100`` by infinity. A Python int is handed over untouched. So a kernel whose tiles are
float64 is given the IEEE 754 bits of each such number and rebuilds it with ``double_from_bits``.
"""

import numbers
import struct

import torch
import triton
import triton.language as tl


@triton.jit
def double_from_bits(bits):
    return bits.to(tl.int64).to(tl.float64, bitcast=True)


def kernel_numbers(dtype, *values):
    """``values`` the way a kernel takes them next to tiles of ``dtype``.

    Next to float64 tiles each real number is given as its bits, next to every other dtype
    unchanged.
    """
    if dtype != torch.float64:
        return values
    return [
        (
            struct.unpack("=q", struct.pack("=d", float(v)))[0]
            if isinstance(v, numbers.Real)
            else v
        )
        for v in values
    ]
