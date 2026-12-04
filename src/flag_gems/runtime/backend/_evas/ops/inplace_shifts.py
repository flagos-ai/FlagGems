"""EVAS in-place Tensor shift entries using the existing pointwise kernels."""

from flag_gems.ops.__ilshift__ import __ilshift__
from flag_gems.ops.bitwise_right_shift import bitwise_right_shift_kernel


def bitwise_left_shift_(self, other):
    return __ilshift__(self, other)


def bitwise_right_shift_(self, other):
    return bitwise_right_shift_kernel(self, other, out0=self)
