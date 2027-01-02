"""EVAS in-place Tensor shift entries using the existing pointwise kernels."""

import logging

from flag_gems.ops.__ilshift__ import __ilshift__
from flag_gems.ops.bitwise_right_shift import bitwise_right_shift_kernel

logger = logging.getLogger(__name__)


def bitwise_left_shift_(self, other):
    logger.debug("GEMS_EVAS BITWISE_LEFT_SHIFT_")
    return __ilshift__(self, other)


def bitwise_right_shift_(self, other):
    logger.debug("GEMS_EVAS BITWISE_RIGHT_SHIFT_")
    return bitwise_right_shift_kernel(self, other, out0=self)
