import logging

import torch

from flag_gems.ops.remainder import rem_tt
from flag_gems.ops.remainder import remainder as _generic_remainder
from flag_gems.ops.remainder import remainder_ as _generic_remainder_

from .wide_arithmetic import has_int64_tensor
from .wide_division import floating_divide, integer_remainder

logger = logging.getLogger(__name__)


def _remainder_impl(a, b, *, out=None):
    if has_int64_tensor(a, b):
        result = integer_remainder(a, b, out=out)
        if result is not NotImplemented:
            return result
        result = floating_divide(a, b, rem_tt, mode="floor", out=out)
        if result is not NotImplemented:
            return result
    if out is not None:
        return _generic_remainder_(a, b)
    return _generic_remainder(a, b)


def remainder(A, B):
    logger.debug("GEMS_EVAS REMAINDER")
    return _remainder_impl(A, B)


def remainder_(A, B):
    logger.debug("GEMS_EVAS REMAINDER_")
    if isinstance(A, torch.Tensor):
        return _remainder_impl(A, B, out=A)
    return _generic_remainder_(A, B)


__all__ = ["remainder", "remainder_"]
