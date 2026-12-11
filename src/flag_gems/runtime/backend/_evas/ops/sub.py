import logging

from flag_gems.ops.sub import sub as _generic_sub
from flag_gems.ops.sub import sub_ as _generic_sub_

from .complex_sub import complex_sub
from .wide_arithmetic import binary, has_int64_tensor

logger = logging.getLogger(__name__)


def sub(a, b, *, alpha=1):
    logger.debug("GEMS_EVAS SUB")
    result = complex_sub(a, b, alpha=alpha)
    if result is not NotImplemented:
        return result
    if has_int64_tensor(a, b):
        result = binary(a, b, alpha=alpha, subtract=True)
        if result is not NotImplemented:
            return result
    return _generic_sub(a, b, alpha=alpha)


def sub_(a, b, *, alpha=1):
    logger.debug("GEMS_EVAS SUB_")
    if has_int64_tensor(a, b):
        result = binary(a, b, alpha=alpha, subtract=True, out=a)
        if result is not NotImplemented:
            return result
    return _generic_sub_(a, b, alpha=alpha)


def subtract(a, b, *, alpha=1):
    logger.debug("GEMS_EVAS SUBTRACT")
    return sub(a, b, alpha=alpha)


def subtract_(a, b, *, alpha=1):
    logger.debug("GEMS_EVAS SUBTRACT_")
    return sub_(a, b, alpha=alpha)


__all__ = ["sub", "sub_", "subtract", "subtract_"]
