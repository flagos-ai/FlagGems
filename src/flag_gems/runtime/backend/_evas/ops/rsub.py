import logging

from flag_gems.ops.rsub import rsub_scalar as _generic_rsub_scalar
from flag_gems.ops.rsub import rsub_tensor as _generic_rsub_tensor

from .complex_sub import complex_sub
from .wide_arithmetic import binary, has_int64_tensor

logger = logging.getLogger(__name__)


def rsub_tensor(A, B, *, alpha=1):
    logger.debug("GEMS_EVAS RSUB_TENSOR")
    result = complex_sub(B, A, alpha=alpha)
    if result is not NotImplemented:
        return result
    if has_int64_tensor(A, B):
        result = binary(B, A, alpha=alpha, subtract=True)
        if result is not NotImplemented:
            return result
    return _generic_rsub_tensor(A, B, alpha=alpha)


def rsub_scalar(A, B, alpha=1):
    logger.debug("GEMS_EVAS RSUB_SCALAR")
    result = complex_sub(B, A, alpha=alpha)
    if result is not NotImplemented:
        return result
    if has_int64_tensor(A, B):
        result = binary(B, A, alpha=alpha, subtract=True)
        if result is not NotImplemented:
            return result
    return _generic_rsub_scalar(A, B, alpha=alpha)


__all__ = ["rsub_scalar", "rsub_tensor"]
