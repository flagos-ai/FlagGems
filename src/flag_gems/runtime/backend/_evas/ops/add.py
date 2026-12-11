import logging

from flag_gems.ops.add import add as _generic_add
from flag_gems.ops.add import add_ as _generic_add_

from .wide_arithmetic import binary, has_int64_tensor

logger = logging.getLogger(__name__)


def add(a, b, *, alpha=1):
    logger.debug("GEMS_EVAS ADD")
    if has_int64_tensor(a, b):
        result = binary(a, b, alpha=alpha, subtract=False)
        if result is not NotImplemented:
            return result
    return _generic_add(a, b, alpha=alpha)


def add_(a, b, *, alpha=1):
    logger.debug("GEMS_EVAS ADD_")
    if has_int64_tensor(a, b):
        result = binary(a, b, alpha=alpha, subtract=False, out=a)
        if result is not NotImplemented:
            return result
    return _generic_add_(a, b, alpha=alpha)


__all__ = ["add", "add_"]
