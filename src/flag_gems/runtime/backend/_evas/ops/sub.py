from flag_gems.ops.sub import sub as _generic_sub
from flag_gems.ops.sub import sub_ as _generic_sub_

from .complex_sub import complex_sub
from .wide_arithmetic import binary, has_int64_tensor


def sub(a, b, *, alpha=1):
    result = complex_sub(a, b, alpha=alpha)
    if result is not NotImplemented:
        return result
    if has_int64_tensor(a, b):
        result = binary(a, b, alpha=alpha, subtract=True)
        if result is not NotImplemented:
            return result
    return _generic_sub(a, b, alpha=alpha)


def sub_(a, b, *, alpha=1):
    if has_int64_tensor(a, b):
        result = binary(a, b, alpha=alpha, subtract=True, out=a)
        if result is not NotImplemented:
            return result
    return _generic_sub_(a, b, alpha=alpha)


__all__ = ["sub", "sub_"]
