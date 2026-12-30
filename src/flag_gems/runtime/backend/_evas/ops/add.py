import logging

import torch
import triton

from flag_gems.ops.add import add as _generic_add
from flag_gems.ops.add import add_ as _generic_add_
from flag_gems.utils import pointwise_dynamic

from .wide_arithmetic import binary, has_int64_tensor

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def _add_unit_alpha(x, y):
    # A runtime alpha would promote BF16 inputs to FP32 even when it is 1.
    return x + y


def _can_add_directly(a, b, alpha):
    return (
        type(alpha) in (int, float)
        and alpha == 1
        and isinstance(a, torch.Tensor)
        and isinstance(b, torch.Tensor)
        and a.dtype == b.dtype
        and a.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and a.device == b.device
    )


def add(a, b, *, alpha=1):
    logger.debug("GEMS_EVAS ADD")
    if _can_add_directly(a, b, alpha):
        return _add_unit_alpha(a, b)
    if has_int64_tensor(a, b):
        result = binary(a, b, alpha=alpha, subtract=False)
        if result is not NotImplemented:
            return result
    return _generic_add(a, b, alpha=alpha)


def add_(a, b, *, alpha=1):
    logger.debug("GEMS_EVAS ADD_")
    if _can_add_directly(a, b, alpha):
        return _add_unit_alpha(a, b, out0=a)
    if has_int64_tensor(a, b):
        result = binary(a, b, alpha=alpha, subtract=False, out=a)
        if result is not NotImplemented:
            return result
    return _generic_add_(a, b, alpha=alpha)


__all__ = ["add", "add_"]
