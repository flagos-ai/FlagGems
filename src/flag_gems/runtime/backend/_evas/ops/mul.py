import logging

import torch

from flag_gems.ops.mul import mul as _generic_mul
from flag_gems.ops.mul import mul_ as _generic_mul_

from ..utils.inference_views import materialize_detached_inference_view
from .wide_arithmetic import has_int64_tensor, mul_binary

logger = logging.getLogger(__name__)


def mul(A, B, *, out=None):
    logger.debug("GEMS_EVAS MUL")
    if has_int64_tensor(A, B) and not (
        out is None
        and torch.is_grad_enabled()
        and (
            (isinstance(A, torch.Tensor) and A.requires_grad)
            or (isinstance(B, torch.Tensor) and B.requires_grad)
        )
    ):
        result = mul_binary(A, B, out=out)
        if result is not NotImplemented:
            return result
    A = materialize_detached_inference_view(A)
    B = materialize_detached_inference_view(B)
    return _generic_mul(A, B, out=out)


def mul_(A, B):
    logger.debug("GEMS_EVAS MUL_")
    if has_int64_tensor(A, B):
        result = mul_binary(A, B, out=A)
        if result is not NotImplemented:
            return result
    B = materialize_detached_inference_view(B)
    return _generic_mul_(A, B)


__all__ = ["mul", "mul_"]
