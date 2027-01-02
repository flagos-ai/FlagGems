import logging

import torch

from .acos import acos, acos_

logger = logging.getLogger(__name__)


def arccos(A):
    logger.debug("GEMS_KUNLUNXIN ARCCOS")
    if not (A.dtype.is_floating_point or A.dtype.is_complex):
        A = A.to(torch.get_default_dtype())
    return acos(A)


def arccos_(A):
    logger.debug("GEMS_KUNLUNXIN ARCCOS_")
    if not (A.dtype.is_floating_point or A.dtype.is_complex):
        raise RuntimeError(
            "result type Float can't be cast to the desired output type " f"{A.dtype}"
        )
    return acos_(A)
