# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging

from ._float_power_out import _finish, _prepare
from .float_power_tensor_scalar import _select_forward
from .float_power_tensor_tensor import _scalar_on_device

logger = logging.getLogger(__name__)


def float_power_tensor_scalar_out(A, exponent, *, out):
    logger.debug("GEMS_ASCEND FLOAT_POWER_TENSOR_SCALAR_OUT")
    target = _prepare(A, exponent, out)
    scalar = _scalar_on_device(exponent, A.device)
    forward = _select_forward(A, exponent, scalar)
    if target is None:
        return _finish(forward(A, scalar), out)
    return _finish(forward(A, scalar, out=target), out)
