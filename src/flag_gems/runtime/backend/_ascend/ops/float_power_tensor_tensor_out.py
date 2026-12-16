# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging

from ._float_power_out import _finish, _prepare
from .float_power_tensor_tensor import _forward

logger = logging.getLogger(__name__)


def float_power_tensor_tensor_out(A, exponent, *, out):
    logger.debug("GEMS_ASCEND FLOAT_POWER_TENSOR_TENSOR_OUT")
    target = _prepare(A, exponent, out)
    return _finish(_forward(A, exponent, out=target), out)
