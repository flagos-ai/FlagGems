import logging

import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from ..utils.pointwise_dynamic import pointwise_dynamic

# KLX vendor override shadows the generic atanh autograd rule; use the
# specialized forward+backward implementation for the atanh_backward operator.
from ._atanh_backward import run as _atanh_autograd_run

logger = logging.getLogger(__name__)

config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=True,
    kunlunAutoGrid=True,
    unroll_num=8,
)


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")], config=config_)
@triton.jit
def atanh_func(x):
    x32 = x.to(tl.float32)
    return (0.5 * tl.log((1.0 + x32) / (1.0 - x32))).to(x.dtype)


def atanh(A):
    logger.debug("GEMS_KUNLUNXIN ATANH")
    return _atanh_autograd_run(A)


def atanh_(A):
    logger.debug("GEMS_KUNLUNXIN ATANH_")
    atanh_func(A, out0=A)
    return A
