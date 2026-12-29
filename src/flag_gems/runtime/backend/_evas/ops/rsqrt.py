import logging

import triton
from triton.language import core

from flag_gems.utils import pointwise_dynamic, tl_extra_shim

logger = logging.getLogger(__name__)


@core.extern
def _evas_rsqrt(x, _semantic=None):
    return core.extern_elementwise(
        "evas",
        "",
        [x],
        {
            (core.dtype("fp16"),): ("__evas_rsqrt_f16", core.dtype("fp16")),
            (core.dtype("fp32"),): ("__evas_rsqrt_f32", core.dtype("fp32")),
            (core.dtype("bf16"),): ("__evas_rsqrt_bf16", core.dtype("bf16")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


tl_extra_shim.rsqrt = _evas_rsqrt


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def rsqrt_func(x):
    return tl_extra_shim.rsqrt(x)


def rsqrt(A):
    logger.debug("GEMS_EVAS RSQRT")
    return rsqrt_func(A)


def rsqrt_(A):
    logger.debug("GEMS_EVAS RSQRT_")
    return rsqrt_func(A, out0=A)
