import logging

import triton
from triton.language import core

from flag_gems.utils import pointwise_dynamic, tl_extra_shim

logger = logging.getLogger(__name__)


@core.extern
def _evas_relu(x, _semantic=None):
    return core.extern_elementwise(
        "evas",
        "",
        [x],
        {
            (core.dtype("int8"),): ("__evas_relu_i8", core.dtype("int8")),
            (core.dtype("int32"),): ("__evas_relu_i32", core.dtype("int32")),
            (core.dtype("fp16"),): ("__evas_relu_f16", core.dtype("fp16")),
            (core.dtype("fp32"),): ("__evas_relu_f32", core.dtype("fp32")),
            (core.dtype("bf16"),): ("__evas_relu_bf16", core.dtype("bf16")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


tl_extra_shim.relu = _evas_relu


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def relu_forward(x):
    return tl_extra_shim.relu(x)


def relu(self):
    logger.debug("GEMS EVAS RELU FORWARD")
    return relu_forward(self)


def relu_(A):
    logger.debug("GEMS EVAS RELU_ FORWARD")
    return relu_forward(A, out0=A)
