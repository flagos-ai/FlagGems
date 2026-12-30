import logging

import triton
import triton.language as tl
from triton.language import core

from flag_gems.utils import pointwise_dynamic, tl_extra_shim

logger = logging.getLogger(__name__)


@core.extern
def _evas_sigmoid(x, _semantic=None):
    return core.extern_elementwise(
        "evas",
        "",
        [x],
        {
            (core.dtype("fp16"),): ("__evas_sigmoid_f16", core.dtype("fp16")),
            (core.dtype("fp32"),): ("__evas_sigmoid_f32", core.dtype("fp32")),
            (core.dtype("bf16"),): ("__evas_sigmoid_bf16", core.dtype("bf16")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


# Older EVAS compilers do not lower the named sigmoid operation.
_HAS_EVAS_SIGMOID = tl.constexpr(hasattr(tl_extra_shim, "sigmoid"))


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def sigmoid_forward(x):
    if _HAS_EVAS_SIGMOID:
        if x.dtype != tl.float16 and x.dtype != tl.bfloat16 and x.dtype != tl.float32:
            x = x.to(tl.float32)
        return _evas_sigmoid(x)
    else:
        log2e: tl.constexpr = 1.4426950408889634
        return 1 / (1 + tl.exp2(-x.to(tl.float32) * log2e))


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def sigmoid_backward_kernel(dy, y):
    y_f32 = y.to(tl.float32)
    dy_f32 = dy.to(tl.float32)
    return dy_f32 * (1.0 - y_f32) * y_f32


def sigmoid(self):
    logger.debug("GEMS_EVAS SIGMOID")
    output = sigmoid_forward(self)
    return output


def sigmoid_backward(grad_output, output):
    logger.debug("GEMS_EVAS SIGMOID_BACKWARD")
    grad_input = sigmoid_backward_kernel(grad_output, output)
    return grad_input


def sigmoid_(A):
    logger.debug("GEMS_EVAS SIGMOID_")
    out = sigmoid_forward(A, out0=A)
    return out
