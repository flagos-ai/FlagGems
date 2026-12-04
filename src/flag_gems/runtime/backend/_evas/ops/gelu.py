import logging

import triton
import triton.language as tl
from triton.language import core

from flag_gems.utils import pointwise_dynamic, tl_extra_shim

logger = logging.getLogger(__name__)


@core.extern
def _evas_gelu_none(x, _semantic=None):
    return core.extern_elementwise(
        "evas",
        "",
        [x],
        {
            (core.dtype("fp16"),): ("__evas_gelu_none_f16", core.dtype("fp16")),
            (core.dtype("fp32"),): ("__evas_gelu_none_f32", core.dtype("fp32")),
            (core.dtype("bf16"),): ("__evas_gelu_none_bf16", core.dtype("bf16")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


tl_extra_shim.gelu_none = _evas_gelu_none


@core.extern
def _evas_gelu_tanh(x, _semantic=None):
    return core.extern_elementwise(
        "evas",
        "",
        [x],
        {
            (core.dtype("fp16"),): ("__evas_gelu_tanh_f16", core.dtype("fp16")),
            (core.dtype("fp32"),): ("__evas_gelu_tanh_f32", core.dtype("fp32")),
            (core.dtype("bf16"),): ("__evas_gelu_tanh_bf16", core.dtype("bf16")),
        },
        is_pure=True,
        _semantic=_semantic,
    )


tl_extra_shim.gelu_tanh = _evas_gelu_tanh


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def gelu_none(x):
    return tl_extra_shim.gelu_none(x.to(tl.float32))


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def gelu_tanh(x):
    x = x.to(tl.float32)
    # The SDK's static GELU clamps the exponential at 11.086, leaving a
    # relative error around 1.5e-5 even where the result should approach x.
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    return tl.div_rn(x, 1.0 + tl.exp(-2.0 * inner))


def gelu(self, *, approximate="none"):
    logger.debug("GEMS EVAS GELU FORWARD")
    if approximate == "tanh":
        return gelu_tanh(self)
    return gelu_none(self)


def gelu_(A, *, approximate="none"):
    logger.debug("GEMS EVAS GELU_ FORWARD")
    if approximate == "tanh":
        return gelu_tanh(A, out0=A)
    return gelu_none(A, out0=A)
