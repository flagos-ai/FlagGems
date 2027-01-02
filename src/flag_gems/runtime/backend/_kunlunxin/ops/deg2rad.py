import logging
import math

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from ..utils.pointwise_dynamic import pointwise_dynamic
from .deg2rad_backward import deg2rad_backward as _deg2rad_backward

logger = logging.getLogger(__name__)

_SCALE = tl.constexpr(math.pi / 180.0)

# deg2rad = x * (pi/180), a pure scaled-copy unary map. Neither deg2rad,
# deg2rad_ nor deg2rad.out was overridden by kunlunxin, so all three fell to
# the generic ops/deg2rad.py hand-written kernel (hard-coded BLOCK_SIZE=1024,
# grid=cdiv(n,1024), no CodeGenConfig) → launch-bound narrow-DMA slow path.
# Baseline (IR ir-deg2rad*-dev*): large shapes ~0.03-0.09 ([1024,65536] gems
# ~4.4ms, [64,64] first-block 243ms do_bench warmup).
# Fix: rewrite as pointwise_dynamic mirroring sibling exp.py (unary INT_TO_FLOAT
# + tuned config_). vec-OPEN (isCloseVectorization=False) like the scaled-copy
# family (alias_copy/cos) → contiguous block-DMA tiles.
config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=False,
    kunlunAutoGrid=True,
    unroll_num=8,
)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")], config=config_)
@triton.jit
def deg2rad_func(x):
    return x.to(tl.float32) * _SCALE


def _deg2rad_forward(A):
    if A.is_floating_point():
        return deg2rad_func(A, out0=torch.empty_like(A))
    return deg2rad_func(A)


class Deg2RadFunction(torch.autograd.Function):
    """Autograd bridge for the kunlunxin ``deg2rad`` override.

    The vendor kernels are launched outside ATen's dispatcher, so they carry no
    autograd node; without this bridge a differentiable input loses its
    ``grad_fn`` and ``torch.autograd.grad`` fails. The forward keeps the tuned
    kunlunxin kernel and the backward uses the shared ``deg2rad_backward``
    kernel (``grad_output * pi/180`` in float32 opmath, cast back to input
    dtype), matching ATen's ``Deg2RadBackward0``.
    """

    @staticmethod
    def forward(ctx, x):
        return _deg2rad_forward(x)

    @staticmethod
    def backward(ctx, grad_output):
        # Use the tuned kunlunxin kernel directly instead of the generic
        # flag_gems.ops.deg2rad_backward function, which is ~30x slower on
        # large tensors for this launch geometry.
        return _deg2rad_backward(grad_output)


def deg2rad(A):
    logger.debug("GEMS_KUNLUNXIN DEG2RAD")
    if A.requires_grad and torch.is_grad_enabled() and not A.is_complex():
        return Deg2RadFunction.apply(A)
    return _deg2rad_forward(A)


def deg2rad_(A):
    logger.debug("GEMS_KUNLUNXIN DEG2RAD_")
    return deg2rad_func(A, out0=A)


# deg2rad.out(Tensor self, *, Tensor(a!) out) -> Tensor(a!)
def deg2rad_out(A, out):
    logger.debug("GEMS_KUNLUNXIN DEG2RAD_OUT")
    return deg2rad_func(A, out0=out)
