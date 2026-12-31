import logging
import warnings

import torch
import triton
import triton.language as tl

from flag_gems.ops.cdist import cdist_forward as _generic_cdist_forward
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# One program per row of the output. The program keeps the feature block of the
# first point set in a vector, broadcasts it against the whole second point set
# and folds the squared differences with a single trailing-axis reduce. The
# result is written with a 1-D store: 2-D stores do not cover every target
# address on this backend.
_MIN_BLOCK = 16
_MAX_BLOCK = 1024


@libentry()
@triton.jit
def _cdist_l2_row_kernel(
    x1_ptr,
    x2_ptr,
    out_ptr,
    R,
    M,
    s1p,
    s1m,
    s2r,
    s2m,
    sop,
    BLOCK_R: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    rs = tl.arange(0, BLOCK_R)
    ms = tl.arange(0, BLOCK_M)
    mr = rs < R
    mm = ms < M
    a = tl.load(x1_ptr + pid * s1p + ms * s1m, mask=mm, other=0.0).to(tl.float32)
    b = tl.load(
        x2_ptr + rs[:, None] * s2r + ms[None, :] * s2m,
        mask=mr[:, None] & mm[None, :],
        other=0.0,
    ).to(tl.float32)
    d = a[None, :] - b
    acc = tl.sum(d * d, axis=1)
    tl.store(out_ptr + pid * sop + rs, tl.sqrt(acc), mask=mr)


def cdist_forward(
    x1: torch.Tensor, x2: torch.Tensor, p: float = 2.0, compute_mode=None
):
    logger.debug("GEMS_KUNLUNXIN CDIST_FORWARD")
    if (
        p == 2.0
        and x1.ndim == 2
        and x2.ndim == 2
        and x1.dtype == torch.float32
        and x2.dtype == torch.float32
        and x1.shape[1] == x2.shape[1]
        and x1.device == x2.device
        and 0 < x1.shape[1] <= _MAX_BLOCK
        and 0 < x2.shape[0] <= _MAX_BLOCK
    ):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        P, M = x1.shape
        R = x2.shape[0]
        out = torch.empty((P, R), dtype=x1.dtype, device=x1.device)
        if P == 0 or R == 0:
            return out
        block_r = max(_MIN_BLOCK, triton.next_power_of_2(R))
        block_m = max(_MIN_BLOCK, triton.next_power_of_2(M))
        with torch_device_fn.device(x1.device):
            _cdist_l2_row_kernel[(P,)](
                x1,
                x2,
                out,
                R,
                M,
                x1.stride(0),
                x1.stride(1),
                x2.stride(0),
                x2.stride(1),
                out.stride(0),
                BLOCK_R=block_r,
                BLOCK_M=block_m,
            )
        return out
    return _generic_cdist_forward(x1, x2, p, compute_mode)


def cdist(x1: torch.Tensor, x2: torch.Tensor, p: float = 2.0, compute_mode=None):
    logger.debug("GEMS_KUNLUNXIN CDIST")
    return cdist_forward(x1, x2, p, compute_mode)


def _cdist_forward(
    x1: torch.Tensor, x2: torch.Tensor, p: float = 2.0, compute_mode=None
):
    warnings.warn(
        "_cdist_forward is deprecated "
        "and will be removed in a future release; "
        "use cdist_forward instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return cdist_forward(x1, x2, p, compute_mode)
