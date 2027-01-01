# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import logging

import torch

from flag_gems.utils.scalar_promotion import promoted_dtypes

from .fmod_scalar_ import _launch_fmod

logger = logging.getLogger(__name__)


def _forward(x, divisor):
    _, dtype = promoted_dtypes(x, divisor)
    if dtype == torch.bool:
        raise NotImplementedError("fmod is not implemented for Bool")
    if x.dtype != dtype:
        from flag_gems.ops.to import to_copy

        if dtype == torch.float64:
            # Ascend cannot lower a vector int-to-double cast. Construct
            # binary64 directly from signed integers, widening byte/bool first.
            from flag_gems.runtime.backend._ascend.fmod_fp64 import (
                SIGNED_FP64_SOURCE_DTYPES,
                scalar_forward,
            )

            if x.dtype not in SIGNED_FP64_SOURCE_DTYPES:
                x = to_copy(x, dtype=torch.int32)
            return scalar_forward(x, divisor, torch.empty_like(x, dtype=dtype))
        x = to_copy(x, dtype=dtype)
    # Expanded inputs may alias a single element. Give the result independent
    # contiguous storage and use the tiled DMA path even for strided reads.
    x = x.contiguous()
    out = torch.empty_like(x)
    if x.numel() == 0:
        return out
    if dtype.is_floating_point and dtype != torch.float64:
        # Round the wrapped scalar *before* division. In particular -0.999
        # becomes -1 in bfloat16, changing the quotient at exact multiples.
        divisor = torch.tensor(divisor, dtype=dtype, device="cpu").item()
    _launch_fmod(x, divisor, out)
    return out


class _FmodScalar(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, divisor):
        return _forward(x, divisor)

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def fmod_scalar(A, B):
    """Return the truncating remainder with the sign of the dividend."""
    logger.debug("GEMS_ASCEND FMOD_SCALAR")
    if torch.is_grad_enabled() and A.requires_grad:
        return _FmodScalar.apply(A, B)
    return _forward(A, B)
