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
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _snake_kernel(x, alpha, out, n, width, channels, eps, BLOCK: tl.constexpr):
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = offset < n
    channel = (offset // width) % channels
    a = tl.load(alpha + channel, mask=valid, other=1.0)
    value = tl.load(x + offset, mask=valid, other=0.0).to(tl.float32)
    wave = tl.sin(value * a)
    result = value + (1.0 / (a + eps)) * (wave * wave)
    tl.store(out + offset, result, mask=valid)


def snake(x: torch.Tensor, alpha: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    """Apply x + sin(alpha * x)**2 / (alpha + eps) to a [B, C, T] audio tensor.

    Inference only. Inputs are FP16 activations and C linear FP32 frequencies.
    Computation and output are FP32. No logarithmic transform is applied.
    """
    logger.debug("GEMS SNAKE")
    if x.ndim != 3 or alpha.shape != (x.shape[1],):
        raise ValueError("snake expects x [B, C, T] and alpha [C]")
    if x.device != alpha.device or x.device.type == "cpu":
        raise ValueError("snake expects both inputs on the same accelerator")
    if x.dtype != torch.float16 or alpha.dtype != torch.float32:
        raise NotImplementedError("snake requires FP16 x and FP32 alpha")
    if torch.is_grad_enabled() and (x.requires_grad or alpha.requires_grad):
        raise NotImplementedError("snake is an inference-only operation")
    # A contiguous view can still have a lazy sign bit that raw loads ignore.
    if x.is_neg() or alpha.is_neg():
        from flag_gems.ops.resolve_neg import resolve_neg

        x, alpha = resolve_neg(x), resolve_neg(alpha)
    x = x.contiguous()
    alpha = alpha.contiguous()
    out = torch.empty_like(x, dtype=torch.float32)
    n = x.numel()
    if n:
        block = 512
        with torch_device_fn.device(x.device):
            _snake_kernel[(triton.cdiv(n, block),)](
                x, alpha, out, n, x.shape[2], x.shape[1], float(eps), BLOCK=block
            )
    return out
