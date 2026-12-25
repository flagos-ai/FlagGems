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
from flag_gems.runtime.backend._ascend.utils import CORE_NUM
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@triton.jit
def _integer_erf(x):
    # On the integer lattice erf(x / sqrt(2)) rounds to +/-1 in FP32
    # for abs(x) >= 6. Use odd symmetry and the five nonzero interior
    # values of (arange(1, 6).float() * sqrt(0.5)).erf() on AArch64 ATen.
    # A one-ulp error before adding 1 is amplified by large int16 gradients.
    a = tl.abs(x)
    r = tl.where(a < 6, 0.9999994039535522, 1.0)
    r = tl.where(a < 5, 0.9999366402626038, r)
    r = tl.where(a < 4, 0.9973000884056091, r)
    r = tl.where(a < 3, 0.9544999003410339, r)
    r = tl.where(a < 2, 0.6826894879341125, r)
    r = tl.where(a == 0, 0.0, r)
    return tl.where(x < 0, -r, r)


@libentry()
@triton.jit(do_not_specialize=["n"])
def _gelu_grad_kernel(G, X, Y, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for tile in range(pid, tl.cdiv(n, BLOCK), tl.num_programs(0)):
        offsets = tile.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n
        x = tl.load(X + offsets, mask, other=0).to(tl.float32)
        g = tl.load(G + offsets, mask, other=0).to(tl.float32)
        if X.dtype.element_ty == tl.int16:
            erf = _integer_erf(x)
        else:
            erf = tl.math.erf(x * 0.7071067811865476)
        cdf = 0.5 * (1.0 + erf)
        x_pdf = (x * 0.3989422804014327) * tl.exp((-0.5 * x) * x)
        tl.store(Y + offsets, g * (cdf + x_pdf), mask)


def infinitely_differentiable_gelu_backward(grad, self_input):
    """Return grad * (Phi(x) + x * phi(x)) for the exact GELU."""
    logger.debug("GEMS_ASCEND INFINITELY_DIFFERENTIABLE_GELU_BACKWARD")
    if grad.device != self_input.device:
        raise RuntimeError("Expected inputs on the same device")
    # ATen multiplies the CDF buffer by grad in place. Only grad can
    # broadcast, and integral inputs create a floating-point CDF.
    shape = self_input.shape
    if grad.shape != shape:
        grad = grad.expand(shape)
    dtype = self_input.dtype
    if not dtype.is_floating_point:
        dtype = torch.get_default_dtype()
    out = torch.empty(shape, device=grad.device, dtype=dtype)
    n = out.numel()
    if n:
        # Use smaller tiles for inputs that fit in one wave.
        block = 512 if n <= CORE_NUM * 512 else 4096
        grid = (min(CORE_NUM, triton.cdiv(n, block)),)
        with torch_device_fn.device(grad.device):
            _gelu_grad_kernel[grid](
                grad.contiguous(),
                self_input.contiguous(),
                out,
                n,
                block,
            )
    return out
