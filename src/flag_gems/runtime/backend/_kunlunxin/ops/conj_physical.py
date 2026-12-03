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

logger = logging.getLogger(__name__)

_COMPLEX_TO_REAL = {
    torch.complex32: torch.float16,
    torch.complex64: torch.float32,
    torch.complex128: torch.float64,
}


@triton.jit
def _conj_flat_kernel(
    src,
    dst,
    n,
    BLOCK: tl.constexpr,
    NEGATE_REAL: tl.constexpr,
    NEGATE_IMAG: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    values = tl.load(src + offsets, mask=mask, other=0)
    if NEGATE_REAL and NEGATE_IMAG:
        values = -values
    elif NEGATE_REAL:
        values = tl.where((offsets & 1) == 0, -values, values)
    elif NEGATE_IMAG:
        values = tl.where((offsets & 1) == 1, -values, values)
    tl.store(dst + offsets, values, mask=mask)


def conj_physical(input: torch.Tensor) -> torch.Tensor:
    """Materialize the complex conjugate with the vendor stride-1 kernel."""
    logger.debug("GEMS_KUNLUNXIN CONJ_PHYSICAL")
    if not input.is_complex():
        return input

    output = torch.empty_like(input, memory_format=torch.contiguous_format)
    n = input.numel() * 2
    if n == 0:
        return output

    # Bind the raw real/imag lanes so the kernel can consume the lazy bits.
    # A strided input is packed through the real-valued copy path.
    src = torch.empty(0, dtype=_COMPLEX_TO_REAL[input.dtype], device=input.device)
    src.set_(
        input.untyped_storage(),
        input.storage_offset() * 2,
        (*input.shape, 2),
        (*(stride * 2 for stride in input.stride()), 1),
    )
    src = src.contiguous().view(-1)
    dst = torch.view_as_real(output).view(-1)
    negate_real = input.is_neg()
    negate_imag = input.is_conj() == negate_real
    block = 32768 if n >= 1 << 20 else 8192

    with torch_device_fn.device(input.device):
        _conj_flat_kernel[(triton.cdiv(n, block),)](
            src,
            dst,
            n,
            BLOCK=block,
            NEGATE_REAL=negate_real,
            NEGATE_IMAG=negate_imag,
            num_warps=8,
        )
    return output
