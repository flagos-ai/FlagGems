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

from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.complex_views import real_view
from flag_gems.utils.shape_utils import volume

device_ = device
logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def ones_kernel(
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    tl.store(output_ptr + offsets, 1.0, mask=mask)


@triton.jit
def ones_complex_kernel(output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # ``n_elements`` counts real values, so the even ones are the real part of a complex 1.
    pid = ext.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    values = tl.where((offsets & 1) == 0, 1.0, 0.0).to(output_ptr.dtype.element_ty)
    tl.store(output_ptr + offsets, values, mask=mask)


def ones(size, *, dtype=None, layout=None, device=None, pin_memory=None):
    logger.debug("GEMS ONES")
    if dtype is None:
        dtype = torch.get_default_dtype()
    if device is None:
        device = torch.device(device_.name)

    out = torch.empty(size, device=device, dtype=dtype)
    target, count = (
        (real_view(out), 2 * volume(size)) if dtype.is_complex else (out, volume(size))
    )
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(count, BLOCK_SIZE),)
    with torch_device_fn.device(device):
        if dtype.is_complex:
            ones_complex_kernel[grid](target, count, BLOCK_SIZE)
        else:
            ones_kernel[grid](target, count, BLOCK_SIZE)
    return out
