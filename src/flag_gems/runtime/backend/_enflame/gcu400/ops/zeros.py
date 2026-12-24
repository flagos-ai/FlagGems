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

from flag_gems.runtime import device

from .index_put_impl_backward_ import _cdiv, _launch_cached

device_ = device
logger = logging.getLogger(__name__)

BLOCK_SIZE = 16384
SMALL_BLOCK_SIZE = 4096
SMALL_SIZE_THRESHOLD = 262144
NUM_WARPS = 1
GRID_SIZE = 24
_ZEROS_LAUNCH_OPTS = {"num_warps": NUM_WARPS}


@triton.jit(do_not_specialize=["n_elements"])
def zeros_kernel(
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)  # We use a 1D launch grid so axis is 0.
    num_jobs = tl.num_programs(axis=0)
    block_start = pid * BLOCK_SIZE
    step = num_jobs * BLOCK_SIZE
    for block_start_offset in range(block_start, n_elements, step):
        offsets = block_start_offset + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        tl.store(output_ptr + offsets, 0.0, mask=mask)


def zeros(size, *, dtype=None, layout=None, device=None, pin_memory=None):
    logger.debug("GEMS_ENFLAME_GCU400 ZEROS")
    if dtype is None:
        dtype = torch.get_default_dtype()
    if device is None:
        device = torch.device(device_.name)

    out = torch.empty(size, device=device, dtype=dtype)
    n_elements = out.numel()
    if n_elements == 0:
        return out
    if n_elements >= SMALL_SIZE_THRESHOLD:
        block_size = BLOCK_SIZE
    else:
        block_size = SMALL_BLOCK_SIZE
    grid = (min(_cdiv(n_elements, block_size), GRID_SIZE),)
    _launch_cached(
        zeros_kernel,
        grid,
        (out, n_elements),
        ("BLOCK_SIZE",),
        (block_size,),
        _ZEROS_LAUNCH_OPTS,
        key=(out.dtype, (out.data_ptr() & 15) == 0, n_elements, block_size),
    )
    return out
