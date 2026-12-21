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
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.codegen_config_utils import get_codegen_config
from flag_gems.utils.shape_utils import volume

device_ = device
logger = logging.getLogger(__name__)

_BLOCK_SIZE = 1024


def _zeros_grid(n_elements):
    """Launch grid for the flat zeroing kernel, capped at the program budget.

    The number of blocks follows ``numel`` linearly, so on backends that limit
    a single grid dimension the launch can be rejected for large tensors
    (Hygon fails once gridX reaches 2**24, see Issue #8848). Cap the grid at
    the vendor program budget ``pointwise_dynamic`` already honours;
    ``zeros_kernel`` zeroes the remaining blocks with a grid-stride loop.
    """
    n_blocks = triton.cdiv(n_elements, _BLOCK_SIZE)
    max_programs = get_codegen_config().max_grid_size[0]
    return (min(n_blocks, max_programs),)


@triton.jit
def zeros_kernel(
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(axis=0)  # We use a 1D launch grid so axis is 0.
    num_programs = ext.num_programs(axis=0)
    # Grid-stride loop over the blocks that were cut off by the capped grid.
    # Cast before dividing so tensors with more than INT32_MAX elements stay
    # addressable.
    n_blocks = tl.cdiv(tl.cast(n_elements, tl.int64), BLOCK_SIZE)
    for block_id in range(pid, n_blocks, num_programs):
        block_start = block_id * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        tl.store(output_ptr + offsets, 0.0, mask=mask)


def zeros(size, *, dtype=None, layout=None, device=None, pin_memory=None):
    logger.debug("GEMS ZEROS")
    if dtype is None:
        dtype = torch.get_default_dtype()
    if device is None:
        device = torch.device(device_.name)

    out = torch.empty(size, device=device, dtype=dtype)
    if out.is_complex():
        zero_(out)
        return out
    N = volume(size)
    if N == 0:
        return out
    with torch_device_fn.device(out.device.index):
        zeros_kernel[_zeros_grid(N)](out, N, BLOCK_SIZE=_BLOCK_SIZE)
    return out


def zero_(x: torch.Tensor) -> torch.Tensor:
    logger.debug("GEMS ZERO_")
    if x.numel() == 0:
        return x
    if x.dtype.is_complex:
        # Both components are zero regardless of the conjugate bit.
        zero_(torch.view_as_real(torch.conj(x) if x.is_conj() else x))
        return x
    if not x.is_contiguous():
        # fill imports sum, which imports zero_; defer this dependency until
        # package initialization has finished.
        # `zeros_kernel` walks flat offsets 0..numel-1 from the view's data
        # pointer and ignores strides, so a non-contiguous view would be zeroed
        # outside its own memory and partly left untouched. Fall back to the
        # scalar fill, which writes through the tensor's strides (the same path
        # ATen's `zero_` uses) and needs no temporary buffer. See Issue #7115.
        # The generic `fill_scalar_` is called directly rather than through
        # `x.fill_(0)`: some vendor overrides of `fill_` still store flat
        # offsets and would reintroduce the same defect on a strided view.
        #
        # Imported here rather than at module scope to keep
        # `zeros -> fill -> sum -> zeros` from closing at import time:
        # `fill` pulls in `sum` for its backward, and `sum.sum_out` calls
        # `zero_`.  At module scope this makes `import flag_gems` fail.
        from flag_gems.ops.fill import fill_scalar_ as _fill_scalar_

        _fill_scalar_(x, 0)
        return x
    N = x.numel()
    if N == 0:
        return x
    with torch_device_fn.device(x.device.index):
        zeros_kernel[_zeros_grid(N)](x, N, BLOCK_SIZE=_BLOCK_SIZE)
    return x
