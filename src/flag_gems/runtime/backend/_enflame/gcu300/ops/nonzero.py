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
from flag_gems.ops.copy import _copy_to_bool_kernel
from flag_gems.ops.logical_or import logical_or_func
from flag_gems.utils import libentry
from flag_gems.utils.indexing_kernels import launch_index
from flag_gems.utils.reduction_helpers import contiguous_cast

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def nonzero_kernel(
    inp,
    prefix_sum,
    out,
    n_elements,
    shape,
    count,
    ndim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    for tile in range(pid, (n_elements - 1) // BLOCK_SIZE + 1, programs):
        offset = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offset < n_elements
        selected = tl.load(inp + offset, mask=mask, other=0) != 0
        # The inclusive prefix is positive on every selected lane. Fill
        # inactive lanes before subtracting so every row is in bounds and
        # GCU300 pointer analysis never needs a vector maxsi.
        prefix = tl.load(prefix_sum + offset, mask=selected, other=1)
        row = prefix - 1
        idx_flat = offset
        for dim in range(ndim - 1, -1, -1):
            dim_size = tl.load(shape + dim)
            remainder = idx_flat % dim_size
            idx_flat //= dim_size
            column = out + tl.cast(count, tl.int64) * dim
            tl.store(column + row, remainder, mask=selected)


def nonzero(inp, *, as_tuple=False):
    logger.debug("GEMS_ENFLAME_GCU300 NONZERO")
    from flag_gems.ops.cumsum import cumsum

    if as_tuple and inp.ndim == 0:
        inp = inp.reshape(1)
    ndim, n = inp.ndim, inp.numel()
    if n >= 2**31:
        from flag_gems.ops.nonzero import nonzero as common_nonzero

        return common_nonzero(inp, as_tuple=as_tuple)
    if n:
        selected = torch.empty(inp.shape, dtype=torch.bool, device=inp.device)
        if inp.is_neg():
            inp = inp._neg_view()
        if inp.is_complex():
            parts = torch.view_as_real(inp.conj() if inp.is_conj() else inp)
            real, imag = parts.unbind(-1)
            if inp.is_contiguous():
                logical_or_func(real, imag, out0=selected)
            else:
                # GCU300 block-pointer transpose lowering rejects the
                # interleaved real/imaginary views of a strided complex tensor.
                # Reuse the shared logical-coordinate predicate and OR writes;
                # both use flat strided loads and a single contiguous mask.
                launch_index(real, (), [], selected, mode="predicate")
                launch_index(imag, (), [], selected, mode="or")
        else:
            _copy_to_bool_kernel(inp, out0=selected)
        selected = selected.view(-1)
        prefix = cumsum(selected, dim=0, dtype=torch.int32)
        count = int(prefix[-1].item())
    else:
        count = 0

    if count and ndim:
        # Scatter narrow coordinates by column. GCU300 requires dense
        # conversion to int64 to preserve non-contiguous store addresses.
        coords = torch.empty((ndim, count), dtype=torch.int32, device=inp.device)
        shape = torch.tensor(inp.shape, dtype=torch.int32, device=inp.device)
        grid = (min(triton.cdiv(n, 256), 65535),)
        with torch_device_fn.device(inp.device):
            nonzero_kernel[grid](
                selected, prefix, coords, n, shape, count, ndim, BLOCK_SIZE=256
            )
        out = contiguous_cast(coords, torch.int64).transpose(0, 1)
    else:
        out = torch.empty_strided(
            (count, ndim), (1, count), dtype=torch.int64, device=inp.device
        )
    return out.unbind(1) if as_tuple else out
