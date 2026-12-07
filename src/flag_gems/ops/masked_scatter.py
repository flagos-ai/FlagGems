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
from flag_gems.utils.indexing_kernels import copy_strided

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(debug=True, do_not_specialize=["n", "source_n"])
def _small_masked_scatter(out, mask, source, n, source_n, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK).to(tl.int64)
    active = i < n
    selected = tl.load(mask + i, active, 0) != 0
    counts = tl.cumsum(selected.to(tl.int32), 0)
    total = tl.sum(selected.to(tl.int32), 0)
    enough = total <= source_n
    tl.device_assert(enough, "masked_scatter source has too few elements")
    write = active & selected & enough
    value = tl.load(source + counts - 1, write, 0)
    tl.store(out + i, value, write)


@libentry()
@triton.jit(debug=True, do_not_specialize=["n", "source_n"])
def _masked_scatter(out, mask, source, prefix, n, source_n, BLOCK: tl.constexpr):
    total = tl.load(prefix + n - 1)
    enough = total <= source_n
    tl.device_assert(enough, "masked_scatter source has too few elements")
    start = tl.program_id(0).to(tl.int64) * BLOCK
    step = tl.num_programs(0).to(tl.int64) * BLOCK
    for offset in range(start, n, step):
        i = offset + tl.arange(0, BLOCK).to(tl.int64)
        active = i < n
        selected = tl.load(mask + i, active, 0) != 0
        source_index = tl.load(prefix + i, active, 0) - 1
        write = active & selected & enough
        value = tl.load(source + source_index, write, 0)
        tl.store(out + i, value, write)


def _dense_flat(tensor):
    if tensor.is_contiguous():
        return tensor.view(-1)
    flat = torch.empty(tensor.numel(), dtype=tensor.dtype, device=tensor.device)
    copy_strided(tensor, flat.view(tensor.shape))
    return flat


def _validate(inp, mask, source):
    if mask.dtype != torch.bool:
        raise RuntimeError("masked_scatter mask must have bool dtype")
    if inp.dtype != source.dtype:
        raise RuntimeError("masked_scatter source and input dtypes must match")
    if inp.device != mask.device or inp.device != source.device:
        raise RuntimeError("masked_scatter operands must be on the same device")
    return tuple(torch.broadcast_shapes(inp.shape, mask.shape))


def _run(out, mask, source):
    from flag_gems.ops.cumsum import cumsum

    n = out.numel()
    if n == 0:
        return out
    mask = _dense_flat(mask.expand(out.shape))
    source = _dense_flat(source)
    with torch_device_fn.device(out.device):
        if n <= 4096:
            _small_masked_scatter[(1,)](
                out, mask, source, n, source.numel(), BLOCK=triton.next_power_of_2(n)
            )
        else:
            prefix = cumsum(mask, dim=0, dtype=torch.int64)
            _masked_scatter[(min(triton.cdiv(n, 256), 65535),)](
                out, mask, source, prefix, n, source.numel(), BLOCK=256
            )
    return out


def masked_scatter(inp, mask, source):
    logger.debug("GEMS MASKED_SCATTER")
    shape = _validate(inp, mask, source)
    out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
    copy_strided(inp.expand(shape), out)
    return _run(out, mask, source)


def masked_scatter_(inp, mask, source):
    logger.debug("GEMS MASKED_SCATTER_")
    shape = _validate(inp, mask, source)
    if shape != tuple(inp.shape):
        raise RuntimeError("masked_scatter_ cannot expand its destination")
    if torch._debug_has_internal_overlap(inp) == 1:
        raise RuntimeError("masked_scatter_ destination has internal overlap")
    if inp.is_contiguous():
        return _run(inp, mask, source)
    work = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
    copy_strided(inp, work)
    _run(work, mask, source)
    copy_strided(work, inp)
    return inp
