# Copyright 2026, The FlagOS Contributors.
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
import struct

import torch
import triton
import triton.language as tl

from flag_gems.ops.quantize_per_tensor import (
    _check_zero_point_range,
    _make_per_tensor_from_int,
    _suggest_memory_format,
    _validate_quant_args,
)
from flag_gems.ops.quantize_per_tensor import quantize_per_tensor as _generic_per_tensor
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(do_not_specialize=["scale_bits", "zero_point"])
def _quantize_linear(
    X,
    OUT,
    scale_bits,
    zero_point,
    N,
    LOW: tl.constexpr,
    HIGH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, other=0).to(tl.float64)
    # A normal Python floating launch argument would lose the low 32 bits.
    scale = scale_bits.to(tl.int64).to(tl.float64, bitcast=True)
    q = tl_extra_shim.rint(x / scale) + zero_point
    q = tl.minimum(tl.maximum(q, LOW), HIGH)
    tl.store(OUT + i, q.to(OUT.dtype.element_ty), mask=i < N)


def quantize_per_tensor(a, scale, zero_point, dtype):
    if not 0 < a.numel() < 2**31:
        return _generic_per_tensor(a, scale, zero_point, dtype)
    logger.debug("GEMS_HYGON QUANTIZE_PER_TENSOR")
    _check_zero_point_range(zero_point, dtype)
    storage, lo, hi = _validate_quant_args(a, dtype)
    layout = _suggest_memory_format(a)
    x = a.contiguous(memory_format=layout)
    out = torch.empty_like(x, dtype=storage, memory_format=layout)
    scale = float(scale)
    bits = struct.unpack("=q", struct.pack("=d", scale))[0]
    with torch_device_fn.device(a.device):
        _quantize_linear[(triton.cdiv(a.numel(), 1024),)](
            x,
            out,
            bits,
            int(zero_point),
            a.numel(),
            lo,
            hi,
            1024,
            num_warps=4,
        )
    return _make_per_tensor_from_int(out, scale, int(zero_point))
