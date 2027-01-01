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

from flag_gems import runtime
from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils.random_utils import (
    philox_backend_seed_offset,
    uint_to_uniform_float,
)
from flag_gems.utils.shape_utils import volume

logger = logging.getLogger(__name__)
device_ = device


@triton.jit
def _uint_to_uniform_float_for_dtype(x, dtype: tl.constexpr):
    # A significand-sized integer grid stays below one after the output cast.
    # Mask off sign extension before converting the signed value to float.
    if dtype == tl.float16:
        bits = (x.to(tl.int32, bitcast=True) >> 21) & 2047
        return bits.to(tl.float32) * (1.0 / 2048.0)
    elif dtype == tl.bfloat16:
        bits = (x.to(tl.int32, bitcast=True) >> 24) & 255
        return bits.to(tl.float32) * (1.0 / 256.0)
    else:
        return uint_to_uniform_float(x)


@triton.heuristics(runtime.get_heuristic_config("rand"))
@triton.jit(do_not_specialize=["philox_seed", "philox_offset"])
def rand_kernel(
    out_ptr,
    N,
    philox_seed,
    philox_offset,
    BLOCK: tl.constexpr,
):
    philox_seed = philox_seed.to(tl.int64)
    philox_offset = philox_offset.to(tl.int64)
    c0 = (philox_offset & 0xFFFFFFFF).to(tl.uint32)
    c1 = ((philox_offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    i4 = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    c0 += i4
    _O = c0 * 0
    r0, r1, r2, r3 = tl.philox(philox_seed, c0, c1, _O, _O)
    r0 = _uint_to_uniform_float_for_dtype(r0, out_ptr.dtype.element_ty)
    r1 = _uint_to_uniform_float_for_dtype(r1, out_ptr.dtype.element_ty)
    r2 = _uint_to_uniform_float_for_dtype(r2, out_ptr.dtype.element_ty)
    r3 = _uint_to_uniform_float_for_dtype(r3, out_ptr.dtype.element_ty)
    off_0 = tl.program_id(0) * BLOCK * 4 + tl.arange(0, BLOCK)
    off_1 = off_0 + BLOCK
    off_2 = off_1 + BLOCK
    off_3 = off_2 + BLOCK
    tl.store(out_ptr + off_0, r0, mask=off_0 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_1, r1, mask=off_1 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_2, r2, mask=off_2 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_3, r3, mask=off_3 < N, eviction_policy="evict_first")


UNROLL = 4


def rand(size, *, dtype=None, layout=None, device=None, pin_memory=None):
    logger.debug("GEMS RAND")
    if dtype is None:
        dtype = torch.get_default_dtype()
    if device is None:
        device = torch.device(device_.name)

    out = torch.empty(size, device=device, dtype=dtype)
    N = volume(size)
    grid_fn = lambda meta: (triton.cdiv(N, meta["BLOCK"] * UNROLL),)
    # (TODO) Using Triton autotuner makes kernel parameters opaque to the caller,
    # hence we cannot obtain the per thread offset as in Pytorch.
    increment = triton.cdiv(N, UNROLL)
    with torch_device_fn.device(out.device.index):
        philox_seed, philox_offset = philox_backend_seed_offset(increment)
        if N:
            rand_kernel[grid_fn](out, N, philox_seed, philox_offset)
    return out
