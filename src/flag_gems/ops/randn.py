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
from flag_gems.utils.random_utils import (
    philox_backend_seed_offset,
    uint_to_uniform_float,
)
from flag_gems.utils.shape_utils import volume


@triton.jit
def high_precision_fast_sin_cos(x):
    # Normalize to [-π, π]
    two_pi = 6.283185307179586
    x = x - two_pi * tl.floor(x / two_pi + 0.5)
    x2 = x * x

    # --- SIN: 7th-order minimax (x * P(x²)) ---
    # Coefficients optimized for [-π, π], max error ~1.5e-9
    s_c0 = 0.99999999999999999999
    s_c1 = -0.16666666666666666654
    s_c2 = 0.00833333333333332876
    s_c3 = -0.00019841269841269616
    s_c4 = 2.755731922398589e-6
    s_c5 = -2.505210838544172e-8

    sin_x = x * (
        s_c0 + x2 * (s_c1 + x2 * (s_c2 + x2 * (s_c3 + x2 * (s_c4 + x2 * s_c5))))
    )

    # --- COS: 6th-order minimax (Q(x²)) ---
    c_c0 = 1.0
    c_c1 = -0.49999999999999999983
    c_c2 = 0.04166666666666666636
    c_c3 = -0.00138888888888888742
    c_c4 = 2.4801587301587299e-5
    c_c5 = -2.755731922398581e-7

    cos_x = c_c0 + x2 * (c_c1 + x2 * (c_c2 + x2 * (c_c3 + x2 * (c_c4 + x2 * c_c5))))

    return sin_x, cos_x


@triton.jit
def pair_uniform_to_normal_fast(u1, u2):
    u1 = tl.maximum(1.0e-7, u1)
    theta = 6.283185307179586 * u2
    r = tl.sqrt(-2.0 * tl.log(u1))
    sin_t, cos_t = high_precision_fast_sin_cos(theta)
    return r * cos_t, r * sin_t


device_ = device
logger = logging.getLogger(__name__)


@triton.jit(do_not_specialize=["philox_seed", "philox_offset"])
def randn_kernel(
    out_ptr,
    N,
    philox_seed,
    philox_offset,
    BLOCK: tl.constexpr = 512,
    mean=None,
    std=None,
):
    philox_seed = philox_seed.to(tl.int64)
    philox_offset = philox_offset.to(tl.int64)
    c0 = (philox_offset & 0xFFFFFFFF).to(tl.uint32)
    c1 = ((philox_offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    i4 = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    c0 += i4
    _O = c0 * 0
    r0, r1, r2, r3 = tl.philox(philox_seed, c0, c1, _O, _O)
    r0 = uint_to_uniform_float(r0)
    r1 = uint_to_uniform_float(r1)
    r2 = uint_to_uniform_float(r2)
    r3 = uint_to_uniform_float(r3)
    n0, n1 = pair_uniform_to_normal_fast(r0, r1)
    n2, n3 = pair_uniform_to_normal_fast(r2, r3)
    if mean is not None:
        # Match the rounding of the original random write before scaling.
        ty: tl.constexpr = out_ptr.dtype.element_ty
        n0 = n0.to(ty).to(tl.float32) * std + mean
        n1 = n1.to(ty).to(tl.float32) * std + mean
        n2 = n2.to(ty).to(tl.float32) * std + mean
        n3 = n3.to(ty).to(tl.float32) * std + mean
    # `pid * BLOCK * 4` is an int32 product. Above 2**31 elements it wraps to a
    # negative offset that still satisfies `off < N` for a 64-bit N, so the
    # store lands 4 GiB before the allocation and the tail is never written.
    # Compute the store offsets in int64; the philox counter above stays 32-bit
    # on purpose. See Issue #7269.
    off_0 = tl.program_id(0).to(tl.int64) * BLOCK * 4 + tl.arange(0, BLOCK)
    off_1 = off_0 + BLOCK
    off_2 = off_1 + BLOCK
    off_3 = off_2 + BLOCK

    tl.store(out_ptr + off_0, n0, mask=off_0 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_1, n1, mask=off_1 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_2, n2, mask=off_2 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_3, n3, mask=off_3 < N, eviction_policy="evict_first")


UNROLL = 4


def randn(
    size, *, dtype=None, layout=None, device=None, pin_memory=None, generator=None
):
    logger.debug("GEMS RANDN")
    if dtype is None:
        dtype = torch.get_default_dtype()
    if device is None:
        device = torch.device(device_.name)

    # Triton cannot handle complex pointer types on some backends; generate randn
    # in the underlying real dtype and view as complex.
    if dtype.is_complex:
        if dtype == torch.complex32:
            real_dtype = torch.float16
        elif dtype == torch.complex64:
            real_dtype = torch.float32
        else:  # complex128
            real_dtype = torch.float64
        real_size = tuple(size) + (2,)
        real_out = torch.empty(real_size, device=device, dtype=real_dtype)
        N = volume(real_size)
        grid_fn = lambda meta: (triton.cdiv(N, meta["BLOCK"] * UNROLL),)
        increment = triton.cdiv(N, UNROLL)
        if N:
            with torch_device_fn.device(device):
                philox_seed, philox_offset = philox_backend_seed_offset(
                    increment, generator=generator
                )
                randn_kernel[grid_fn](real_out, N, philox_seed, philox_offset)
        return torch.view_as_complex(real_out.contiguous())

    out = torch.empty(size, device=device, dtype=dtype)
    N = volume(size)
    grid_fn = lambda meta: (triton.cdiv(N, meta["BLOCK"] * UNROLL),)
    # (TODO) Using Triton autotuner makes kernel parameters opaque to the caller,
    # hence we cannot obtain the per thread offset as in Pytorch.
    increment = triton.cdiv(N, UNROLL)
    if N:
        with torch_device_fn.device(device):
            philox_seed, philox_offset = philox_backend_seed_offset(
                increment, generator=generator
            )
            randn_kernel[grid_fn](out, N, philox_seed, philox_offset)
    return out
