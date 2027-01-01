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

import torch
import triton
import triton.language as tl

import flag_gems
from flag_gems.runtime import torch_device_fn

_SPACEMIT_CPU_GENERATOR = None

try:
    uint_to_uniform_float = tl.uint_to_uniform_float
except AttributeError:
    # Copied from triton.language package for compatibility
    @triton.jit
    def uint_to_uniform_float(x):
        """
        Numerically stable function to convert a random uint into a random float uniformly sampled in [0, 1).
        """
        # TODO: fix frontend issues and cleanup
        # conditions can be simplified
        # scale is ((2**23 - 1) / 2**23) * 2**(N_BITS - 1)
        if tl.constexpr(x.dtype == tl.uint32) or tl.constexpr(x.dtype == tl.int32):
            # maximum value such that `MAX_INT * scale < 1.0` (with float rounding)
            x = x.to(tl.int32, bitcast=True)
            scale = 4.6566127342e-10
        else:
            tl.static_assert(
                tl.constexpr(x.dtype == tl.uint64) or tl.constexpr(x.dtype == tl.int64)
            )
            x = x.to(tl.int64, bitcast=True)
            scale = 1.0842020432385337e-19
        x = tl.where(x < 0, -x - 1, x)
        return x * scale


# This function is roughly a python wrapper of CUDAGeneratorImpl::philox_cuda_state in Pytorch.
# https://github.com/pytorch/pytorch/blob/8a4597980c2692b73f35fb3c7145eaeaf2273e77/aten/src/ATen/cuda/CUDAGeneratorImpl.cpp#L452
# It returns the current state of the default Philox RNG in seed and offset and
# updates the next offset by adding `increment`.
def philox_backend_seed_offset(increment, generator=None):
    global _SPACEMIT_CPU_GENERATOR

    if generator is None:
        device = torch_device_fn.current_device()
        # SPACEMIT uses CPU generator
        if flag_gems.vendor_name == "spacemit":
            if _SPACEMIT_CPU_GENERATOR is None:
                _SPACEMIT_CPU_GENERATOR = torch.Generator(device="cpu")
            generator = _SPACEMIT_CPU_GENERATOR
        else:
            generator = torch_device_fn.default_generators[device]
    state_copy = generator.get_state()
    state_view = state_copy.view(torch.int64)
    aligned_increment = (increment + 3) // 4 * 4
    # TODO[kunlunxin]: we will upgrade torch version in 2025.04
    if flag_gems.vendor_name in ("kunlunxin", "aipu"):
        c0, c1 = state_view[-2], state_view[-1]
        seed, offset = int(c0), int(c1)
        c1 += aligned_increment
    elif flag_gems.vendor_name == "spacemit":
        c0 = state_view[-2].item()
        c1 = state_view[-1].item()
        seed, offset = int(c0), int(c1)
        state_view[-1] = offset + aligned_increment
    elif state_view.numel() == 2:
        c0, c1 = state_view
        seed, offset = int(c0), int(c1)
        c1 += aligned_increment
    elif state_view.numel() >= 627:
        # 5056-byte MT19937 generator state (632 int64 slots, e.g. CPU or
        # FlagOS PrivateUse1 Generator): slot 0 stores uint64 the_initial_seed
        # and slots 3..626 store state[0..623] whose low 32 bits survive
        # get_state()/set_state() round-trips without breaking MT19937
        # left/seeded/next invariants.
        seed = int(state_view[0])
        lo = int(state_view[625]) & 0xFFFFFFFF
        hi = int(state_view[626]) & 0xFFFFFFFF
        uoffset = (hi << 32) | lo
        offset = uoffset - (1 << 64) if uoffset >= (1 << 63) else uoffset
        new_uoffset = (uoffset + aligned_increment) & 0xFFFFFFFFFFFFFFFF
        state_view[625] = new_uoffset & 0xFFFFFFFF
        state_view[626] = (new_uoffset >> 32) & 0xFFFFFFFF
    else:
        c0, c1 = state_view[-2], state_view[-1]
        seed, offset = int(c0), int(c1)
        c1 += aligned_increment
    # get_state returns a new tensor, so it needs set_state to update the actual generator state.
    generator.set_state(state_copy)
    return seed, offset


def set_philox_state(seed, offset, device=None):
    global _SPACEMIT_CPU_GENERATOR
    assert offset % 4 == 0
    if flag_gems.vendor_name == "spacemit":
        if _SPACEMIT_CPU_GENERATOR is None:
            _SPACEMIT_CPU_GENERATOR = torch.Generator(device="cpu")
        gen = _SPACEMIT_CPU_GENERATOR
        # CPU mt19937 state: write seed/offset into the last two int64 slots
        # (matching the read positions in philox_backend_seed_offset)
        state_copy = gen.get_state()
        state_view = state_copy.view(torch.int64)
        state_view[-2] = seed
        state_view[-1] = offset
        gen.set_state(state_copy)
    else:
        device = device or torch_device_fn.current_device()
        gen = torch_device_fn.default_generators[device]
        state_copy = gen.get_state()
        state_copy.view(torch.int64)[0] = seed
        state_copy.view(torch.int64)[1] = offset
        gen.set_state(state_copy)
    return


def per_thread_offset(N, num_blocks, num_warps, warp_threads=32):
    block_threads = num_warps * warp_threads
    max_threads = num_blocks * block_threads
    offset = (N + max_threads - 1) // max_threads
    return offset


@triton.jit
def uniform(seed, philox_offset, offset):
    seed = seed.to(tl.int64)
    philox_offset = philox_offset.to(tl.int64)
    c0 = (philox_offset & 0xFFFFFFFF).to(tl.uint32)
    c1 = ((philox_offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    i4 = offset
    c0 += i4
    _O = c0 * 0
    r0, r1, r2, r3 = tl.philox(seed, c0, c1, _O, _O)
    r0 = uint_to_uniform_float(r0)
    r1 = uint_to_uniform_float(r1)
    r2 = uint_to_uniform_float(r2)
    r3 = uint_to_uniform_float(r3)
    return r0, r1, r2, r3
