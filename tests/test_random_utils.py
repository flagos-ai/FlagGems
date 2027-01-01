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

from flag_gems.utils.random_utils import philox_backend_seed_offset


class _FakeMT19937Generator:
    """Mimics PyTorch CPUGeneratorImpl / FlagOS 5056-byte MT19937 state layout.

    ``set_state`` truncates ``state[0..623]`` (int64 slots 3..626) to uint32
    and ``get_state`` zeroes out dummy/invalid normal-cache slots at the tail,
    matching ``aten/src/ATen/CPUGeneratorImpl.cpp``.
    """

    def __init__(self, seed: int, init_lo: int = 0, init_hi: int = 0):
        raw = torch.zeros(5056, dtype=torch.uint8)
        view = raw.view(torch.int64)
        signed_seed = seed - (1 << 64) if seed >= (1 << 63) else seed
        view[0] = signed_seed
        view[1] = 1  # left=1, seeded=0
        view[2] = 0  # next=0
        view[625] = init_lo & 0xFFFFFFFF
        view[626] = init_hi & 0xFFFFFFFF
        self._state = raw

    def get_state(self) -> torch.Tensor:
        out = self._state.clone()
        view = out.view(torch.int64)
        # Match CPUGeneratorImpl::get_state zeroing dummy/invalid tail slots.
        view[627:] = 0
        return out

    def set_state(self, new_state: torch.Tensor) -> None:
        assert new_state.numel() == 5056
        stored = new_state.clone()
        view = stored.view(torch.int64)
        # Match CPUGeneratorImpl::set_state copying uint64->uint32 for state[624].
        view[3:627] = view[3:627] & 0xFFFFFFFF
        self._state = stored


def test_philox_backend_seed_offset_mt19937_generator():
    """Explicit 5056-byte MT19937 generators must not raise ValueError."""
    raw_seed = 17110625290835541259
    expected_seed = raw_seed - (1 << 64)
    gen = _FakeMT19937Generator(seed=raw_seed, init_lo=0xFFFFFFFC, init_hi=0)

    saved_state = gen.get_state()
    seed1, offset1 = philox_backend_seed_offset(5, generator=gen)
    seed2, offset2 = philox_backend_seed_offset(4, generator=gen)

    assert seed1 == expected_seed
    assert seed2 == expected_seed
    assert offset1 == 0xFFFFFFFC
    # increment=5 rounds up to 8, exercising the 32-bit low->high carry.
    assert offset2 == 0x100000004

    # Restoring saved state must reproduce the exact (seed, offset) pair.
    gen.set_state(saved_state)
    seed_replay, offset_replay = philox_backend_seed_offset(5, generator=gen)
    assert (seed_replay, offset_replay) == (seed1, offset1)


def test_philox_backend_seed_offset_cpu_generator():
    """Real PyTorch CPUGeneratorImpl (5056-byte MT19937) round-trips cleanly."""
    gen = torch.Generator(device="cpu").manual_seed(17110625290835541259)
    saved_state = gen.get_state()

    seed1, offset1 = philox_backend_seed_offset(10, generator=gen)
    seed2, offset2 = philox_backend_seed_offset(10, generator=gen)

    assert seed1 == seed2
    assert (offset2 - offset1) & 0xFFFFFFFFFFFFFFFF == 12

    gen.set_state(saved_state)
    seed_replay, offset_replay = philox_backend_seed_offset(10, generator=gen)
    assert (seed_replay, offset_replay) == (seed1, offset1)
