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

import math

import pytest
import torch

import flag_gems
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.random_utils import (
    philox_backend_seed_offset,
    set_philox_state,
)

from . import accuracy_utils as utils


@pytest.mark.exponential_
@pytest.mark.parametrize("shape", utils.DISTRIBUTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_exponential_(shape, dtype):
    x = torch.empty(size=shape, dtype=dtype, device=flag_gems.device)
    flag_gems.exponential_(x)

    assert x.min() > 0


@pytest.mark.exponential_
@pytest.mark.parametrize("shape", utils.DISTRIBUTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_exponential_fast(shape, dtype):
    x = torch.empty(size=shape, dtype=dtype, device=flag_gems.device)
    lambd = 1.0
    mean_tol = 0.05
    var_tol = 0.05
    flag_gems.exponential_(x)

    x_res = utils.to_reference(x)
    mean_res = torch.mean(x_res.to(torch.float32)).to(dtype)
    var_res = torch.var(x_res.to(torch.float32)).to(dtype)
    mean_ref = 1.0 / lambd
    var_ref = 1.0 / (lambd**2)

    assert torch.abs(mean_res - mean_ref) < mean_tol
    assert torch.abs(var_res - var_ref) < var_tol


def _assert_no_repeated_unroll8_boundaries(x):
    blocks = (64, 128, 256, 512)
    n = x.numel()
    for block in blocks:
        full_ctas = n // (8 * block)
        if full_ctas < 2:
            continue
        tiles = x[: full_ctas * 8 * block].view(full_ctas, 8, block)
        assert not torch.equal(tiles[:-1, 4:, :], tiles[1:, :4, :])


@pytest.mark.exponential_
def test_exponential_f32_unroll8_philox_ranges():
    n = 32768
    seed = 123
    device = torch_device_fn.current_device()
    generator = torch_device_fn.default_generators[device]
    original_state = generator.get_state()

    def sample(size=n):
        x = torch.empty((size,), dtype=torch.float32, device=flag_gems.device)
        flag_gems.exponential_(x)
        torch_device_fn.synchronize()
        return x

    def current_offset():
        return philox_backend_seed_offset(0)[1]

    try:
        set_philox_state(seed, 0, device)
        start_offset = current_offset()
        first = sample()
        first_end_offset = current_offset()
        second = sample()
        second_end_offset = current_offset()
        assert first_end_offset - start_offset >= n
        assert second_end_offset - first_end_offset == first_end_offset - start_offset

        set_philox_state(seed, 0, device)
        replay = sample()
        assert torch.equal(first, replay)

        _assert_no_repeated_unroll8_boundaries(first)

        # Before the fix, the next call advanced by rounded ceil(N / 8),
        # which reused the first group of one earlier CTA.
        old_increment = ((n // 8 + 3) // 4) * 4
        for block in (64, 128, 256, 512):
            cta = old_increment // (4 * block)
            assert old_increment % (4 * block) == 0
            tiles = first.view(n // (8 * block), 8, block)
            next_tiles = second.view(n // (8 * block), 8, block)
            assert not torch.equal(tiles[cta, :4, :], next_tiles[0, :4, :])

        set_philox_state(seed, (1 << 32) - 4, device)
        near_wrap = sample()
        set_philox_state(seed, 1 << 32, device)
        at_wrap = sample()
        carry_blocks = []
        for block in (64, 128, 256, 512):
            if all(
                torch.equal(
                    near_wrap[part * block + 4 : (part + 1) * block],
                    at_wrap[part * block : (part + 1) * block - 4],
                )
                for part in range(4)
            ):
                carry_blocks.append(block)
        assert carry_blocks

        set_philox_state(seed, 0, device)
        tail = sample(n + 1)
        assert torch.isfinite(tail).all()
        assert tail.min() > 0
        _assert_no_repeated_unroll8_boundaries(tail)
    finally:
        generator.set_state(original_state)


@pytest.mark.exponential_backward_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("noncontiguous", [False, True])
def test_exponential_backward_(dtype, noncontiguous):
    inp = torch.randn((8, 12), device=flag_gems.device, dtype=dtype)
    if noncontiguous:
        inp = inp.T
    grad = torch.randn_like(inp)
    ref = utils.to_reference(inp.detach().clone(), False).requires_grad_()
    actual = inp.detach().clone().requires_grad_()
    torch_out = ref.clone().exponential_(1.5)
    gems_out = flag_gems.exponential_(actual.clone(), 1.5)
    assert gems_out.data_ptr() != actual.data_ptr()
    ref_grad = torch.autograd.grad(torch_out, ref, utils.to_reference(grad, False))[0]
    gems_grad = torch.autograd.grad(gems_out, actual, grad)[0]
    utils.gems_assert_equal(gems_grad, ref_grad)


@pytest.mark.exponential_backward_
@pytest.mark.parametrize("noncontiguous", [False, True])
def test_exponential_inplace_version(noncontiguous):
    x = torch.randn((4, 5), device=flag_gems.device, requires_grad=True)
    target = x.T if noncontiguous else x
    saved = (target * target).sum()
    with torch.no_grad():
        old_version = target._version
        flag_gems.exponential_(target)
    assert target._version > old_version
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        saved.backward()


def _exponential_samples(backend, seed, size):
    x = torch.empty(size, device=flag_gems.device, dtype=torch.float32)
    generator = torch.Generator(device=flag_gems.device).manual_seed(seed)
    if backend == "flaggems":
        flag_gems.exponential_(x, generator=generator)
    else:
        x.exponential_(generator=generator)
    return x


@pytest.mark.exponential_
@pytest.mark.parametrize("backend", ["torch", "flaggems"])
@pytest.mark.parametrize("seed", [260828, 2026, 7])
def test_exponential_lower_tail(backend, seed):
    x = _exponential_samples(backend, seed, 1048576)
    expected = 1 - math.exp(-0.1)
    observed = (x <= 0.1).float().mean().item()
    assert abs(observed - expected) < 0.005, (
        f"{backend} seed={seed}: P(X<=0.1)={observed}, "
        f"Exp(1) expected={expected}; tolerance=0.005"
    )


@pytest.mark.exponential_
@pytest.mark.parametrize("backend", ["torch", "flaggems"])
@pytest.mark.parametrize("seed", [260828, 2026, 7])
def test_exponential_no_repeated_blocks(backend, seed):
    x = _exponential_samples(backend, seed, 131072)
    fractions = {}
    for block in [64, 128, 256, 512]:
        tiles = x.view(-1, 8 * block)
        fractions[block] = (
            (tiles[:-1, 4 * block :] == tiles[1:, : 4 * block]).float().mean().item()
        )
    assert max(fractions.values()) < 0.01, (
        f"{backend} seed={seed}: repeated-block fractions={fractions}; "
        "different output coordinates must not reuse entire random blocks"
    )


@pytest.mark.exponential_
@pytest.mark.parametrize("seed", [260828, 2026, 7])
def test_exponential_far_left_tail(seed):
    """The far left tail must not carry an inflated atom (Issue #7040).

    The fast transform pinned every sample with ``u >= 1 - 1e-4`` to
    ``y == 0.5 * eps(float32) = 5.96e-8``, so ~1e-4 of the mass sat just above
    zero: ``P(X < 1e-5)`` measured ~1e-4 instead of ~1e-5. That atom is what
    breaks exponential-race / Gumbel-max sampling in vLLM.
    """
    x = _exponential_samples("flaggems", seed, 1 << 22)

    assert x.min().item() > 0, "exponential_ must not produce non-positive values"
    # Exp(1): P(X < t) = 1 - exp(-t) ~= t for small t. Bound each point by a few
    # times the true mass; the buggy atom overshoots by ~90x.
    for t, bound in ((1e-6, 5e-6), (1e-5, 3e-5)):
        observed = (x < t).float().mean().item()
        assert (
            observed < bound
        ), f"seed={seed}: P(X < {t:.0e}) = {observed:.3e}, expected ~{t:.0e}"


def _consecutive_exponential_samples(backend, seed, size, dtype):
    generator = torch.Generator(device=flag_gems.device).manual_seed(seed)
    first = torch.empty(size, device=flag_gems.device, dtype=dtype)
    second = torch.empty(size, device=flag_gems.device, dtype=dtype)
    if backend == "flaggems":
        flag_gems.exponential_(first, generator=generator)
        flag_gems.exponential_(second, generator=generator)
    else:
        first.exponential_(generator=generator)
        second.exponential_(generator=generator)
    return first, second


@pytest.mark.exponential_
@pytest.mark.parametrize("backend", ["torch", "flaggems"])
@pytest.mark.parametrize("seed", [260828, 2026, 7])
@pytest.mark.parametrize(
    "size, dtype",
    [
        (1 << 17, torch.float32),
        (100, torch.float16),
        (100, torch.bfloat16),
    ],
)
def test_exponential_consecutive_calls_advance_generator(backend, seed, size, dtype):
    """Back-to-back draws must not replay each other's philox counters (#7162).

    The launch grid rounds ``N`` up to whole programs while the generator offset
    only advanced by ``N // UNROLL``, so a second call replayed most of the
    first call's random stream. In vLLM that froze the exponential-race
    (Gumbel-max) sampler: every step drew almost the same noise and therefore
    picked the same token regardless of the probabilities.
    """
    first, second = _consecutive_exponential_samples(backend, seed, size, dtype)

    # Values drawn from a replayed counter are bit-identical, so counting how
    # many of the second draw's values already appeared in the first draw
    # detects the reuse without depending on the internal tile size.
    repeated = torch.isin(second, first).float().mean().item()
    assert repeated < 0.5, (
        f"{backend} seed={seed} size={size} dtype={dtype}: {repeated:.2%} of the "
        "second draw repeats values from the first draw; consecutive calls must "
        "consume disjoint philox counters"
    )


# Vendors that ship their own exponential_ implementation instead of the shared
# one this test exercises.
_LOCAL_EXPONENTIAL_VENDORS = {
    "arm",
    "ascend",
    "cambricon",
    "hygon",
    "kunlunxin",
    "metax",
    "sunrise",
    "tsingmicro",
}


@pytest.mark.exponential_
@pytest.mark.skipif(
    flag_gems.vendor_name in _LOCAL_EXPONENTIAL_VENDORS,
    reason="vendor-specific exponential_ implementation",
)
@pytest.mark.parametrize("seed", [2026, 7])
def test_exponential_race_matches_categorical(seed):
    """Exponential-race sampling must reproduce the categorical distribution.

    vLLM samples with ``argmax(probs / q)`` where ``q ~ Exp(1)`` (the Gumbel-max
    trick), so a distorted left tail of ``q`` changes the sampled distribution.
    The fast log used to compress everything below ~1e-5 against a ~6.5e-6
    floor, which made every draw noticeably more peaked than ``probs``: the mean
    rank of the sampled token was about half of the theoretical value
    (Issue #7162).
    """
    vocab, steps = 1 << 17, 1000
    torch.manual_seed(seed)
    probs = torch.softmax(
        torch.randn(vocab, device=flag_gems.device, dtype=torch.float32) * 2.0,
        dim=-1,
    )

    # rank[i] == number of tokens strictly more likely than token i
    ranks = torch.empty(vocab, device=flag_gems.device, dtype=torch.float32)
    ranks[torch.argsort(probs, descending=True)] = torch.arange(
        vocab, device=flag_gems.device, dtype=torch.float32
    )
    expected = (ranks * probs).sum().item()
    second_moment = (ranks * ranks * probs).sum().item()
    stderr = ((second_moment - expected**2) / steps) ** 0.5

    torch.manual_seed(seed)
    q = torch.empty(vocab, device=flag_gems.device, dtype=torch.float32)
    tokens = torch.empty(steps, dtype=torch.long, device=flag_gems.device)
    for step in range(steps):
        flag_gems.exponential_(q)
        tokens[step] = (probs / q).argmax()

    observed = ranks[tokens].mean().item()
    assert abs(observed - expected) < 5 * stderr, (
        f"seed={seed}: mean sampled rank {observed:.0f}, expected "
        f"{expected:.0f} +/- {stderr:.0f} (5 sigma); the exponential noise no "
        "longer matches Exp(1)"
    )
