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

    def adjacent_pairs(samples):
        bits = samples.cpu().float().view(torch.int32).to(torch.int64)
        return (bits[:-1] << 32) | (bits[1:] & 0xFFFFFFFF)

    repeated = (
        torch.isin(adjacent_pairs(second), adjacent_pairs(first)).float().mean().item()
    )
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


@pytest.mark.exponential_
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX offset contract")
@pytest.mark.parametrize("size", [1, 16, 151936])
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64]
)
def test_metax_exponential_generator_offset_rewind(size, dtype):
    """MetaX exponential_ must advance a Generator offset by exactly 4 (#8764).

    vLLM discards a sampled request by rewinding its per-request generator with
    ``gen.set_offset(gen.get_offset() - 4)``. MetaX ATen's ``exponential_``
    advances the offset by 4 for every shape and dtype, so the FlagGems
    override must follow the same contract or the discarded draw cannot be
    rolled back and every later sample uses a shifted noise tensor.
    """
    seed = 1234
    control_gen = torch.Generator(device=flag_gems.device).manual_seed(seed)
    trial_gen = torch.Generator(device=flag_gems.device).manual_seed(seed)
    before = trial_gen.get_state().clone()
    pre_offset = trial_gen.get_offset()

    control = torch.empty(size, device=flag_gems.device, dtype=dtype)
    discarded = torch.empty_like(control)
    subsequent = torch.empty_like(control)
    with flag_gems.use_gems(include=["exponential_"]):
        control.exponential_(generator=control_gen)
        discarded.exponential_(generator=trial_gen)
        post_offset = trial_gen.get_offset()

        assert post_offset - pre_offset == 4
        assert torch.equal(discarded, control)

        trial_gen.set_offset(post_offset - 4)
        assert trial_gen.get_offset() == pre_offset
        assert torch.equal(trial_gen.get_state(), before)
        subsequent.exponential_(generator=trial_gen)
    assert torch.equal(subsequent, control)


@pytest.mark.exponential_
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX offset contract")
@pytest.mark.parametrize("size", [16, 151936])
def test_metax_exponential_row_view_offset_rewind(size):
    """Per-request rows, the vLLM call shape, use the same rewind contract."""
    control_gen = torch.Generator(device=flag_gems.device).manual_seed(4321)
    trial_gen = torch.Generator(device=flag_gems.device).manual_seed(4321)
    before = trial_gen.get_state().clone()
    rows = torch.empty((2, size), device=flag_gems.device, dtype=torch.float32)

    with flag_gems.use_gems(include=["exponential_"]):
        rows[0].exponential_(generator=control_gen)
        pre_offset = trial_gen.get_offset()
        rows[1].exponential_(generator=trial_gen)
        post_offset = trial_gen.get_offset()
        assert post_offset - pre_offset == 4
        assert torch.equal(rows[0], rows[1])

        trial_gen.set_offset(post_offset - 4)
        assert torch.equal(trial_gen.get_state(), before)
        subsequent = torch.empty(size, device=flag_gems.device, dtype=torch.float32)
        subsequent.exponential_(generator=trial_gen)
    assert torch.equal(subsequent, rows[0])


@pytest.mark.exponential_
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX offset contract")
@pytest.mark.parametrize("size", [16, 151936])
def test_metax_exponential_default_generator_offset_rewind(size):
    """The default generator follows the same 4-unit rewind contract (#8764)."""
    from flag_gems.runtime import torch_device_fn

    generator = torch_device_fn.default_generators[torch_device_fn.current_device()]
    saved = generator.get_state().clone()
    try:
        generator.manual_seed(1234)
        before = generator.get_state().clone()
        pre_offset = generator.get_offset()
        control = torch.empty(size, device=flag_gems.device, dtype=torch.float32)
        subsequent = torch.empty_like(control)

        flag_gems.exponential_(control)
        post_offset = generator.get_offset()
        assert post_offset - pre_offset == 4

        generator.set_offset(post_offset - 4)
        assert torch.equal(generator.get_state(), before)
        flag_gems.exponential_(subsequent)
        assert torch.equal(subsequent, control)
    finally:
        generator.set_state(saved)


@pytest.mark.exponential_
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX offset contract")
@pytest.mark.parametrize("size", [16, 100, 151936])
def test_metax_exponential_consecutive_calls_use_disjoint_counters(size):
    """The 4-unit offset step must not make consecutive calls share counters.

    A call consumes up to ``ceil(N / UNROLL)`` philox counters plus the tail
    program, which is far more than the 4 offset units reserved for vLLM's
    rewind. Counter indexing therefore has to be derived from the call index so
    a second draw (or the redraw after a rewind) never replays the first.
    """
    generator = torch.Generator(device=flag_gems.device).manual_seed(7)
    first = torch.empty(size, device=flag_gems.device, dtype=torch.float32)
    second = torch.empty_like(first)
    flag_gems.exponential_(first, generator=generator)
    flag_gems.exponential_(second, generator=generator)
    assert generator.get_offset() == 8

    def adjacent_pairs(samples):
        bits = samples.cpu().float().view(torch.int32).to(torch.int64)
        return (bits[:-1] << 32) | (bits[1:] & 0xFFFFFFFF)

    repeated = (
        torch.isin(adjacent_pairs(second), adjacent_pairs(first)).float().mean().item()
    )
    assert repeated < 1e-4, (
        f"size={size}: {repeated:.4%} of consecutive pairs repeat values from "
        "the previous call; consecutive draws must consume disjoint counters"
    )
