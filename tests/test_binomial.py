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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from .accuracy_utils import DISTRIBUTION_SHAPES, FLOAT_DTYPES, to_reference


@pytest.mark.binomial
@pytest.mark.parametrize("shape", DISTRIBUTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("n, p", [(10, 0.5), (20, 0.3), (100, 0.9), (1, 0.5)])
def test_binomial(shape, dtype, n, p):
    count = torch.full(
        size=shape, fill_value=float(n), dtype=dtype, device=flag_gems.device
    )
    prob = torch.full(
        size=shape, fill_value=float(p), dtype=dtype, device=flag_gems.device
    )
    res_out = flag_gems.binomial(count, prob)

    ref_count = to_reference(count)
    ref_prob = to_reference(prob)
    # CPU binomial supports neither bfloat16 nor float16, so run the reference in
    # float32 for those dtypes.
    if ref_count.dtype in (torch.bfloat16, torch.float16):
        ref_count = ref_count.to(torch.float32)
        ref_prob = ref_prob.to(torch.float32)
    ref_out = torch.binomial(ref_count, ref_prob)
    mean = torch.mean(ref_out)
    var = torch.var(ref_out)

    expected_mean = n * p
    expected_var = n * p * (1 - p)

    assert torch.abs(mean - expected_mean) < max(0.3, 0.05 * expected_mean)
    assert torch.abs(var - expected_var) < max(0.5, 0.15 * expected_var + 0.5)
    assert (res_out >= 0).all()
    assert (res_out <= n).all()


@pytest.mark.binomial
@pytest.mark.parametrize("shape", DISTRIBUTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_binomial_large_count(shape, dtype):
    # Large count triggers the normal-approximation branch of the kernel.
    n, p = 1000.0, 0.5
    count = torch.full(size=shape, fill_value=n, dtype=dtype, device=flag_gems.device)
    prob = torch.full(size=shape, fill_value=p, dtype=dtype, device=flag_gems.device)

    res_out = flag_gems.binomial(count, prob)

    ref_out = to_reference(res_out).to(torch.float32)
    mean = torch.mean(ref_out)

    assert torch.abs(mean - n * p) < 5.0
    assert (res_out >= 0).all()
    assert (res_out <= n).all()
    assert torch.isfinite(res_out).all()


@pytest.mark.binomial
@pytest.mark.parametrize("shape", DISTRIBUTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_binomial_varying_prob(shape, dtype):
    count = torch.randint(1, 100, size=shape, device=flag_gems.device).to(dtype)
    prob = torch.rand(size=shape, dtype=dtype, device=flag_gems.device)

    res_out = flag_gems.binomial(count, prob)

    assert (res_out >= 0).all()
    assert (res_out <= count).all()
    assert torch.isfinite(res_out).all()


@pytest.mark.binomial
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_binomial_edge_probs(dtype):
    # 2000 elements: large enough to statistically confirm deterministic edge
    # cases (p==0/p==1) while keeping the test fast.
    shape = (2000,)
    count = torch.full(size=shape, fill_value=8.0, dtype=dtype, device=flag_gems.device)

    # p == 0 -> always 0, p == 1 -> always count
    prob0 = torch.zeros(size=shape, dtype=dtype, device=flag_gems.device)
    prob1 = torch.ones(size=shape, dtype=dtype, device=flag_gems.device)

    out0 = flag_gems.binomial(count, prob0)
    out1 = flag_gems.binomial(count, prob1)

    # p==0 is deterministically 0, p==1 is deterministically count (==8).
    utils.gems_assert_equal(out0, to_reference(torch.zeros_like(count)))
    utils.gems_assert_equal(out1, to_reference(count))


@pytest.mark.binomial
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_binomial_zero_count(dtype):
    # 2000 elements: enough samples to confirm count==0 always yields 0.
    shape = (2000,)
    count = torch.zeros(size=shape, dtype=dtype, device=flag_gems.device)
    prob = torch.full(size=shape, fill_value=0.5, dtype=dtype, device=flag_gems.device)

    res_out = flag_gems.binomial(count, prob)

    # count==0 deterministically yields 0 regardless of prob.
    utils.gems_assert_equal(res_out, to_reference(torch.zeros_like(count)))


@pytest.mark.binomial
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="Kunlunxin RNG counter regression",
)
def test_binomial_consecutive_calls_disjoint_fixed_generator():
    # Consecutive calls with the same fixed generator must draw from disjoint
    # RNG counters.  The old lane^offset mapping made a 4-element call followed
    # by an 8-element call repeat the first call's draws in lanes 4..7.
    def make_generator():
        return torch.Generator(device=flag_gems.device).manual_seed(20261221)

    count4 = torch.full((4,), 10000.0, dtype=torch.float32, device=flag_gems.device)
    prob4 = torch.full((4,), 0.5, dtype=torch.float32, device=flag_gems.device)
    count8 = torch.full((8,), 10000.0, dtype=torch.float32, device=flag_gems.device)
    prob8 = torch.full((8,), 0.5, dtype=torch.float32, device=flag_gems.device)

    gen = make_generator()
    first = flag_gems.binomial(count4, prob4, generator=gen)
    second = flag_gems.binomial(count8, prob8, generator=gen)
    assert first.device == count4.device and first.dtype == torch.float32
    assert second.device == count8.device and second.dtype == torch.float32
    first_cpu = first.cpu()
    second_cpu = second.cpu()
    assert first_cpu.shape == (4,)
    assert second_cpu.shape == (8,)
    assert not torch.equal(second_cpu[4:], first_cpu)

    # Replaying the same fixed generator state reproduces both calls exactly.
    replay_gen = make_generator()
    replay_first = flag_gems.binomial(count4, prob4, generator=replay_gen).cpu()
    replay_second = flag_gems.binomial(count8, prob8, generator=replay_gen).cpu()
    utils.gems_assert_equal(replay_first, first_cpu)
    utils.gems_assert_equal(replay_second, second_cpu)


@pytest.mark.binomial
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="Kunlunxin inverse-CDF tail regression",
)
def test_binomial_inverse_cdf_upper_tail():
    # count=1000, p=0.005 (mean 5.0) uses the inverse-CDF branch.  The exact
    # distribution has P(X > 16) ~= 1.9e-5; a 16-step CDF walk truncated that
    # tail to 16.  Fixed generator makes the upper-tail check deterministic.
    shape = (1 << 20,)
    count = torch.full(shape, 1000.0, dtype=torch.float32, device=flag_gems.device)
    prob = torch.full(shape, 0.005, dtype=torch.float32, device=flag_gems.device)
    gen = torch.Generator(device=flag_gems.device).manual_seed(20261221)
    res = flag_gems.binomial(count, prob, generator=gen)

    assert res.device == count.device and res.dtype == torch.float32
    res_cpu = res.cpu()
    assert (res_cpu >= 0).all()
    assert (res_cpu <= 1000).all()
    tail_count = int((res_cpu > 16).sum().item())
    assert tail_count > 0
    # Expected ~19 tail samples; wide deterministic band catches gross drift.
    assert 3 <= tail_count <= 60

    prob[::512] = 0.01
    gen.manual_seed(20261221)
    mixed = flag_gems.binomial(count, prob, generator=gen).cpu()
    tail = res_cpu > 16
    tail[::512] = False
    assert tail.any()
    utils.gems_assert_equal(mixed[tail], res_cpu[tail])


@pytest.mark.binomial_out
@pytest.mark.parametrize("shape", DISTRIBUTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_binomial_out(shape, dtype):
    n, p = 20.0, 0.4
    count = torch.full(size=shape, fill_value=n, dtype=dtype, device=flag_gems.device)
    prob = torch.full(size=shape, fill_value=p, dtype=dtype, device=flag_gems.device)
    out = torch.empty(shape, dtype=dtype, device=flag_gems.device)

    res_out = flag_gems.binomial_out(count, prob, out=out)

    assert res_out.data_ptr() == out.data_ptr()
    assert res_out.device == out.device
    assert res_out.dtype == out.dtype
    assert res_out.shape == out.shape
    ref_out = to_reference(out).to(torch.float32)
    mean = torch.mean(ref_out)

    assert torch.abs(mean - n * p) < 0.5
    assert (out >= 0).all()
    assert (out <= n).all()
