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

import random
import time
from importlib import import_module

import numpy as np
import pytest
import scipy
import torch

import flag_gems
from flag_gems.runtime import torch_device_fn

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    MULTINOMIAL_DTYPES = [torch.float32]
else:
    MULTINOMIAL_DTYPES = [torch.float16, torch.float32]

random.seed(time.time() // 100)

device = flag_gems.device


@pytest.mark.multinomial
@pytest.mark.parametrize("shape", utils.UT_SHAPES_1D + utils.UT_SHAPES_2D)
@pytest.mark.parametrize("dtype", MULTINOMIAL_DTYPES)
@pytest.mark.parametrize("n_samples", [1000])
def test_multinomial_with_replacement(shape, dtype, n_samples):
    if flag_gems.vendor_name == "cambricon":
        torch.manual_seed(42)
        torch.mlu.manual_seed_all(42)

    if shape[-1] == 1:
        dist = torch.rand(size=shape, dtype=dtype, device=flag_gems.device)
        res_out = flag_gems.multinomial(dist, n_samples, True)
        assert torch.all(res_out == 0)
    else:
        # Mask p% off of the categories and test the sampling results fall in the rest
        for p in (0.1, 0.5, 0.9):
            dist = torch.rand(size=shape, dtype=dtype, device=flag_gems.device)
            dist[torch.rand(shape) < p] = 0
            # Make sure there's at least one non-zero probability
            dist[..., -1] = 0.5

            res_out = flag_gems.multinomial(dist, n_samples, True)

            res_dist = torch.gather(dist, -1, res_out)
            # assert torch.all(res_dist)
            assert torch.sum(res_dist == 0) / res_dist.numel() < 0.001


@pytest.mark.multinomial
@pytest.mark.parametrize("shape", [(1024, 10)])
@pytest.mark.parametrize("dtype", MULTINOMIAL_DTYPES)
@pytest.mark.parametrize("n_samples", [2048])
def test_multinomial_with_replacement_1(shape, dtype, n_samples):
    # First use multinomial to generate a series of indices, then
    # use the index counts as the input probabilities (scaled)
    rand_indices = torch.multinomial(torch.rand(shape), n_samples, True).to(device)
    inp_counts = torch.nn.functional.one_hot(rand_indices).sum(1)
    out_indices = flag_gems.multinomial(inp_counts.to(dtype=dtype), n_samples, True)
    out_counts = torch.nn.functional.one_hot(out_indices).sum(1)

    # Do a simple Chi-square test
    assert torch.equal(inp_counts.sum(-1), out_counts.sum(-1))

    if flag_gems.vendor_name == "cambricon":
        # Avoid scipy.stats import failure in the Cambricon test environment.
        valid_counts = inp_counts > 0
        chi_square = torch.where(
            valid_counts, (out_counts - inp_counts).float().square() / inp_counts, 0
        ).sum(-1)
        df = (valid_counts.sum(-1).float() - 1).cpu()
        chi_square = chi_square.cpu()
        pvalue = torch.special.gammaincc(df / 2, chi_square / 2)
        assert torch.sum(pvalue < 0.05) / pvalue.numel() < 0.1
    else:
        _, pvalue = scipy.stats.chisquare(
            out_counts.tolist(), inp_counts.tolist(), axis=-1
        )
        assert np.sum(pvalue < 0.05) / len(pvalue) < 0.1


@pytest.mark.multinomial
@pytest.mark.parametrize("strided", [False, True])
def test_multinomial_does_not_mutate_input(strided):
    # The float32 fast path clamps probabilities in place, so it must not
    # operate on caller-owned storage.
    prob = torch.zeros((8, 2048), dtype=torch.float32, device=flag_gems.device)
    prob[..., 0] = 1.0
    if strided:
        storage = torch.empty((8, 4096), dtype=torch.float32, device=flag_gems.device)
        storage[:, ::2].copy_(prob)
        prob = storage[:, ::2]
    expected = prob.clone()

    flag_gems.multinomial(prob, 1, False)

    utils.gems_assert_equal(prob.cpu(), expected.cpu())


@pytest.mark.multinomial
@pytest.mark.skipif(
    torch_device_fn.device_count() < 2, reason="requires two visible devices"
)
def test_multinomial_with_replacement_input_device_guard(monkeypatch):
    shared = import_module("flag_gems.ops.multinomial")
    if flag_gems.multinomial is not shared.multinomial:
        pytest.skip("requires the shared multinomial implementation")

    device_type = torch.device(device).type
    caller_device = torch.device(device_type, 0)
    input_device = torch.device(device_type, 1)
    kernel = shared.multinomial_with_replacement

    class CheckedKernel:
        def __getitem__(self, grid):
            assert torch_device_fn.current_device() == input_device.index
            return kernel[grid]

    monkeypatch.setattr(shared, "multinomial_with_replacement", CheckedKernel())
    with torch.random.fork_rng(devices=[0, 1], device_type=device_type):
        prob = torch.tensor([0.0, 1.0, 0.0, 3.0], device=input_device)
        caller_state = torch_device_fn.get_rng_state(caller_device)
        input_state = torch_device_fn.get_rng_state(input_device)
        with torch_device_fn.device(caller_device):
            actual = flag_gems.multinomial(prob, 257, True)
            assert torch_device_fn.current_device() == caller_device.index

        assert torch.equal(torch_device_fn.get_rng_state(caller_device), caller_state)
        assert not torch.equal(torch_device_fn.get_rng_state(input_device), input_state)
        assert actual.device == input_device
        assert actual.dtype == torch.int64
        assert actual.shape == (257,)
        assert torch.all((actual == 1) | (actual == 3))

        with torch_device_fn.device(input_device):
            torch_device_fn.set_rng_state(input_state, input_device)
            expected = flag_gems.multinomial(prob, 257, True)
        utils.gems_assert_equal(actual.cpu(), expected.cpu())


@pytest.mark.multinomial
@pytest.mark.parametrize("pool", utils.UT_SHAPES_2D)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_multinomial_without_replacement(pool, dtype):
    dist = torch.rand(size=pool, dtype=dtype, device=flag_gems.device)
    k = pool[-1]

    if k > 1:
        ns = [k // 2, k]
    else:
        ns = [1]

    # The uniqueness check below materializes `one_hot(out)`, a
    # (pool[0], n, k) int64 tensor. For the largest pool that is 4.1 GiB with
    # n = k // 2 and 8.2 GiB with n = k. On enflame/GCU a native int64
    # allocation above 2 GiB aborts the process as soon as any Triton kernel has
    # been launched in the same process, which is a torch_gcu allocator issue
    # outside the operator under test, so only that pool is skipped.
    if flag_gems.vendor_name == "enflame" and pool[0] * ns[-1] * k * 8 > 2**31:
        pytest.skip("enflame/GCU: native int64 one_hot intermediate above 2 GiB aborts")

    for n in ns:
        out = flag_gems.multinomial(dist, n, False)

        # Verifies uniqueness
        idx_cnt = torch.nn.functional.one_hot(out).sum(1)
        assert torch.all(idx_cnt <= 1)
