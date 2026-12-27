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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

device = flag_gems.device


@pytest.mark.normal_functional
@pytest.mark.parametrize("shape", utils.DISTRIBUTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_normal_functional(shape, dtype):
    if flag_gems.vendor_name == "cambricon":
        torch.manual_seed(42)
        torch.mlu.manual_seed_all(42)

    if flag_gems.vendor_name in ["metax", "iluvatar", "kunlunxin"]:
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)

    loc = 3.0
    scale = 10.0
    inp = torch.empty(size=shape, dtype=dtype, device=flag_gems.device)
    original_ptr = inp.data_ptr()

    res_out = flag_gems.normal_functional(inp, loc, scale)

    # Out-of-place: a fresh tensor is returned and the input is not mutated.
    assert res_out.data_ptr() != original_ptr
    assert res_out.shape == inp.shape
    assert res_out.dtype == inp.dtype

    # Distribution op: validate statistically that the samples follow N(loc, scale).
    ref_out = utils.to_reference(res_out)
    out_float = ref_out.to(torch.float32)
    mean_res = torch.mean(out_float)
    std_res = torch.std(out_float)
    expected_mean = torch.tensor(loc, device=mean_res.device)
    expected_std = torch.tensor(scale, device=std_res.device)

    # Loose tolerance to account for sampling variance across the tested shapes.
    utils.gems_assert_close(mean_res, expected_mean, torch.float32, atol=0.2)
    utils.gems_assert_close(std_res, expected_std, torch.float32, atol=0.2)


@pytest.mark.normal_functional
@pytest.mark.parametrize("shape", [(), (1,), (127,), (4097,)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_normal_functional_unaligned_and_zero_std(shape, dtype):
    inp = torch.full(shape, -7.0, dtype=dtype, device=flag_gems.device)
    inp_before = utils.to_reference(inp.clone())

    res_out = flag_gems.normal_functional(inp, mean=2.5, std=0.0)
    assert res_out.data_ptr() != inp.data_ptr()
    assert res_out.shape == inp.shape
    assert res_out.dtype == inp.dtype
    utils.gems_assert_equal(utils.to_reference(inp), inp_before)

    expected = torch.full(shape, 2.5, dtype=dtype, device=inp_before.device)
    utils.gems_assert_equal(utils.to_reference(res_out), expected)


@pytest.mark.normal_functional
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_normal_functional_noncontiguous_and_log(dtype, caplog):
    base = torch.arange(16 * 32, dtype=dtype, device=flag_gems.device).reshape(16, 32)
    inp = base.t()
    inp_before = utils.to_reference(inp.clone())

    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.normal_functional)
    ):
        res_out = flag_gems.normal_functional(inp, mean=1.5, std=0.0)

    assert (
        f"{utils.gems_log_prefix(flag_gems.normal_functional)} NORMAL_FUNCTIONAL"
        in caplog.text
    )
    assert res_out.data_ptr() != inp.data_ptr()
    assert res_out.shape == inp.shape
    assert res_out.dtype == inp.dtype
    utils.gems_assert_equal(utils.to_reference(inp), inp_before)
    expected = torch.full(inp.shape, 1.5, dtype=dtype, device=inp_before.device)
    utils.gems_assert_equal(utils.to_reference(res_out), expected)


@pytest.mark.normal_functional
def test_normal_functional_generator_determinism():
    inp = torch.empty((16, 16), dtype=torch.float32, device=flag_gems.device)
    gen = torch.Generator(device=flag_gems.device)
    gen.manual_seed(2026)
    out1 = flag_gems.normal_functional(inp, mean=1.0, std=2.0, generator=gen)
    gen.manual_seed(2026)
    out2 = flag_gems.normal_functional(inp, mean=1.0, std=2.0, generator=gen)
    utils.gems_assert_equal(utils.to_reference(out1), utils.to_reference(out2))


@pytest.mark.normal_functional
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(1024, 1024), (1031, 1021)])
def test_normal_functional_persistent_distribution(dtype, shape):
    """Large and prime-sized fills exercise persistent/tail paths."""
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    result = flag_gems.normal_functional(inp, mean=3.0, std=10.0)
    samples = utils.to_reference(result).to(torch.float32).reshape(-1)
    q = torch.quantile(samples, torch.tensor([0.01, 0.5, 0.99], device=samples.device))
    expected = torch.tensor([-20.26, 3.0, 26.26], device=samples.device)
    utils.gems_assert_close(q, expected, torch.float32, atol=0.6, rtol=0.0)
