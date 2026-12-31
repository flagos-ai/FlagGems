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
from . import conftest as cfg

BERNOULLI_P_VALUES = [0.0, 0.7] if cfg.QUICK_MODE else [0.0, 0.3, 0.7, 1.0]


@pytest.mark.bernoulli_
@pytest.mark.parametrize("shape", utils.DISTRIBUTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_bernoulli_(shape, dtype):
    x = torch.empty(size=shape, dtype=dtype, device=flag_gems.device)
    p = 0.5
    flag_gems.bernoulli_(x, p)

    # Check that all values are 0 or 1
    assert ((x == 0) | (x == 1)).all()

    # Check that the mean is approximately p (statistical test)
    mean = x.float().mean().item()
    assert abs(mean - p) < 0.1


@pytest.mark.bernoulli_
@pytest.mark.parametrize("shape", utils.DISTRIBUTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("p", BERNOULLI_P_VALUES)
def test_bernoulli_various_p(shape, dtype, p):
    x = torch.empty(size=shape, dtype=dtype, device=flag_gems.device)
    flag_gems.bernoulli_(x, p)

    # Check that all values are 0 or 1
    assert ((x == 0) | (x == 1)).all()

    # Check boundary cases
    if p == 0.0:
        assert (x == 0).all()
    elif p == 1.0:
        assert (x == 1).all()
    else:
        # Check that the mean is approximately p
        mean = x.float().mean().item()
        assert abs(mean - p) < 0.15


@pytest.mark.bernoulli
@pytest.mark.parametrize("shape", utils.DISTRIBUTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_bernoulli(shape, dtype):
    inp = torch.rand(shape, dtype=dtype, device=flag_gems.device)
    res_out = flag_gems.bernoulli(inp)

    # Check that all values are 0 or 1
    assert ((res_out == 0) | (res_out == 1)).all()

    # Statistical check: mean of output should approximate mean of input probabilities
    expected_mean = inp.float().mean().item()
    actual_mean = res_out.float().mean().item()
    assert abs(actual_mean - expected_mean) < 0.1


@pytest.mark.bernoulli
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend layout and RNG regression"
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(), (0, 2), (1023,), (1024,), (1025,), (13, 79)])
def test_bernoulli_ascend_dynamic(shape, dtype, caplog):
    expected = (torch.arange(1027) % 2).to(dtype)
    count = torch.Size(shape).numel()
    expected = expected[:count].reshape(shape)
    probs = expected.to(flag_gems.device)
    gen = torch.Generator(device=flag_gems.device).manual_seed(613)
    initial_state = gen.get_state()
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.bernoulli)):
        result = flag_gems.bernoulli(probs, generator=gen)
    assert f"{utils.gems_log_prefix(flag_gems.bernoulli)} BERNOULLI" in caplog.text
    assert result.dtype == dtype and result.shape == probs.shape
    assert result is not probs
    utils.gems_assert_equal(result, expected)
    utils.gems_assert_equal(probs, expected)
    assert not torch.equal(initial_state, gen.get_state())
    assert gen.get_offset() == 12


@pytest.mark.bernoulli
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend layout and RNG regression"
)
def test_bernoulli_ascend_strides_and_generator():
    cpu = (torch.arange(211 * 137).reshape(211, 137) % 2).float()
    probs = cpu.to(flag_gems.device)
    for source, expected in (
        (probs.T[::2], cpu.T[::2]),
        (probs[:1].expand(11, -1), cpu[:1].expand(11, -1)),
    ):
        utils.gems_assert_equal(flag_gems.bernoulli(source), expected)

    probs = torch.full((32771,), 0.25, dtype=torch.float32, device=flag_gems.device)
    gen = torch.Generator(device=flag_gems.device).manual_seed(513)
    gen.set_offset((1 << 32) - 16)
    state = gen.get_state()
    first = flag_gems.bernoulli(probs, generator=gen).cpu()
    second = flag_gems.bernoulli(probs, generator=gen).cpu()
    gen.set_state(state)
    utils.gems_assert_equal(flag_gems.bernoulli(probs, generator=gen), first)
    assert not torch.equal(first, second)
    for sample in (first, second):
        assert ((sample == 0) | (sample == 1)).all()
        assert abs(sample.float().mean().item() - 0.25) < 0.015


@pytest.mark.bernoulli_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend layout regression"
)
@pytest.mark.parametrize("p", [0.0, 1.0])
def test_bernoulli_ascend_inplace_view(p):
    backing = torch.full((45, 129), -2.0, device=flag_gems.device)
    view = backing.T[1::3, 2::2]
    ptr, stride = view.data_ptr(), view.stride()
    expected = torch.full(backing.shape, -2.0)
    expected.T[1::3, 2::2] = p
    result = flag_gems.bernoulli_(view, p)
    assert result is view
    assert view.data_ptr() == ptr and view.stride() == stride
    utils.gems_assert_equal(backing, expected)


@pytest.mark.bernoulli
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend large-stream regression"
)
@pytest.mark.parametrize("offset", [128, (1 << 30) - 32768])
def test_bernoulli_ascend_large_stream(offset):
    n = 524315
    host = torch.tensor([0.0, 0.125, 0.5, 0.875, 1.0]).repeat(n // 5)
    probs = host.to(flag_gems.device)
    gen = torch.Generator(device=flag_gems.device).manual_seed(123)
    gen.set_offset(offset)
    state = gen.get_state()
    result = flag_gems.bernoulli(probs, generator=gen).cpu()
    gen.set_state(state)
    utils.gems_assert_equal(flag_gems.bernoulli(probs, generator=gen), result)

    assert ((result == 0.0) | (result == 1.0)).all()
    grouped = result.reshape(-1, 5)
    assert (grouped[:, 0] == 0.0).all() and (grouped[:, 4] == 1.0).all()
    stats = grouped[:, 1:4].mean(dim=0)
    assert ((stats - torch.tensor([0.125, 0.5, 0.875])).abs() < 0.008).all()

    centered = grouped[:, 2] - 0.5
    for lag in (1, 97, 4096):
        assert 4 * (centered[:-lag] * centered[lag:]).mean().abs().item() < 0.018

    gen.manual_seed((1 << 32) + 123)
    gen.set_offset(offset)
    other = flag_gems.bernoulli(probs, generator=gen).cpu()
    assert not torch.equal(result, other)


@pytest.mark.bernoulli
@pytest.mark.bernoulli_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend view semantics")
def test_bernoulli_ascend_negative_views():
    expected = (torch.arange(193) % 2).float()
    probs = (-expected).to(flag_gems.device)._neg_view()
    original = probs._version
    result = flag_gems.bernoulli(probs)
    utils.gems_assert_equal(result, expected)
    assert probs._version == original
    storage = torch.empty((193, 2), device=flag_gems.device)
    view = storage[:, 0]._neg_view()
    version = view._version
    assert flag_gems.bernoulli_(view, 1.0) is view
    assert view._version == version + 1
    utils.gems_assert_equal(view, torch.ones(193))
    utils.gems_assert_equal(storage[:, 0], -torch.ones(193))


@pytest.mark.bernoulli_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend write guards")
def test_bernoulli_ascend_reject_before_write():
    leaf = torch.ones(16, device=flag_gems.device, requires_grad=True)
    base = leaf * 2
    with torch.no_grad():
        detached_view = base[::2]
    with torch.inference_mode():
        inference = torch.ones(8, device=flag_gems.device)
    generator = torch.Generator(device=flag_gems.device).manual_seed(17)
    state = generator.get_state()
    for x in (leaf, leaf[:], base.chunk(2)[0], detached_view, inference):
        saved = x.detach().cpu().clone()
        with pytest.raises(RuntimeError):
            flag_gems.bernoulli_(x, generator=generator)
        utils.gems_assert_equal(x.detach(), saved)
        assert torch.equal(generator.get_state(), state)


@pytest.mark.bernoulli
@pytest.mark.bernoulli_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend autograd")
@pytest.mark.parametrize("inplace", [True, False])
def test_bernoulli_ascend_zero_gradient(inplace):
    leaf = torch.full((257,), 0.25, device=flag_gems.device, requires_grad=True)
    x = leaf * 1
    result = flag_gems.bernoulli_(x) if inplace else flag_gems.bernoulli(x)
    (grad,) = torch.autograd.grad(result.sum(), leaf)
    utils.gems_assert_equal(grad, torch.zeros(257))


@pytest.mark.bernoulli_
def test_bernoulli_inplace_overload_registration(monkeypatch):
    monkeypatch.setattr(flag_gems, "current_work_registrar", None)
    with torch.library._scoped_library("aten", "IMPL") as lib:
        flag_gems.only_enable(lib=lib, include=["bernoulli_"])
        keys = flag_gems.all_registered_keys()
        assert "bernoulli_.float" in keys
        if flag_gems.bernoulli_.__module__ == "flag_gems.ops.bernoulli_":
            assert "bernoulli_.Tensor" in keys
