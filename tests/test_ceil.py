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


@pytest.mark.ceil
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_ceil(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.ceil(ref_inp)
    res_out = flag_gems.ceil(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.ceil_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_ceil_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.ceil_()
    res_out = flag_gems.ceil_(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.ceil_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_ceil_out(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    out = torch.empty_like(inp)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.empty_like(ref_inp)

    torch.ceil(ref_inp, out=ref_out)
    flag_gems.ceil_out(inp, out=out)

    utils.gems_assert_equal(out, ref_out)


@pytest.mark.ceil
@pytest.mark.ceil_
@pytest.mark.ceil_out
def test_ceil_metadata_only(monkeypatch):
    from importlib import import_module

    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    def forbid_device_launch(*args, **kwargs):
        raise AssertionError("ceil with metadata-only tensors must not launch Triton")

    monkeypatch.setattr(
        import_module("flag_gems.ops.ceil"), "ceil_func", forbid_device_launch
    )
    inp = torch.randn((5, 3), dtype=torch.float32).t()
    out = torch.empty_like(inp)
    expected = torch.ceil(inp)
    with FakeTensorMode() as mode:
        fake_inp = mode.from_tensor(inp)
        fake_out = mode.from_tensor(out)
        result = flag_gems.ceil(fake_inp)
        assert isinstance(result, FakeTensor)
        assert result.shape == expected.shape
        assert result.dtype == expected.dtype
        assert result.stride() == expected.stride()
        assert result.device == expected.device
        assert flag_gems.ceil_out(fake_inp, out=fake_out) is fake_out
        assert flag_gems.ceil_(fake_inp) is fake_inp


@pytest.mark.ceil
@pytest.mark.ceil_
@pytest.mark.ceil_out
def test_ceil_functional_fake_metadata_only(monkeypatch):
    from importlib import import_module

    from torch._subclasses.fake_tensor import FakeTensorMode, is_fake
    from torch._subclasses.functional_tensor import (
        FunctionalTensor,
        FunctionalTensorMode,
    )

    def forbid_device_launch(*args, **kwargs):
        raise AssertionError("a functionalized fake tensor must not launch Triton")

    monkeypatch.setattr(
        import_module("flag_gems.ops.ceil"), "ceil_func", forbid_device_launch
    )
    inp = torch.randn((5, 3), dtype=torch.float32).t()
    out = torch.empty_like(inp)
    with FakeTensorMode() as fake, FunctionalTensorMode():
        fake_inp = FunctionalTensor.to_functional(fake.from_tensor(inp))
        fake_out = FunctionalTensor.to_functional(fake.from_tensor(out))
        result = flag_gems.ceil(fake_inp)
        assert is_fake(result)
        assert result.shape == inp.shape
        assert result.dtype == inp.dtype
        assert result.stride() == inp.stride()
        assert result.device == inp.device
        assert flag_gems.ceil_out(fake_inp, out=fake_out) is fake_out
        assert flag_gems.ceil_(fake_inp) is fake_inp
