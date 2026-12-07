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
from contextlib import contextmanager

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

FWD_SHAPES = [
    (16, 128, 64),
    (1, 128, 64),
    (2, 100, 70),
    (5, 512, 129),
    (6, 512, 129),
    (4, 1024, 512),
    (2, 4096, 64),
    (0, 128, 64),
    (7, 256, 192),
    (48, 1024, 512),
    (192, 1024, 1024),
]


@contextmanager
def _registered_dispatch(*ops):
    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=list(ops))
        yield
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar


@pytest.mark.linear
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("batch_size, in_features, out_features", FWD_SHAPES)
def test_linear_2d_with_bias(dtype, batch_size, in_features, out_features):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Issue #2834: Skipping fp32 linear test on tsingmicro platform")

    input_tensor = torch.randn(
        (batch_size, in_features), dtype=dtype, device=flag_gems.device
    )
    weight = torch.randn(
        (out_features, in_features), dtype=dtype, device=flag_gems.device
    )
    bias = torch.randn((out_features,), dtype=dtype, device=flag_gems.device)

    ref_input = utils.to_reference(input_tensor, True)
    ref_weight = utils.to_reference(weight, True)
    ref_bias = utils.to_reference(bias, True)

    ref_out = torch.nn.functional.linear(ref_input, ref_weight, ref_bias)
    res_out = flag_gems.linear(input_tensor, weight, bias)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=in_features)


@pytest.mark.linear
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("batch_size, in_features, out_features", FWD_SHAPES)
def test_linear_2d_without_bias(dtype, batch_size, in_features, out_features):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Issue #2834: Skipping fp32 linear test on tsingmicro platform")

    input_tensor = torch.randn(
        (batch_size, in_features), dtype=dtype, device=flag_gems.device
    )
    weight = torch.randn(
        (out_features, in_features), dtype=dtype, device=flag_gems.device
    )

    ref_input = utils.to_reference(input_tensor, True)
    ref_weight = utils.to_reference(weight, True)

    ref_out = torch.nn.functional.linear(ref_input, ref_weight)
    res_out = flag_gems.linear(input_tensor, weight)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=in_features)


FWD_3D_SHAPES = [
    (4, 8, 128, 64),
    (1, 1, 128, 64),
    (2, 2, 100, 70),
    (2, 4, 256, 192),
    (8, 24, 1024, 1024),
]


@pytest.mark.linear
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("batch1, batch2, in_features, out_features", FWD_3D_SHAPES)
def test_linear_3d_with_bias(dtype, batch1, batch2, in_features, out_features):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Issue #2834: Skipping fp32 linear test on tsingmicro platform")

    input_tensor = torch.randn(
        (batch1, batch2, in_features), dtype=dtype, device=flag_gems.device
    )
    weight = torch.randn(
        (out_features, in_features), dtype=dtype, device=flag_gems.device
    )
    bias = torch.randn((out_features,), dtype=dtype, device=flag_gems.device)

    ref_input = utils.to_reference(input_tensor, True)
    ref_weight = utils.to_reference(weight, True)
    ref_bias = utils.to_reference(bias, True)

    ref_out = torch.nn.functional.linear(ref_input, ref_weight, ref_bias)
    res_out = flag_gems.linear(input_tensor, weight, bias)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=in_features)


FWD_1D_SHAPES = [
    (128, 64),
    (16, 16),
    (129, 70),
]


@pytest.mark.linear
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("in_features, out_features", FWD_1D_SHAPES)
def test_linear_1d_with_bias(dtype, in_features, out_features):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Issue #2834: Skipping fp32 linear test on tsingmicro platform")

    input_tensor = torch.randn((in_features,), dtype=dtype, device=flag_gems.device)
    weight = torch.randn(
        (out_features, in_features), dtype=dtype, device=flag_gems.device
    )
    bias = torch.randn((out_features,), dtype=dtype, device=flag_gems.device)

    ref_input = utils.to_reference(input_tensor, True)
    ref_weight = utils.to_reference(weight, True)
    ref_bias = utils.to_reference(bias, True)

    ref_out = torch.nn.functional.linear(ref_input, ref_weight, ref_bias)
    res_out = flag_gems.linear(input_tensor, weight, bias)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=in_features)


@pytest.mark.linear
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_operator_contract_linear_noncontiguous_batches(dtype):
    x = torch.randn((2, 3, 4), dtype=dtype, device=flag_gems.device).transpose(0, 1)
    w = torch.randn((5, 4), dtype=dtype, device=flag_gems.device)
    expected = torch.nn.functional.linear(x.cpu(), w.cpu())
    actual = flag_gems.linear(x, w)
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-3, rtol=2e-3)


@pytest.mark.linear
def test_operator_contract_linear_bias_stride():
    x = torch.zeros((1, 2), device=flag_gems.device)
    w = torch.zeros((2, 2), device=flag_gems.device)
    bias = torch.tensor([1.0, 99.0, 2.0, 99.0], device=flag_gems.device)[::2]
    expected = torch.nn.functional.linear(x.cpu(), w.cpu(), bias.cpu())
    torch.testing.assert_close(flag_gems.linear(x, w, bias).cpu(), expected)


@pytest.mark.linear
@pytest.mark.parametrize("shape", [(0,), (2, 0), (0, 2, 3)])
@pytest.mark.parametrize("has_bias", [False, True])
def test_operator_contract_linear_empty(shape, has_bias):
    x = torch.empty(shape, device=flag_gems.device)
    w = torch.empty((5, shape[-1]), device=flag_gems.device)
    bias = torch.randn(5, device=flag_gems.device) if has_bias else None
    expected = torch.nn.functional.linear(
        x.cpu(), w.cpu(), None if bias is None else bias.cpu()
    )
    torch.testing.assert_close(flag_gems.linear(x, w, bias).cpu(), expected)


@pytest.mark.linear
@pytest.mark.parametrize("k", [1, 127, 128, 129])
def test_operator_contract_linear_single_split_epilogue(k):
    x = torch.randn((2, k), device=flag_gems.device)
    w = torch.randn((7, k), device=flag_gems.device)
    bias = torch.randn(7, device=flag_gems.device)
    expected = torch.nn.functional.linear(x.cpu(), w.cpu(), bias.cpu())
    torch.testing.assert_close(
        flag_gems.linear(x, w, bias).cpu(), expected, rtol=2e-4, atol=2e-4
    )


@pytest.mark.linear
@pytest.mark.parametrize("m,k", [(1, 3), (3, 129), (6, 3), (2, 0)])
@pytest.mark.parametrize("bias_kind", ["scalar", "one", "vector", "row", "column"])
def test_review_linear_broadcast_bias(m, k, bias_kind, monkeypatch):
    n = 7
    source = (torch.arange(m * k, dtype=torch.float32).reshape(m, k) % 3) - 1
    cpu_weight = (torch.arange(n * k, dtype=torch.float32).reshape(n, k) % 2) - 1
    shape = {
        "scalar": (),
        "one": (1,),
        "vector": (n,),
        "row": (m, n),
        "column": (m, 1),
    }[bias_kind]
    cpu_bias = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
    expected = torch.ops.aten.linear.default(source, cpu_weight, cpu_bias)
    x = source.to(flag_gems.device)
    weight = cpu_weight.to(flag_gems.device)
    # Include a noncontiguous vector/row bias without changing its values.
    backing = torch.empty((*shape, 2), dtype=cpu_bias.dtype, device=flag_gems.device)
    bias = backing[..., 1]
    bias.copy_(cpu_bias.to(flag_gems.device))
    original = flag_gems.linear
    calls = []

    def observed(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    observed.__name__ = original.__name__
    monkeypatch.setattr(flag_gems, "linear", observed)
    with _registered_dispatch("linear"):
        assert "linear" in flag_gems.all_registered_keys()
        actual = torch.ops.aten.linear.default(x, weight, bias)
    assert calls == [True]
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.linear
@pytest.mark.parametrize("bias_shape", [(2, 4), (4, 4), (2, 2, 4)])
@pytest.mark.parametrize("contiguous", [True, False])
def test_review_linear_nd_bias_version_contract(bias_shape, contiguous):
    source = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    if not contiguous:
        source = source.transpose(0, 1)
    cpu_weight = torch.ones(4, 3)
    cpu_bias = torch.arange(math.prod(bias_shape), dtype=torch.float32).reshape(
        bias_shape
    )
    x = (
        source.transpose(0, 1).to(flag_gems.device).transpose(0, 1)
        if not contiguous
        else source.to(flag_gems.device)
    )
    weight, bias = cpu_weight.to(flag_gems.device), cpu_bias.to(flag_gems.device)
    try:
        expected = torch.ops.aten.linear.default(source, cpu_weight, cpu_bias)
    except RuntimeError:
        # The repaired metadata guard rejects this before any device launch.
        with pytest.raises(RuntimeError):
            flag_gems.linear(x, weight, bias)
    else:
        torch.testing.assert_close(
            flag_gems.linear(x, weight, bias).cpu(), expected, rtol=0, atol=0
        )


@pytest.mark.linear
def test_review_linear_bias_shape_guard():
    source, cpu_weight, cpu_bias = torch.ones(2, 3), torch.ones(7, 3), torch.ones(3)
    with pytest.raises(RuntimeError):
        torch.ops.aten.linear.default(source, cpu_weight, cpu_bias)
    with pytest.raises(RuntimeError):
        flag_gems.linear(
            source.to(flag_gems.device),
            cpu_weight.to(flag_gems.device),
            cpu_bias.to(flag_gems.device),
        )


@pytest.mark.linear
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MThreads entry guard")
def test_review_linear_mthreads_bias_guard_before_copy(monkeypatch):
    import importlib

    common = importlib.import_module("flag_gems.ops.linear")
    vendor = importlib.import_module("flag_gems.runtime.backend._mthreads.ops.linear")
    x = torch.ones((2, 3, 4), device=flag_gems.device).transpose(0, 1)
    weight = torch.ones((7, 4), device=flag_gems.device)
    bias = torch.ones((3, 3), device=flag_gems.device)
    with pytest.raises(RuntimeError):
        torch.ops.aten.linear.default(x.cpu(), weight.cpu(), bias.cpu())

    def no_copy(*args, **kwargs):
        pytest.fail("invalid bias reached a materializing copy")

    monkeypatch.setattr(common, "contiguous_cast", no_copy)
    monkeypatch.setattr(vendor, "contiguous_cast", no_copy)
    with pytest.raises(RuntimeError):
        vendor.linear(x, weight, bias)
