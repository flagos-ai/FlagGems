# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import flag_gems
from flag_gems import runtime

from . import accuracy_utils as utils

pytestmark = pytest.mark.skipif(
    runtime.device.vendor_name != "metax", reason="MetaX specialization"
)


def assert_reference(actual, x, weight, bias=None, *, equal_nan=False):
    expected = torch.nn.functional.linear(
        utils.to_reference(x, True),
        utils.to_reference(weight, True),
        utils.to_reference(bias, True),
    )
    utils.gems_assert_close(
        actual, expected, x.dtype, reduce_dim=x.shape[-1], equal_nan=equal_nan
    )


@pytest.mark.linear
@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 384, 6144),
        (1, 768, 6144),
        (8192, 1024, 6144),
        (2, 384, 6144),
        (1, 383, 6144),
        (1, 385, 6144),
        (1, 767, 6144),
        (1, 769, 6144),
        (1, 384, 6143),
        (1, 384, 6145),
        (8191, 1024, 6144),
    ],
)
def test_linear_specialization_and_neighbors(m, n, k):
    torch.manual_seed(560)
    x = torch.randn(m, k, dtype=torch.bfloat16, device=flag_gems.device)
    w = torch.randn(n, k, dtype=x.dtype, device=x.device)
    result = flag_gems.linear(x, w)
    assert_reference(result, x, w)
    assert result.shape == (m, n) and result.dtype == x.dtype


@pytest.mark.linear
@pytest.mark.parametrize(
    "layout", ["input_stride", "weight_stride", "bias", "row_bias", "rank1", "rank3"]
)
def test_linear_interfaces(layout):
    torch.manual_seed(560)
    x = torch.randn(
        1,
        12288 if layout == "input_stride" else 6144,
        dtype=torch.bfloat16,
        device=flag_gems.device,
    )
    if layout == "input_stride":
        x = x[:, ::2]
    w = torch.randn(
        384,
        12288 if layout == "weight_stride" else 6144,
        dtype=x.dtype,
        device=x.device,
    )
    if layout == "weight_stride":
        w = w[:, ::2]
    bias = (
        torch.randn(384, dtype=x.dtype, device=x.device) if layout == "bias" else None
    )
    if layout == "row_bias":
        x = x.repeat(2, 1)
        bias = torch.randn(2, 768, dtype=x.dtype, device=x.device)[:, ::2]
    if layout == "rank1":
        x = x[0]
    if layout == "rank3":
        x = x.unsqueeze(0)
    result = flag_gems.linear(x, w, bias)
    assert result.shape == x.shape[:-1] + (w.size(0),)
    assert_reference(result, x, w, bias)


@pytest.mark.linear
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_other_dtypes_keep_native(dtype):
    x = torch.randn(1, 6144, dtype=dtype, device=flag_gems.device)
    w = torch.randn(384, 6144, dtype=dtype, device=flag_gems.device)
    actual = flag_gems.linear(x, w)
    assert_reference(actual, x, w)


@pytest.mark.linear
@pytest.mark.parametrize("m,n", [(1, 384), (1, 768), (8192, 1024)])
def test_changed_input_graph_and_input_preservation(m, n):
    x = torch.randn(m, 6144, dtype=torch.bfloat16, device=flag_gems.device)
    w = torch.randn(n, 6144, dtype=x.dtype, device=x.device)
    for _ in range(3):
        flag_gems.linear(x, w)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = flag_gems.linear(x, w)
    for _ in range(2):
        x.normal_()
        original = utils.to_reference(x.clone())
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        utils.gems_assert_equal(x, original)
        assert_reference(output, x, w)


@pytest.mark.linear
def test_empty_batch():
    x = torch.empty(0, 6144, dtype=torch.bfloat16, device=flag_gems.device)
    w = torch.empty(384, 6144, dtype=x.dtype, device=x.device)
    result = flag_gems.linear(x, w)
    assert result.shape == (0, 384) and result.numel() == 0


@pytest.mark.linear
@pytest.mark.parametrize("special", [float("nan"), float("inf")])
def test_nonfinite_input(special):
    x = torch.zeros(1, 6144, dtype=torch.bfloat16, device=flag_gems.device)
    w = torch.ones(384, 6144, dtype=x.dtype, device=x.device)
    x[0, 0] = special
    result = flag_gems.linear(x, w)
    assert_reference(result, x, w, equal_nan=True)


@pytest.mark.linear
def test_training_input_does_not_enter_inference_kernel(monkeypatch):
    import importlib

    impl = importlib.import_module(flag_gems.linear.__module__)

    def unexpected_launch(*args, **kwargs):
        pytest.fail("inference specialization used for training input")

    monkeypatch.setattr(impl, "mv", unexpected_launch)
    x = torch.randn(
        1, 6144, dtype=torch.bfloat16, device=flag_gems.device, requires_grad=True
    )
    w = torch.randn(384, 6144, dtype=x.dtype, device=x.device)
    result = flag_gems.linear(x, w)
    assert_reference(result, x.detach(), w)
