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


def _fp32_dot_keeps_sub_ulp():
    epsilon = 2.0**-22
    lhs = torch.zeros((1, 64), dtype=torch.float32, device=flag_gems.device)
    lhs[:, :2] = 1
    rhs = torch.zeros((64, 33), dtype=torch.float32, device=flag_gems.device)
    rhs[0, :] = 1
    rhs[1, :] = epsilon
    out = flag_gems.mm(lhs, rhs)
    return out[0, 0].item() == 1.0 + epsilon


FP32_DOT_KEEPS_SUB_ULP = _fp32_dot_keeps_sub_ulp()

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


DECODE_SIZES = [4, 5, 6, 7, 8]


@pytest.mark.linear
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("batch_size", DECODE_SIZES)
def test_linear_decode_sizes(batch_size, dtype):
    """Decode-size M must stay exact, including M in 5..8 (Issue #7278).

    FlagTree's AABS shrinks the dot tile to `next_power_of_2(M)`, so these M
    values used to select an 8-row tile. On PPU a BF16 `tl.dot` with
    `BLOCK_M=8` mis-addresses the A operand (FlagTree #1350) and `linear`
    returned silently wrong values for exactly 5..8 while 4 and 16 were exact.
    """
    in_features = 512
    out_features = 1024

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
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("features", [64, 256, 513])
@pytest.mark.parametrize("batch", [1, 32])
def test_linear_bias_cancellation(dtype, features, batch):
    if dtype == torch.float32 and not FP32_DOT_KEEPS_SUB_ULP:
        pytest.skip("backend fp32 dot does not preserve sub-ULP addends")
    epsilon = {
        torch.float16: 2**-11,
        torch.bfloat16: 2**-8,
        torch.float32: 2**-22,
    }[dtype]
    cpu_input = torch.zeros((batch, features), dtype=dtype)
    cpu_input[:, :2] = 1
    cpu_weight = torch.zeros((33, features), dtype=dtype)
    cpu_weight[:, 0] = 1
    cpu_weight[::2, 1] = epsilon
    cpu_weight[1::2, 1] = -epsilon
    cpu_bias = torch.full((33,), -1, dtype=dtype)
    expected = torch.nn.functional.linear(
        cpu_input.float(), cpu_weight.float(), cpu_bias.float()
    ).to(dtype)
    inp = cpu_input.to(flag_gems.device)
    weight = cpu_weight.to(inp.device)
    bias = cpu_bias.to(inp.device)
    actual = flag_gems.linear(inp, weight, bias)
    utils.gems_assert_equal(actual.cpu(), expected)


@pytest.mark.linear
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Non-vector bias is Ascend-specific"
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("layout", ["matrix", "broadcast", "strided"])
def test_linear_nonvector_bias(dtype, layout):
    torch.manual_seed(16)
    cpu_input = (torch.randn(2, 3, 64) * 0.1).to(dtype)
    cpu_weight = (torch.randn(33, 64) * 0.1).to(dtype)
    cpu_bias = (torch.randn(2, 3, 33) * 0.1).to(dtype)
    if layout == "broadcast":
        cpu_bias = cpu_bias[:, :1, :]
    inp = cpu_input.to(flag_gems.device)
    weight = cpu_weight.to(inp.device)
    if layout == "strided":
        bias_storage = torch.empty(2, 3, 67, dtype=dtype, device=inp.device)
        bias = bias_storage[..., 1::2]
        bias.copy_(cpu_bias)
    else:
        bias = cpu_bias.to(inp.device)
    expected = torch.nn.functional.linear(
        cpu_input.float(), cpu_weight.float(), cpu_bias.float()
    ).to(dtype)
    actual = flag_gems.linear(inp, weight, bias)
    utils.gems_assert_close(actual.cpu(), expected, dtype, reduce_dim=64)
    utils.gems_assert_equal(bias.cpu(), cpu_bias)


@pytest.mark.linear
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Requires Ascend NPUGraph capture and replay",
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_linear_nonvector_bias_graph(dtype):
    cpu_input = torch.ones((3, 64), dtype=dtype)
    cpu_weight = torch.zeros((33, 64), dtype=dtype)
    cpu_weight[:, :2] = 1
    inp = cpu_input.to(flag_gems.device)
    weight = cpu_weight.to(inp.device)
    bias = torch.ones((3, 33), dtype=dtype, device=inp.device)
    flag_gems.linear(inp, weight, bias)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = flag_gems.linear(inp, weight, bias)
    for value in (2, -3):
        inp.fill_(value)
        bias.fill_(value)
        actual.fill_(-123)
        graph.replay()
        torch.npu.synchronize()
        expected = torch.full((3, 33), 3 * value, dtype=dtype)
        utils.gems_assert_equal(actual.cpu(), expected)
    epsilon = {
        torch.float16: 2**-11,
        torch.bfloat16: 2**-8,
        torch.float32: 2**-22,
    }[dtype]
    cpu_input.zero_()
    cpu_input[:, :2] = 1
    cpu_weight.zero_()
    cpu_weight[:, 0] = 1
    cpu_weight[::2, 1] = epsilon
    cpu_weight[1::2, 1] = -epsilon
    inp.copy_(cpu_input)
    weight.copy_(cpu_weight)
    bias.fill_(-1)
    actual.fill_(-123)
    graph.replay()
    torch.npu.synchronize()
    expected = torch.nn.functional.linear(
        cpu_input.float(), cpu_weight.float(), torch.full((3, 33), -1.0)
    ).to(dtype)
    utils.gems_assert_equal(actual.cpu(), expected)


@pytest.mark.linear
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Non-vector bias is Ascend-specific"
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("layout", ["matrix", "broadcast", "strided"])
def test_linear_nonvector_bias_cancellation(dtype, layout):
    epsilon = {
        torch.float16: 2**-11,
        torch.bfloat16: 2**-8,
        torch.float32: 2**-22,
    }[dtype]
    shape = (3, 64) if layout == "matrix" else (2, 3, 64)
    bias_shape = (3, 33) if layout == "matrix" else (2, 1, 33)
    cpu_input = torch.zeros(shape, dtype=dtype)
    cpu_input[..., :2] = 1
    cpu_weight = torch.zeros((33, 64), dtype=dtype)
    cpu_weight[:, 0] = 1
    cpu_weight[::2, 1] = epsilon
    cpu_weight[1::2, 1] = -epsilon
    cpu_bias = torch.full(bias_shape, -1, dtype=dtype)
    expected = torch.nn.functional.linear(
        cpu_input.float(), cpu_weight.float(), cpu_bias.float()
    ).to(dtype)
    assert torch.count_nonzero(expected) == expected.numel()
    inp = cpu_input.to(flag_gems.device)
    weight = cpu_weight.to(inp.device)
    if layout == "strided":
        storage = torch.empty((2, 1, 67), dtype=dtype, device=inp.device)
        bias = storage[..., 1::2]
        bias.copy_(cpu_bias)
    else:
        bias = cpu_bias.to(inp.device)
    actual = flag_gems.linear(inp, weight, bias)
    utils.gems_assert_equal(actual.cpu(), expected)
    utils.gems_assert_equal(bias.cpu(), cpu_bias)


@pytest.mark.linear
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_operator_contract_linear_noncontiguous_batches(dtype):
    x = torch.randn((2, 3, 4), dtype=dtype, device=flag_gems.device).transpose(0, 1)
    w = torch.randn((5, 4), dtype=dtype, device=flag_gems.device)
    expected = torch.nn.functional.linear(x.cpu(), w.cpu())
    actual = flag_gems.linear(x, w)
    utils.gems_assert_close(actual.cpu(), expected, dtype, atol=2e-3)


@pytest.mark.linear
def test_operator_contract_linear_bias_stride():
    x = torch.zeros((1, 2), device=flag_gems.device)
    w = torch.zeros((2, 2), device=flag_gems.device)
    bias = torch.tensor([1.0, 99.0, 2.0, 99.0], device=flag_gems.device)[::2]
    expected = torch.nn.functional.linear(x.cpu(), w.cpu(), bias.cpu())
    utils.gems_assert_equal(flag_gems.linear(x, w, bias).cpu(), expected)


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
    utils.gems_assert_equal(flag_gems.linear(x, w, bias).cpu(), expected)


@pytest.mark.linear
@pytest.mark.parametrize("k", [1, 127, 128, 129])
def test_operator_contract_linear_single_split_epilogue(k):
    x = torch.randn((2, k), device=flag_gems.device)
    w = torch.randn((7, k), device=flag_gems.device)
    bias = torch.randn(7, device=flag_gems.device)
    expected = torch.nn.functional.linear(x.cpu(), w.cpu(), bias.cpu())
    utils.gems_assert_close(
        flag_gems.linear(x, w, bias).cpu(), expected, x.dtype, atol=2e-4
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
    utils.gems_assert_equal(actual.cpu(), expected)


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
        utils.gems_assert_equal(flag_gems.linear(x, weight, bias).cpu(), expected)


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


@pytest.mark.linear
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend bias dispatch")
@pytest.mark.parametrize(
    "shape, n, bias_shape, transpose",
    [
        ((3,), 4, (), False),
        ((2, 3), 4, (2, 1), False),
        ((2, 2, 3), 4, None, False),
        ((2, 2, 3), 4, (1, 4), True),
        ((0, 2, 3), 4, (1, 4), False),
        ((2, 2, 3), 0, (1, 1), False),
    ],
)
def test_review_linear_ascend_legal_bias_dispatch(shape, n, bias_shape, transpose):
    if bias_shape is None:
        version = tuple(map(int, torch.__version__.split(".")[:2]))
        bias_shape = (2, 2, 4) if version >= (2, 10) else (4, 4)
    host = (torch.arange(math.prod(shape), dtype=torch.float32) % 5).reshape(shape)
    source = host.transpose(0, 1) if transpose else host
    cpu_weight = (torch.arange(n * shape[-1], dtype=torch.float32) % 3).reshape(
        n, shape[-1]
    )
    cpu_bias = torch.arange(math.prod(bias_shape), dtype=torch.float32).reshape(
        bias_shape
    )
    expected = torch.ops.aten.linear.default(source, cpu_weight, cpu_bias)

    x = host.to(flag_gems.device)
    if transpose:
        x = x.transpose(0, 1)
    weight = cpu_weight.to(flag_gems.device)
    backing = torch.full(
        (*bias_shape, 2), -17, dtype=cpu_bias.dtype, device=flag_gems.device
    )
    bias = backing[..., 1]
    bias.copy_(cpu_bias)
    with _registered_dispatch("linear"):
        assert "linear" in flag_gems.all_registered_keys()
        actual = torch.ops.aten.linear.default(x, weight, bias)

    utils.gems_assert_equal(actual.cpu(), expected)
    utils.gems_assert_equal(bias.cpu(), cpu_bias)
    assert torch.all(backing[..., 0].cpu() == -17)


@pytest.mark.linear
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("ascend", "kunlunxin"),
    reason="Vendor host validation must match the generic linear contract",
)
@pytest.mark.parametrize(
    "kind,message",
    [
        ("input_rank", "rank >= 1"),
        ("weight_rank", "matrix weight"),
        ("weight_shape", "matrix"),
        ("weight_dtype", "same dtype and device"),
        ("bias_dtype", "bias must have the input dtype and device"),
        ("weight_device", "same dtype and device"),
        ("bias_device", "bias must have the input dtype and device"),
    ],
)
def test_linear_vendor_host_validation(kind, message):
    inp = torch.empty((2, 3), dtype=torch.float32, device=flag_gems.device)
    weight = torch.empty((4, 3), dtype=inp.dtype, device=inp.device)
    bias = torch.empty(4, dtype=inp.dtype, device=inp.device)
    if kind == "input_rank":
        inp = torch.empty((), dtype=inp.dtype, device=inp.device)
    elif kind == "weight_rank":
        weight = torch.empty(3, dtype=inp.dtype, device=inp.device)
    elif kind == "weight_shape":
        weight = torch.empty((4, 2), dtype=inp.dtype, device=inp.device)
    elif kind == "weight_dtype":
        weight = weight.to(torch.float16)
    elif kind == "bias_dtype":
        bias = bias.to(torch.float16)
    elif kind == "weight_device":
        weight = weight.cpu()
    elif kind == "bias_device":
        bias = bias.cpu()
    with pytest.raises(RuntimeError, match=message):
        flag_gems.linear(inp, weight, bias)


@pytest.mark.linear
@pytest.mark.skipif(
    flag_gems.vendor_name != "iluvatar",
    reason="Iluvatar FlagTree small-tile multi-stage synchronization workaround",
)
def test_iluvatar_linear_autotune_configs_single_stage():
    from flag_gems import runtime

    configs = runtime.get_tuned_config("linear")
    assert configs
    assert all(config.num_stages == 1 for config in configs)


@pytest.mark.linear
@pytest.mark.skipif(
    flag_gems.vendor_name != "iluvatar",
    reason="Iluvatar FlagTree small-tile multi-stage synchronization workaround",
)
def test_iluvatar_linear_small_m_repeated_deterministic():
    # Captured lm_head shape from the live-vLLM report (#6054).
    torch.manual_seed(0)
    m, n, k = 3, 9680, 6144
    inp = torch.randn((m, k), dtype=torch.bfloat16, device=flag_gems.device)
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=flag_gems.device)
    ref_out = torch.nn.functional.linear(
        utils.to_reference(inp, True), utils.to_reference(weight, True)
    )
    first = flag_gems.linear(inp, weight)
    for _ in range(10):
        out = flag_gems.linear(inp, weight)
        assert torch.equal(out, first), "linear output varied between launches"
    utils.gems_assert_close(first, ref_out, torch.bfloat16, reduce_dim=k)
