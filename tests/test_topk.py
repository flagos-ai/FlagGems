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

import logging
import random
import time

import numpy as np
import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

random.seed(time.time() // 100)


@pytest.mark.topk
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Ascend overrides flag_gems.topk with the DSA-only op (no largest/dim/sorted); see test_topk_ascend_dsa",
)
@pytest.mark.parametrize("batch_size", [4, 8])
@pytest.mark.parametrize("hiddensize", [128, 256])
@pytest.mark.parametrize("topk", [0, 5])
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_topk(batch_size, hiddensize, topk, largest, dtype):
    x = torch.arange(hiddensize, dtype=dtype, device=flag_gems.device)
    x = x.repeat(batch_size).reshape(batch_size, hiddensize)

    # Each row use different shuffled index.
    for bsz in range(batch_size):
        col_indices = torch.randperm(x.size(1))
        x[bsz, :] = x[bsz, col_indices]
    ref_x = utils.to_reference(x)

    # Bug #2856
    if flag_gems.vendor_name == "kunlunxin" and dtype == torch.float16:
        ref_x = ref_x.cuda()

    ref_value, ref_index = torch.topk(ref_x, topk, largest=largest)

    # Bug #2856
    if flag_gems.vendor_name == "kunlunxin" and dtype == torch.float16:
        if cfg.TO_CPU:
            ref_value = ref_value.cpu()
            ref_index = ref_index.cpu()

    res_value, res_index = flag_gems.topk(x, topk, largest=largest)

    utils.gems_assert_close(res_value, ref_value, dtype)
    utils.gems_assert_equal(res_index, ref_index)


@pytest.mark.topk
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Ascend overrides flag_gems.topk with the DSA-only op (no largest/dim/sorted); see test_topk_ascend_dsa",
)
@pytest.mark.parametrize(
    "shape, topk",
    [
        ((16, 1024, 256), 256),
        ((8, 512, 32), 32),
        ((4, 128, 64), 64),
        ((2, 33, 128), 128),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_topk_3d_lastdim(shape, topk, dtype):
    batch_size = int(np.prod(shape[:-1]))
    hiddensize = shape[-1]

    x = torch.arange(hiddensize, dtype=dtype, device=flag_gems.device)
    x = x.repeat(batch_size).reshape(shape)
    x_2d = x.reshape(batch_size, hiddensize)

    for bsz in range(batch_size):
        col_indices = torch.randperm(hiddensize)
        x_2d[bsz, :] = x_2d[bsz, col_indices]

    ref_x = utils.to_reference(x)
    ref_value, ref_index = torch.topk(ref_x, topk, dim=-1, largest=True, sorted=True)

    res_value, res_index = flag_gems.topk(x, topk, dim=-1, largest=True, sorted=True)

    utils.gems_assert_close(res_value, ref_value, dtype)
    utils.gems_assert_equal(res_index, ref_index)


@pytest.mark.topk
@pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia",
    reason="Vendor backends override topk with their own host functions",
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("topk", [1, 7, 64])
def test_topk_non_contiguous_input(topk, largest, dtype):
    # Regression test for issue #7829: the topk kernels assume a dense
    # (batch, dim) layout, so a strided view such as ``x.t().contiguous().t()``
    # used to read elements at the wrong offsets and return wrong results.
    hiddensize = 64
    x = torch.linspace(
        -12, 13, 2 * hiddensize, dtype=dtype, device=flag_gems.device
    ).reshape(2, hiddensize)
    x = x.t().contiguous().t()
    assert x.stride() == (1, 2)

    ref_value, ref_index = torch.topk(
        utils.to_reference(x), topk, dim=-1, largest=largest
    )

    res_value, res_index = flag_gems.topk(x, topk, dim=-1, largest=largest)

    utils.gems_assert_close(res_value, ref_value, dtype)
    utils.gems_assert_equal(res_index, ref_index)


@pytest.mark.topk
@pytest.mark.skipif(flag_gems.vendor_name != "nvidia", reason="NVIDIA TLE tuning")
@pytest.mark.parametrize(
    "dtype,width,k,config",
    [
        (torch.float32, 32768, 256, (1024, 8, 8)),
        (torch.float16, 32768, 256, (512, 4, 4)),
        (torch.float32, 8192, 128, (512, 4, 4)),
        (torch.float32, 32768, 512, (512, 4, 4)),
        (torch.float32, 32768, 129, (512, 4, 4)),
    ],
)
def test_topk_radix_tle_config_uses_large_fp32_shape_heuristic(
    dtype, width, k, config, caplog
):
    # Exercise public TopK on every tuning point, even where the selected
    # architecture has a different implementation. Verify the launch policy
    # when the actual public route is the TLE radix implementation.
    host = torch.arange(width, dtype=torch.float32).repeat(2, 1).to(dtype)
    x = host.to(flag_gems.device)
    with caplog.at_level(logging.DEBUG):
        values, indices = flag_gems.topk(x, k, dim=-1, largest=True, sorted=True)
    expected = torch.topk(host, k, dim=-1).values
    ids = indices.cpu()
    utils.gems_assert_equal(values.cpu(), expected)
    utils.gems_assert_equal(host.gather(-1, ids), values.cpu())
    assert ((ids >= 0) & (ids < width)).all()
    assert (ids.sort(dim=-1).values.diff(dim=-1) != 0).all()
    messages = [rec.getMessage() for rec in caplog.records]
    launches = [msg for msg in messages if msg.startswith("GEMS TOPK TLE_RADIX")]
    hopper_rows = dtype == torch.float32 and torch.cuda.get_device_capability(
        x.device
    ) == (9, 0)
    if hopper_rows:
        assert "GEMS TOPK ROW_SELECTION" in messages
        assert not launches
    elif flag_gems.utils.HAS_TLE:
        assert launches == ["GEMS TOPK TLE_RADIX block=%d bits=%d warps=%d" % config]
    else:
        assert not launches


@pytest.mark.topk
@pytest.mark.skipif(flag_gems.vendor_name != "nvidia", reason="NVIDIA TLE tuning")
def test_topk_radix_tle_large_fp32_k256_correctness():
    x = torch.arange(32768, dtype=torch.float32, device=flag_gems.device).repeat(2, 1)
    ref_value, ref_index = torch.topk(
        utils.to_reference(x), 256, dim=-1, largest=True, sorted=True
    )
    res_value, res_index = flag_gems.topk(x, 256, dim=-1, largest=True, sorted=True)
    utils.gems_assert_close(res_value, ref_value, torch.float32)
    utils.gems_assert_equal(res_index, ref_index)


# Ascend DSA topk (ported from FlagTree): 2D fp32, largest=True only, direct
# call without use_gems (torch.topk stays dispatched to torch_npu).
@pytest.mark.topk
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend DSA topk required"
)
@pytest.mark.parametrize(
    "m, n, k",
    [
        (4, 128, 5),
        (64, 64, 5),
        (10000, 256, 5),
        (8, 4096, 64),
        (2, 4096, 128),
        (4, 8192, 512),
        (64, 16384, 256),
        (8, 32768, 4096),
        (128, 131072, 4096),
    ],
)
def test_topk_ascend_dsa(m, n, k):
    from packaging.version import Version
    from torch_npu.npu.utils import get_cann_version

    if Version(get_cann_version()) < Version("9.1.0"):
        pytest.skip("Ascend DSA topk requires CANN >= 9.1.0")

    # Random permutation of 0..n-1 per row: values are unique, so topk has no
    # ties and the index order is deterministic across implementations.
    x = torch.argsort(torch.rand((m, n), device=flag_gems.device), dim=1).to(
        torch.float32
    )
    ref_value, ref_index = torch.topk(utils.to_reference(x), k, dim=-1)

    res_value, res_index = flag_gems.topk(x, k)

    utils.gems_assert_close(res_value, ref_value, torch.float32)
    utils.gems_assert_equal(res_index.to(torch.int64), ref_index)
    # Consistency: values must match the input at the returned indices.
    utils.gems_assert_equal(
        x.gather(1, res_index.to(torch.int64)),
        utils.to_reference(res_value.to(torch.float32)),
    )


@pytest.mark.topk
@pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head runtime TopK")
@pytest.mark.parametrize(
    "width,k",
    [(513, 512), (521, 512), (543, 512), (4096, 16), (4097, 16), (4103, 16)],
)
def test_thead_topk_runtime_width(width, k):
    # Many repeated scores, but no invalid input or backing indices.
    scores = (
        ((torch.arange(4 * width, device=flag_gems.device) * 17) % 127)
        .float()
        .reshape(4, width)
    )
    expected = torch.topk(scores, k, dim=-1, sorted=True).values
    values, indices = flag_gems.topk(scores, k, dim=-1, sorted=False)
    assert bool(((indices >= 0) & (indices < width)).all())
    utils.gems_assert_equal(values, scores.gather(-1, indices))
    utils.gems_assert_equal(values.sort(dim=-1, descending=True).values, expected)


_PLATFORM_TOPK_CAPABILITY = {"nvidia": (9, 0), "mthreads": (3, 1)}
_platform_topk_device_api = flag_gems.runtime.torch_device_fn
_platform_topk_skip = pytest.mark.skipif(
    flag_gems.vendor_name not in _PLATFORM_TOPK_CAPABILITY
    or not _platform_topk_device_api.is_available()
    or _platform_topk_device_api.get_device_capability()
    != _PLATFORM_TOPK_CAPABILITY[flag_gems.vendor_name],
    reason="requires an SM90 or MP31 device",
)


def _platform_topk_inputs(rows, width, dtype, state):
    gen = torch.Generator().manual_seed(421 + state)
    x = torch.randint(-4, 5, (rows, width), generator=gen).to(dtype)
    if state == 1:
        x.zero_()
    x[:, 1::13] = -0.0
    x[:, 2::13] = torch.inf
    x[:, 3::13] = -torch.inf
    bits = torch.int16 if dtype == torch.bfloat16 else torch.int32
    x.view(bits)[:, 4::13] = 0x7FC3 if dtype == torch.bfloat16 else 0x7FC00013
    return x


def _check_platform_topk(actual, host, k, largest, ordered):
    values, indices = actual
    bits = torch.int16 if host.dtype == torch.bfloat16 else torch.int32
    idx = indices.cpu()
    assert idx.dtype == torch.int64
    assert ((idx >= 0) & (idx < host.size(-1))).all()
    assert (idx.sort(dim=-1).values.diff(dim=-1) != 0).all()
    utils.gems_assert_equal(host.view(bits).gather(-1, idx), values.view(bits).cpu())
    expected = host.float().sort(dim=-1, descending=largest).values[:, :k]
    got = values.cpu().float()
    if not ordered:
        got = got.sort(dim=-1, descending=largest).values
    utils.gems_assert_close(got, expected, torch.float32, equal_nan=True)
    # Retain the original zero-tolerance contract.
    utils.gems_assert_equal(got, expected, equal_nan=True)


@pytest.mark.topk
@_platform_topk_skip
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "rows,width,k",
    [(3, 31, 1), (8, 2047, 8), (64, 4097, 128), (4, 10013, 63), (2, 65537, 2048)],
)
@pytest.mark.parametrize(
    "largest,ordered", [(False, False), (False, True), (True, False), (True, True)]
)
def test_platform_topk(dtype, rows, width, k, largest, ordered):
    host = _platform_topk_inputs(rows, width, dtype, 0)
    # The public reduction has a noncontiguous input and a non-last axis.
    x = host.to(flag_gems.device).T
    v, i = flag_gems.topk(x, k, dim=0, largest=largest, sorted=ordered)
    _check_platform_topk((v.T, i.T), host, k, largest, ordered)


@pytest.mark.topk
@_platform_topk_skip
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_platform_topk_compiled_graph(dtype):
    dev = flag_gems.device
    api = getattr(torch, dev)
    graph_type = api.CUDAGraph if dev == "cuda" else api.MUSAGraph
    sample = _platform_topk_inputs(4, 65537, dtype, 0)
    x = sample.to(dev)

    def select(t):
        return flag_gems.topk(t, 128, sorted=True)

    compiled = torch.compile(select, backend="inductor", fullgraph=True)
    compiled(x)
    api.synchronize()
    graph = graph_type()
    with api.graph(graph):
        output = compiled(x)
    for state in (0, 1, 2, 0):
        host = _platform_topk_inputs(4, 65537, dtype, state)
        x.copy_(host)
        for _ in range(2):
            output[0].fill_(71)
            output[1].fill_(-1)
            graph.replay()
            api.synchronize()
            _check_platform_topk(output, host, 128, True, True)

    x = sample.to(dev).requires_grad_()
    values, indices = compiled(x)
    weights = torch.arange(1, values.shape[-1] + 1, dtype=dtype, device=dev).expand_as(
        values
    )
    (values * weights).sum().backward()
    expected = torch.zeros_like(sample)
    expected.scatter_(1, indices.cpu(), weights.cpu())
    utils.gems_assert_equal(x.grad.cpu(), expected)


@pytest.mark.topk
@_platform_topk_skip
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("width,k", [(4097, 63), (4097, 1025)])
def test_platform_topk_compiled_strided_graph_and_grad(dtype, width, k):
    # Physical backing has a nonzero offset and a non-unit last stride; the
    # TopK axis is first, exercising both packed and dense argsort routes.
    dev = flag_gems.device
    api = getattr(torch, dev)
    graph_type = api.CUDAGraph if dev == "cuda" else api.MUSAGraph
    sample = _platform_topk_inputs(4, width, dtype, 0)
    backing = torch.empty((4, width * 2 + 1), dtype=dtype, device=dev)
    x = backing[:, 1::2].T
    x.copy_(sample.T)

    def select(t):
        return flag_gems.topk(t, k, dim=0, largest=True, sorted=True)

    compiled = torch.compile(select, backend="inductor", fullgraph=True)
    compiled(x)
    api.synchronize()
    graph = graph_type()
    with api.graph(graph):
        values, ids = compiled(x)
    for state in (1, 2, 0):
        host = _platform_topk_inputs(4, width, dtype, state)
        x.copy_(host.T)
        values.fill_(71)
        ids.fill_(-1)
        graph.replay()
        api.synchronize()
        _check_platform_topk((values.T, ids.T), host, k, True, True)

    # VJP of the actual compiled strided selection; grad_out is also strided.
    x = x.detach().requires_grad_()
    values, ids = compiled(x)
    grad_backing = torch.arange(4 * k * 2, dtype=torch.float32, device=dev).reshape(
        4, k * 2
    )
    grad = grad_backing[:, ::2].T.to(dtype)
    (got,) = torch.autograd.grad(values, x, grad)
    golden = torch.zeros_like(sample.T)
    golden.scatter_(0, ids.cpu(), grad.cpu())
    utils.gems_assert_equal(got.cpu(), golden)

    # Eager higher-order VJP: the gradient of scattering the selected values
    # is gathering a fresh upstream gradient at exactly those selected IDs.
    y = x.detach().requires_grad_()
    values, ids = select(y)
    weights = grad.detach().requires_grad_()
    (first,) = torch.autograd.grad(values, y, weights, create_graph=True)
    upstream = torch.randn_like(y)
    (second,) = torch.autograd.grad(first, weights, upstream)
    utils.gems_assert_equal(second.cpu(), upstream.cpu().gather(0, ids.cpu()))


@pytest.mark.topk
@_platform_topk_skip
@pytest.mark.skipif(
    flag_gems.vendor_name != "mthreads", reason="requires MUSA dispatch"
)
def test_mthreads_topk_aten_registration(caplog):
    """The public ATen entry must reach the selected MUSA TopK implementation."""
    assert flag_gems.topk.__module__.endswith("_mthreads.ops.topk")
    host = torch.arange(32, dtype=torch.float32).reshape(2, 16)
    expected_values, expected_indices = torch.topk(host, 3, dim=-1)
    device_input = host.to(flag_gems.device)
    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=["topk"])
        assert "topk" in flag_gems.all_registered_keys()
        with caplog.at_level(logging.DEBUG):
            values, indices = torch.ops.aten.topk.default(
                device_input, 3, -1, True, True
            )
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar
    messages = [record.getMessage() for record in caplog.records]
    assert "GEMS_MTHREADS TOPK" in messages
    assert "GEMS TOPK ROW_SELECTION" in messages
    utils.gems_assert_equal(values, expected_values)
    utils.gems_assert_equal(indices, expected_indices)


@pytest.mark.topk
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="requires Hygon")
@pytest.mark.parametrize("rows,width", [(7, 256), (28, 20480), (56, 2049), (7, 65535)])
def test_gfx938_bf16_topk_graph(rows, width, caplog):
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx938":
        pytest.skip("requires gfx938")
    assert flag_gems.topk.__module__.endswith("gfx938.ops.topk")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.zeros((rows, width), device=flag_gems.device, dtype=torch.bfloat16)
        with caplog.at_level(logging.DEBUG):
            flag_gems.topk(x, 32)
        assert "GEMS_HYGON TOPK" in [record.getMessage() for record in caplog.records]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            values, ids = flag_gems.topk(x, 32)
        for seed in (17, 23):
            rng = torch.Generator().manual_seed(seed)
            host = torch.randint(-100, 101, (rows, width), generator=rng).bfloat16()
            host[0].fill_(-float("inf"))
            host[1].zero_()
            host[1, ::2] = -0.0
            host[2, :3] = torch.tensor([float("inf"), float("nan"), float("nan")])
            host[3].zero_()
            host[3, :31] = 9
            host[3, [31, width // 2, width - 1]] = 3
            host[4, -1] = 101
            expected = host.argsort(dim=1, descending=True, stable=True)[:, :32]
            x.copy_(host)
            values.fill_(71)
            ids.fill_(-1)
            graph.replay()
            utils.gems_assert_equal(ids.cpu(), expected)
            bits = host.view(torch.int16).gather(1, expected)
            utils.gems_assert_equal(values.view(torch.int16).cpu(), bits)


@pytest.mark.topk
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("nvidia", "mthreads"),
    reason="CUDA and MUSA row selection",
)
@pytest.mark.parametrize(
    "width,k", [(4097, 1025), (16385, 2048), (65537, 2048), (1_000_000, 2048)]
)
@pytest.mark.parametrize("largest", [True, False])
def test_topk_wide_fp16_row_selection(width, k, largest, caplog):
    # Ties may select different legal columns. Compare the selected values
    # against CPU FP64 and verify the original half bits at every returned ID.
    gen = torch.Generator().manual_seed(11431)
    host = torch.randint(-2048, 2049, (2, width * 2), generator=gen).to(torch.float16)
    view = host[:, 1::2]
    view[:, :5] = torch.tensor(
        [float("inf"), -float("inf"), float("nan"), 0.0, -0.0], dtype=host.dtype
    )
    ref = torch.topk(view.double(), k, dim=-1, largest=largest).values
    backing = host.to(flag_gems.device)
    x = backing[:, 1::2]
    with caplog.at_level(logging.DEBUG):
        values, indices = flag_gems.topk(x, k, dim=-1, largest=largest)
    assert "GEMS TOPK ROW_SELECTION" in [
        record.getMessage() for record in caplog.records
    ]
    assert values.dtype == x.dtype and indices.dtype == torch.int64
    assert values.device == indices.device == x.device
    assert values.shape == indices.shape == ref.shape
    ids = indices.cpu()
    assert ((ids >= 0) & (ids < width)).all()
    assert (ids.sort(dim=-1).values.diff(dim=-1) != 0).all()
    actual = values.cpu()
    utils.gems_assert_equal(actual, ref.to(host.dtype), equal_nan=True)
    utils.gems_assert_equal(
        actual.view(torch.int16), view.view(torch.int16).gather(-1, ids)
    )
    utils.gems_assert_equal(backing.cpu().view(torch.int16), host.view(torch.int16))
