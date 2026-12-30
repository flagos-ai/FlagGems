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
@pytest.mark.skipif(flag_gems.vendor_name != "kunlunxin", reason="XPU chunk merge")
@pytest.mark.parametrize(
    "width, k",
    [(257, 5), (4097, 7), (8193, 128), (32768, 64), (65537, 3), (4097, 2049)],
)
@pytest.mark.parametrize("largest", [True, False])
def test_topk_chunk_merge(width, k, largest):
    # The tail must contribute its winner even if it contains fewer than k
    # elements. Ties may be ordered differently, but cannot reuse an index.
    x = torch.arange(width, dtype=torch.float32).remainder(13).repeat(6, 1)
    x[0, -1] = float("inf") if largest else -float("inf")
    x[1].fill_(-float("inf") if largest else float("inf"))
    x[2, -1] = -float("nan")
    x[3] = -x[3] - 1
    x[4] += 1
    x[5].fill_(float("nan"))
    values, indices = flag_gems.topk(x.to(flag_gems.device), k, largest=largest)
    values, indices = values.cpu(), indices.cpu()
    expected = torch.topk(x, k, largest=largest).values
    torch.testing.assert_close(values, expected, equal_nan=True, atol=0, rtol=0)
    torch.testing.assert_close(
        values, x.gather(-1, indices), equal_nan=True, atol=0, rtol=0
    )
    assert (indices.sort().values.diff() > 0).all()


@pytest.mark.topk
@pytest.mark.skipif(flag_gems.vendor_name != "kunlunxin", reason="XPU compaction")
@pytest.mark.parametrize("rows, width", [(2, 128), (87, 8193)])
def test_topk_spaced_winners(rows, width):
    # Rejected lanes repeat the previous winner's prefix count. Exercise the
    # compaction boundary and a larger grid that reuses scratch mid-row.
    x = torch.arange(rows * width, dtype=torch.float32).reshape(rows, width)
    x[:, ::4] += width
    values, indices = flag_gems.topk(x.to(flag_gems.device), 32)
    expected = torch.topk(x, 32)
    torch.testing.assert_close(values.cpu(), expected.values, atol=0, rtol=0)
    torch.testing.assert_close(indices.cpu(), expected.indices)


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
    flag_gems.vendor_name not in ("nvidia", "kunlunxin"),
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
def test_topk_radix_tle_config_uses_large_fp32_shape_heuristic():
    topk_op = import_module("flag_gems.ops.topk")

    assert topk_op._get_topk_radix_tle_config(torch.float32, 32768, 256, 256) == (
        1024,
        8,
        8,
    )
    assert topk_op._get_topk_radix_tle_config(torch.float16, 32768, 256, 256) == (
        512,
        4,
        4,
    )
    assert topk_op._get_topk_radix_tle_config(torch.float32, 8192, 128, 128) == (
        512,
        4,
        4,
    )
    assert topk_op._get_topk_radix_tle_config(torch.float32, 32768, 512, 512) == (
        512,
        4,
        4,
    )
    assert topk_op._get_topk_radix_tle_config(torch.float32, 32768, 129, 256) == (
        512,
        4,
        4,
    )


@pytest.mark.topk
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_topk_radix_tle_large_fp32_k256_correctness():
    topk_op = import_module("flag_gems.ops.topk")
    if not topk_op.HAS_TLE:
        pytest.skip("TLE topk path is unavailable")

    batch_size = 2
    hiddensize = 32768
    topk = 256
    x = torch.arange(hiddensize, dtype=torch.float32, device=flag_gems.device)
    x = x.repeat(batch_size).reshape(batch_size, hiddensize)

    ref_value, ref_index = torch.topk(
        utils.to_reference(x), topk, dim=-1, largest=True, sorted=True
    )

    res_value, res_index = topk_op.topk(x, topk, dim=-1, largest=True, sorted=True)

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
@pytest.mark.skipif(
    flag_gems.vendor_name != "mthreads", reason="requires MUSA dispatch"
)
def test_mthreads_topk_aten_registration(monkeypatch):
    """The public ATen entry must reach the selected MUSA TopK implementation."""
    vendor = import_module(flag_gems.topk.__module__)
    assert vendor.__name__.endswith("_mthreads.ops.topk")
    select = vendor.select
    hits = []

    def tracked_select(*args, **kwargs):
        hits.append(True)
        return select(*args, **kwargs)

    monkeypatch.setattr(vendor, "select", tracked_select)
    host = torch.arange(32, dtype=torch.float32).reshape(2, 16)
    expected_values, expected_indices = torch.topk(host, 3, dim=-1)
    device_input = host.to(flag_gems.device)
    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=["topk"])
        assert "topk" in flag_gems.all_registered_keys()
        values, indices = torch.ops.aten.topk.default(device_input, 3, -1, True, True)
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar
    assert hits == [True]
    utils.gems_assert_equal(values, expected_values)
    utils.gems_assert_equal(indices, expected_indices)


@pytest.mark.topk
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="requires Hygon")
@pytest.mark.parametrize("rows,width", [(7, 256), (28, 20480), (56, 2049), (7, 65535)])
def test_gfx938_bf16_topk_graph(rows, width):
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx938":
        pytest.skip("requires gfx938")
    assert flag_gems.topk.__module__.endswith("_hygon.ops.topk")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.zeros((rows, width), device=flag_gems.device, dtype=torch.bfloat16)
        flag_gems.topk(x, 32)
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
            graph.replay()
            assert torch.equal(ids.cpu(), expected)
            bits = host.view(torch.int16).gather(1, expected)
            assert torch.equal(values.view(torch.int16).cpu(), bits)


_USES_PORTABLE_TOPK = flag_gems.topk.__module__ in (
    "flag_gems.ops.topk",
    "flag_gems.runtime.backend._hygon.ops.topk",
    "flag_gems.runtime.backend._nvidia.ops.topk",
)


def _assert_topk_matches_reference(x_cpu, res_val, res_idx, k, dim, largest):
    ref_val, ref_idx = torch.topk(x_cpu, k, dim=dim, largest=largest, sorted=True)
    res_val_cpu = res_val.cpu()
    res_idx_cpu = res_idx.cpu()
    assert res_val_cpu.shape == ref_val.shape
    assert res_idx_cpu.shape == ref_idx.shape
    assert res_idx_cpu.dtype == torch.int64
    assert res_val.is_contiguous()
    assert res_idx.is_contiguous()
    torch.testing.assert_close(res_val_cpu, ref_val, rtol=0, atol=0)
    if k > 0 and x_cpu.numel() > 0:
        dim_size = x_cpu.shape[dim]
        assert bool(((res_idx_cpu >= 0) & (res_idx_cpu < dim_size)).all())
        gathered = torch.gather(x_cpu, dim, res_idx_cpu)
        torch.testing.assert_close(gathered, res_val_cpu, rtol=0, atol=0)


@pytest.mark.topk
@pytest.mark.skipif(
    not _USES_PORTABLE_TOPK,
    reason="Tests portable generic strided/arbitrary-dim topk",
)
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_topk_transposed_2d_repro(largest, dtype):
    torch.manual_seed(0)
    x_cpu = torch.randn(128, 128, dtype=torch.float32).to(dtype)
    x_dev = x_cpu.to(flag_gems.device)
    x_cpu_t = x_cpu.transpose(0, 1)
    x_dev_t = x_dev.transpose(0, 1)
    assert not x_dev_t.is_contiguous()
    assert x_dev_t.stride() == (1, 128)

    res_val, res_idx = flag_gems.topk(x_dev_t, 8, dim=-1, largest=largest, sorted=True)
    _assert_topk_matches_reference(x_cpu_t, res_val, res_idx, 8, -1, largest)

    # Issue #7829: distinct linspace values with stride (1, 2) verify exact index parity too.
    lin_cpu = (
        torch.linspace(-12, 13, 128, dtype=dtype, device="cpu")
        .reshape(2, 64)
        .t()
        .contiguous()
        .t()
    )
    lin_dev = lin_cpu.t().contiguous().to(flag_gems.device).t()
    assert lin_dev.stride() == (1, 2)
    for k in (1, 7, 64):
        v_res, i_res = flag_gems.topk(lin_dev, k, dim=-1, largest=largest, sorted=True)
        _assert_topk_matches_reference(lin_cpu, v_res, i_res, k, -1, largest)
        if dtype == torch.float32:
            _, i_ref = torch.topk(lin_cpu, k, dim=-1, largest=largest, sorted=True)
            torch.testing.assert_close(i_res.cpu(), i_ref, rtol=0, atol=0)


@pytest.mark.topk
@pytest.mark.skipif(
    not _USES_PORTABLE_TOPK,
    reason="Tests portable generic strided/arbitrary-dim topk",
)
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_topk_noncontiguous_dims_and_offsets(largest, dtype):
    # 1D sliced view with non-zero storage_offset and step > 1
    base_1d = torch.arange(220, dtype=torch.float32).sin().to(dtype)
    view_1d_cpu = base_1d[7:199:3]
    view_1d_dev = base_1d.to(flag_gems.device)[7:199:3]
    assert view_1d_dev.storage_offset() == 7
    assert view_1d_dev.stride() == (3,)
    for k in (0, 1, 9, view_1d_cpu.numel()):
        res_v, res_i = flag_gems.topk(
            view_1d_dev, k, dim=-1, largest=largest, sorted=True
        )
        _assert_topk_matches_reference(view_1d_cpu, res_v, res_i, k, -1, largest)

    # 2D sliced + transposed view across dim=0, dim=1, dim=-1
    torch.manual_seed(11)
    base_2d = torch.randn(40, 90, dtype=torch.float32).to(dtype)
    view_2d_cpu = base_2d[3:35:2, 5:77:3].transpose(0, 1)
    view_2d_dev = base_2d.to(flag_gems.device)[3:35:2, 5:77:3].transpose(0, 1)
    assert view_2d_dev.storage_offset() > 0
    assert not view_2d_dev.is_contiguous()
    for dim in (0, 1, -1):
        res_v, res_i = flag_gems.topk(
            view_2d_dev, 6, dim=dim, largest=largest, sorted=True
        )
        _assert_topk_matches_reference(view_2d_cpu, res_v, res_i, 6, dim, largest)

    # 3D permuted + sliced view across dim=0, dim=1, dim=-1
    torch.manual_seed(22)
    base_3d = torch.randn(7, 19, 13, dtype=torch.float32).to(dtype)
    view_3d_cpu = base_3d[1:6, 2:18:2, 1:12].permute(2, 0, 1)
    view_3d_dev = base_3d.to(flag_gems.device)[1:6, 2:18:2, 1:12].permute(2, 0, 1)
    assert view_3d_dev.storage_offset() > 0
    for dim in (0, 1, -1):
        res_v, res_i = flag_gems.topk(
            view_3d_dev, 4, dim=dim, largest=largest, sorted=True
        )
        _assert_topk_matches_reference(view_3d_cpu, res_v, res_i, 4, dim, largest)

    # 4D permuted + sliced view across dim=0, dim=1, dim=2, dim=-1
    torch.manual_seed(33)
    base_4d = torch.randn(4, 6, 9, 11, dtype=torch.float32).to(dtype)
    view_4d_cpu = base_4d[1:4, :, 1:8:2, 2:10].permute(2, 0, 3, 1)
    view_4d_dev = base_4d.to(flag_gems.device)[1:4, :, 1:8:2, 2:10].permute(2, 0, 3, 1)
    assert view_4d_dev.storage_offset() > 0
    for dim in (0, 1, 2, -1):
        k = min(3, view_4d_cpu.shape[dim])
        res_v, res_i = flag_gems.topk(
            view_4d_dev, k, dim=dim, largest=largest, sorted=True
        )
        _assert_topk_matches_reference(view_4d_cpu, res_v, res_i, k, dim, largest)


@pytest.mark.topk
@pytest.mark.skipif(
    not _USES_PORTABLE_TOPK,
    reason="Tests portable generic strided/arbitrary-dim topk",
)
@pytest.mark.parametrize("largest", [True, False])
def test_topk_strided_multistage_and_infinities(largest):
    # Multi-stage (>= 4096) transposed view with both small k and large k (chunk_size < k -> 2048)
    torch.manual_seed(44)
    base_large = torch.randn(4120, 4, dtype=torch.float32)
    x_cpu = base_large[8:4116, :].transpose(0, 1)  # shape (4, 4108), stride (1, 4)
    x_dev = base_large.to(flag_gems.device)[8:4116, :].transpose(0, 1)
    assert x_dev.shape == (4, 4108)
    assert x_dev.stride() == (1, 4)
    for k in (8, 256, 1200):
        res_v, res_i = flag_gems.topk(x_dev, k, dim=-1, largest=largest, sorted=True)
        _assert_topk_matches_reference(x_cpu, res_v, res_i, k, -1, largest)

    # Multi-stage along non-last dim (dim=1) on a 3D non-contiguous view
    base_3d_large = torch.randn(2, 4105, 3, dtype=torch.float32)
    res_v, res_i = flag_gems.topk(
        base_3d_large.to(flag_gems.device), 16, dim=1, largest=largest, sorted=True
    )
    _assert_topk_matches_reference(base_3d_large, res_v, res_i, 16, 1, largest)

    # Non-power-of-two strided view containing +/-inf values (padding-index safety)
    fill = float("-inf") if largest else float("inf")
    inf_base = torch.full((100, 3), fill, dtype=torch.float32)
    inf_base[0, :] = 0.3
    inf_base[1, :] = 2.0
    inf_base[2, :] = 1.0
    inf_base[3, :] = float("inf") if largest else float("-inf")
    inf_cpu = inf_base.transpose(0, 1)  # shape (3, 100), stride (1, 3)
    inf_dev = inf_base.to(flag_gems.device).transpose(0, 1)
    res_v, res_i = flag_gems.topk(inf_dev, 100, dim=-1, largest=largest, sorted=True)
    _assert_topk_matches_reference(inf_cpu, res_v, res_i, 100, -1, largest)
    for row in range(3):
        assert res_i[row].cpu().unique().numel() == 100
