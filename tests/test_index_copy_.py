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

import pytest
import torch

import flag_gems

from .accuracy_utils import gems_assert_close, gems_assert_equal, to_reference
from .conftest import QUICK_MODE

DIM_LIST = [1] if QUICK_MODE else [0, 1]
INDEX_COPY_SHAPES = [(2, 32)] if QUICK_MODE else [(1, 2), (4096, 256), (200, 40999, 3)]


@pytest.mark.index_copy
@pytest.mark.parametrize("shape", INDEX_COPY_SHAPES)
@pytest.mark.parametrize("dim", DIM_LIST)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_index_copy(shape, dim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    src_shape = list(inp.shape)
    index_len = src_shape[dim]
    index = torch.randperm(index_len, device=flag_gems.device)
    src_shape[dim] = index_len
    src = torch.randn(src_shape, dtype=dtype, device=flag_gems.device)
    ref_inp = to_reference(inp)
    ref_src = to_reference(src)
    ref_index = to_reference(index)
    ref_out = torch.index_copy(ref_inp, dim, ref_index, ref_src)
    res_out = flag_gems.index_copy(inp, dim, index, src)
    gems_assert_close(res_out, ref_out, dtype=dtype, reduce_dim=dim)


@pytest.mark.index_copy_
@pytest.mark.parametrize("shape", INDEX_COPY_SHAPES)
@pytest.mark.parametrize("dim", DIM_LIST)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_index_copy_(shape, dim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    src_shape = list(inp.shape)
    index_len = src_shape[dim]
    index = torch.randperm(index_len, device=flag_gems.device)
    src_shape[dim] = index_len
    src = torch.randn(src_shape, dtype=dtype, device=flag_gems.device)
    ref_inp = to_reference(inp)
    ref_src = to_reference(src)
    ref_index = to_reference(index)
    ref_inp.index_copy_(dim, ref_index, ref_src)
    flag_gems.index_copy_(inp, dim, index, src)
    gems_assert_close(inp, ref_inp, dtype=dtype, reduce_dim=dim)


@pytest.mark.index_copy
@pytest.mark.index_copy_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Exercises Ascend strided index_copy kernels",
)
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.int32]
)
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize(
    "layout,dim",
    [
        ("gdn", 0),
        ("gdn_single", 0),
        ("transpose", 1),
        ("slice", -1),
        ("source", 0),
        ("expanded_source", 0),
        ("index", 1),
        ("empty_index", 0),
        ("empty_outer", 1),
    ],
)
def test_index_copy_strides(dtype, inplace, layout, dim):
    raw_shape = (4, 3, 4096) if layout.startswith("gdn") else (6, 7, 10)
    cpu_raw = (torch.arange(math.prod(raw_shape)) % 97).reshape(raw_shape).to(dtype)
    raw = cpu_raw.to(flag_gems.device)
    initial = raw.clone()
    if layout.startswith("gdn"):
        inp = raw.transpose(1, 2)
        reference = cpu_raw.transpose(1, 2)
    elif layout in ("transpose", "empty_index"):
        inp = raw.transpose(0, 2)
        reference = cpu_raw.transpose(0, 2)
    elif layout == "slice":
        inp = raw[1:5:2, 1:6:2, 1:9:2]
        reference = cpu_raw[1:5:2, 1:6:2, 1:9:2]
    elif layout == "empty_outer":
        inp = raw[:0]
        reference = cpu_raw[:0]
    else:
        inp, reference = raw, cpu_raw

    axis = dim % inp.ndim
    positions = [] if layout == "empty_index" else [1, inp.shape[axis] - 1]
    if layout == "gdn_single":
        positions = [1]
    cpu_index = torch.tensor(positions, dtype=torch.int64)
    if layout == "index":
        index_storage = torch.zeros(4, dtype=torch.int64, device=flag_gems.device)
        index = index_storage[::2]
        index.copy_(cpu_index)
    else:
        index = cpu_index.to(flag_gems.device)
    source_shape = list(inp.shape)
    source_shape[axis] = len(positions)
    cpu_source = (
        (-(torch.arange(math.prod(source_shape)) % 89 + 1))
        .reshape(source_shape)
        .to(dtype)
    )
    if layout in ("slice", "source"):
        source_storage = torch.empty(
            (*source_shape[:-1], 2 * source_shape[-1] + 1),
            dtype=dtype,
            device=flag_gems.device,
        )
        source = source_storage[..., 1::2]
        source.copy_(cpu_source)
    elif layout == "expanded_source":
        cpu_source = cpu_source[:1].expand(source_shape)
        source = cpu_source[:1].to(flag_gems.device).expand(source_shape)
    else:
        source = cpu_source.to(flag_gems.device)
    # Independent CPU reference, including all untouched backing-storage lanes.
    reference.index_copy_(dim, cpu_index, cpu_source)
    if inplace:
        actual = flag_gems.index_copy_(inp, dim, index, source)
        assert actual is inp
        gems_assert_equal(raw.cpu(), cpu_raw)
    else:
        actual = flag_gems.index_copy(inp, dim, index, source)
        assert not torch._C._is_alias_of(actual, inp)
        gems_assert_equal(raw.cpu(), initial.cpu())
    gems_assert_equal(actual.cpu(), reference)


@pytest.mark.index_copy
@pytest.mark.index_copy_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Requires Ascend NPUGraph capture and replay",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("layout", ["transpose", "slice"])
def test_index_copy_strided_graph(dtype, inplace, index_dtype, layout):
    shape = (6, 3, 257) if layout == "transpose" else (6, 7, 10)
    cpu_initial = (torch.arange(math.prod(shape)) % 97).reshape(shape).to(dtype)
    raw = cpu_initial.to(flag_gems.device)
    initial = raw.clone()

    def make_view(tensor):
        if layout == "transpose":
            return tensor[1:5].transpose(1, 2)
        return tensor[1:5:2, 1:6:2, 1:9:2]

    inp = make_view(raw)
    dim = 0
    source_shape = list(inp.shape)
    source_shape[dim] = 1
    cpu_source = (
        (torch.arange(math.prod(source_shape)) % 89).reshape(source_shape).to(dtype)
    )
    source_storage = torch.empty(
        (*source_shape[:-1], 2 * source_shape[-1] + 1), dtype=dtype, device=inp.device
    )
    source = source_storage[..., 1::2]
    source.copy_(cpu_source)
    index_storage = torch.tensor([0, 99], dtype=index_dtype, device=inp.device)
    index = index_storage[::2]

    def invoke():
        if inplace:
            return flag_gems.index_copy_(inp, dim, index, source)
        return flag_gems.index_copy(inp, dim, index, source)

    invoke()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = invoke()
    assert torch._C._is_alias_of(actual, inp) == inplace
    for position, value in ((inp.size(dim) - 1, -2), (0, -7)):
        raw.copy_(initial)
        source.fill_(value)
        index.fill_(position)
        if not inplace:
            actual.fill_(-123)
        reference_raw = cpu_initial.clone()
        reference = make_view(reference_raw)
        reference.index_copy_(
            dim, torch.tensor([position]), torch.full_like(cpu_source, value)
        )
        graph.replay()
        torch.npu.synchronize()
        gems_assert_equal(actual.cpu(), reference)
        gems_assert_equal(raw.cpu(), reference_raw if inplace else cpu_initial)


@pytest.mark.index_copy_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend index validation")
@pytest.mark.parametrize("bad_index", [-1, 3])
@pytest.mark.parametrize("strided", [False, True])
def test_index_copy_out_of_range_leaves_input_unchanged(bad_index, strided):
    device = flag_gems.device
    dst = torch.zeros((3, 4), device=device)
    src = torch.ones((2, 4), device=device)
    if strided:
        dst, src = dst.t().contiguous().t(), src.t().contiguous().t()
    original = dst.clone()
    index = torch.tensor([0, bad_index], device=device)
    with pytest.raises(IndexError, match="index out of range"):
        flag_gems.index_copy_(dst, 0, index, src)
    gems_assert_equal(dst.cpu(), original.cpu())


def _cache_planes(raw, layout):
    if layout == "dense":
        return [
            raw[:48].view(4, 12),
            raw[48:176].view(4, 32),
            raw[176:].view(4, 32),
        ]
    if layout == "overlapping":
        return [raw[:, :3], raw[:, 2:]]
    return [raw]


def _cache_backing(layout, device):
    if layout == "dense":
        return (
            torch.arange(304, dtype=torch.int32, device=device)
            .remainder(251)
            .to(torch.uint8)
        )
    return torch.arange(20, dtype=torch.int32, device=device).view(4, 5)


@pytest.mark.index_copy_
@pytest.mark.parametrize(
    "layout",
    [
        "plain",
        "dense",
        pytest.param(
            "overlapping",
            marks=pytest.mark.skipif(
                flag_gems.vendor_name != "ascend",
                reason="Overlapping cache planes exercise the Ascend TensorView path",
            ),
        ),
    ],
)
def test_index_copy_int32_dim0_views(layout):
    inp = _cache_backing(layout, flag_gems.device)
    ref_inp = _cache_backing(layout, "cpu")
    planes = [plane.view(torch.int32) for plane in _cache_planes(inp, layout)]
    ref_planes = [plane.view(torch.int32) for plane in _cache_planes(ref_inp, layout)]
    index = torch.tensor([1, 2], dtype=torch.long, device=flag_gems.device)
    ref_index = index.cpu()
    snapshots = [plane[[0, 1]].clone() for plane in planes]
    ref_snapshots = [plane[[0, 1]].clone() for plane in ref_planes]

    for plane, snapshot in zip(ref_planes, ref_snapshots):
        plane.index_copy_(0, ref_index, snapshot)
    for plane, snapshot in zip(planes, snapshots):
        result = flag_gems.index_copy_(plane, 0, index, snapshot)
        assert result is plane

    torch.testing.assert_close(inp.cpu(), ref_inp, rtol=0, atol=0)


_STRIDED_INDEX_COPY_MODULES = (
    "flag_gems.ops.index_copy_",
    "flag_gems.runtime.backend._hygon.ops.index_copy_",
    "flag_gems.runtime.backend._ascend.ops.index_copy_",
)


@pytest.mark.index_copy
@pytest.mark.index_copy_
@pytest.mark.skipif(
    flag_gems.index_copy_.__module__ not in _STRIDED_INDEX_COPY_MODULES,
    reason="Tests generic, Hygon, and Ascend strided index_copy addressing",
)
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_index_copy_noncontiguous_4d_kv_cache(inplace, dtype):
    """Regression test for 4D KV-cache StaticLayer update with transposed K/V src."""
    inp = torch.zeros((2, 4, 32, 16), dtype=dtype, device=flag_gems.device)
    raw_src = torch.randn((2, 12, 4, 16), dtype=dtype, device=flag_gems.device)
    src = raw_src.transpose(1, 2)  # shape (2, 4, 12, 16), non-contiguous
    index = torch.arange(12, dtype=torch.long, device=flag_gems.device)

    ref_inp = to_reference(inp.clone())
    ref_src = to_reference(src)
    ref_index = to_reference(index)

    if inplace:
        ref_inp.index_copy_(2, ref_index, ref_src)
        flag_gems.index_copy_(inp, 2, index, src)
        gems_assert_close(inp, ref_inp, dtype=dtype, reduce_dim=2)
    else:
        ref_out = torch.index_copy(ref_inp, 2, ref_index, ref_src)
        res_out = flag_gems.index_copy(inp, 2, index, src)
        gems_assert_close(res_out, ref_out, dtype=dtype, reduce_dim=2)


@pytest.mark.index_copy
@pytest.mark.index_copy_
@pytest.mark.skipif(
    flag_gems.index_copy_.__module__ not in _STRIDED_INDEX_COPY_MODULES,
    reason="Tests generic, Hygon, and Ascend strided index_copy addressing",
)
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("dim", [0, 1, 2, 3])
def test_index_copy_strided_inp_src_index(inplace, dim):
    """Verify non-contiguous inp, non-contiguous src, and strided index across 4D dims."""
    base_inp = torch.randn((4, 8, 6, 10), dtype=torch.float32, device=flag_gems.device)
    inp = base_inp.transpose(1, 2)  # shape (4, 6, 8, 10), non-contiguous
    src_shape = list(inp.shape)
    src_shape[dim] = max(1, src_shape[dim] // 2)
    # Build non-contiguous src by permuting a contiguous buffer
    perm_src = torch.randn(
        (src_shape[0], src_shape[2], src_shape[1], src_shape[3]),
        dtype=torch.float32,
        device=flag_gems.device,
    ).transpose(1, 2)
    full_idx = torch.randperm(inp.shape[dim], device=flag_gems.device)
    index = full_idx[::2][: src_shape[dim]]  # strided index (stride=2)

    ref_inp = to_reference(inp.clone())
    ref_src = to_reference(perm_src)
    ref_index = to_reference(index)

    if inplace:
        ref_inp.index_copy_(dim, ref_index, ref_src)
        flag_gems.index_copy_(inp, dim, index, perm_src)
        gems_assert_close(inp, ref_inp, dtype=torch.float32, reduce_dim=dim)
    else:
        ref_out = torch.index_copy(ref_inp, dim, ref_index, ref_src)
        res_out = flag_gems.index_copy(inp, dim, index, perm_src)
        gems_assert_close(res_out, ref_out, dtype=torch.float32, reduce_dim=dim)


@pytest.mark.index_copy
@pytest.mark.index_copy_
@pytest.mark.skipif(
    flag_gems.index_copy_.__module__ not in _STRIDED_INDEX_COPY_MODULES,
    reason="Tests generic, Hygon, and Ascend strided index_copy addressing",
)
@pytest.mark.parametrize("inplace", [False, True])
def test_index_copy_1d_strided(inplace):
    """Verify 1D non-contiguous src, inp, and index (covers Hygon 1D kernel)."""
    inp_buf = torch.randn(20, dtype=torch.float32, device=flag_gems.device)
    inp = inp_buf[::2]  # shape (10,), stride 2
    src_buf = torch.randn(10, dtype=torch.float32, device=flag_gems.device)
    src = src_buf[::2]  # shape (5,), stride 2
    idx_buf = torch.randperm(10, device=flag_gems.device)
    index = idx_buf[::2]  # shape (5,), stride 2

    ref_inp = to_reference(inp.clone())
    ref_src = to_reference(src)
    ref_index = to_reference(index)

    if inplace:
        ref_inp.index_copy_(0, ref_index, ref_src)
        flag_gems.index_copy_(inp, 0, index, src)
        gems_assert_close(inp, ref_inp, dtype=torch.float32, reduce_dim=0)
    else:
        ref_out = torch.index_copy(ref_inp, 0, ref_index, ref_src)
        res_out = flag_gems.index_copy(inp, 0, index, src)
        gems_assert_close(res_out, ref_out, dtype=torch.float32, reduce_dim=0)
