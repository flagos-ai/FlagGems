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

from .accuracy_utils import gems_assert_close, to_reference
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
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
def test_index_copy_duplicate_indices(dtype):
    # CPU ATen applies the copies in order, so a repeated index
    # means the LAST source position wins — the kernel must match that instead
    # of racing the duplicate writers
    inp = torch.randn(2, 2, 8, 4, dtype=dtype, device=flag_gems.device)
    src = torch.randn(2, 2, 2, 4, dtype=dtype, device=flag_gems.device)
    index = torch.tensor([1, 1], device=flag_gems.device, dtype=torch.int64)
    # ATen CUDA index_copy is itself nondeterministic on a repeated index, so
    # the reference is computed on the CPU, where the copies apply in order
    ref_out = torch.index_copy(inp.cpu(), 2, index.cpu(), src.cpu())
    res_out = flag_gems.index_copy(inp, 2, index, src)
    gems_assert_close(res_out.cpu(), ref_out, dtype=dtype, reduce_dim=2)


@pytest.mark.index_copy_
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
def test_index_copy__duplicate_indices(dtype):
    # in-place variant with a TRIPLE duplicate: the marked row is
    # the last writer, so it must be the one that survives
    inp = torch.randn(4, 6, dtype=dtype, device=flag_gems.device)
    src = torch.zeros(3, 6, dtype=dtype, device=flag_gems.device)
    src[2] = 5.0
    index = torch.tensor([2, 2, 2], device=flag_gems.device, dtype=torch.int64)

    ref_inp = inp.clone().cpu()
    ref_out = ref_inp.index_copy_(0, index.cpu(), src.cpu())

    res_out = flag_gems.index_copy_(inp.clone(), 0, index, src)
    gems_assert_close(res_out.cpu(), ref_out, dtype=dtype, reduce_dim=0)
    gems_assert_close(
        res_out[2].cpu(), torch.full_like(res_out[2].cpu(), 5.0), dtype=dtype
    )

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
