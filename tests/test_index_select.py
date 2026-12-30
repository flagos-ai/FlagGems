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
import random
import sys
import time

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    DIM_LIST = [1]
    FLOAT_DTYPES = [torch.float32]
else:
    DIM_LIST = [0, 1]
    FLOAT_DTYPES = utils.FLOAT_DTYPES

random.seed(time.time() // 100)


@pytest.mark.index_select
@pytest.mark.skipif(flag_gems.vendor_name != "evas", reason="EVAS backend")
def test_evas_index_select_long_row_grid(monkeypatch):
    x = torch.arange(7 * 32).reshape(7, 32)
    idx = torch.arange(65537) % 7
    backend = sys.modules[flag_gems.index_select.__module__]
    original = backend.launch_contiguous_index_select
    used_fast_path = False

    def track_path(*args, **kwargs):
        nonlocal used_fast_path
        result = original(*args, **kwargs)
        used_fast_path = result is True
        return result

    monkeypatch.setattr(backend, "launch_contiguous_index_select", track_path)
    actual = flag_gems.index_select(x.to(flag_gems.device), 0, idx.to(flag_gems.device))
    utils.gems_assert_equal(actual, x.index_select(0, idx))
    assert used_fast_path


@pytest.mark.index_select
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dim", DIM_LIST)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_index_select(shape, dim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    index_size = inp.size(dim)

    index = utils.random_indices(index_size, [math.floor(index_size * 0.8)])

    ref_inp = utils.to_reference(inp)
    ref_index = utils.to_reference(index)
    ref_out = torch.index_select(ref_inp, dim, ref_index)
    res_out = flag_gems.index_select(inp, dim, index)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.index_select
@pytest.mark.parametrize("shape", [(8, 4), (32, 8, 128)])
@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_index_select_non_contiguous_index(shape, dim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    # Every other element of a longer random index: a valid stride-2 view that
    # still refers to the full index values.
    index = utils.random_indices(shape[dim], [shape[dim] * 2])[::2]
    assert index.stride(0) == 2

    ref_inp = utils.to_reference(inp)
    ref_index = utils.to_reference(index)
    ref_out = torch.index_select(ref_inp, dim, ref_index)
    res_out = flag_gems.index_select(inp, dim, index)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.index_select
@pytest.mark.parametrize(
    "shape,strided,dim,indices",
    [
        ((8, 16), True, 1, []),
        ((4, 8), False, 0, []),
        ((4, 8), False, -1, []),
        ((2, 4, 8), False, 1, []),
        ((4, 0), False, 1, []),
        ((0, 8), False, 1, [0, 1]),
        ((4, 0), False, 0, [0, 1]),
    ],
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_index_select_empty_index_and_empty_input(
    monkeypatch, shape, strided, dim, indices, dtype
):
    mod_globals = flag_gems.index_select.__globals__

    class _NoLaunch:
        def __getitem__(self, grid):
            pytest.fail(f"empty index_select unexpectedly launched kernel grid {grid}")

    if "index_select_kernel" in mod_globals:
        monkeypatch.setitem(mod_globals, "index_select_kernel", _NoLaunch())
    if "index_select_2d_opt_kernel" in mod_globals:
        monkeypatch.setitem(mod_globals, "index_select_2d_opt_kernel", _NoLaunch())
    if "index_select_tv_kernel" in mod_globals:
        monkeypatch.setitem(mod_globals, "index_select_tv_kernel", _NoLaunch())

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if strided:
        inp = inp[::2, ::2]
    index = torch.tensor(indices, dtype=torch.int64, device=flag_gems.device)

    ref_out = torch.index_select(
        utils.to_reference(inp), dim, utils.to_reference(index)
    )
    res_out = flag_gems.index_select(inp, dim, index)

    assert res_out.shape == ref_out.shape
    assert res_out.stride() == ref_out.stride()
    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.index_select
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX dispatch")
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.int32, torch.int64]
)
@pytest.mark.parametrize(
    "shape,dim,n", [((16, 32), 0, 17), ((4, 19), -1, 5), ((3, 4, 7), 1, 9)]
)
def test_index_select_does_not_iterate_indices(monkeypatch, dtype, shape, dim, n):
    x = torch.arange(math.prod(shape), device=flag_gems.device).reshape(shape).to(dtype)
    idx = torch.arange(n, device=flag_gems.device, dtype=torch.int64) % shape[dim]
    expected = torch.index_select(utils.to_reference(x), dim, utils.to_reference(idx))
    old_iter = torch.Tensor.__iter__

    def checked_iter(self):
        if self is idx:
            raise AssertionError("index_select must not unbind device indices on host")
        return old_iter(self)

    monkeypatch.setattr(torch.Tensor, "__iter__", checked_iter)
    actual = flag_gems.index_select(x, dim, idx)
    utils.gems_assert_equal(actual, expected)


@pytest.mark.index_select
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX graph regression")
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_scalar_index_and_dynamic_graph(index_dtype):
    x = torch.arange(128, device=flag_gems.device, dtype=torch.float32).reshape(16, 8)
    scalar = torch.tensor(7, device=flag_gems.device, dtype=index_dtype)
    utils.gems_assert_equal(
        flag_gems.index_select(x, 0, scalar), utils.to_reference(x)[7:8]
    )
    idx = torch.tensor([2, 7, 12], device=flag_gems.device, dtype=index_dtype)
    for _ in range(3):
        flag_gems.index_select(x, 0, idx)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = flag_gems.index_select(x, 0, idx)
    idx.copy_(torch.tensor([1, 6, 15], device=flag_gems.device, dtype=index_dtype))
    x.add_(3)
    graph.replay()
    utils.gems_assert_equal(
        out, torch.index_select(utils.to_reference(x), 0, utils.to_reference(idx))
    )


@pytest.mark.index_select
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend index_select fast path"
)
@pytest.mark.parametrize("width", [32, 64, 96, 512, 1024, 5120])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_index_select_ascend_trace_rows(width, dtype):
    x = torch.randn((263, 1, width), device=flag_gems.device, dtype=dtype)
    ids = torch.arange(259, device=x.device, dtype=torch.int32)
    # Non-zero storage offset, duplicate rows, a tail tile and a negative dim.
    ids[1] = ids[-1]
    for index in (ids[1:], ids[1::2], ids[3]):
        expected = torch.index_select(
            utils.to_reference(x), -3, utils.to_reference(index)
        )
        utils.gems_assert_equal(flag_gems.index_select(x, -3, index), expected)


@pytest.mark.index_select
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend vector gather")
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("length", [127, 4097])
def test_index_select_ascend_trace_vector(dtype, length):
    x = torch.arange(length, device=flag_gems.device, dtype=dtype).reshape(1, -1)
    # Exercise low bits beyond fp32 precision and NaN payloads as raw words.
    x[0, :4] = torch.tensor(
        [2**24 + 1, -(2**31), 0x7FC00001, -1], dtype=dtype, device=x.device
    )
    ids = torch.randint(length, (1031,), device=x.device)
    ids[:4] = torch.arange(4, device=x.device)
    utils.gems_assert_equal(
        flag_gems.index_select(x, 1, ids),
        torch.index_select(utils.to_reference(x), 1, utils.to_reference(ids)),
    )


@pytest.mark.index_select
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend short row gather")
def test_index_select_ascend_trace_short():
    x = torch.arange(4 * 33, dtype=torch.int32, device=flag_gems.device).reshape(4, 33)
    ids = torch.tensor([3, 2, 0, 0], device=x.device)
    utils.gems_assert_equal(
        flag_gems.index_select(x, 0, ids),
        torch.index_select(utils.to_reference(x), 0, utils.to_reference(ids)),
    )


@pytest.mark.index_select
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend grid stride")
def test_index_select_ascend_trace_grid_stride():
    # Both dispatches visit multiple tiles per core and end in a partial tile.
    x = torch.randn((257, 64), device=flag_gems.device, dtype=torch.bfloat16)
    v = torch.arange(257, device=x.device, dtype=torch.int32)
    ids = torch.randint(257, (32771,), device=x.device)
    for src in (x, v):
        utils.gems_assert_equal(
            flag_gems.index_select(src, 0, ids),
            torch.index_select(utils.to_reference(src), 0, utils.to_reference(ids)),
        )
