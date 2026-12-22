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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from .test_scatter import INPUT_SHAPES, SOURCE_SHAPES


@pytest.mark.scatter_reduce
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issue #10192: No specialized impl yet",
)
@pytest.mark.parametrize("src_shape", SOURCE_SHAPES)
@pytest.mark.parametrize("inp_shape", INPUT_SHAPES)
@pytest.mark.parametrize("dim", [0, 1, 2])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
def test_scatter_reduce_add(src_shape, inp_shape, dim, dtype):
    utils.init_seed(0)

    inp = torch.randn(inp_shape, dtype=dtype, device=flag_gems.device)
    src = torch.randn(src_shape, dtype=dtype, device=flag_gems.device)
    size_dim = min(src_shape[dim], inp_shape[dim])

    index_shape = [
        random.randint(1, min(src_shape[0], inp_shape[0])),
        random.randint(1, min(src_shape[1], inp_shape[1])),
        random.randint(1, min(src_shape[2], inp_shape[2])),
    ]
    index = torch.empty(tuple(index_shape), dtype=torch.long, device=flag_gems.device)

    m, n, o = index_shape

    index_size_dim = index_shape[dim]
    # make unique indices
    for i in range(1 if dim == 0 else m):
        for j in range(1 if dim == 1 else n):
            for k in range(1 if dim == 2 else o):
                ii = [i, j, k]
                ii[dim] = slice(0, index.size(dim) + 1)
                index[tuple(ii)] = torch.randperm(size_dim)[0:index_size_dim]

    ref_inp = utils.to_reference(inp, upcast=True)
    ref_index = utils.to_reference(index)
    ref_src = utils.to_reference(src, upcast=True)
    ref_out = torch.scatter(ref_inp, dim, ref_index, ref_src, reduce="add")
    res_out = flag_gems.scatter(inp, dim, index, src, reduce="add")

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.scatter_reduce
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issue #10192: No specialized impl yet",
)
@pytest.mark.parametrize("src_shape", SOURCE_SHAPES)
@pytest.mark.parametrize("inp_shape", INPUT_SHAPES)
@pytest.mark.parametrize("dim", [0, 1, 2])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
def test_scatter_reduce_multiply(src_shape, inp_shape, dim, dtype):
    inp = torch.randn(inp_shape, dtype=dtype, device=flag_gems.device)
    src = torch.randn(src_shape, dtype=dtype, device=flag_gems.device)
    size_dim = min(src_shape[dim], inp_shape[dim])

    index_shape = [
        random.randint(1, min(src_shape[0], inp_shape[0])),
        random.randint(1, min(src_shape[1], inp_shape[1])),
        random.randint(1, min(src_shape[2], inp_shape[2])),
    ]
    index = torch.empty(tuple(index_shape), dtype=torch.long, device=flag_gems.device)

    m, n, o = index_shape

    index_size_dim = index_shape[dim]
    # make unique indices
    for i in range(1 if dim == 0 else m):
        for j in range(1 if dim == 1 else n):
            for k in range(1 if dim == 2 else o):
                ii = [i, j, k]
                ii[dim] = slice(0, index.size(dim) + 1)
                index[tuple(ii)] = torch.randperm(size_dim)[0:index_size_dim]

    ref_inp = utils.to_reference(inp)
    ref_index = utils.to_reference(index)
    ref_src = utils.to_reference(src)
    ref_out = torch.scatter(ref_inp, dim, ref_index, ref_src, reduce="multiply")
    res_out = flag_gems.scatter(inp, dim, index, src, reduce="multiply")

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.scatter_reduce_
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issue #10192: No specialized impl yet",
)
@pytest.mark.parametrize("src_shape", SOURCE_SHAPES)
@pytest.mark.parametrize("inp_shape", INPUT_SHAPES)
@pytest.mark.parametrize("dim", [0, 1, 2])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
def test_scatter_reduce_add_(src_shape, inp_shape, dim, dtype):
    utils.init_seed(0)

    inp = torch.randn(inp_shape, dtype=dtype, device=flag_gems.device)
    src = torch.randn(src_shape, dtype=dtype, device=flag_gems.device)
    size_dim = min(src_shape[dim], inp_shape[dim])

    index_shape = [
        random.randint(1, min(src_shape[0], inp_shape[0])),
        random.randint(1, min(src_shape[1], inp_shape[1])),
        random.randint(1, min(src_shape[2], inp_shape[2])),
    ]
    index = torch.empty(tuple(index_shape), dtype=torch.long, device=flag_gems.device)

    m, n, o = index_shape

    index_size_dim = index_shape[dim]

    # make unique indices
    for i in range(1 if dim == 0 else m):
        for j in range(1 if dim == 1 else n):
            for k in range(1 if dim == 2 else o):
                ii = [i, j, k]
                ii[dim] = slice(0, index.size(dim) + 1)
                index[tuple(ii)] = torch.randperm(size_dim)[0:index_size_dim]

    ref_inp = utils.to_reference(inp, upcast=True)
    ref_index = utils.to_reference(index)
    ref_src = utils.to_reference(src, upcast=True)
    ref_out = ref_inp.clone().scatter_(dim, ref_index, ref_src, reduce="add")
    res_out = flag_gems.scatter_(inp.clone(), dim, index, src, reduce="add")

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.scatter_reduce_
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issue #10192: No specialized impl yet",
)
@pytest.mark.parametrize("src_shape", SOURCE_SHAPES)
@pytest.mark.parametrize("inp_shape", INPUT_SHAPES)
@pytest.mark.parametrize("dim", [0, 1, 2])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
def test_scatter_reduce_multiply_(src_shape, inp_shape, dim, dtype):
    inp = torch.randn(inp_shape, dtype=dtype, device=flag_gems.device)
    src = torch.randn(src_shape, dtype=dtype, device=flag_gems.device)
    size_dim = min(src_shape[dim], inp_shape[dim])

    index_shape = [
        random.randint(1, min(src_shape[0], inp_shape[0])),
        random.randint(1, min(src_shape[1], inp_shape[1])),
        random.randint(1, min(src_shape[2], inp_shape[2])),
    ]
    index = torch.empty(tuple(index_shape), dtype=torch.long, device=flag_gems.device)

    m, n, o = index_shape

    index_size_dim = index_shape[dim]
    # make unique indices
    for i in range(1 if dim == 0 else m):
        for j in range(1 if dim == 1 else n):
            for k in range(1 if dim == 2 else o):
                ii = [i, j, k]
                ii[dim] = slice(0, index.size(dim) + 1)
                index[tuple(ii)] = torch.randperm(size_dim)[0:index_size_dim]

    ref_inp = utils.to_reference(inp)
    ref_index = utils.to_reference(index)
    ref_src = utils.to_reference(src)
    ref_out = ref_inp.clone().scatter_(dim, ref_index, ref_src, reduce="multiply")
    res_out = flag_gems.scatter_(inp.clone(), dim, index, src, reduce="multiply")

    utils.gems_assert_close(res_out, ref_out, dtype)


def _dispatch_scatter_reduce_inputs(dtype):
    """Repeated-index input for the direct/registered dispatch tests."""
    utils.init_seed(0)
    inp = torch.randn((2, 8192), dtype=dtype, device=flag_gems.device)
    src = torch.randn((2, 8192), dtype=dtype, device=flag_gems.device)
    # Duplicate every index so the reduction sees repeated indices at a
    # scatter dimension of 8192.
    index = torch.randint(
        0, 8192, (2, 4096), dtype=torch.long, device=flag_gems.device
    ).repeat_interleave(2, dim=1)
    return inp, index, src


def _make_scatter_reduce_reference(inp, dim, index, src, reduce, inplace):
    upcast = reduce == "add"
    ref_inp = utils.to_reference(inp, upcast=upcast)
    ref_index = utils.to_reference(index)
    ref_src = utils.to_reference(src, upcast=upcast)
    if inplace:
        return ref_inp.clone().scatter_(dim, ref_index, ref_src, reduce=reduce)
    return torch.scatter(ref_inp, dim, ref_index, ref_src, reduce=reduce)


def _assert_scatter_reduce_dispatch_parity(
    inp, dim, index, src, reduce, dtype, inplace, monkeypatch
):
    # Compute the reference before any FlagGems registration is active.
    reference = _make_scatter_reduce_reference(inp, dim, index, src, reduce, inplace)

    # Direct call with no registrar active.
    if inplace:
        direct_inp = inp.clone()
        direct_out = flag_gems.scatter_(direct_inp, dim, index, src, reduce=reduce)
        assert direct_out.data_ptr() == direct_inp.data_ptr()
    else:
        direct_out = flag_gems.scatter(inp, dim, index, src, reduce=reduce)

    # Scoped ATen dispatch must reach the same FlagGems reduction. The wrappers
    # are resolved when only_enable registers, and record which entry ran.
    calls = []
    scatter_impl = flag_gems.scatter
    scatter__impl = flag_gems.scatter_

    def counting_scatter(*args, **kwargs):
        calls.append("scatter")
        return scatter_impl(*args, **kwargs)

    def counting_scatter_(*args, **kwargs):
        calls.append("scatter_")
        return scatter__impl(*args, **kwargs)

    monkeypatch.setattr(flag_gems, "scatter", counting_scatter)
    monkeypatch.setattr(flag_gems, "scatter_", counting_scatter_)

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["scatter", "scatter_"])
        if inplace:
            registered_inp = inp.clone()
            registered_out = registered_inp.scatter_(dim, index, src, reduce=reduce)
            assert registered_out.data_ptr() == registered_inp.data_ptr()
        else:
            registered_out = torch.scatter(inp, dim, index, src, reduce=reduce)
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    expected_call = "scatter_" if inplace else "scatter"
    assert calls == [expected_call]

    utils.gems_assert_close(direct_out, reference, dtype)
    utils.gems_assert_close(registered_out, reference, dtype)
    utils.gems_assert_close(registered_out, direct_out.to(reference.device), dtype)


@pytest.mark.scatter_reduce
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="Kunlunxin scatter reduce direct/registered dispatch regression",
)
@pytest.mark.parametrize("reduce", ["add", "multiply"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_scatter_reduce_direct_and_registered_dispatch(reduce, dtype, monkeypatch):
    inp, index, src = _dispatch_scatter_reduce_inputs(dtype)
    _assert_scatter_reduce_dispatch_parity(
        inp, 1, index, src, reduce, dtype, inplace=False, monkeypatch=monkeypatch
    )


@pytest.mark.scatter_reduce_
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="Kunlunxin scatter reduce direct/registered dispatch regression",
)
@pytest.mark.parametrize("reduce", ["add", "multiply"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_scatter_reduce_direct_and_registered_dispatch_(reduce, dtype, monkeypatch):
    inp, index, src = _dispatch_scatter_reduce_inputs(dtype)
    _assert_scatter_reduce_dispatch_parity(
        inp, 1, index, src, reduce, dtype, inplace=True, monkeypatch=monkeypatch
    )
