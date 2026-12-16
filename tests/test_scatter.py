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
from contextlib import contextmanager

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    SOURCE_SHAPES = [(32, 8, 4)]
    INPUT_SHAPES = [(64, 16, 8)]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    SOURCE_SHAPES = [(128, 16, 4), (256, 32, 8)]
    INPUT_SHAPES = [(512, 128, 32), (1024, 64, 16)]

random.seed(time.time() // 100)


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


@pytest.mark.scatter_src
@pytest.mark.parametrize("src_shape", SOURCE_SHAPES)
@pytest.mark.parametrize("inp_shape", INPUT_SHAPES)
@pytest.mark.parametrize("dim", [0, 1, 2])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_scatter_src(src_shape, inp_shape, dim, dtype):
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
    ref_out = torch.scatter(ref_inp, dim, ref_index, ref_src)
    res_out = flag_gems.scatter(inp, dim, index, src)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.scatter_add_
@pytest.mark.parametrize("src_shape", SOURCE_SHAPES)
@pytest.mark.parametrize("inp_shape", INPUT_SHAPES)
@pytest.mark.parametrize("dim", [0, 1, 2])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
def test_scatter_add_(src_shape, inp_shape, dim, dtype):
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
    ref_out = ref_inp.scatter_add_(dim, ref_index, ref_src)
    res_out = flag_gems.scatter_add_(inp, dim, index, src)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.scatter_add_
@pytest.mark.parametrize(
    "layout",
    [
        "broadcast_index",
        "index_row_slice",
        "index_col_slice",
        "index_transpose",
        "src_row_slice",
        "src_col_slice",
        "out_row_slice",
        "out_col_slice",
    ],
)
@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
def test_scatter_add_2d_noncontiguous(layout, dim, dtype):
    rows, cols, nodes = 64, 24, 32
    index_shape = (rows, cols)
    inp_shape = (nodes, cols) if dim == 0 else (rows, nodes)

    index = torch.arange(rows * cols, device=flag_gems.device).reshape(index_shape)
    index = index % nodes
    src = torch.ones(index_shape, dtype=dtype, device=flag_gems.device)
    inp = torch.zeros(inp_shape, dtype=dtype, device=flag_gems.device)
    untouched = None

    if layout == "broadcast_index":
        if dim == 0:
            index = (torch.arange(rows, device=flag_gems.device) % nodes).view(rows, 1)
        else:
            index = (torch.arange(cols, device=flag_gems.device) % nodes).view(1, cols)
        index = index.expand(index_shape)
    elif layout == "index_row_slice":
        index = torch.arange(rows * 2 * cols, device=flag_gems.device)
        index = (index.reshape(rows * 2, cols) % nodes)[::2, :]
    elif layout == "index_col_slice":
        index = torch.arange(rows * cols * 2, device=flag_gems.device)
        index = (index.reshape(rows, cols * 2) % nodes)[:, ::2]
    elif layout == "index_transpose":
        index = torch.arange(cols * rows, device=flag_gems.device)
        index = (index.reshape(cols, rows) % nodes).transpose(0, 1)
    elif layout == "src_row_slice":
        src = torch.ones((rows * 2, cols), dtype=dtype, device=flag_gems.device)[::2, :]
    elif layout == "src_col_slice":
        src = torch.ones((rows, cols * 2), dtype=dtype, device=flag_gems.device)[:, ::2]
    elif layout == "out_row_slice":
        inp_base = torch.zeros(
            (inp_shape[0] * 2, inp_shape[1]), dtype=dtype, device=flag_gems.device
        )
        inp = inp_base[::2, :]
        untouched = inp_base[1::2, :]
    elif layout == "out_col_slice":
        inp_base = torch.zeros(
            (inp_shape[0], inp_shape[1] * 2), dtype=dtype, device=flag_gems.device
        )
        inp = inp_base[:, ::2]
        untouched = inp_base[:, 1::2]
    else:
        raise AssertionError(layout)

    ref_inp = utils.to_reference(inp, upcast=True)
    ref_index = utils.to_reference(index)
    ref_src = utils.to_reference(src, upcast=True)
    ref_out = ref_inp.scatter_add_(dim, ref_index, ref_src)
    data_ptr = inp.data_ptr()
    stride = inp.stride()

    res_out = flag_gems.scatter_add_(inp, dim, index, src)

    assert res_out is inp
    assert res_out.data_ptr() == data_ptr
    assert res_out.stride() == stride
    utils.gems_assert_close(res_out, ref_out, dtype)
    if untouched is not None:
        untouched_ref = utils.to_reference(torch.zeros_like(untouched))
        utils.gems_assert_equal(untouched, untouched_ref)


@pytest.mark.scatter_add
@pytest.mark.parametrize("src_shape", SOURCE_SHAPES)
@pytest.mark.parametrize("inp_shape", INPUT_SHAPES)
@pytest.mark.parametrize("dim", [0, 1, 2])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
def test_scatter_add(src_shape, inp_shape, dim, dtype):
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
    ref_out = torch.scatter_add(ref_inp, dim, ref_index, ref_src)
    res_out = flag_gems.scatter_add(inp, dim, index, src)

    utils.gems_assert_close(res_out, ref_out, dtype)


# 2D shapes to exercise the specialized 2D fast path in scatter_add.
# Small shapes (index.numel() <= 131072) hit the 2D kernel; the larger
# [1024, 512] case falls through to the N-dim generated kernel.
SCATTER_ADD_2D_SHAPES = [(64, 64), (256, 256), (1024, 512)]


@pytest.mark.scatter_add
@pytest.mark.parametrize("inp_shape", SCATTER_ADD_2D_SHAPES)
@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
def test_scatter_add_2d(inp_shape, dim, dtype):
    utils.init_seed(0)

    inp = torch.randn(inp_shape, dtype=dtype, device=flag_gems.device)

    m, n = inp_shape
    index_shape = [random.randint(1, m), random.randint(1, n)]
    # src is larger than index in every dim (matches the benchmark layout)
    src_shape = [index_shape[0] + 16, index_shape[1] + 16]
    src = torch.randn(src_shape, dtype=dtype, device=flag_gems.device)

    index = torch.empty(tuple(index_shape), dtype=torch.long, device=flag_gems.device)
    size_dim = inp_shape[dim]
    index_size_dim = index_shape[dim]
    # make unique indices along the scatter dim
    for i in range(1 if dim == 0 else index_shape[0]):
        for j in range(1 if dim == 1 else index_shape[1]):
            ii = [i, j]
            ii[dim] = slice(0, index.size(dim) + 1)
            index[tuple(ii)] = torch.randperm(size_dim)[0:index_size_dim]

    ref_inp = utils.to_reference(inp, upcast=True)
    ref_index = utils.to_reference(index)
    ref_src = utils.to_reference(src, upcast=True)
    ref_out = torch.scatter_add(ref_inp, dim, ref_index, ref_src)
    res_out = flag_gems.scatter_add(inp, dim, index, src)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.scatter_src_
@pytest.mark.parametrize("src_shape", SOURCE_SHAPES)
@pytest.mark.parametrize("inp_shape", INPUT_SHAPES)
@pytest.mark.parametrize("dim", [0, 1, 2])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_scatter_src_(src_shape, inp_shape, dim, dtype):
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
    ref_out = ref_inp.clone().scatter_(dim, ref_index, ref_src)
    res_out = flag_gems.scatter_(inp.clone(), dim, index, src)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.scatter
def test_scatter_cloned_stride_is_independent():
    cpu = torch.arange(8, dtype=torch.float32)
    index, source = torch.tensor([3]), torch.tensor([99.0])
    expected = cpu[::2].scatter(0, index, source)
    base = cpu.to(flag_gems.device)
    actual = flag_gems.scatter(
        base[::2], 0, index.to(flag_gems.device), source.to(flag_gems.device)
    )
    utils.gems_assert_equal(actual.cpu(), expected)
    utils.gems_assert_equal(base.cpu(), cpu)


@pytest.mark.scatter_add_
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.int16])
@pytest.mark.parametrize("strided", [False, True])
def test_scatter_add_updates_original_nonlast_dimension(dtype, strided):
    shape = (2, 4) if strided else (2, 2)
    expected = torch.zeros(shape, dtype=dtype)
    idx = torch.tensor([[0, 0], [1, 1]])
    src = torch.ones((2, 2), dtype=dtype)
    ref_view = expected[:, ::2] if strided else expected
    ref_view.scatter_add_(0, idx, src)
    base = torch.zeros(shape, dtype=dtype, device=flag_gems.device)
    view = base[:, ::2] if strided else base
    result = flag_gems.scatter_add_(
        view, 0, idx.to(flag_gems.device), src.to(flag_gems.device)
    )
    assert result is view
    utils.gems_assert_equal(base.cpu(), expected)


@pytest.mark.scatter_
def test_scatter_empty_is_identity():
    x = torch.ones(3, device=flag_gems.device)
    idx = torch.empty(0, dtype=torch.int64, device=flag_gems.device)
    src = torch.empty(0, device=flag_gems.device)
    assert flag_gems.scatter_(x, 0, idx, src) is x
    utils.gems_assert_equal(x.cpu(), torch.ones(3))


@pytest.mark.scatter
@pytest.mark.parametrize("index_shape", [(0,), (0, 2)])
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("add", [False, True])
def test_scatter_empty_int32_public(index_shape, inplace, add):
    inp = torch.arange(3, dtype=torch.float32, device=flag_gems.device)
    index = torch.empty(index_shape, dtype=torch.int32, device=flag_gems.device)
    source = torch.ones((3, 2), device=flag_gems.device)
    name = "scatter_add" if add else "scatter"
    if inplace:
        name += "_"
    overload = (
        getattr(torch.ops.aten, name).default
        if add
        else getattr(torch.ops.aten, name).src
    )
    expected = overload(inp.cpu(), 0, index.cpu(), source.cpu())
    with _registered_dispatch(name):
        actual = overload(inp, 0, index, source)
    if inplace:
        assert actual is inp
    utils.gems_assert_equal(actual.cpu(), expected)


@pytest.mark.scatter_
@pytest.mark.parametrize("operand", ["src", "index"])
def test_scatter_overlap_guard_precedes_launch(monkeypatch, operand):
    import importlib

    common = importlib.import_module("flag_gems.ops.scatter")
    inp = torch.arange(4, dtype=torch.int64)
    index = inp[:2] if operand == "index" else torch.tensor([1, 2])
    source = inp[:2] if operand == "src" else torch.tensor([7, 8])
    before = inp.clone()
    # ATen source requires rejection; the repaired host guard is tested below.

    def no_launch(*args, **kwargs):
        pytest.fail("overlap must be rejected before launch")

    monkeypatch.setattr(common, "_scatter_launch", no_launch)
    with pytest.raises(RuntimeError, match="single memory location"):
        common.scatter_(inp, 0, index, source)
    utils.gems_assert_equal(inp, before)


@pytest.mark.scatter
def test_scatter_nonempty_int32_still_rejected_before_launch(monkeypatch):
    import importlib

    common = importlib.import_module("flag_gems.ops.scatter")
    inp, index, source = (
        torch.ones(3),
        torch.tensor([0], dtype=torch.int32),
        torch.ones(1),
    )

    def no_clone(*args, **kwargs):
        pytest.fail("nonempty int32 index must be rejected before any work")

    monkeypatch.setattr(common, "clone_strided", no_clone)
    with pytest.raises(RuntimeError, match="int64"):
        common.scatter(inp, 0, index, source)


@pytest.mark.scatter
@pytest.mark.parametrize(
    "ranks", [(0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0)]
)
@pytest.mark.parametrize("dim", [-1, 0])
def test_scatter_mixed_scalar_layouts(ranks, dim):
    import importlib

    common = importlib.import_module("flag_gems.ops.scatter")
    inp, index, src = (
        torch.tensor([0, value], device=flag_gems.device)[1:].reshape((1,) * rank)
        for value, rank in zip((4.0, 0, 7.0), ranks)
    )
    expected = inp.cpu().scatter(dim, index.cpu(), src.cpu())
    result = common.scatter(inp, dim, index, src)
    utils.gems_assert_equal(result.cpu(), expected)
    assert inp.item() == 4.0
    assert common.scatter_(inp, dim, index, src) is inp
    utils.gems_assert_equal(inp.cpu(), expected)
