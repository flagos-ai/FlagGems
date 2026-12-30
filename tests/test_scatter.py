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


def _scatter_reference(tensor, upcast=False):
    # GCU300 TOPSOP aborts on int64 scatter indices. Move only the
    # reference operands to CPU, keeping the index and candidate unchanged.
    if flag_gems.vendor_name == "enflame" and not utils.int64_is_supported:
        return tensor.cpu().double() if upcast else tensor.cpu()
    return utils.to_reference(tensor, upcast=upcast)


def _scatter_add_references(inp, dim, index, src, *, inplace=False):
    # Check the ND low-precision path against the same input values on CPU.
    # Preserve the existing native reference for dense 2D last-axis tests.
    dense_2d_last = (
        inp.ndim == index.ndim == src.ndim == 2
        and dim % 2 == 1
        and inp.is_contiguous()
        and index.is_contiguous()
        and index.shape[0] == inp.shape[0]
        and src.stride(1) == 1
        and src.shape[0] >= index.shape[0]
        and src.shape[1] >= index.shape[1]
    )
    if (
        flag_gems.vendor_name == "ascend"
        and inp.ndim
        and (
            dim % inp.ndim != inp.ndim - 1
            or (inp.dtype in (torch.float16, torch.bfloat16) and not dense_2d_last)
        )
    ):
        ref_inp = inp.cpu().double()
        ref_index = index.cpu()
        ref_src = src.cpu().double()
    else:
        ref_inp = _scatter_reference(inp, upcast=True)
        ref_index = _scatter_reference(index)
        ref_src = _scatter_reference(src, upcast=True)
    if inplace:
        ref_inp = ref_inp.clone()
    return ref_inp, ref_index, ref_src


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


@pytest.mark.scatter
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

    ref_inp = _scatter_reference(inp)
    ref_index = _scatter_reference(index)
    ref_src = _scatter_reference(src)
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

    ref_inp, ref_index, ref_src = _scatter_add_references(
        inp, dim, index, src, inplace=True
    )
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

    # GCU300 does not implement native Long remainder. Construct the same
    # bounded index values on CPU there, then create every stride/broadcast
    # view on the device, just as on the other backends.
    index_device = (
        "cpu"
        if flag_gems.vendor_name == "enflame" and not utils.int64_is_supported
        else flag_gems.device
    )

    def index_range(n):
        return (torch.arange(n, dtype=torch.long, device=index_device) % nodes).to(
            flag_gems.device
        )

    index = index_range(rows * cols).reshape(index_shape)
    src = torch.ones(index_shape, dtype=dtype, device=flag_gems.device)
    inp = torch.zeros(inp_shape, dtype=dtype, device=flag_gems.device)
    untouched = None

    if layout == "broadcast_index":
        if dim == 0:
            index = index_range(rows).view(rows, 1)
        else:
            index = index_range(cols).view(1, cols)
        index = index.expand(index_shape)
    elif layout == "index_row_slice":
        index = index_range(rows * 2 * cols).reshape(rows * 2, cols)[::2, :]
    elif layout == "index_col_slice":
        index = index_range(rows * cols * 2).reshape(rows, cols * 2)[:, ::2]
    elif layout == "index_transpose":
        index = index_range(cols * rows).reshape(cols, rows).transpose(0, 1)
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

    ref_inp, ref_index, ref_src = _scatter_add_references(
        inp, dim, index, src, inplace=True
    )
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

    ref_inp, ref_index, ref_src = _scatter_add_references(inp, dim, index, src)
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

    ref_inp, ref_index, ref_src = _scatter_add_references(inp, dim, index, src)
    ref_out = torch.scatter_add(ref_inp, dim, ref_index, ref_src)
    res_out = flag_gems.scatter_add(inp, dim, index, src)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.scatter_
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

    ref_inp = _scatter_reference(inp)
    ref_index = _scatter_reference(index)
    ref_src = _scatter_reference(src)
    ref_out = ref_inp.clone().scatter_(dim, ref_index, ref_src)
    res_out = flag_gems.scatter_(inp.clone(), dim, index, src)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.scatter
@pytest.mark.parametrize("inplace", [False, True])
def test_scatter_strided_source_last_index(inplace):
    # The strided source routes Kunlunxin through the shared generator.
    # The final legal index lands in a partial tile.
    cpu = torch.arange(257 * 2, dtype=torch.float32).reshape(257, 2)
    source = cpu.to(flag_gems.device)[:, 1:]
    assert not source.is_contiguous()
    index = torch.full((257, 1), 3, dtype=torch.int64, device=flag_gems.device)
    dest = torch.zeros((257, 4), dtype=torch.float32, device=flag_gems.device)
    expected = torch.zeros((257, 4), dtype=torch.float32)
    expected[:, 3] = cpu[:, 1]
    op = flag_gems.scatter_ if inplace else flag_gems.scatter
    actual = op(dest, -1, index, source)
    utils.gems_assert_equal(actual.cpu(), expected)
    if inplace:
        utils.gems_assert_equal(dest.cpu(), expected)


@pytest.mark.scatter
@pytest.mark.scatter_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend shared fallback lowering"
)
@pytest.mark.parametrize(
    "shape,index_shape,dim",
    [
        ((171, 7), (171, 3), 1),
        ((3, 29, 7), (3, 25, 7), 1),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("inplace", [False, True])
def test_scatter_ascend_checked_fallback_tail(shape, index_shape, dim, dtype, inplace):
    # Exercise a partial tile beyond 512 updates and different non-scatter
    # axes with source, index and output views over independent storage.
    host = ((torch.arange(math.prod(shape)) % 17 - 8) / 8).reshape(shape).to(dtype)
    values = (
        ((torch.arange(math.prod(index_shape)) % 13 - 6) / 8)
        .reshape(index_shape)
        .to(dtype)
    )
    values.flatten()[0] = -0.0
    axis_shape = [1] * len(shape)
    axis_shape[dim] = index_shape[dim]
    index = (
        (shape[dim] - 1 - torch.arange(index_shape[dim], dtype=torch.long))
        .reshape(axis_shape)
        .expand(index_shape)
    )
    gold = host.scatter(dim, index, values)

    def transfer(data):
        backing = torch.full((*data.shape, 2), 11, dtype=data.dtype)
        backing[..., 1].copy_(data)
        backing = backing.to(flag_gems.device, copy=True)
        return backing, backing[..., 1]

    base, inp = transfer(host)
    _, idx = transfer(index)
    _, src = transfer(values)
    ptr, strides = inp.data_ptr(), inp.stride()
    op = flag_gems.scatter_ if inplace else flag_gems.scatter
    out = op(inp, dim, idx, src)
    assert out.dtype == dtype and out.device == inp.device
    assert (out is inp) == inplace
    if inplace:
        assert out.data_ptr() == ptr and out.stride() == strides
    else:
        assert out.untyped_storage().data_ptr() != inp.untyped_storage().data_ptr()
    cpu_out = out.cpu()
    utils.gems_assert_equal(cpu_out, gold)
    utils.gems_assert_equal(torch.signbit(cpu_out), torch.signbit(gold))
    utils.gems_assert_equal(inp.cpu(), gold if inplace else host)
    utils.gems_assert_equal(base[..., 0].cpu(), torch.full_like(host, 11))
    utils.gems_assert_equal(idx.cpu(), index)
    utils.gems_assert_equal(src.cpu(), values)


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


@pytest.mark.scatter_add
@pytest.mark.scatter_add_
@pytest.mark.parametrize(
    "shape,index_shape,dim",
    [
        ((7, 5, 3), (9, 3, 2), 0),
        ((3, 33, 5), (2, 35, 3), 1),
        ((2, 65, 4, 3), (2, 63, 2, 2), 1),
        ((3, 5, 129, 2), (2, 4, 131, 1), 2),
        ((9, 3), (11, 2), 0),
        ((19,), (33,), 0),
        ((3, 7), (2, 9), 1),
        ((3, 5, 7), (2, 3, 9), 2),
        ((2, 3, 4, 17), (1, 2, 3, 19), 3),
        ((2, 2, 2, 2, 2, 2, 2, 17), (1, 2, 1, 2, 1, 2, 1, 19), 7),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("strided", [False, True])
def test_scatter_add_nd_owner_layout(shape, index_shape, dim, dtype, strided):
    # Keep separate, exact dyadic values and valid repeated indices even
    # with source/index smaller than the destination on non-scatter axes.
    host = ((torch.arange(math.prod(shape)) % 17 - 8) / 8).reshape(shape).to(dtype)
    # The final column is never indexed. Merely adding zero to it can alter
    # the signed-zero bit, so preserve it without arithmetic.
    host.select(dim, shape[dim] - 1).fill_(-0.0)
    source_shape = tuple(n + 1 for n in index_shape)
    source = (
        ((torch.arange(math.prod(source_shape)) % 13 - 6) / 16)
        .reshape(source_shape)
        .to(dtype)
    )
    indices = (
        torch.arange(math.prod(index_shape), dtype=torch.int64)
        % max(1, shape[dim] // 2)
    ).reshape(index_shape)
    gold = torch.scatter_add(host.double(), dim, indices, source.double()).to(dtype)

    def transfer(x):
        if not strided:
            return x.to(flag_gems.device, copy=True), None
        host_backing = torch.full((*x.shape, 2), 7, dtype=x.dtype)
        host_backing[..., 1].copy_(x)
        backing = host_backing.to(flag_gems.device, copy=True)
        return backing[..., 1], backing

    def readback(x, backing=None):
        # GCU300 native strided copy can raise its internal rank above eight.
        # Read the same contiguous backing storage as a flat device view,
        # then reconstruct the original logical strided view on CPU.
        if (
            flag_gems.vendor_name == "enflame"
            and not utils.int64_is_supported
            and backing is not None
            and backing.ndim > 8
        ):
            assert backing.is_contiguous()
            assert (
                backing.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
            )
            return (
                backing.view(-1)
                .cpu()
                .as_strided(
                    x.shape, x.stride(), x.storage_offset() - backing.storage_offset()
                )
            )
        return x.cpu()

    inp, backing = transfer(host)
    idx, idx_backing = transfer(indices)
    src, src_backing = transfer(source)
    out = flag_gems.scatter_add(inp, dim, idx, src)
    assert out.device == inp.device and out.dtype == dtype
    assert out.data_ptr() != inp.data_ptr()
    out_cpu = readback(out)
    utils.gems_assert_equal(out_cpu, gold)
    utils.gems_assert_equal(readback(inp, backing), host)
    ptr, stride = inp.data_ptr(), inp.stride()
    got = flag_gems.scatter_add_(inp, dim, idx, src)
    assert got is inp and got.data_ptr() == ptr and got.stride() == stride
    got_cpu = readback(got, backing)
    utils.gems_assert_equal(got_cpu, gold)
    utils.gems_assert_equal(torch.signbit(got_cpu), torch.signbit(gold))
    utils.gems_assert_equal(torch.signbit(out_cpu), torch.signbit(gold))
    utils.gems_assert_equal(readback(idx, idx_backing), indices)
    utils.gems_assert_equal(readback(src, src_backing), source)
    if backing is not None:
        utils.gems_assert_equal(
            readback(backing[..., 0], backing), torch.full(shape, 7, dtype=dtype)
        )


@pytest.mark.scatter_add
@pytest.mark.scatter_add_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend destination-owner reduction"
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("positive_zero", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("dim", [0, 1])
def test_scatter_add_nd_owner_zero_sign(dtype, positive_zero, inplace, dim):
    # All contributions to the first destination are -0 unless a +0 is
    # present. Include a second chunk and unindexed columns/rows. For the
    # last-axis case, partial rows select the uniform ND path.
    host = torch.full((5, 3) if dim == 0 else (3, 5), -0.0, dtype=dtype)
    idx = torch.zeros((33, 2) if dim == 0 else (2, 33), dtype=torch.long)
    val = torch.full(idx.shape, -0.0, dtype=dtype)
    if positive_zero:
        val[(-1, 0) if dim == 0 else (0, -1)] = 0.0
    gold = torch.scatter_add(host.double(), dim, idx, val.double()).to(dtype)
    device = flag_gems.device
    inp = host.to(device, copy=True)
    operation = flag_gems.scatter_add_ if inplace else flag_gems.scatter_add
    got = operation(inp, dim, idx.to(device), val.to(device))
    assert got.dtype == dtype and got.device == inp.device
    assert (got is inp) == inplace
    got_cpu = got.cpu()
    utils.gems_assert_equal(got_cpu, gold)
    utils.gems_assert_equal(torch.signbit(got_cpu), torch.signbit(gold))


@pytest.mark.scatter
@pytest.mark.scatter_
@pytest.mark.scatter_add
@pytest.mark.scatter_add_
@pytest.mark.skipif(
    flag_gems.vendor_name != "enflame" or utils.int64_is_supported,
    reason="GCU300 does not support global atomic additions",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("legacy_reduce", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_scatter_gcu300_add_slice_owners(dtype, transposed, legacy_reduce, inplace):
    # Enough independent rows to exercise vector owners and a partial final
    # tile. Use repeated destinations, a sliced backing tensor and a
    # broadcast index. Transposition selects the same contract along dim 0.
    rows, width = 259, 11
    host = torch.full((rows, 2 * width + 1), 6, dtype=dtype)
    host[:, 1::2] = -0.0
    ids = torch.tensor([1, 1, 0, 10, 1, 7, 10, 10, 7], dtype=torch.int64)
    vals = (torch.arange(rows * ids.numel()).reshape(rows, -1) % 7 - 3).to(dtype)
    vals /= 8
    index = ids.expand(rows, -1)
    x = host[:, 1::2]
    dim = 0 if transposed else 1
    if transposed:
        x, index, vals = x.T, index.T, vals.T
    gold = torch.scatter_add(x.double(), dim, index, vals.double()).to(dtype)
    expected_backing = host.clone()
    dest = expected_backing[:, 1::2]
    if transposed:
        dest = dest.T
    dest.copy_(gold)

    name = "scatter" if legacy_reduce else "scatter_add"
    if inplace:
        name += "_"
    op = getattr(flag_gems, name)
    kwargs = {"reduce": "add"} if legacy_reduce else {}

    # Independent fresh storage for each execution; neither repeated use
    # nor a prior in-place write may change the next reference input.
    for _ in range(2):
        backing = host.to(flag_gems.device, copy=True)
        inp = backing[:, 1::2]
        idx = ids.to(inp.device).expand(rows, -1)
        if transposed:
            inp, idx = inp.T, idx.T
        src = vals.to(inp.device)
        stride, ptr = inp.stride(), inp.data_ptr()
        out = op(inp, dim, idx, src, **kwargs)
        assert out.dtype == inp.dtype and out.device == inp.device
        assert (out is inp) == inplace
        out_cpu = out.cpu()
        utils.gems_assert_equal(out_cpu, gold)
        utils.gems_assert_equal(torch.signbit(out_cpu), torch.signbit(gold))
        utils.gems_assert_equal(idx.cpu(), index)
        utils.gems_assert_equal(src.cpu(), vals)
        if inplace:
            assert out.data_ptr() == ptr and out.stride() == stride
            utils.gems_assert_equal(backing.cpu(), expected_backing)
        else:
            assert out.untyped_storage().data_ptr() != inp.untyped_storage().data_ptr()
            utils.gems_assert_equal(backing.cpu(), host)


@pytest.mark.scatter_
@pytest.mark.scatter_add_
@pytest.mark.skipif(
    flag_gems.vendor_name != "enflame" or utils.int64_is_supported,
    reason="GCU300 logical destination-owner reduction",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("legacy_reduce", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_scatter_gcu300_negative_destination_zero_sign(dtype, legacy_reduce, empty):
    # Inverting the physical arithmetic before exposing the logical view
    # changes the sign of exact cancellation. Check both logical and physical
    # zero signs, NaN/Inf propagation, and backing tensor holes.
    x = torch.tensor([[0.5, -0.0, 1.0, float("inf"), -float("inf"), 3]], dtype=dtype)
    vals = torch.tensor([[-0.5, -0.0, float("nan"), -float("inf"), 1]], dtype=dtype)
    ids = torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.long)
    if empty:
        vals, ids = vals[:, :0], ids[:, :0]
    gold = torch.scatter_add(x.double(), 1, ids, vals.double()).to(dtype)
    host = torch.full((1, x.numel() * 2 + 1), 9, dtype=dtype)
    host[:, 1::2] = -x
    expected = host.clone()
    expected[:, 1::2] = -gold
    backing = host.to(flag_gems.device, copy=True)
    inp = backing[:, 1::2]._neg_view()
    op = flag_gems.scatter_ if legacy_reduce else flag_gems.scatter_add_
    kwargs = {"reduce": "add"} if legacy_reduce else {}
    stride, ptr = inp.stride(), inp.data_ptr()
    device_ids = ids.to(inp.device)
    device_vals = vals.to(inp.device)
    # Separate transfer from the operation: a moved NaN or signed zero in
    # either the physical input backing or the source is already an error.
    initial = backing.cpu()
    actual_vals = device_vals.cpu()
    utils.gems_assert_equal(initial, host, equal_nan=True)
    utils.gems_assert_equal(actual_vals, vals, equal_nan=True)
    utils.gems_assert_equal(device_ids.cpu(), ids)
    utils.gems_assert_equal(
        torch.signbit(initial[host == 0]), torch.signbit(host[host == 0])
    )
    utils.gems_assert_equal(
        torch.signbit(actual_vals[vals == 0]), torch.signbit(vals[vals == 0])
    )
    out = op(inp, 1, device_ids, device_vals, **kwargs)
    assert out is inp and inp.is_neg() and inp.stride() == stride
    assert inp.data_ptr() == ptr and out.dtype == dtype and out.device == inp.device
    physical = backing.cpu()
    logical = -physical[:, 1::2]
    utils.gems_assert_equal(logical, gold, equal_nan=True)
    utils.gems_assert_equal(physical, expected, equal_nan=True)
    utils.gems_assert_equal(
        torch.signbit(logical[gold == 0]), torch.signbit(gold[gold == 0])
    )
    utils.gems_assert_equal(
        torch.signbit(physical[expected == 0]), torch.signbit(expected[expected == 0])
    )


@pytest.mark.scatter_add_
@pytest.mark.skipif(
    flag_gems.vendor_name != "enflame" or utils.int64_is_supported,
    reason="GCU300 signed destination materialization",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("negative_source", [False, True])
def test_scatter_gcu300_negative_destination_strided_source(
    dtype, dim, negative_source
):
    # Odd source length, independent strided backing allocations, repeated
    # destinations and non-finite values. Keep the source's logical sign
    # independent of the always-negative destination view.
    x = torch.tensor(
        [[0.5, -0.0, 1.0, float("inf"), -float("inf")], [-0.0, 1.5, 2.0, 0.0, 3.0]],
        dtype=dtype,
    )
    source = torch.tensor(
        [
            [-0.5, -0.0, float("nan"), -float("inf"), 1, -1, 2],
            [-0.0, 0.0, 1, -1, float("inf"), 0, 2],
        ],
        dtype=dtype,
    )
    index = torch.tensor([[0, 1, 2, 3, 4, 2, 0], [0, 0, 1, 1, 2, 3, 4]])
    if dim == 0:
        x, source, index = x.T, source.T, index.T
    gold = torch.scatter_add(x.double(), dim, index, source.double()).to(dtype)

    def transfer(data, negative):
        physical = torch.full((*data.shape, 2), 9, dtype=dtype)
        physical[..., 1].copy_(-data if negative else data)
        backing = physical.to(flag_gems.device, copy=True)
        view = backing[..., 1]
        return physical, backing, view._neg_view() if negative else view

    host, backing, inp = transfer(x, True)
    source_host, source_backing, src = transfer(source, negative_source)
    index = index.to(inp.device)
    stride, ptr = inp.stride(), inp.data_ptr()
    out = flag_gems.scatter_add_(inp, dim, index, src)
    assert out is inp and inp.is_neg() and inp.stride() == stride
    assert out.data_ptr() == ptr and out.dtype == dtype and out.device == inp.device
    expected = host.clone()
    expected[..., 1].copy_(-gold)
    actual = backing.cpu()
    utils.gems_assert_equal(actual, expected, equal_nan=True)
    utils.gems_assert_equal(
        torch.signbit(actual[expected == 0]), torch.signbit(expected[expected == 0])
    )
    logical = -actual[..., 1]
    utils.gems_assert_equal(logical, gold, equal_nan=True)
    utils.gems_assert_equal(
        torch.signbit(logical[gold == 0]), torch.signbit(gold[gold == 0])
    )
    utils.gems_assert_equal(source_backing.cpu(), source_host, equal_nan=True)


@pytest.mark.scatter_add_
@pytest.mark.skipif(
    flag_gems.vendor_name != "enflame" or utils.int64_is_supported,
    reason="GCU300 signed BF16 destination writeback",
)
def test_scatter_gcu300_negative_destination_bf16_rounds_to_nearest_even():
    dtype = torch.bfloat16
    max_value = torch.finfo(dtype).max
    x = torch.tensor(
        [1, 1 + 2**-7, -1, -1 - 2**-7, 1, -1, 0.0, -0.0, max_value, -max_value],
        dtype=dtype,
    )
    values = torch.tensor(
        [
            2**-8,
            2**-8,
            -(2**-8),
            -(2**-8),
            3 * 2**-9,
            -3 * 2**-9,
            2**-133,
            -0.0,
            2**119,
            -(2**119),
        ],
        dtype=dtype,
    )
    index = torch.arange(x.numel())
    gold = torch.scatter_add(x.double(), 0, index, values.double()).to(dtype)
    host = torch.full((x.numel(), 2), 9, dtype=dtype)
    host[:, 1].copy_(-x)
    expected = host.clone()
    expected[:, 1].copy_(-gold)
    backing = host.to(flag_gems.device, copy=True)
    inp = backing[:, 1]._neg_view()
    src = values.to(inp.device)
    ids = index.to(inp.device)
    assert flag_gems.scatter_add_(inp, 0, ids, src) is inp
    assert inp.is_neg() and inp.stride() == (2,)
    actual = backing.cpu()
    # Raw CPU bit patterns independently check ties, subnormals, overflows,
    # signed zeros and untouched physical storage without native GCU casts.
    utils.gems_assert_equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.scatter
@pytest.mark.scatter_
@pytest.mark.parametrize("inplace", [False, True])
def test_scatter_reduce_add_fp16_rounds_once(inplace):
    dtype = torch.float16
    base_cpu = torch.tensor([[1, 9, -2, 9], [0.5, 9, -1, 9]], dtype=dtype)
    index = torch.tensor([[0, 0, 0], [1, 1, 1]], dtype=torch.int64)
    src = torch.tensor([[2**-11] * 3, [-(2**-11)] * 3], dtype=dtype)
    op_name = "scatter_" if inplace else "scatter"
    op = getattr(torch.ops.aten, op_name).reduce

    ref_backing = base_cpu.clone()
    reference = op(ref_backing[:, ::2], 1, index, src, reduce="add")
    # Dyadic terms give an exact wide sum before the single cast back to FP16.
    gold = torch.scatter_add(base_cpu[:, ::2].double(), 1, index, src.double()).to(
        dtype
    )

    backing = base_cpu.to(flag_gems.device, copy=True)
    inp = backing[:, ::2]
    stride = inp.stride()
    index_device = index.to(inp.device)
    src_device = src.to(inp.device)
    with _registered_dispatch(op_name):
        assert f"{op_name}.reduce" in flag_gems.all_registered_keys()
        actual = op(inp, 1, index_device, src_device, reduce="add")

    utils.gems_assert_close(actual.cpu(), reference, dtype)
    utils.gems_assert_close(actual.cpu(), gold, dtype)
    if inplace:
        assert actual is inp and inp.stride() == stride
        utils.gems_assert_equal(backing[:, 1::2].cpu(), base_cpu[:, 1::2])
    else:
        utils.gems_assert_equal(backing.cpu(), base_cpu)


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
@pytest.mark.parametrize("dtype", [torch.int16, torch.int32, torch.float32])
@pytest.mark.parametrize("add", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_scatter_nonempty_index_dtype(dtype, add, inplace, monkeypatch):
    import importlib

    common = importlib.import_module("flag_gems.ops.scatter")
    inp, index, source = (
        torch.tensor([1.0, 2.0, 3.0]),
        torch.tensor([2, 0], dtype=dtype),
        torch.tensor([7.0, 9.0]),
    )
    operator = common.scatter_ if inplace else common.scatter
    reduce = "add" if add else None
    try:
        expected = (torch.scatter_add if add else torch.scatter)(inp, 0, index, source)
    except RuntimeError as error:
        assert "dtype" in str(error) or "index" in str(error)

        def unexpected(*args, **kwargs):
            pytest.fail("invalid nonempty index must be rejected before any work")

        monkeypatch.setattr(common, "_scatter_clone", unexpected)
        monkeypatch.setattr(common, "_scatter_launch", unexpected)
        before = inp.clone()
        with pytest.raises(RuntimeError, match="int64"):
            operator(inp, 0, index, source, reduce)
        utils.gems_assert_equal(inp, before)
    else:
        assert dtype == torch.int32
        x = inp.to(flag_gems.device)
        result = operator(x, 0, index.to(x.device), source.to(x.device), reduce)
        assert (result is x) == inplace
        utils.gems_assert_equal(result.cpu(), expected)
        utils.gems_assert_equal(x.cpu(), expected if inplace else inp)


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


def _scatter_logical_cpu(value):
    # XPU can copy physical bytes and drop the lazy negative flag.
    if flag_gems.vendor_name == "kunlunxin" and value.is_neg():
        return -value._neg_view().cpu()
    return value.cpu()


@pytest.mark.scatter
@pytest.mark.scatter_add
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize(
    "neg_input,neg_src", [(True, False), (False, True), (True, True)]
)
@pytest.mark.parametrize("add", [False, True])
def test_scatter_lazy_negative(dtype, neg_input, neg_src, add):
    x = torch.arange(1, 9, dtype=dtype, device=flag_gems.device).reshape(2, 4)
    src = torch.tensor([[0.25, 0.5], [0.75, 1.0]], dtype=dtype, device=x.device)
    index = torch.tensor([[1, 2], [2, 1]], device=x.device)
    inp = x._neg_view() if neg_input else x
    src = src._neg_view() if neg_src else src
    original = _scatter_logical_cpu(inp).clone()
    expected = original.double()
    for r, columns in enumerate(((1, 2), (2, 1))):
        for c, column in enumerate(columns):
            value = (2 * r + c + 1) * (-0.25 if neg_src else 0.25)
            expected[r, column] = (expected[r, column] if add else 0) + value

    if add:
        result = flag_gems.scatter_add(inp, 1, index, src)
    else:
        result = flag_gems.scatter(inp, 1, index, src)
    utils.gems_assert_equal(_scatter_logical_cpu(result), expected.to(dtype))
    utils.gems_assert_equal(_scatter_logical_cpu(inp), original)

    if add:
        result = flag_gems.scatter_add_(inp, 1, index, src)
    else:
        result = flag_gems.scatter_(inp, 1, index, src)
    assert result is inp and result.is_neg() == neg_input
    utils.gems_assert_equal(_scatter_logical_cpu(result), expected.to(dtype))
    utils.gems_assert_equal(x.cpu(), (-expected if neg_input else expected).to(dtype))


@pytest.mark.scatter
@pytest.mark.scatter_add
@pytest.mark.parametrize("add", [False, True])
@pytest.mark.parametrize("strided", [False, True])
def test_scatter_lazy_negative_gradient(add, strided):
    x = torch.ones((2, 4), device=flag_gems.device, requires_grad=True)
    src = torch.ones((2, 2), device=x.device, requires_grad=True)
    index = torch.tensor([[1, 2], [2, 1]], device=x.device)
    inp, values = x._neg_view(), src._neg_view()
    grad = torch.arange(1, 17, dtype=x.dtype, device=x.device).reshape(2, 8)
    grad = (grad[:, 1::2] if strided else grad.reshape(-1)[:8].view(2, 4))._neg_view()
    if add:
        y = flag_gems.scatter_add(inp, 1, index, values)
    else:
        y = flag_gems.scatter(inp, 1, index, values)
    dx, ds = torch.autograd.grad(y, (inp, values), grad)
    expected = _scatter_logical_cpu(grad).clone()
    source = expected.gather(1, index.cpu())
    if not add:
        expected.scatter_(1, index.cpu(), 0)
    utils.gems_assert_equal(_scatter_logical_cpu(dx), expected)
    utils.gems_assert_equal(_scatter_logical_cpu(ds), source)


@pytest.mark.scatter
@pytest.mark.scatter_add
@pytest.mark.parametrize("operand", ["input", "source", "index", "all"])
@pytest.mark.parametrize("add", [False, True])
def test_scatter_integer_negative_view(operand, add):
    # Use ordinary CPU tensors as the oracle, independent of device copy
    # semantics for lazy views. Logical indices are always in [0, 4).
    x = torch.tensor([[3, -7, 11, 5], [9, 2, -1, 8]], dtype=torch.int32)
    src = torch.tensor([[4, 5], [-2, 6]], dtype=x.dtype)
    idx = torch.tensor([[1, 3], [2, 0]], dtype=torch.int64)

    def operand_view(values, name):
        if operand in (name, "all"):
            view = (-values).to(flag_gems.device)._neg_view()
            assert view.is_neg() and view.is_contiguous()
            return view
        return values.to(flag_gems.device, copy=True)

    inp = operand_view(x, "input")
    index = operand_view(idx, "index")
    values = operand_view(src, "source")
    physical = inp._neg_view() if inp.is_neg() else inp
    expected = (torch.scatter_add if add else torch.scatter)(x, 1, idx, src)
    if add:
        out = flag_gems.scatter_add(inp, 1, index, values)
    else:
        out = flag_gems.scatter(inp, 1, index, values)
    assert out.dtype == x.dtype and out.device == inp.device
    utils.gems_assert_equal(out.cpu(), expected)
    utils.gems_assert_equal(physical.cpu(), -x if inp.is_neg() else x)

    if add:
        result = flag_gems.scatter_add_(inp, 1, index, values)
    else:
        result = flag_gems.scatter_(inp, 1, index, values)
    assert result is inp and result.is_neg() == (operand in ("input", "all"))
    utils.gems_assert_equal(physical.cpu(), -expected if inp.is_neg() else expected)
    for actual, original in ((index, idx), (values, src)):
        if actual.is_neg():
            utils.gems_assert_equal(actual._neg_view().cpu(), -original)
        else:
            utils.gems_assert_equal(actual.cpu(), original)


@pytest.mark.scatter
@pytest.mark.scatter_add
@pytest.mark.parametrize("add", [False, True])
def test_scatter_negative_index_backward(add):
    logical = torch.tensor([[0, 2], [3, 1]], dtype=torch.int64)
    index = (-logical).to(flag_gems.device)._neg_view()
    assert index.is_neg()
    x = torch.ones((2, 4), device=index.device, requires_grad=True)
    src = torch.ones((2, 2), device=index.device, requires_grad=True)
    if add:
        out = flag_gems.scatter_add(x, 1, index, src)
    else:
        out = flag_gems.scatter(x, 1, index, src)
    grad = torch.arange(1, 9, dtype=torch.float32).reshape(2, 4)
    dx, ds = torch.autograd.grad(out, (x, src), grad.to(index.device))
    utils.gems_assert_equal(ds.cpu(), grad.gather(1, logical))
    utils.gems_assert_equal(dx.cpu(), grad if add else grad.scatter(1, logical, 0))


@pytest.mark.scatter_add_
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_scatter_add_dense_last_axis_updates_original(dtype):
    # All indices are valid and unique within each row. A widened workspace
    # must be copied back even when no dimension permutation is required.
    host = torch.arange(256, dtype=dtype).reshape(4, 2, 32)
    index = torch.arange(31, -1, -1, dtype=torch.int64).expand_as(host).contiguous()
    source = host / 4
    expected = torch.scatter_add(host.double(), -1, index, source.double()).to(dtype)
    inp = host.to(flag_gems.device, copy=True)
    alias = inp.view(-1)
    result = flag_gems.scatter_add_(
        inp, -1, index.to(inp.device), source.to(inp.device)
    )
    assert result is inp
    utils.gems_assert_equal(inp.cpu(), expected)
    utils.gems_assert_equal(alias.cpu(), expected.reshape(-1))


@pytest.mark.scatter
@pytest.mark.scatter_
@pytest.mark.parametrize("width, count", [(31, 7), (33, 17), (129, 65)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
@pytest.mark.parametrize("inplace", [False, True])
def test_scatter_offset_tail(width, count, dtype, inplace):
    def view(t):
        storage = torch.zeros((*t.shape, 2), dtype=t.dtype)
        storage[..., 1] = t
        device = storage.to(flag_gems.device, copy=True)
        return device, device[..., 1]

    base = ((torch.arange(3 * width) * 3 + 3) % 23 - 11).reshape(3, width)
    data = ((torch.arange(3 * count) * 5 + 3) % 23 - 11).reshape(3, count)
    base, data = (base.double() / 8).to(dtype), (data.double() / 8).to(dtype)
    columns = torch.arange(width - 1, width - count - 1, -1).expand(3, -1)
    gold = base.double()
    gold[:, width - count :] = data.double().flip(1)
    backing, x = view(base)
    _, src = view(data)
    _, index = view(columns)
    op = flag_gems.scatter_ if inplace else flag_gems.scatter
    result = op(x, -1, index, src)
    assert result.dtype == dtype and result.device == x.device
    assert (result is x) == inplace
    utils.gems_assert_equal(result.cpu(), gold.to(dtype))
    utils.gems_assert_equal(x.cpu(), gold.to(dtype) if inplace else base)
    utils.gems_assert_equal(backing[..., 0].cpu(), torch.zeros_like(base))
    utils.gems_assert_equal(index.cpu(), columns)
    utils.gems_assert_equal(src.cpu(), data)


@pytest.mark.scatter_add
@pytest.mark.scatter_add_
@pytest.mark.parametrize("rows, width, count", [(1, 33, 33), (3, 7, 1), (2, 1, 1)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_scatter_add_unit_extents(rows, width, count, dtype):
    base = (torch.arange(rows * width).reshape(rows, width) % 13).to(dtype)
    data = ((torch.arange(rows * count).reshape(rows, count) % 17 - 8) / 8).to(dtype)
    index = (width - 1 - torch.arange(count)).expand(rows, count).contiguous()
    expected = torch.scatter_add(base.double(), 1, index, data.double()).to(dtype)
    inp = base.to(flag_gems.device, copy=True)
    idx = index.to(inp.device)
    src = data.to(inp.device)
    result = flag_gems.scatter_add(inp, 1, idx, src)
    utils.gems_assert_equal(result.cpu(), expected)
    utils.gems_assert_equal(inp.cpu(), base)
    assert flag_gems.scatter_add_(inp, 1, idx, src) is inp
    utils.gems_assert_equal(inp.cpu(), expected)
    utils.gems_assert_equal(src.cpu(), data)
    utils.gems_assert_equal(idx.cpu(), index)


@pytest.mark.scatter_add_
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rows,cols", [(64, 24), (198, 216)])
def test_scatter_add_repeated_rows(rows, cols, dtype):
    index = (torch.arange(rows) % 7).view(rows, 1).expand(rows, cols)
    # Include storage holes, and make the result independent of device
    # reference dispatch or aliasing when the reference dtype is unchanged.
    data = torch.zeros((9, cols * 2), dtype=dtype)
    source = torch.ones((rows, cols), dtype=dtype)
    gold = data.double()
    gold[:, ::2].scatter_add_(0, index, source.double())
    actual = data.to(flag_gems.device)
    view = actual[:, ::2]
    result = flag_gems.scatter_add_(
        view, 0, index.to(flag_gems.device), source.to(flag_gems.device)
    )
    assert result is view
    utils.gems_assert_equal(actual.cpu(), gold.to(dtype))


@pytest.mark.scatter
@pytest.mark.scatter_backward
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
@pytest.mark.parametrize("packed", [False, True])
def test_scatter_backward_saved_index_tail(dtype, packed):
    # The last destination in row two must not also clear row zero.
    index = torch.tensor([[1, 1], [3, 2], [3, 3]], dtype=torch.int64)
    grad = torch.arange(1, 13, dtype=torch.float64).reshape(3, 4) / 8
    dx = grad.clone()
    dx[0, 1] = 0
    dx[1, 2:] = 0
    dx[2, 3] = 0
    dv = torch.stack([grad[r, ids] for r, ids in enumerate(index)])

    def pack(tensor):
        if not packed:
            return tensor
        storage = torch.zeros(
            (*tensor.shape, 2), device=tensor.device, dtype=tensor.dtype
        )
        return storage[..., 1].copy_(tensor)

    x = torch.zeros((3, 4), device=flag_gems.device, dtype=dtype, requires_grad=True)
    src = torch.ones((3, 2), device=x.device, dtype=dtype, requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        out = flag_gems.ops.scatter(x, 1, index.to(x.device), src)
        actual = torch.autograd.grad(out, (x, src), grad.to(x.device, dtype))
    for result, expected in zip(actual, (dx, dv)):
        utils.gems_assert_equal(result.cpu(), expected.to(dtype))


@pytest.mark.scatter
@pytest.mark.scatter_add
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("kind", ["src", "reduce", "add"])
@pytest.mark.parametrize("neg_x,neg_src", [(True, False), (False, True), (True, True)])
def test_scatter_registered_logical_sign(kind, inplace, neg_x, neg_src):
    x = torch.arange(1, 13, dtype=torch.float32).reshape(3, 4) / 8
    values = torch.arange(13, 19, dtype=torch.float32).reshape(3, 2) / 16
    ids = torch.tensor([[0, 3], [1, 2], [2, 1]], dtype=torch.int64)
    expected = x.double()
    for row, cols in enumerate(ids.tolist()):
        for pos, col in enumerate(cols):
            if kind == "src":
                expected[row, col] = values[row, pos]
            else:
                expected[row, col] += values[row, pos]
    expected = expected.float()
    name = ("scatter_add" if kind == "add" else "scatter") + ("_" if inplace else "")
    fn = getattr(getattr(torch.ops.aten, name), "default" if kind == "add" else kind)
    options = {"reduce": "add"} if kind == "reduce" else {}

    for device in (flag_gems.device, "cpu"):
        data = (-x if neg_x else x).to(device, copy=True)
        source = (-values if neg_src else values).to(device, copy=True)
        inp = data._neg_view() if neg_x else data
        src = source._neg_view() if neg_src else source
        index = ids.to(device)
        with _registered_dispatch(name):
            result = fn(inp, 1, index, src, **options)
        assert (result is inp) == inplace
        assert inp.is_neg() == neg_x
        utils.gems_assert_equal(_scatter_logical_cpu(result), expected)
        utils.gems_assert_equal(_scatter_logical_cpu(inp), expected if inplace else x)
        utils.gems_assert_equal(_scatter_logical_cpu(src), values)


@pytest.mark.scatter
@pytest.mark.scatter_add
@pytest.mark.parametrize("add", [False, True])
@pytest.mark.parametrize("lazy", [False, True])
def test_scatter_registered_gradient_sign(add, lazy):
    if flag_gems.vendor_name == "enflame" and lazy:
        pytest.skip(
            "enflame device aten gather/scatter autograd formula does not "
            "resolve a lazy negative-view grad"
        )
    index = torch.tensor([[1, 3], [2, 0], [0, 3]], dtype=torch.int64)
    inp = torch.arange(1, 13, dtype=torch.float32).view(3, 4) / 16
    src = torch.arange(13, 19, dtype=torch.float32).view(3, 2) / 16
    grad = torch.arange(21, 33, dtype=torch.float32).view(3, 4) / 8
    fn = torch.scatter_add if add else torch.scatter
    ref_inp = inp.double().requires_grad_()
    ref_src = src.double().requires_grad_()
    ref = fn(ref_inp, 1, index, ref_src)
    ref_dx, ref_ds = torch.autograd.grad(ref, (ref_inp, ref_src), grad.double())

    x = inp.to(flag_gems.device).requires_grad_()
    values = src.to(flag_gems.device).requires_grad_()
    idx = index.to(flag_gems.device)
    backing = torch.stack([torch.zeros_like(grad), -grad if lazy else grad], dim=-1)
    upstream = backing.to(flag_gems.device)[..., 1]
    if lazy:
        upstream = upstream._neg_view()
    with _registered_dispatch("scatter_add" if add else "scatter"):
        y = fn(x, 1, idx, values)
        dx, ds = torch.autograd.grad(y, (x, values), upstream)
    for value, expected in ((y, ref), (dx, ref_dx), (ds, ref_ds)):
        assert value.device == x.device and value.dtype == x.dtype
        utils.gems_assert_equal(_scatter_logical_cpu(value), expected.float())
    assert upstream.is_neg() == lazy
    utils.gems_assert_equal(_scatter_logical_cpu(upstream), grad)


@pytest.mark.scatter
@pytest.mark.parametrize("first", [0, 1])
def test_scatter_overwrite_padded_gradient(first):
    # K=3 pads to four histogram lanes. Only the first row can touch bin 0.
    x = torch.ones((2, 5), device=flag_gems.device, requires_grad=True)
    src = torch.ones((2, 3), device=x.device, requires_grad=True)
    idx = torch.tensor([[first, 2, 4], [1, 3, 4]], dtype=torch.int64)
    grad = torch.arange(1, 11, dtype=x.dtype).reshape_as(x)
    out = flag_gems.scatter(x, 1, idx.to(x.device), src)
    dx, ds = torch.autograd.grad(out, (x, src), grad.to(x.device))
    utils.gems_assert_equal(dx.cpu(), grad.scatter(1, idx, 0))
    utils.gems_assert_equal(ds.cpu(), grad.gather(1, idx))
