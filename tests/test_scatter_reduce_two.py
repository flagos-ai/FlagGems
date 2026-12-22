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

import importlib
import random

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg


@pytest.mark.parametrize("programs", [65534, 65535, 65536, 98307])
@pytest.mark.parametrize("include_self", [False, True])
@pytest.mark.parametrize("is_2d", [False, True])
@pytest.mark.scatter_reduce_two
def test_scatter_reduce_prod_launch_boundary(programs, include_self, is_2d):
    # The Ascend lock path consumes four sources per logical program. Leave
    # a partial final program and an untouched destination; include collisions
    # and signs so lost or repeated updates cannot silently look like identity.
    count = programs * 4 - 1
    size = count // 2 + 3
    inp = torch.full((size,), 2.0)
    index = torch.arange(count, dtype=torch.int64) % (size - 1)
    src = torch.where(torch.arange(count) % 3 == 0, -1.0, 1.0)
    if is_2d:
        inp, index, src = (tensor.unsqueeze(0) for tensor in (inp, index, src))
    expected = torch.scatter_reduce(
        inp, -1, index, src, "prod", include_self=include_self
    )
    actual = flag_gems.scatter_reduce(
        inp.to(flag_gems.device),
        -1,
        index.to(flag_gems.device),
        src.to(flag_gems.device),
        "prod",
        include_self=include_self,
    )
    utils.gems_assert_equal(actual.cpu(), expected)


FLOAT_DTYPES = utils.FLOAT_DTYPES
REDUCE_MODES = ("sum", "prod", "mean", "amax", "amin")
# None exercises the schema default by omitting the include_self keyword.
INCLUDE_SELF_CASES = (None, False)

SHAPE_DIM_CASES = (
    pytest.param(utils.UT_SHAPES_1D[1], 0, id="1d_dim0"),
    pytest.param(utils.UT_SHAPES_2D[0], -1, id="2d_dim_last"),
    pytest.param((17, 257), -1, id="2d_irregular_dim_last"),
    pytest.param((4, 8, 4), 1, id="3d_dim1"),
    pytest.param((2, 4, 3, 4), 2, id="4d_dim2"),
    pytest.param((2, 4, 3, 4, 5), -2, id="5d_dim_neg2"),
)
HIGH_DIM_SHAPE_DIM_CASES = (
    pytest.param((2, 3, 2, 2, 2, 2), 0, id="6d_dim0"),
    pytest.param((2, 2, 2, 3, 2, 2), 3, id="6d_dim3"),
    pytest.param((2, 2, 2, 2, 2, 2, 2, 3), 7, id="8d_dim_last"),
    pytest.param((2, 2, 2, 3, 2, 2, 2, 2), -5, id="8d_dim_neg5"),
)
ACTIVE_PREFIX_CASES = (
    pytest.param(
        3,
        (2, 2, 2, 3, 2, 2, 2, 2),
        (1, 2, 1, 4, 1, 2, 1, 2),
        (3, 2, 2, 4, 2, 3, 2, 2),
        id="8d_active_prefix",
    ),
)

if not cfg.QUICK_MODE:
    # Full accuracy runs retain the quick structural cases and add roughly
    # 1/4-million-element shapes that exercise long index ranges and reduction axes.
    SHAPE_DIM_CASES += (
        pytest.param((1 << 18,), 0, id="large_1d_dim0"),
        pytest.param((256, 1000), -1, id="large_2d_dim_last"),
        pytest.param((5, 320, 128), 1, id="large_3d_dim1"),
        pytest.param((4, 64, 64, 16), 2, id="large_4d_dim2"),
        pytest.param((2, 16, 16, 16, 32), -2, id="large_5d_dim_neg2"),
    )
    HIGH_DIM_SHAPE_DIM_CASES += (
        pytest.param((8, 8, 8, 8, 8, 1), 0, id="large_6d_dim0"),
        pytest.param((1, 8, 8, 16, 16, 16), 3, id="large_6d_dim3"),
        pytest.param((2, 2, 2, 4, 4, 4, 4, 128), 7, id="large_8d_dim_last"),
        pytest.param((2, 2, 4, 16, 2, 8, 8, 8), -5, id="large_8d_dim_neg5"),
    )
    ACTIVE_PREFIX_CASES += (
        pytest.param(
            3,
            (2, 2, 4, 16, 4, 4, 8, 8),
            (1, 2, 4, 32, 4, 4, 4, 8),
            (2, 2, 4, 32, 4, 4, 8, 8),
            id="large_8d_active_prefix",
        ),
    )


def _make_test_data(shape, dim, dtype, reduce):
    """Create valid tensors for the aten scatter_reduce overload family."""
    torch.manual_seed(0)
    normalized_dim = dim % len(shape)
    src_shape = list(shape)
    src_shape[normalized_dim] *= 2

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    src = torch.randn(src_shape, dtype=dtype, device=flag_gems.device)
    if reduce == "prod":
        inp.mul_(0.1).add_(1.0)
        src.mul_(0.1).add_(1.0)
    index = torch.randint(
        0,
        shape[normalized_dim],
        src_shape,
        dtype=torch.long,
        device=flag_gems.device,
    )
    return inp, index, src


def _make_high_dim_active_prefix_data(
    dtype, reduce, dim, self_shape, index_shape, src_shape
):
    """Create unequal, noncontiguous 8-D tensors with a valid active prefix."""
    torch.manual_seed(0)
    reverse_dims = tuple(reversed(range(len(self_shape))))
    inp = torch.randn(
        tuple(reversed(self_shape)),
        dtype=dtype,
        device=flag_gems.device,
    ).permute(reverse_dims)
    src = torch.randn(
        tuple(reversed(src_shape)),
        dtype=dtype,
        device=flag_gems.device,
    ).permute(reverse_dims)
    index = torch.randint(
        0,
        self_shape[dim],
        tuple(reversed(index_shape)),
        dtype=torch.long,
        device=flag_gems.device,
    ).permute(reverse_dims)
    if reduce == "prod":
        inp.mul_(0.1).add_(1.0)
        src.mul_(0.1).add_(1.0)

    assert not inp.is_contiguous()
    assert not index.is_contiguous()
    assert not src.is_contiguous()
    return inp, index, src


def _include_self_kwargs(include_self):
    """Translate the None test sentinel into an omitted ATen keyword."""
    return {} if include_self is None else {"include_self": include_self}


def _reference_inputs(inp, index, src):
    """Move reference tensors to --ref cpu when requested and upcast values."""
    return (
        utils.to_reference(inp, upcast=True),
        utils.to_reference(index),
        utils.to_reference(src, upcast=True),
    )


def _assert_scatter_reduce_close(result, reference, dtype, dim, src, reduce):
    """Compare scatter reductions with accumulation-aware tolerances."""
    normalized_dim = dim % src.ndim
    reduce_dim = src.shape[normalized_dim] if reduce in ("sum", "prod", "mean") else 1
    utils.gems_assert_close(result, reference, dtype, reduce_dim=reduce_dim)


@pytest.mark.scatter_reduce_two
@pytest.mark.parametrize("shape,dim", SHAPE_DIM_CASES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("reduce", REDUCE_MODES)
@pytest.mark.parametrize("include_self", INCLUDE_SELF_CASES)
def test_scatter_reduce(shape, dim, dtype, reduce, include_self):
    """Validate ordinary accuracy for aten::scatter_reduce.two."""
    inp, index, src = _make_test_data(shape, dim, dtype, reduce)
    original_inp = utils.to_reference(inp.clone())
    ref_inp, ref_index, ref_src = _reference_inputs(inp, index, src)
    kwargs = _include_self_kwargs(include_self)

    ref_out = torch.ops.aten.scatter_reduce.two(
        ref_inp, dim, ref_index, ref_src, reduce, **kwargs
    )
    result = flag_gems.scatter_reduce(inp, dim, index, src, reduce, **kwargs)

    assert result.data_ptr() != inp.data_ptr()
    utils.gems_assert_equal(inp, original_inp)
    _assert_scatter_reduce_close(result, ref_out, dtype, dim, src, reduce)


@pytest.mark.scatter_reduce_two_
@pytest.mark.parametrize("shape,dim", SHAPE_DIM_CASES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("reduce", REDUCE_MODES)
@pytest.mark.parametrize("include_self", INCLUDE_SELF_CASES)
def test_scatter_reduce_(shape, dim, dtype, reduce, include_self):
    """Validate ordinary accuracy and aliasing for aten::scatter_reduce_.two."""
    inp, index, src = _make_test_data(shape, dim, dtype, reduce)
    ref_inp, ref_index, ref_src = _reference_inputs(inp.clone(), index, src)
    kwargs = _include_self_kwargs(include_self)

    ref_out = torch.ops.aten.scatter_reduce_.two(
        ref_inp, dim, ref_index, ref_src, reduce, **kwargs
    )
    result = flag_gems.scatter_reduce_(inp, dim, index, src, reduce, **kwargs)

    assert result.data_ptr() == inp.data_ptr()
    _assert_scatter_reduce_close(result, ref_out, dtype, dim, src, reduce)


@pytest.mark.scatter_reduce_two_out
@pytest.mark.parametrize("shape,dim", SHAPE_DIM_CASES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("reduce", REDUCE_MODES)
@pytest.mark.parametrize("include_self", INCLUDE_SELF_CASES)
def test_scatter_reduce_out(shape, dim, dtype, reduce, include_self):
    """Validate ordinary accuracy and storage for aten::scatter_reduce.two_out."""
    inp, index, src = _make_test_data(shape, dim, dtype, reduce)
    original_inp = utils.to_reference(inp.clone())
    ref_inp, ref_index, ref_src = _reference_inputs(inp, index, src)
    result_out = torch.empty_like(inp)
    ref_out = torch.empty_like(ref_inp)
    kwargs = _include_self_kwargs(include_self)

    ref_result = torch.ops.aten.scatter_reduce.two_out(
        ref_inp, dim, ref_index, ref_src, reduce, out=ref_out, **kwargs
    )
    result = flag_gems.scatter_reduce_out(
        inp, dim, index, src, reduce, out=result_out, **kwargs
    )

    assert result.data_ptr() == result_out.data_ptr()
    assert ref_result.data_ptr() == ref_out.data_ptr()
    utils.gems_assert_equal(inp, original_inp)
    _assert_scatter_reduce_close(result, ref_result, dtype, dim, src, reduce)


@pytest.mark.scatter_reduce_two
@pytest.mark.parametrize("shape,dim", HIGH_DIM_SHAPE_DIM_CASES)
@pytest.mark.parametrize("reduce", REDUCE_MODES)
@pytest.mark.parametrize("include_self", INCLUDE_SELF_CASES)
def test_scatter_reduce_high_dim(shape, dim, reduce, include_self):
    """Validate the functional overload for 6-D and 8-D tensors."""
    dtype = torch.float32
    inp, index, src = _make_test_data(shape, dim, dtype, reduce)
    ref_inp, ref_index, ref_src = _reference_inputs(inp, index, src)
    kwargs = _include_self_kwargs(include_self)

    ref_out = torch.ops.aten.scatter_reduce.two(
        ref_inp, dim, ref_index, ref_src, reduce, **kwargs
    )
    result = flag_gems.scatter_reduce(inp, dim, index, src, reduce, **kwargs)

    assert result.data_ptr() != inp.data_ptr()
    _assert_scatter_reduce_close(result, ref_out, dtype, dim, src, reduce)


@pytest.mark.scatter_reduce_two_
@pytest.mark.parametrize("shape,dim", HIGH_DIM_SHAPE_DIM_CASES)
@pytest.mark.parametrize("reduce", REDUCE_MODES)
@pytest.mark.parametrize("include_self", INCLUDE_SELF_CASES)
def test_scatter_reduce__high_dim(shape, dim, reduce, include_self):
    """Validate the in-place overload for 6-D and 8-D tensors."""
    dtype = torch.float32
    inp, index, src = _make_test_data(shape, dim, dtype, reduce)
    ref_inp, ref_index, ref_src = _reference_inputs(inp.clone(), index, src)
    kwargs = _include_self_kwargs(include_self)

    ref_out = torch.ops.aten.scatter_reduce_.two(
        ref_inp, dim, ref_index, ref_src, reduce, **kwargs
    )
    result = flag_gems.scatter_reduce_(inp, dim, index, src, reduce, **kwargs)

    assert result.data_ptr() == inp.data_ptr()
    _assert_scatter_reduce_close(result, ref_out, dtype, dim, src, reduce)


@pytest.mark.scatter_reduce_two_out
@pytest.mark.parametrize("shape,dim", HIGH_DIM_SHAPE_DIM_CASES)
@pytest.mark.parametrize("reduce", REDUCE_MODES)
@pytest.mark.parametrize("include_self", INCLUDE_SELF_CASES)
def test_scatter_reduce_out_high_dim(shape, dim, reduce, include_self):
    """Validate the out overload for 6-D and 8-D tensors."""
    dtype = torch.float32
    inp, index, src = _make_test_data(shape, dim, dtype, reduce)
    ref_inp, ref_index, ref_src = _reference_inputs(inp, index, src)
    result_out = torch.empty_like(inp)
    ref_out = torch.empty_like(ref_inp)
    kwargs = _include_self_kwargs(include_self)

    ref_result = torch.ops.aten.scatter_reduce.two_out(
        ref_inp, dim, ref_index, ref_src, reduce, out=ref_out, **kwargs
    )
    result = flag_gems.scatter_reduce_out(
        inp, dim, index, src, reduce, out=result_out, **kwargs
    )

    assert result.data_ptr() == result_out.data_ptr()
    assert ref_result.data_ptr() == ref_out.data_ptr()
    _assert_scatter_reduce_close(result, ref_result, dtype, dim, src, reduce)


@pytest.mark.scatter_reduce_two
@pytest.mark.parametrize("dim,self_shape,index_shape,src_shape", ACTIVE_PREFIX_CASES)
@pytest.mark.parametrize("reduce", REDUCE_MODES)
@pytest.mark.parametrize("include_self", INCLUDE_SELF_CASES)
def test_scatter_reduce_high_dim_active_prefix(
    dim, self_shape, index_shape, src_shape, reduce, include_self
):
    """Validate functional 8-D canonicalization with an active prefix."""
    dtype = torch.float32
    inp, index, src = _make_high_dim_active_prefix_data(
        dtype, reduce, dim, self_shape, index_shape, src_shape
    )
    ref_inp, ref_index, ref_src = _reference_inputs(inp, index, src)
    kwargs = _include_self_kwargs(include_self)

    ref_out = torch.ops.aten.scatter_reduce.two(
        ref_inp,
        dim,
        ref_index,
        ref_src,
        reduce,
        **kwargs,
    )
    result = flag_gems.scatter_reduce(
        inp,
        dim,
        index,
        src,
        reduce,
        **kwargs,
    )

    assert result.data_ptr() != inp.data_ptr()
    _assert_scatter_reduce_close(result, ref_out, dtype, dim, src, reduce)


@pytest.mark.scatter_reduce_two_
@pytest.mark.parametrize("dim,self_shape,index_shape,src_shape", ACTIVE_PREFIX_CASES)
@pytest.mark.parametrize("reduce", REDUCE_MODES)
@pytest.mark.parametrize("include_self", INCLUDE_SELF_CASES)
def test_scatter_reduce__high_dim_active_prefix(
    dim, self_shape, index_shape, src_shape, reduce, include_self
):
    """Validate in-place 8-D canonicalization with an active prefix."""
    dtype = torch.float32
    inp, index, src = _make_high_dim_active_prefix_data(
        dtype, reduce, dim, self_shape, index_shape, src_shape
    )
    ref_inp, ref_index, ref_src = _reference_inputs(inp.clone(), index, src)
    kwargs = _include_self_kwargs(include_self)

    ref_out = torch.ops.aten.scatter_reduce_.two(
        ref_inp,
        dim,
        ref_index,
        ref_src,
        reduce,
        **kwargs,
    )
    result = flag_gems.scatter_reduce_(
        inp,
        dim,
        index,
        src,
        reduce,
        **kwargs,
    )

    assert result.data_ptr() == inp.data_ptr()
    _assert_scatter_reduce_close(result, ref_out, dtype, dim, src, reduce)


@pytest.mark.scatter_reduce_two_out
@pytest.mark.parametrize("dim,self_shape,index_shape,src_shape", ACTIVE_PREFIX_CASES)
@pytest.mark.parametrize("reduce", REDUCE_MODES)
@pytest.mark.parametrize("include_self", INCLUDE_SELF_CASES)
def test_scatter_reduce_out_high_dim_active_prefix(
    dim, self_shape, index_shape, src_shape, reduce, include_self
):
    """Validate out 8-D canonicalization with an active prefix."""
    dtype = torch.float32
    inp, index, src = _make_high_dim_active_prefix_data(
        dtype, reduce, dim, self_shape, index_shape, src_shape
    )
    ref_inp, ref_index, ref_src = _reference_inputs(inp, index, src)
    result_out = torch.empty_like(inp)
    ref_out = torch.empty_like(ref_inp)
    kwargs = _include_self_kwargs(include_self)

    ref_result = torch.ops.aten.scatter_reduce.two_out(
        ref_inp,
        dim,
        ref_index,
        ref_src,
        reduce,
        out=ref_out,
        **kwargs,
    )
    result = flag_gems.scatter_reduce_out(
        inp,
        dim,
        index,
        src,
        reduce,
        out=result_out,
        **kwargs,
    )

    assert result.data_ptr() == result_out.data_ptr()
    assert ref_result.data_ptr() == ref_out.data_ptr()
    _assert_scatter_reduce_close(result, ref_result, dtype, dim, src, reduce)


@pytest.mark.scatter_reduce_two
@pytest.mark.parametrize("reduce", ("amax", "amin"))
def test_scatter_reduce_5d_canonical_gate(monkeypatch, reduce):
    """Exercise the large-5D extrema gate without allocating a benchmark shape."""
    scatter_reduce_module = importlib.import_module("flag_gems.ops.scatter_reduce")
    monkeypatch.setattr(scatter_reduce_module, "_CANONICALIZE_5D_MIN_ELEMENTS", 0)

    shape, dim, dtype = (2, 2, 3, 2, 2), 2, torch.float32
    inp, index, src = _make_test_data(shape, dim, dtype, reduce)
    ref_inp, ref_index, ref_src = _reference_inputs(inp, index, src)

    ref_out = torch.ops.aten.scatter_reduce.two(
        ref_inp, dim, ref_index, ref_src, reduce
    )
    result = flag_gems.scatter_reduce(inp, dim, index, src, reduce)

    _assert_scatter_reduce_close(result, ref_out, dtype, dim, src, reduce)


EMPTY_CASES = (
    pytest.param((8,), 0, id="empty_index"),
    pytest.param((0, 512), -1, id="empty_rows"),
)


def _make_empty_test_data(shape, dtype=torch.float32):
    """Create the empty index/source special case for all three overloads."""
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    index = torch.empty(
        shape if len(shape) > 1 else 0, dtype=torch.long, device=flag_gems.device
    )
    src = torch.empty_like(index, dtype=dtype)
    return inp, index, src


@pytest.mark.scatter_reduce_two
@pytest.mark.parametrize("shape,dim", EMPTY_CASES)
@pytest.mark.parametrize("include_self", (True, False))
@pytest.mark.parametrize("reduce", REDUCE_MODES)
def test_scatter_reduce_empty(shape, dim, include_self, reduce):
    """Validate aten::scatter_reduce.two for an empty index and source."""
    dtype = torch.float32
    inp, index, src = _make_empty_test_data(shape, dtype)
    ref_inp, ref_index, ref_src = _reference_inputs(inp, index, src)
    ref_out = torch.ops.aten.scatter_reduce.two(
        ref_inp, dim, ref_index, ref_src, reduce, include_self=include_self
    )

    result = flag_gems.scatter_reduce(
        inp, dim, index, src, reduce, include_self=include_self
    )

    assert result is not inp
    if inp.numel() != 0:
        assert result.data_ptr() != inp.data_ptr()
    utils.gems_assert_close(result, ref_out, dtype)


@pytest.mark.scatter_reduce_two_
@pytest.mark.parametrize("shape,dim", EMPTY_CASES)
@pytest.mark.parametrize("include_self", (True, False))
@pytest.mark.parametrize("reduce", REDUCE_MODES)
def test_scatter_reduce__empty(shape, dim, include_self, reduce):
    """Validate aten::scatter_reduce_.two for an empty index and source."""
    dtype = torch.float32
    inp, index, src = _make_empty_test_data(shape, dtype)
    ref_inp, ref_index, ref_src = _reference_inputs(inp.clone(), index, src)
    ref_out = torch.ops.aten.scatter_reduce_.two(
        ref_inp, dim, ref_index, ref_src, reduce, include_self=include_self
    )

    result = flag_gems.scatter_reduce_(
        inp, dim, index, src, reduce, include_self=include_self
    )

    assert result.data_ptr() == inp.data_ptr()
    utils.gems_assert_close(result, ref_out, dtype)


@pytest.mark.scatter_reduce_two_out
@pytest.mark.parametrize("shape,dim", EMPTY_CASES)
@pytest.mark.parametrize("include_self", (True, False))
@pytest.mark.parametrize("reduce", REDUCE_MODES)
def test_scatter_reduce_out_empty(shape, dim, include_self, reduce):
    """Validate aten::scatter_reduce.two_out for an empty index and source."""
    dtype = torch.float32
    inp, index, src = _make_empty_test_data(shape, dtype)
    ref_inp, ref_index, ref_src = _reference_inputs(inp, index, src)
    result_out = torch.empty_like(inp)
    ref_out = torch.empty_like(ref_inp)
    ref_result = torch.ops.aten.scatter_reduce.two_out(
        ref_inp,
        dim,
        ref_index,
        ref_src,
        reduce,
        include_self=include_self,
        out=ref_out,
    )

    result = flag_gems.scatter_reduce_out(
        inp,
        dim,
        index,
        src,
        reduce,
        include_self=include_self,
        out=result_out,
    )

    assert result.data_ptr() == result_out.data_ptr()
    utils.gems_assert_close(result, ref_result, dtype)


@pytest.mark.scatter_reduce_two
@pytest.mark.parametrize("reduce", REDUCE_MODES)
def test_scatter_reduce_noncontiguous(reduce):
    """Validate aten::scatter_reduce.two with noncontiguous tensors."""
    dtype = torch.float32
    inp = torch.randn(16, 8, dtype=dtype, device=flag_gems.device).transpose(0, 1)
    src = torch.randn(32, 8, dtype=dtype, device=flag_gems.device).transpose(0, 1)
    index = torch.randint(
        0, 16, (32, 8), dtype=torch.long, device=flag_gems.device
    ).transpose(0, 1)
    assert not inp.is_contiguous()
    assert not src.is_contiguous()
    assert not index.is_contiguous()
    ref_inp, ref_index, ref_src = _reference_inputs(inp, index, src)
    ref_out = torch.ops.aten.scatter_reduce.two(ref_inp, -1, ref_index, ref_src, reduce)

    result = flag_gems.scatter_reduce(inp, -1, index, src, reduce)

    _assert_scatter_reduce_close(result, ref_out, dtype, -1, src, reduce)


@pytest.mark.scatter_reduce_two
@pytest.mark.parametrize("reduce", REDUCE_MODES)
def test_scatter_reduce_high_contention(reduce):
    """Validate aten::scatter_reduce.two when all source values share one index."""
    dtype = torch.float32
    inp = torch.ones(1, dtype=dtype, device=flag_gems.device)
    src = torch.randn(256, dtype=dtype, device=flag_gems.device)
    if reduce == "prod":
        src.mul_(0.01).add_(1.0)
    index = torch.zeros(256, dtype=torch.long, device=flag_gems.device)
    ref_inp, ref_index, ref_src = _reference_inputs(inp, index, src)
    ref_out = torch.ops.aten.scatter_reduce.two(ref_inp, 0, ref_index, ref_src, reduce)

    result = flag_gems.scatter_reduce(inp, 0, index, src, reduce)

    _assert_scatter_reduce_close(result, ref_out, dtype, 0, src, reduce)


@pytest.mark.scatter_reduce_two
def test_scatter_reduce_nan():
    """Validate NaN propagation for aten::scatter_reduce.two with sum reduction."""
    dtype = torch.float32
    inp = torch.ones(4, dtype=dtype, device=flag_gems.device)
    src = torch.tensor([float("nan"), 2.0], dtype=dtype, device=flag_gems.device)
    index = torch.tensor([0, 1], dtype=torch.long, device=flag_gems.device)
    ref_inp, ref_index, ref_src = _reference_inputs(inp, index, src)
    ref_out = torch.ops.aten.scatter_reduce.two(ref_inp, 0, ref_index, ref_src, "sum")

    result = flag_gems.scatter_reduce(inp, 0, index, src, "sum")

    utils.gems_assert_close(result, ref_out, dtype, equal_nan=True)


@pytest.mark.scatter_reduce_two
def test_scatter_reduce_prod_nan():
    """Validate special values on the optimized two-dimensional product path."""
    dtype = torch.float32
    inp = torch.ones((1, 512), dtype=dtype, device=flag_gems.device)
    src = torch.ones_like(inp)
    index = torch.arange(512, dtype=torch.long, device=flag_gems.device).view(1, -1)
    src[0, 0] = float("inf")
    src[0, 1] = 0.0
    index[0, 1] = 0
    src[0, 2] = -0.0
    index[0, 2] = 1
    src[0, 3] = float("nan")
    index[0, 3] = 2
    ref_inp, ref_index, ref_src = _reference_inputs(inp, index, src)
    ref_out = torch.ops.aten.scatter_reduce.two(
        ref_inp,
        -1,
        ref_index,
        ref_src,
        "prod",
    )

    result = flag_gems.scatter_reduce(inp, -1, index, src, "prod")

    utils.gems_assert_close(result, ref_out, dtype, equal_nan=True)
    assert (
        torch.signbit(result[0, 1].cpu()).item()
        == torch.signbit(ref_out[0, 1].cpu()).item()
    )


@pytest.mark.scatter_reduce_two
def test_scatter_reduce_invalid_reduce():
    """Validate the error contract of aten::scatter_reduce.two for an invalid reduction."""
    inp, index, src = _make_test_data((8,), 0, torch.float32, "sum")

    with pytest.raises((AssertionError, RuntimeError), match="[Uu]nsupported|reduce"):
        flag_gems.scatter_reduce(inp, 0, index, src, "invalid")


@pytest.mark.scatter_reduce_two
def test_scatter_reduce_invalid_dim():
    """Validate the error contract of aten::scatter_reduce.two for an invalid dimension."""
    inp, index, src = _make_test_data((8,), 0, torch.float32, "sum")

    with pytest.raises(IndexError, match="Dimension out of range"):
        flag_gems.scatter_reduce(inp, 1, index, src, "sum")


@pytest.mark.scatter_reduce_two_out
def test_scatter_reduce_out_dtype_mismatch():
    """Validate the error contract of aten::scatter_reduce.two_out for a wrong out dtype."""
    inp, index, src = _make_test_data((8,), 0, torch.float32, "sum")
    out = torch.empty_like(inp, dtype=torch.float16)

    with pytest.raises(RuntimeError, match="Expected out tensor to have dtype"):
        flag_gems.scatter_reduce_out(inp, 0, index, src, "sum", out=out)


# Odd index lengths exercise masked atomic lanes and the final partial build block.
@pytest.fixture(params=[(16385,), (2, 16385)], ids=["1d", "2d"])
def linked_product_inputs(request):
    shape = request.param
    torch.manual_seed(17)
    inp = torch.randn(shape, device=flag_gems.device).mul_(0.1).add_(1.0)
    src_shape = (*shape[:-1], shape[-1] + 19)
    src = torch.randn(src_shape, device=flag_gems.device).mul_(0.01).add_(1.0)
    index = torch.randint(
        0, shape[-1] // 2, shape, device=flag_gems.device, dtype=torch.int64
    )
    # Identity updates mixed with active lanes must not create duplicate links.
    src[..., ::3] = 1.0
    return inp, index, src


@pytest.mark.scatter_reduce_two
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("include_self", [True, False])
def test_scatter_reduce_prod_partial_blocks(linked_product_inputs, dtype, include_self):
    inp, index, src = linked_product_inputs
    inp, src = inp.to(dtype), src.to(dtype)
    ref_inp, ref_index, ref_src = _reference_inputs(inp, index, src)
    reference = torch.scatter_reduce(
        ref_inp,
        -1,
        ref_index,
        ref_src,
        "prod",
        include_self=include_self,
    )
    result = flag_gems.scatter_reduce(
        inp, -1, index, src, "prod", include_self=include_self
    )
    utils.gems_assert_close(result, reference, dtype)


@pytest.mark.scatter_reduce_two_
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("include_self", [True, False])
def test_scatter_reduce_inplace_prod_partial_blocks(
    linked_product_inputs, dtype, include_self
):
    inp, index, src = linked_product_inputs
    inp, src = inp.to(dtype), src.to(dtype)
    ref_inp, ref_index, ref_src = _reference_inputs(inp, index, src)
    reference = torch.scatter_reduce(
        ref_inp,
        -1,
        ref_index,
        ref_src,
        "prod",
        include_self=include_self,
    )
    result = flag_gems.scatter_reduce_(
        inp, -1, index, src, "prod", include_self=include_self
    )
    assert result is inp
    utils.gems_assert_close(result, reference, dtype)


@pytest.mark.scatter_reduce_two_out
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("include_self", [True, False])
def test_scatter_reduce_out_prod_partial_blocks(
    linked_product_inputs, dtype, include_self
):
    inp, index, src = linked_product_inputs
    inp, src = inp.to(dtype), src.to(dtype)
    ref_inp, ref_index, ref_src = _reference_inputs(inp, index, src)
    reference = torch.scatter_reduce(
        ref_inp,
        -1,
        ref_index,
        ref_src,
        "prod",
        include_self=include_self,
    )
    out = torch.empty_like(inp)
    result = flag_gems.scatter_reduce_out(
        inp, -1, index, src, "prod", include_self=include_self, out=out
    )
    assert result is out
    utils.gems_assert_close(result, reference, dtype)


@pytest.mark.scatter_reduce_two_
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("hygon", "thead"),
    reason="HCU/PPU short-row regression",
)
@pytest.mark.parametrize(
    "shape",
    [
        (2, 64),
        (2, 257),
        pytest.param(
            (2, 2049),
            marks=pytest.mark.skipif(
                flag_gems.vendor_name != "thead", reason="PPU wide-row regression"
            ),
        ),
    ],
    ids=["short", "medium", "wide"],
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("reduce", ["amax", "amin"])
@pytest.mark.parametrize("include_self", [True, False])
def test_scatter_reduce_inplace_extrema_special_values(
    shape, dtype, reduce, include_self
):
    inp = torch.full(shape, 3.0, dtype=dtype, device=flag_gems.device)
    src = torch.ones_like(inp)
    index = torch.arange(shape[1], device=flag_gems.device).repeat(shape[0], 1)
    src[:, :8] = torch.tensor(
        [float("nan"), float("inf"), float("-inf"), -0.0, 0.0, -2.0, 2.0, 1.0],
        dtype=dtype,
        device=flag_gems.device,
    )
    index[:, 5:8] = 5
    index[:, -1] = 5
    # A touched NaN participates only with include_self; an untouched NaN remains.
    inp[:, 8] = float("nan")
    inp[:, -1] = float("nan")
    reference = torch.scatter_reduce(
        inp.cpu().float(),
        -1,
        index.cpu(),
        src.cpu().float(),
        reduce,
        include_self=include_self,
    )
    result = flag_gems.scatter_reduce_(
        inp, -1, index, src, reduce, include_self=include_self
    )
    assert result is inp
    actual = result.cpu().float()
    torch.testing.assert_close(actual, reference, rtol=0, atol=0, equal_nan=True)
    zero_mask = reference == 0
    assert torch.equal(
        torch.signbit(actual[zero_mask]), torch.signbit(reference[zero_mask])
    )


@pytest.mark.parametrize(
    "variant",
    [
        pytest.param("functional", marks=pytest.mark.scatter_reduce_two),
        pytest.param("inplace", marks=pytest.mark.scatter_reduce_two_),
        pytest.param("out", marks=pytest.mark.scatter_reduce_two_out),
    ],
)
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("hygon", "thead"), reason="HCU/PPU sum contention"
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("include_self", [True, False])
def test_scatter_reduce_sum_contention(dtype, include_self, variant):
    torch.manual_seed(19)
    inp = torch.ones((64, 256), dtype=dtype, device=flag_gems.device)
    index = torch.randint(0, 32, (64, 255), device=flag_gems.device)
    src = torch.randint(-2, 3, (64, 269), device=flag_gems.device).to(dtype) * 0.25
    reference = torch.scatter_reduce(
        inp.cpu().float(),
        -1,
        index.cpu(),
        src.cpu().float(),
        "sum",
        include_self=include_self,
    )
    for _ in range(8):
        if variant == "functional":
            actual = flag_gems.scatter_reduce(
                inp, -1, index, src, "sum", include_self=include_self
            )
            assert actual.data_ptr() != inp.data_ptr()
        elif variant == "inplace":
            target = inp.clone()
            actual = flag_gems.scatter_reduce_(
                target, -1, index, src, "sum", include_self=include_self
            )
            assert actual is target
        else:
            target = torch.empty_like(inp)
            actual = flag_gems.scatter_reduce_out(
                inp, -1, index, src, "sum", include_self=include_self, out=target
            )
            assert actual is target
        torch.testing.assert_close(actual.cpu().float(), reference, rtol=0, atol=0)


@pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="PPU amin NaN regression")
@pytest.mark.parametrize(
    "variant",
    [
        pytest.param("functional", marks=pytest.mark.scatter_reduce_two),
        pytest.param("inplace", marks=pytest.mark.scatter_reduce_two_),
        pytest.param("out", marks=pytest.mark.scatter_reduce_two_out),
    ],
)
@pytest.mark.parametrize("layout", ["flat", "strided", "wide"])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("include_self", [True, False])
def test_scatter_reduce_amin_nan_layout(variant, layout, dtype, include_self):
    """Propagate source NaNs and preserve untouched input NaNs on PPU."""
    shape = {"flat": (31,), "strided": (2, 3, 5), "wide": (2, 8193)}[layout]
    inp = torch.full(shape, 2.0, dtype=dtype, device=flag_gems.device)
    if layout == "strided":
        inp = inp.transpose(0, 1)
    src = torch.ones_like(inp)
    index = torch.zeros(inp.shape, dtype=torch.int64, device=flag_gems.device)
    src[..., 0] = float("nan")
    src[..., 1] = -2.0
    src[..., 2] = -0.0
    src[..., 3] = float("inf")
    index[..., 3] = 3
    index[..., 1] = 1
    index[..., 2] = 2
    inp[..., -1] = float("nan")
    original = inp.clone()
    ref_inp, ref_index, ref_src = _reference_inputs(inp, index, src)
    expected = torch.scatter_reduce(
        ref_inp, -1, ref_index, ref_src, "amin", include_self=include_self
    )
    if variant == "functional":
        result = flag_gems.scatter_reduce(
            inp, -1, index, src, "amin", include_self=include_self
        )
        assert result.data_ptr() != inp.data_ptr()
    elif variant == "inplace":
        result = flag_gems.scatter_reduce_(
            inp, -1, index, src, "amin", include_self=include_self
        )
        assert result is inp
    else:
        out = torch.empty_like(inp)
        result = flag_gems.scatter_reduce_out(
            inp, -1, index, src, "amin", include_self=include_self, out=out
        )
        assert result is out
    utils.gems_assert_close(result, expected, inp.dtype, equal_nan=True)
    if variant != "inplace":
        torch.testing.assert_close(inp, original, rtol=0, atol=0, equal_nan=True)


@pytest.mark.scatter_reduce_two_
@pytest.mark.parametrize(
    "src_shape", [(32, 8, 4)] if cfg.QUICK_MODE else [(128, 16, 4), (256, 32, 8)]
)
@pytest.mark.parametrize(
    "inp_shape", [(64, 16, 8)] if cfg.QUICK_MODE else [(512, 128, 32), (1024, 64, 16)]
)
@pytest.mark.parametrize("dim", [0, 1, 2])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("reduce", ["sum", "prod", "amax", "amin", "mean"])
def test_scatter_reduce_two_(src_shape, inp_shape, dim, dtype, reduce):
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
    for i in range(1 if dim == 0 else m):
        for j in range(1 if dim == 1 else n):
            for k in range(1 if dim == 2 else o):
                ii = [i, j, k]
                ii[dim] = slice(0, index.size(dim) + 1)
                index[tuple(ii)] = torch.randperm(size_dim)[0:index_size_dim]

    ref_inp = utils.to_reference(inp.clone(), upcast=True)
    ref_index = utils.to_reference(index)
    ref_src = utils.to_reference(src, upcast=True)
    ref_out = ref_inp.scatter_reduce_(dim, ref_index, ref_src, reduce=reduce)
    res_out = flag_gems.scatter_reduce_(inp, dim, index, src, reduce=reduce)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="Kunlunxin TLE fast-path index validation",
)
@pytest.mark.parametrize(
    "variant",
    [
        pytest.param("functional", marks=pytest.mark.scatter_reduce_two),
        pytest.param("inplace", marks=pytest.mark.scatter_reduce_two_),
        pytest.param("out", marks=pytest.mark.scatter_reduce_two_out),
    ],
)
@pytest.mark.parametrize("bad_index", [-1, 64, 2**32])
def test_scatter_reduce_tle_fast_path_invalid_index(variant, bad_index):
    """Reject out-of-range int64 indices before the fast path addresses memory."""
    shape = (64, 64)
    inp = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    src = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    index = torch.zeros(shape, dtype=torch.int64, device=flag_gems.device)
    index[0, 0] = bad_index
    original_inp = inp.clone()
    with pytest.raises(RuntimeError, match="out of bounds"):
        if variant == "functional":
            flag_gems.scatter_reduce(inp, 1, index, src, "sum")
        elif variant == "inplace":
            flag_gems.scatter_reduce_(inp, 1, index, src, "sum")
        else:
            out = torch.empty_like(inp)
            flag_gems.scatter_reduce_out(inp, 1, index, src, "sum", out=out)
    if variant != "inplace":
        torch.testing.assert_close(inp, original_inp, rtol=0, atol=0)
