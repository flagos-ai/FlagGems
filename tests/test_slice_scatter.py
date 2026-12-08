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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    REGULAR_DIM_SHAPE_STRIDES = [(1, *utils.CONTIGUOUS_SHAPE_STRIDES_2D[1])]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    REGULAR_DIM_SHAPE_STRIDES = list(
        (random.randint(0, len(shape) - 1), shape, stride)
        for shape, stride in utils.CONTIGUOUS_SHAPE_STRIDES_2D
    )

random.seed(time.time() // 100)


@pytest.mark.slice_scatter
@pytest.mark.parametrize(("dim", "shape", "stride"), REGULAR_DIM_SHAPE_STRIDES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("start", [16, 64])
@pytest.mark.parametrize("end", [1024, 256])
@pytest.mark.parametrize("step", [1, 2])
def test_slice_scatter(shape, stride, dim, dtype, start, end, step):
    inp = torch.empty_strided(shape, stride, dtype=dtype, device=flag_gems.device)
    inp.copy_(1)

    valid_shape = list(inp.shape)
    size = valid_shape[dim]

    start = start % size
    end = end % (size + 1)

    if end < start:
        end, start = start, end
    elif end == start:
        end = size

    valid_shape[dim] = (end - start + step - 1) // step

    src = torch.rand(valid_shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp)
    ref_src = utils.to_reference(src)
    ref_out = torch.slice_scatter(
        ref_inp, dim=dim, src=ref_src, start=start, end=end, step=step
    )

    res_out = flag_gems.slice_scatter(
        inp, dim=dim, src=src, start=start, end=end, step=step
    )

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.slice_scatter
def testslice_scatter_with_self_overlapping_input():
    inp = torch.randn((3, 1), device=flag_gems.device).broadcast_to((3, 8))
    src = torch.rand((3, 4), device=flag_gems.device)

    start = 0
    end = 8
    step = 2
    dim = 1
    ref_inp = utils.to_reference(inp)
    ref_src = utils.to_reference(src)
    ref_out = torch.slice_scatter(
        ref_inp, dim=dim, src=ref_src, start=start, end=end, step=step
    )
    res_out = flag_gems.slice_scatter(
        inp, dim=dim, src=src, start=start, end=end, step=step
    )

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.slice_scatter
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("dim", [0, 1, -1])
@pytest.mark.parametrize(
    "start,end,step",
    [
        pytest.param(None, None, 1, id="omitted-bounds"),
        pytest.param(0, 0, 1, id="explicit-zero-end"),
        pytest.param(None, 0, 1, id="zero-end-omitted-start"),
        pytest.param(-3, None, 1, id="negative-start"),
        pytest.param(None, -1, 1, id="negative-end"),
        pytest.param(-5, -1, 2, id="negative-bounds-with-step"),
        pytest.param(-100, 4, 1, id="clamped-start"),
        pytest.param(1, 100, 1, id="clamped-end"),
        pytest.param(-100, 100, 2, id="clamped-bounds-with-step"),
        pytest.param(100, None, 1, id="start-past-extent"),
        pytest.param(None, -100, 1, id="end-before-extent"),
        pytest.param(4, 2, 1, id="reversed-bounds"),
        pytest.param(2, 2, 1, id="equal-bounds"),
        pytest.param(0, None, 100, id="step-past-extent"),
        pytest.param(None, 2**63 - 1, 1, id="max-int64-end"),
        pytest.param(-(2**63), None, 1, id="min-int64-start"),
    ],
)
def test_slice_scatter_normalized_bounds(dtype, dim, start, end, step):
    ref_inp = torch.arange(18, dtype=dtype).reshape(3, 6)
    index = [slice(None)] * ref_inp.ndim
    index[dim] = slice(start, end, step)
    sliced = ref_inp[tuple(index)]
    ref_src = (torch.arange(sliced.numel(), dtype=dtype) + 100).reshape(sliced.shape)
    ref_out = torch.slice_scatter(ref_inp, ref_src, dim, start, end, step)

    inp = ref_inp.to(flag_gems.device)
    src = ref_src.to(flag_gems.device)
    with flag_gems.use_gems(include=["slice_scatter"]):
        res_out = torch.slice_scatter(inp, src, dim, start, end, step)

    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp, ref_inp)
    utils.gems_assert_equal(src, ref_src)
    assert res_out.data_ptr() != inp.data_ptr()


@pytest.mark.slice_scatter
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(0, 6), (3, 0), (0, 0)])
@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("start,end", [(None, None), (0, 0), (-100, 100), (4, 2)])
def test_slice_scatter_empty_input(dtype, shape, dim, start, end):
    ref_inp = torch.empty(shape, dtype=dtype)
    index = [slice(None)] * ref_inp.ndim
    index[dim] = slice(start, end)
    ref_src = torch.empty_like(ref_inp[tuple(index)])
    ref_out = torch.slice_scatter(ref_inp, ref_src, dim, start, end)

    inp = ref_inp.to(flag_gems.device)
    src = ref_src.to(flag_gems.device)
    with flag_gems.use_gems(include=["slice_scatter"]):
        res_out = torch.slice_scatter(inp, src, dim, start, end)

    utils.gems_assert_equal(res_out, ref_out)
    assert res_out is not inp


@pytest.mark.slice_scatter
@pytest.mark.parametrize(
    "shape,src_shape,start,end",
    [
        ((3, 6), (3, 1), 0, 0),
        ((3, 6), (3, 6), 100, None),
        ((3, 0), (3, 1), None, None),
        ((3, 6), (3, 2), -3, None),
    ],
)
def test_slice_scatter_normalized_src_shape(shape, src_shape, start, end):
    ref_inp = torch.zeros(shape)
    ref_src = torch.zeros(src_shape)
    with pytest.raises(RuntimeError):
        torch.slice_scatter(ref_inp, ref_src, 1, start, end)

    inp = ref_inp.to(flag_gems.device)
    src = ref_src.to(flag_gems.device)
    with flag_gems.use_gems(include=["slice_scatter"]):
        with pytest.raises(AssertionError, match="Expected src to have a size"):
            torch.slice_scatter(inp, src, 1, start, end)
