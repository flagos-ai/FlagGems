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

from . import accuracy_utils as utils

ROLL_SHIFTS_DIMS = [
    (1, 0),
    (-1, 0),
    (2, -1),
    (3, 1),
]


@pytest.mark.roll
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.ALL_INT_DTYPES)
@pytest.mark.parametrize("shifts_dims", ROLL_SHIFTS_DIMS)
def test_roll_single_dim(shape, dtype, shifts_dims):
    shifts, dims = shifts_dims
    ndim = len(shape)
    # Adjust dims if it's out of range for this shape
    if dims >= ndim or dims < -ndim:
        # Skip test if dims is out of range for the specified shape
        return

    if dtype in utils.ALL_FLOAT_DTYPES:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randint(-1000, 1000, shape, device=flag_gems.device).to(dtype)
    ref_inp = utils.to_reference(inp, False)

    ref_out = torch.roll(ref_inp, shifts, dims)
    res_out = flag_gems.roll(inp, shifts, dims)

    utils.gems_assert_equal(res_out, ref_out)


ROLL_MULTI_DIMS = [
    ((1, 2), (0, 1)),
    ((-1, 1), (0, -1)),
    ((2, -2), (-2, -1)),
]


@pytest.mark.roll
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("shifts_dims", ROLL_MULTI_DIMS)
def test_roll_multi_dims(shape, dtype, shifts_dims):
    shifts, dims = shifts_dims
    ndim = len(shape)
    # Check all dims are valid for this shape
    for d in dims:
        if d >= ndim or d < -ndim:
            # Skip the case when dims is out of range for the shape
            return

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, False)

    ref_out = torch.roll(ref_inp, shifts, dims)
    res_out = flag_gems.roll(inp, shifts, dims)

    utils.gems_assert_equal(res_out, ref_out)


ROLL_FLATTEN_SHIFTS = [1, -1, 5, -3]


@pytest.mark.roll
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("shifts", ROLL_FLATTEN_SHIFTS)
def test_roll_flatten(shape, dtype, shifts):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, False)

    # Roll without specifying dims (flatten case)
    ref_out = torch.roll(ref_inp, shifts)
    res_out = flag_gems.roll(inp, shifts)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.roll
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_roll_with_non_dense_input(shape, dtype):
    if len(shape) < 2:
        # Need at least 2D for non-dense test
        return

    shape_dilated = tuple(item * 2 for item in shape)
    inp = torch.randn(shape_dilated, dtype=dtype, device=flag_gems.device)[::2, ::2]
    ref_inp = utils.to_reference(inp, False)

    shifts = 2
    dims = 0

    ref_out = torch.roll(ref_inp, shifts, dims)
    res_out = flag_gems.roll(inp, shifts, dims)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.roll
@pytest.mark.parametrize(
    "shape,strided,shifts,dims",
    [
        ((9, 11), False, (2, -3), (0, -1)),
        ((9, 11), True, (2, -3), (0, -1)),
        ((9, 11), True, 2**40 + 1, None),
        ((9, 11), True, (2, -2), (1, -1)),
        ((9, 11), False, 0, 1),
        ((0, 11), False, (1, 3), (0, 1)),
    ],
)
def test_roll_int16_edges(shape, strided, shifts, dims):
    ref_inp = torch.arange(shape[0] * shape[1], dtype=torch.int16).reshape(shape)
    if ref_inp.numel():
        ref_inp[0, 0] = torch.iinfo(torch.int16).min
        ref_inp[0, 2] = torch.iinfo(torch.int16).max
    inp = ref_inp.to(flag_gems.device)
    if strided:
        ref_inp, inp = ref_inp.t()[::2, :], inp.t()[::2, :]
    kwargs = {"shifts": shifts}
    if dims is not None:
        kwargs["dims"] = dims
    ref_out = torch.roll(ref_inp, **kwargs)
    out = flag_gems.roll(inp, **kwargs)
    utils.gems_assert_equal(out, ref_out)
    if inp.numel():
        assert inp.untyped_storage().data_ptr() != out.untyped_storage().data_ptr()
    utils.gems_assert_equal(inp, ref_inp)


@pytest.mark.roll
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend layout regression"
)
@pytest.mark.parametrize(
    "shape,memory_format",
    [((2, 3, 4, 5), torch.channels_last), ((2, 3, 4, 5, 6), torch.channels_last_3d)],
)
def test_roll_ascend_channels_last(shape, memory_format):
    ref_inp = torch.empty(shape, dtype=torch.int16, memory_format=memory_format)
    ref_inp.random_(-32768, 32767)
    inp = ref_inp.to(flag_gems.device)
    assert inp.is_contiguous(memory_format=memory_format)
    for shifts, dims in ((1, 1), ((2, 1), (1, -1)), (7, None)):
        reference = (
            torch.roll(ref_inp, shifts)
            if dims is None
            else torch.roll(ref_inp, shifts, dims)
        )
        actual = flag_gems.roll(inp, shifts, dims)
        utils.gems_assert_equal(actual, reference)
        assert actual.stride() == reference.stride()
