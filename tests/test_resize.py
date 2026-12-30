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

# (src_shape, dst_shape): resize flattens or reshapes without changing total elements
RESIZE_SHAPES = [
    ((1024, 1024), [1048576]),
    ((20, 320, 15), [96000]),
    ((16, 128, 64, 60), [16, 128, 64, 60]),
]


@pytest.mark.resize
@pytest.mark.parametrize("src_shape, dst_shape", RESIZE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_resize(src_shape, dst_shape, dtype):
    inp = torch.randn(src_shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.ops.aten.resize(ref_inp, dst_shape)
    res_out = flag_gems.resize(inp, dst_shape)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.resize_
@pytest.mark.parametrize("src_shape, dst_shape", RESIZE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_resize_(src_shape, dst_shape, dtype):
    inp = torch.randn(src_shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    torch.ops.aten.resize_(ref_inp, dst_shape)
    flag_gems.resize_(inp, dst_shape)

    utils.gems_assert_close(inp, ref_inp, dtype)


@pytest.mark.resize_
@pytest.mark.skipif(
    flag_gems.resize_.__module__ != "flag_gems.ops.resize", reason="Generic resize_"
)
@pytest.mark.parametrize(
    "size, memory_format",
    [
        ((3,), None),
        ((1, 3), None),
        ((0,), None),
        ((4, 3), None),
        ((3,), torch.contiguous_format),
        ((1, 2, 2, 2), torch.channels_last),
        ((1, 2, 1, 2, 2), torch.channels_last_3d),
    ],
)
def test_resize_view_preserves_storage_offset(size, memory_format):
    reference = torch.arange(12, dtype=torch.float32)
    backing = reference.to(flag_gems.device, copy=True)
    expected = reference[2::4]
    view = backing[2::4]
    expected.resize_(size, memory_format=memory_format)
    result = flag_gems.resize_(view, size, memory_format=memory_format)

    assert result is view
    assert view.shape == expected.shape
    assert view.stride() == expected.stride()
    assert view.storage_offset() == expected.storage_offset()
    # A write through the resized view must still touch the same backing
    # elements. Do not compare uninitialized values after storage growth.
    expected.fill_(-1)
    view.fill_(-1)
    utils.gems_assert_equal(backing, reference)
    utils.gems_assert_equal(view, expected)
