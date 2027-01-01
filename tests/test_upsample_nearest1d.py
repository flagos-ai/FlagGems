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

random.seed(time.time() // 100)


@pytest.mark.upsample_nearest1d
@pytest.mark.parametrize("scale", [2, 2.5, 0.3, 0.7])
@pytest.mark.parametrize("shape", utils.UPSAMPLE_SHAPES_1D)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_upsample_nearest1d(dtype, shape, scale):
    input = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_i = utils.to_reference(input).to(torch.float32)
    output_size = [int(input.shape[i + 2] * scale) for i in range(1)]

    ref_out = torch._C._nn.upsample_nearest1d(ref_i, output_size=output_size).to(dtype)

    res_out = flag_gems.upsample_nearest1d(input, output_size=output_size)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.upsample_nearest1d
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX strided views")
@pytest.mark.parametrize(
    "channels,width,target,scale",
    [
        (9, 542, 260160, 480.0),
        (256, 2240, 11200, 5.0),
        (3, 17, 42, 2.5),
        (7, 71, 41, None),
        (2, 33, 33, None),
    ],
)
@pytest.mark.parametrize("expanded", [False, True])
def test_metax_strided_nearest1d(channels, width, target, scale, expanded):
    if expanded:
        x = torch.randn(1, 1, width, device=flag_gems.device).expand(2, channels, width)
    else:
        x = torch.randn(2, width + 1, channels, device=flag_gems.device)[
            :, 1:
        ].transpose(1, 2)
    expected = torch.ops.aten.upsample_nearest1d.default(
        utils.to_reference(x), [target], scale
    )
    actual = flag_gems.upsample_nearest1d(x, [target], scale)
    assert actual.is_contiguous() and actual.dtype == x.dtype
    utils.gems_assert_equal(actual, expected)


@pytest.mark.upsample_nearest1d
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX strided views")
@pytest.mark.parametrize("expanded", [False, True])
def test_metax_strided_nearest1d_neg_view(expanded):
    x = torch.randn(2, 21, 4, device=flag_gems.device)
    x = x[:1, :, 0].expand(2, 4, 21) if expanded else x.transpose(1, 2)
    expected = torch.ops.aten.upsample_nearest1d.default(
        utils.to_reference(-x), [53], None
    )
    view = x._neg_view()
    assert view.is_neg() and not view.is_contiguous()
    output = flag_gems.upsample_nearest1d(view, [53], None)
    utils.gems_assert_equal(output, expected)
