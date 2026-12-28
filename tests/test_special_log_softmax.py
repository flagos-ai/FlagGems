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


@pytest.mark.special_log_softmax
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_log_softmax(dtype):
    # Test with dim=1, which is the most common case
    x = torch.randn(32, 64, dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x)
    ref_out = torch.special.log_softmax(ref_x, dim=1)
    res_out = flag_gems.special_log_softmax(x, dim=1)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_log_softmax
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_log_softmax_large_n(dtype):
    # Test large N cases
    x = torch.randn(1, 8192, dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x)
    ref_out = torch.special.log_softmax(ref_x, dim=1)
    res_out = flag_gems.special_log_softmax(x, dim=1)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_log_softmax
@pytest.mark.parametrize(
    "shape, dim",
    [
        ((5,), 0),
        ((5, 2), 0),
        ((5, 2), -2),
        ((3, 5, 9), 0),
        ((3, 5, 9), 1),
        ((3, 5, 9), -2),
        ((3, 5, 9), 2),
        ((3, 5, 1), 1),
        ((16, 64, 512), 1),
        ((2, 3, 7, 5), 1),
        ((2, 3, 7, 5), 2),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_log_softmax_non_inner_dims(shape, dim, dtype):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x)
    ref_out = torch.special.log_softmax(ref_x, dim=dim)
    res_out = flag_gems.special_log_softmax(x, dim=dim)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_log_softmax
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_log_softmax_non_contiguous_and_large_k(dtype):
    # Non-contiguous transposed view
    x = torch.randn(8, 12, 6, dtype=dtype, device=flag_gems.device).transpose(0, 2)
    ref_x = utils.to_reference(x, True)
    for dim in (0, 1, 2):
        ref_out = torch.special.log_softmax(ref_x, dim=dim)
        res_out = flag_gems.special_log_softmax(x, dim=dim)
        utils.gems_assert_close(res_out, ref_out, dtype)

    # Both dispatch paths need more than one row/tile per program on bounded grids.
    x_tall = torch.randn(70000, 4, dtype=dtype, device=flag_gems.device)
    ref_tall = torch.special.log_softmax(utils.to_reference(x_tall, True), dim=1)
    utils.gems_assert_close(
        flag_gems.special_log_softmax(x_tall, dim=1), ref_tall, dtype
    )

    # K > 65535 (exceeds CUDA gridDim.y limit when not linearized)
    x_wide = torch.randn(4, 70000, dtype=dtype, device=flag_gems.device)
    ref_wide = utils.to_reference(x_wide, True)
    ref_out = torch.special.log_softmax(ref_wide, dim=0)
    res_out = flag_gems.special_log_softmax(x_wide, dim=0)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_log_softmax
def test_special_log_softmax_empty_scalar_and_dtype():
    # Empty tensors along reduction and non-reduction dims
    for shape, dim in (((0, 5), 0), ((0, 5), 1), ((5, 0), 1)):
        x = torch.empty(shape, dtype=torch.float32, device=flag_gems.device)
        res_out = flag_gems.special_log_softmax(x, dim=dim)
        ref_out = torch.special.log_softmax(utils.to_reference(x), dim=dim)
        assert res_out.shape == ref_out.shape
        assert res_out.dtype == ref_out.dtype

    # 0-D scalar tensor
    for dim in (0, -1):
        s = torch.tensor(3.5, dtype=torch.float32, device=flag_gems.device)
        res_out = flag_gems.special_log_softmax(s, dim=dim)
        ref_out = torch.special.log_softmax(utils.to_reference(s), dim=dim)
        utils.gems_assert_close(res_out, ref_out, torch.float32)

    # Explicit dtype override on non-inner dim
    x = torch.randn(5, 7, dtype=torch.float16, device=flag_gems.device)
    ref_out = torch.special.log_softmax(
        utils.to_reference(x), dim=0, dtype=torch.float32
    )
    res_out = flag_gems.special_log_softmax(x, dim=0, dtype=torch.float32)
    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32)
