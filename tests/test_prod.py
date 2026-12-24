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
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    DIM_LIST = [0]
    KEEPDIM = [True]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    DIM_LIST = [0, 1]
    KEEPDIM = [True, False]


@pytest.mark.prod
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_prod(shape, dtype):
    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.prod(ref_inp)
    res_out = flag_gems.prod(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


# TODO: failed at (200, 40999, 3), while successed at this shape in mean_dim
@pytest.mark.prod_dim_int
@pytest.mark.parametrize("shape", utils.REDUCTION_SMALL_SHAPES)
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.parametrize("dim", DIM_LIST)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_prod_dim_int(shape, dim, keepdim, dtype):
    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.prod(ref_inp, dim=dim, keepdim=keepdim)
    res_out = flag_gems.prod_dim(inp, dim=dim, keepdim=keepdim)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.prod
@pytest.mark.parametrize(
    "shape, dim",
    [
        ((4, 8, 4096), 1),  # non-inner: K = 4096 spans multiple K tiles
        ((4, 4096, 8), 1),  # non-inner: N = 4096 exercises the reduction loop
        ((8, 4096), 1),  # inner: N = 4096 exercises the reduction loop
        ((4096, 8), 0),  # non-inner via the outer dim
    ],
)
@pytest.mark.parametrize("keepdim", [False, True])
def test_prod_dim_multi_tile(shape, dim, keepdim):
    # Values near 1 keep the product finite over large reduction sizes.
    inp = torch.rand(shape, dtype=torch.float32, device=flag_gems.device) * 0.4 + 0.8
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.prod(ref_inp, dim=dim, keepdim=keepdim)
    res_out = flag_gems.prod_dim(inp, dim=dim, keepdim=keepdim)

    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.sum
@pytest.mark.sum_dim
@pytest.mark.prod
@pytest.mark.prod_dim
@pytest.mark.parametrize("name", ["sum", "prod"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("dim", [None, 1])
def test_reduction_integer_reductions(name, dtype, dim):
    values = [[2**30, 2**30]] if name == "sum" else [[16777217, 1]]
    x = torch.tensor(values, dtype=dtype, device=flag_gems.device)
    kwargs = {} if dim is None else {"dim": dim}
    expected = getattr(torch, name)(x.cpu(), **kwargs)
    actual = getattr(flag_gems, name if dim is None else name + "_dim")(x, **kwargs)
    assert actual.dtype == expected.dtype
    _exact_actual = actual.cpu()
    _exact_expected = expected
    assert _exact_actual.dtype == expected.dtype == _exact_expected.dtype
    assert _exact_actual.device == _exact_expected.device
    utils.gems_assert_equal(_exact_actual, _exact_expected)


@pytest.mark.prod_dim
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("ascend", "metax"), reason="Typed product override"
)
@pytest.mark.parametrize("dtype", [None, torch.int64, torch.int32])
def test_integer_product_override_non_inner(dtype):
    host = torch.tensor([[16777217, -16777217], [3, 2]], dtype=torch.int32)
    expected = torch.prod(host, dim=0, keepdim=True, dtype=dtype)
    actual = flag_gems.prod_dim(host.to(flag_gems.device), 0, True, dtype=dtype)
    assert actual.dtype == expected.dtype
    utils.gems_assert_equal(actual.cpu(), expected)
