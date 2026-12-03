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

device = flag_gems.device


@pytest.mark.full
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize(
    "dtype", utils.BOOL_TYPES + utils.ALL_INT_DTYPES + utils.ALL_FLOAT_DTYPES
)
@pytest.mark.parametrize("fill_value", [3.1415926, 2, False])
def test_full(shape, dtype, fill_value):
    # without dtype
    ref_out = torch.full(shape, fill_value, device="cpu" if cfg.TO_CPU else device)

    res_out = flag_gems.full(shape, fill_value, device=flag_gems.device)

    utils.gems_assert_equal(res_out, ref_out)

    # with dtype
    ref_out = torch.full(
        shape, fill_value, dtype=dtype, device="cpu" if cfg.TO_CPU else device
    )

    res_out = flag_gems.full(shape, fill_value, dtype=dtype, device=flag_gems.device)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.full
@pytest.mark.skipif(not utils.fp64_is_supported, reason="requires FP64 kernel support")
@pytest.mark.parametrize("dtype", [None, torch.float64])
@pytest.mark.parametrize("fill_value", [1.0000000000001, -0.0])
def test_full_float64_preserves_scalar_bits(dtype, fill_value):
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        expected = torch.full((7,), fill_value, dtype=dtype, device="cpu")
        actual = flag_gems.full((7,), fill_value, dtype=dtype, device=device)
        assert actual.dtype == torch.float64
        torch.testing.assert_close(
            actual.cpu().view(torch.int64), expected.view(torch.int64)
        )
    finally:
        torch.set_default_dtype(previous_dtype)
