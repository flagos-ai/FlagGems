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


@pytest.mark.range
@pytest.mark.parametrize("start", utils.ARANGE_START)
@pytest.mark.parametrize("end", [8, 16, 32])
# torch.range does not support bfloat16 on CUDA
@pytest.mark.parametrize(
    "dtype", utils.PRIMARY_FLOAT_DTYPES + utils.ALL_INT_DTYPES + [None]
)
def test_range(start, end, dtype):
    if flag_gems.vendor_name == "ascend" and not cfg.TO_CPU and dtype == torch.int16:
        pytest.skip("Ascend native range does not support int16 output")
    if flag_gems.vendor_name == "enflame" and not cfg.TO_CPU and dtype == torch.int64:
        pytest.skip("enflame native aten::range.step aborts on int64 device output")
    expected_device = torch.empty(0, device=device).device
    ref_out = utils.to_reference(
        torch.range(
            start,
            end,
            dtype=dtype,
            device="cpu" if cfg.TO_CPU else device,
        )
    )
    result_dtype = torch.get_default_dtype() if dtype is None else dtype
    res_out = flag_gems.range(start, end, dtype=result_dtype, device=device)
    assert res_out.device == expected_device
    assert res_out.dtype == ref_out.dtype
    assert res_out.shape == ref_out.shape
    utils.gems_assert_equal(res_out, ref_out)
