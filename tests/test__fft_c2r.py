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
    CASES_1D = [(8,), (4, 16)]
    CASES_2D = [(4, 8)]
    NORMS = [0, 2]
else:
    CASES_1D = [(7,), (8,), (4, 16), (2, 5, 32), (8, 64)]
    CASES_2D = [(4, 8), (2, 7, 15)]
    NORMS = [0, 1, 2]


@pytest.mark.fft_c2r
@pytest.mark.parametrize("real_shape", CASES_1D)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("normalization", NORMS)
def test__fft_c2r_1d(real_shape, dtype, normalization):
    if dtype == torch.float64 and (
        not utils.fp64_is_supported or flag_gems.vendor_name == "ascend"
    ):
        pytest.skip("float64 FFT is not supported on this device")
    x_real = torch.randn(real_shape, dtype=dtype, device=flag_gems.device)
    dim = [x_real.ndim - 1]
    z = torch.ops.aten._fft_r2c(x_real, dim, 0, True)
    last_dim_size = real_shape[-1]
    ref_z = utils.to_reference(z)
    ref_out = torch.ops.aten._fft_c2r(ref_z, dim, normalization, last_dim_size)
    res_out = flag_gems._fft_c2r(z, dim, normalization, last_dim_size)
    utils.gems_assert_close(
        res_out, ref_out, dtype, equal_nan=True, reduce_dim=last_dim_size
    )


@pytest.mark.fft_c2r
@pytest.mark.parametrize("real_shape", CASES_2D)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("normalization", NORMS)
def test__fft_c2r_2d(real_shape, dtype, normalization):
    if dtype == torch.float64 and (
        not utils.fp64_is_supported or flag_gems.vendor_name == "ascend"
    ):
        pytest.skip("float64 FFT is not supported on this device")
    x_real = torch.randn(real_shape, dtype=dtype, device=flag_gems.device)
    dim = [x_real.ndim - 2, x_real.ndim - 1]
    z = torch.ops.aten._fft_r2c(x_real, dim, 0, True)
    last_dim_size = real_shape[-1]
    ref_z = utils.to_reference(z)
    ref_out = torch.ops.aten._fft_c2r(ref_z, dim, normalization, last_dim_size)
    res_out = flag_gems._fft_c2r(z, dim, normalization, last_dim_size)
    utils.gems_assert_close(
        res_out,
        ref_out,
        dtype,
        equal_nan=True,
        reduce_dim=real_shape[-2] * last_dim_size,
    )
