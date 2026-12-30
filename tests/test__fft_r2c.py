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
    SHAPES_1D = [(8,), (4, 16)]
    SHAPES_2D = [(4, 8)]
    NORMS = [0, 2]
else:
    SHAPES_1D = [(7,), (8,), (4, 16), (2, 5, 32), (8, 64)]
    SHAPES_2D = [(4, 8), (2, 7, 15)]
    NORMS = [0, 1, 2]


@pytest.mark.fft_r2c
@pytest.mark.parametrize("shape", SHAPES_1D)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("normalization", NORMS)
@pytest.mark.parametrize("onesided", [True, False])
def test__fft_r2c_1d(shape, dtype, normalization, onesided):
    if dtype == torch.float64 and (
        not utils.fp64_is_supported or flag_gems.vendor_name == "ascend"
    ):
        pytest.skip("float64 FFT is not supported on this device")
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    dim = [x.ndim - 1]
    ref_x = utils.to_reference(x)
    ref_out = torch.ops.aten._fft_r2c(ref_x, dim, normalization, onesided)
    res_out = flag_gems._fft_r2c(x, dim, normalization, onesided)
    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_close(
        torch.view_as_real(res_out),
        torch.view_as_real(ref_out),
        dtype,
        equal_nan=True,
        reduce_dim=shape[-1],
    )


@pytest.mark.fft_r2c
@pytest.mark.parametrize("shape", SHAPES_2D)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("normalization", NORMS)
@pytest.mark.parametrize("onesided", [True, False])
def test__fft_r2c_2d(shape, dtype, normalization, onesided):
    if dtype == torch.float64 and (
        not utils.fp64_is_supported or flag_gems.vendor_name == "ascend"
    ):
        pytest.skip("float64 FFT is not supported on this device")
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    dim = [x.ndim - 2, x.ndim - 1]
    ref_x = utils.to_reference(x)
    ref_out = torch.ops.aten._fft_r2c(ref_x, dim, normalization, onesided)
    res_out = flag_gems._fft_r2c(x, dim, normalization, onesided)
    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_close(
        torch.view_as_real(res_out),
        torch.view_as_real(ref_out),
        dtype,
        equal_nan=True,
        reduce_dim=shape[-2] * shape[-1],
    )
