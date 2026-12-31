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
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES

MAXPOOL1D_CONFIGS = [
    # (shape, kernel_size, stride, padding, dilation, ceil_mode)
    ((4, 3, 32), 3, 2, 1, 1, False),
    ((8, 16, 28), 5, 2, 1, 1, False),
    ((1, 1, 7), 2, 1, 0, 1, False),
    ((1, 64, 56), 3, 2, 1, 1, False),
    ((2, 8, 16), 2, 2, 0, 1, False),
    ((2, 8, 20), 2, 2, 1, 1, False),
    ((4, 3, 32), 3, 2, 1, 2, False),
    ((4, 3, 33), 3, 2, 0, 1, True),
    ((3, 5, 100), 4, 4, 0, 1, False),
]


@pytest.mark.max_pool1d
@pytest.mark.parametrize(
    "shape, kernel_size, stride, padding, dilation, ceil_mode",
    MAXPOOL1D_CONFIGS,
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_max_pool1d(shape, kernel_size, stride, padding, dilation, ceil_mode, dtype):
    if flag_gems.vendor_name == "ascend" and not utils.TO_CPU and dilation != 1:
        pytest.skip("Ascend native max_pool1d reference only supports dilation=1")

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.ops.aten.max_pool1d(
        ref_inp,
        kernel_size=[kernel_size],
        stride=[stride],
        padding=[padding],
        dilation=[dilation],
        ceil_mode=ceil_mode,
    )

    expected = (inp.device, inp.dtype, ref_out.shape)
    res_out = flag_gems.max_pool1d(
        inp,
        kernel_size=[kernel_size],
        stride=[stride],
        padding=[padding],
        dilation=[dilation],
        ceil_mode=ceil_mode,
    )

    assert isinstance(res_out, torch.Tensor)
    assert (res_out.device, res_out.dtype, res_out.shape) == expected
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.max_pool1d
@pytest.mark.parametrize(
    "shape, kernel_size, stride, padding, dilation, ceil_mode",
    MAXPOOL1D_CONFIGS,
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_max_pool1d_default_stride(
    shape, kernel_size, stride, padding, dilation, ceil_mode, dtype
):
    """Test max_pool1d with default stride (stride=[] means stride=kernel_size)."""
    if flag_gems.vendor_name == "ascend" and not utils.TO_CPU and dilation != 1:
        pytest.skip("Ascend native max_pool1d reference only supports dilation=1")

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.ops.aten.max_pool1d(
        ref_inp,
        kernel_size=[kernel_size],
        padding=[padding],
        dilation=[dilation],
        ceil_mode=ceil_mode,
    )

    expected = (inp.device, inp.dtype, ref_out.shape)
    res_out = flag_gems.max_pool1d(
        inp,
        kernel_size=[kernel_size],
        padding=[padding],
        dilation=[dilation],
        ceil_mode=ceil_mode,
    )

    assert isinstance(res_out, torch.Tensor)
    assert (res_out.device, res_out.dtype, res_out.shape) == expected
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.max_pool1d
@pytest.mark.parametrize(
    "shape, kernel_size, stride, padding, dilation",
    [
        ((16, 37), 3, 2, 1, 1),
        ((1, 1, 8193), 3, 2, 1, 1),
        ((1, 1, 8200), 3, 5000, 1, 1),
        ((1, 1, 129), 3, 2, 1, 2),
    ],
)
def test_max_pool1d_extended_kernel_branches(
    shape, kernel_size, stride, padding, dilation
):
    if flag_gems.vendor_name != "ascend" and stride > 1024:
        pytest.skip("Ascend extended large-stride kernel branch test")
    inp = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    if flag_gems.vendor_name == "ascend" and dilation != 1:
        ref_inp = inp.cpu()
    else:
        ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.max_pool1d(
        ref_inp,
        kernel_size=[kernel_size],
        stride=[stride],
        padding=[padding],
        dilation=[dilation],
        ceil_mode=False,
    )
    result = flag_gems.max_pool1d(
        inp,
        kernel_size=[kernel_size],
        stride=[stride],
        padding=[padding],
        dilation=[dilation],
        ceil_mode=False,
    )
    utils.gems_assert_equal(result, ref_out)


@pytest.mark.max_pool1d
def test_max_pool1d_noncontiguous_special_values():
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend-specific -inf/NaN propagation check")
    base = torch.full(
        (2, 3, 64), float("-inf"), dtype=torch.float32, device=flag_gems.device
    )
    base[..., 10] = float("nan")
    inp = base.transpose(1, 2)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.max_pool1d(
        ref_inp, kernel_size=[3], stride=[2], padding=[1]
    )
    result = flag_gems.max_pool1d(inp, kernel_size=[3], stride=[2], padding=[1])
    utils.gems_assert_equal(result, ref_out, equal_nan=True)


@pytest.mark.max_pool1d
def test_max_pool1d_rejects_excessive_padding():
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend-specific ATen padding bound validation")
    inp = torch.randn((1, 1, 8), dtype=torch.float32, device=flag_gems.device)
    with pytest.raises((ValueError, RuntimeError), match="padding"):
        flag_gems.max_pool1d(inp, kernel_size=[3], stride=[1], padding=[3])
