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


@pytest.mark.flipud
@pytest.mark.parametrize(
    "shape",
    [(0,), (1,), (7,), (0, 3), (1, 4), (2, 3), (32, 64), (4, 3, 5), (2, 3, 4, 5)],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_accuracy_flipud(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, False)
    original = utils.to_reference(inp.clone(), False)

    expected = torch.flipud(ref_inp)
    result = flag_gems.flipud(inp)

    utils.gems_assert_equal(result, expected)
    utils.gems_assert_equal(inp, original)
    assert result.shape == inp.shape
    assert result.stride() == expected.stride()
    if inp.numel() > 0:
        assert result.data_ptr() != inp.data_ptr()


@pytest.mark.flipud
@pytest.mark.parametrize(
    ("dtype", "high"),
    [(torch.int32, 17), (torch.int64, 17), (torch.bool, 2)],
)
def test_accuracy_flipud_non_float(dtype, high):
    inp = torch.randint(0, high, (7, 11), dtype=dtype, device=flag_gems.device)
    expected = torch.flipud(utils.to_reference(inp, False))

    result = flag_gems.flipud(inp)

    utils.gems_assert_equal(result, expected)


def _make_flipud_low_precision_input(shape, dtype):
    # randn only supports float dtypes, so build in fp32 and cast down.
    x = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    return x.to(dtype)


@pytest.mark.flipud
@pytest.mark.parametrize("shape", [(2, 3), (32, 64), (4, 3, 5)])
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.FP8_DTYPES)
def test_accuracy_flipud_low_precision(shape, dtype):
    inp = _make_flipud_low_precision_input(shape, dtype)
    # CPU flip is not implemented for fp8; flipping only reorders elements, so
    # the reference computed after an upcast is exactly equivalent.
    ref_dtype = torch.float32 if dtype in utils.FP8_DTYPES else dtype
    expected = torch.flipud(utils.to_reference(inp, False).to(ref_dtype))

    result = flag_gems.flipud(inp)

    utils.gems_assert_equal(result.to(ref_dtype), expected)
    assert result.shape == inp.shape


@pytest.mark.flipud
@pytest.mark.skipif(
    flag_gems.vendor_name == "kunlunxin",
    reason="complex tensors are not supported on Kunlunxin XPU",
)
@pytest.mark.parametrize("dtype", utils.COMPLEX_DTYPES)
def test_accuracy_flipud_complex(dtype):
    inp = torch.randn((3, 5), dtype=dtype, device=flag_gems.device).T
    # CPU flip is not implemented for complex32; flip only reorders elements, so
    # the reference computed after an upcast is exactly equivalent.
    ref_dtype = torch.complex64 if dtype == torch.complex32 else dtype
    expected = torch.flipud(utils.to_reference(inp, False).to(ref_dtype))

    result = flag_gems.flipud(inp)

    utils.gems_assert_equal(result.to(ref_dtype), expected)
    assert result.stride() == expected.stride()


@pytest.mark.flipud
def test_accuracy_flipud_autograd():
    inp = torch.randn((3, 5), device=flag_gems.device, requires_grad=True)
    weight = torch.arange(15, device=flag_gems.device).reshape(3, 5)
    ref_inp = utils.to_reference(inp.detach(), False).requires_grad_()
    ref_weight = utils.to_reference(weight, False)

    (torch.flipud(ref_inp) * ref_weight).sum().backward()
    (flag_gems.flipud(inp) * weight).sum().backward()

    utils.gems_assert_equal(inp.grad, ref_inp.grad)


def _make_transposed(dtype):
    return torch.randn((5, 7), dtype=dtype, device=flag_gems.device).T


def _make_sliced(dtype):
    return torch.randn((12, 18), dtype=dtype, device=flag_gems.device)[::2, ::3]


def _make_expanded(dtype):
    return torch.randn((1, 9), dtype=dtype, device=flag_gems.device).expand(6, 9)


def _make_channels_last(dtype):
    return torch.randn((2, 3, 4, 5), dtype=dtype, device=flag_gems.device).to(
        memory_format=torch.channels_last
    )


@pytest.mark.flipud
@pytest.mark.parametrize(
    "make_input", [_make_transposed, _make_sliced, _make_expanded, _make_channels_last]
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_accuracy_flipud_noncontiguous(make_input, dtype):
    if make_input is _make_channels_last and flag_gems.vendor_name == "ascend":
        pytest.skip("channels_last memory format is not supported on NPU")
    inp = make_input(dtype)
    ref_inp = utils.to_reference(inp, False)
    expected = torch.flipud(ref_inp)

    result = flag_gems.flipud(inp)

    utils.gems_assert_equal(result, expected)
    assert result.stride() == expected.stride()


@pytest.mark.flipud
def test_flipud_rejects_zero_dimensional_input():
    inp = torch.empty((), device=flag_gems.device)
    with pytest.raises(RuntimeError, match="Input must be >= 1-d"):
        torch.flipud(inp)
