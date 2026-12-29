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

from .accuracy_utils import _SKIP_FP64

# On enflame the device-side aten reference leg aborts the whole process on
# complex input (gcu_utils.cpp Check failed), in both `--ref=cpu` and
# device-reference mode: the reference tensor itself is always produced by aten
# on the device, so the complex dtype cases cannot use it there.
# On Ascend, torch.randn(..., dtype=complex64, device=npu) raises because
# aclnnInplaceNormal does not support DT_COMPLEX64.
# On Kunlunxin the device aten reference `aten::_cast_Short` is not implemented
# for complex input (raises NOT IMPLEMENTED at copy_kernel.cpp), so the complex
# dtype cases cannot be validated against the device reference either.
_DEVICE_ATEN_COMPLEX_ABORTS = ("enflame", "ascend")
_DEVICE_ATEN_COMPLEX_UNSUPPORTED = _DEVICE_ATEN_COMPLEX_ABORTS + ("kunlunxin",)


DTYPES = [
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    pytest.param(torch.float64, marks=_SKIP_FP64),
    torch.complex64,
    pytest.param(torch.complex128, marks=_SKIP_FP64),
]


TARGET = torch.int16


def make_input(shape, dtype):
    if dtype.is_floating_point or dtype.is_complex:
        return torch.randn(shape, device=flag_gems.device, dtype=dtype)
    return torch.randint(-512, 512, shape, device=flag_gems.device).to(dtype)


def assert_cast(x, non_blocking=False):
    expected = torch.ops.aten._cast_Short(x, non_blocking)
    actual = flag_gems.cast_Short(x, non_blocking)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    assert actual.stride() == expected.stride()
    assert actual.requires_grad == expected.requires_grad
    if x.dtype == TARGET:
        assert actual is x
    elif x.numel():
        assert actual.data_ptr() != x.data_ptr()
    return actual, expected


@pytest.mark.cast_Short
@pytest.mark.parametrize(
    "shape", [(), (0,), (2, 0, 3), (1,), (1023,), (1025,), (129, 257)]
)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("non_blocking", [False, True])
def test_cast_Short(shape, dtype, non_blocking):
    if dtype.is_complex and flag_gems.vendor_name in _DEVICE_ATEN_COMPLEX_UNSUPPORTED:
        pytest.skip("device aten _cast_Short does not support complex input")
    assert_cast(make_input(shape, dtype), non_blocking)


@pytest.mark.cast_Short
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "layout", ["transpose", "slice", "expand", "channels_last", "permuted_slice"]
)
def test_cast_Short_strided(dtype, layout):
    if dtype.is_complex and flag_gems.vendor_name in _DEVICE_ATEN_COMPLEX_UNSUPPORTED:
        pytest.skip("device aten _cast_Short does not support complex input")
    if layout == "channels_last" and flag_gems.vendor_name == "ascend":
        pytest.skip("NPU contiguous operator only supports contiguous memory format")
    x = make_input((4, 5, 6, 7), dtype)
    if layout == "transpose":
        x = x.transpose(0, 3)
    elif layout == "slice":
        x = x[1:, :, ::2, 1::2]
    elif layout == "expand":
        x = x[:1].expand(9, -1, -1, -1)
    elif layout == "permuted_slice":
        x = x.transpose(0, 3)[::2, :, 1::2, :]
    else:
        x = x.contiguous(memory_format=torch.channels_last)
    assert_cast(x)


@pytest.mark.cast_Short
@pytest.mark.parametrize(
    "dtype", [torch.complex64, pytest.param(torch.complex128, marks=_SKIP_FP64)]
)
@pytest.mark.parametrize("conjugated", [False, True])
def test_cast_Short_complex_real_component(dtype, conjugated):
    # Nonzero imaginary parts must not contribute to the int16 result.
    real = torch.tensor([-32768.0, -2.9, 0.0, 3.9, 32767.0], device=flag_gems.device)
    imag = torch.tensor([7.0, -11.0, 5.0, -13.0, 17.0], device=flag_gems.device)
    x = torch.complex(real, imag).to(dtype)
    if conjugated:
        x = x.conj()
    if flag_gems.vendor_name == "kunlunxin":
        # The vendor reference is not implemented for complex input; skip
        # rather than substituting a CPU reference for an XPU kernel check.
        pytest.skip("vendor aten _cast_Short does not support complex input")
    if flag_gems.vendor_name in _DEVICE_ATEN_COMPLEX_ABORTS:
        # The device aten reference leg aborts on complex input, so take the
        # truncation of the real part on CPU as the reference instead.
        expected = real.cpu().to(torch.int16)
        actual = flag_gems.cast_Short(x)
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        return
    actual, expected = assert_cast(x)
    torch.testing.assert_close(actual, real.to(torch.int16), rtol=0, atol=0)
    torch.testing.assert_close(expected, real.to(torch.int16), rtol=0, atol=0)
