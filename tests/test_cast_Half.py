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
    pytest.param(torch.float64, marks=utils._SKIP_FP64),
]


TARGET = torch.float16

# The complex cases compare against the native ``aten::_cast_Half`` reference,
# which on the enflame backend redispatches into a complex copy the runtime
# reports as unsupported (TOPSATEN_STATUS_NOT_SUPPORT, and a hard abort for
# complex128).  The reference itself cannot run there, so those cases are
# skipped for the enflame vendor only.
_SKIP_COMPLEX = pytest.mark.skipif(
    not utils.complex_is_supported or flag_gems.vendor_name == "enflame",
    reason="backend cannot run the native complex _cast_Half reference",
)


def make_input(shape, dtype):
    if dtype.is_floating_point:
        return torch.randn(shape, device=flag_gems.device, dtype=dtype)
    return torch.randint(-512, 512, shape, device=flag_gems.device).to(dtype)


def assert_cast(x, non_blocking=False):
    expected = torch.ops.aten._cast_Half(x, non_blocking)
    actual = flag_gems.cast_Half(x, non_blocking)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    assert actual.stride() == expected.stride()
    assert actual.requires_grad == expected.requires_grad
    if x.dtype == TARGET:
        assert actual is x
    elif x.numel():
        assert actual.data_ptr() != x.data_ptr()
    return actual, expected


@pytest.mark.cast_Half
@pytest.mark.parametrize(
    "shape", [(), (0,), (2, 0, 3), (1,), (1023,), (1025,), (129, 257)]
)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("non_blocking", [False, True])
def test_cast_Half(shape, dtype, non_blocking):
    assert_cast(make_input(shape, dtype), non_blocking)


@pytest.mark.cast_Half
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "layout", ["transpose", "slice", "expand", "channels_last", "permuted_slice"]
)
def test_cast_Half_strided(dtype, layout):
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
        x = x.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
    if layout == "channels_last" and flag_gems.vendor_name == "ascend":
        ref = x.permute(0, 2, 3, 1).cpu().permute(0, 3, 1, 2).half()
        actual = flag_gems.cast_Half(x)
        actual_values = actual.permute(0, 2, 3, 1).cpu().permute(0, 3, 1, 2)
        torch.testing.assert_close(actual_values, ref, rtol=0, atol=0)
        assert actual.stride() == ref.stride()
    else:
        assert_cast(x)


@pytest.mark.cast_Half
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.bfloat16,
        torch.float32,
        pytest.param(torch.float64, marks=utils._SKIP_FP64),
    ],
)
def test_cast_Half_special_values(dtype):
    info = torch.finfo(dtype)
    x = torch.tensor(
        [
            -0.0,
            0.0,
            -1.9,
            0.5,
            1.9,
            info.tiny,
            -info.tiny,
            info.tiny * info.eps,
            info.max,
            -info.max,
            float("inf"),
            -float("inf"),
            float("nan"),
        ],
        device=flag_gems.device,
        dtype=dtype,
    )
    actual, expected = assert_cast(x)
    assert torch.equal(torch.signbit(actual[:-1]), torch.signbit(expected[:-1]))


@pytest.mark.cast_Half
@_SKIP_COMPLEX
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("layout", ["contiguous", "transpose", "slice", "expand"])
def test_cast_Half_complex_layout(dtype, layout):
    x = torch.randn((4, 5, 6), device=flag_gems.device, dtype=dtype)
    if layout == "transpose":
        x = x.transpose(0, 2)
    elif layout == "slice":
        x = x[:, :, ::2]
    elif layout == "expand":
        x = x[:1].expand(7, -1, -1)
    assert_cast(x)


@pytest.mark.cast_Half
@_SKIP_COMPLEX
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_cast_Half_complex_noncontiguous_grad(dtype):
    x = torch.randn((4, 5), device=flag_gems.device, dtype=dtype, requires_grad=True)
    x = x.t()
    actual, expected = assert_cast(x)
    grad = torch.randn_like(expected).t().contiguous().t()
    torch.testing.assert_close(
        torch.autograd.grad(actual, x, grad)[0],
        torch.autograd.grad(expected, x, grad)[0],
        rtol=0,
        atol=0,
    )


@pytest.mark.cast_Half
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        pytest.param(torch.float64, marks=utils._SKIP_FP64),
        pytest.param(torch.complex64, marks=_SKIP_COMPLEX),
    ],
)
@pytest.mark.parametrize("non_blocking", [False, True])
def test_cast_Half_autograd(dtype, non_blocking):
    x = torch.randn(17, device=flag_gems.device, dtype=dtype, requires_grad=True)
    actual, expected = assert_cast(x, non_blocking)
    grad = torch.randn_like(expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, x, grad)[0],
        torch.autograd.grad(expected, x, grad)[0],
        rtol=0,
        atol=0,
    )
    with torch.no_grad():
        assert_cast(x, non_blocking)
