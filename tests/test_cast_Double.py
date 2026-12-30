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

_SKIP_FP64 = pytest.mark.skipif(
    not utils.fp64_is_supported,
    reason="enflame/GCU does not support FP64/FP4/COMPLEX128",
)


@pytest.fixture(autouse=True)
def _skip_ascend_double(request):
    if (
        flag_gems.vendor_name == "ascend"
        and not utils.fp64_is_supported
        and request.node.originalname != "test_cast_Double_cpu"
    ):
        pytest.skip("_cast_Double requires an FP64 output on the device")


# The reference leg of this module always calls the device-side aten
# _cast_Double, which goes through the backend copy kernel.  For complex input
# that copy is reported as unsupported and the backend aborts the whole process
# (gcu_utils.cpp Check failed), and no reference mode can move that call to the
# CPU, so on enflame the complex cases cannot be exercised at all (--ref=cpu
# included).  Every other vendor keeps the original condition, i.e. only the
# device-reference mode is skipped.
_SKIP_COMPLEX_ON_DEVICE = pytest.mark.skipif(
    flag_gems.vendor_name == "enflame"
    or (flag_gems.vendor_name == "kunlunxin" and not utils.TO_CPU),
    reason="device aten _cast_Double aborts on complex input",
)

# Backends without an fp64 path store float64 as 4-byte fp32, so int64 -> float64
# loses integer precision for |x| >= 2**24 and such extreme-value assertions can
# never hold on those backends.
_SKIP_FP64_PRECISION = pytest.mark.skipif(
    not utils.fp64_is_supported,
    reason="backend stores float64 as fp32: int64->float64 loses precision "
    "beyond 2**24",
)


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
    torch.float64,
]


def make_input(shape, dtype):
    if dtype.is_floating_point:
        return torch.randn(shape, device=flag_gems.device, dtype=dtype)
    return torch.randint(-512, 512, shape, device=flag_gems.device).to(dtype)


def assert_cast(x, non_blocking=False):
    if flag_gems.vendor_name == "kunlunxin" and utils.TO_CPU and x.is_complex():
        # Expected-value oracle only (CPU-ref mode): the device aten complex
        # cast lacks native support. Not an operator fallback; the actual call
        # below still runs on device.
        expected = torch.ops.aten._cast_Double(x.cpu(), non_blocking).to(x.device)
    else:
        expected = torch.ops.aten._cast_Double(x, non_blocking)
    actual = flag_gems.cast_Double(x, non_blocking)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    assert actual.stride() == expected.stride()
    assert actual.requires_grad == expected.requires_grad
    if x.dtype == torch.float64:
        assert actual is x
    elif x.numel():
        assert actual.data_ptr() != x.data_ptr()
    return actual, expected


@pytest.mark.cast_Double
@pytest.mark.parametrize(
    "shape", [(), (0,), (2, 0, 3), (1,), (1023,), (1025,), (129, 257)]
)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("non_blocking", [False, True])
def test_cast_Double(shape, dtype, non_blocking):
    assert_cast(make_input(shape, dtype), non_blocking)


@pytest.mark.cast_Double
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "layout", ["transpose", "slice", "expand", "channels_last", "permuted_slice"]
)
def test_cast_Double_strided(dtype, layout):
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


@pytest.mark.cast_Double
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_cast_Double_special_values(dtype):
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


@pytest.mark.cast_Double
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_cast_Double_integer_limits(dtype):
    info = torch.iinfo(dtype)
    values = [info.min, info.max, -(2**24) - 1, 2**24 + 1]
    if dtype == torch.int64:
        values += [2**53 - 1, 2**53 + 1, -(2**53) - 1]
    assert_cast(torch.tensor(values, device=flag_gems.device, dtype=dtype))


@pytest.mark.cast_Double
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        torch.float64,
        pytest.param(torch.complex64, marks=_SKIP_COMPLEX_ON_DEVICE),
    ],
)
@pytest.mark.parametrize("non_blocking", [False, True])
def test_cast_Double_autograd(dtype, non_blocking):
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


@pytest.mark.cast_Double
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(torch.complex64, marks=_SKIP_COMPLEX_ON_DEVICE),
        # Same complex-input abort as complex64, so the enflame-only marker covers
        # it too; vendors that can copy complex128 keep running this case.
        pytest.param(torch.complex128, marks=_SKIP_COMPLEX_ON_DEVICE),
    ],
)
def test_cast_Double_complex(dtype):
    assert_cast(torch.randn(17, device=flag_gems.device, dtype=dtype).conj())


@pytest.mark.cast_Double
def test_cast_Double_negative_view():
    assert_cast(torch._neg_view(make_input((17,), torch.float32)))


@pytest.mark.cast_Double
@pytest.mark.parametrize("dtype", DTYPES)
def test_cast_Double_cpu(dtype):
    if dtype.is_floating_point:
        inp = torch.randn(17, dtype=dtype, device="cpu")
    else:
        inp = torch.randint(-512, 512, (17,), device="cpu").to(dtype)
    assert_cast(inp)


@pytest.mark.cast_Double
def test_cast_Double_sparse():
    x = make_input((4, 5), torch.float32).to_sparse()
    expected = torch.ops.aten._cast_Double(x)
    actual = flag_gems.cast_Double(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
