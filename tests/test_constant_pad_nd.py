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

from .accuracy_utils import (
    FLOAT_DTYPES,
    POINTWISE_SHAPES,
    fp64_is_supported,
    gems_assert_equal,
    int64_is_supported,
    to_reference,
)


@pytest.mark.constant_pad_nd
@pytest.mark.parametrize(
    "shape",
    [s for s in POINTWISE_SHAPES if len(s) >= 1],
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_constant_pad_nd(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    rank = len(shape)
    num_pad = rank * 2
    pad = [torch.randint(0, 10, (1,)).item() for _ in range(num_pad)]
    value = 1.5

    ref_inp = to_reference(inp)
    ref_out = torch.constant_pad_nd(ref_inp, pad, value)
    res_out = flag_gems.constant_pad_nd(inp, pad, value)

    gems_assert_equal(res_out, ref_out)


@pytest.mark.constant_pad_nd
@pytest.mark.parametrize(
    "shape",
    [s for s in POINTWISE_SHAPES if len(s) >= 2],
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_constant_pad_nd_non_contiguous(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp = inp[::2, ::2]
    rank = inp.ndim
    num_pad = rank * 2
    pad = [torch.randint(0, 5, (1,)).item() for _ in range(num_pad)]
    value = -2.0

    ref_inp = to_reference(inp)
    ref_out = torch.constant_pad_nd(ref_inp, pad, value)
    res_out = flag_gems.constant_pad_nd(inp, pad, value)

    gems_assert_equal(res_out, ref_out)


@pytest.mark.constant_pad_nd
@pytest.mark.parametrize(
    "shape",
    [s for s in POINTWISE_SHAPES if len(s) >= 1],
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_constant_pad_nd_zero_value(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    rank = len(shape)
    num_pad = rank * 2
    pad = [torch.randint(0, 10, (1,)).item() for _ in range(num_pad)]
    value = 0.0

    ref_inp = to_reference(inp)
    ref_out = torch.constant_pad_nd(ref_inp, pad, value)
    res_out = flag_gems.constant_pad_nd(inp, pad, value)

    gems_assert_equal(res_out, ref_out)


@pytest.mark.constant_pad_nd
@pytest.mark.parametrize(
    "shape",
    [s for s in POINTWISE_SHAPES if len(s) >= 2],
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_constant_pad_nd_partial_dims(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    pad = [2, 3]
    value = 7.0

    ref_inp = to_reference(inp)
    ref_out = torch.constant_pad_nd(ref_inp, pad, value)
    res_out = flag_gems.constant_pad_nd(inp, pad, value)

    gems_assert_equal(res_out, ref_out)


@pytest.mark.constant_pad_nd
def test_integer_padding_scalar_is_exact():
    x = torch.tensor([1], dtype=torch.int64)
    expected = torch.constant_pad_nd(x, (1, 2), 2**53 + 1)
    result = flag_gems.constant_pad_nd(x.to(flag_gems.device), (1, 2), 2**53 + 1)
    gems_assert_equal(result.cpu(), expected)


@pytest.mark.constant_pad_nd
@pytest.mark.pad
@pytest.mark.parametrize("method", ["constant_pad_nd", "pad"])
@pytest.mark.parametrize("dtype", [torch.int64, torch.float32])
def test_scalar_empty_padding_returns_independent_storage(method, dtype):
    source = torch.tensor(3, dtype=dtype, device=flag_gems.device)
    result = getattr(flag_gems, method)(source, [])
    assert result.shape == torch.Size([])
    assert result.dtype == source.dtype
    assert result.device == source.device
    assert result.untyped_storage().data_ptr() != source.untyped_storage().data_ptr()
    gems_assert_equal(result.cpu(), torch.tensor(3, dtype=dtype))
    result.fill_(9)
    gems_assert_equal(source.cpu(), torch.tensor(3, dtype=dtype))


@pytest.mark.constant_pad_nd
@pytest.mark.pad
@pytest.mark.skipif(not fp64_is_supported, reason="requires FP64 kernel support")
@pytest.mark.parametrize("method", ["constant_pad_nd", "pad"])
@pytest.mark.parametrize("value", [1 + 2**-40, -0.0])
@pytest.mark.parametrize("empty", [False, True])
def test_padding_fp64_fill_keeps_scalar_bits(method, value, empty):
    backing = torch.arange(24, dtype=torch.float64).reshape(4, 6)
    source = (
        backing[1:3, 1::2].T if not empty else torch.empty((0,), dtype=torch.float64)
    )
    pads = (1, 2)
    expected = torch.constant_pad_nd(source, pads, value)
    device_backing = backing.to(flag_gems.device)
    x = (
        device_backing[1:3, 1::2].T
        if not empty
        else torch.empty((0,), dtype=torch.float64, device=flag_gems.device)
    )
    actual = getattr(flag_gems, method)(x, pads, value=value)
    assert actual.dtype == torch.float64
    gems_assert_equal(actual.cpu().view(torch.int64), expected.view(torch.int64))
    gems_assert_equal(device_backing.cpu(), backing)


@pytest.mark.pad
def test_pad_entry_keeps_wide_integer_fill():
    source = torch.tensor([1, 2], dtype=torch.int64)
    expected = torch.constant_pad_nd(source, (1, 2), 2**53 + 1)
    actual = flag_gems.pad(source.to(flag_gems.device), (1, 2), value=2**53 + 1)
    gems_assert_equal(actual.cpu(), expected)


@pytest.mark.constant_pad_nd
@pytest.mark.pad
@pytest.mark.parametrize("method", ["constant_pad_nd", "pad"])
@pytest.mark.parametrize("pads", [(1, 2), (-1, 2), (-3, 2), (0, 0)])
def test_wide_integer_padding_strided_legal_crop(method, pads):
    backing = torch.arange(12, dtype=torch.int64).reshape(3, 4)
    value = -(2**53 + 1)
    expected = torch.constant_pad_nd(backing.T, pads, value)
    src_dev = backing.to(flag_gems.device)
    actual = getattr(flag_gems, method)(src_dev.T, pads, value=value)
    gems_assert_equal(actual.cpu(), expected)
    gems_assert_equal(src_dev.cpu(), backing)


@pytest.mark.constant_pad_nd
@pytest.mark.pad
@pytest.mark.parametrize("method", ["constant_pad_nd", "pad"])
@pytest.mark.parametrize(
    "shape,pads",
    [
        ((2, 3), (1, 2)),
        ((3, 4), (-1, 2)),
        ((2, 2, 3, 4), (1, 2, 0, 1, -1, 1, 0, 0)),
        ((0,), (1, 2)),
        ((0, 3), (1, 2)),
        ((2, 0, 3), (0, 0, 1, 2)),
        ((3, 4), (0, 0)),
    ],
)
@pytest.mark.parametrize(
    "dtype,value",
    [
        (torch.uint8, 255),
        (torch.int8, -127),
        (torch.int16, -32767),
        (torch.int32, 2**24 + 1),
        (torch.bool, True),
        (torch.bool, False),
        pytest.param(
            torch.int64,
            2**53 + 1,
            marks=pytest.mark.skipif(not int64_is_supported, reason="requires INT64"),
        ),
        pytest.param(
            torch.int64,
            -(2**53 + 1),
            marks=pytest.mark.skipif(not int64_is_supported, reason="requires INT64"),
        ),
        pytest.param(
            torch.float64,
            1 + 2**-40,
            marks=pytest.mark.skipif(not fp64_is_supported, reason="requires FP64"),
        ),
        pytest.param(
            torch.float64,
            -0.0,
            marks=pytest.mark.skipif(not fp64_is_supported, reason="requires FP64"),
        ),
    ],
)
def test_registered_padding_scalar_payload(method, shape, pads, dtype, value):
    source = torch.arange(torch.Size(shape).numel()).reshape(shape).to(dtype)
    expected = torch.constant_pad_nd(source, pads, value)
    x = source.to(flag_gems.device)
    actual = getattr(flag_gems, method)(x, pads, value=value)
    assert actual.shape == expected.shape and actual.dtype == dtype
    if dtype == torch.float64:
        gems_assert_equal(actual.cpu().view(torch.int64), expected.view(torch.int64))
    else:
        gems_assert_equal(actual.cpu(), expected)
    gems_assert_equal(x.cpu(), source)
    if x.numel() and actual.numel():
        assert actual.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()


@pytest.mark.constant_pad_nd
@pytest.mark.pad
@pytest.mark.constant_pad_nd_backward
@pytest.mark.parametrize(
    "dtype",
    [
        torch.complex64,
        pytest.param(
            torch.complex128,
            marks=pytest.mark.skipif(not fp64_is_supported, reason="requires FP64"),
        ),
    ],
)
@pytest.mark.parametrize("pads", [(-1, 2), (1, 2, -1, 1)])
def test_complex_pad_crop_and_backward(dtype, pads):
    if flag_gems.constant_pad_nd.__module__ != "flag_gems.ops.pad":
        pytest.skip("backend overrides generic constant_pad_nd")
    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
    real = torch.arange(1, 13, dtype=real_dtype).reshape(3, 4)
    imag = -torch.arange(101, 113, dtype=real_dtype).reshape(3, 4)
    value = 1.0 + 2.0j

    x_ref = torch.complex(real, imag).requires_grad_(True)
    y_ref = torch.constant_pad_nd(x_ref, pads, value)
    grad_cpu = torch.complex(
        torch.arange(1, y_ref.numel() + 1, dtype=real_dtype).reshape(y_ref.shape),
        torch.arange(11, y_ref.numel() + 11, dtype=real_dtype).reshape(y_ref.shape),
    )
    (gx_ref,) = torch.autograd.grad(y_ref, (x_ref,), grad_cpu)

    x_dev = x_ref.detach().to(flag_gems.device).requires_grad_(True)
    y_dev = flag_gems.constant_pad_nd(x_dev, pads, value=value)
    (gx_dev,) = torch.autograd.grad(y_dev, (x_dev,), grad_cpu.to(flag_gems.device))

    assert y_dev.dtype == dtype and y_dev.shape == y_ref.shape
    gems_assert_equal(y_dev.cpu(), y_ref.detach())
    gems_assert_equal(gx_dev.cpu(), gx_ref)

    y_pad = flag_gems.pad(x_dev.detach().conj(), pads, mode="constant", value=value)
    y_pad_ref = torch.constant_pad_nd(x_ref.detach().conj(), pads, value)
    gems_assert_equal(y_pad.cpu(), y_pad_ref)
