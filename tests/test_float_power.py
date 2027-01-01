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

import math

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

requires_native_fp64_on_ascend = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend" and not utils.fp64_is_supported,
    reason="float_power requires an FP64 output on Ascend",
)

DTYPES = utils.FLOAT_DTYPES + [torch.int32]
# Low-precision dtypes native ATen float_power accepts (promotes to float64)
# and the FlagGems kernels support: the byte dtypes and both fp8 flavors.
LOW_DTYPES = utils.BYTE_DTYPES + utils.FP8_DTYPES
TENSOR_TENSOR_SHAPES = [
    ((), ()),
    ((0,), (1,)),
    ((7,), (7,)),
    ((2, 3), (3,)),
    ((4, 1, 5), (1, 3, 1)),
]
POINTWISE_SHAPES = [(), (0,), (7,), (2, 3), (4, 3, 5)]


def _make_input(shape, dtype, *, positive=False):
    if dtype.is_floating_point:
        tensor = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        return tensor.abs().add_(0.25) if positive else tensor
    return torch.randint(
        1 if positive else -3, 5, shape, dtype=dtype, device=flag_gems.device
    )


def _make_low_input(shape, dtype, *, positive=False):
    """Sample a low-precision float_power operand.

    fp8 has no randn kernel, so sample in fp32 and narrow.  The positive
    variant (bases) stays in [0.25, 4), far from the e4m3 max (448) so the
    f64 results round-trip through the reference cleanly; the general variant
    stays in [-4, 4), away from any e4m3/e5m2 saturation or pole.
    """
    if dtype in utils.FP8_DTYPES:
        tensor = 4 * torch.rand(shape, dtype=torch.float32, device=flag_gems.device)
        if positive:
            return tensor.add(0.25).to(dtype)
        return tensor.sub(2.0).to(dtype)
    if dtype.is_floating_point:
        tensor = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        return tensor.abs().add_(0.25) if positive else tensor
    # uint8 has no negative range; keep the positive window for it.
    if dtype is torch.uint8:
        return torch.randint(1, 5, shape, dtype=dtype, device=flag_gems.device)
    return torch.randint(
        1 if positive else -3, 5, shape, dtype=dtype, device=flag_gems.device
    )


def _assert_result(result, reference):
    # Kunlunxin (XPU) maps torch.float64 tensors to float32 storage, and the
    # float_power kernel computes in fp32 (no fp64 exp/log in libdevice-xpu3),
    # so the result comes back as float32 with fp32-level precision. Verify at
    # fp32 tolerance there; keep the strict fp64 check on other backends.
    if flag_gems.vendor_name == "kunlunxin":
        assert result.dtype == torch.float32
        utils.gems_assert_close(result, reference, torch.float32, equal_nan=True)
    elif flag_gems.vendor_name == "enflame":
        # gcu400 has no fp64 datapath (torch_gcu stores a "float64" as fp32),
        # so the values only carry fp32 precision; the dtype tag stays
        # float64, hence the explicit .float() casts for the fp32 comparison.
        utils.gems_assert_close(
            result.float(), reference.float(), torch.float32, equal_nan=True
        )
    else:
        assert result.dtype == torch.float64
        utils.gems_assert_close(
            result, reference, torch.float64, equal_nan=True, atol=1e-12
        )


def _tensor_tensor_cpu(tensor):
    if flag_gems.vendor_name != "ascend":
        return utils.to_reference(tensor)
    return torch.empty(0, dtype=tensor.dtype).set_(
        tensor.untyped_storage().cpu(),
        tensor.storage_offset(),
        tensor.shape,
        tensor.stride(),
    )


def _float_power_reference(kind, *args):
    """Exact float64 std::pow reference for the non-out float_power tests.

    The vendor aten float_power returns float32 (and its CPU copy evaluates an
    fp32 powf), so on Iluvatar it is not a float64 oracle. Compute the
    reference from the exact host doubles with CPU torch.pow (std::pow
    semantics, the same oracle the out tests already use there); the float64
    tolerance in _assert_result stays unchanged.
    """
    if flag_gems.vendor_name == "iluvatar":
        promoted = tuple(
            _out_raw_cpu(arg).double() if isinstance(arg, torch.Tensor) else arg
            for arg in args
        )
        return torch.pow(*promoted)
    native = {
        "tensor_tensor": torch.ops.aten.float_power.Tensor_Tensor,
        "tensor_scalar": torch.ops.aten.float_power.Tensor_Scalar,
        "scalar_tensor": torch.ops.aten.float_power.Scalar,
    }[kind]
    return native(
        *(
            _tensor_tensor_cpu(arg) if isinstance(arg, torch.Tensor) else arg
            for arg in args
        )
    )


@pytest.mark.float_power
@pytest.mark.float_power_tensor_tensor
@pytest.mark.parametrize("shapes", TENSOR_TENSOR_SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_float_power_tensor_tensor(shapes, dtype, caplog):
    base = _make_input(shapes[0], dtype, positive=True)
    exponent = _make_input(shapes[1], dtype)
    ref = _float_power_reference("tensor_tensor", base, exponent)

    op = flag_gems.float_power_tensor_tensor
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(op)):
        result = op(base, exponent)
    if flag_gems.vendor_name == "ascend":
        assert result.device == base.device == exponent.device
        assert ref.device.type == "cpu"
        assert "GEMS_ASCEND FLOAT_POWER_TENSOR_TENSOR" in caplog.text

    _assert_result(_tensor_tensor_cpu(result), ref)


@pytest.mark.float_power
@pytest.mark.float_power_tensor_tensor
@pytest.mark.parametrize("shapes", TENSOR_TENSOR_SHAPES)
@pytest.mark.parametrize("dtype", LOW_DTYPES)
def test_float_power_tensor_tensor_low_dtype(shapes, dtype):
    # int8/uint8/fp8 inputs promote to float64 exactly like ATen's
    # float_power: the result is always a float64 pow of the widened
    # operands, never truncated back to the input dtype.
    base = _make_low_input(shapes[0], dtype, positive=True)
    exponent = _make_low_input(shapes[1], dtype)
    ref = _float_power_reference("tensor_tensor", base, exponent)

    result = flag_gems.float_power_tensor_tensor(base, exponent)
    _assert_result(_tensor_tensor_cpu(result), ref)


@pytest.mark.float_power
@pytest.mark.float_power_tensor_tensor
def test_float_power_tensor_tensor_noncontiguous_and_special_values():
    base = torch.tensor(
        [[0.0, -0.0, 1.0, -1.0], [2.0, float("inf"), float("nan"), 4.0]],
        dtype=torch.float32,
        device=flag_gems.device,
    ).T
    exponent = torch.tensor(
        [[-1.0, 3.0, 0.5, 2.0], [0.0, -2.0, 1.0, float("inf")]],
        dtype=torch.float32,
        device=flag_gems.device,
    ).T
    ref = _float_power_reference("tensor_tensor", base, exponent)

    result = flag_gems.float_power_tensor_tensor(base, exponent)
    if flag_gems.vendor_name == "ascend":
        assert result.device == base.device == exponent.device
        assert ref.device.type == "cpu"
    _assert_result(_tensor_tensor_cpu(result), ref)


@pytest.mark.float_power
@pytest.mark.float_power_tensor_scalar
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend layout reuse")
def test_float_power_tensor_scalar_alternating_views():
    # Reuse the same kernel across changing sizes and strides, including a
    # singleton dimension, zero strides and a nonzero storage offset.
    for width in (16, 23, 32, 16):
        base = torch.linspace(0.25, 2.0, 9 * width, device=flag_gems.device)
        matrix = base.reshape(9, width)
        for view in (matrix.T, matrix[:, 1::2], matrix[:1].expand_as(matrix)):
            source = view.unsqueeze(1)
            snapshot = source.cpu().clone()
            expected = torch.float_power(snapshot, 1.234)
            result = flag_gems.float_power_tensor_scalar(source, 1.234)
            assert result.device == source.device
            assert expected.device.type == "cpu"
            assert (
                result.untyped_storage().data_ptr() != base.untyped_storage().data_ptr()
            )
            _assert_result(_out_raw_cpu(result), expected)
            utils.gems_assert_equal(source.cpu(), snapshot)


@pytest.mark.float_power
@pytest.mark.float_power_tensor_scalar
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("exponent", [2.0, -0.5])
def test_float_power_tensor_scalar(shape, dtype, exponent, caplog):
    base = _make_input(shape, dtype, positive=True)
    implementation = flag_gems.float_power_tensor_scalar
    ascend = flag_gems.vendor_name == "ascend"
    ref = _float_power_reference("tensor_scalar", base, exponent)

    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(implementation)):
        result = implementation(base, exponent)
    if ascend:
        assert result.device == base.device
        assert ref.device.type == "cpu"
        assert "GEMS_ASCEND FLOAT_POWER_TENSOR_SCALAR" in caplog.text
    _assert_result(_out_raw_cpu(result) if ascend else result, ref)


@pytest.mark.float_power
@pytest.mark.float_power_tensor_scalar
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", LOW_DTYPES)
@pytest.mark.parametrize("exponent", [2.0, -0.5])
def test_float_power_tensor_scalar_low_dtype(shape, dtype, exponent):
    # Low-precision base tensor against a scalar exponent: ATen widens the
    # int8/uint8/fp8 base to float64 before the pow; so does the kernel.
    base = _make_low_input(shape, dtype, positive=True)
    ref = _float_power_reference("tensor_scalar", base, exponent)

    result = flag_gems.float_power_tensor_scalar(base, exponent)
    _assert_result(result, ref)


@pytest.mark.float_power
@pytest.mark.float_power_tensor_scalar
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend layout coverage")
@pytest.mark.parametrize(
    "layout", ["tail", "transpose", "step", "expand", "channels_last"]
)
@pytest.mark.parametrize("exponent", [1.234, -1.0, 3])
def test_float_power_tensor_scalar_dynamic_layout(layout, exponent):
    torch.manual_seed(34)
    base = torch.randn((7, 1031), device=flag_gems.device)
    if layout == "transpose":
        base = base.T
    elif layout == "step":
        base = base[:, 3::7]
    elif layout == "expand":
        base = base[0, :].expand(5, -1)
    elif layout == "channels_last":
        base = base[:4, :1026].reshape(4, 18, 19, 3).permute(0, 3, 1, 2)
    snapshot = base.cpu().clone()
    result = flag_gems.float_power_tensor_scalar(base, exponent)
    _assert_result(_out_raw_cpu(result), torch.float_power(snapshot, exponent))
    assert result.shape == base.shape
    assert result.untyped_storage().data_ptr() != base.untyped_storage().data_ptr()
    utils.gems_assert_equal(base.cpu(), snapshot)


@pytest.mark.float_power
@pytest.mark.float_power_tensor_scalar
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend Double storage")
@pytest.mark.parametrize(
    "exponent",
    [
        0.0,
        1.0,
        -1.0,
        2.0,
        3.0,
        -3.0,
        0.5,
        -0.5,
        1.234,
        float("inf"),
        -float("inf"),
        float("nan"),
    ],
)
def test_float_power_tensor_scalar_special_values(exponent):
    cpu = torch.tensor(
        [float("nan"), -float("inf"), -3, -1, -0.0, 0.0, 0.125, 1, 3, float("inf")],
        dtype=torch.float32,
    )
    device = cpu.to(flag_gems.device)
    result = _out_raw_cpu(flag_gems.float_power_tensor_scalar(device, exponent))
    expected = torch.float_power(cpu, exponent)
    _assert_result(result, expected)
    zeros_or_inf = (expected == 0) | expected.isinf()
    utils.gems_assert_equal(
        torch.signbit(result[zeros_or_inf]), torch.signbit(expected[zeros_or_inf])
    )


@pytest.mark.float_power
@pytest.mark.float_power_tensor_scalar
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend Double storage")
@pytest.mark.parametrize("exponent", [1.234, 5, 1e-3, 1e17])
def test_float_power_tensor_scalar_double_input(exponent):
    cpu = torch.tensor(
        [-3, -1, 0.0, 2**-1074, 2**-1022, 0.9, 1 - 2**-53, 1, 1 + 2**-52, 3, 2**1023],
        dtype=torch.float64,
    ).repeat(2, 1)
    device = cpu.view(torch.int32).to(flag_gems.device).view(torch.float64).T
    actual = _out_raw_cpu(flag_gems.float_power_tensor_scalar(device, exponent))
    expected = torch.float_power(cpu.T, exponent)
    _assert_result(actual, expected)
    utils.gems_assert_equal(actual == 0, expected == 0)
    utils.gems_assert_equal(actual.isinf(), expected.isinf())


@pytest.mark.float_power
@pytest.mark.float_power_tensor_scalar
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend unaligned tail coverage"
)
def test_float_power_tensor_scalar_unaligned_tail(caplog):
    cpu = torch.linspace(0.25, 1.25, 4099)
    device = cpu.to(flag_gems.device)
    implementation = flag_gems.float_power_tensor_scalar
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(implementation)):
        result = implementation(device, 1.234)
    assert "GEMS_ASCEND FLOAT_POWER_TENSOR_SCALAR" in caplog.text
    _assert_result(_out_raw_cpu(result), torch.float_power(cpu, 1.234))


@pytest.mark.float_power
@pytest.mark.float_power_tensor_scalar
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend ComplexDouble coverage"
)
@pytest.mark.parametrize(
    "dtype, exponent",
    [
        (torch.complex128, 1.234),
        (torch.complex128, 2.0),
        (torch.complex128, -2.0),
        (torch.complex128, 0.5),
        (torch.complex64, 0.3 + 0.75j),
        (torch.complex64, 3.0),
        (torch.float32, 0.3 + 0.75j),
        (torch.float64, 2.0 + 0.0j),
        (torch.complex128, complex(float("inf"), 0.0)),
        (torch.complex64, complex(1.0, float("inf"))),
    ],
)
def test_float_power_tensor_scalar_complex(dtype, exponent):
    real = [0, -0.0, -1, 1, -4, 0, 1, -1, 2, -2, float("inf"), float("nan")]
    imag = [0, -0.0, -0.0, 0, 0, -4, 1, -1, -0.25, 0.25, 1, 0]
    values = (
        [complex(re, im) for re, im in zip(real, imag)] if dtype.is_complex else real
    )
    base = torch.tensor(values, dtype=dtype).reshape(3, 4)
    source = base.view(torch.int32).to(flag_gems.device).view(dtype).T
    expected = torch.float_power(base.T, exponent)
    output = _out_raw_cpu(flag_gems.float_power_tensor_scalar(source, exponent))
    assert output.dtype == torch.complex128
    _assert_result(torch.view_as_real(output), torch.view_as_real(expected))


@pytest.mark.float_power
@pytest.mark.float_power_tensor_scalar
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend view metadata coverage"
)
@pytest.mark.parametrize(
    "dtype",
    [
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float64,
        torch.complex128,
    ],
)
def test_float_power_tensor_scalar_negative_view(dtype):
    if dtype.is_complex:
        values = [1 + 2j, -2j, -1 + 1j, 3 - 4j]
    elif dtype.is_floating_point:
        values = [1, 2, 3, 4]
    else:
        limits = torch.iinfo(dtype)
        values = [1, limits.min, limits.max, 4]
    base = torch.tensor(values, dtype=dtype).reshape(2, 2)
    if dtype in (torch.float64, torch.complex128):
        source = base.view(torch.int32).to(flag_gems.device).view(dtype).T
    else:
        source = base.to(flag_gems.device).T
    reference = base.T
    if dtype.is_complex:
        source = source.conj()
        reference = reference.conj()
    result = _out_raw_cpu(flag_gems.float_power_tensor_scalar(source._neg_view(), 3))
    expected = torch.float_power(reference._neg_view(), 3)
    if expected.is_complex():
        result, expected = torch.view_as_real(result), torch.view_as_real(expected)
    _assert_result(result, expected)


@pytest.mark.float_power
@pytest.mark.float_power_scalar_tensor
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("base", [2.0, -2.0])
def test_float_power_scalar_tensor(shape, dtype, base, caplog):
    exponent = _make_input(shape, dtype)
    implementation = flag_gems.float_power_scalar_tensor
    ascend = flag_gems.vendor_name == "ascend"
    ref = _float_power_reference("scalar_tensor", base, exponent)

    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(implementation)):
        result = implementation(base, exponent)
    if ascend:
        assert "GEMS_ASCEND FLOAT_POWER_SCALAR_TENSOR" in caplog.text
        assert result.device == exponent.device
        assert ref.device.type == "cpu"
    _assert_result(_out_raw_cpu(result) if ascend else result, ref)


@pytest.mark.float_power
@pytest.mark.float_power_scalar_tensor
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", LOW_DTYPES)
@pytest.mark.parametrize("base", [2.0, -2.0])
def test_float_power_scalar_tensor_low_dtype(shape, dtype, base):
    # Scalar base against a low-precision exponent tensor: ATen widens the
    # int8/uint8/fp8 exponent to float64 before the pow; so does the kernel.
    # A negative base needs an integral exponent, and fp8 exponents in
    # [-2, 2) are integral-valued, so both bases stay representable.
    exponent = _make_low_input(shape, dtype)
    ref = _float_power_reference("scalar_tensor", base, exponent)

    result = flag_gems.float_power_scalar_tensor(base, exponent)
    _assert_result(result, ref)


@pytest.mark.float_power
@pytest.mark.float_power_scalar_tensor
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend dynamic layout coverage"
)
@pytest.mark.parametrize(
    "kind", ["tail", "transpose", "step", "expand", "channels_last"]
)
@pytest.mark.parametrize("base", [2.0, -3.0, 0.9375])
def test_float_power_scalar_tensor_dynamic_layout(kind, base):
    torch.manual_seed(37)
    exponent = torch.randn((7, 1031), device=flag_gems.device)
    if kind == "transpose":
        exponent = exponent.T
    elif kind == "step":
        exponent = exponent[:, 3::7]
    elif kind == "expand":
        exponent = exponent[0, :].expand(5, -1)
    elif kind == "channels_last":
        exponent = exponent[:4, :1026].reshape(4, 18, 19, 3).permute(0, 3, 1, 2)
    snapshot = exponent.cpu().clone()
    result = flag_gems.float_power_scalar_tensor(base, exponent)
    _assert_result(_out_raw_cpu(result), torch.float_power(base, snapshot))
    utils.gems_assert_equal(exponent.cpu(), snapshot)


@pytest.mark.float_power
@pytest.mark.float_power_scalar_tensor
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend raw FP64 coverage"
)
@pytest.mark.parametrize(
    "base",
    [
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.0,
        -2.0,
        0.3,
        -2.5,
        float("inf"),
        -float("inf"),
        float("nan"),
    ],
)
def test_float_power_scalar_tensor_real_special_values(base):
    cpu = torch.tensor(
        [
            float("nan"),
            -float("inf"),
            -1076,
            -1075,
            -1074,
            -1023,
            -3,
            -2,
            -0.5,
            -0.0,
            0,
            0.5,
            1,
            3,
            1023,
            1024,
            16777215,
            float("inf"),
        ]
    )
    exponent = cpu.to(flag_gems.device)
    actual = _out_raw_cpu(flag_gems.float_power_scalar_tensor(base, exponent))
    expected = torch.float_power(base, cpu)
    _assert_result(actual, expected)
    utils.gems_assert_equal(actual[expected == 0], expected[expected == 0])
    utils.gems_assert_equal(
        torch.signbit(actual[expected == 0]), torch.signbit(expected[expected == 0])
    )
    utils.gems_assert_equal(
        actual[expected.abs() <= torch.finfo(torch.float64).tiny],
        expected[expected.abs() <= torch.finfo(torch.float64).tiny],
    )


@pytest.mark.float_power
@pytest.mark.float_power_scalar_tensor
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend wide exponent storage"
)
@pytest.mark.parametrize("base", [-2.0, 2.0, 1.0000000000000002, -1.0])
@pytest.mark.parametrize("dtype", [torch.float64, torch.int64])
def test_float_power_scalar_tensor_wide_exponent(base, dtype):
    if dtype == torch.float64:
        cpu = torch.tensor(
            [
                -67.5,
                -1.0 - 2**-52,
                -1,
                -0.0,
                0.0,
                1,
                1.0 + 2**-52,
                16.125,
                -(2**51 + 1),
                2**52 + 1,
                1e34,
                -1e34,
                float("inf"),
                -float("inf"),
                float("nan"),
                2**-1023,
            ],
            dtype=dtype,
        )
    else:
        cpu = torch.tensor(
            [
                -(2**63),
                -(2**53 + 1),
                -13,
                -1,
                0,
                1,
                2,
                1075,
                2**31 + 1,
                2**40 + 1,
                2**51 + 1,
                2**52 + 1,
                2**53 - 1,
                2**53,
                2**53 + 1,
                2**63 - 1,
            ],
            dtype=dtype,
        )
    exponent = cpu.reshape(4, 4).to(flag_gems.device).T[1:, :]
    reference_input = cpu.reshape(4, 4).T[1:, :]
    actual = _out_raw_cpu(flag_gems.float_power_scalar_tensor(base, exponent))
    _assert_result(actual, torch.float_power(base, reference_input))


@pytest.mark.float_power
@pytest.mark.float_power_scalar_tensor
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend wide negative views"
)
@pytest.mark.parametrize("dtype", [torch.float64, torch.int64])
def test_float_power_scalar_tensor_negative_view(dtype):
    cpu = torch.tensor([[5, 2, -3], [7, -1, 0]], dtype=dtype)
    source = cpu.to(flag_gems.device)
    exponent = source.T[1:]._neg_view()
    expected = torch.float_power(2.0, -cpu.T[1:])
    result = flag_gems.float_power_scalar_tensor(2.0, exponent)
    assert result.device == source.device and expected.device.type == "cpu"
    assert result.untyped_storage().data_ptr() != source.untyped_storage().data_ptr()
    assert exponent.is_neg()
    _assert_result(_out_raw_cpu(result), expected)
    utils.gems_assert_equal(_out_raw_cpu(source), cpu)


@pytest.mark.float_power
@pytest.mark.float_power_scalar_tensor
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend Double exponent boundaries"
)
def test_float_power_scalar_tensor_double_endpoints():
    exponents = torch.tensor(
        [
            math.nextafter(1024.0, -math.inf),
            1024.0,
            math.nextafter(1024.0, math.inf),
            math.nextafter(-1075.0, -math.inf),
            -1075.0,
            math.nextafter(-1075.0, math.inf),
        ],
        dtype=torch.float64,
    )
    actual = _out_raw_cpu(
        flag_gems.float_power_scalar_tensor(2.0, exponents.to(flag_gems.device))
    )
    expected = torch.float_power(2.0, exponents)
    utils.gems_assert_close(actual, expected, torch.float64, atol=0)
    utils.gems_assert_equal(actual[3:], expected[3:])


def _out_needs_cpu_reference(operator):
    vendors = {
        "float_power_scalar_tensor_out": {"kunlunxin", "iluvatar"},
        "float_power_tensor_scalar_out": {"kunlunxin", "iluvatar", "ascend", "enflame"},
        "float_power_tensor_tensor_out": {"kunlunxin", "iluvatar", "ascend"},
    }
    return flag_gems.vendor_name in vendors.get(operator, ())


def _out_raw_cpu(tensor):
    # Typed device copies can narrow Double payloads on these backends.
    return torch.empty(0, dtype=tensor.dtype, device="cpu").set_(
        tensor.untyped_storage().cpu(),
        tensor.storage_offset(),
        tensor.shape,
        tensor.stride(),
    )


def _out_metadata(tensor):
    return (
        tensor.device,
        tensor.dtype,
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.storage_offset(),
        tensor.untyped_storage().data_ptr(),
        tensor.requires_grad,
        tensor.is_conj(),
        tensor.is_neg(),
    )


def _out_input_snapshot(tensors):
    return [
        (
            tensor,
            _out_metadata(tensor),
            _out_raw_cpu(tensor).contiguous().reshape(-1).view(torch.uint8).clone(),
        )
        for tensor in tensors
        if isinstance(tensor, torch.Tensor)
    ]


def _assert_out_inputs_unchanged(snapshots):
    for tensor, metadata, values in snapshots:
        assert _out_metadata(tensor) == metadata
        observed = _out_raw_cpu(tensor).contiguous().reshape(-1).view(torch.uint8)
        utils.gems_assert_equal(observed, values)


def _out_buffer(operator, shape):
    if _out_needs_cpu_reference(operator):
        numel = 1
        for dimension in shape:
            numel *= dimension
        return (
            torch.empty(numel * 8, dtype=torch.uint8, device=flag_gems.device)
            .view(torch.float64)
            .reshape(shape)
        )
    return torch.empty(shape, dtype=torch.float64, device=flag_gems.device)


def _out_reference(operator, *args):
    if flag_gems.vendor_name == "ascend" and _out_needs_cpu_reference(operator):
        # Read raw input words to avoid NPU narrowing of Double on conversion.
        return torch.float_power(
            *(_out_raw_cpu(x) if isinstance(x, torch.Tensor) else x for x in args)
        )
    if _out_needs_cpu_reference(operator):
        # The vendor CPU float_power API is also broken on Iluvatar. Double
        # CPU pow has the same real-input promotion semantics, checked on NV.
        promoted = tuple(
            _out_raw_cpu(arg).double() if isinstance(arg, torch.Tensor) else arg
            for arg in args
        )
        return torch.pow(*promoted)
    reference_args = tuple(
        utils.to_reference(arg) if isinstance(arg, torch.Tensor) else arg
        for arg in args
    )
    tensors = [arg for arg in reference_args if isinstance(arg, torch.Tensor)]
    shape = torch.broadcast_shapes(*(tensor.shape for tensor in tensors))
    reference_out = torch.empty(shape, dtype=torch.float64, device=tensors[0].device)
    native = {
        "float_power_scalar_tensor_out": torch.ops.aten.float_power.Scalar_out,
        "float_power_tensor_scalar_out": torch.ops.aten.float_power.Tensor_Scalar_out,
        "float_power_tensor_tensor_out": torch.ops.aten.float_power.Tensor_Tensor_out,
    }[operator]
    return native(*reference_args, out=reference_out)


def _call_out_and_assert(operator, args, out, reference):
    inputs = _out_input_snapshot(args)
    original = _out_metadata(out)
    assert original[1] == torch.float64
    original_storage = _out_raw_cpu(out).untyped_storage()
    original_bytes = (
        torch.empty(0, dtype=torch.uint8, device="cpu")
        .set_(original_storage, 0, (original_storage.nbytes(),), (1,))
        .clone()
    )
    version = out._version
    result = getattr(flag_gems, operator)(*args, out=out)
    if flag_gems.vendor_name == "ascend" and _out_needs_cpu_reference(operator):
        assert result.device == args[0].device == out.device
        assert reference.device.type == "cpu"
        assert out._version == version + 1
    _assert_out_inputs_unchanged(inputs)
    assert isinstance(result, torch.Tensor) and result is out
    assert result.device == original[0] and result.dtype == original[1]
    assert tuple(result.shape) == tuple(reference.shape)
    assert result.requires_grad == original[6]
    assert (result.is_conj(), result.is_neg()) == original[7:9]
    if original[2] == tuple(reference.shape):
        assert tuple(result.stride()) == original[3]
        assert result.storage_offset() == original[4]
        assert result.untyped_storage().data_ptr() == original[5]
        assert result.untyped_storage().nbytes() == original_storage.nbytes()
        # Only logical out elements may be written; retain backing padding.
        unused = torch.ones(
            original_storage.nbytes() // result.element_size(),
            dtype=torch.bool,
            device="cpu",
        )
        torch.empty(0, dtype=torch.bool, device="cpu").set_(
            unused.untyped_storage(), original[4], original[2], original[3]
        ).fill_(False)
        unused = unused.repeat_interleave(result.element_size())
        after_storage = _out_raw_cpu(out).untyped_storage()
        after_bytes = torch.empty(0, dtype=torch.uint8, device="cpu").set_(
            after_storage, 0, (after_storage.nbytes(),), (1,)
        )
        utils.gems_assert_equal(after_bytes[unused], original_bytes[unused])
    else:
        assert tuple(result.stride()) == tuple(
            torch.empty(reference.shape, device="cpu").stride()
        )
        assert result.storage_offset() == original[4]
    if result.numel():
        assert all(
            result.untyped_storage().data_ptr() != metadata[5]
            for tensor, metadata, _ in inputs
            if tensor.numel()
        )
    # Guard the original target ABI before observing values on CPU.
    utils.gems_assert_close(
        _out_raw_cpu(result),
        _out_raw_cpu(reference),
        torch.float64,
        equal_nan=True,
        atol=1e-12,
    )
    return result


@pytest.mark.float_power
@pytest.mark.float_power_tensor_tensor_out
@pytest.mark.parametrize("shapes", TENSOR_TENSOR_SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_float_power_tensor_tensor_out(shapes, dtype):
    if flag_gems.vendor_name == "enflame" and (
        shapes == ((4, 1, 5), (1, 3, 1)) or (utils.TO_CPU and shapes != ((0,), (1,)))
    ):
        pytest.skip(
            "enflame GCU has no native fp64 datapath; the raw float64 "
            "out-storage comparison cannot match an fp32-backed device "
            "buffer or the CPU fp64 reference"
        )
    base = _make_input(shapes[0], dtype, positive=True)
    exponent = _make_input(shapes[1], dtype)
    operator = "float_power_tensor_tensor_out"
    result_shape = torch.broadcast_shapes(*shapes)
    ref = _out_reference(operator, base, exponent)
    out = _out_buffer(operator, result_shape)

    _call_out_and_assert(operator, (base, exponent), out, ref)


@pytest.mark.float_power
@pytest.mark.float_power_tensor_tensor_out
@pytest.mark.parametrize("shapes", TENSOR_TENSOR_SHAPES)
@pytest.mark.parametrize("dtype", LOW_DTYPES)
def test_float_power_tensor_tensor_out_low_dtype(shapes, dtype):
    # The out buffer is float64 for every input dtype, so low-precision
    # inputs only widen the operands: int8/uint8/fp8 behave like ATen.
    base = _make_low_input(shapes[0], dtype, positive=True)
    exponent = _make_low_input(shapes[1], dtype)
    operator = "float_power_tensor_tensor_out"
    result_shape = torch.broadcast_shapes(*shapes)
    ref = _out_reference(operator, base, exponent)
    out = _out_buffer(operator, result_shape)

    _call_out_and_assert(operator, (base, exponent), out, ref)


@pytest.mark.float_power
@pytest.mark.float_power_tensor_scalar_out
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_float_power_tensor_scalar_out(shape, dtype):
    if flag_gems.vendor_name == "enflame" and shape != (0,):
        pytest.skip(
            "enflame GCU has no native fp64 datapath; the raw float64 "
            "out-storage comparison reads fp32-backed device buffers and "
            "cannot match"
        )
    base = _make_input(shape, dtype, positive=True)
    operator = "float_power_tensor_scalar_out"
    ref = _out_reference(operator, base, -0.5)
    out = _out_buffer(operator, (0,))

    _call_out_and_assert(operator, (base, -0.5), out, ref)


@pytest.mark.float_power
@pytest.mark.float_power_tensor_scalar_out
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", LOW_DTYPES)
def test_float_power_tensor_scalar_out_low_dtype(shape, dtype):
    # Low-precision base tensor with a scalar exponent into a float64 out.
    base = _make_low_input(shape, dtype, positive=True)
    operator = "float_power_tensor_scalar_out"
    ref = _out_reference(operator, base, -0.5)
    out = _out_buffer(operator, (0,))

    _call_out_and_assert(operator, (base, -0.5), out, ref)


@requires_native_fp64_on_ascend
@pytest.mark.float_power
@pytest.mark.float_power_scalar_tensor_out
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_float_power_scalar_tensor_out(shape, dtype):
    if flag_gems.vendor_name == "enflame" and shape != (0,):
        pytest.skip(
            "enflame GCU has no native fp64 datapath; the raw float64 "
            "out-storage comparison reads fp32-backed device buffers and "
            "cannot match"
        )
    exponent = _make_input(shape, dtype)
    operator = "float_power_scalar_tensor_out"
    ref = _out_reference(operator, 2.0, exponent)
    out = _out_buffer(operator, shape)

    _call_out_and_assert(operator, (2.0, exponent), out, ref)


@pytest.mark.float_power
@pytest.mark.float_power_scalar_tensor_out
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", LOW_DTYPES)
def test_float_power_scalar_tensor_out_low_dtype(shape, dtype):
    # Scalar base with a low-precision exponent tensor into a float64 out.
    exponent = _make_low_input(shape, dtype)
    operator = "float_power_scalar_tensor_out"
    ref = _out_reference(operator, 2.0, exponent)
    out = _out_buffer(operator, shape)

    _call_out_and_assert(operator, (2.0, exponent), out, ref)


@pytest.mark.float_power
@pytest.mark.float_power_tensor_tensor_out
def test_float_power_tensor_tensor_out_noncontiguous():
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU has no native fp64 datapath; the strided raw "
            "float64 out-storage comparison reads fp32-backed device "
            "buffers and cannot match"
        )
    base = torch.rand((3, 4), device=flag_gems.device)
    exponent = torch.rand((3, 4), device=flag_gems.device)
    operator = "float_power_tensor_tensor_out"
    out = _out_buffer(operator, (4, 3)).T
    ref = _out_reference(operator, base, exponent)

    result = _call_out_and_assert(operator, (base, exponent), out, ref)

    assert not result.is_contiguous()


@pytest.mark.float_power
@pytest.mark.float_power_tensor_scalar_out
def test_float_power_out_rejects_non_double_output():
    base = torch.rand(8, device=flag_gems.device)
    out = torch.empty_like(base)

    unchanged = _out_input_snapshot((base, out))
    with pytest.raises(RuntimeError, match="requires dtype Double"):
        flag_gems.float_power_tensor_scalar_out(base, 2.0, out=out)
    _assert_out_inputs_unchanged(unchanged)


@pytest.mark.float_power
@pytest.mark.float_power_tensor_scalar
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend Double storage")
@pytest.mark.parametrize("exponent", [0.0, 1.0, 1.234, -0.5])
def test_tensor_scalar_backward(exponent):
    base = torch.tensor([[0.125, 1.25], [1.75, 3.125]], dtype=torch.float64)
    x = base.view(torch.int32).to(flag_gems.device).view(torch.float64)
    base.requires_grad_()
    x.requires_grad_()
    ref = torch.float_power(base.T, exponent)
    actual = flag_gems.float_power_tensor_scalar(x.T, exponent)
    assert actual.device == x.device and ref.device.type == "cpu"
    _assert_result(_out_raw_cpu(actual), ref)
    grad = torch.tensor([[1.25, -0.5], [2.5, 0.375]], dtype=torch.float64)
    upstream = grad.view(torch.int32).to(flag_gems.device).view(torch.float64)
    (expected,) = torch.autograd.grad(ref, base, grad)
    (result,) = torch.autograd.grad(actual, x, upstream)
    assert result.device == x.device and expected.device.type == "cpu"
    utils.gems_assert_close(_out_raw_cpu(result), expected, torch.float64, atol=0)


@pytest.mark.float_power
@pytest.mark.float_power_scalar_tensor
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend Double storage")
@pytest.mark.parametrize("base", [0.5, 1.0, 1.0 + 2**-40, 2.0])
def test_scalar_tensor_backward(base):
    exponent = torch.tensor([[0.5, -1.5], [1.75, 2.0]], dtype=torch.float64)
    x = exponent.view(torch.int32).to(flag_gems.device).view(torch.float64)
    exponent.requires_grad_()
    x.requires_grad_()
    ref = torch.float_power(base, exponent.T)
    actual = flag_gems.float_power_scalar_tensor(base, x.T)
    assert actual.device == x.device and ref.device.type == "cpu"
    _assert_result(_out_raw_cpu(actual), ref)
    grad = torch.tensor([[1.5, -0.75], [2.0, -0.5]], dtype=torch.float64)
    upstream = grad.view(torch.int32).to(flag_gems.device).view(torch.float64)
    (expected,) = torch.autograd.grad(ref, exponent, grad)
    (result,) = torch.autograd.grad(actual, x, upstream)
    assert result.device == x.device and expected.device.type == "cpu"
    utils.gems_assert_close(_out_raw_cpu(result), expected, torch.float64, atol=0)


@pytest.mark.float_power
@pytest.mark.float_power_tensor_tensor_out
@pytest.mark.float_power_tensor_scalar_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend Double storage")
@pytest.mark.parametrize("tensor_exponent", [True, False])
def test_float_power_out_storage_and_errors(tensor_exponent):
    device = flag_gems.device
    base = torch.arange(1, 7, device=device, dtype=torch.float32).reshape(2, 3)
    exponent = base[0].detach() if tensor_exponent else 2.0
    op = (
        "float_power_tensor_tensor_out"
        if tensor_exponent
        else "float_power_tensor_scalar_out"
    )
    call = getattr(flag_gems, op)
    ref = _out_reference(op, base, exponent)
    storage = _out_buffer(op, (16,))
    out = storage[1:13:2].reshape(3, 2).T
    _call_out_and_assert(op, (base, exponent), out, ref)
    negative = out._neg_view()
    version = out._version
    assert call(base, exponent, out=negative) is negative
    assert negative.is_neg() and negative.device == base.device
    assert out._version == version + 1 and ref.device.type == "cpu"
    utils.gems_assert_close(_out_raw_cpu(out), -ref, torch.float64, atol=1e-12)

    vector = storage[:6].reshape(2, 3)
    call(base, exponent, out=vector)
    partial = storage[1:7].reshape(2, 3)
    transposed = storage[:6].reshape(3, 2).T
    before = _out_input_snapshot((storage,))
    with pytest.raises(RuntimeError, match="single memory location"):
        call(vector, exponent, out=partial)
    with pytest.raises(RuntimeError, match="single memory location"):
        call(vector, exponent, out=transposed)
    with pytest.raises(RuntimeError, match="single memory location"):
        call(base, exponent, out=vector[:1].expand_as(base))
    _assert_out_inputs_unchanged(before)
    disjoint = storage[8:14].reshape(2, 3)
    expected = _out_reference(op, vector, exponent)
    vector_snapshot = _out_input_snapshot((vector,))
    assert call(vector, exponent, out=disjoint) is disjoint
    _assert_out_inputs_unchanged(vector_snapshot)
    utils.gems_assert_close(_out_raw_cpu(disjoint), expected, torch.float64, atol=1e-12)
    version = vector._version
    assert call(vector, exponent, out=vector) is vector
    assert vector._version == version + 1 and vector.device == base.device
    assert expected.device.type == "cpu"
    utils.gems_assert_close(_out_raw_cpu(vector), expected, torch.float64, atol=1e-12)
    alias_f32 = storage.view(torch.float32)[:6].reshape(2, 3)
    alias_f32.copy_(base)
    expected_alias = _out_reference(op, alias_f32, exponent)
    assert call(alias_f32, exponent, out=vector) is vector
    utils.gems_assert_close(
        _out_raw_cpu(vector), expected_alias, torch.float64, atol=1e-12
    )

    empty = _out_buffer(op, (0,))
    version = empty._version
    base.requires_grad_()
    with pytest.raises(RuntimeError, match="requires dtype Double"):
        call(base, exponent, out=torch.empty_like(base))
    with pytest.raises(RuntimeError, match="automatic differentiation"):
        call(base, exponent, out=empty)
    assert empty.shape == (0,) and empty._version == version
    with torch.no_grad():
        _call_out_and_assert(op, (base, exponent), empty, ref)
    with pytest.raises(RuntimeError, match="same device"):
        call(base.detach(), exponent, out=torch.empty_like(ref, device="cpu"))


@pytest.mark.float_power
@pytest.mark.float_power_tensor_tensor_out
@pytest.mark.float_power_tensor_scalar_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend Double storage")
@pytest.mark.parametrize("tensor_exponent", [True, False])
@pytest.mark.parametrize("resize", [True, False])
def test_float_power_out_inference_mode(tensor_exponent, resize):
    base = torch.arange(1, 7, device=flag_gems.device, dtype=torch.float32)
    exponent = base if tensor_exponent else 1.234
    op = (
        "float_power_tensor_tensor_out"
        if tensor_exponent
        else "float_power_tensor_scalar_out"
    )
    call = getattr(flag_gems, op)
    expected = _out_reference(op, base, exponent)
    with torch.inference_mode():
        out = _out_buffer(op, (1,) if resize else base.shape)
        out.view(torch.int32).zero_()
    assert torch.is_inference(out)
    original = _out_input_snapshot((out,))
    with pytest.raises(RuntimeError, match="inference tensor outside InferenceMode"):
        call(base, exponent, out=out)
    _assert_out_inputs_unchanged(original)
    with torch.inference_mode():
        assert call(base, exponent, out=out) is out
    assert out.device == base.device and out.dtype == torch.float64
    assert expected.device.type == "cpu" and torch.is_inference(out)
    utils.gems_assert_close(_out_raw_cpu(out), expected, torch.float64, atol=1e-12)
