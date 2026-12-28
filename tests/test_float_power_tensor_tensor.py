# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from .test_float_power import _assert_result, _tensor_tensor_cpu

pytestmark = [
    pytest.mark.float_power_tensor_tensor,
    pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend coverage"),
]


@pytest.mark.parametrize("size", [31, 32, 33, 511, 512, 513, 4099])
def test_dynamic_broadcast_tail(size):
    cpu_base = torch.linspace(0.25, 1.25, 6 * (size + 1)).reshape(6, size + 1)
    cpu_exponent = torch.linspace(-3, 3, 3).reshape(3, 1)
    device_base = cpu_base.to(flag_gems.device)
    device_exponent = cpu_exponent.to(flag_gems.device)
    base = device_base[::2, 1:]
    exponent = device_exponent.expand(3, size)
    result = flag_gems.float_power_tensor_tensor(base, exponent)
    golden = torch.float_power(cpu_base[::2, 1:], cpu_exponent)
    _assert_result(_tensor_tensor_cpu(result), golden)
    assert result.shape == golden.shape
    assert result.untyped_storage().data_ptr() != base.untyped_storage().data_ptr()
    assert result.untyped_storage().data_ptr() != exponent.untyped_storage().data_ptr()
    utils.gems_assert_equal(device_base.cpu(), cpu_base)
    utils.gems_assert_equal(device_exponent.cpu(), cpu_exponent)


@pytest.mark.parametrize("layout", ["transpose", "channels_last", "scalar"])
def test_dynamic_mixed_stride(layout):
    generator = torch.Generator().manual_seed(3501)
    cpu_base = torch.rand((2, 3, 5, 13), generator=generator).add_(0.25)
    cpu_exp = torch.randn((2, 3, 5, 13), generator=generator).to(torch.float16)
    if layout == "channels_last":
        base = (
            cpu_base.permute(0, 2, 3, 1)
            .contiguous()
            .to(flag_gems.device)
            .permute(0, 3, 1, 2)
        )
        assert base.is_contiguous(memory_format=torch.channels_last)
        exponent = cpu_exp.to(flag_gems.device)
    elif layout == "transpose":
        base = cpu_base.to(flag_gems.device).transpose(-1, -2)
        exponent = cpu_exp.to(flag_gems.device).transpose(-1, -2)[:, :, :, :1]
        cpu_base = cpu_base.transpose(-1, -2)
        cpu_exp = cpu_exp.transpose(-1, -2)[:, :, :, :1]
    else:
        base = cpu_base[0, 0, 0, 0].to(flag_gems.device)
        exponent = cpu_exp.to(flag_gems.device)
        cpu_base = cpu_base[0, 0, 0, 0]
    actual = _tensor_tensor_cpu(flag_gems.float_power_tensor_tensor(base, exponent))
    _assert_result(actual, torch.float_power(cpu_base, cpu_exp))


def _double_input(values):
    cpu = torch.tensor(values, dtype=torch.float64)
    device = cpu.view(torch.int32).to(flag_gems.device).view(torch.float64)
    return cpu, device


def test_special_values_and_wide_exponents():
    cpu_base, base = _double_input(
        [
            float("nan"),
            -float("inf"),
            -3,
            -1,
            -0.0,
            0.0,
            0.125,
            1 - 2**-53,
            1,
            1 + 2**-52,
            2,
            2**-1074,
            float("inf"),
        ]
    )
    cpu_exp, exp = _double_input(
        [
            float("nan"),
            -float("inf"),
            -1e18,
            -1076,
            -1075,
            -1074,
            -1023,
            -3,
            -2,
            -0.5,
            -0.0,
            0.5,
            1,
            2,
            3,
            1023,
            1024,
            2**53 - 1,
            1e18,
            float("inf"),
        ]
    )
    actual = _tensor_tensor_cpu(flag_gems.float_power_tensor_tensor(base[:, None], exp))
    expected = torch.float_power(cpu_base[:, None], cpu_exp)
    _assert_result(actual, expected)
    utils.gems_assert_equal(actual == 0, expected == 0)
    utils.gems_assert_equal(actual.isinf(), expected.isinf())
    significant_sign = (expected == 0) | expected.isinf()
    utils.gems_assert_equal(
        torch.signbit(actual[significant_sign]),
        torch.signbit(expected[significant_sign]),
    )
    subnormal = (expected.abs() <= torch.finfo(torch.float64).tiny) & (expected != 0)
    utils.gems_assert_close(
        actual[subnormal],
        expected[subnormal],
        torch.float64,
        atol=torch.finfo(torch.float64).smallest_normal * 2**-52,
    )


@pytest.mark.parametrize("outside", [False, True])
def test_bounded_exponent_guard(outside):
    base = torch.linspace(0.25, 1.75, 2053, dtype=torch.float32)
    exp = torch.linspace(-4, 4, 2053, dtype=torch.float32)
    if outside:
        exp[0] = float("inf")
        exp[512] = float("nan")
        exp[1024] = 100.0
        exp[-1] = torch.nextafter(torch.tensor(4.0), torch.tensor(float("inf")))
    result = flag_gems.float_power_tensor_tensor(
        base.to(flag_gems.device), exp.to(flag_gems.device)
    )
    _assert_result(_tensor_tensor_cpu(result), torch.float_power(base, exp))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_float_power_small_bounded_tiles(dtype):
    # Low bits around one must survive, and powers of two stay exact.
    base = torch.tensor([2, 0.5, 1, 2, 4, 0.5, 0.25], dtype=dtype)
    exponent = torch.tensor([2.0**-26, 2.0**-26, -4, -4, 3, 4, -2])
    x = base.to(flag_gems.device)
    y = exponent.to(flag_gems.device)
    result = flag_gems.float_power_tensor_tensor(x, y)
    golden = torch.float_power(base, exponent)
    assert result.device == x.device == y.device
    assert golden.device.type == "cpu"
    actual = _tensor_tensor_cpu(result)
    _assert_result(actual, golden)
    assert actual[0] > 1.0 and actual[1] < 1.0
    utils.gems_assert_equal(actual[2:], golden[2:])


def test_float_power_normal_and_exceptional_tiles():
    # Exercise both the bounded path and isolated exceptional subtiles,
    # including a partial last tile and values on either side of one.
    base = torch.linspace(0.25, 1.75, 131101, dtype=torch.float32)
    exponent = torch.linspace(-4.0, 4.0, base.numel(), dtype=torch.float32)
    base[3101:3106] = torch.tensor([0.0, -0.0, -1.0, float("inf"), float("nan")])
    exponent[3101:3106] = torch.tensor([-1.0, 3.0, 0.5, -2.0, 0.0])
    base[-1] = 0.5
    exponent[-1] = 1025.0
    base[50000:50003] = torch.tensor([1.0, 2.0, 0.5])
    exponent[50000:50003] = 2.0**-26
    a = base.to(flag_gems.device)
    x = exponent.to(flag_gems.device)
    actual = flag_gems.float_power_tensor_tensor(a, x)
    expected = torch.float_power(base, exponent)
    assert actual.device == a.device == x.device
    assert expected.device.type == "cpu"
    result = _tensor_tensor_cpu(actual)
    _assert_result(result, expected)
    assert result[50001] > 1.0 and result[50002] < 1.0
    assert result[-1] == expected[-1]


@pytest.mark.parametrize("complex_base", [True, False])
def test_complex_broadcast(complex_base):
    """Test principal powers, mixed dtype promotion and lazy conjugation."""
    rng = torch.Generator().manual_seed(3611)
    base = torch.randn(
        (19, 1),
        dtype=torch.complex128 if complex_base else torch.float32,
        generator=rng,
    )
    exp = torch.randn((1, 23), dtype=torch.complex64, generator=rng)
    a = base.view(torch.int32).to(flag_gems.device).view(base.dtype)
    w = exp.to(flag_gems.device).conj()
    result = flag_gems.float_power_tensor_tensor(a, w)
    expected = torch.float_power(base, exp.conj())
    actual = _tensor_tensor_cpu(result)
    utils.gems_assert_close(
        actual, expected, torch.complex128, equal_nan=True, atol=1e-12
    )
    assert result.shape == expected.shape
    assert w.is_conj()


def _device_input(x):
    # Copy raw words so that a host Double never passes through an NPU Float cast.
    if x.element_size() >= 8:
        return (
            x.contiguous()
            .reshape(-1)
            .view(torch.int32)
            .to(flag_gems.device)
            .view(x.dtype)
            .reshape(x.shape)
        )
    return x.to(flag_gems.device)


@pytest.mark.parametrize("sides", ["base", "exponent", "both"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64])
def test_float_power_broadcast_grad(sides, dtype):
    base = torch.tensor([[0.5], [1.25], [2.0]], dtype=dtype)
    power = torch.tensor([[-1.25, 0.0, 1.75, 2.5]], dtype=dtype)
    if dtype.is_complex:
        base += 0.25j
        power -= 0.125j
    args = [base, power]
    device_args = [_device_input(x) for x in args]
    for left, right in (args, device_args):
        left.requires_grad_(sides != "exponent")
        right.requires_grad_(sides != "base")

    expected = torch.float_power(base, power)
    actual = flag_gems.float_power_tensor_tensor(*device_args)
    assert actual.device == device_args[0].device == device_args[1].device
    assert expected.device.type == "cpu"
    assert actual.dtype == expected.dtype
    incoming = torch.linspace(-0.75, 1.25, 12, dtype=torch.float64).reshape(4, 3)
    if expected.is_complex():
        incoming = incoming + 0.5j
    ref = torch.autograd.grad(
        expected, [x for x in args if x.requires_grad], incoming.T
    )
    got = torch.autograd.grad(
        actual, [x for x in device_args if x.requires_grad], _device_input(incoming).T
    )
    for x, y in zip(got, ref):
        assert x.device == actual.device and y.device.type == "cpu"
        utils.gems_assert_close(_tensor_tensor_cpu(x), y, dtype, atol=1e-7)


def test_float_power_negative_view_grad():
    x = torch.tensor([-1.75, -0.5, -1.25], requires_grad=True)
    y = torch.tensor([0.5, -0.75, -1.5], requires_grad=True)
    a, b = (_device_input(t.detach()).requires_grad_() for t in (x, y))
    upstream = torch.tensor([0.125, 0.75, -0.25], dtype=torch.float64)
    ref = torch.autograd.grad(torch.float_power(-x, -y), (x, y), upstream)
    got = torch.autograd.grad(
        flag_gems.float_power_tensor_tensor(a._neg_view(), b._neg_view()),
        (a, b),
        _device_input(upstream),
    )
    for u, v in zip(got, ref):
        assert u.device == a.device == b.device and v.device.type == "cpu"
        utils.gems_assert_close(_tensor_tensor_cpu(u), v, torch.float32, atol=1e-7)


def test_float_power_gradient_across_double_overflow():
    x = torch.tensor([1e-200, 1e200, 0, float("inf"), float("nan")], dtype=torch.double)
    y = torch.tensor([2, 2, 1, 1, 1], dtype=torch.double)
    g = torch.linspace(0.25, 1.0, x.numel(), dtype=torch.double)
    a, b = (_device_input(t).requires_grad_() for t in (x, y))
    ref = torch.float_power(x.requires_grad_(), y.requires_grad_())
    expect = torch.autograd.grad(ref, (x, y), g)
    z = flag_gems.float_power_tensor_tensor(a, b)
    got = torch.autograd.grad(z, (a, b), _device_input(g))
    for u, v in zip(got, expect):
        assert u.device == a.device == b.device and v.device.type == "cpu"
        utils.gems_assert_close(
            _tensor_tensor_cpu(u), v, torch.float64, equal_nan=True, atol=0
        )
