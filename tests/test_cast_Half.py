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

import itertools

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


def _cpu_reference():
    """The native reference only moves to the CPU under ``--ref cpu`` and only
    on kunlunxin, where the device eager ``aten::_cast_Half`` cannot copy a
    complex tensor.  The candidate itself always stays on its device."""
    return utils.TO_CPU and flag_gems.vendor_name == "kunlunxin"


def _reference_input(x):
    """CPU counterpart of ``x`` used by the native reference under ``--ref cpu``.

    ``--ref cpu`` is a test convention, not an automatic device redirect, so the
    reference input has to be moved explicitly.  A plain ``.cpu()`` may
    materialize an overlapping view (e.g. ``expand``) and change its strides;
    that would make the stride/alias checks compare different layouts.  Rebuild
    the CPU tensor with the exact shape and strides of the device input and copy
    the values instead, so the layout contract is preserved.
    """
    if not _cpu_reference():
        return x
    ref = torch.empty_strided(
        tuple(x.shape), tuple(x.stride()), dtype=x.dtype, device="cpu"
    )
    if x.numel():
        src = x.detach().to("cpu")
        zero_dims = [d for d in range(x.ndim) if x.shape[d] > 1 and x.stride(d) == 0]
        if zero_dims:
            # copy_() rejects an overlapping destination.  Write one slice per
            # index of each stride-zero dimension: those slices alias the same
            # storage and, for an expand, carry identical values.
            for combo in itertools.product(*(range(x.shape[d]) for d in zero_dims)):
                index = [slice(None)] * x.ndim
                for dim, i in zip(zero_dims, combo):
                    index[dim] = i
                ref[tuple(index)].copy_(src[tuple(index)])
        else:
            ref.copy_(src)
    ref.requires_grad_(x.requires_grad)
    return ref


def assert_cast(x, non_blocking=False, ref_x=None):
    if ref_x is None:
        ref_x = _reference_input(x)
    expected = torch.ops.aten._cast_Half(ref_x, non_blocking)
    actual = flag_gems.cast_Half(x, non_blocking)
    # The original assert_close(actual, expected) implied these contracts.
    # Under a CPU reference actual is moved to CPU for the value comparison,
    # so state them explicitly first to keep the device/dtype/shape contract
    # on the candidate output.
    assert actual.device == x.device
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    actual_for_compare = actual.to("cpu") if expected.device.type == "cpu" else actual
    torch.testing.assert_close(
        actual_for_compare, expected, rtol=0, atol=0, equal_nan=True
    )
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
    if expected.device.type == "cpu":
        # signbit is auxiliary validation, not the candidate call: under a CPU
        # reference compute it on the CPU, keeping the original candidate
        # output (device/dtype/shape) contract intact.
        actual_sign = actual[:-1].to("cpu")
        expected_sign = expected[:-1]
    else:
        actual_sign = actual[:-1]
        expected_sign = expected[:-1]
    assert torch.equal(torch.signbit(actual_sign), torch.signbit(expected_sign))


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
    # Under --ref cpu the reference graph is built on an independent CPU leaf
    # with the same values/layout; both graphs receive the same upstream
    # gradient values, one on each device.
    ref_x = _reference_input(x)
    actual, expected = assert_cast(x, ref_x=ref_x)
    grad_ref = torch.randn_like(expected).t().contiguous().t()
    grad = grad_ref.to(x.device) if grad_ref.device != x.device else grad_ref
    grad_actual = torch.autograd.grad(actual, x, grad)[0]
    grad_expected = torch.autograd.grad(expected, ref_x, grad_ref)[0]
    if _cpu_reference():
        # Only the KLX CPU-reference graph is on the CPU; other platforms keep
        # the original on-device comparison.
        grad_actual = grad_actual.to("cpu")
        grad_expected = grad_expected.to("cpu")
    torch.testing.assert_close(
        grad_actual,
        grad_expected,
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
    ref_x = _reference_input(x)
    actual, expected = assert_cast(x, non_blocking, ref_x=ref_x)
    grad_ref = torch.randn_like(expected)
    grad = grad_ref.to(x.device) if grad_ref.device != x.device else grad_ref
    grad_actual = torch.autograd.grad(actual, x, grad)[0]
    grad_expected = torch.autograd.grad(expected, ref_x, grad_ref)[0]
    if _cpu_reference():
        # Only the KLX CPU-reference graph is on the CPU; other platforms keep
        # the original on-device comparison.
        grad_actual = grad_actual.to("cpu")
        grad_expected = grad_expected.to("cpu")
    torch.testing.assert_close(
        grad_actual,
        grad_expected,
        rtol=0,
        atol=0,
    )
    with torch.no_grad():
        assert_cast(x, non_blocking, ref_x=_reference_input(x))
