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

import random

import numpy as np
import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.sub
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("alpha", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sub_tensor_tensor(shape, alpha, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.sub(ref_inp1, ref_inp2, alpha=alpha)
    res_out = flag_gems.sub(inp1, inp2, alpha=alpha)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.sub
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sub_alpha_one(shape, dtype):
    # utils.SCALARS never contains 1, so without this case CI never executes
    # the alpha == 1 fast path.
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.sub(ref_inp1, ref_inp2, alpha=1)
    res_out = flag_gems.sub(inp1, inp2, alpha=1)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.sub
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("alpha", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sub_tensor_scalar(shape, scalar, alpha, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar
    ref_inp1 = utils.to_reference(inp1, True)

    ref_out = torch.sub(ref_inp1, inp2, alpha=alpha)
    res_out = flag_gems.sub(inp1, inp2, alpha=alpha)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.sub_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("alpha", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sub_tensor_tensor_(shape, alpha, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1.clone(), True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = ref_inp1.sub_(ref_inp2, alpha=alpha)
    res_out = flag_gems.sub_(inp1, inp2, alpha=alpha)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.sub_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sub_alpha_one_(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1.clone(), True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = ref_inp1.sub_(ref_inp2, alpha=1)
    res_out = flag_gems.sub_(inp1, inp2, alpha=1)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.sub_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("alpha", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sub_tensor_scalar_(shape, scalar, alpha, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar
    ref_inp1 = utils.to_reference(inp1.clone(), True)

    ref_out = ref_inp1.sub_(inp2, alpha=alpha)
    res_out = flag_gems.sub_(inp1, inp2, alpha=alpha)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.sub
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("alpha", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sub_scalar_tensor(shape, scalar, alpha, dtype):
    inp1 = scalar
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.sub(inp1, ref_inp2, alpha=alpha)
    res_out = flag_gems.sub(inp1, inp2, alpha=alpha)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.sub
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_sub_scalar_scalar(dtype):
    if dtype == torch.float32:
        inp1 = float(np.float32(random.random()))
        inp2 = float(np.float32(random.random()))
        alpha = float(np.float32(random.random()))
    else:
        inp1 = random.randint(0, 100)
        inp2 = random.randint(0, 100)
        alpha = random.randint(0, 100)

    ref_out = torch.sub(inp1, inp2, alpha=alpha)
    res_out = flag_gems.sub(inp1, inp2, alpha=alpha)

    if dtype == torch.int64:
        utils.gems_assert_equal(res_out, ref_out)
    else:
        utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.sub
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Issues #3267: Ascend NPU does not support complex32 dtype",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3897: TX81 does not support complex32 dtype",
)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "mthreads",
    reason="MUSA torch_musa lacks ComplexHalf kernels and mixed complex reference support",
)
@pytest.mark.parametrize("complex_dtype", utils.COMPLEX_DTYPES)
def test_sub_complex_complex(shape, complex_dtype):
    inp1 = utils.randn(shape, dtype=complex_dtype, device=flag_gems.device)
    inp2 = utils.randn(shape, dtype=complex_dtype, device=flag_gems.device)

    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.sub(ref_inp1, ref_inp2)
    res_out = flag_gems.sub(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, complex_dtype)


@pytest.mark.sub
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Issues #3267: Ascend NPU does not support complex32 dtype",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3897: TX81 does not support complex32 dtype",
)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "mthreads",
    reason="MUSA torch_musa lacks ComplexHalf kernels and mixed complex reference support",
)
@pytest.mark.parametrize("complex_dtype", utils.COMPLEX_DTYPES)
def test_sub_complex_float_tensor(shape, complex_dtype):
    inp1 = utils.randn(shape, dtype=complex_dtype, device=flag_gems.device)

    if complex_dtype == torch.complex64:
        float_dtype = torch.float32
    elif complex_dtype == torch.complex32:
        float_dtype = torch.float16
    else:
        raise ValueError(f"Unsupported complex_dtype: {complex_dtype}")
    inp2 = torch.randn(shape, dtype=float_dtype, device=flag_gems.device)

    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.sub(ref_inp1, ref_inp2)
    res_out = flag_gems.sub(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, complex_dtype)


@pytest.mark.sub
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Issues #3267: Ascend NPU does not support complex32 dtype",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3897: TX81 does not support complex32 dtype",
)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "mthreads",
    reason="MUSA torch_musa lacks ComplexHalf kernels and mixed complex reference support",
)
@pytest.mark.parametrize("complex_dtype", utils.COMPLEX_DTYPES)
def test_sub_complex_int_tensor(shape, complex_dtype):
    inp1 = utils.randn(shape, dtype=complex_dtype, device=flag_gems.device)
    inp2 = torch.randint(10, 20, shape, device=flag_gems.device)

    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.sub(ref_inp1, ref_inp2)
    res_out = flag_gems.sub(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, complex_dtype)


@pytest.mark.sub
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Issues #3267: Ascend NPU does not support complex32 dtype",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3897: TX81 does not support complex32 dtype",
)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "mthreads",
    reason="MUSA torch_musa lacks ComplexHalf kernels and mixed complex reference support",
)
@pytest.mark.parametrize("complex_dtype", utils.COMPLEX_DTYPES)
def test_sub_complex_int_scalar(shape, complex_dtype):
    inp1 = utils.randn(shape, dtype=complex_dtype, device=flag_gems.device)
    inp2 = torch.randint(10, 20, shape, device=flag_gems.device)

    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = (
        utils.to_reference(inp2, True) if isinstance(inp2, torch.Tensor) else inp2
    )

    ref_out = torch.sub(ref_inp1, ref_inp2)
    res_out = flag_gems.sub(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, complex_dtype)


@pytest.mark.sub
@pytest.mark.parametrize("order", ["tensor_first", "scalar_first"])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sub_cpu_0dim_tensor(order, dtype):
    """A 0-dim CPU tensor is a legal scalar operand of a device tensor (#6960).

    The Triton kernels require every tensor pointer on the same device, so the
    0-dim operand has to be moved; PyTorch accepts it as-is.
    """
    inp = torch.randn((2, 3), dtype=dtype, device=flag_gems.device)
    other = torch.tensor(2.0, dtype=dtype)  # CPU, 0-dim
    assert other.device.type == "cpu" and other.ndim == 0

    ref_inp = utils.to_reference(inp)
    ref_other = utils.to_reference(other)
    if order == "tensor_first":
        ref_out = torch.sub(ref_inp, ref_other)
        res_out = flag_gems.sub(inp, other)
    else:
        ref_out = torch.sub(ref_other, ref_inp)
        res_out = flag_gems.sub(other, inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.sub_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sub__cpu_0dim_tensor(dtype):
    inp = torch.randn((2, 3), dtype=dtype, device=flag_gems.device)
    other = torch.tensor(1.5, dtype=dtype)  # CPU, 0-dim
    assert other.device.type == "cpu" and other.ndim == 0

    ref_inp = utils.to_reference(inp.clone(), True)
    ref_other = utils.to_reference(other, True)

    ref_inp.sub_(ref_other)
    res_out = flag_gems.sub_(inp, other)

    utils.gems_assert_close(res_out, ref_inp, dtype)


@pytest.mark.sub
@pytest.mark.sub_
@pytest.mark.parametrize("alpha", [1.0, 1.5, True, 1 + 0j])
def test_sub_contract_rejects_integer_alpha_before_writes(alpha):
    a = torch.tensor([16777217, -3], dtype=torch.int64, device=flag_gems.device)
    b = torch.ones_like(a)
    original = a.cpu().clone()
    with pytest.raises(RuntimeError):
        flag_gems.sub(a, b, alpha=alpha)
    with pytest.raises(RuntimeError):
        flag_gems.sub_(a, b, alpha=alpha)
    utils.gems_assert_equal(a.cpu(), original)


@pytest.mark.sub
def test_sub_contract_uses_result_dtype_for_alpha():
    a = torch.tensor([3, 5], dtype=torch.int64)
    b = torch.tensor([1, 2], dtype=torch.float32)
    actual = flag_gems.sub(a.to(flag_gems.device), b.to(flag_gems.device), alpha=0.5)
    expected = torch.sub(a, b, alpha=0.5)
    utils.gems_assert_equal(actual.cpu(), expected)
    with pytest.raises(RuntimeError):
        flag_gems.sub_(a.to(flag_gems.device), b.to(flag_gems.device))


@pytest.mark.sub
def test_sub_contract_allows_only_cpu_scalars_across_devices():
    a = torch.ones(2, device=flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.sub(a, torch.ones(2))
    value = torch.tensor(2.0)
    actual = flag_gems.sub(value, a)
    utils.gems_assert_equal(actual.cpu(), torch.sub(value, torch.ones(2)))


@pytest.mark.sub
@pytest.mark.sub_
@pytest.mark.parametrize(
    "left_dtype,right_dtype",
    [(torch.bool, torch.bool), (torch.bool, torch.int32), (torch.int32, torch.bool)],
)
def test_sub_contract_rejects_bool_subtraction(left_dtype, right_dtype):
    left = torch.ones(2, dtype=left_dtype)
    right = torch.ones(2, dtype=right_dtype)
    a = left.to(flag_gems.device)
    b = right.to(flag_gems.device)
    orig = a.cpu().clone()
    for native, actual in (
        (torch.Tensor.sub, flag_gems.sub),
        (torch.Tensor.sub_, flag_gems.sub_),
    ):
        # ATen can surface this contract as RuntimeError on newer builds.
        # Keep the FlagGems exception type and require the same diagnostic.
        with pytest.raises(RuntimeError) as reference:
            native(left, right)
        with pytest.raises(NotImplementedError) as result:
            actual(a, b)
        assert str(result.value) == str(reference.value)
        utils.gems_assert_equal(a.cpu(), orig)


@pytest.mark.sub
@pytest.mark.sub_
@pytest.mark.parametrize("shape", [(), (0,), (2,)])
@pytest.mark.parametrize(
    "dtype,alpha",
    [
        (torch.uint8, -256),
        (torch.uint8, 256),
        (torch.uint8, 300),
        (torch.int8, -129),
        (torch.int8, -128),
        (torch.int16, -32769),
        (torch.int16, -32768),
        (torch.int32, -(2**31)),
        (torch.int64, 2**64),
    ],
)
def test_sub_integral_alpha_range_before_writes(shape, dtype, alpha):
    source = torch.ones(shape, dtype=dtype)
    with pytest.raises((RuntimeError, OverflowError)):
        torch.sub(source, source, alpha=alpha)
    a = source.to(flag_gems.device)
    b = source.to(flag_gems.device)
    with pytest.raises((RuntimeError, OverflowError), match="overflow"):
        flag_gems.sub(a, b, alpha=alpha)
    with pytest.raises((RuntimeError, OverflowError), match="overflow"):
        flag_gems.sub_(a, b, alpha=alpha)
    utils.gems_assert_equal(a.cpu(), source)


@pytest.mark.sub
@pytest.mark.sub_
@pytest.mark.parametrize(
    "dtype,alpha",
    [
        (torch.uint8, -255),
        (torch.uint8, 255),
        (torch.int8, 128),
        (torch.int8, 127),
        (torch.int16, 32768),
        (torch.int32, 2**31),
        (torch.int64, 2**53 + 1),
    ],
)
def test_sub_integral_alpha_range_boundary(dtype, alpha):
    source = torch.ones((2, 6), dtype=dtype)
    expected = torch.sub(source[:, ::2], source[:, ::2], alpha=alpha)
    backing = source.to(flag_gems.device)
    view = backing[:, ::2]
    result = flag_gems.sub(view, view, alpha=alpha)
    utils.gems_assert_equal(result.cpu(), expected)
    actual = flag_gems.sub_(view, view, alpha=alpha)
    assert actual is view
    utils.gems_assert_equal(actual.cpu(), expected)
    utils.gems_assert_equal(backing[:, 1::2].cpu(), source[:, 1::2])


@pytest.mark.sub
@pytest.mark.sub_
def test_sub_integral_alpha_uses_promoted_dtype_for_inplace():
    a = torch.ones(2, dtype=torch.int8)
    b = torch.ones(2, dtype=torch.int16)
    expected = getattr(a.clone(), "sub_")(b, alpha=300)
    x, y = a.to(flag_gems.device), b.to(flag_gems.device)
    actual = flag_gems.sub_(x, y, alpha=300)
    assert actual is x
    assert actual.dtype == torch.int8
    utils.gems_assert_equal(actual.cpu(), expected)


@pytest.mark.sub
@pytest.mark.sub_
@pytest.mark.parametrize("shape", [(), (0,), (2,)])
@pytest.mark.parametrize("dtype", [torch.bool, torch.float32, torch.complex64])
@pytest.mark.parametrize("alpha", [-(2**63) - 1, 2**64])
def test_sub_integral_alpha_scalar_abi_before_dispatch(shape, dtype, alpha):
    # Scalar parsing rejects these values before even bool subtraction checks.
    source = torch.ones(shape, dtype=dtype)
    with pytest.raises(OverflowError):
        torch.sub(source, source, alpha=alpha)
    with pytest.raises(OverflowError, match="ATen Scalar integer range"):
        flag_gems.sub(source, source, alpha=alpha)
    with pytest.raises(OverflowError, match="ATen Scalar integer range"):
        flag_gems.sub_(source, source, alpha=alpha)
    utils.gems_assert_equal(source, torch.ones_like(source))


@pytest.mark.sub_
def test_sub_inplace_cpu_scalar_destination_stays_on_cpu():
    destination = torch.tensor(3.0)
    other = torch.ones((), device=flag_gems.device)
    # This is the repaired host device guard, before any kernel or write.
    with pytest.raises(RuntimeError, match="same device"):
        flag_gems.sub_(destination, other)
    utils.gems_assert_equal(destination, torch.tensor(3.0))


@pytest.mark.sub
@utils._SKIP_COMPLEX
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("alpha", [1, 2])
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.float32,
        pytest.param(torch.float64, marks=utils._SKIP_FP64),
        torch.int64,
    ],
)
def test_sub_complex_number(reverse, shape, alpha, dtype):
    # A Python complex number next to a tensor of a real dtype: the result is complex.
    inp = torch.randn(shape, dtype=torch.float32, device=flag_gems.device).to(dtype)
    other = 2.5 - 0.5j
    ref_inp = utils.to_reference(inp, True)

    ref_out = (
        torch.sub(other, ref_inp, alpha=alpha)
        if reverse
        else torch.sub(ref_inp, other, alpha=alpha)
    )
    res_out = (
        flag_gems.sub(other, inp, alpha=alpha)
        if reverse
        else flag_gems.sub(inp, other, alpha=alpha)
    )

    assert res_out.dtype == torch.result_type(inp, other)
    utils.gems_assert_close(res_out, ref_out, res_out.dtype)


@pytest.mark.sub
@utils._SKIP_COMPLEX
@utils._SKIP_FP64
def test_sub_mixed_complex_uses_result_dtype():
    # A float64 value beyond the range of the parts of a complex64: the result is complex128.
    real = torch.full((3,), 1e100, dtype=torch.float64, device=flag_gems.device)
    other = utils.randn((3,), dtype=torch.complex64, device=flag_gems.device)

    for a, b in ((real, other), (other, real)):
        res_out = flag_gems.sub(a, b)
        ref_out = torch.sub(utils.to_reference(a), utils.to_reference(b))

        assert res_out.dtype == torch.complex128
        utils.gems_assert_close(res_out, ref_out, res_out.dtype)
