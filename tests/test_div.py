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
import random

import numpy as np
import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.div_tensor_mode
@pytest.mark.div_tensor_mode_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Regress the Ascend FP16 tensor floor-division lowering",
)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
def test_ascend_fp16_floor_tensor_contract(shape):
    rng = torch.Generator().manual_seed(1249)
    a = torch.randn(shape, generator=rng).half()
    b = torch.randn(shape, generator=rng).half()
    b = torch.where(b == 0, torch.ones_like(b), b)
    expected = torch.div(a.double(), b.double(), rounding_mode="floor").half()
    x, y = a.to(flag_gems.device), b.to(flag_gems.device)
    result = flag_gems.div_mode(x, y, rounding_mode="floor")
    utils.gems_assert_equal(result, expected, equal_nan=True)
    result = flag_gems.div_mode_(x, y, rounding_mode="floor")
    assert result is x
    utils.gems_assert_equal(result, expected, equal_nan=True)


@pytest.mark.div_tensor_mode
@pytest.mark.div_tensor_mode_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Regress the Ascend FP16 tensor floor-division lowering",
)
@pytest.mark.parametrize(
    "functional,inplace",
    [
        (flag_gems.div_mode, flag_gems.div_mode_),
        (flag_gems.div_tensor_mode, flag_gems.div_tensor_mode_),
    ],
)
def test_ascend_fp16_floor_tensor_strided_broadcast(functional, inplace):
    eps = 2.0**-24
    a = torch.tensor(
        [
            [-0.0, 0.0],
            [0.0, -0.0],
            [2049 * eps, -2049 * eps],
            [2.5, -1.0],
            [1.0, -2.0],
            [float("inf"), float("nan")],
            [1.0, -1.0],
        ],
        dtype=torch.float16,
    )
    b = torch.tensor(
        [[1.0, -2.0, 3 * eps, float("inf"), -float("inf"), 2.0, -0.0]],
        dtype=torch.float16,
    )
    expected = torch.div(a.T.double(), b.double(), rounding_mode="floor").half()
    x, y = a.to(flag_gems.device).T, b.to(flag_gems.device)
    assert not x.is_contiguous()
    for op in (functional, inplace):
        result = op(x, y, rounding_mode="floor")
        assert (result is x) == (op is inplace)
        utils.gems_assert_equal(result, expected, equal_nan=True)
        # Equality by value accepts +0.0 for -0.0. Check the sign separately.
        zero = expected == 0
        utils.gems_assert_equal(result.cpu().signbit()[zero], expected.signbit()[zero])


def _strided_division_view(buffer, layout):
    if layout == "step":
        return buffer[:, ::2]
    if layout == "column":
        return buffer[:, 3:4]
    if layout == "transpose":
        return buffer.t()
    if layout == "permute":
        return buffer.permute(2, 0, 1)
    return buffer[1:4, 3:19:2]


STRIDED_DIVISION_SHAPES = [
    ("step", (3, 16)),
    ("column", (3, 8)),
    ("transpose", (3, 8)),
    ("permute", (2, 3, 8)),
    ("offset", (4, 20)),
]
STRIDED_DIVISION_DTYPES = list(utils.FLOAT_DTYPES)
if flag_gems.runtime.device.support_fp64:
    STRIDED_DIVISION_DTYPES.append(torch.float64)


@pytest.mark.true_divide_
@pytest.mark.div_tensor_
@pytest.mark.div_scalar_
@pytest.mark.parametrize("api", ["true_divide_", "true_divide_tensor_"])
@pytest.mark.parametrize("layout,shape", STRIDED_DIVISION_SHAPES)
@pytest.mark.parametrize("dtype", STRIDED_DIVISION_DTYPES)
@pytest.mark.parametrize("divisor", [0.7, -2.5])
@pytest.mark.parametrize(
    "other_kind", ["python", "scalar_tensor", "singleton", "same_shape", "broadcast"]
)
def test_true_divide_inplace_strided_storage(
    api, layout, shape, dtype, divisor, other_kind, caplog
):
    original = torch.arange(1, int(np.prod(shape)) + 1, dtype=torch.float64)
    original = original.reshape(shape).to(dtype)
    expected = original.clone()
    actual = original.to(flag_gems.device)
    ref_view = _strided_division_view(expected, layout)
    view = _strided_division_view(actual, layout)
    assert not view.is_contiguous()
    metadata = (view.shape, view.stride(), view.storage_offset(), view.data_ptr())

    if other_kind == "python":
        ref_other = divisor
        other = divisor
    else:
        other_shape = {
            "scalar_tensor": (),
            "singleton": (1,) * view.ndim,
            "same_shape": tuple(view.shape),
            "broadcast": (1,) * (view.ndim - 1) + (view.shape[-1],),
        }[other_kind]
        ref_other = torch.full(other_shape, divisor, dtype=dtype)
        other = ref_other.to(view.device)
    ref_view.div_(ref_other)
    operator = getattr(flag_gems, api)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(operator)):
        result = operator(view, other)
    assert f"{utils.gems_log_prefix(operator)} TRUE_DIVIDE_" in caplog.text
    assert result is view
    assert (
        view.shape,
        view.stride(),
        view.storage_offset(),
        view.data_ptr(),
    ) == metadata
    assert result.dtype == dtype and result.device == actual.device
    utils.gems_assert_close(actual.cpu(), expected, dtype)

    selected = torch.zeros(shape, dtype=torch.bool)
    _strided_division_view(selected, layout).fill_(True)
    unchanged = actual.cpu()[~selected] == original[~selected]
    utils.gems_assert_close(unchanged, torch.ones_like(unchanged), torch.bool, atol=0)


# div.Tensor with true_divide
@pytest.mark.div
@pytest.mark.div_tensor
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_div_tensor_tensor(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = torch.div(ref_inp1, ref_inp2)
    res_out = flag_gems.true_divide(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_tensor
@pytest.mark.div_scalar
@pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia", reason="NVIDIA FP32 division code generation"
)
@pytest.mark.parametrize(
    "dtype", [d for d in utils.FLOAT_DTYPES if d in (torch.float32, torch.bfloat16)]
)
def test_true_divide_preserves_subnormals(dtype):
    tiny = torch.finfo(dtype).tiny
    x = torch.tensor([tiny, -tiny, 1.0, -1.0], device=flag_gems.device, dtype=dtype)
    y = torch.tensor([2.0, 2.0, 3.0, 3.0], device=flag_gems.device, dtype=dtype)
    ref_x = utils.to_reference(x)
    ref_y = utils.to_reference(y)
    utils.gems_assert_equal(flag_gems.true_divide(x, y), torch.div(ref_x, ref_y))
    utils.gems_assert_equal(flag_gems.true_divide(x, 2.0), torch.div(ref_x, 2.0))


# div_.Tensor with true_divide_
@pytest.mark.div_
@pytest.mark.div_tensor_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_div_tensor_tensor_(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1.clone(), False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = ref_inp1.div_(ref_inp2)
    res_out = flag_gems.true_divide_(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


def _make_nonzero_float_tensor(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    return torch.where(inp >= 0, inp + 0.1, inp - 0.1)


def _make_nonzero_int_tensor(shape, dtype):
    inp = torch.randint(-100, 100, shape, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    return torch.where(inp == 0, 1, inp)


DIV_MODE_FLOAT_CASES = (
    [(None, dtype) for dtype in utils.ALL_FLOAT_DTYPES]
    + [("floor", dtype) for dtype in utils.FLOAT_DTYPES]
    + [("trunc", torch.float32)]
)


def _skip_ascend_float_floor(rounding_mode, dtype):
    if (
        flag_gems.vendor_name == "ascend"
        and rounding_mode == "floor"
        and dtype.is_floating_point
    ):
        pytest.skip(
            "Ascend CANN 9.1.1 BiShengIR fails to lower float floor division "
            "(linalg.map is illegal)"
        )


def _ref_div_rounding(a, b, rounding_mode):
    if (
        flag_gems.vendor_name == "ascend"
        and rounding_mode == "trunc"
        and not utils.TO_CPU
    ):
        dev = None
        for x in (a, b):
            if isinstance(x, torch.Tensor) and x.device.type != "cpu":
                dev = x.device
                break
        a_cpu = a.cpu() if isinstance(a, torch.Tensor) else a
        b_cpu = b.cpu() if isinstance(b, torch.Tensor) else b
        ref = utils.ref_div_rounding(a_cpu, b_cpu, rounding_mode)
        if dev is not None and isinstance(ref, torch.Tensor):
            ref = ref.to(dev)
        return ref
    return utils.ref_div_rounding(a, b, rounding_mode)


# div.Tensor_mode with rounding_mode keyword
@pytest.mark.div_tensor_mode
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("rounding_mode,dtype", DIV_MODE_FLOAT_CASES)
def test_div_tensor_mode_float(shape, rounding_mode, dtype):
    _skip_ascend_float_floor(rounding_mode, dtype)
    if (
        flag_gems.vendor_name == "enflame"
        and rounding_mode is not None
        and not utils.TO_CPU
    ):
        pytest.skip(
            "enflame device-side torch.div rounding_mode reference is approximate "
            "near integer boundaries; the FlagGems kernel matches the exact CPU "
            "reference, so this case needs --ref cpu on enflame"
        )
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = _make_nonzero_float_tensor(shape, dtype)
    ref_inp1 = utils.to_reference(inp1, False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = _ref_div_rounding(ref_inp1, ref_inp2, rounding_mode)
    res_out = flag_gems.div_tensor_mode(inp1, inp2, rounding_mode=rounding_mode)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_tensor_mode
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("rounding_mode", ["trunc", "floor"])
@pytest.mark.parametrize("dtype", utils.INT_DTYPES)
def test_div_tensor_mode_int(shape, rounding_mode, dtype):
    _skip_ascend_float_floor(rounding_mode, dtype)
    inp1 = torch.randint(-100, 100, shape, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    inp2 = _make_nonzero_int_tensor(shape, dtype)
    ref_inp1 = utils.to_reference(inp1, False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = _ref_div_rounding(ref_inp1, ref_inp2, rounding_mode)
    res_out = flag_gems.div_tensor_mode(inp1, inp2, rounding_mode=rounding_mode)

    utils.gems_assert_equal(res_out, ref_out)


# div_.Tensor_mode with rounding_mode keyword
@pytest.mark.div_tensor_mode_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("rounding_mode,dtype", DIV_MODE_FLOAT_CASES)
def test_div_tensor_mode_float_(shape, rounding_mode, dtype):
    _skip_ascend_float_floor(rounding_mode, dtype)
    if (
        flag_gems.vendor_name == "enflame"
        and rounding_mode is not None
        and not utils.TO_CPU
    ):
        pytest.skip(
            "enflame device-side torch.div rounding_mode reference is approximate "
            "near integer boundaries; the FlagGems kernel matches the exact CPU "
            "reference, so this case needs --ref cpu on enflame"
        )
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = _make_nonzero_float_tensor(shape, dtype)
    ref_inp1 = utils.to_reference(inp1.clone(), False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = _ref_div_rounding(ref_inp1, ref_inp2, rounding_mode)
    res_out = flag_gems.div_tensor_mode_(inp1, inp2, rounding_mode=rounding_mode)

    assert res_out is inp1
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_tensor_mode_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("rounding_mode", ["trunc", "floor"])
@pytest.mark.parametrize("dtype", utils.INT_DTYPES)
def test_div_tensor_mode_int_(shape, rounding_mode, dtype):
    _skip_ascend_float_floor(rounding_mode, dtype)
    inp1 = torch.randint(-100, 100, shape, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    inp2 = _make_nonzero_int_tensor(shape, dtype)
    ref_inp1 = utils.to_reference(inp1.clone(), False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = _ref_div_rounding(ref_inp1, ref_inp2, rounding_mode)
    res_out = flag_gems.div_tensor_mode_(inp1, inp2, rounding_mode=rounding_mode)

    assert res_out is inp1
    utils.gems_assert_equal(res_out, ref_out)


# div.Scalar_mode with rounding_mode keyword
@pytest.mark.div_scalar_mode
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("rounding_mode,dtype", DIV_MODE_FLOAT_CASES)
def test_div_scalar_mode_float(shape, rounding_mode, dtype):
    _skip_ascend_float_floor(rounding_mode, dtype)
    if (
        flag_gems.vendor_name == "enflame"
        and rounding_mode is not None
        and not utils.TO_CPU
    ):
        pytest.skip(
            "enflame device-side torch.div rounding_mode reference is approximate "
            "near integer boundaries; the FlagGems kernel matches the exact CPU "
            "reference, so this case needs --ref cpu on enflame"
        )
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    scalar = -2.5
    ref_inp = utils.to_reference(inp, False)

    ref_out = _ref_div_rounding(ref_inp, scalar, rounding_mode)
    res_out = flag_gems.div_scalar_mode(inp, scalar, rounding_mode=rounding_mode)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_scalar_mode
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("rounding_mode", ["trunc", "floor"])
@pytest.mark.parametrize("dtype", utils.INT_DTYPES)
def test_div_scalar_mode_int(shape, rounding_mode, dtype):
    _skip_ascend_float_floor(rounding_mode, dtype)
    inp = torch.randint(-100, 100, shape, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    scalar = -3
    ref_inp = utils.to_reference(inp, False)

    ref_out = utils.ref_div_rounding(ref_inp, scalar, rounding_mode)
    res_out = flag_gems.div_scalar_mode(inp, scalar, rounding_mode=rounding_mode)

    utils.gems_assert_equal(res_out, ref_out)


# div_.Scalar_mode with rounding_mode keyword
@pytest.mark.div_scalar_mode_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("rounding_mode,dtype", DIV_MODE_FLOAT_CASES)
def test_div_scalar_mode_float_(shape, rounding_mode, dtype):
    _skip_ascend_float_floor(rounding_mode, dtype)
    if (
        flag_gems.vendor_name == "enflame"
        and rounding_mode is not None
        and not utils.TO_CPU
    ):
        pytest.skip(
            "enflame device-side torch.div rounding_mode reference is approximate "
            "near integer boundaries; the FlagGems kernel matches the exact CPU "
            "reference, so this case needs --ref cpu on enflame"
        )
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    scalar = -2.5
    ref_inp = utils.to_reference(inp.clone(), False)

    ref_out = _ref_div_rounding(ref_inp, scalar, rounding_mode)
    res_out = flag_gems.div_scalar_mode_(inp, scalar, rounding_mode=rounding_mode)

    assert res_out is inp
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_scalar_mode_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("rounding_mode", ["trunc", "floor"])
@pytest.mark.parametrize("dtype", utils.INT_DTYPES)
def test_div_scalar_mode_int_(shape, rounding_mode, dtype):
    _skip_ascend_float_floor(rounding_mode, dtype)
    inp = torch.randint(-100, 100, shape, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    scalar = -3
    ref_inp = utils.to_reference(inp.clone(), False)

    ref_out = utils.ref_div_rounding(ref_inp, scalar, rounding_mode)
    res_out = flag_gems.div_scalar_mode_(inp, scalar, rounding_mode=rounding_mode)

    assert res_out is inp
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.div_scalar_mode
@pytest.mark.div_scalar_mode_
def test_div_scalar_mode_floor_boundary():
    # The fp32 quotient can round up to the next integer before floor.
    x = torch.tensor([-1.02700007, -2.70800018, -0.625, 0.0], dtype=torch.float32)
    expected = torch.div(x, 0.001, rounding_mode="floor")
    buf = torch.zeros((4, 2), device=flag_gems.device)
    view = buf[:, 0]
    view.copy_(x)
    result = flag_gems.div_scalar_mode(view, 0.001, rounding_mode="floor")
    utils.gems_assert_equal(result, expected)
    assert flag_gems.div_scalar_mode_(view, 0.001, rounding_mode="floor") is view
    utils.gems_assert_equal(view, expected)
    utils.gems_assert_equal(buf[:, 1], torch.zeros_like(x))


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("div_tensor_mode", marks=pytest.mark.div_tensor_mode),
        pytest.param("div_tensor_mode_", marks=pytest.mark.div_tensor_mode_),
        pytest.param("div_scalar_mode", marks=pytest.mark.div_scalar_mode),
        pytest.param("div_scalar_mode_", marks=pytest.mark.div_scalar_mode_),
    ],
)
@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=utils._SKIP_FP64)]
)
@pytest.mark.parametrize("shape", [(128,), (32, 64), (4, 8, 16)])
@pytest.mark.parametrize("rounding_mode", ["floor", "trunc"])
def test_div_mode_overload(name, dtype, shape, rounding_mode, caplog):
    op = getattr(flag_gems, name)
    # Signed integers exercise both sides of each rounding boundary exactly.
    n = int(np.prod(shape))
    values = torch.arange(-n // 2, n // 2, dtype=dtype).reshape(shape)
    expected = torch.div(values, 3.0, rounding_mode=rounding_mode)
    inp = values.to(flag_gems.device)
    other = torch.full_like(inp, 3.0) if "tensor" in name else 3.0
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(op)):
        result = op(inp, other, rounding_mode=rounding_mode)
    assert f"{utils.gems_log_prefix(op)} {name.upper()}" in caplog.messages
    if name.endswith("_"):
        assert result is inp
    utils.gems_assert_equal(result, expected)


# div.Tensor with true_divide
@pytest.mark.div_tensor
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_div_tensor_scalar(shape, scalar, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float16:
        pytest.skip("Issue #3796: not working")

    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar
    ref_inp1 = utils.to_reference(inp1, False)

    ref_out = utils.ref_div_rounding(ref_inp1, inp2, None)
    res_out = flag_gems.true_divide(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


# div_.Tensor with true_divide_
@pytest.mark.div_tensor_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_div_tensor_scalar_(shape, scalar, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float16:
        pytest.skip("Issue #3796: not working")

    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar
    ref_inp1 = utils.to_reference(inp1.clone(), False)

    ref_out = utils.ref_div_rounding(ref_inp1, inp2, None)
    res_out = flag_gems.true_divide_(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_div_scalar_(shape, scalar, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone(), False)

    ref_out = utils.ref_div_rounding(ref_inp, scalar, None)
    res_out = flag_gems.true_divide_(inp, scalar)

    assert res_out is inp
    utils.gems_assert_close(inp, ref_out, dtype, equal_nan=True)


# div.Scalar with true_divide
@pytest.mark.div_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_div_scalar_tensor(shape, scalar, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float16:
        pytest.skip("Issue #3796: not working")

    inp1 = scalar
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = utils.ref_div_rounding(inp1, ref_inp2, None)
    res_out = flag_gems.true_divide(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


# div.Scalar with true_divide
@pytest.mark.div_scalar
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_div_scalar_scalar(dtype):
    if dtype == torch.float32:
        inp1 = float(np.float32(random.random() + 0.01))
        inp2 = float(np.float32(random.random() + 0.01))
    else:
        inp1 = random.randint(1, 100)
        inp2 = random.randint(1, 100)

    ref_out = torch.div(inp1, inp2)
    res_out = flag_gems.true_divide(inp1, inp2)

    if dtype == torch.int64:
        utils.gems_assert_equal(res_out, ref_out)
    else:
        utils.gems_assert_close(res_out, ref_out, dtype)


# div.Tensor
# Complex
@pytest.mark.div_tensor
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="torch_gcu cannot upload complex tensors",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Issues #3267: Ascend NPU does not support complex32 dtype",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3897: TX81 does not support complex32 dtype",
)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("complex_dtype", utils.COMPLEX_DTYPES)
def test_div_complex_complex(shape, complex_dtype):
    if flag_gems.vendor_name == "mthreads" and complex_dtype == torch.complex32:
        pytest.skip("mthreads does not support complex32 dtype")

    inp1 = utils.randn(shape, dtype=complex_dtype, device=flag_gems.device)
    inp2 = utils.randn(shape, dtype=complex_dtype, device=flag_gems.device)

    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = utils.ref_div_rounding(ref_inp1, ref_inp2, None)
    res_out = flag_gems.true_divide(inp1, inp2)

    # mthreads does not support torch.isclose for complex types on device,
    # so move to CPU before comparison.
    if flag_gems.vendor_name in ("mthreads", "kunlunxin"):
        res_out = res_out.to("cpu")
        ref_out = ref_out.to("cpu")
    utils.gems_assert_close(res_out, ref_out, complex_dtype, equal_nan=True)


# div.Tensor
# Complex
@pytest.mark.div_tensor
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="torch_gcu cannot upload complex tensors",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Issues #3267: Ascend NPU does not support complex32 dtype",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3897: TX81 does not support complex32 dtype",
)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("complex_dtype", utils.COMPLEX_DTYPES)
def test_div_complex_float_tensor(shape, complex_dtype):
    if flag_gems.vendor_name == "mthreads" and complex_dtype == torch.complex32:
        pytest.skip("mthreads does not support complex32 dtype")

    inp1 = utils.randn(shape, dtype=complex_dtype, device=flag_gems.device)

    if complex_dtype == torch.complex64:
        float_dtype = torch.float32
    elif complex_dtype == torch.complex32:
        float_dtype = torch.float16
    else:
        raise ValueError(f"Unsupported complex_dtype: {complex_dtype}")

    inp2 = torch.randn(shape, dtype=float_dtype, device=flag_gems.device)

    # mthreads native torch.div returns incorrect results for complex / float,
    # so compute ref on CPU to get correct baseline.
    # Also, mthreads does not support torch.isclose for complex types on device.
    if flag_gems.vendor_name == "mthreads":
        ref_out = torch.div(inp1.to("cpu"), inp2.to("cpu")).to(dtype=complex_dtype)
    else:
        ref_inp1 = utils.to_reference(inp1, True)
        ref_inp2 = utils.to_reference(inp2, True)
        ref_out = utils.ref_div_rounding(ref_inp1, ref_inp2, None)

    res_out = flag_gems.true_divide(inp1, inp2)

    if flag_gems.vendor_name in ("mthreads", "kunlunxin"):
        res_out = res_out.to("cpu")
        ref_out = ref_out.to("cpu")
    utils.gems_assert_close(res_out, ref_out, complex_dtype, equal_nan=True)


# div.Tensor
# Complex
@pytest.mark.div_tensor
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="torch_gcu cannot upload complex tensors",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Issues #3267: Ascend NPU does not support complex32 dtype",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3897: TX81 does not support complex32 dtype",
)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("complex_dtype", utils.COMPLEX_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="torch_gcu cannot upload complex tensors",
)
def test_div_tensor_int(shape, complex_dtype):
    if flag_gems.vendor_name == "mthreads" and complex_dtype == torch.complex32:
        pytest.skip("mthreads does not support complex32 dtype")
    inp1 = utils.randn(shape, dtype=complex_dtype, device=flag_gems.device)
    inp2 = torch.randint(1, 20, shape, device=flag_gems.device)

    # mthreads native torch.div returns incorrect results for complex / int,
    # so compute ref on CPU to get correct baseline.
    # Also, mthreads does not support torch.isclose for complex types on device.
    if flag_gems.vendor_name == "mthreads":
        ref_out = torch.div(inp1.to("cpu"), inp2.to("cpu")).to(dtype=complex_dtype)
    else:
        ref_inp1 = utils.to_reference(inp1, True)
        ref_inp2 = utils.to_reference(inp2, True)
        ref_out = utils.ref_div_rounding(ref_inp1, ref_inp2, None)

    res_out = flag_gems.true_divide(inp1, inp2)

    if flag_gems.vendor_name in ("mthreads", "kunlunxin"):
        res_out = res_out.to("cpu")
        ref_out = ref_out.to("cpu")
    utils.gems_assert_close(res_out, ref_out, complex_dtype, equal_nan=True)


@pytest.mark.div_scalar
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Issues #3267: Ascend NPU does not support complex32 dtype",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3897: TX81 does not support complex32 dtype",
)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("complex_dtype", utils.COMPLEX_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="torch_gcu cannot upload complex tensors",
)
def test_div_complex_int_scalar(shape, complex_dtype):
    if flag_gems.vendor_name == "mthreads" and complex_dtype == torch.complex32:
        pytest.skip("mthreads does not support complex32 dtype")
    inp1 = utils.randn(shape, dtype=complex_dtype, device=flag_gems.device)
    inp2 = 3

    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = inp2

    ref_out = utils.ref_div_rounding(ref_inp1, ref_inp2, None)
    res_out = flag_gems.true_divide(inp1, inp2)

    # mthreads does not support torch.isclose for complex types on device,
    # so move to CPU before comparison.
    if flag_gems.vendor_name in ("mthreads", "kunlunxin"):
        res_out = res_out.to("cpu")
        ref_out = ref_out.to("cpu")
    utils.gems_assert_close(res_out, ref_out, complex_dtype, equal_nan=True)


@pytest.mark.div_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_div_out_tensor_tensor(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = torch.empty_like(ref_inp1)
    torch.div(ref_inp1, ref_inp2, out=ref_out)

    out = torch.empty_like(inp1)
    res_out = flag_gems.true_divide_out(inp1, inp2, out)

    assert res_out is out
    utils.gems_assert_close(out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_div_out_tensor_scalar(shape, scalar, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, False)

    ref_out = torch.empty_like(ref_inp)
    torch.div(ref_inp, scalar, out=ref_out)

    out = torch.empty_like(inp)
    res_out = flag_gems.true_divide_out(inp, scalar, out)

    assert res_out is out
    utils.gems_assert_close(out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_div_out_scalar_tensor(shape, scalar, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, False)

    ref_out = utils.ref_div_rounding(scalar, ref_inp, None)

    out = torch.empty_like(inp)
    res_out = flag_gems.true_divide_out(scalar, inp, out)

    assert res_out is out
    utils.gems_assert_close(out, ref_out, dtype, equal_nan=True)


# ---------------------------------------------------------------------------
# div_mode / div_mode_
# Covers aten: div.Tensor_mode, div.Scalar_mode, div_.Tensor_mode,
#              div_.Scalar_mode (and their divide.* aliases)
# ---------------------------------------------------------------------------

ROUNDING_MODES = ["trunc", "floor"]


@pytest.mark.div_mode
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("rounding_mode", ROUNDING_MODES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_div_mode_tensor(shape, rounding_mode, dtype):
    _skip_ascend_float_floor(rounding_mode, dtype)
    # div.Tensor_mode: div_mode(Tensor, Tensor, rounding_mode=...)
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame device-side torch.div rounding_mode reference is approximate "
            "near integer boundaries; the FlagGems kernel matches the exact CPU "
            "reference, so this case needs --ref cpu on enflame"
        )
    if rounding_mode == "trunc" and dtype in (torch.float16, torch.bfloat16):
        pytest.skip(
            "trunc_divide uses libdevice.div_rn which only supports float32/float64"
        )
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if flag_gems.vendor_name == "cambricon":
        inp2 = _make_nonzero_float_tensor(shape, dtype)
    else:
        inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        # avoid divide-by-zero for floor/trunc modes
        inp2 = torch.where(inp2 >= 0, inp2 + 1e-3, inp2 - 1e-3)
    ref_inp1 = utils.to_reference(inp1, False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = _ref_div_rounding(ref_inp1, ref_inp2, rounding_mode)

    # The top-level div_mode resolves to the backend specialization (with the
    # correct half-precision floor algorithm) via SpecOpRegistrar.
    res_out = flag_gems.div_mode(inp1, inp2, rounding_mode=rounding_mode)

    # mthreads: floor/trunc division with float16/bfloat16 produces ±1~5 integer
    # boundary errors due to float16 not representing small divisors exactly (e.g.
    # 0.001 becomes 0.0010004 in fp16) and different rounding paths between the
    # Triton kernel and CPU/mthreads native implementations. Use atol=5 for these cases.
    if (
        flag_gems.vendor_name == "mthreads"
        and rounding_mode in ("floor", "trunc")
        and dtype in (torch.float16, torch.bfloat16)
    ):
        utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True, atol=5)
    else:
        utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_mode
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend FP32 truncation")
@pytest.mark.parametrize("divisor", [0.001, 0.1])
def test_ascend_trunc_integer_boundaries(divisor):
    # Include values that round to an integer and values just below it.
    x = torch.tensor(
        [0.111, -0.222, 0.237, -0.924, 0.7, -0.7, 5.5, 5.499999523162842],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    y = torch.full_like(x, divisor)
    expected = torch.div(
        utils.to_reference(x).cpu(), utils.to_reference(y).cpu(), rounding_mode="trunc"
    )
    for rhs in (divisor, y):
        result = flag_gems.div_mode(x, rhs, rounding_mode="trunc")
        utils.gems_assert_equal(result, expected)
        inplace = x.clone()
        flag_gems.div_mode_(inplace, rhs, rounding_mode="trunc")
        utils.gems_assert_equal(inplace, expected)


@pytest.mark.div_mode
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("rounding_mode", ROUNDING_MODES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_div_mode_scalar(shape, scalar, rounding_mode, dtype):
    _skip_ascend_float_floor(rounding_mode, dtype)
    # div.Scalar_mode: div_mode(Tensor, scalar, rounding_mode=...)
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame device-side torch.div rounding_mode reference is approximate "
            "near integer boundaries; the FlagGems kernel matches the exact CPU "
            "reference, so this case needs --ref cpu on enflame"
        )
    if rounding_mode == "trunc" and dtype in (torch.float16, torch.bfloat16):
        pytest.skip(
            "trunc_divide uses libdevice.div_rn which only supports float32/float64"
        )
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, False)

    # For trunc mode, use Tensor_mode reference with the scalar cast to the
    # input dtype. aten's CUDA Scalar_mode path uses approximate division
    # internally, producing off-by-one results near integer boundaries that
    # differ from both CPU and f64 references. Casting the scalar to the same
    # dtype gives the correct IEEE 754 result that our kernel matches.
    if rounding_mode == "trunc" and isinstance(scalar, float):
        scalar_device = ref_inp.device
        scalar_tensor = torch.tensor(scalar, dtype=dtype, device=scalar_device)
        ref_out = _ref_div_rounding(ref_inp, scalar_tensor, rounding_mode)
    else:
        ref_out = _ref_div_rounding(ref_inp, scalar, rounding_mode)

    res_out = flag_gems.div_mode(inp, scalar, rounding_mode=rounding_mode)

    # mthreads: floor/trunc division with float16/bfloat16 produces ±1~5 integer
    # boundary errors due to float16 not representing small divisors exactly (e.g.
    # 0.001 becomes 0.0010004 in fp16) and different rounding paths between the
    # Triton kernel and CPU/mthreads native implementations. Use atol=5 for these cases.
    if (
        flag_gems.vendor_name == "mthreads"
        and rounding_mode in ("floor", "trunc")
        and dtype in (torch.float16, torch.bfloat16)
    ):
        utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True, atol=5)
    else:
        utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_mode_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("rounding_mode", ROUNDING_MODES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_div_mode_tensor_(shape, rounding_mode, dtype):
    _skip_ascend_float_floor(rounding_mode, dtype)
    # div_.Tensor_mode: div_mode_(Tensor, Tensor, rounding_mode=...)
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame device-side torch.div rounding_mode reference is approximate "
            "near integer boundaries; the FlagGems kernel matches the exact CPU "
            "reference, so this case needs --ref cpu on enflame"
        )
    if rounding_mode == "trunc" and dtype in (torch.float16, torch.bfloat16):
        pytest.skip(
            "trunc_divide uses libdevice.div_rn which only supports float32/float64"
        )

    # mthreads: floor/trunc division with float16/bfloat16 has precision boundary issues.
    # The mthreads specialization and CPU reference diverge on edge cases with small divisors.
    if (
        flag_gems.vendor_name == "mthreads"
        and rounding_mode in ("floor", "trunc")
        and dtype in (torch.float16, torch.bfloat16)
    ):
        pytest.skip(
            "mthreads: floor/trunc division with float16/bfloat16 has precision issues"
        )
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if flag_gems.vendor_name == "cambricon":
        inp2 = _make_nonzero_float_tensor(shape, dtype)
    else:
        inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        inp2 = torch.where(inp2 >= 0, inp2 + 1e-3, inp2 - 1e-3)
    ref_inp1 = utils.to_reference(inp1.clone(), False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = _ref_div_rounding(ref_inp1, ref_inp2, rounding_mode)

    if flag_gems.vendor_name in ("mthreads", "kunlunxin"):
        res_out = flag_gems.div_mode_(inp1, inp2, rounding_mode=rounding_mode)
    else:
        res_out = flag_gems.ops.div_mode_(inp1, inp2, rounding_mode=rounding_mode)

    # mthreads: floor/trunc division with float16/bfloat16 produces ±1~5 integer
    # boundary errors due to float16 not representing small divisors exactly (e.g.
    # 0.001 becomes 0.0010004 in fp16) and different rounding paths between the
    # Triton kernel and CPU/mthreads native implementations. Use atol=5 for these cases.
    if (
        flag_gems.vendor_name == "mthreads"
        and rounding_mode in ("floor", "trunc")
        and dtype in (torch.float16, torch.bfloat16)
    ):
        utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True, atol=5)
    else:
        utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_mode_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("rounding_mode", ROUNDING_MODES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_div_mode_scalar_(shape, scalar, rounding_mode, dtype):
    _skip_ascend_float_floor(rounding_mode, dtype)
    # div_.Scalar_mode: div_mode_(Tensor, scalar, rounding_mode=...)
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame device-side torch.div rounding_mode reference is approximate "
            "near integer boundaries; the FlagGems kernel matches the exact CPU "
            "reference, so this case needs --ref cpu on enflame"
        )
    if rounding_mode == "trunc" and dtype in (torch.float16, torch.bfloat16):
        pytest.skip(
            "trunc_divide uses libdevice.div_rn which only supports float32/float64"
        )
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone(), False)
    # Same workaround as test_div_mode_scalar: use Tensor_mode reference for
    # float scalars in trunc mode to avoid aten CUDA's approximate-division
    # inaccuracy on the Scalar_mode path.
    if rounding_mode == "trunc" and isinstance(scalar, float):
        scalar_device = ref_inp.device
        scalar_tensor = torch.tensor(scalar, dtype=dtype, device=scalar_device)
        ref_out = _ref_div_rounding(ref_inp, scalar_tensor, rounding_mode)
    else:
        ref_out = _ref_div_rounding(ref_inp, scalar, rounding_mode)
    res_out = flag_gems.div_mode_(inp, scalar, rounding_mode=rounding_mode)

    # mthreads: floor/trunc division with float16/bfloat16 produces ±1~5 integer
    # boundary errors due to float16 not representing small divisors exactly (e.g.
    # 0.001 becomes 0.0010004 in fp16) and different rounding paths between the
    # Triton kernel and CPU/mthreads native implementations. Use atol=5 for these cases.
    if (
        flag_gems.vendor_name == "mthreads"
        and rounding_mode in ("floor", "trunc")
        and dtype in (torch.float16, torch.bfloat16)
    ):
        utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True, atol=5)
    else:
        utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_tensor
@pytest.mark.parametrize("order", ["tensor_first", "scalar_first"])
@pytest.mark.parametrize("rounding_mode,dtype", DIV_MODE_FLOAT_CASES)
def test_div_cpu_0dim_tensor(order, rounding_mode, dtype):
    """A 0-dim CPU tensor is a legal scalar operand of a device tensor (#6960).

    The Triton kernels require every tensor pointer on the same device, so the
    0-dim operand has to be moved; PyTorch accepts it as-is. The
    (rounding_mode, dtype) matrix mirrors DIV_MODE_FLOAT_CASES, which excludes
    trunc for float16/bfloat16.
    """
    inp = torch.randn((2, 3), dtype=dtype, device=flag_gems.device)
    other = torch.tensor(2.0, dtype=dtype)  # CPU, 0-dim
    assert other.device.type == "cpu" and other.ndim == 0

    ref_inp = utils.to_reference(inp, False)
    ref_other = utils.to_reference(other, False)
    if order == "tensor_first":
        ref_out = utils.ref_div_rounding(ref_inp, ref_other, rounding_mode)
        res_out = flag_gems.ops.div_mode(inp, other, rounding_mode=rounding_mode)
    else:
        ref_out = utils.ref_div_rounding(ref_other, ref_inp, rounding_mode)
        res_out = flag_gems.ops.div_mode(other, inp, rounding_mode=rounding_mode)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_tensor_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_div_cpu_0dim_tensor_(dtype):
    inp = torch.randn((2, 3), dtype=dtype, device=flag_gems.device)
    other = torch.tensor(2.0, dtype=dtype)  # CPU, 0-dim
    assert other.device.type == "cpu" and other.ndim == 0

    ref_inp = utils.to_reference(inp, False)
    ref_other = utils.to_reference(other, False)

    ref_inp.div_(ref_other)
    flag_gems.true_divide_(inp, other)

    utils.gems_assert_close(inp, ref_inp, dtype, equal_nan=True)


# div.Tensor / div.Scalar on low-precision dtypes.
# Native true division promotes int8/uint8 operands to float32; fp8 division is
# not implemented natively on CUDA, so the reference runs through float32.
@pytest.mark.div_tensor
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.FP8_DTYPES)
def test_div_tensor_low_precision(shape, dtype):
    if dtype in utils.BYTE_DTYPES:
        if dtype == torch.uint8:
            inp1 = torch.randint(1, 100, shape, dtype=dtype, device=flag_gems.device)
            inp2 = torch.randint(1, 100, shape, dtype=dtype, device=flag_gems.device)
        else:
            inp1 = torch.randint(-100, 100, shape, dtype=dtype, device=flag_gems.device)
            inp2 = torch.randint(-100, 100, shape, dtype=dtype, device=flag_gems.device)
            inp2 = torch.where(inp2 == 0, 1, inp2)
        ref_inp1 = utils.to_reference(inp1, False)
        ref_inp2 = utils.to_reference(inp2, False)

        ref_out = torch.div(ref_inp1, ref_inp2)
        res_out = flag_gems.true_divide(inp1, inp2)

        assert res_out.dtype == torch.float32
        utils.gems_assert_close(res_out, ref_out, torch.float32)
    else:
        if flag_gems.vendor_name == "enflame":
            pytest.skip(
                "torch_gcu does not implement aten fp8 eq/where; the fp8 "
                "reference scaffolding aborts before the FlagGems kernel runs"
            )
        inp1 = (
            torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
            .clamp(-4, 4)
            .to(dtype)
        )
        inp2 = (
            torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
            .clamp(-4, 4)
            .to(dtype)
        )
        # Test for zero after FP8 rounding. Some backends lack FP8 where;
        # selection in FP32 preserves every nonzero value in this finite input.
        denominator = inp2.float()
        inp2 = torch.where(denominator == 0, 1.0, denominator).to(dtype)
        ref_inp1 = utils.to_reference(inp1.float())
        ref_inp2 = utils.to_reference(inp2.float())

        ref_out = torch.div(ref_inp1, ref_inp2)
        res_out = flag_gems.true_divide(inp1, inp2)

        assert res_out.dtype == torch.float32
        utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.div_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.FP8_DTYPES)
def test_div_scalar_low_precision(shape, scalar, dtype):
    if dtype in utils.BYTE_DTYPES:
        if dtype == torch.uint8:
            inp = torch.randint(1, 100, shape, dtype=dtype, device=flag_gems.device)
        else:
            inp = torch.randint(-100, 100, shape, dtype=dtype, device=flag_gems.device)
        ref_inp = utils.to_reference(inp, False)

        ref_out = torch.div(ref_inp, scalar)
        res_out = flag_gems.true_divide(inp, scalar)

        assert res_out.dtype == torch.float32
        utils.gems_assert_close(res_out, ref_out, torch.float32)
    else:
        if flag_gems.vendor_name == "enflame":
            pytest.skip(
                "FlagGems true_divide follows aten fp8 type promotion and returns "
                "float8, matching the shared kernel; this case asserts a float32 "
                "result computed in fp32 to avoid fp8 overflow"
            )
        inp = (
            torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
            .clamp(-4, 4)
            .to(dtype)
        )
        ref_out = torch.div(utils.to_reference(inp.float()), scalar)
        res_out = flag_gems.true_divide(inp, scalar)

        assert res_out.dtype == torch.float32
        utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.div_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", [s for s in utils.SCALARS if abs(s) >= 0.01])
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_div_scalar__low_precision(shape, scalar, dtype):
    # In-place div keeps the self tensor's dtype. Native div_ on integer
    # tensors rejects the float promotion outright ("result type Float can't
    # be cast to ...") and is not implemented for fp8; FlagGems keeps the fp8
    # in-place path working, so only fp8 is covered here with a float32
    # reference. Scalars are restricted so the quotient stays inside the fp8
    # representable range: float8_e4m3fn saturates to NaN on overflow in the
    # reference cast while the gems kernel saturates to the dtype max, and
    # values beyond that are implementation-defined on both sides.
    inp = (
        torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
        .clamp(-4, 4)
        .to(dtype)
    )
    ref_out = torch.div(utils.to_reference(inp.float()), scalar).to(dtype)
    res_out = flag_gems.true_divide_(inp, scalar)

    assert res_out is inp
    assert res_out.dtype == dtype
    utils.gems_assert_close(res_out.float(), ref_out.float(), torch.float32)


# ---------------------------------------------------------------------------
# Extended coverage: value-range grid for div.Scalar — the existing tests use
# randn (~[-3, 3]) and SCALARS; the dtype-edge ranges are the uncovered part.
# ---------------------------------------------------------------------------

DIV_SCALAR_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),
    ("[min,0]", None, 0.0),
]


def _make_div_scalar_input(shape, dtype, lo, hi):
    if lo is None or hi is None:
        cap = 1e12 if dtype is torch.float32 else torch.finfo(dtype).max / 4
        lo = -cap if lo is None else lo
        hi = cap if hi is None else hi
    return torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(lo, hi)


@pytest.mark.div_scalar
@pytest.mark.parametrize("rng", DIV_SCALAR_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_div_scalar_value_ranges(shape, rng, dtype):
    # Dividing wide-range numerators (up to the dtype edge) by a fixed scalar
    # pins the quotient overflow/underflow behaviour ATen exhibits.
    _, lo, hi = rng
    inp1 = _make_div_scalar_input(shape, dtype, lo, hi)
    ref_inp1 = utils.to_reference(inp1, False)

    ref_out = utils.ref_div_rounding(ref_inp1, -2.0, None)
    res_out = flag_gems.true_divide(inp1, -2.0)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_scalar
@pytest.mark.parametrize("rng", DIV_SCALAR_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.FP8_DTYPES)
def test_div_scalar_low_precision_value_ranges(shape, rng, dtype):
    # int8/uint8/fp8 numerators promote to fp32; the reference runs through
    # fp32 as in test_div_scalar_low_precision above.
    if dtype in utils.BYTE_DTYPES:
        info = torch.iinfo(dtype)
        lo = int(info.min) if rng[1] is None else int(rng[1] * 100)
        hi = int(info.max) if rng[2] is None else int(rng[2] * 100)
        lo, hi = max(lo, int(info.min)), min(hi, int(info.max))
        if lo >= hi:
            lo, hi = int(info.min), int(info.max)
        inp1 = (
            torch.randint(lo, hi + 1, shape, dtype=torch.int32, device="cpu")
            .to(dtype)
            .to(flag_gems.device)
        )
    else:
        if flag_gems.vendor_name == "enflame":
            pytest.skip(
                "FlagGems true_divide follows aten fp8 type promotion and returns "
                "float8, matching the shared kernel; this case asserts a float32 "
                "result computed in fp32 to avoid fp8 overflow"
            )
        info = torch.finfo(dtype)
        lo = -1.0 if rng[1] is None else rng[1]
        hi = info.max if rng[2] is None else rng[2]
        hi = min(hi, 4.0)
        if lo >= hi:
            lo, hi = -1.0, 1.0
        inp1 = (
            torch.empty(shape, dtype=torch.float32, device=flag_gems.device)
            .uniform_(lo, hi)
            .to(dtype)
        )

    ref_out = torch.div(utils.to_reference(inp1.float()), -2.0)
    res_out = flag_gems.true_divide(inp1, -2.0)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.div_mode
@pytest.mark.parametrize(
    "a_dtype,b_dtype", [(torch.float32, torch.int32), (torch.int32, torch.float32)]
)
def test_trunc_division_mixed_tensor_schema(a_dtype, b_dtype):
    a = torch.tensor([5, -5], dtype=a_dtype)
    b = torch.tensor([2, 2], dtype=b_dtype)
    result = flag_gems.div_mode(
        a.to(flag_gems.device), b.to(flag_gems.device), rounding_mode="trunc"
    )
    expected = torch.div(a, b, rounding_mode="trunc")
    utils.gems_assert_close(result, expected, expected.dtype, rtol=1.3e-6, atol=1e-5)


@pytest.mark.clamp
@pytest.mark.clamp_min
@pytest.mark.clamp_max
@pytest.mark.ge
@pytest.mark.fmod
@pytest.mark.div_mode
def test_fp64_python_scalar_survives_runtime_abi():
    if flag_gems.vendor_name == "mthreads":
        pytest.skip("MThreads does not implement FP64 storage arithmetic")
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU replaces float64 storage with float32; "
            "FP64 runtime ABI precision checks are unreachable"
        )
    ref = torch.tensor([1.0, 1.00000000000005, 1.0000000000002], dtype=torch.float64)
    bound = 1.0000000000001
    x = ref.to(flag_gems.device)
    for name in ["ne", "gt", "ge", "lt", "le"]:
        actual = getattr(flag_gems, name + "_scalar")(x, bound)
        expected = getattr(torch, name)(ref, bound)
        utils.gems_assert_equal(actual, expected)
    # These offsets are deliberately below FP32 resolution. Use the same
    # strict FP64 runtime-ABI tolerance as the division checks below.
    for actual, expected in [
        (flag_gems.clamp(x, 0.0, bound), torch.clamp(ref, 0.0, bound)),
        (flag_gems.clamp_min(x, bound), torch.clamp_min(ref, bound)),
        (flag_gems.clamp_max(x, bound), torch.clamp_max(ref, bound)),
        (flag_gems.fmod_scalar(x, bound), torch.fmod(ref, bound)),
    ]:
        utils.gems_assert_close(actual, expected, expected.dtype, rtol=1e-15, atol=0)
    for mode in [None, "trunc", "floor"]:
        for a, b, cpu_a, cpu_b in [(x, bound, ref, bound), (bound, x, bound, ref)]:
            actual = flag_gems.div_mode(a, b, rounding_mode=mode)
            expected = torch.div(cpu_a, cpu_b, rounding_mode=mode)
            utils.gems_assert_close(
                actual, expected, expected.dtype, rtol=1e-15, atol=0
            )


@pytest.mark.fmod
@pytest.mark.fmod_scalar
@pytest.mark.fmod_scalar_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend FP64 scalar remainder lowering"
)
@pytest.mark.parametrize("scalar", [1.0000000000001, -0.125, 0.0, float("inf")])
def test_ascend_fp64_fmod_scalar_exact(scalar):
    values = [-0.0, 1.0, 1.0000000000002, -2.0, -1e100, 1e-310]
    ref = (
        torch.tensor(
            [math.fmod(value, scalar) if scalar else float("nan") for value in values],
            dtype=torch.float64,
        )
        .reshape(2, 3)
        .t()
    )
    x = torch.tensor(values, dtype=torch.float64, device=flag_gems.device)
    x = x.reshape(2, 3).t()
    actual = flag_gems.fmod_scalar(x, scalar)
    inplace = flag_gems.fmod_scalar_(x, scalar)
    assert inplace is x
    for result in (actual, inplace):
        result = result.cpu()
        # Ascend-specific exact remainder and signed-zero contract.
        utils.gems_assert_equal(result, ref, equal_nan=True)
        zeros = ref == 0
        utils.gems_assert_equal(torch.signbit(result[zeros]), torch.signbit(ref[zeros]))


@pytest.mark.div_mode
@pytest.mark.div_mode_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend FP64 scalar division lowering"
)
@pytest.mark.parametrize("mode", [None, "trunc", "floor"])
@pytest.mark.parametrize("reverse", [False, True])
def test_ascend_fp64_div_mode_scalar_contract(mode, reverse):
    values = [-0.0, 0.0, -1e-310, 1.0000000000002, -1.0, float("inf")]
    bound = -1.0000000000001
    ref = torch.tensor(values, dtype=torch.float64).reshape(2, 3).t()
    x = torch.tensor(values, dtype=torch.float64, device=flag_gems.device)
    x = x.reshape(2, 3).t()
    a, b = (bound, x) if reverse else (x, bound)
    ar, br = (bound, ref) if reverse else (ref, bound)
    expected = torch.div(ar, br, rounding_mode=mode)
    before = (x.shape, x.stride(), x.data_ptr())
    actual = flag_gems.div_mode(a, b, rounding_mode=mode)
    results = [actual]
    if not reverse:
        inplace = flag_gems.div_mode_(x, bound, rounding_mode=mode)
        assert inplace is x and (x.shape, x.stride(), x.data_ptr()) == before
        results.append(inplace)
    for result in results:
        result = result.cpu()
        utils.gems_assert_close(
            result, expected, expected.dtype, rtol=1e-15, atol=0, equal_nan=True
        )
        zeros = expected == 0
        utils.gems_assert_equal(
            torch.signbit(result[zeros]), torch.signbit(expected[zeros])
        )


@pytest.mark.div_mode_
@pytest.mark.fmod_scalar_
def test_inplace_pointwise_rejects_floating_result_for_integer_destination():
    ref = torch.tensor([5, -5], dtype=torch.int32)
    x = ref.to(flag_gems.device)
    for mode in [None, "trunc", "floor"]:
        with pytest.raises(RuntimeError):
            ref.clone().div_(2.5, rounding_mode=mode)
        with pytest.raises(RuntimeError):
            flag_gems.div_mode_(x, 2.5, rounding_mode=mode)
    with pytest.raises(RuntimeError):
        flag_gems.fmod_scalar_(x, 2.5)


@pytest.mark.div_mode
@pytest.mark.fmod
def test_mixed_scalar_default_float64_keeps_allocation_dtype():
    if flag_gems.vendor_name == "mthreads":
        pytest.skip("MThreads does not implement FP64 storage arithmetic")
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU400 has no native FP64 arithmetic; fp64 Triton kernels "
            "fail MLIR legalization and the exact FP64 reference is unreachable"
        )
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        ref = torch.tensor([2**30 + 1, -(2**30 + 1)], dtype=torch.int64)
        x = ref.to(flag_gems.device)
        expected = torch.reciprocal(ref)
        utils.gems_assert_close(
            flag_gems.reciprocal(x), expected, expected.dtype, rtol=1e-15, atol=0
        )
        scalar = 3.0000000000001
        actual = flag_gems.div_mode(x, scalar, rounding_mode="trunc")
        expected = torch.div(ref, scalar, rounding_mode="trunc")
        utils.gems_assert_close(actual, expected, expected.dtype)
        # The truncated FP64 quotient is integral; preserve that resolution
        # independently of the relative tolerance at large magnitudes.
        utils.gems_assert_equal(
            actual.cpu().round().to(torch.int64),
            expected.round().to(torch.int64),
        )
        actual = flag_gems.fmod_scalar(x, scalar)
        expected = torch.fmod(ref, scalar)
        utils.gems_assert_close(actual, expected, expected.dtype, rtol=1e-15, atol=0)
    finally:
        torch.set_default_dtype(previous)
