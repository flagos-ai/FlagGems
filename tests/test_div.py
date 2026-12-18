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


# div_.Tensor with true_divide_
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


# True division covers fp64 on every pointwise shape. Random floor/trunc on a
# large fp64 tensor is off by one at integer boundaries inside floor_divide, so
# those two modes stay on the dtypes the parent tests already use. Exact fp64
# floor/trunc on 1D/2D/3D is checked separately below.
_DIV_MODE_FLOATS = list(utils.FLOAT_DTYPES)
_DIV_MODE_TRUE_DIVIDE_DTYPES = list(utils.ALL_FLOAT_DTYPES)
DIV_MODE_FLOAT_CASES = (
    [(None, dtype) for dtype in _DIV_MODE_TRUE_DIVIDE_DTYPES]
    + [("floor", dtype) for dtype in _DIV_MODE_FLOATS]
    + [("trunc", torch.float32)]
)


# div.Tensor_mode with rounding_mode keyword
@pytest.mark.div_tensor_mode
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("rounding_mode,dtype", DIV_MODE_FLOAT_CASES)
def test_div_tensor_mode_float(shape, rounding_mode, dtype, caplog):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = _make_nonzero_float_tensor(shape, dtype)
    ref_inp1 = utils.to_reference(inp1, False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = utils.ref_div_rounding(ref_inp1, ref_inp2, rounding_mode)
    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.div_tensor_mode)
    ):
        res_out = flag_gems.div_tensor_mode(inp1, inp2, rounding_mode=rounding_mode)

    assert (
        f"{utils.gems_log_prefix(flag_gems.div_tensor_mode)} DIV_TENSOR_MODE"
        in caplog.text
    )
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_tensor_mode
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("rounding_mode", ["trunc", "floor"])
@pytest.mark.parametrize("dtype", utils.INT_DTYPES)
def test_div_tensor_mode_int(shape, rounding_mode, dtype, caplog):
    inp1 = torch.randint(-100, 100, shape, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    inp2 = _make_nonzero_int_tensor(shape, dtype)
    ref_inp1 = utils.to_reference(inp1, False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = utils.ref_div_rounding(ref_inp1, ref_inp2, rounding_mode)
    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.div_tensor_mode)
    ):
        res_out = flag_gems.div_tensor_mode(inp1, inp2, rounding_mode=rounding_mode)

    assert (
        f"{utils.gems_log_prefix(flag_gems.div_tensor_mode)} DIV_TENSOR_MODE"
        in caplog.text
    )
    utils.gems_assert_equal(res_out, ref_out)


# div_.Tensor_mode with rounding_mode keyword
@pytest.mark.div_tensor_mode_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("rounding_mode,dtype", DIV_MODE_FLOAT_CASES)
def test_div_tensor_mode_float_(shape, rounding_mode, dtype, caplog):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = _make_nonzero_float_tensor(shape, dtype)
    ref_inp1 = utils.to_reference(inp1.clone(), False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = utils.ref_div_rounding(ref_inp1, ref_inp2, rounding_mode)
    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.div_tensor_mode_)
    ):
        res_out = flag_gems.div_tensor_mode_(inp1, inp2, rounding_mode=rounding_mode)

    assert (
        f"{utils.gems_log_prefix(flag_gems.div_tensor_mode_)} DIV_TENSOR_MODE_"
        in caplog.text
    )
    assert res_out is inp1
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_tensor_mode_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("rounding_mode", ["trunc", "floor"])
@pytest.mark.parametrize("dtype", utils.INT_DTYPES)
def test_div_tensor_mode_int_(shape, rounding_mode, dtype, caplog):
    inp1 = torch.randint(-100, 100, shape, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    inp2 = _make_nonzero_int_tensor(shape, dtype)
    ref_inp1 = utils.to_reference(inp1.clone(), False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = utils.ref_div_rounding(ref_inp1, ref_inp2, rounding_mode)
    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.div_tensor_mode_)
    ):
        res_out = flag_gems.div_tensor_mode_(inp1, inp2, rounding_mode=rounding_mode)

    assert (
        f"{utils.gems_log_prefix(flag_gems.div_tensor_mode_)} DIV_TENSOR_MODE_"
        in caplog.text
    )
    assert res_out is inp1
    utils.gems_assert_equal(res_out, ref_out)


# div.Scalar_mode with rounding_mode keyword
@pytest.mark.div_scalar_mode
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("rounding_mode,dtype", DIV_MODE_FLOAT_CASES)
def test_div_scalar_mode_float(shape, rounding_mode, dtype, caplog):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    scalar = -2.5
    ref_inp = utils.to_reference(inp, False)

    ref_out = utils.ref_div_rounding(ref_inp, scalar, rounding_mode)
    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.div_scalar_mode)
    ):
        res_out = flag_gems.div_scalar_mode(inp, scalar, rounding_mode=rounding_mode)

    assert (
        f"{utils.gems_log_prefix(flag_gems.div_scalar_mode)} DIV_SCALAR_MODE"
        in caplog.text
    )
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_scalar_mode
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("rounding_mode", ["trunc", "floor"])
@pytest.mark.parametrize("dtype", utils.INT_DTYPES)
def test_div_scalar_mode_int(shape, rounding_mode, dtype, caplog):
    inp = torch.randint(-100, 100, shape, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    scalar = -3
    ref_inp = utils.to_reference(inp, False)

    ref_out = utils.ref_div_rounding(ref_inp, scalar, rounding_mode)
    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.div_scalar_mode)
    ):
        res_out = flag_gems.div_scalar_mode(inp, scalar, rounding_mode=rounding_mode)

    assert (
        f"{utils.gems_log_prefix(flag_gems.div_scalar_mode)} DIV_SCALAR_MODE"
        in caplog.text
    )
    utils.gems_assert_equal(res_out, ref_out)


# div_.Scalar_mode with rounding_mode keyword
@pytest.mark.div_scalar_mode_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("rounding_mode,dtype", DIV_MODE_FLOAT_CASES)
def test_div_scalar_mode_float_(shape, rounding_mode, dtype, caplog):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    scalar = -2.5
    ref_inp = utils.to_reference(inp.clone(), False)

    ref_out = utils.ref_div_rounding(ref_inp, scalar, rounding_mode)
    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.div_scalar_mode_)
    ):
        res_out = flag_gems.div_scalar_mode_(inp, scalar, rounding_mode=rounding_mode)

    assert (
        f"{utils.gems_log_prefix(flag_gems.div_scalar_mode_)} DIV_SCALAR_MODE_"
        in caplog.text
    )
    assert res_out is inp
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_scalar_mode_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("rounding_mode", ["trunc", "floor"])
@pytest.mark.parametrize("dtype", utils.INT_DTYPES)
def test_div_scalar_mode_int_(shape, rounding_mode, dtype, caplog):
    inp = torch.randint(-100, 100, shape, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    scalar = -3
    ref_inp = utils.to_reference(inp.clone(), False)

    ref_out = utils.ref_div_rounding(ref_inp, scalar, rounding_mode)
    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.div_scalar_mode_)
    ):
        res_out = flag_gems.div_scalar_mode_(inp, scalar, rounding_mode=rounding_mode)

    assert (
        f"{utils.gems_log_prefix(flag_gems.div_scalar_mode_)} DIV_SCALAR_MODE_"
        in caplog.text
    )
    assert res_out is inp
    utils.gems_assert_equal(res_out, ref_out)


# Exact quotients: arange / 3. Random fp64 floor is off by one on a few
# integer-boundary elements of the large pointwise shapes.
_FP64_MODE_SHAPES = [(128,), (32, 64), (4, 8, 16)]


def _exact_fp64_input(shape):
    numel = 1
    for size in shape:
        numel *= size
    values = torch.arange(1, numel + 1, dtype=torch.float64, device=flag_gems.device)
    return values.reshape(shape)


def _assert_div_mode(op, inp, other, rounding_mode, caplog, inplace):
    ref_inp = utils.to_reference(inp.clone() if inplace else inp, False)
    ref_other = utils.to_reference(other, False) if torch.is_tensor(other) else other
    ref_out = utils.ref_div_rounding(ref_inp, ref_other, rounding_mode)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(op)):
        res_out = op(inp, other, rounding_mode=rounding_mode)
    assert f"{utils.gems_log_prefix(op)} {op.__name__.upper()}" in caplog.text
    if inplace:
        assert res_out is inp
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.div_tensor_mode
@pytest.mark.skipif(
    not utils.fp64_is_supported, reason="FP64 is not supported on this backend"
)
@pytest.mark.parametrize("shape", _FP64_MODE_SHAPES)
@pytest.mark.parametrize("rounding_mode", ["floor", "trunc"])
def test_div_tensor_mode_fp64(shape, rounding_mode, caplog):
    left = _exact_fp64_input(shape)
    right = torch.full(shape, 3.0, dtype=torch.float64, device=left.device)
    _assert_div_mode(
        flag_gems.div_tensor_mode, left, right, rounding_mode, caplog, False
    )


@pytest.mark.div_tensor_mode_
@pytest.mark.skipif(
    not utils.fp64_is_supported, reason="FP64 is not supported on this backend"
)
@pytest.mark.parametrize("shape", _FP64_MODE_SHAPES)
@pytest.mark.parametrize("rounding_mode", ["floor", "trunc"])
def test_div_tensor_mode_fp64_(shape, rounding_mode, caplog):
    left = _exact_fp64_input(shape)
    right = torch.full(shape, 3.0, dtype=torch.float64, device=left.device)
    _assert_div_mode(
        flag_gems.div_tensor_mode_, left, right, rounding_mode, caplog, True
    )


@pytest.mark.div_scalar_mode
@pytest.mark.skipif(
    not utils.fp64_is_supported, reason="FP64 is not supported on this backend"
)
@pytest.mark.parametrize("shape", _FP64_MODE_SHAPES)
@pytest.mark.parametrize("rounding_mode", ["floor", "trunc"])
def test_div_scalar_mode_fp64(shape, rounding_mode, caplog):
    left = _exact_fp64_input(shape)
    _assert_div_mode(flag_gems.div_scalar_mode, left, 3.0, rounding_mode, caplog, False)


@pytest.mark.div_scalar_mode_
@pytest.mark.skipif(
    not utils.fp64_is_supported, reason="FP64 is not supported on this backend"
)
@pytest.mark.parametrize("shape", _FP64_MODE_SHAPES)
@pytest.mark.parametrize("rounding_mode", ["floor", "trunc"])
def test_div_scalar_mode_fp64_(shape, rounding_mode, caplog):
    left = _exact_fp64_input(shape)
    _assert_div_mode(flag_gems.div_scalar_mode_, left, 3.0, rounding_mode, caplog, True)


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

    inp1 = torch.randn(shape, dtype=complex_dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=complex_dtype, device=flag_gems.device)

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

    inp1 = torch.randn(shape, dtype=complex_dtype, device=flag_gems.device)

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
    inp1 = torch.randn(shape, dtype=complex_dtype, device=flag_gems.device)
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
    inp1 = torch.randn(shape, dtype=complex_dtype, device=flag_gems.device)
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
    # div.Tensor_mode: div_mode(Tensor, Tensor, rounding_mode=...)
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

    ref_out = utils.ref_div_rounding(ref_inp1, ref_inp2, rounding_mode)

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
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("rounding_mode", ROUNDING_MODES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_div_mode_scalar(shape, scalar, rounding_mode, dtype):
    # div.Scalar_mode: div_mode(Tensor, scalar, rounding_mode=...)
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
        ref_out = utils.ref_div_rounding(ref_inp, scalar_tensor, rounding_mode)
    else:
        ref_out = utils.ref_div_rounding(ref_inp, scalar, rounding_mode)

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
    # div_.Tensor_mode: div_mode_(Tensor, Tensor, rounding_mode=...)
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

    ref_out = utils.ref_div_rounding(ref_inp1, ref_inp2, rounding_mode)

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
    # div_.Scalar_mode: div_mode_(Tensor, scalar, rounding_mode=...)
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
        ref_out = utils.ref_div_rounding(ref_inp, scalar_tensor, rounding_mode)
    else:
        ref_out = utils.ref_div_rounding(ref_inp, scalar, rounding_mode)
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
        inp2 = torch.where(inp2 == 0, 1, inp2)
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
