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


@pytest.mark.div_tensor
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_true_divide(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = torch.true_divide(ref_inp1, ref_inp2)
    res_out = flag_gems.true_divide(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_tensor
@pytest.mark.parametrize("reverse", [False, True])
def test_true_divide_broadcast_singleton_axis(reverse):
    # Keep distinct values behind the view so a nonzero broadcast stride
    # gives a deterministic mismatch without reading past the allocation.
    values = torch.arange(1, 17, dtype=torch.float32, device=flag_gems.device).view(
        2, 8
    )
    column = values[:, :1]
    lhs, rhs = (column, values) if reverse else (values, column)
    ref = torch.true_divide(
        utils.to_reference(lhs, False), utils.to_reference(rhs, False)
    )
    result = flag_gems.true_divide(lhs, rhs)
    utils.gems_assert_close(result, ref, values.dtype)


@pytest.mark.div_tensor_
def test_true_divide_inplace_router_normalization():
    weights = torch.arange(1, 17, dtype=torch.float32, device=flag_gems.device).view(
        2, 8
    )
    ref = utils.to_reference(weights.clone(), False)
    ref = ref / ref.sum(dim=-1, keepdim=True)
    sums = weights.flatten().clone()
    denominator = sums[:2].view(2, 1)
    denominator.copy_(weights.sum(dim=-1, keepdim=True))
    result = flag_gems.true_divide_(weights, denominator)
    assert result is weights
    utils.gems_assert_close(result, ref, weights.dtype)


@pytest.mark.div_tensor_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_true_divide_(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1.clone(), False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_inp1.true_divide_(ref_inp2)
    flag_gems.true_divide_(inp1, inp2)

    utils.gems_assert_close(inp1, ref_inp1, dtype, equal_nan=True)


@pytest.mark.div_tensor_
@utils._SKIP_COMPLEX
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("complex_dtype", utils.COMPLEX_DTYPES)
@pytest.mark.parametrize("other_type", ["complex", "float_tensor", "complex_scalar"])
def test_true_divide_inplace_complex(shape, complex_dtype, other_type, strided):
    # An in-place division writes into the complex tensor itself and returns it, a view as well.
    def make(dtype):
        bigger = utils.randn((2, *shape), dtype=dtype, device=flag_gems.device)
        return bigger[0] if strided else bigger[0].clone()

    inp1 = make(complex_dtype)
    if other_type == "complex":
        inp2 = make(complex_dtype)
    elif other_type == "float_tensor":
        inp2 = make(
            torch.float16 if complex_dtype == torch.complex32 else torch.float32
        )
    else:
        inp2 = 1 + 2j
    ref_inp1 = utils.to_reference(inp1.clone(), True)
    ref_inp2 = (
        utils.to_reference(inp2, True) if isinstance(inp2, torch.Tensor) else inp2
    )

    ref_inp1.true_divide_(ref_inp2)
    res_out = flag_gems.true_divide_(inp1, inp2)

    assert res_out is inp1
    utils.gems_assert_close(inp1, ref_inp1, complex_dtype, equal_nan=True)


@pytest.mark.div_out
@utils._SKIP_COMPLEX
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("complex_dtype", utils.COMPLEX_DTYPES)
def test_true_divide_out_complex(shape, complex_dtype):
    # The out tensor of a complex division is the one written.
    inp1 = utils.randn(shape, dtype=complex_dtype, device=flag_gems.device)
    inp2 = utils.randn(shape, dtype=complex_dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.empty_like(ref_inp1)
    res_out = torch.full_like(inp1, 1)

    torch.true_divide(ref_inp1, ref_inp2, out=ref_out)
    flag_gems.true_divide_out(inp1, inp2, out=res_out)

    utils.gems_assert_close(res_out, ref_out, complex_dtype, equal_nan=True)


@pytest.mark.div_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_true_divide_out(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = torch.empty_like(ref_inp1)
    res_out = torch.empty_like(inp1)

    torch.true_divide(ref_inp1, ref_inp2, out=ref_out)
    flag_gems.true_divide_out(inp1, inp2, out=res_out)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_true_divide_tensor_scalar(shape, scalar, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar
    ref_inp1 = utils.to_reference(inp1, False)

    ref_out = torch.true_divide(ref_inp1, inp2)
    res_out = flag_gems.true_divide(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_true_divide_tensor_scalar_(shape, scalar, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar
    ref_inp1 = utils.to_reference(inp1.clone(), False)

    ref_inp1.true_divide_(inp2)
    flag_gems.true_divide_(inp1, inp2)

    utils.gems_assert_close(inp1, ref_inp1, dtype, equal_nan=True)


@pytest.mark.div_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_true_divide_scalar_tensor(shape, scalar, dtype):
    inp1 = scalar
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = torch.true_divide(inp1, ref_inp2)
    res_out = flag_gems.true_divide(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.true_divide
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_true_divide_tensor_dispatch(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = torch.ops.aten.true_divide.Tensor(ref_inp1, ref_inp2)
    res_out = flag_gems.true_divide(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.true_divide_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_true_divide_tensor_inplace_dispatch(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1.clone(), False)
    ref_inp2 = utils.to_reference(inp2, False)

    torch.ops.aten.true_divide_.Tensor(ref_inp1, ref_inp2)
    res_out = flag_gems.true_divide_(inp1, inp2)

    assert res_out is inp1
    utils.gems_assert_close(inp1, ref_inp1, dtype, equal_nan=True)
