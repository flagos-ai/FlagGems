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
from ._op_spec_utils import (
    SPEC_BROADCAST_SHAPE_PAIRS,
    SPEC_SCALAR_PARAMS,
    SPEC_SHAPES,
    SPEC_VALUE_RANGES,
    spec_bool_input,
    spec_float_input,
    spec_int_input,
)


@pytest.mark.multiply
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_multiply(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.multiply(ref_inp1, ref_inp2)
    res_out = flag_gems.multiply(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.multiply
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_multiply_low_precision_fp8(shape, dtype):
    # Native CUDA has no fp8 mul kernel; the FlagGems kernel computes in
    # float32 and casts back, matching the native CPU fp8 multiply
    # bit-for-bit.
    if shape == () or shape == (1,):
        # Native CPU fp8 multiply has no kernel for 0-dim or 1-element
        # tensors either; skip the shapes the native reference rejects.
        pytest.skip("native CPU fp8 mul has no kernel for this shape")
    inp1 = (torch.randn(shape, dtype=torch.float32, device="cpu") * 0.3).to(
        dtype=dtype, device=flag_gems.device
    )
    inp2 = (torch.randn(shape, dtype=torch.float32, device="cpu") * 0.3).to(
        dtype=dtype, device=flag_gems.device
    )

    ref_out = (inp1.cpu().float() * inp2.cpu().float()).to(inp1.dtype)
    res_out = flag_gems.multiply(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.multiply_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_multiply_scalar(shape, scalar, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar
    ref_inp1 = utils.to_reference(inp1, True)

    ref_out = torch.multiply(ref_inp1, inp2)
    res_out = flag_gems.multiply(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.multiply
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_multiply_low_precision(shape, dtype):
    # Native multiply accepts int8/uint8 with wrap-around results (uint8
    # 200*200 -> 64); the Triton kernel matches the native reference.
    inp1 = torch.randint(0, 100, shape, dtype=torch.int32, device="cpu").to(
        dtype=dtype, device=flag_gems.device
    )
    inp2 = torch.randint(0, 100, shape, dtype=torch.int32, device="cpu").to(
        dtype=dtype, device=flag_gems.device
    )
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = torch.multiply(ref_inp1, ref_inp2)
    res_out = flag_gems.multiply(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.multiply_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_multiply_scalar_low_precision(shape, dtype):
    # Native mul.Scalar on an int8/uint8 tensor with an int scalar wraps in
    # the input dtype; the Triton kernel matches the native reference.
    inp1 = torch.randint(0, 100, shape, dtype=torch.int32, device="cpu").to(
        dtype=dtype, device=flag_gems.device
    )
    ref_inp1 = utils.to_reference(inp1)

    ref_out = torch.multiply(ref_inp1, 2)
    res_out = flag_gems.multiply(inp1, 2)

    utils.gems_assert_equal(res_out, ref_out)


# ---------------------------------------------------------------------------
# Spec-grid expansion: five value ranges x 0-5 dim shapes x dtype sweeps,
# broadcast pairs, and scalar params (operator-test spec types 1-5).
# ---------------------------------------------------------------------------

SPEC_FLOAT_DTYPES = [torch.float16, torch.bfloat16, torch.float32]
SPEC_INT_DTYPES = [torch.int8, torch.uint8, torch.int32, torch.int64]
SPEC_BROADCAST_DTYPES = [
    torch.bfloat16,
    torch.float16,
    torch.int32,
    torch.int64,
    torch.int8,
    torch.uint8,
]


@pytest.mark.multiply
@pytest.mark.parametrize("value_range", SPEC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", SPEC_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_multiply_spec_float(shape, dtype, value_range):
    # Type-1 x Type-2 x Type-3 float grid, out-of-place.
    _, low, high = value_range
    inp1 = spec_float_input(dtype, shape, low, high)
    inp2 = spec_float_input(dtype, shape, low, high)
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.multiply(ref_inp1, ref_inp2)
    res_out = flag_gems.multiply(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.multiply
@pytest.mark.parametrize("value_range", SPEC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", SPEC_INT_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_multiply_spec_int(shape, dtype, value_range):
    # Integer multiply wraps two's-complement overflow identically on CPU and
    # device (probe-verified at dtype boundaries), so exact compare is safe.
    _, low, high = value_range
    inp1 = spec_int_input(dtype, shape, low, high)
    inp2 = spec_int_input(dtype, shape, low, high)
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = torch.multiply(ref_inp1, ref_inp2)
    res_out = flag_gems.multiply(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.multiply
@pytest.mark.parametrize("param", SPEC_SCALAR_PARAMS, ids=lambda p: p[0])
@pytest.mark.parametrize("dtype", SPEC_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_multiply_scalar_spec_float(shape, dtype, param):
    # Type-5 params through the scalar entry; nan/inf propagate, hence
    # equal_nan.
    _, scalar = param
    inp = spec_float_input(dtype, shape, -1.0, 1.0)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.multiply(ref_inp, scalar)
    res_out = flag_gems.multiply(inp, scalar)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.multiply
@pytest.mark.parametrize("param", SPEC_SCALAR_PARAMS, ids=lambda p: p[0])
@pytest.mark.parametrize("dtype", SPEC_INT_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_multiply_scalar_spec_int(shape, dtype, param):
    # Integer tensor x scalar: ATen wraps the scalar to the tensor dtype and
    # rejects float scalars (result type Float cannot cast); only bool/int
    # params apply.
    _, scalar = param
    if isinstance(scalar, float):
        return
    info = torch.iinfo(dtype)
    inp = spec_int_input(dtype, shape, int(info.min), int(info.max))
    ref_inp = utils.to_reference(inp)

    ref_out = torch.multiply(ref_inp, scalar)
    res_out = flag_gems.multiply(inp, scalar)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.multiply
@pytest.mark.parametrize("dtype", SPEC_BROADCAST_DTYPES)
@pytest.mark.parametrize("shape_pair", SPEC_BROADCAST_SHAPE_PAIRS)
def test_multiply_spec_broadcast(shape_pair, dtype):
    # Type-4 broadcast: B expands against full-size A, out-of-place result
    # takes the broadcast shape.
    shape_a, shape_b = shape_pair
    if dtype is torch.uint8:
        inp1 = torch.randint(0, 100, shape_a, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )
        inp2 = torch.randint(0, 100, shape_b, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )
    elif dtype is torch.int8:
        inp1 = torch.randint(-50, 50, shape_a, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )
        inp2 = torch.randint(-50, 50, shape_b, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )
    elif dtype in (torch.int32, torch.int64):
        inp1 = torch.randint(-1000, 1000, shape_a, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        inp2 = torch.randint(-1000, 1000, shape_b, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    else:
        inp1 = torch.randn(shape_a, dtype=dtype, device=flag_gems.device)
        inp2 = torch.randn(shape_b, dtype=dtype, device=flag_gems.device)

    ref_out = torch.multiply(
        utils.to_reference(inp1, True), utils.to_reference(inp2, True)
    )
    res_out = flag_gems.multiply(inp1, inp2)

    assert res_out.shape == ref_out.shape
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.multiply
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_multiply_bool(shape):
    # Bool multiply is a logical AND on both sides; the output stays bool.
    inp1 = spec_bool_input(shape)
    inp2 = spec_bool_input(shape)
    ref_out = torch.multiply(utils.to_reference(inp1), utils.to_reference(inp2))
    res_out = flag_gems.multiply(inp1, inp2)
    assert res_out.dtype == torch.bool
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.multiply
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
@pytest.mark.parametrize("shape", [s for s in SPEC_SHAPES if len(s) >= 2])
def test_multiply_noncontiguous(shape, dtype):
    # Transposed views through the broadcast/generic kernels.
    rows, cols = shape[0], shape[-1]
    if dtype.is_floating_point:
        base1 = spec_float_input(dtype, (rows, cols), -1.0, 1.0)
        base2 = spec_float_input(dtype, (rows, cols), -1.0, 1.0)
    else:
        base1 = spec_int_input(dtype, (rows, cols), -1000, 1000)
        base2 = spec_int_input(dtype, (rows, cols), -1000, 1000)
    inp1 = base1.t()
    inp2 = base2.t()
    ref_out = torch.multiply(
        utils.to_reference(inp1, True), utils.to_reference(inp2, True)
    )
    res_out = flag_gems.multiply(inp1, inp2)
    utils.gems_assert_close(res_out, ref_out, dtype)
