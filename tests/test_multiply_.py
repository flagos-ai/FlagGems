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
    spec_float_input,
    spec_int_input,
)

# Spec-grid dtype sweeps. multiply_ runs in-place through mul_: float inputs
# compute in their own dtype, byte ints wrap like ATen's native multiply.
SPEC_FLOAT_DTYPES = [torch.float16, torch.bfloat16, torch.float32]
SPEC_INT_DTYPES = [torch.int8, torch.uint8, torch.int32, torch.int64]

# Type-4 broadcast dtypes.
SPEC_BROADCAST_DTYPES = [
    torch.bfloat16,
    torch.float16,
    torch.int32,
    torch.int64,
    torch.int8,
    torch.uint8,
]


@pytest.mark.multiply_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.BYTE_DTYPES)
def test_multiply_(shape, dtype):
    if dtype in utils.BYTE_DTYPES:
        inp1 = torch.randint(0, 100, shape, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )
        inp2 = torch.randint(0, 100, shape, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )
    else:
        inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1.clone(), True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = ref_inp1.multiply_(ref_inp2)
    res_out = flag_gems.multiply_(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, res_out.dtype)


@pytest.mark.multiply_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_multiply__low_precision_fp8(shape, dtype):
    # In-place fp8 multiply: the kernel computes in float32 and stores back
    # into the fp8 self tensor, matching the native CPU reference bitwise.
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
    res_out = flag_gems.multiply_(inp1, inp2)

    assert res_out.dtype == ref_out.dtype == dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.multiply_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_multiply_tensor_scalar_(shape, scalar, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar
    ref_inp1 = utils.to_reference(inp1.clone(), True)

    ref_out = ref_inp1.multiply_(inp2)
    res_out = flag_gems.multiply_(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype)


# ---------------------------------------------------------------------------
# Spec-grid expansion: five value ranges x 0-5 dim shapes x dtype sweeps,
# broadcast pairs, and scalar params (operator-test spec types 1-5).
# ---------------------------------------------------------------------------


@pytest.mark.multiply_
@pytest.mark.parametrize("value_range", SPEC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", SPEC_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_multiply__spec_float(shape, dtype, value_range):
    _, low, high = value_range
    inp1 = spec_float_input(dtype, shape, low, high)
    inp2 = spec_float_input(dtype, shape, low, high)
    ref_inp1 = utils.to_reference(inp1.clone(), True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = ref_inp1.multiply_(ref_inp2)
    res_out = flag_gems.multiply_(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.multiply_
@pytest.mark.parametrize("value_range", SPEC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", SPEC_INT_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_multiply__spec_int(shape, dtype, value_range):
    # Integer in-place multiply compares in the native dtype: CPU and device
    # both wrap two's-complement overflow identically (probe-verified on
    # int32/int64 including dtype-boundary products).
    _, low, high = value_range
    inp1 = spec_int_input(dtype, shape, low, high)
    inp2 = spec_int_input(dtype, shape, low, high)
    ref_inp1 = utils.to_reference(inp1.clone())
    ref_inp2 = utils.to_reference(inp2)

    ref_out = ref_inp1.multiply_(ref_inp2)
    res_out = flag_gems.multiply_(inp1, inp2)

    utils.gems_assert_equal(res_out.cpu(), ref_out.cpu())


@pytest.mark.multiply_
@pytest.mark.parametrize("dtype", SPEC_BROADCAST_DTYPES)
@pytest.mark.parametrize("shape_pair", SPEC_BROADCAST_SHAPE_PAIRS)
def test_multiply__spec_broadcast(shape_pair, dtype):
    # Spec type-4 broadcast: B expands against the full-size A; the in-place
    # result must keep A's shape and A's storage.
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

    ref_inp1 = utils.to_reference(inp1.clone(), True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = ref_inp1.multiply_(ref_inp2)
    res_out = flag_gems.multiply_(inp1, inp2)

    assert res_out.shape == inp1.shape
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.multiply_
@pytest.mark.parametrize("param", SPEC_SCALAR_PARAMS, ids=lambda p: p[0])
@pytest.mark.parametrize("dtype", SPEC_FLOAT_DTYPES + SPEC_INT_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_multiply_tensor_scalar__spec(shape, dtype, param):
    # Spec type-5 params: bool/int/float scalars incl. nan/inf through the
    # tensor-scalar entry point. nan propagates on both sides, hence
    # equal_nan.
    _, scalar = param
    if dtype.is_floating_point:
        # The scalar participates at full precision through the fp32 opmath
        # path, matching ATen's round-at-store semantics (2.97e-5 * int32max
        # -> 63744, not inf).
        inp1 = spec_float_input(dtype, shape, -1.0, 1.0)
        ref_inp1 = utils.to_reference(inp1.clone(), True)
    else:
        # Integer references must stay in the native dtype: upcasting to
        # float32 rounds the extreme scalars and destroys the wrap semantics.
        # ATen's in-place contract also rejects float scalars on integer
        # tensors (result type Float can't cast to Char), so only the bool
        # and int params apply there.
        if isinstance(scalar, float):
            return
        inp1 = spec_int_input(dtype, shape, -128, 128)
        ref_inp1 = utils.to_reference(inp1.clone())

    ref_out = ref_inp1.multiply_(scalar)
    res_out = flag_gems.multiply_(inp1, scalar)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.multiply_
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin complex multiply"
)
@pytest.mark.parametrize("conj_rhs", [False, True])
def test_klx_multiply_conjugate_destination(conj_rhs):
    a = torch.tensor([1 + 2j, -2 + 3j], dtype=torch.complex64)
    b = torch.tensor([-2 - 3j, 4 + 1j], dtype=torch.complex64)
    base = a.to(flag_gems.device)
    dst = base.conj()
    rhs = b.to(flag_gems.device)
    want = a.conj() * (b.conj() if conj_rhs else b)
    result = flag_gems.multiply_(dst, rhs.conj() if conj_rhs else rhs)
    assert result is dst
    torch.testing.assert_close(base.cpu(), want.conj().resolve_conj())
