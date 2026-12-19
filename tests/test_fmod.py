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
    BYTE_DTYPES,
    FLOAT_DTYPES,
    POINTWISE_SHAPES,
    SCALARS,
    gems_assert_close,
    gems_assert_equal,
    randint_in_range,
    ref_fmod,
    to_reference,
)


def _scalar_fmod_reference(inp, scalar, *, inplace=False):
    ref = to_reference(inp)
    if (
        flag_gems.vendor_name == "mthreads"
        and ref.device.type == "cpu"
        and ref.dtype in (torch.float16, torch.bfloat16)
    ):
        import torch_musa

        if torch_musa.__version__.split("+", 1)[0] == "2.9.1":
            # MUSA 2.9.1 keeps Python scalars in FP32. CPU half and bfloat16
            # fmod round the divisor first, so reproduce MUSA opmath on CPU
            # and independently check it against the native device operator.
            expected = ref_fmod(ref.float(), scalar).to(ref.dtype)
            native = inp.clone().fmod_(scalar) if inplace else torch.fmod(inp, scalar)
            native = to_reference(native)
            assert native.dtype == expected.dtype
            gems_assert_equal(native.view(torch.int16), expected.view(torch.int16))
            return expected
    return ref_fmod(ref, scalar)


@pytest.mark.fmod
@pytest.mark.fmod_tensor
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fmod_tensor(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.where(inp2 == 0, torch.ones_like(inp2), inp2)
    ref_inp1 = to_reference(inp1, True)
    ref_inp2 = to_reference(inp2, True)
    ref_out = ref_fmod(ref_inp1, ref_inp2)
    res_out = flag_gems.fmod_tensor(inp1, inp2)
    gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.fmod
@pytest.mark.fmod_tensor
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", BYTE_DTYPES)
def test_fmod_tensor_byte(shape, dtype):
    # ATen fmod accepts integer dtypes; the result is the C-style truncated
    # remainder. Positive divisors keep CPU and CUDA references identical.
    inp1 = randint_in_range(shape, dtype, low=1, high=100).to(flag_gems.device)
    inp2 = randint_in_range(shape, dtype, low=1, high=7).to(flag_gems.device)
    ref_inp1 = to_reference(inp1)
    ref_inp2 = to_reference(inp2)

    ref_out = torch.fmod(ref_inp1, ref_inp2)
    res_out = flag_gems.fmod_tensor(inp1, inp2)

    assert res_out.dtype == ref_out.dtype
    gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.fmod
@pytest.mark.fmod_scalar
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", SCALARS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fmod_scalar(shape, scalar, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar if scalar != 0 else 1.0
    ref_out = _scalar_fmod_reference(inp1, inp2)
    res_out = flag_gems.fmod_scalar(inp1, inp2)
    atol = 1e-3 if abs(scalar) < 0.01 else 1e-4
    gems_assert_close(res_out, ref_out, dtype, atol=atol)


@pytest.mark.fmod_tensor_
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fmod_tensor_inplace(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.where(inp2 == 0, torch.ones_like(inp2), inp2)
    ref_inp1 = to_reference(inp1.clone(), True)
    ref_inp2 = to_reference(inp2, True)
    ref_out = ref_fmod(ref_inp1, ref_inp2)
    res_out = flag_gems.fmod_tensor_(inp1, inp2)
    gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.fmod_scalar_
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", SCALARS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fmod_scalar_inplace(shape, scalar, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar if scalar != 0 else 1.0
    ref_out = _scalar_fmod_reference(inp1.clone(), inp2, inplace=True)
    res_out = flag_gems.fmod_scalar_(inp1, inp2)
    atol = 1e-3 if abs(scalar) < 0.01 else 1e-4
    gems_assert_close(res_out, ref_out, dtype, atol=atol)


@pytest.mark.fmod_scalar
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", BYTE_DTYPES)
def test_fmod_scalar_byte(shape, dtype):
    # fmod with an integral scalar keeps the input dtype.
    inp1 = torch.randint(1, 100, shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = to_reference(inp1)

    ref_out = torch.fmod(ref_inp1, 3)
    res_out = flag_gems.fmod_scalar(inp1, 3)

    assert res_out.dtype == ref_out.dtype
    gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.fmod_scalar_
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", BYTE_DTYPES)
def test_fmod_scalar_inplace_byte(shape, dtype):
    inp1 = torch.randint(1, 100, shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = to_reference(inp1.clone())

    if flag_gems.vendor_name == "kunlunxin":
        # KLX XDNN has no int8/uint8 fmod kernel, so the native in-place
        # reference is unavailable on device (XDNN_UNIMPLEMENTED). Compute the
        # same-interface reference on CPU; the candidate still runs on device
        # and every assertion below is unchanged.
        ref_inp1 = ref_inp1.cpu()
        torch.fmod(ref_inp1, 3, out=ref_inp1)
    else:
        torch.fmod(ref_inp1, 3, out=ref_inp1)
    res_out = flag_gems.fmod_scalar_(inp1, 3)

    assert res_out.dtype == ref_inp1.dtype
    gems_assert_close(res_out, ref_inp1, dtype)


# ---------------------------------------------------------------------------
# Extended coverage: value-range grid x shape x dtype, scalar params, broadcast.
# ---------------------------------------------------------------------------

# Five value ranges per the coverage spec, over [-1, 1] plus the dtype edges.
FMOD_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),
    ("[min,0]", None, 0.0),
]


def _make_fmod_input(shape, dtype, lo, hi):
    """Build a float tensor in [lo, hi] on the active device."""
    if lo is None or hi is None:
        info = torch.finfo(dtype)
        lo = info.min if lo is None else lo
        hi = info.max if hi is None else hi
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(lo, hi)
    return inp


@pytest.mark.fmod_scalar
@pytest.mark.parametrize("rng", FMOD_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fmod_scalar_value_ranges(shape, rng, dtype):
    _, lo, hi = rng
    if (
        flag_gems.vendor_name == "enflame"
        and dtype in (torch.float32, torch.bfloat16)
        and rng[0] in ("[0,max]", "[min,0]")
    ):
        pytest.skip(
            "enflame GCU has no native FP64 arithmetic and no exact "
            "large-magnitude fmod primitive: both the fp32 quotient and "
            "libdevice fmod are inexact for |x/y| >= 2**23, so the exact "
            "CPU FP64 reference over the full dtype range is unreachable"
        )
    inp1 = _make_fmod_input(shape, dtype, lo, hi)
    ref_inp1 = to_reference(inp1, True)

    ref_out = ref_fmod(ref_inp1, 3.0)
    res_out = flag_gems.fmod_scalar(inp1, 3.0)
    gems_assert_close(res_out, ref_out, dtype)


# Scalar params sweep: bool, int boundaries, float boundaries incl. nan/inf.
FMOD_PARAMS = [
    True,
    False,
    0,
    1,
    -1,
    255,
    -255,
    2**31 - 1,
    -(2**31),
    2**63 - 1,
    -(2**63),
    0.0,
    -0.0,
    1.0,
    -1.0,
    float("inf"),
    float("-inf"),
    float("nan"),
]


@pytest.mark.fmod_scalar
@pytest.mark.parametrize("val", FMOD_PARAMS)
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fmod_scalar_params(shape, val, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = val if val != 0 else 1.0
    ref_inp1 = to_reference(inp1, True)

    ref_out = ref_fmod(ref_inp1, inp2)
    res_out = flag_gems.fmod_scalar(inp1, inp2)
    gems_assert_close(res_out, ref_out, dtype, atol=1e-3, equal_nan=True)


# Broadcast shapes: 1-D and multi-D broadcasts against the 4D base.
FMOD_BROADCAST_CASES = [
    ((16, 128, 64, 60), (60,)),
    ((16, 128, 64, 60), (1, 60)),
    ((16, 128, 64, 60), (1, 1, 64, 60)),
    ((16, 128, 64, 60), (16, 1, 1, 1)),
]


@pytest.mark.fmod_scalar
@pytest.mark.parametrize("shapes", FMOD_BROADCAST_CASES, ids=lambda c: str(c))
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fmod_scalar_broadcast(shapes, dtype):
    # Unary w.r.t. the tensor (scalar divisor): broadcast means a stride-0
    # expanded view of the small tensor.
    shape, other_shape = shapes
    inp1 = torch.randn(other_shape, dtype=dtype, device=flag_gems.device)
    expanded = inp1.expand(shape)
    ref_inp1 = to_reference(expanded, True)

    ref_out = ref_fmod(ref_inp1, 3.0)
    res_out = flag_gems.fmod_scalar(expanded, 3.0)
    gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.fmod
@pytest.mark.parametrize("dtype", [torch.int64, torch.float64])
def test_fmod_preserves_wide_values(dtype):
    if dtype == torch.float64 and flag_gems.vendor_name == "mthreads":
        pytest.skip("MThreads does not implement FP64 storage arithmetic")
    ref = torch.tensor([16777217, -16777217, 2**40 + 1], dtype=dtype)
    rhs = torch.full_like(ref, 3)
    actual = flag_gems.fmod_tensor(ref.to(flag_gems.device), rhs.to(flag_gems.device))
    expected = torch.fmod(ref, rhs)
    gems_assert_close(actual, expected, expected.dtype, rtol=0, atol=0)


@pytest.mark.fmod_scalar
@pytest.mark.fmod_scalar_
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("divisor", [-0.999, 0.1])
@pytest.mark.parametrize("shape", [(), (1, 1), (2,), (64, 128), (128, 64)])
def test_mthreads_fmod_scalar_precision(dtype, divisor, shape):
    if flag_gems.vendor_name != "mthreads":
        pytest.skip("MUSA scalar precision contract")
    if len(shape) == 2 and max(shape) > 1:
        values = torch.arange(-4096, 4096, dtype=torch.float32).div_(257)
        values = values.to(device=flag_gems.device, dtype=dtype).reshape(64, 128)
        if shape == (128, 64):
            values = values.t()
    else:
        values = torch.full(shape, 4.99609375, device=flag_gems.device, dtype=dtype)

    expected = torch.fmod(values, divisor)
    actual = flag_gems.fmod_scalar(values, divisor)
    assert actual.device == expected.device
    gems_assert_close(actual, to_reference(expected), expected.dtype, rtol=0, atol=0)

    expected = values.clone()
    actual = values.clone()
    expected.fmod_(divisor)
    ret = flag_gems.fmod_scalar_(actual, divisor)
    assert ret is actual
    assert actual.device == expected.device
    gems_assert_close(actual, to_reference(expected), expected.dtype, rtol=0, atol=0)
