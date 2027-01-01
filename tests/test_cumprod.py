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
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    BOOL_DTYPES = [torch.bool]
    INT_DTYPES = [torch.int32]
    CUMPROD_SHAPE_DIMS = [((2, 32), 1), ((2, 5, 3), 1)]
else:
    FLOAT_DTYPES = utils.ALL_FLOAT_DTYPES
    BOOL_DTYPES = [torch.bool]
    INT_DTYPES = list(dict.fromkeys([torch.int8, torch.uint8] + utils.ALL_INT_DTYPES))
    CUMPROD_SHAPE_DIMS = [
        ((0,), 0),
        ((0, 7), 0),
        ((3, 0, 5), 1),
        ((1,), 0),
        ((1, 2), -1),
        ((1, 1, 1), -1),
        ((1023,), 0),
        ((1024,), 0),
        ((1025,), 0),
        ((2049,), 0),
        ((33, 17), 0),
        ((4, 5, 6), -2),
        ((2, 1023, 3), 1),
        ((2, 1024, 3), 1),
        ((2, 1025, 3), 1),
        ((2, 7, 1031), -1),
        ((3, 1, 4097), -1),
        ((4096, 256), 1),
        ((200, 2560, 3), 1),
        ((2637,), 0),
        ((16, 1025, 255), 1),
    ]


DTYPES = FLOAT_DTYPES + INT_DTYPES
CUMPROD_DTYPES = DTYPES + BOOL_DTYPES
LOW_PRECISION_MULTITILE_DTYPES = [
    dtype for dtype in (torch.float16, torch.bfloat16) if dtype in FLOAT_DTYPES
]
CUMPROD_DTYPE_CASES = [
    (torch.int8, torch.int32),
    (torch.uint8, torch.int64),
    (torch.float16, torch.float32),
    (torch.bool, torch.int64),
]


def _make_input(shape, dtype):
    if dtype.is_floating_point:
        return torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(
            0.99, 1.01
        )
    if dtype is torch.bool:
        return torch.randint(0, 2, shape, dtype=torch.int8, device="cpu").to(
            flag_gems.device, dtype=dtype
        )
    if dtype is torch.uint8:
        return torch.randint(0, 4, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    return torch.randint(-3, 4, shape, dtype=dtype, device="cpu").to(flag_gems.device)


def _reference_input(inp):
    if inp.dtype is torch.bool:
        return utils.to_reference(inp.to(torch.uint8), False)
    return utils.to_reference(inp, inp.is_floating_point())


@pytest.mark.cumprod
@pytest.mark.parametrize("shape_dim", CUMPROD_SHAPE_DIMS)
@pytest.mark.parametrize("dtype", CUMPROD_DTYPES)
def test_cumprod(shape_dim, dtype):
    shape, dim = shape_dim
    inp = _make_input(shape, dtype)
    ref_inp = _reference_input(inp)

    ref_out = torch.cumprod(ref_inp, dim=dim)
    res_out = flag_gems.cumprod(inp, dim=dim)

    check_dtype = ref_out.dtype if dtype in INT_DTYPES + BOOL_DTYPES else dtype
    utils.gems_assert_close(res_out, ref_out, check_dtype, reduce_dim=shape[dim])


@pytest.mark.cumprod
@pytest.mark.parametrize("input_dtype, output_dtype", CUMPROD_DTYPE_CASES)
def test_cumprod_dtype(input_dtype, output_dtype):
    inp = _make_input((8, 17), input_dtype)
    ref_inp = _reference_input(inp)

    ref_out = torch.cumprod(ref_inp, dim=1, dtype=output_dtype)
    res_out = flag_gems.cumprod(inp, dim=1, dtype=output_dtype)

    utils.gems_assert_close(res_out, ref_out, output_dtype, reduce_dim=17)


@pytest.mark.cumprod
@pytest.mark.parametrize("dtype", LOW_PRECISION_MULTITILE_DTYPES)
def test_cumprod_low_precision_multitile(dtype):
    inp = _make_input((2, 4097, 3), dtype)
    ref_inp = _reference_input(inp)

    ref_out = torch.cumprod(ref_inp, dim=1)
    res_out = flag_gems.cumprod(inp, dim=1)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=inp.shape[1])


@pytest.mark.cumprod_
@pytest.mark.parametrize("shape_dim", CUMPROD_SHAPE_DIMS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_cumprod_inplace(shape_dim, dtype):
    shape, dim = shape_dim
    inp = _make_input(shape, dtype)
    ref_inp = _reference_input(inp)
    ref_out = torch.cumprod(ref_inp, dim=dim).to(dtype)

    res_out = flag_gems.cumprod_(inp, dim)

    assert res_out.data_ptr() == inp.data_ptr()
    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=shape[dim])


@pytest.mark.cumprod_
def test_cumprod_inplace_long_row_int16():
    inp = _make_input((2, 65536), torch.int16)
    ref_inp = _reference_input(inp)
    ref_out = torch.cumprod(ref_inp, dim=1).to(inp.dtype)

    res_out = flag_gems.cumprod_(inp, 1)

    assert res_out.data_ptr() == inp.data_ptr()
    utils.gems_assert_close(res_out, ref_out, inp.dtype, reduce_dim=inp.shape[1])


@pytest.mark.cumprod_
@pytest.mark.parametrize("dtype", LOW_PRECISION_MULTITILE_DTYPES)
def test_cumprod_inplace_low_precision_multitile(dtype):
    inp = _make_input((2, 4097, 3), dtype)
    ref_inp = _reference_input(inp)
    ref_out = torch.cumprod(ref_inp, dim=1).to(inp.dtype)

    res_out = flag_gems.cumprod_(inp, 1)

    assert res_out.data_ptr() == inp.data_ptr()
    utils.gems_assert_close(res_out, ref_out, inp.dtype, reduce_dim=inp.shape[1])


@pytest.mark.cumprod_
@pytest.mark.parametrize("dtype", DTYPES)
def test_cumprod_inplace_non_contiguous(dtype):
    base = _make_input((4, 9), dtype)
    inp = base.t()
    ref_inp = _reference_input(inp)
    ref_out = torch.cumprod(ref_inp, dim=1).to(inp.dtype)

    res_out = flag_gems.cumprod_(inp, 1)

    assert res_out.data_ptr() == inp.data_ptr()
    utils.gems_assert_close(res_out, ref_out, inp.dtype, reduce_dim=inp.shape[1])


@pytest.mark.cumprod_
@pytest.mark.parametrize("dtype", DTYPES)
def test_cumprod_inplace_non_contiguous_tile_boundary(dtype):
    base = _make_input((7, 1025, 3), dtype)
    inp = base.transpose(0, 1)
    ref_inp = _reference_input(inp)
    ref_out = torch.cumprod(ref_inp, dim=0).to(inp.dtype)

    res_out = flag_gems.cumprod_(inp, 0)

    assert res_out.data_ptr() == inp.data_ptr()
    utils.gems_assert_close(res_out, ref_out, inp.dtype, reduce_dim=inp.shape[0])


@pytest.mark.cumprod_
def test_cumprod_inplace_dtype_mismatch():
    inp = _make_input((4, 9), torch.int16)

    with pytest.raises(RuntimeError, match="Bad in-place call"):
        flag_gems.cumprod_(inp, 1, dtype=torch.int64)


@pytest.mark.cumprod_
def test_cumprod_inplace_bool_unsupported():
    inp = _make_input((4, 9), torch.bool)

    with pytest.raises((RuntimeError, NotImplementedError)):
        flag_gems.cumprod_(inp, 1)


CUMPROD_BACKWARD_SHAPE_DIMS = [
    ((1024,), 0),
    ((128, 64), 0),
    ((128, 64), 1),
    ((32, 128, 16), 1),
    ((4, 5, 6), -2),
    ((8, 3, 7, 5), 2),
]


def _backward_reference(grad, inp, dim, output):
    # Check zero gradients and cancellation against FP64 ATen even on devices
    # where the native cumulative product and suffix sum only support FP32.
    def upcast(t):
        if not utils.fp64_is_supported:
            return t.cpu().double()
        return utils.to_reference(t, True)

    return torch.ops.aten.cumprod_backward(
        upcast(grad), upcast(inp), dim, upcast(output)
    )


@pytest.mark.cumprod_backward
@pytest.mark.parametrize("shape_dim", CUMPROD_BACKWARD_SHAPE_DIMS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("with_zero", [False, True])
def test_cumprod_backward(shape_dim, dtype, with_zero):
    shape, dim = shape_dim
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(0.95, 1.05)
    if with_zero:
        # Inject a zero along the reduction dim to exercise the zero-handling path.
        idx = tuple(torch.randint(0, s, (1,)).item() for s in shape)
        inp[idx] = 0.0
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    output = torch.cumprod(inp, dim=dim)

    ref_out = _backward_reference(grad, inp, dim, output)

    res_out = flag_gems.cumprod_backward(grad, inp, dim, output)

    # The backward reverse-cumsum accumulates reduce_dim terms; for low-precision
    # dtypes a single element can differ by ~1 ULP due to reordering vs the aten
    # reference, so allow a slightly wider absolute tolerance.
    atol = 1e-3 if dtype in (torch.float16, torch.bfloat16) else 1e-4
    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=shape[dim], atol=atol)


@pytest.mark.cumprod_backward
@pytest.mark.parametrize("batch_shape", [(), (2, 3), (2, 3, 2)])
@pytest.mark.parametrize(
    "values, gradients",
    [
        pytest.param([1.0] + [0.5] * 27, [1.0] * 28, id="geometric_decay"),
        pytest.param([1e8, 2.0, 3.0], [1.0, 0.0, 1e-8], id="large_leading_term"),
        pytest.param(
            [1.0, 1.0, 1.0],
            [-16777216.0, -1.0, 16777216.0],
            id="signed_cancellation",
        ),
        pytest.param(
            [0.0, 1.0, 1.0],
            [-16777216.0, 16777216.0, -1.0],
            id="first_zero_cancellation",
        ),
    ],
)
def test_cumprod_backward_suffix_cancellation(batch_shape, values, gradients, caplog):
    # Exercise the ordinary and first-zero suffixes in all three backward kernels.
    inp = torch.tensor(values, dtype=torch.float32, device=flag_gems.device).repeat(
        *batch_shape, 1
    )
    grad = torch.tensor(gradients, dtype=torch.float32, device=flag_gems.device).repeat(
        *batch_shape, 1
    )
    output = torch.cumprod(inp, dim=-1)
    ref_out = _backward_reference(grad, inp, -1, output)

    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.cumprod_backward)
    ):
        res_out = flag_gems.cumprod_backward(grad, inp, -1, output)
    assert (
        f"{utils.gems_log_prefix(flag_gems.cumprod_backward)} CUMPROD_BACKWARD"
        in caplog.text
    )

    # An absolute tolerance would hide the incorrect sign of tiny tail gradients.
    torch.testing.assert_close(
        utils.to_cpu(res_out, ref_out), ref_out.to(torch.float32), rtol=1e-6, atol=0
    )
