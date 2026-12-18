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

import concurrent.futures
import multiprocessing
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import torch
import triton
import triton.language as tl

import flag_gems
from flag_gems.utils import get_device_properties

if flag_gems.vendor_name == "cambricon":
    from flag_gems.runtime.backend._cambricon.utils.pointwise_dynamic import (
        CodeGenConfig,
        ComplexMode,
        FunctionSchema,
        pointwise_dynamic,
    )
else:
    from flag_gems.utils.pointwise_dynamic import (
        CodeGenConfig,
        ComplexMode,
        FunctionSchema,
        pointwise_dynamic,
    )

from flag_gems.utils.tensor_wrapper import StridedBuffer

from .accuracy_utils import _SKIP_COMPLEX, _SKIP_FP64

MAX_GRID_SIZES = (65535, 65535, 65535)
MAX_GRID_SIZE_X = MAX_GRID_SIZES[0]

USE_BLOCK_POINTER = [True, False]
triton_version_less_than3 = int(triton.__version__[0]) < 3

if flag_gems.vendor_name == "kunlunxin":
    pytestmark = pytest.mark.skip("Issue #2836: not working")


def test_function_schema_with_non_tensor_input():
    schema = FunctionSchema(
        is_tensor=[True, False, True],
        dtypes=[None, float, None],
        promotion_methods=[(0, 1, 2, "DEFAULT")],
    )
    assert schema.num_input_tensors() == 2
    assert schema.num_output_tensors() == 1
    assert schema.num_inputs() == 3
    assert schema.num_non_tensor_args() == 1
    assert schema.input_index(0) == 0  # the first input is the first input tensor
    assert schema.input_index(1) == 0  # the second input is the first non tensor input
    assert schema.input_index(2) == 1  # the third input is the second input tensor


def test_function_schema_mismatch_input_num1():
    with pytest.raises(AssertionError):
        schema = FunctionSchema(
            is_tensor=[True, False, True],
            dtypes=[None],
            promotion_methods=[(0, 1, 2, "DEFAULT")],
        )
        _ = schema


def test_function_schema_mismatch_input_num2():
    with pytest.raises(AssertionError):
        schema = FunctionSchema(
            is_tensor=[True, False, True],
            num_inputs=2,
            promotion_methods=[(0, 1, 2, "DEFAULT")],
        )
        _ = schema


def test_function_schema_mismatch_input_num3():
    with pytest.raises(AssertionError):
        schema = FunctionSchema(
            num_inputs=2,
            dtypes=[None, None, None],
            promotion_methods=[(0, 1, 2, "DEFAULT")],
        )
        _ = schema


def test_function_schema_missing_output_dtype_promotion_rules():
    with pytest.raises(ValueError):
        schema = FunctionSchema(
            num_inputs=2,
            dtypes=[None, None, None],
        )
        _ = schema


def test_function_schema_mismatch_output_num():
    with pytest.raises(AssertionError):
        schema = FunctionSchema(
            num_inputs=1,
            num_outputs=2,
            promotion_methods=[(0, 1, 2, "DEFAULT")],
        )
        _ = schema


def test_function_schema_missing_input_info():
    with pytest.raises(ValueError):
        schema = FunctionSchema(
            num_outputs=2,
            promotion_methods=[(0, 1, 2, "DEFAULT")],
        )
        _ = schema


def test_function_schema_no_tensor_inputs1():
    # no tensor input is okay with FunctionSchema
    schema = FunctionSchema(
        is_tensor=[False, False, False],
        promotion_methods=[(0, 1, 2, "DEFAULT")],
    )
    _ = schema


def test_function_schema_no_tensor_inputs2():
    schema = FunctionSchema(
        num_inputs=3,
        is_tensor=[False, False, False],
        promotion_methods=[(0, 1, 2, "DEFAULT")],
    )
    _ = schema


def test_function_schema_no_outputs1():
    with pytest.raises(AssertionError):
        schema = FunctionSchema(
            is_tensor=[False, False, False],
            promotion_methods=[],
        )
        _ = schema


def test_function_schema_no_outputs2():
    with pytest.raises(AssertionError):
        schema = FunctionSchema(
            is_tensor=[False, False, False],
            num_outputs=0,
            promotion_methods=[],
        )
        _ = schema


def test_function_schema_illegal_dtypes():
    with pytest.raises(AssertionError):
        schema = FunctionSchema(dtypes=[0, False, "a"])
        _ = schema


def test_function_schema_multiple_outputs():
    schema = FunctionSchema(
        num_inputs=3,
        num_outputs=2,
        promotion_methods=[(0, 1, 2, "DEFAULT"), (0, 1, "ALWAYS_BOOL")],
    )
    _ = schema


@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
def test_dynamic_function_without_non_tensor_args(use_block_pointer):
    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=False,
    )

    @pointwise_dynamic(
        num_inputs=2, promotion_methods=[(0, 1, "DEFAULT")], config=config
    )
    @triton.jit
    def add(x, y):
        return x + y

    SIZE = 2
    for ndim in range(8):
        shape = [SIZE] * ndim
        x = torch.randn(shape, device=flag_gems.device)
        y = torch.randn_like(x)
        out = add(x, y)
        torch.testing.assert_close(out, x + y)


@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
def test_dynamic_function_with_non_tensor_args(use_block_pointer):
    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=False,
    )

    @pointwise_dynamic(
        num_inputs=3,
        is_tensor=[True, True, False],
        promotion_methods=[(0, 1, "DEFAULT")],
        config=config,
    )
    @triton.jit
    def axpy(x, y, alpha):
        return alpha * x + y

    SIZE = 2
    for ndim in range(8):
        shape = [SIZE] * ndim
        x = torch.randn(shape, device=flag_gems.device)
        y = torch.randn_like(x)
        alpha = 2.0
        out = axpy(x, y, alpha)
        torch.testing.assert_close(out, alpha * x + y)


@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
def test_dynamic_function_with_multiple_outputs(use_block_pointer):
    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=False,
    )

    @pointwise_dynamic(
        num_inputs=3,
        is_tensor=[True, True, False],
        num_outputs=2,
        promotion_methods=[(0, 1, "DEFAULT"), (0, 1, "DEFAULT")],
        config=config,
    )
    @triton.jit
    def multiple_out(x, y, alpha):
        return alpha * x + y, alpha * x - y

    SIZE = 2
    for ndim in range(8):
        shape = [SIZE] * ndim
        x = torch.randn(shape, device=flag_gems.device)
        y = torch.randn_like(x)
        alpha = 2.0
        out0, out1 = multiple_out(x, y, alpha)
        torch.testing.assert_close(out0, alpha * x + y)
        torch.testing.assert_close(out1, alpha * x - y)


@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
def test_dynamic_function_with_broadcasting(use_block_pointer):
    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=True,  # [misaligned address]
    )

    # NOTE: [misaligned address]
    # triton 2.2 may cause Misaligned address when using >=3d tiles in some
    # cases with some zero strides
    @pointwise_dynamic(
        num_inputs=3,
        is_tensor=[True, True, False],
        promotion_methods=[(0, 1, "DEFAULT")],
        config=config,
    )
    @triton.jit
    def axpy(x, y, alpha):
        return alpha * x + y

    SIZE = 10
    x = torch.randn([SIZE, 1, SIZE], device=flag_gems.device)
    y = torch.randn([1, SIZE, 1], device=flag_gems.device)
    alpha = 2.0
    out = axpy(x, y, alpha)
    torch.testing.assert_close(out, alpha * x + y)


@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
def test_dynamic_function_with_broadcasting2(use_block_pointer):
    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=True,  # [misaligned address]
    )

    # NOTE: See note [misaligned address]
    @pointwise_dynamic(
        num_inputs=3,
        is_tensor=[True, True, False],
        promotion_methods=[(0, 1, "DEFAULT")],
        config=config,
    )
    @triton.jit
    def axpy(x, y, alpha):
        return alpha * x + y

    SIZE = 10
    x = torch.randn([SIZE, 1, SIZE], device=flag_gems.device)
    y = torch.randn([], device=flag_gems.device)
    alpha = 2.0
    out = axpy(x, y, alpha)
    torch.testing.assert_close(out, alpha * x + y)


@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4108: not working"
)
def test_dynamic_function_with_predefined_out(use_block_pointer):
    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=False,
    )

    @pointwise_dynamic(
        num_inputs=3,
        is_tensor=[True, True, False],
        promotion_methods=[(0, 1, "DEFAULT")],
        config=config,
    )
    @triton.jit
    def axpy(x, y, alpha):
        return alpha * x + y

    SIZE = 10
    x = torch.randn([SIZE, SIZE, SIZE], device=flag_gems.device)
    y = torch.randn([], device=flag_gems.device)
    alpha = 2.0
    o = torch.empty([SIZE, SIZE, SIZE], device=flag_gems.device)
    out = axpy(x, y, alpha, out0=o)
    torch.testing.assert_close(out, alpha * x + y)


@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4108: not working"
)
def test_dynamic_function_with_some_predefined_out1(use_block_pointer):
    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=False,
    )

    @pointwise_dynamic(
        num_inputs=3,
        is_tensor=[True, True, False],
        promotion_methods=[(0, 1, "DEFAULT"), (0, 1, "DEFAULT")],
        config=config,
    )
    @triton.jit
    def axpyaxmy(x, y, alpha):
        return alpha * x + y, alpha * x - y

    SIZE = 10
    x = torch.randn([SIZE, SIZE, SIZE], device=flag_gems.device)
    y = torch.randn([], device=flag_gems.device)
    alpha = 2.0
    o = torch.empty([SIZE, SIZE, SIZE], device=flag_gems.device)
    out0, out1 = axpyaxmy(x, y, alpha, out0=o)
    assert out0 is o
    torch.testing.assert_close(out0, alpha * x + y)
    torch.testing.assert_close(out1, alpha * x - y)


@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4108: not working"
)
def test_dynamic_function_with_some_predefined_out2(use_block_pointer):
    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=False,
    )

    @pointwise_dynamic(
        num_inputs=3,
        is_tensor=[True, True, False],
        promotion_methods=[(0, 1, "DEFAULT"), (0, 1, "DEFAULT")],
        config=config,
    )
    @triton.jit
    def axpyaxmy(x, y, alpha):
        return alpha * x + y, alpha * x - y

    SIZE = 10
    x = torch.randn([SIZE, SIZE, SIZE], device=flag_gems.device)
    y = torch.randn([], device=flag_gems.device)
    alpha = 2.0
    o = torch.empty([SIZE, SIZE, SIZE], device=flag_gems.device)
    out0, out1 = axpyaxmy(x, y, alpha, out1=o)
    assert out1 is o
    torch.testing.assert_close(out0, alpha * x + y)
    torch.testing.assert_close(out1, alpha * x - y)


@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
def test_dynamic_function_with_bool_input_and_output(use_block_pointer):
    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=False,
    )

    @pointwise_dynamic(
        num_inputs=1,
        is_tensor=[True],
        promotion_methods=[(0, "DEFAULT")],
        config=config,
    )
    @triton.jit
    def invert(x):
        return ~x

    SIZE = 10
    x = torch.randn([SIZE, SIZE, SIZE], device=flag_gems.device) > 0
    notx = invert(x)

    torch.testing.assert_close(notx, ~x)


@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
def test_dynamic_function_manual_instantiation(use_block_pointer):
    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=False,
    )

    @pointwise_dynamic(
        num_inputs=1,
        is_tensor=[True],
        promotion_methods=[(0, "DEFAULT")],
        config=config,
    )
    @triton.jit
    def invert(x):
        return ~x

    SIZE = 10
    x = torch.randn([SIZE, SIZE, SIZE], device=flag_gems.device) > 0
    o = torch.empty_like(x)
    # manually instantiated overload does not handle output allocation
    # since it is kind of low level
    notx = invert.instantiate(3)(x, out0=o)
    torch.testing.assert_close(notx, ~x)


@pytest.mark.parametrize("use_1d_tile", [True, False])
@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
def test_dynamic_function_with_nd_buffer(use_1d_tile, use_block_pointer):
    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=use_1d_tile,
    )

    @pointwise_dynamic(
        num_inputs=3,
        is_tensor=[True, True, False],
        promotion_methods=[(0, 1, "DEFAULT"), (0, 1, "DEFAULT")],
        config=config,
    )
    @triton.jit
    def axpyaxmy(x, y, alpha):
        return alpha * x + y, alpha * x - y

    M, N, K = 40, 60, 80
    x = torch.randn([M, N, K], device=flag_gems.device)[::2, ::2, ::2]
    y = torch.randn([N // 2, K // 2, M // 2], device=flag_gems.device).permute(2, 0, 1)
    alpha = 2.0
    o = torch.empty([M // 2, N // 2, K // 2], device=flag_gems.device)
    out0, out1 = axpyaxmy(x, y, alpha, out0=o)
    assert out0 is o
    torch.testing.assert_close(out0, alpha * x + y)
    torch.testing.assert_close(out1, alpha * x - y)


@pytest.mark.parametrize("use_1d_tile", [True, False])
@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
def test_dynamic_function_with_nd_buffer_out_permute(use_1d_tile, use_block_pointer):
    if flag_gems.vendor_name != "cambricon":
        return

    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=use_1d_tile,
    )

    @pointwise_dynamic(
        num_inputs=3,
        is_tensor=[True, True, False],
        promotion_methods=[(0, 1, "DEFAULT"), (0, 1, "DEFAULT")],
        config=config,
    )
    @triton.jit
    def axpyaxmy(x, y, alpha):
        return alpha * x + y, alpha * x - y

    M, N, K = 40, 60, 80
    x = torch.randn([M, N, K], device="cuda")[::2, ::2, ::2]
    y = torch.randn([M // 2, N // 2, K // 2], device="cuda")
    alpha = 2.0
    o = torch.empty([M // 2, K // 2, N // 2], device="cuda").permute(0, 2, 1)
    o2 = torch.empty([K // 2, M // 2, N // 2], device="cuda").permute(1, 2, 0)
    print(o.stride(), o2.stride())
    out0, out1 = axpyaxmy(x, y, alpha, out0=o, out1=o2)
    assert out0 is o and out1 is o2
    torch.testing.assert_close(out0, alpha * x + y)
    torch.testing.assert_close(out1, alpha * x - y)


@pytest.mark.parametrize("use_1d_tile", [True, False])
@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
def test_dynamic_function_with_nd_buffer_broadcast(use_1d_tile, use_block_pointer):
    if flag_gems.vendor_name != "cambricon":
        return

    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=use_1d_tile,
    )

    @pointwise_dynamic(
        num_inputs=3,
        is_tensor=[True, True, False],
        promotion_methods=[(0, 1, "DEFAULT"), (0, 1, "DEFAULT")],
        config=config,
    )
    @triton.jit
    def axpyaxmy(x, y, alpha):
        return alpha * x + y, alpha * x - y

    M, N, K = 40, 60, 80
    x = torch.randn([M, N, 2], device="cuda")[::2, ::2, ::2]
    y = torch.randn([1, K // 2, M // 2], device="cuda").permute(2, 0, 1)
    alpha = 2.0
    o = torch.empty([M // 2, N // 2, K // 2], device="cuda")
    out0, out1 = axpyaxmy(x, y, alpha, out0=o)
    assert out0 is o
    torch.testing.assert_close(out0, alpha * x + y)
    torch.testing.assert_close(out1, alpha * x - y)


@pytest.mark.parametrize("use_1d_tile", [True, False])
@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
def test_dynamic_function_with_nd_buffer_expand(use_1d_tile, use_block_pointer):
    if flag_gems.vendor_name != "cambricon":
        return

    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=use_1d_tile,
    )

    @pointwise_dynamic(
        num_inputs=3,
        is_tensor=[True, True, False],
        promotion_methods=[(0, 1, "DEFAULT"), (0, 1, "DEFAULT")],
        config=config,
    )
    @triton.jit
    def axpyaxmy(x, y, alpha):
        return alpha * x + y, alpha * x - y

    M, N, K = 40, 60, 80
    x = (
        torch.randn([1, K // 2, N // 2], device="cuda")
        .permute(0, 2, 1)
        .expand([M // 2, N // 2, K // 2])
    )
    y = (
        torch.randn([1, K // 2, M // 2], device="cuda")
        .permute(2, 0, 1)
        .expand([M // 2, N // 2, K // 2])
    )
    alpha = 2.0
    o = torch.empty([M // 2, N // 2, K // 2], device="cuda")
    out0, out1 = axpyaxmy(x, y, alpha, out0=o)
    assert out0 is o
    torch.testing.assert_close(out0, alpha * x + y)
    torch.testing.assert_close(out1, alpha * x - y)


# Cambricon add end.


@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
def test_dynamic_function_with_different_stride_order(use_block_pointer):
    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=False,
    )

    @pointwise_dynamic(
        num_inputs=3,
        is_tensor=[True, True, False],
        promotion_methods=[(0, 1, "DEFAULT"), (0, 1, "DEFAULT")],
        config=config,
    )
    @triton.jit
    def axpyaxmy(x, y, alpha):
        return alpha * x + y, alpha * x - y

    M, N, K = 40, 60, 80
    x = torch.randn([M, N, K], device=flag_gems.device)
    y = torch.randn([N, K, M], device=flag_gems.device).permute(2, 0, 1)
    alpha = 2.0
    o = torch.empty([M, N, K], device=flag_gems.device)
    out0, out1 = axpyaxmy(x, y, alpha, out0=o)
    assert out0 is o
    torch.testing.assert_close(out0, alpha * x + y)
    torch.testing.assert_close(out1, alpha * x - y)


@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
def test_dynamic_function_manual_instantiation_mixing_strided_buffer_and_tensor(
    use_block_pointer,
):
    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=False,
    )

    @pointwise_dynamic(
        num_inputs=3,
        is_tensor=[True, True, False],
        promotion_methods=[(0, 1, "DEFAULT"), (0, 1, "DEFAULT")],
        config=config,
    )
    @triton.jit
    def axpyaxmy(x, y, alpha):
        return alpha * x + y, alpha * x - y

    SIZE = 10
    x = torch.randn([SIZE, SIZE, SIZE], device=flag_gems.device)
    y = torch.randn([SIZE, SIZE, SIZE], device=flag_gems.device)
    alpha = 2.0
    _out0 = torch.empty([SIZE, SIZE, SIZE], device=flag_gems.device)
    _out1 = StridedBuffer(torch.empty([SIZE, SIZE, SIZE], device=flag_gems.device))
    out0, out1 = axpyaxmy.instantiate(3)(x, y, alpha, out0=_out0, out1=_out1)

    assert isinstance(out0, torch.Tensor)
    assert isinstance(out1, StridedBuffer)


@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
def test_dynamic_function_manual_instantiation_does_not_support_broadcasting1(
    use_block_pointer,
):
    # manually instantiated overload does not support broadcasting of operands
    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=False,
    )

    @pointwise_dynamic(
        num_inputs=3,
        is_tensor=[True, True, False],
        promotion_methods=[(0, 1, "DEFAULT"), (0, 1, "DEFAULT")],
        config=config,
    )
    @triton.jit
    def axpyaxmy(x, y, alpha):
        return alpha * x + y, alpha * x - y

    SIZE = 10
    x = torch.randn([SIZE, SIZE, SIZE], device=flag_gems.device)
    y = torch.randn([1, SIZE], device=flag_gems.device)
    alpha = 2.0
    _out0 = torch.empty([SIZE, SIZE, SIZE], device=flag_gems.device)
    _out1 = StridedBuffer(torch.empty([SIZE, SIZE, SIZE], device=flag_gems.device))

    with pytest.raises(Exception):
        out0, out1 = axpyaxmy.instantiate(3)(x, y, alpha, out0=_out0, out1=_out1)


@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
def test_dynamic_function_manual_instantiation_does_not_support_broadcasting2(
    use_block_pointer,
):
    # manually instantiated overload does not support broadcasting of operands
    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=False,
    )

    @pointwise_dynamic(
        num_inputs=3,
        is_tensor=[True, True, False],
        promotion_methods=[(0, 1, "DEFAULT"), (0, 1, "DEFAULT")],
        config=config,
    )
    @triton.jit
    def axpyaxmy(x, y, alpha):
        return alpha * x + y, alpha * x - y

    SIZE = 10
    x = torch.randn([SIZE, SIZE, SIZE], device=flag_gems.device)
    y = torch.randn([SIZE, 1, SIZE], device=flag_gems.device)
    alpha = 2.0
    _out0 = torch.empty([SIZE, SIZE, SIZE], device=flag_gems.device)
    _out1 = StridedBuffer(torch.empty([SIZE, SIZE, SIZE], device=flag_gems.device))

    with pytest.raises(Exception):
        out0, out1 = axpyaxmy.instantiate(3)(x, y, alpha, out0=_out0, out1=_out1)


@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
def test_dynamic_function_manual_instantiation_does_not_allocate_output(
    use_block_pointer,
):
    # manually instantiated overload does not support broadcasting of operands
    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=False,
    )

    @pointwise_dynamic(
        num_inputs=3,
        is_tensor=[True, True, False],
        promotion_methods=[(0, 1, "DEFAULT"), (0, 1, "DEFAULT")],
        config=config,
    )
    @triton.jit
    def axpyaxmy(x, y, alpha):
        return alpha * x + y, alpha * x - y

    SIZE = 10
    x = torch.randn([SIZE, SIZE, SIZE], device=flag_gems.device)
    y = torch.randn([SIZE, 1, SIZE], device=flag_gems.device)
    alpha = 2.0

    with pytest.raises(Exception):
        out0, out1 = axpyaxmy.instantiate(3)(x, y, alpha)


@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
def test_dynamic_function_gsl(use_block_pointer):
    config = CodeGenConfig(
        max_tile_size=512,
        max_grid_size=(80, 1, 1),
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=False,
    )

    @pointwise_dynamic(
        num_inputs=2, promotion_methods=[(0, 1, "DEFAULT")], config=config
    )
    @triton.jit
    def add(x, y):
        return x + y

    SIZE = 2
    for ndim in range(8):
        shape = [SIZE] * ndim
        x = torch.randn(shape, device=flag_gems.device)
        y = torch.randn_like(x)
        out = add(x, y)
        torch.testing.assert_close(out, x + y)


@pytest.mark.skipif(
    get_device_properties(0).total_memory < (80 * 1024**3),
    reason="This test requires a lot of memory.",
)
@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
def test_dynamic_function_int64_index(use_block_pointer):
    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=(MAX_GRID_SIZE_X, 1, 1),
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=False,
    )

    @pointwise_dynamic(num_inputs=1, promotion_methods=[(0, "DEFAULT")], config=config)
    @triton.jit
    def f(x):
        return x * 2.0

    x = torch.randn((2, 1024, 1024, 1024), dtype=torch.float16, device=flag_gems.device)
    y1 = f(x)
    y2 = x * 2.0
    torch.testing.assert_close(y1, y2)


@pytest.mark.parametrize("use_1d_tile", [True, False])
@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
def test_dynamic_function_0d_task(use_1d_tile, use_block_pointer):
    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=use_1d_tile,
    )

    @pointwise_dynamic(
        num_inputs=2, promotion_methods=[(0, 1, "DEFAULT")], config=config
    )
    @triton.jit
    def add(x, y):
        return x + y

    shape = ()
    x = torch.randn(shape, device=flag_gems.device)
    y = torch.randn_like(x)
    out = add(x, y)
    torch.testing.assert_close(out, x + y)


@pytest.mark.parametrize("use_1d_tile", [True, False])
@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
@pytest.mark.skipif(
    flag_gems.vendor_name == "mthreads", reason="Isue #2837: AssertionError"
)
def test_dynamic_function_zero_sized_task_unary(use_1d_tile, use_block_pointer):
    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=(65536, 65536, 65536),
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=use_1d_tile,
    )

    @pointwise_dynamic(num_inputs=1, promotion_methods=[(0, "DEFAULT")], config=config)
    @triton.jit
    def f(x):
        return x * 2.0

    shape = (0, 10)
    x = torch.randn(shape, device=flag_gems.device)
    out = f(x)
    torch.testing.assert_close(out, x * 2.0)


@pytest.mark.parametrize("use_1d_tile", [True, False])
@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
@pytest.mark.skipif(
    flag_gems.vendor_name == "mthreads", reason="Issue #2837: AssertionError"
)
def test_dynamic_function_zero_sized_task_binary(use_1d_tile, use_block_pointer):
    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=(65536, 65536, 65536),
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=use_1d_tile,
    )

    @pointwise_dynamic(
        num_inputs=2, promotion_methods=[(0, 1, "DEFAULT")], config=config
    )
    @triton.jit
    def f(x, y):
        return x * 2.0 + y

    shape = (0, 10)
    x = torch.randn(shape, device=flag_gems.device)
    y = torch.randn_like(x)
    out = f(x, y)
    torch.testing.assert_close(out, x * 2.0 + y)


def f_for_concurrency_test(x, alpha, use_block_pointer):
    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=False,
    )

    @pointwise_dynamic(
        num_inputs=3,
        is_tensor=[True, True, False],
        promotion_methods=[(0, 1, "DEFAULT")],
        config=config,
    )
    @triton.jit
    def axpy(x, y, alpha):
        return alpha * x + y

    y = torch.zeros_like(x)
    out = axpy(x, y, alpha)
    return out


@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
def test_dynamic_function_with_multithread(use_block_pointer):
    shape = [128]
    alpha = 2.0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        inputs = [torch.randn(shape, device=flag_gems.device) for _ in range(32)]
        expected_outs = [item * alpha for item in inputs]
        outs = []
        for item in inputs:
            out_future = executor.submit(
                f_for_concurrency_test, item, alpha, use_block_pointer
            )
            outs.append(out_future)
        outs = [item.result() for item in outs]

    for out, expected_out in zip(outs, expected_outs):
        torch.testing.assert_close(out, expected_out)


@pytest.mark.skipif(
    flag_gems.vendor_name == "sunrise",
    reason="Issues #3837: spawn not support ptpu tensor",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #4110: not working",
)
@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="the process pool does not preserve the NPU device of transferred tensors",
)
def test_dynamic_function_with_multiprocess(use_block_pointer):
    shape = [128]
    alpha = 2.0
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=8, mp_context=ctx
    ) as executor:
        inputs = [torch.randn(shape, device=flag_gems.device) for _ in range(32)]
        expected_outs = [item * alpha for item in inputs]
        outs = []
        for item in inputs:
            out_future = executor.submit(
                f_for_concurrency_test, item, alpha, use_block_pointer
            )
            outs.append(out_future)
        outs = [item.result() for item in outs]

        for out, expected_out in zip(outs, expected_outs):
            torch.testing.assert_close(out, expected_out)


# Complex number tests

COMPLEX_DTYPES = [
    pytest.param(torch.complex64, marks=_SKIP_COMPLEX),
    pytest.param(torch.complex128, marks=[_SKIP_COMPLEX, _SKIP_FP64]),
]


@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3897: TX81 does not support complex32 dtype",
)
def test_complex_elementwise_tensor_tensor(dtype):
    if flag_gems.vendor_name == "cambricon" and dtype == torch.complex128:
        pytest.skip("Issue #5253: Not supported")

    @pointwise_dynamic(
        is_tensor=[True, True, False], promotion_methods=[(0, 1, "DEFAULT")]
    )
    @triton.jit
    def add_func(x, y, alpha):
        return x + y * alpha

    add_func.register_complex(mode=ComplexMode.ELEMENTWISE)

    SIZE = 2
    for ndim in range(1, 5):
        shape = [SIZE] * ndim
        a = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        b = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        alpha = 2.0
        out = add_func(a, b, alpha)
        torch.testing.assert_close(out, a + b * alpha)


@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3897: TX81 does not support complex32 dtype",
)
def test_complex_elementwise_tensor_scalar(dtype):
    if flag_gems.vendor_name == "cambricon" and dtype == torch.complex128:
        pytest.skip("Issue #5253: Not supported")

    @pointwise_dynamic(
        is_tensor=[True, True, False], promotion_methods=[(0, 1, "DEFAULT")]
    )
    @triton.jit
    def add_tt(x, y, alpha):
        return x + y * alpha

    @pointwise_dynamic(
        is_tensor=[True, False, False], promotion_methods=[(0, 1, "DEFAULT")]
    )
    @triton.jit
    def add_ts(x, y, alpha):
        return x + y * alpha

    add_tt.register_complex(mode=ComplexMode.ELEMENTWISE)
    add_ts.register_complex(
        mode=ComplexMode.ELEMENTWISE,
        tensorize_scalars=True,
        fallback_target=add_tt,
    )

    shape = [64]
    a = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    b = 1.5 + 2.0j
    alpha = 1.0
    out = add_ts(a, b, alpha)
    torch.testing.assert_close(out, a + b * alpha)


@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3897: TX81 does not support complex32 dtype",
)
def test_complex_elementwise_broadcast(dtype):
    if flag_gems.vendor_name == "cambricon" and dtype == torch.complex128:
        pytest.skip("Issue #5253: Not supported")

    @pointwise_dynamic(
        is_tensor=[True, True, False], promotion_methods=[(0, 1, "DEFAULT")]
    )
    @triton.jit
    def add_func(x, y, alpha):
        return x + y * alpha

    add_func.register_complex(mode=ComplexMode.ELEMENTWISE)

    a = torch.randn([4, 16], dtype=dtype, device=flag_gems.device)
    b = torch.randn([16], dtype=dtype, device=flag_gems.device)
    alpha = 1.0
    out = add_func(a, b, alpha)
    torch.testing.assert_close(out, a + b * alpha)


@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3897: TX81 does not support complex32 dtype",
)
def test_complex_elementwise_mixed_real_complex(dtype):
    if flag_gems.vendor_name == "cambricon" and dtype == torch.complex128:
        pytest.skip("Issue #5253: Not supported")

    @pointwise_dynamic(
        is_tensor=[True, True, False], promotion_methods=[(0, 1, "DEFAULT")]
    )
    @triton.jit
    def add_func(x, y, alpha):
        return x + y * alpha

    add_func.register_complex(mode=ComplexMode.ELEMENTWISE)

    shape = [128]
    a = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
    b = torch.randn(shape, dtype=real_dtype, device=flag_gems.device)
    alpha = 1.0
    out = add_func(a, b, alpha)
    torch.testing.assert_close(out, a + b * alpha)


@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3897: TX81 does not support complex32 dtype",
)
def test_complex_cross_tensor_tensor(dtype):
    if flag_gems.vendor_name == "cambricon" and dtype == torch.complex128:
        pytest.skip("Issue #5253: Not supported")

    @pointwise_dynamic(
        is_tensor=[True, True, True, True],
        num_outputs=2,
        promotion_methods=[(0, 1, 2, 3, "DEFAULT"), (0, 1, 2, 3, "DEFAULT")],
    )
    @triton.jit
    def mul_cross(ar, ai, br, bi):
        real = ar * br - ai * bi
        imag = ar * bi + ai * br
        return real, imag

    @pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
    @triton.jit
    def mul_func(x, y):
        return x * y

    mul_func.register_complex(mode=ComplexMode.CROSS, cross_kernel=mul_cross)

    SIZE = 2
    for ndim in range(1, 5):
        shape = [SIZE] * ndim
        a = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        b = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        out = mul_func(a, b)
        torch.testing.assert_close(out, a * b)


@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3897: TX81 does not support complex32 dtype",
)
def test_complex_cross_tensor_scalar(dtype):
    if flag_gems.vendor_name == "cambricon" and dtype == torch.complex128:
        pytest.skip("Issue #5253: Not supported")

    @pointwise_dynamic(
        is_tensor=[True, True, True, True],
        num_outputs=2,
        promotion_methods=[(0, 1, 2, 3, "DEFAULT"), (0, 1, 2, 3, "DEFAULT")],
    )
    @triton.jit
    def mul_cross(ar, ai, br, bi):
        real = ar * br - ai * bi
        imag = ar * bi + ai * br
        return real, imag

    @pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
    @triton.jit
    def mul_tt(x, y):
        return x * y

    @pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
    @triton.jit
    def mul_ts(x, y):
        return x * y

    mul_tt.register_complex(mode=ComplexMode.CROSS, cross_kernel=mul_cross)
    mul_ts.register_complex(
        mode=ComplexMode.CROSS,
        tensorize_scalars=True,
        fallback_target=mul_tt,
    )

    shape = [64]
    a = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    b = 2.0 + 3.0j
    out = mul_ts(a, b)
    torch.testing.assert_close(out, a * b)


@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3897: TX81 does not support complex32 dtype",
)
def test_complex_cross_broadcast(dtype):
    if flag_gems.vendor_name == "cambricon" and dtype == torch.complex128:
        pytest.skip("Issue #5253: Not supported")

    @pointwise_dynamic(
        is_tensor=[True, True, True, True],
        num_outputs=2,
        promotion_methods=[(0, 1, 2, 3, "DEFAULT"), (0, 1, 2, 3, "DEFAULT")],
    )
    @triton.jit
    def mul_cross(ar, ai, br, bi):
        real = ar * br - ai * bi
        imag = ar * bi + ai * br
        return real, imag

    @pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
    @triton.jit
    def mul_func(x, y):
        return x * y

    mul_func.register_complex(mode=ComplexMode.CROSS, cross_kernel=mul_cross)

    a = torch.randn([4, 16], dtype=dtype, device=flag_gems.device)
    b = torch.randn([16], dtype=dtype, device=flag_gems.device)
    out = mul_func(a, b)
    torch.testing.assert_close(out, a * b)


@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64)]
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3897: TX81 does not support complex32 dtype",
)
def test_complex_real_inputs_bypass(dtype):
    """When all inputs are real, complex-registered kernel should still work."""
    if flag_gems.vendor_name == "cambricon" and dtype == torch.float64:
        pytest.skip("Issue #5253: Not supported")

    @pointwise_dynamic(
        is_tensor=[True, True, False], promotion_methods=[(0, 1, "DEFAULT")]
    )
    @triton.jit
    def add_func(x, y, alpha):
        return x + y * alpha

    add_func.register_complex(mode=ComplexMode.ELEMENTWISE)

    shape = [128]
    a = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    b = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    alpha = 1.0
    out = add_func(a, b, alpha)
    torch.testing.assert_close(out, a + b * alpha)


def test_has_triton_block_ptr_detection(monkeypatch):
    from triton.language.core import builtin

    from flag_gems.utils.codegen_config_utils import (
        CODEGEN_COFIGS,
        get_codegen_config,
    )
    from flag_gems.utils.triton_version_utils import has_triton_block_ptr

    @builtin
    def removed_block_ptr(
        base, shape, strides, offsets, block_shape, order, _semantic=None
    ):
        raise NotImplementedError(
            "Block pointers have been removed in favor of the tensor descriptor API"
        )

    @builtin
    def working_block_ptr(
        base, shape, strides, offsets, block_shape, order, _semantic=None
    ):
        warnings.warn("tl.make_block_ptr is deprecated.")
        return _semantic.make_block_ptr(
            base, shape, strides, offsets, block_shape, order
        )

    vendor_cfg = CODEGEN_COFIGS.get(flag_gems.runtime.device.vendor)
    orig_vendor_prefer = (
        vendor_cfg.prefer_block_pointer if vendor_cfg is not None else None
    )

    # Pre-3.9 Triton build where make_block_ptr still exists as a raising stub
    monkeypatch.setattr(triton, "__version__", "3.8.0+git9debefe4")
    monkeypatch.setattr(tl, "make_block_ptr", removed_block_ptr)
    assert has_triton_block_ptr() is False
    cfg = CodeGenConfig(
        max_tile_size=512,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=True,
        prefer_1d_tile=False,
    )
    assert cfg.prefer_block_pointer is False
    assert get_codegen_config().prefer_block_pointer is False

    # Missing symbol entirely
    monkeypatch.delattr(tl, "make_block_ptr")
    assert has_triton_block_ptr() is False

    # Working Triton <= 3.8.0 implementation (must not leak deprecation warning)
    monkeypatch.setattr(triton, "__version__", "3.8.0")
    monkeypatch.setattr(tl, "make_block_ptr", working_block_ptr, raising=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert has_triton_block_ptr() is True
    assert not caught
    cfg_ok = CodeGenConfig(
        max_tile_size=512,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=True,
        prefer_1d_tile=False,
    )
    assert cfg_ok.prefer_block_pointer is True

    # Triton >= 3.9 version gate
    monkeypatch.setattr(triton, "__version__", "3.9.0")
    assert has_triton_block_ptr() is False

    # Global vendor config table was not mutated during monkeypatching
    if vendor_cfg is not None:
        assert vendor_cfg.prefer_block_pointer == orig_vendor_prefer


def test_pointwise_dynamic_falls_back_when_block_ptr_removed(monkeypatch):
    from triton.language.core import builtin

    from flag_gems.utils.triton_version_utils import has_triton_block_ptr

    @builtin
    def removed_block_ptr(
        base, shape, strides, offsets, block_shape, order, _semantic=None
    ):
        raise NotImplementedError(
            "Block pointers have been removed in favor of the tensor descriptor API"
        )

    prebuilt_cfg = CodeGenConfig(
        max_tile_size=512,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=True,
        prefer_1d_tile=False,
    )

    monkeypatch.setattr(triton, "__version__", "3.8.0+git9debefe4")
    monkeypatch.setattr(tl, "make_block_ptr", removed_block_ptr)

    explicit_cfg = CodeGenConfig(
        max_tile_size=512,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=True,
        prefer_1d_tile=False,
    )
    assert explicit_cfg.prefer_block_pointer is False

    @pointwise_dynamic(
        num_inputs=1, promotion_methods=[(0, "DEFAULT")], config=explicit_cfg
    )
    @triton.jit
    def add_one_explicit(x):
        return x + 1

    @pointwise_dynamic(
        num_inputs=1, promotion_methods=[(0, "DEFAULT")], config=prebuilt_cfg
    )
    @triton.jit
    def add_one_prebuilt(x):
        return x + 1

    @pointwise_dynamic(num_inputs=1, promotion_methods=[(0, "DEFAULT")])
    @triton.jit
    def add_one_default(x):
        return x + 1

    x = torch.randn((16, 32), device=flag_gems.device)[:, ::2]
    for fn in (add_one_explicit, add_one_prebuilt, add_one_default):
        assert fn.config.prefer_block_pointer is False
        out = fn(x)
        torch.testing.assert_close(out, x + 1)
        kernel_src = Path(fn.get_kernel_info(2).file_path).read_text()
        assert "tl.make_block_ptr" not in kernel_src

    monkeypatch.undo()
    if has_triton_block_ptr():
        normal_cfg = CodeGenConfig(
            max_tile_size=512,
            max_grid_size=MAX_GRID_SIZES,
            max_num_warps_per_cta=32,
            prefer_block_pointer=True,
            prefer_1d_tile=False,
        )
        assert normal_cfg.prefer_block_pointer is True

        @pointwise_dynamic(
            num_inputs=1, promotion_methods=[(0, "DEFAULT")], config=normal_cfg
        )
        @triton.jit
        def add_one_normal(x):
            return x + 1

        out_normal = add_one_normal(x)
        torch.testing.assert_close(out_normal, x + 1)


@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="sparse COO tensor not supported on this device",
)
def test_sparse_coo_tensor_without_block_ptr_api(tmp_path):
    program = """
import sys
import torch
import triton
import triton.language as tl
from triton.language.core import builtin

triton.__version__ = "3.8.0+git9debefe4"

@builtin
def removed_block_ptr(base, shape, strides, offsets, block_shape, order, _semantic=None):
    raise NotImplementedError(
        "Block pointers have been removed in favor of the tensor descriptor API"
    )

tl.make_block_ptr = removed_block_ptr

import flag_gems
from flag_gems.utils.codegen_config_utils import get_codegen_config

assert get_codegen_config().prefer_block_pointer is False

device = sys.argv[1]
indices = torch.randint(0, 13, (2, 74), device=device).to(torch.int32)[:, ::2]
values = torch.randn((37, 3), device=device)
ref = torch.sparse_coo_tensor(indices, values)
res = flag_gems.sparse_coo_tensor(indices, values)
torch.testing.assert_close(res._indices(), ref._indices())
torch.testing.assert_close(res._values(), ref._values())
"""
    env = os.environ.copy()
    source = str(Path(flag_gems.__file__).resolve().parent.parent)
    env["PYTHONPATH"] = source + os.pathsep + env.get("PYTHONPATH", "")
    env["FLAGGEMS_CACHE_DIR"] = str(tmp_path / "flaggems")
    env["TRITON_CACHE_DIR"] = str(tmp_path / "triton")
    result = subprocess.run(
        [sys.executable, "-c", program, flag_gems.device],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
