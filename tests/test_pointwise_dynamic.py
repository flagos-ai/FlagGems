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
from pathlib import Path

import pytest
import torch
import triton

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

from .accuracy_utils import _SKIP_FP64

MAX_GRID_SIZES = (65535, 65535, 65535)
MAX_GRID_SIZE_X = MAX_GRID_SIZES[0]

USE_BLOCK_POINTER = [True, False]
triton_version_less_than3 = int(triton.__version__[0]) < 3

if flag_gems.vendor_name == "kunlunxin":
    pytestmark = pytest.mark.skip("Issue #2836: not working")


@pytest.mark.skipif(flag_gems.vendor_name != "nvidia", reason="NVIDIA codegen")
@pytest.mark.parametrize("runtime_strides", [False, True])
@pytest.mark.parametrize("explicit_offsets", [False, True])
@pytest.mark.parametrize("use_block_pointer", USE_BLOCK_POINTER)
def test_pointwise_stride_codegen(runtime_strides, explicit_offsets, use_block_pointer):
    """Check KernelABI-driven code generation independently of the Trident runtime."""
    from flag_gems.utils.code_utils import IndentedBuffer
    from flag_gems.utils.pointwise_dynamic import KernelABI, ModuleGenerator

    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=use_block_pointer,
        prefer_1d_tile=False,
    )
    abi = KernelABI(
        emit_libentry=not runtime_strides,
        runtime_strides=runtime_strides,
        explicit_offsets=explicit_offsets,
        prefer_block_pointer=use_block_pointer,
    )

    @triton.jit
    def scalar_add(x, y):
        return x + y

    schema = FunctionSchema(num_inputs=2, promotion_methods=[(0, 1, "DEFAULT")])
    code = IndentedBuffer()
    ModuleGenerator(
        schema, scalar_add, 2, "kernel", "wrapper", config, abi=abi
    ).codegen(code)
    source = code.getvalue()
    stride_type = "int" if runtime_strides else "tl.constexpr"
    for name in ("in0", "in1", "out0"):
        for dim in range(2):
            assert f"{name}_stride{dim}: {stride_type}" in source
    assert ("@libentry()" in source) == (not runtime_strides)
    assert ("in0_offset: int" in source) == explicit_offsets
    assert ("in0_ptr = in0_ptr + in0_offset" in source) == explicit_offsets
    assert "@trident.jit" not in source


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


@pytest.mark.skipif(flag_gems.vendor_name != "nvidia", reason="NVIDIA Trident runtime")
def test_trident_contiguous_fast_path_flattens_and_preserves_out():
    pytest.importorskip("trident", reason="Trident runtime is not installed")

    config = CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=False,
        prefer_1d_tile=False,
        enable_trident_jit=True,
        trident_dynamic=False,
    )

    @pointwise_dynamic(
        num_inputs=1,
        promotion_methods=[(0, "DEFAULT")],
        config=config,
        enable_trident=True,
        dynamic=False,
    )
    @triton.jit
    def negate(x):
        return -x

    x = torch.randn((2, 3, 4), device=flag_gems.device)
    allocated = negate(x)
    out = torch.empty_like(x)
    result = negate(x, out0=out)

    torch.testing.assert_close(allocated, -x)
    assert allocated.shape == x.shape
    torch.testing.assert_close(result, -x)
    assert result is out
    from flag_gems.utils.pointwise_dynamic import KernelABI

    info = negate.materialize_kernel(
        1,
        KernelABI(
            emit_libentry=False,
            runtime_strides=False,
            explicit_offsets=False,
            specialize_contiguous=True,
            prefer_block_pointer=False,
        ),
    ).kernel_info
    assert info.ndim == 1
    source = Path(info.file_path).read_text()
    assert "in0_stride0: tl.constexpr" in source
    assert "out0_stride0: tl.constexpr" in source
    assert "stride_order(" not in source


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

COMPLEX_DTYPES = [torch.complex64, pytest.param(torch.complex128, marks=_SKIP_FP64)]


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


@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3897: TX81 does not support complex32 dtype",
)
def test_complex_real_inputs_bypass(dtype):
    """When all inputs are real, complex-registered kernel should still work."""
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
    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
    a = torch.randn(shape, dtype=real_dtype, device=flag_gems.device)
    b = torch.randn(shape, dtype=real_dtype, device=flag_gems.device)
    alpha = 1.0
    out = add_func(a, b, alpha)
    torch.testing.assert_close(out, a + b * alpha)


@pytest.mark.skipif(flag_gems.vendor_name != "nvidia", reason="NVIDIA Trident runtime")
def test_trident_integrated_contiguous_fast_path_semantics():
    pytest.importorskip("trident", reason="Trident runtime is not installed")

    @pointwise_dynamic(
        num_inputs=1,
        promotion_methods=[(0, "DEFAULT")],
        enable_trident=True,
        dynamic=True,
    )
    @triton.jit
    def neg_unary(x):
        return -x

    @pointwise_dynamic(
        is_tensor=[True, False],
        promotion_methods=[(0, 1, "DEFAULT")],
        enable_trident=True,
        dynamic=True,
    )
    @triton.jit
    def add_scalar(x, alpha):
        return x + alpha

    for shape in [(44,), (134,), (2048,), (4, 8)]:
        x = torch.randn(shape, device=flag_gems.device, dtype=torch.float32)
        y = neg_unary(x)
        torch.testing.assert_close(y, -x)
        assert y.shape == x.shape and y.is_contiguous()

        out = torch.empty_like(x)
        y_out = neg_unary(x, out0=out)
        assert y_out is out
        torch.testing.assert_close(y_out, -x)

        x_ip = x.clone()
        y_ip = neg_unary(x_ip, out0=x_ip)
        assert y_ip is x_ip
        torch.testing.assert_close(y_ip, -x)

        out2 = torch.empty_like(x)
        y_out2 = neg_unary(x, out0=out2)
        assert y_out2 is out2
        torch.testing.assert_close(y_out2, -x)

    x0 = torch.empty((0,), device=flag_gems.device, dtype=torch.float32)
    assert neg_unary(x0).shape == (0,)

    x_nc = torch.randn((8, 16), device=flag_gems.device, dtype=torch.float32).t()
    torch.testing.assert_close(neg_unary(x_nc), -x_nc)

    xs = torch.randn((128,), device=flag_gems.device, dtype=torch.float32)
    torch.testing.assert_close(add_scalar(xs, 2), xs + 2)
    torch.testing.assert_close(add_scalar(xs, 2.5), xs + 2.5)
