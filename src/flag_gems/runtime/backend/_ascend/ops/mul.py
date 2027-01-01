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

import logging
import math
from functools import lru_cache
from numbers import Number
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.compiler import errors as compiler_errors

from flag_gems import runtime
from flag_gems.runtime import device as runtime_device
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend.utils.launch_cache import launch
from flag_gems.utils import libentry, libtuner
from flag_gems.utils.libentry import LibTuner
from flag_gems.utils.shape_utils import volume

logger = logging.getLogger(__name__)

_DEVICE_NAME = runtime_device.name
_MUL_EXPAND_PATH = str(
    Path(__file__).resolve().parent.parent / "mul_ascend_expand.yaml"
)
_MUL_MAX_GRID = 65535
_TRITON_COMPILE_ERRORS = tuple(
    err
    for err in (
        getattr(compiler_errors, "TritonError", None),
        getattr(compiler_errors, "CompilationError", None),
        getattr(compiler_errors, "MLIRCompilationError", None),
    )
    if isinstance(err, type)
) or (RuntimeError,)

# Dtypes the pointwise_dynamic mul kernel cannot express: fp8 has no register
# arithmetic in Triton, and complex goes through its own path.
_UNSUPPORTED_POINTWISE_DTYPES = tuple(
    d
    for d in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e5m2", None),
        torch.complex32,
        torch.complex64,
        torch.complex128,
    )
    if d is not None
)

_FALLBACK_KEYSET = torch._C.DispatchKeySet(
    torch._C.DispatchKey.CompositeExplicitAutograd
)


@lru_cache(maxsize=None)
def _mul_vector_cores(device_index):
    properties = triton.runtime.driver.active.utils.get_device_properties(device_index)
    return properties["num_vectorcore"]


@libentry()
@triton.jit
def mul_persistent_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    scalar,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    SCALAR: tl.constexpr,
    FULL_BLOCKS: tl.constexpr,
    VECTOR_CORES: tl.constexpr = 0,
):
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    tiles = tl.cdiv(n_elements, BLOCK_SIZE)
    base = tiles // programs
    remainder = tiles % programs
    start = pid * base + tl.minimum(pid, remainder)
    stop = start + base + (pid < remainder).to(tl.int32)
    for block in range(start, stop):
        offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = True if FULL_BLOCKS else offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0)
        if SCALAR:
            y = scalar
        else:
            y = tl.load(y_ptr + offsets, mask=mask, other=0)
        tl.store(output_ptr + offsets, x * y, mask=mask)


def _prune_persistent_mul(configs, named_args, **kwargs):
    max_block = max(128, triton.next_power_of_2(named_args["n_elements"]))
    return [cfg for cfg in configs if cfg.kwargs["BLOCK_SIZE"] <= max_block]


_mul_persistent_default = libentry()(
    libtuner(
        configs=[
            triton.Config(dict(BLOCK_SIZE=block), num_warps=4, num_stages=1)
            for block in (128, 256, 512, 1024, 2048, 4096, 8192, 16384)
        ],
        key=["n_elements", "SCALAR", "VECTOR_CORES"],
        prune_configs_by={"early_config_prune": _prune_persistent_mul},
        use_cuda_graph=True,
        rep=20,
        policy="flagtune",
        disable_aabs=True,
    )(
        triton.heuristics(
            {"FULL_BLOCKS": lambda args: args["n_elements"] % args["BLOCK_SIZE"] == 0}
        )(mul_persistent_kernel.jit_function)
    )
)


def _launch_persistent_mul(tensor, other, output, *, scalar=False):
    n = output.numel()
    if n == 0:
        return output
    cores = _mul_vector_cores(output.device.index)
    rhs = tensor if scalar else other
    ptr = output.untyped_storage().data_ptr()
    if output.dtype in (torch.bfloat16, torch.float32) and all(
        ptr != operand.untyped_storage().data_ptr() for operand in (tensor, rhs)
    ):
        with torch_device_fn.device(output.device):
            _mul_persistent_default[
                lambda meta: (min(triton.cdiv(n, meta["BLOCK_SIZE"]), cores),)
            ](
                tensor,
                rhs,
                output,
                other if scalar else 0,
                n,
                SCALAR=scalar,
                VECTOR_CORES=cores,
            )
        return output
    # Bound both the UB footprint and the number of scheduled programs.
    # Balance adjacent blocks across programs to keep HBM accesses contiguous.
    block = min(16384, max(128, triton.next_power_of_2(triton.cdiv(n, cores))))
    tiles = triton.cdiv(n, block)
    grid = min(tiles, cores)
    with torch_device_fn.device(output.device):
        mul_persistent_kernel[(grid,)](
            tensor,
            rhs,
            output,
            other if scalar else 0,
            n,
            BLOCK_SIZE=block,
            SCALAR=scalar,
            FULL_BLOCKS=n % block == 0,
            num_warps=4,
            num_stages=1,
        )
    return output


@libentry()
@triton.jit
def mul_narrow_broadcast_kernel(
    row_ptr,
    col_ptr,
    out_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    COL_STRIDE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    a = tl.load(row_ptr + rows * ROW_STRIDE, mask=rows < M, other=0)
    b = tl.load(col_ptr + cols * COL_STRIDE, mask=cols < N, other=0)
    values = a[:, None] * b[None, :]
    offsets = rows[:, None] * N + cols[None, :]
    tl.store(out_ptr + offsets, values, mask=(rows[:, None] < M) & (cols[None, :] < N))


def _prune_mul_flat_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    if _DEVICE_NAME != "npu":
        return configs
    pruned = [
        c
        for c in configs
        if triton.cdiv(args["n_elements"], c.kwargs["BLOCK_SIZE"]) <= 65535
    ]
    if not pruned:
        raise RuntimeError("No valid MUL scalar configurations after pruning")
    return pruned


def mul_get_configs():
    return [
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4, num_stages=3),
    ]


def mul_scalar_get_configs():
    return [
        triton.Config({"BLOCK_SIZE": block_size}, num_warps=4, num_stages=stages)
        for block_size in (128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
        for stages in (1, 3)
    ]


def _prune_mul_full_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    n = args["n_elements"]
    max_block = 16384 if args["dtype"] == "float16" else 8192
    if n < 8192:
        max_block = min(max_block, 2048)
    usable = [
        c
        for c in configs
        if c.kwargs["BLOCK_SIZE"] <= max_block and n % c.kwargs["BLOCK_SIZE"] == 0
    ]
    if not usable:
        raise RuntimeError("No aligned MUL configuration after pruning")
    largest = max(c.kwargs["BLOCK_SIZE"] for c in usable)
    return [c for c in usable if c.kwargs["BLOCK_SIZE"] == largest]


def mul_broadcast_get_configs():
    return [
        triton.Config({"BLOCK_SIZE": 256}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4, num_stages=3),
    ]


@libentry()
@libtuner(
    configs=mul_get_configs(),
    prune_configs_by={"early_config_prune": _prune_mul_flat_configs},
    key=["n_elements", "dtype"],
    strategy=["align32", "default"],
    warmup=5,
    rep=5,
    flagtune_op_name="mul",
    flagtune_expand_op_name="mul",
)
@triton.jit
def mul_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    n_elements,
    dtype: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    IS_BOOL: tl.constexpr,
):
    for block_id in range(
        tl.program_id(0), tl.cdiv(n_elements, BLOCK_SIZE), tl.num_programs(0)
    ):
        offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        out = x & y if IS_BOOL else x * y
        tl.store(output_ptr + offsets, out, mask=mask)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mul_flat"),
    key=["n_elements", "dtype"],
    strategy=["default", "default"],
    prune_configs_by={"early_config_prune": _prune_mul_full_configs},
    warmup=5,
    rep=5,
)
@triton.jit
def mul_contiguous_full_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    n_elements,
    dtype: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    IS_BOOL: tl.constexpr,
):
    # Ascend coreDim is limited to UINT16_MAX. Iterate over tiles when the
    # launch grid is capped, keeping each tile small enough for the UB.
    for block_id in range(
        tl.program_id(0), tl.cdiv(n_elements, BLOCK_SIZE), tl.num_programs(0)
    ):
        offsets = block_id.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        out = x & y if IS_BOOL else x * y
        tl.store(output_ptr + offsets, out, mask=mask)


@libentry()
@triton.jit
def mul_contiguous_chunked_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    IS_BOOL: tl.constexpr,
):
    pid = tl.program_id(0)
    for block_offset in tl.static_range(0, BLOCKS_PER_PROGRAM):
        block_id = pid * BLOCKS_PER_PROGRAM + block_offset
        block_start = block_id * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        if block_start + BLOCK_SIZE <= n_elements:
            x = tl.load(x_ptr + offsets)
            y = tl.load(y_ptr + offsets)
            out = x & y if IS_BOOL else x * y
            tl.store(output_ptr + offsets, out)
        elif block_start < n_elements:
            mask = offsets < n_elements
            x = tl.load(x_ptr + offsets, mask=mask, other=0)
            y = tl.load(y_ptr + offsets, mask=mask, other=0)
            out = x & y if IS_BOOL else x * y
            tl.store(output_ptr + offsets, out, mask=mask)


@libentry()
@libtuner(
    configs=mul_scalar_get_configs(),
    prune_configs_by={"early_config_prune": _prune_mul_flat_configs},
    key=["n_elements", "dtype"],
    strategy=["align32", "default"],
    warmup=5,
    rep=5,
    use_cuda_graph=True,
    flagtune_op_name="mul",
    flagtune_expand_op_name="mul",
    flagtune_yaml_path=_MUL_EXPAND_PATH,
    flagtune_op_id="flaggems/mul",
    flagtune_variant="scalar",
    policy="flagtune",
)
@triton.jit
def mul_scalar_kernel(
    x_ptr,
    output_ptr,
    scalar,
    n_elements,
    dtype: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    IS_BOOL: tl.constexpr,
):
    # Ascend coreDim is limited to UINT16_MAX. Iterate over tiles when the
    # launch grid is capped, keeping each tile small enough for the UB.
    for block_id in range(
        tl.program_id(0), tl.cdiv(n_elements, BLOCK_SIZE), tl.num_programs(0)
    ):
        offsets = block_id.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0)
        out = x & scalar if IS_BOOL else x * scalar
        tl.store(output_ptr + offsets, out, mask=mask)


@libentry()
@libtuner(
    configs=mul_broadcast_get_configs(),
    key=["n_elements", "n_cols", "dtype"],
    strategy=["align32", "default", "default"],
    warmup=5,
    rep=5,
    flagtune_op_name="mul",
    flagtune_expand_op_name="mul_broadcast_2d",
    flagtune_op_id="flaggems/mul",
    flagtune_variant="broadcast_2d",
    policy="flagtune",
)
@triton.jit
def mul_broadcast_2d_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    n_elements,
    n_cols,
    a_s0: tl.constexpr,
    a_s1: tl.constexpr,
    b_s0: tl.constexpr,
    b_s1: tl.constexpr,
    out_s0: tl.constexpr,
    out_s1: tl.constexpr,
    dtype: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    IS_BOOL: tl.constexpr,
):
    for block_id in range(
        tl.program_id(0), tl.cdiv(n_elements, BLOCK_SIZE), tl.num_programs(0)
    ):
        offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        row = offsets // n_cols
        col = offsets - row * n_cols
        a = tl.load(a_ptr + row * a_s0 + col * a_s1, mask=mask)
        b = tl.load(b_ptr + row * b_s0 + col * b_s1, mask=mask)
        out = a & b if IS_BOOL else a * b
        tl.store(out_ptr + row * out_s0 + col * out_s1, out, mask=mask)


@libentry()
@libtuner(
    configs=mul_broadcast_get_configs(),
    key=["n_elements", "dtype"],
    strategy=["align32", "default"],
    warmup=5,
    rep=5,
    flagtune_op_name="mul",
    flagtune_expand_op_name="mul",
)
@triton.jit
def mul_generic_nd_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    n_elements,
    SHAPE: tl.constexpr,
    A_STRIDE: tl.constexpr,
    B_STRIDE: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    NDIM: tl.constexpr,
    dtype: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    IS_BOOL: tl.constexpr,
):
    # Ascend coreDim is limited to UINT16_MAX. Iterate over tiles when the
    # launch grid is capped, keeping each tile small enough for the UB.
    for block_id in range(
        tl.program_id(0), tl.cdiv(n_elements, BLOCK_SIZE), tl.num_programs(0)
    ):
        offsets = block_id.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        linear = offsets
        a_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        b_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        out_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)

        for dim in tl.static_range(NDIM - 1, -1, -1):
            idx = linear % SHAPE[dim]
            linear = linear // SHAPE[dim]
            a_offsets += idx * A_STRIDE[dim]
            b_offsets += idx * B_STRIDE[dim]
            out_offsets += idx * OUT_STRIDE[dim]

        a = tl.load(a_ptr + a_offsets, mask=mask, other=0)
        b = tl.load(b_ptr + b_offsets, mask=mask, other=0)
        out = a & b if IS_BOOL else a * b
        tl.store(out_ptr + out_offsets, out, mask=mask)


@libentry()
@libtuner(
    configs=mul_broadcast_get_configs(),
    key=["n_elements", "dtype"],
    strategy=["align32", "default"],
    warmup=5,
    rep=5,
    flagtune_op_name="mul",
    flagtune_expand_op_name="mul",
)
@triton.jit
def mul_generic_nd_runtime_meta_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    meta_ptr,
    n_elements,
    NDIM: tl.constexpr,
    dtype: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    IS_BOOL: tl.constexpr,
):
    for block_id in range(
        tl.program_id(0), tl.cdiv(n_elements, BLOCK_SIZE), tl.num_programs(0)
    ):
        offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        linear = offsets
        a_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        b_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        out_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)

        for dim in tl.static_range(NDIM - 1, -1, -1):
            shape_dim = tl.load(meta_ptr + dim)
            a_stride_dim = tl.load(meta_ptr + NDIM + dim)
            b_stride_dim = tl.load(meta_ptr + 2 * NDIM + dim)
            out_stride_dim = tl.load(meta_ptr + 3 * NDIM + dim)
            idx = linear % shape_dim
            linear = linear // shape_dim
            a_offsets += idx * a_stride_dim
            b_offsets += idx * b_stride_dim
            out_offsets += idx * out_stride_dim

        a = tl.load(a_ptr + a_offsets, mask=mask)
        b = tl.load(b_ptr + b_offsets, mask=mask)
        out = a & b if IS_BOOL else a * b
        tl.store(out_ptr + out_offsets, out, mask=mask)


@libentry()
@libtuner(
    configs=mul_broadcast_get_configs(),
    key=["n_elements", "dtype"],
    strategy=["align32", "default"],
    warmup=5,
    rep=5,
    flagtune_op_name="mul",
    flagtune_expand_op_name="mul",
)
@triton.jit
def mul_complex_generic_nd_kernel(
    ar_ptr,
    ai_ptr,
    br_ptr,
    bi_ptr,
    out_r_ptr,
    out_i_ptr,
    n_elements,
    SHAPE: tl.constexpr,
    AR_STRIDE: tl.constexpr,
    AI_STRIDE: tl.constexpr,
    BR_STRIDE: tl.constexpr,
    BI_STRIDE: tl.constexpr,
    OUT_R_STRIDE: tl.constexpr,
    OUT_I_STRIDE: tl.constexpr,
    NDIM: tl.constexpr,
    dtype: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Ascend coreDim is limited to UINT16_MAX. Iterate over tiles when the
    # launch grid is capped, keeping each tile small enough for the UB.
    for block_id in range(
        tl.program_id(0), tl.cdiv(n_elements, BLOCK_SIZE), tl.num_programs(0)
    ):
        offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        linear = offsets
        ar_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        ai_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        br_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        bi_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        out_r_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        out_i_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)

        for dim in tl.static_range(NDIM - 1, -1, -1):
            idx = linear % SHAPE[dim]
            linear = linear // SHAPE[dim]
            ar_offsets += idx * AR_STRIDE[dim]
            ai_offsets += idx * AI_STRIDE[dim]
            br_offsets += idx * BR_STRIDE[dim]
            bi_offsets += idx * BI_STRIDE[dim]
            out_r_offsets += idx * OUT_R_STRIDE[dim]
            out_i_offsets += idx * OUT_I_STRIDE[dim]

        ar = tl.load(ar_ptr + ar_offsets, mask=mask, other=0.0)
        ai = tl.load(ai_ptr + ai_offsets, mask=mask, other=0.0)
        br = tl.load(br_ptr + br_offsets, mask=mask, other=0.0)
        bi = tl.load(bi_ptr + bi_offsets, mask=mask, other=0.0)

        out_r = ar * br - ai * bi
        out_i = ar * bi + ai * br
        tl.store(out_r_ptr + out_r_offsets, out_r, mask=mask)
        tl.store(out_i_ptr + out_i_offsets, out_i, mask=mask)


@libentry()
@libtuner(
    configs=mul_broadcast_get_configs(),
    key=["n_elements", "dtype"],
    strategy=["align32", "default"],
    warmup=5,
    rep=5,
    flagtune_op_name="mul",
    flagtune_expand_op_name="mul",
)
@triton.jit
def mul_complex_generic_nd_runtime_meta_kernel(
    ar_ptr,
    ai_ptr,
    br_ptr,
    bi_ptr,
    out_r_ptr,
    out_i_ptr,
    meta_ptr,
    n_elements,
    NDIM: tl.constexpr,
    dtype: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    for block_id in range(
        tl.program_id(0), tl.cdiv(n_elements, BLOCK_SIZE), tl.num_programs(0)
    ):
        offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        linear = offsets
        ar_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        ai_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        br_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        bi_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        out_r_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        out_i_offsets = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)

        for dim in tl.static_range(NDIM - 1, -1, -1):
            shape_dim = tl.load(meta_ptr + dim)
            ar_stride_dim = tl.load(meta_ptr + NDIM + dim)
            ai_stride_dim = tl.load(meta_ptr + 2 * NDIM + dim)
            br_stride_dim = tl.load(meta_ptr + 3 * NDIM + dim)
            bi_stride_dim = tl.load(meta_ptr + 4 * NDIM + dim)
            out_r_stride_dim = tl.load(meta_ptr + 5 * NDIM + dim)
            out_i_stride_dim = tl.load(meta_ptr + 6 * NDIM + dim)
            idx = linear % shape_dim
            linear = linear // shape_dim
            ar_offsets += idx * ar_stride_dim
            ai_offsets += idx * ai_stride_dim
            br_offsets += idx * br_stride_dim
            bi_offsets += idx * bi_stride_dim
            out_r_offsets += idx * out_r_stride_dim
            out_i_offsets += idx * out_i_stride_dim

        ar = tl.load(ar_ptr + ar_offsets, mask=mask, other=0.0)
        ai = tl.load(ai_ptr + ai_offsets, mask=mask, other=0.0)
        br = tl.load(br_ptr + br_offsets, mask=mask, other=0.0)
        bi = tl.load(bi_ptr + bi_offsets, mask=mask, other=0.0)

        out_r = ar * br - ai * bi
        out_i = ar * bi + ai * br
        tl.store(out_r_ptr + out_r_offsets, out_r, mask=mask)
        tl.store(out_i_ptr + out_i_offsets, out_i, mask=mask)


def _is_tensor_or_number(value) -> bool:
    return isinstance(value, torch.Tensor) or isinstance(value, Number)


def _select_device(a, b):
    for value in (a, b):
        if isinstance(value, torch.Tensor):
            return value.device
    return torch.device("cpu")


def _as_tensor(value, *, device, dtype):
    if isinstance(value, torch.Tensor):
        if value.device != device or value.dtype != dtype:
            return value.to(device=device, dtype=dtype)
        return value
    return torch.tensor(value, device=device, dtype=dtype)


def _result_dtype(a, b):
    return torch.result_type(a, b)


def _dtype_name(dtype):
    return str(dtype).split(".")[-1]


def _is_bool_dtype(dtype):
    return dtype is torch.bool


def _triton_version_lt(major, minor):
    version = triton.__version__.split("+", 1)[0]
    parts = version.split(".")
    try:
        current = (int(parts[0]), int(parts[1]))
    except (IndexError, ValueError):
        return False
    return current < (major, minor)


def _needs_runtime_meta_for_constexpr_tuple():
    if _triton_version_lt(3, 3):
        return True
    try:
        import triton.language.core as tl_core

        frontend_tuple = getattr(tl_core, "tuple", None)
        return frontend_tuple is None or not hasattr(frontend_tuple, "__getitem__")
    except Exception:
        return False


def _broadcast_shape(a_t, b_t):
    return tuple(torch.broadcast_shapes(tuple(a_t.shape), tuple(b_t.shape)))


def _broadcasted_stride(shape, stride, out_shape):
    if not out_shape:
        return ()
    offset = len(out_shape) - len(shape)
    result = []
    for out_dim, out_size in enumerate(out_shape):
        in_dim = out_dim - offset
        if in_dim < 0:
            result.append(0)
            continue
        size = shape[in_dim]
        result.append(0 if size == 1 and out_size != 1 else stride[in_dim])
    return tuple(result)


def _real_output(a_t, b_t, out=None):
    out_shape = _broadcast_shape(a_t, b_t)
    if out is None:
        return torch.empty(out_shape, device=a_t.device, dtype=a_t.dtype)
    if tuple(out.shape) != out_shape:
        raise RuntimeError(
            f"output with shape {tuple(out.shape)} cannot be broadcast to {out_shape}"
        )
    if out.dtype != a_t.dtype:
        raise RuntimeError(
            f"output dtype {out.dtype} does not match result dtype {a_t.dtype}"
        )
    if out.device != a_t.device:
        raise RuntimeError("output must be on the same device as inputs")
    return out


def _can_use_contiguous_tensor_tensor(a_t, b_t, out):
    return (
        tuple(a_t.shape) == tuple(b_t.shape) == tuple(out.shape)
        and a_t.is_contiguous()
        and b_t.is_contiguous()
        and out.is_contiguous()
        and not a_t.is_complex()
        and not b_t.is_complex()
    )


def _can_use_contiguous_scalar(tensor, out):
    return tensor.is_contiguous() and out.is_contiguous() and not tensor.is_complex()


def _real_layout(out_shape, a_t, b_t, out):
    a_stride = _broadcasted_stride(tuple(a_t.shape), tuple(a_t.stride()), out_shape)
    b_stride = _broadcasted_stride(tuple(b_t.shape), tuple(b_t.stride()), out_shape)
    out_stride = tuple(out.stride()) if out_shape else ()
    return a_stride, b_stride, out_stride


def _can_use_2d_broadcast(out_shape):
    return len(out_shape) == 2


def _mul_launch_for_output(kernel, output, *operands):
    # Autotuning replays each candidate. An aliased input must be updated
    # exactly once, including for strided views and complex components.
    if any(torch._C._is_alias_of(output, operand) for operand in operands):
        return kernel.fn.fn, dict(BLOCK_SIZE=1024, num_warps=4, num_stages=3)
    return kernel, {}


def _launch_contiguous_tensor_tensor(a_t, b_t, output, dtype):
    n_elements = output.numel()
    if n_elements == 0:
        return output
    # Persistent blocks help medium tensors; keep the original pipelined
    # path for large FP32 working sets and the grid-safe streaming path.
    persistent = n_elements >= 8192 and n_elements <= 65535 * 8192
    if dtype == torch.float32 and n_elements * output.element_size() > 32 * 1024 * 1024:
        persistent = False
    if persistent and dtype in (torch.float16, torch.float32, torch.bfloat16):
        return _launch_persistent_mul(a_t, b_t, output)
    if dtype in (torch.float16, torch.float32, torch.bfloat16) and n_elements % 64 == 0:
        max_programs = 65535

        chunk_block_size = 8192
        chunk_blocks = triton.cdiv(n_elements, chunk_block_size)
        if chunk_blocks > max_programs:
            blocks_per_program = triton.cdiv(chunk_blocks, max_programs)
            grid = (triton.cdiv(chunk_blocks, blocks_per_program),)
            with torch_device_fn.device(output.device):
                mul_contiguous_chunked_kernel[grid](
                    a_t,
                    b_t,
                    output,
                    n_elements,
                    BLOCK_SIZE=chunk_block_size,
                    BLOCKS_PER_PROGRAM=blocks_per_program,
                    IS_BOOL=_is_bool_dtype(dtype),
                )
            return output

        # Ascend NPU coreDim limit: <= 65535
        # The kernel has a loop to handle cases where grid < total_blocks
        MAX_CORE_DIM = 65535

        def compute_grid(meta):
            block_size = meta["BLOCK_SIZE"]
            num_blocks = triton.cdiv(n_elements, block_size)
            grid_size = min(num_blocks, MAX_CORE_DIM)
            return (grid_size,)

        grid = compute_grid

        with torch_device_fn.device(output.device):
            kernel, launch = _mul_launch_for_output(
                mul_contiguous_full_kernel, output, a_t, b_t
            )
            kernel[grid](
                a_t,
                b_t,
                output,
                n_elements,
                dtype=_dtype_name(dtype),
                IS_BOOL=_is_bool_dtype(dtype),
                **launch,
            )
        return output
    grid = lambda meta: (min(triton.cdiv(n_elements, meta["BLOCK_SIZE"]), 65535),)
    with torch_device_fn.device(output.device):
        kernel, launch = _mul_launch_for_output(mul_kernel, output, a_t, b_t)
        kernel[grid](
            a_t,
            b_t,
            output,
            n_elements,
            dtype=_dtype_name(dtype),
            IS_BOOL=_is_bool_dtype(dtype),
            **launch,
        )
    return output


def _launch_scalar(tensor, scalar, output, dtype):
    n_elements = output.numel()
    if n_elements == 0:
        return output
    if dtype in (torch.float16, torch.float32, torch.bfloat16):
        return _launch_persistent_mul(tensor, scalar, output, scalar=True)

    # Ascend NPU coreDim limit: <= 65535
    # The kernel has a loop to handle cases where grid < total_blocks
    # We just need to ensure grid calculation doesn't overflow
    MAX_CORE_DIM = 65535

    def compute_grid(meta):
        block_size = meta["BLOCK_SIZE"]
        # Calculate required blocks, ensuring intermediate value is safe
        num_blocks = triton.cdiv(n_elements, block_size)
        # Cap at hardware limit
        grid_size = min(num_blocks, MAX_CORE_DIM)
        return (grid_size,)

    with torch_device_fn.device(output.device):
        kernel, launch = _mul_launch_for_output(mul_scalar_kernel, output, tensor)
        kernel[compute_grid](
            tensor,
            output,
            scalar,
            n_elements,
            dtype=_dtype_name(dtype),
            IS_BOOL=_is_bool_dtype(dtype),
            **launch,
        )
    return output


def _prune_mul_tiled_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    m, n = args["M"], args["N"]
    tile_limit = 1048576
    lhs_strides = (args.get("a_s0"), args.get("a_s1"))
    rhs_strides = (args.get("b_s0"), args.get("b_s1"))
    row_broadcast_and_dense = (lhs_strides == (1, 0) and rhs_strides == (n, 1)) or (
        rhs_strides == (1, 0) and lhs_strides == (n, 1)
    )
    dtype = args.get("dtype")
    if n > 1 and row_broadcast_and_dense and dtype in ("bfloat16", "float32"):
        target = triton.runtime.driver.active.get_current_target()
        if str(target.arch).startswith("Ascend910_93"):
            # For this layout, measured UB failures start at 32K BF16 or
            # 64K FP32 tile elements on 910C. Outer products have a
            # different UB footprint and retain their existing candidates.
            tile_limit = 32767 if dtype == "bfloat16" else 65535

    # CANN's launch grid is limited to 65535 programs.
    pruned = [
        c
        for c in configs
        if triton.cdiv(m, c.kwargs["BLOCK_M"]) * triton.cdiv(n, c.kwargs["BLOCK_N"])
        <= _MUL_MAX_GRID
        and c.kwargs["BLOCK_M"] * c.kwargs["BLOCK_N"] <= tile_limit
    ]
    if not pruned:
        raise RuntimeError("No valid MUL tiled configurations after pruning")
    return pruned


class _MulTiledTuner(LibTuner.get("flagtune")):
    def policy(self, bench_fn, configs, args, kwargs):
        # Compilation failures must never win a wholly failed search.
        best, timings = super().policy(bench_fn, configs, args, kwargs)
        finite = (
            value[0] if isinstance(value, (list, tuple)) else value
            for value in timings.values()
        )
        if not any(math.isfinite(value) for value in finite):
            raise RuntimeError(
                "All MUL tiled configurations failed; inspect compile logs"
            )
        return best, timings


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mul_broadcast_tiled"),
    key=["M", "N", "dtype", "a_s0", "a_s1", "b_s0", "b_s1"],
    strategy=["default"] * 7,
    prune_configs_by={"early_config_prune": _prune_mul_tiled_configs},
    warmup=5,
    rep=5,
    policy=_MulTiledTuner,
    use_cuda_graph=True,
    flagtune_op_name="mul",
    flagtune_expand_op_name="mul_broadcast_tiled",
    flagtune_yaml_path=_MUL_EXPAND_PATH,
    flagtune_op_id="flaggems/mul",
    flagtune_variant="broadcast_tiled",
)
@triton.jit
def mul_broadcast_tiled_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    a_s0: tl.constexpr,
    a_s1: tl.constexpr,
    b_s0: tl.constexpr,
    b_s1: tl.constexpr,
    dtype: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    col_tiles = tl.cdiv(N, BLOCK_N)
    row_tiles = tl.cdiv(M, BLOCK_M)
    total_tiles = row_tiles * col_tiles

    # Ascend coreDim is limited to UINT16_MAX. Iterate over tiles when the
    # launch grid is capped, keeping each tile small enough for the UB.
    for tile_id in range(tl.program_id(0), total_tiles, tl.num_programs(0)):
        row_tile = tile_id // col_tiles
        col_tile = tile_id % col_tiles
        rows = row_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = col_tile * BLOCK_N + tl.arange(0, BLOCK_N)
        valid = (rows[:, None] < M) & (cols[None, :] < N)

        if a_s0 == 0 and a_s1 == 0:
            a_scalar = tl.load(a_ptr)
            a_value = tl.broadcast_to(a_scalar, (BLOCK_M, BLOCK_N))
        elif a_s1 == 0:
            a_rows = tl.load(a_ptr + rows * a_s0, mask=rows < M, other=0)
            a_value = tl.broadcast_to(a_rows[:, None], (BLOCK_M, BLOCK_N))
        elif a_s0 == 0:
            a_cols = tl.load(a_ptr + cols * a_s1, mask=cols < N, other=0)
            a_value = tl.broadcast_to(a_cols[None, :], (BLOCK_M, BLOCK_N))
        else:
            a_value = tl.load(
                a_ptr + rows[:, None] * a_s0 + cols[None, :] * a_s1, mask=valid, other=0
            )

        if b_s0 == 0 and b_s1 == 0:
            b_scalar = tl.load(b_ptr)
            b_value = tl.broadcast_to(b_scalar, (BLOCK_M, BLOCK_N))
        elif b_s1 == 0:
            b_rows = tl.load(b_ptr + rows * b_s0, mask=rows < M, other=0)
            b_value = tl.broadcast_to(b_rows[:, None], (BLOCK_M, BLOCK_N))
        elif b_s0 == 0:
            b_cols = tl.load(b_ptr + cols * b_s1, mask=cols < N, other=0)
            b_value = tl.broadcast_to(b_cols[None, :], (BLOCK_M, BLOCK_N))
        else:
            b_value = tl.load(
                b_ptr + rows[:, None] * b_s0 + cols[None, :] * b_s1, mask=valid, other=0
            )

        result = a_value * b_value
        tl.store(out_ptr + rows[:, None] * N + cols[None, :], result, mask=valid)


def _can_use_tiled_broadcast(a_t, b_t, output, a_stride, b_stride, dtype):
    return (
        output.device.type == "npu"
        and dtype in (torch.float16, torch.float32, torch.bfloat16)
        and a_t.dtype == b_t.dtype == output.dtype == dtype
        and output.is_contiguous()
        and all(s >= 0 for s in (*a_stride, *b_stride))
        and output.untyped_storage().data_ptr() != a_t.untyped_storage().data_ptr()
        and output.untyped_storage().data_ptr() != b_t.untyped_storage().data_ptr()
    )


def _prune_mul_narrow_outer(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    m, n = args["M"], args["N"]
    return [
        cfg
        for cfg in configs
        if cfg.kwargs["BLOCK_M"] <= max(16, triton.next_power_of_2(m))
        and cfg.kwargs["BLOCK_M"] * triton.next_power_of_2(n) <= 16384
        and triton.cdiv(m, cfg.kwargs["BLOCK_M"]) <= _MUL_MAX_GRID
    ]


_mul_narrow_outer_default = libentry()(
    libtuner(
        configs=[
            triton.Config(dict(BLOCK_M=bm), num_warps=4, num_stages=1)
            for bm in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
        ],
        key=["M", "N", "ROW_STRIDE", "COL_STRIDE"],
        prune_configs_by={"early_config_prune": _prune_mul_narrow_outer},
        use_cuda_graph=True,
        rep=20,
        policy="flagtune",
        disable_aabs=True,
    )(mul_narrow_broadcast_kernel.jit_function)
)


def _launch_narrow_outer(a_t, b_t, output, out_shape, a_stride, b_stride, block_m):
    m, n = out_shape
    row_on_lhs = a_stride[1] == 0
    row, col = (a_t, b_t) if row_on_lhs else (b_t, a_t)
    row_stride, col_stride = (
        (a_stride[0], b_stride[1]) if row_on_lhs else (b_stride[0], a_stride[1])
    )
    with torch_device_fn.device(output.device):
        if output.dtype in (torch.bfloat16, torch.float32):
            _mul_narrow_outer_default[lambda meta: (triton.cdiv(m, meta["BLOCK_M"]),)](
                row,
                col,
                output,
                m,
                N=n,
                ROW_STRIDE=row_stride,
                COL_STRIDE=col_stride,
                BLOCK_N=triton.next_power_of_2(n),
            )
            return output
        mul_narrow_broadcast_kernel[(triton.cdiv(m, block_m),)](
            row,
            col,
            output,
            m,
            N=n,
            ROW_STRIDE=row_stride,
            COL_STRIDE=col_stride,
            BLOCK_M=block_m,
            BLOCK_N=triton.next_power_of_2(n),
            num_warps=4,
            num_stages=1,
        )
    return output


def _launch_tiled_broadcast(a_t, b_t, output, out_shape, a_stride, b_stride, dtype):
    m, n = out_shape

    # The tiled kernel loops over tiles when the launch grid is capped.
    def grid(meta):
        row_tiles = triton.cdiv(m, meta["BLOCK_M"])
        col_tiles = triton.cdiv(n, meta["BLOCK_N"])
        return (min(row_tiles * col_tiles, _MUL_MAX_GRID),)

    with torch_device_fn.device(output.device):
        mul_broadcast_tiled_kernel[grid](
            a_t,
            b_t,
            output,
            m,
            n,
            a_s0=a_stride[0],
            a_s1=a_stride[1],
            b_s0=b_stride[0],
            b_s1=b_stride[1],
            dtype=_dtype_name(dtype),
        )
    return output


def _launch_2d_broadcast(
    a_t, b_t, output, out_shape, a_stride, b_stride, out_stride, dtype
):
    n_elements = output.numel()
    if n_elements == 0:
        return output
    if _can_use_tiled_broadcast(a_t, b_t, output, a_stride, b_stride, dtype):
        m, n = out_shape
        outer = (a_stride[1] == 0 and b_stride[0] == 0) or (
            b_stride[1] == 0 and a_stride[0] == 0
        )
        block_m = min(256, triton.next_power_of_2(m))
        # The narrow kernel has no grid-stride loop; use the tiled fallback
        # when its row grid would exceed the Ascend coreDim limit.
        if n < 32 and outer and triton.cdiv(m, block_m) <= _MUL_MAX_GRID:
            return _launch_narrow_outer(
                a_t, b_t, output, out_shape, a_stride, b_stride, block_m
            )
        return _launch_tiled_broadcast(
            a_t, b_t, output, out_shape, a_stride, b_stride, dtype
        )

    grid = lambda meta: (
        min(triton.cdiv(n_elements, meta["BLOCK_SIZE"]), _MUL_MAX_GRID),
    )
    kernel, launch = _mul_launch_for_output(mul_broadcast_2d_kernel, output, a_t, b_t)
    with torch_device_fn.device(output.device):
        kernel[grid](
            a_t,
            b_t,
            output,
            n_elements,
            out_shape[1],
            a_s0=a_stride[0],
            a_s1=a_stride[1],
            b_s0=b_stride[0],
            b_s1=b_stride[1],
            out_s0=out_stride[0],
            out_s1=out_stride[1],
            dtype=_dtype_name(dtype),
            IS_BOOL=_is_bool_dtype(dtype),
            **launch,
        )
    return output


# The hand-written ``mul_generic_nd_kernel`` reconstructs the multi-index from
# the flat offset with per-element 64-bit ``%``/``//``; on Ascend that lowers
# to a scalarized loop and is ~80x slower than the ND-tile pointwise kernel for
# broadcast shapes (24ms vs 0.3ms for a 4D broadcast).  Route the >2D broadcast
# path through ``pointwise_dynamic`` (ND-tile codegen) instead; the ND-tile
# kernel also keeps the aliasing contract the tuner restore logic needs, since
# every element is read and written exactly once.
def _launch_generic_via_pointwise(
    a_t, b_t, output, out_shape, a_stride, b_stride, out_stride, dtype
):
    if len(out_shape) == 0:
        out_shape = (1,)
    a_view = torch.as_strided(a_t, out_shape, a_stride)
    b_view = torch.as_strided(b_t, out_shape, b_stride)
    out_view = torch.as_strided(output, out_shape, out_stride)
    from flag_gems.runtime.backend._ascend.ops._mul_nd_broadcast import (
        _mul_broadcast_nd_bool,
        _mul_broadcast_nd_func,
    )

    fn = _mul_broadcast_nd_bool if dtype == torch.bool else _mul_broadcast_nd_func
    fn(a_view, b_view, out0=out_view)
    return output


def _launch_generic(a_t, b_t, output, out_shape, a_stride, b_stride, out_stride, dtype):
    n_elements = output.numel()
    if n_elements == 0:
        return output
    if (
        len(out_shape) >= 3
        and not a_t.is_complex()
        and not b_t.is_complex()
        and dtype not in _UNSUPPORTED_POINTWISE_DTYPES
    ):
        try:
            return _launch_generic_via_pointwise(
                a_t, b_t, output, out_shape, a_stride, b_stride, out_stride, dtype
            )
        except (
            RuntimeError,
            TypeError,
            ValueError,
            *_TRITON_COMPILE_ERRORS,
        ):
            pass
    shape = out_shape or (1,)
    ndim = len(shape)
    a_stride = a_stride or (0,)
    b_stride = b_stride or (0,)
    out_stride = out_stride or (0,)
    # Ascend NPU coreDim limit: <= 65535
    # The kernel has a loop to handle cases where grid < total_blocks
    # We just need to ensure grid calculation doesn't overflow
    MAX_CORE_DIM = 65535

    def compute_grid(meta):
        block_size = meta["BLOCK_SIZE"]
        # Calculate required blocks, ensuring intermediate value is safe
        num_blocks = triton.cdiv(n_elements, block_size)
        # Cap at hardware limit
        grid_size = min(num_blocks, MAX_CORE_DIM)
        return (grid_size,)

    grid = compute_grid
    if _needs_runtime_meta_for_constexpr_tuple():
        meta = torch.tensor(
            shape + a_stride + b_stride + out_stride,
            device=output.device,
            dtype=torch.int64,
        )
        kernel, launch = _mul_launch_for_output(
            mul_generic_nd_runtime_meta_kernel, output, a_t, b_t
        )
        with torch_device_fn.device(output.device):
            kernel[grid](
                a_t,
                b_t,
                output,
                meta,
                n_elements,
                NDIM=ndim,
                dtype=_dtype_name(dtype),
                IS_BOOL=_is_bool_dtype(dtype),
                **launch,
            )
        return output

    kernel, launch = _mul_launch_for_output(mul_generic_nd_kernel, output, a_t, b_t)
    with torch_device_fn.device(output.device):
        kernel[grid](
            a_t,
            b_t,
            output,
            n_elements,
            SHAPE=shape,
            A_STRIDE=a_stride,
            B_STRIDE=b_stride,
            OUT_STRIDE=out_stride,
            NDIM=ndim,
            dtype=_dtype_name(dtype),
            IS_BOOL=_is_bool_dtype(dtype),
            **launch,
        )
    return output


def mul_broadcast_func(a, b, out=None):
    if not (_is_tensor_or_number(a) and _is_tensor_or_number(b)):
        raise TypeError("mul expects tensor or scalar inputs")

    device = _select_device(a, b)
    if device.type != _DEVICE_NAME:
        if out is not None:
            return torch.ops.aten.mul.out.redispatch(_FALLBACK_KEYSET, a, b, out=out)
        return torch.ops.aten.mul.Tensor.redispatch(_FALLBACK_KEYSET, a, b)

    dtype = _result_dtype(a, b)

    if (
        isinstance(a, torch.Tensor)
        and not isinstance(b, torch.Tensor)
        and not isinstance(b, complex)
    ):
        a_t = _as_tensor(a, device=device, dtype=dtype)
        output = _real_output(a_t, a_t.new_empty(()), out=out)
        if _can_use_contiguous_scalar(a_t, output):
            return _launch_scalar(a_t, b, output, dtype)

    if (
        isinstance(b, torch.Tensor)
        and not isinstance(a, torch.Tensor)
        and not isinstance(a, complex)
    ):
        b_t = _as_tensor(b, device=device, dtype=dtype)
        output = _real_output(b_t.new_empty(()), b_t, out=out)
        if _can_use_contiguous_scalar(b_t, output):
            return _launch_scalar(b_t, a, output, dtype)

    a_t = _as_tensor(a, device=device, dtype=dtype)
    b_t = _as_tensor(b, device=device, dtype=dtype)
    output = _real_output(a_t, b_t, out=out)

    if _can_use_contiguous_tensor_tensor(a_t, b_t, output):
        return _launch_contiguous_tensor_tensor(a_t, b_t, output, dtype)

    out_shape = tuple(output.shape)
    a_stride, b_stride, out_stride = _real_layout(out_shape, a_t, b_t, output)
    if _can_use_2d_broadcast(out_shape):
        return _launch_2d_broadcast(
            a_t, b_t, output, out_shape, a_stride, b_stride, out_stride, dtype
        )
    return _launch_generic(
        a_t, b_t, output, out_shape, a_stride, b_stride, out_stride, dtype
    )


def _complex_parts(value, *, device, complex_dtype):
    tensor = _as_tensor(value, device=device, dtype=complex_dtype)
    real_view = torch.view_as_real(tensor)
    return real_view[..., 0], real_view[..., 1]


def _complex_output(out_shape, *, device, dtype, out=None):
    if out is None:
        return torch.empty(out_shape, device=device, dtype=dtype)
    if tuple(out.shape) != out_shape:
        raise RuntimeError(
            f"output with shape {tuple(out.shape)} cannot be broadcast to {out_shape}"
        )
    if out.dtype != dtype:
        raise RuntimeError(
            f"output dtype {out.dtype} does not match result dtype {dtype}"
        )
    if out.device != device:
        raise RuntimeError("output must be on the same device as inputs")
    return out


def _complex_layout(out_shape, tensors, out_r, out_i):
    strides = [
        _broadcasted_stride(tuple(tensor.shape), tuple(tensor.stride()), out_shape)
        for tensor in tensors
    ]
    return (
        strides,
        tuple(out_r.stride()) if out_shape else (),
        tuple(out_i.stride()) if out_shape else (),
    )


def _launch_complex_generic(
    ar, ai, br, bi, output, out_shape, strides, out_r_stride, out_i_stride, dtype
):
    n_elements = volume(out_shape)
    if n_elements == 0:
        return output
    out_view = torch.view_as_real(output)
    out_r = out_view[..., 0]
    out_i = out_view[..., 1]
    shape = out_shape or (1,)
    ndim = len(shape)
    strides = [stride or (0,) for stride in strides]
    out_r_stride = out_r_stride or (0,)
    out_i_stride = out_i_stride or (0,)
    MAX_CORE_DIM = 65535
    grid = lambda meta: (
        min(triton.cdiv(n_elements, meta["BLOCK_SIZE"]), MAX_CORE_DIM),
    )
    if _needs_runtime_meta_for_constexpr_tuple():
        meta = torch.tensor(
            shape
            + strides[0]
            + strides[1]
            + strides[2]
            + strides[3]
            + out_r_stride
            + out_i_stride,
            device=output.device,
            dtype=torch.int64,
        )
        kernel, launch = _mul_launch_for_output(
            mul_complex_generic_nd_runtime_meta_kernel, output, ar, ai, br, bi
        )
        with torch_device_fn.device(output.device):
            kernel[grid](
                ar,
                ai,
                br,
                bi,
                out_r,
                out_i,
                meta,
                n_elements,
                NDIM=ndim,
                dtype=_dtype_name(dtype),
                **launch,
            )
        return output

    kernel, launch = _mul_launch_for_output(
        mul_complex_generic_nd_kernel, output, ar, ai, br, bi
    )
    with torch_device_fn.device(output.device):
        kernel[grid](
            ar,
            ai,
            br,
            bi,
            out_r,
            out_i,
            n_elements,
            SHAPE=shape,
            AR_STRIDE=strides[0],
            AI_STRIDE=strides[1],
            BR_STRIDE=strides[2],
            BI_STRIDE=strides[3],
            OUT_R_STRIDE=out_r_stride,
            OUT_I_STRIDE=out_i_stride,
            NDIM=ndim,
            dtype=_dtype_name(dtype),
            **launch,
        )
    return output


def mul_complex_broadcast_func(a, b, out=None):
    device = _select_device(a, b)
    if device.type != _DEVICE_NAME:
        if out is not None:
            return torch.ops.aten.mul.out.redispatch(_FALLBACK_KEYSET, a, b, out=out)
        return torch.ops.aten.mul.Tensor.redispatch(_FALLBACK_KEYSET, a, b)

    dtype = _result_dtype(a, b)
    ar, ai = _complex_parts(a, device=device, complex_dtype=dtype)
    br, bi = _complex_parts(b, device=device, complex_dtype=dtype)
    out_shape = tuple(
        torch.broadcast_shapes(
            tuple(ar.shape), tuple(ai.shape), tuple(br.shape), tuple(bi.shape)
        )
    )
    output = _complex_output(out_shape, device=device, dtype=dtype, out=out)
    out_view = torch.view_as_real(output)
    strides, out_r_stride, out_i_stride = _complex_layout(
        out_shape, [ar, ai, br, bi], out_view[..., 0], out_view[..., 1]
    )
    return _launch_complex_generic(
        ar, ai, br, bi, output, out_shape, strides, out_r_stride, out_i_stride, dtype
    )


@triton.jit
def _mul_rows_kernel(
    x, y, out, rows, WIDTH: tl.constexpr, TILE: tl.constexpr, COLUMN: tl.constexpr
):
    # Broadcast on chip instead of decomposing every linear output index.
    for pid in range(tl.program_id(0), tl.cdiv(rows, TILE), tl.num_programs(0)):
        r = pid * TILE + tl.arange(0, TILE)
        c = tl.arange(0, WIDTH)
        offset = r[:, None] * WIDTH + c[None, :]
        mask = r < rows
        a = tl.load(x + offset, mask[:, None], other=0)
        if COLUMN:
            b = tl.load(y + r, mask, other=0)[:, None]
        else:
            b = tl.load(y + c).to(tl.float32)[None, :]
        tl.store(out + offset, a * b, mask[:, None])


@triton.jit
def _mul_suffix_kernel(x, y, out, n, BLOCK: tl.constexpr, PERIOD: tl.constexpr):
    # The grid is a multiple of PERIOD. A program owns one RHS tile for
    # its entire lifetime, so successive batches reuse the same UB buffer.
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    lane = tl.arange(0, BLOCK)
    b = tl.load(y + (pid % PERIOD) * BLOCK + lane)
    # Issue both reads before either store. Keep the main loop branch-free
    # even when the last pair is incomplete for some programs.
    for tile in range(pid, n // BLOCK - step, step * 2):
        off = tile * BLOCK + lane
        a = tl.load(x + off)
        a1 = tl.load(x + off + step * BLOCK)
        tl.store(out + off, a * b)
        tl.store(out + off + step * BLOCK, a1 * b)
    tail = n // BLOCK % (2 * step)
    if pid < tail and pid + step >= tail:
        off = (n // BLOCK - tail + pid) * BLOCK + lane
        tl.store(out + off, tl.load(x + off) * b)


@triton.jit
def _mul_outer_kernel(x, y, out, batches, M: tl.constexpr, N: tl.constexpr):
    row = tl.arange(0, M)
    col = tl.arange(0, N)
    for batch in range(tl.program_id(0), batches, tl.num_programs(0)):
        a = tl.load(x + batch * M + row)
        b = tl.load(y + batch * N + col)
        tl.store(
            out + (batch * M + row[:, None]) * N + col[None, :], a[:, None] * b[None, :]
        )


@triton.jit
def _mul_flat_kernel(
    x, y, out, n, scalar, MODE: tl.constexpr, BLOCK: tl.constexpr, FULL: tl.constexpr
):
    # One scalar load per program for device scalars. CPU wrapped numbers
    # are launch arguments and never require a host-to-device tensor copy.
    for pid in range(tl.program_id(0), tl.cdiv(n, BLOCK), tl.num_programs(0)):
        off = pid * BLOCK + tl.arange(0, BLOCK)
        live = True if FULL else off < n
        a = tl.load(x + off, live, other=0)
        if MODE == 0:
            b = tl.load(y + off, live, other=0)
        elif MODE == 1:
            b = tl.load(y).to(a.dtype)
        else:
            b = scalar
        tl.store(out + off, a * b, live)


def _mul_flat(a, b, mode):
    n = a.numel()
    if mode == 2:
        value = float(b)
        b = a
    else:
        value = 0
    # Tiny transfers cost more to schedule than to multiply. Keep at
    # least one substantial DMA per program, including BF16 host scalars.
    minimum = 2048
    if a.dtype == torch.bfloat16:
        minimum = 8192 if n >= 32768 else 4096
    block = min(8192, max(minimum, 1 << ((n - 1) // 32).bit_length()))
    grid = (n + block - 1) // block
    if grid > 65535:
        return None
    output = torch.empty_like(a)
    launch(
        _mul_flat_kernel,
        min(grid, _mul_vector_cores(a.device.index)),
        (a, b, output),
        (n, value, mode, block, n % block == 0),
    )
    return output


@triton.jit
def _gather_i32_words(data, ids):
    # Ascend 3.5 only supports floating-point or int8 gather sources.
    # A numeric conversion here would lose bits of the 64-bit product.
    words = data.to(tl.float32, bitcast=True)
    return tl.gather(words, ids, axis=0).to(tl.int32, bitcast=True)


@triton.jit
def _mul_i64_kernel(
    x, y, out, rows, K: tl.constexpr, M: tl.constexpr, TILE: tl.constexpr
):
    # Keep the product modulo 2**64. Native 64-bit multiply scalarizes on
    # Ascend. Form the carry from four 16-bit partial products instead.
    for pid in range(tl.program_id(0), tl.cdiv(rows, TILE), tl.num_programs(0)):
        base = pid * TILE
        word = tl.arange(0, 2)
        pos = base * K + tl.arange(0, TILE * K)
        pairs = tl.load(
            x + pos[:, None] * 2 + word[None, :], (pos < rows * K)[:, None], other=0
        )
        a, ah = tl.split(pairs)
        lane = tl.arange(0, TILE * K * M)
        if M == 1:
            b = tl.load(y)
            bh = tl.load(y + 1)
        else:
            ids = lane // (M * K) * K + lane % K
            a = _gather_i32_words(a, ids)
            ah = _gather_i32_words(ah, ids)
            pair = tl.load(y + tl.arange(0, M * K)[:, None] * 2 + word[None, :])
            b, bh = tl.split(pair)
            b = _gather_i32_words(b, lane % (M * K))
            bh = _gather_i32_words(bh, lane % (M * K))
        al = a & 65535
        bl = b & 65535
        a1 = (a >> 16) & 65535
        b1 = (b >> 16) & 65535
        t = a1 * bl + (((al * bl) >> 16) & 65535)
        u = al * b1 + (t & 65535)
        carry = a1 * b1 + ((t >> 16) & 65535) + ((u >> 16) & 65535)
        hi = ah * b + a * bh + carry
        value = tl.join(a * b, hi)
        offset = base * M * K + lane
        tl.store(
            out + offset[:, None] * 2 + word[None, :],
            value,
            (offset < rows * M * K)[:, None],
        )


def _mul_i64(a, b):
    if a.stride(-1) != 1 or (b.ndim and b.stride(-1) != 1):
        return None
    if not b.ndim:
        rows, m, k = a.numel(), 1, 1
        shape = a.shape
        b = b.view(1)
    elif a.ndim == 3 and b.ndim == 2 and a.size(1) == 1 and a.size(2) == b.size(1):
        rows, m, k = a.size(0), b.size(0), b.size(1)
        if m not in (2, 4) or k not in (2, 4, 8):
            return None
        shape = (rows, m, k)
    else:
        return None
    tile = (1024 if m == 1 else 256) // (k * m)
    if m == 1 and rows <= 1024:
        # Limit masked partial products for short scalar-vector inputs.
        tile = min(64, max(8, 1 << ((rows - 1) // 8).bit_length()))
    grid = (rows + tile - 1) // tile
    if grid > 65535:
        return None
    out = a.new_empty(shape)
    launch(
        _mul_i64_kernel,
        min(grid, _mul_vector_cores(a.device.index)),
        (a.view(torch.int32), b.view(torch.int32), out.view(torch.int32)),
        (rows, k, m, tile),
    )
    return out


def _mul_dense_broadcast(a, b):
    if a.ndim < b.ndim:
        a, b = b, a
    if (
        a.device.type != _DEVICE_NAME
        or not a.is_contiguous()
        or not b.is_contiguous()
        or not 0 < a.numel() < 2**30
    ):
        return None
    if a.ndim and a.dtype == b.dtype == torch.int64 and a.device == b.device:
        return _mul_i64(a, b)
    if not b.ndim and a.ndim:
        if (
            b.device.type == "cpu"
            and b.dtype == torch.float64
            and a.dtype in (torch.float32, torch.bfloat16)
        ):
            return _mul_flat(a, b, 2)
        if b.device == a.device and a.dtype == torch.int32 and b.dtype == torch.int64:
            return _mul_flat(a, b, 1)
        return None
    if a.device != b.device or a.ndim < 2 or b.numel() == 0:
        return None
    m, n = a.shape, b.shape
    if a.dtype == b.dtype == torch.float32 and m == n:
        return _mul_flat(a, b, 0)
    if a.dtype not in (torch.float32, torch.bfloat16) or b.dtype not in (
        torch.float32,
        torch.bfloat16,
    ):
        return None
    dtype = torch.float32 if a.dtype != b.dtype else a.dtype
    if m[-1] == 1 and len(n) == len(m) and n[:-2] == m[:-2] and n[-2] == 1:
        count = a.numel() * n[-1]
        if count >= 2**30 or m[-2] * n[-1] > 20480 or n[-1] % 32 or m[-2] > 16:
            return None
        batches = a.numel() // m[-2]
        output = torch.empty((*m[:-1], n[-1]), device=a.device, dtype=dtype)
        launch(
            _mul_outer_kernel,
            min(_mul_vector_cores(a.device.index), batches),
            (a, b, output),
            (batches, m[-2], n[-1]),
        )
        return output

    column = n[-1] == 1 and n[:-1] == m[:-1]
    suffix = len(n) < len(m) and m[-len(n) :] == n
    count = a.numel()
    if not (column or suffix) or count >= 2**30:
        return None
    width = m[-1]
    if suffix and 256 <= b.numel() <= 65536 and b.numel() % 256 == 0:
        size = b.numel()
        block = size
        while block > 10240:
            block //= 2
        period = size // block
        cores = _mul_vector_cores(a.device.index)
        grid = min(count // block, max(1, cores // period) * period)
        output = torch.empty_like(a, dtype=dtype)
        launch(_mul_suffix_kernel, grid, (a, b, output), (count, block, period))
        return output
    if width <= 1024 and width & (width - 1) == 0 and (column or b.numel() == width):
        rows = count // width
        tile = (4096 if column else 16384) // width
        output = torch.empty_like(a, dtype=dtype)
        grid = min(
            (rows + tile - 1) // tile,
            _mul_vector_cores(a.device.index),
        )
        launch(_mul_rows_kernel, grid, (a, b, output), (rows, width, tile, column))
        return output
    return None


def mul(A, B, *, out=None):
    logger.debug("GEMS_ASCEND MUL")
    if out is None and isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        result = _mul_dense_broadcast(A, B)
        if result is not None:
            return result
    if isinstance(A, torch.Tensor) or isinstance(B, torch.Tensor):
        if (
            (isinstance(A, torch.Tensor) and A.is_complex())
            or (isinstance(B, torch.Tensor) and B.is_complex())
            or isinstance(A, complex)
            or isinstance(B, complex)
        ):
            return mul_complex_broadcast_func(A, B, out=out)
        return mul_broadcast_func(A, B, out=out)
    return torch.tensor(A * B)


def mul_(A, B):
    logger.debug("GEMS_ASCEND MUL_")
    if not isinstance(A, torch.Tensor):
        raise TypeError("mul_ expects the first argument to be a tensor")
    dtype = _result_dtype(A, B)
    if dtype != A.dtype:
        raise RuntimeError(
            f"result type {dtype} cannot be cast to inplace dtype {A.dtype}"
        )
    if (
        A.is_complex()
        or (isinstance(B, torch.Tensor) and B.is_complex())
        or isinstance(B, complex)
    ):
        return mul_complex_broadcast_func(A, B, out=A)
    return mul_broadcast_func(A, B, out=A)
