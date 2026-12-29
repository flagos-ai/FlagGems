# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""MetaX mul: scalar kernels and broadcast tiles."""

import copy
import logging

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops.mul import (
    _contiguous_configs,
    _dtype_name,
    _mul,
    _mul_,
    _mul_contiguous_tile,
    _mul_launch_for_output,
    _prune_contiguous_configs,
    _widen_fp8,
    mul_kernel,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner

logger = logging.getLogger(__name__)


@triton.jit
def _mul_fp8_with_signed_zero(a, b):
    tl.static_assert((a.dtype == tl.float32) & (b.dtype == tl.float32))
    product = a * b
    # The MetaX masked 2D FP8 path can lose -0 in its f32 multiply.
    # Preserve the sign of exact zero without changing finite underflow,
    # infinities, or NaNs.
    a_bits = a.to(tl.uint32, bitcast=True)
    b_bits = b.to(tl.uint32, bitcast=True)
    product_bits = product.to(tl.uint32, bitcast=True)
    a_abs = a_bits & 0x7FFFFFFF
    b_abs = b_bits & 0x7FFFFFFF
    zero_input = (a_abs == 0) | (b_abs == 0)
    finite = (a_abs | b_abs) < 0x7F800000
    zero_product = (product_bits & 0x7FFFFFFF) == 0
    sign = (a_bits ^ b_bits) & 0x80000000
    return tl.where(zero_input & finite & zero_product, sign, product_bits).to(
        tl.float32, bitcast=True
    )


@triton.jit
def _store_mul_result(ptr, value, mask=None):
    if ptr.dtype.element_ty == tl.float8e5:
        # MetaX FP32 -> E5M2 conversion can saturate infinity. E5M2
        # has IEEE infinities, and 61440 is the first overflow at RTNE.
        bits = value.to(tl.uint32, bitcast=True)
        magnitude = bits & 0x7FFFFFFF
        overflow = (magnitude >= 0x47700000) & (magnitude <= 0x7F800000)
        infinity = (((bits >> 24) & 0x80) | 0x7C).to(tl.uint8)
        rounded = value.to(tl.float8e5).to(tl.uint8, bitcast=True)
        storage = ptr.to(tl.pointer_type(tl.uint8))
        tl.store(storage, tl.where(overflow, infinity, rounded), mask=mask)
    else:
        tl.store(ptr, value, mask=mask)


@libentry()
@libtuner(
    configs=_contiguous_configs(),
    key=["n_elements", "dtype"],
    strategy=["align32", "default"],
    warmup=5,
    rep=20,
    prune_configs_by={"early_config_prune": _prune_contiguous_configs},
    flagtune_op_name="mul",
    flagtune_expand_op_name="mul",
)
@triton.heuristics(
    {"EVEN_SIZE": lambda args: args["n_elements"] % args["BLOCK_SIZE"] == 0}
)
@triton.jit
def mul_contiguous_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    n_elements,
    dtype: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    IS_BOOL: tl.constexpr,
    EVEN_SIZE: tl.constexpr,
):
    # The host launcher already restricts this path to n_elements < 2**31.
    if (dtype == "float16") | (dtype == "float32") | (dtype == "bfloat16"):
        _mul_contiguous_tile(
            x_ptr,
            y_ptr,
            output_ptr,
            n_elements,
            tl.program_id(0).to(tl.int64),
            BLOCK_SIZE,
            EVEN_SIZE,
        )
    else:
        offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        x = _widen_fp8(x, x_ptr.dtype.element_ty)
        y = _widen_fp8(y, y_ptr.dtype.element_ty)
        if IS_BOOL:
            out = x & y
        elif dtype == "float8_e4m3fn" or dtype == "float8_e5m2":
            out = _mul_fp8_with_signed_zero(x, y)
        else:
            out = x * y
        _store_mul_result(output_ptr + offsets, out, mask=mask)


def _launch_contiguous_tensor_tensor(a_t, b_t, output, dtype):
    n_elements = output.numel()
    if n_elements == 0:
        return output
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    with torch_device_fn.device(output.device):
        if (
            n_elements < 2**31
            and not torch._C._is_alias_of(output, a_t)
            and not torch._C._is_alias_of(output, b_t)
        ):
            kernel, launch = mul_contiguous_kernel, {}
        else:
            kernel, launch = _mul_launch_for_output(mul_kernel, output, a_t, b_t)
        if not launch and dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            # Expanded settings can exceed the C550 FP8 private-memory budget.
            kernel = kernel.fn.fn
            launch = dict(BLOCK_SIZE=1024, num_warps=4, num_stages=3)
        kernel[grid](
            a_t,
            b_t,
            output,
            n_elements,
            dtype=_dtype_name(dtype),
            IS_BOOL=dtype is torch.bool,
            **launch,
        )
    return output


@triton.jit
def _broadcast_tiled(
    a_ptr,
    b_ptr,
    out_ptr,
    n_elements,
    N: tl.constexpr,
    OUTER: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    COL_TILES: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = (pid // COL_TILES) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = (pid % COL_TILES) * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = rows < n_elements // N
    col_mask = cols < N
    a = tl.load(a_ptr + rows, row_mask, other=0)
    if OUTER:
        b = tl.load(b_ptr + cols, col_mask, other=0)
        value = a[:, None] * b[None, :]
    else:
        b = tl.load(
            b_ptr + rows[:, None] * N + cols[None, :],
            row_mask[:, None] & col_mask[None, :],
            other=0,
        )
        value = a[:, None] * b
    tl.store(
        out_ptr + rows[:, None] * N + cols[None, :],
        value,
        row_mask[:, None] & col_mask[None, :],
    )


def scalar_configs():
    return [
        triton.Config({"BLOCK_SIZE": block}, num_warps=warps, num_stages=1)
        for block, warps in ((128, 1), (1024, 1), (2048, 1), (2048, 2), (2048, 4))
    ] + [triton.Config({"BLOCK_SIZE": 1024}, num_warps=4, num_stages=3)]


def broadcast_configs():
    configs = [
        triton.Config({"BLOCK_SIZE": block}, num_warps=warps, num_stages=1)
        for block, warps in (
            (128, 1),
            (256, 2),
            (512, 2),
            (512, 4),
            (1024, 1),
            (1024, 2),
            (2048, 1),
            (2048, 2),
            (4096, 1),
            (8192, 4),
        )
    ]
    configs.extend(
        triton.Config({"BLOCK_SIZE": block}, num_warps=4, num_stages=3)
        for block in (256, 512, 1024)
    )
    return configs


def _canonical_stage_configs(configs):
    """Keep stage 1 for equivalent straight-line scalar/broadcast kernels."""

    def key(config):
        return tuple(
            (name, repr(value))
            for name, value in sorted(config.all_kwargs().items())
            if name != "num_stages"
        )

    eligible = [
        config
        for config in configs
        if config.pre_hook is None and getattr(config, "ir_override", None) is None
    ]
    stage_one = {key(config) for config in eligible if config.num_stages == 1}
    return [
        config
        for config in configs
        if config.pre_hook is not None
        or getattr(config, "ir_override", None) is not None
        or not 1 < config.num_stages <= 8
        or key(config) not in stage_one
    ]


def prune_configs(configs, named_args, **kwargs):
    """Apply measured preferences only to the declared default pool."""
    args = {**named_args, **kwargs}
    defaults = broadcast_configs() if "n_cols" in args else scalar_configs()
    default_signatures = {str(config) for config in defaults}
    # Cost Model scores each verified launch geometry once.
    # Expanded/Train still collect the complete declared config space.
    if any(str(config) not in default_signatures for config in configs):
        return (
            _canonical_stage_configs(configs)
            if args.get("dtype") in ("float32", "bfloat16")
            and runtime.resolve_tuning_mode("mul", supports_cost_model=True)
            is runtime.TuningMode.COST_MODEL
            else configs
        )
    if args.get("dtype") == "bfloat16":
        return configs

    if args.get("dtype") not in ("float32", "bfloat16"):
        blocks = (256, 512, 1024) if "n_cols" in args else (1024,)
        return [
            c
            for c in configs
            if c.num_warps == 4
            and c.num_stages == 3
            and c.kwargs["BLOCK_SIZE"] in blocks
        ]

    candidates = [
        copy.deepcopy(config)
        for config in configs
        if config.num_warps in (1, 2, 4, 8)
        and (
            config.num_stages == 1
            or (
                config.num_stages == 3
                and config.num_warps == 4
                and config.kwargs["BLOCK_SIZE"] in (256, 512, 1024)
            )
        )
    ]
    cols = args.get("METAX_N_COLS", 0)
    if cols:
        if args["b_s0"] == 0:
            preferred = (
                {(1024, 1, 1), (2048, 2, 1)}
                if args.get("n_elements", 0) <= 1048576
                else {(2048, 1, 1), (8192, 4, 1)}
            )
        else:
            preferred = {(1024, 2, 1), (2048, 1, 1), (2048, 2, 1)}
        candidates = [
            config
            for config in candidates
            if (
                config.kwargs["BLOCK_SIZE"],
                config.num_warps,
                config.num_stages,
            )
            in preferred
        ]
    elif "n_cols" not in args and args.get("dtype") == "float32":
        elements = args.get("n_elements", 0)
        if elements <= 2048:
            preferred = {(128, 1, 1)}
        elif elements <= 131072:
            preferred = {(1024, 1, 1), (2048, 2, 1)}
        elif elements < 1048576:
            preferred = {(2048, 2, 1), (2048, 4, 1)}
        else:
            preferred = {(2048, 1, 1)}
        if preferred:
            candidates = [
                c
                for c in candidates
                if (c.kwargs["BLOCK_SIZE"], c.num_warps, c.num_stages) in preferred
            ]
    elif "n_cols" in args:
        # Small and generic-stride broadcasts retain the original candidates.
        candidates = [
            config
            for config in candidates
            if config.num_stages == 3 and config.num_warps == 4
        ]
    return candidates


@libentry()
@libtuner(
    configs=scalar_configs(),
    key=["n_elements", "dtype"],
    strategy=["align32", "default"],
    warmup=5,
    rep=20,
    prune_configs_by={"early_config_prune": prune_configs},
    flagtune_op_name="mul",
    flagtune_expand_op_name="mul",
    flagtune_op_id="flaggems/mul",
    flagtune_variant="scalar",
    policy="flagtune",
)
@triton.heuristics(
    {
        "EVEN_SIZE": lambda args: args["n_elements"] % args["BLOCK_SIZE"] == 0,
        "SINGLE_BLOCK": lambda args: args["n_elements"] <= args["BLOCK_SIZE"],
        "PACKED": lambda args: args["dtype"] == "float32"
        and args["n_elements"] >= 1048576,
    }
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
    EVEN_SIZE: tl.constexpr,
    SINGLE_BLOCK: tl.constexpr,
    PACKED: tl.constexpr,
):
    IS_FP8: tl.constexpr = dtype == "float8_e4m3fn" or dtype == "float8_e5m2"
    if PACKED:
        offsets = (
            tl.program_id(0).to(tl.int64) * BLOCK_SIZE
            + tl.arange(0, BLOCK_SIZE // 4)[:, None] * 4
            + tl.arange(0, 4)[None, :]
        )
    else:
        offsets = tl.arange(0, BLOCK_SIZE)
        if not SINGLE_BLOCK:
            offsets += tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    # Exact tiles need no per-element bounds checks. All launchers use ceildiv
    # grids, so only the final partial tile requires a mask.
    if EVEN_SIZE:
        x = tl.load(x_ptr + offsets)
        x = _widen_fp8(x, x_ptr.dtype.element_ty)
        if IS_FP8:
            value = _mul_fp8_with_signed_zero(x, tl.cast(scalar, tl.float32))
        else:
            value = x & scalar if IS_BOOL else x * scalar
        _store_mul_result(output_ptr + offsets, value)
    else:
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        x = _widen_fp8(x, x_ptr.dtype.element_ty)
        if IS_FP8:
            value = _mul_fp8_with_signed_zero(x, tl.cast(scalar, tl.float32))
        else:
            value = x & scalar if IS_BOOL else x * scalar
        _store_mul_result(output_ptr + offsets, value, mask=mask)


def _broadcast_tile_shape(block_size, tile_cols):
    return max(1, block_size // tile_cols), min(block_size, tile_cols)


@libentry()
@libtuner(
    configs=broadcast_configs(),
    key=[
        "n_elements",
        "n_cols",
        "dtype",
        "a_s0",
        "a_s1",
        "b_s0",
        "b_s1",
        "out_s0",
        "out_s1",
        "METAX_N_COLS",
    ],
    strategy=[
        "align32",
        "default",
        "default",
        "default",
        "default",
        "default",
        "default",
        "default",
        "default",
        "default",
    ],
    warmup=5,
    rep=20,
    prune_configs_by={"early_config_prune": prune_configs},
    flagtune_op_name="mul",
    flagtune_expand_op_name="mul_broadcast_2d_metax",
    flagtune_op_id="flaggems/mul",
    flagtune_variant="broadcast_2d",
    policy="flagtune",
)
@triton.heuristics(
    {
        "METAX_BLOCK_M": lambda args: _broadcast_tile_shape(
            args["BLOCK_SIZE"], args["METAX_TILE_COLS"]
        )[0],
        "METAX_BLOCK_N": lambda args: _broadcast_tile_shape(
            args["BLOCK_SIZE"], args["METAX_TILE_COLS"]
        )[1],
        "METAX_COL_TILES": lambda args: triton.cdiv(
            args["METAX_N_COLS"], args["METAX_BLOCK_N"]
        ),
    }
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
    METAX_N_COLS: tl.constexpr,
    METAX_TILE_COLS: tl.constexpr,
    METAX_BLOCK_N: tl.constexpr,
    METAX_BLOCK_M: tl.constexpr,
    METAX_COL_TILES: tl.constexpr,
):
    if METAX_N_COLS:
        _broadcast_tiled(
            a_ptr,
            b_ptr,
            out_ptr,
            n_elements,
            METAX_N_COLS,
            b_s0 == 0,
            METAX_BLOCK_N,
            METAX_BLOCK_M,
            METAX_COL_TILES,
        )
        return
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    row = offsets // n_cols
    col = offsets - row * n_cols
    a = tl.load(a_ptr + row * a_s0 + col * a_s1, mask=mask)
    b = tl.load(b_ptr + row * b_s0 + col * b_s1, mask=mask)
    a = _widen_fp8(a, a_ptr.dtype.element_ty)
    b = _widen_fp8(b, b_ptr.dtype.element_ty)
    if IS_BOOL:
        out = a & b
    elif dtype == "float8_e4m3fn" or dtype == "float8_e5m2":
        out = _mul_fp8_with_signed_zero(a, b)
    else:
        out = a * b
    _store_mul_result(out_ptr + row * out_s0 + col * out_s1, out, mask=mask)


def _launch_scalar(tensor, scalar, output, dtype):
    n_elements = output.numel()
    if n_elements == 0:
        return output
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    with torch_device_fn.device(output.device):
        kernel = mul_scalar_kernel
        launch = {}
        if dtype in (torch.float8_e4m3fn, torch.float8_e5m2) or any(
            torch._C._is_alias_of(output, x) for x in (tensor,)
        ):
            kernel = kernel.fn.fn
            launch = dict(BLOCK_SIZE=1024, num_warps=4, num_stages=3)
        kernel[grid](
            tensor,
            output,
            scalar,
            n_elements,
            dtype=_dtype_name(dtype),
            IS_BOOL=dtype is torch.bool,
            **launch,
        )
    return output


def _launch_2d_broadcast(
    a_t, b_t, output, out_shape, a_stride, b_stride, out_stride, dtype
):
    n_elements = output.numel()
    if n_elements == 0:
        return output
    metax_n_cols = 0
    metax_tile_cols = 1
    if dtype in (torch.float32, torch.bfloat16) and output.is_contiguous():
        rows, cols = out_shape
        # Reversed row and outer broadcasts share the same dense tile kernel.
        if b_stride == (1, 0) and a_stride in ((cols, 1), (0, 1)):
            a_t, b_t = (b_t, a_t)
            a_stride, b_stride = (b_stride, a_stride)
        if (
            n_elements < 2**31
            and a_stride == (1, 0)
            and (b_stride in ((cols, 1), (0, 1)))
            and (
                (b_stride[0] == 0 and 1 < cols <= 64)
                or (b_stride[0] != 0 and 32 < rows < 1024 and 1 < cols <= 4096)
            )
        ):
            # These C550 thresholds regress for some shapes on other vendors.
            metax_n_cols = cols
            metax_tile_cols = triton.next_power_of_2(cols)
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    if metax_n_cols:

        def metax_grid(meta):
            block_m, block_n = _broadcast_tile_shape(
                meta["BLOCK_SIZE"], metax_tile_cols
            )
            return (
                triton.cdiv(out_shape[0], block_m) * triton.cdiv(metax_n_cols, block_n),
            )

        grid = metax_grid

    with torch_device_fn.device(output.device):
        kernel = mul_broadcast_2d_kernel
        launch = {}
        # FP8 expansion can propose tiles beyond the C550 private-memory
        # budget. Reuse the bounded alias geometry for this 2D FP8 path.
        if dtype in (torch.float8_e4m3fn, torch.float8_e5m2) or any(
            torch._C._is_alias_of(output, x) for x in (a_t, b_t)
        ):
            kernel = kernel.fn.fn
            launch = dict(BLOCK_SIZE=1024, num_warps=4, num_stages=3)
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
            IS_BOOL=dtype is torch.bool,
            METAX_N_COLS=metax_n_cols,
            METAX_TILE_COLS=metax_tile_cols,
            **launch,
        )
    return output


# Reuse common validation and fallbacks with this backend's launch policies.
_REAL_LAUNCHERS = (
    _launch_contiguous_tensor_tensor,
    _launch_scalar,
    _launch_2d_broadcast,
)


def mul(A, B, *, out=None):
    logger.debug("GEMS_METAX MUL")
    return _mul(A, B, out=out, launchers=_REAL_LAUNCHERS)


def mul_(A, B):
    logger.debug("GEMS_METAX MUL_")
    return _mul_(A, B, launchers=_REAL_LAUNCHERS)
