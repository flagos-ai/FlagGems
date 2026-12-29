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
from contextlib import nullcontext
from numbers import Number

import torch
import triton
import triton.language as tl

from flag_gems.ops.mul import _widen_fp8
from flag_gems.runtime import device as runtime_device
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils.shape_utils import volume

logger = logging.getLogger(__name__)

# Name of the active flag_gems backend device (e.g. "cuda", "musa"). The
# optimized Triton path below runs on this device; tensors on other device
# types (e.g. plain "cpu") fall through to the aten reference path. Gating on
# the hardcoded literal "cuda" wrongly excluded backends whose device type is
# not "cuda" (e.g. mthreads reports "musa") from the shared Triton path.
_DEVICE_NAME = runtime_device.name

_FALLBACK_KEYSET = torch._C.DispatchKeySet(
    torch._C.DispatchKey.CompositeExplicitAutograd
)


# Fixed Grid (48 CTAs) + grid-stride: larger BLOCK_SIZE amortizes the
# per-tile overhead, and the libtuner picks per (n_elements, dtype).
_GRID_SIZE = 48

# 2D broadcast tiling: column-direction block cap, target total CTA count, and minimum column width to enable this path.
# When columns are too narrow, in-row vectors cannot fill a full vector load, the row-loop iteration count explodes, and
# it becomes much slower than the generic kernel,
# so narrow columns still use the original path.
_TILE_MAX_BLOCK = 2048
_TILE_TARGET_CTAS = 64
_TILE_MIN_COLS = 128


def mul_get_configs():
    return [
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_SIZE": 8192}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_SIZE": 32768}, num_warps=4, num_stages=4),
    ]


def mul_broadcast_get_configs():
    return [
        triton.Config({"BLOCK_SIZE": 512}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_SIZE": 8192}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_SIZE": 32768}, num_warps=4, num_stages=4),
    ]


def mul_nd_get_configs():
    # The generic ND kernels compute int64 offset vectors inside a static_range
    # loop. On GCU400 the triton backend miscompiles the 32768-wide tile for that
    # pattern (only the first 2048 lanes of each 8192-element sub-tile are
    # correct), so the ND kernels cap their tile at 8192. The 2-D broadcast
    # kernel uses the wider configs because its int32 row/col arithmetic does not
    # hit the same code path.
    return [
        triton.Config({"BLOCK_SIZE": 512}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_SIZE": 8192}, num_warps=4, num_stages=4),
    ]


@libentry()
@libtuner(
    configs=mul_get_configs(),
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
    GRID_SIZE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    num_tile = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
    for tile_id in tl.range(
        tl.program_id(0), num_tile, GRID_SIZE, num_stages=NUM_STAGES
    ):
        offsets = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        x = _widen_fp8(x, x_ptr.dtype.element_ty)
        y = _widen_fp8(y, y_ptr.dtype.element_ty)
        out = x & y if IS_BOOL else x * y
        tl.store(output_ptr + offsets, out, mask=mask)


@libentry()
@libtuner(
    configs=mul_get_configs(),
    key=["n_elements", "dtype"],
    strategy=["align32", "default"],
    warmup=5,
    rep=5,
    flagtune_op_name="mul",
    flagtune_expand_op_name="mul",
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
    GRID_SIZE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    num_tile = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
    for tile_id in tl.range(
        tl.program_id(0), num_tile, GRID_SIZE, num_stages=NUM_STAGES
    ):
        offsets = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        x = _widen_fp8(x, x_ptr.dtype.element_ty)
        if IS_BOOL:
            out = x & scalar
        elif (x_ptr.dtype.element_ty == tl.float16) | (
            x_ptr.dtype.element_ty == tl.bfloat16
        ):
            out = (x.to(tl.float32) * scalar).to(x.dtype)
        else:
            out = x * scalar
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
    GRID_SIZE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    num_tile = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
    for tile_id in tl.range(
        tl.program_id(0), num_tile, GRID_SIZE, num_stages=NUM_STAGES
    ):
        offsets = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        row = offsets // n_cols
        col = offsets - row * n_cols
        a = tl.load(a_ptr + row * a_s0 + col * a_s1, mask=mask)
        b = tl.load(b_ptr + row * b_s0 + col * b_s1, mask=mask)
        a = _widen_fp8(a, a_ptr.dtype.element_ty)
        b = _widen_fp8(b, b_ptr.dtype.element_ty)
        out = a & b if IS_BOOL else a * b
        tl.store(out_ptr + row * out_s0 + col * out_s1, out, mask=mask)


@libentry()
@libtuner(
    configs=mul_nd_get_configs(),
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
    GRID_SIZE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    num_tile = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
    for tile_id in tl.range(
        tl.program_id(0), num_tile, GRID_SIZE, num_stages=NUM_STAGES
    ):
        offsets = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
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

        a = tl.load(a_ptr + a_offsets, mask=mask)
        b = tl.load(b_ptr + b_offsets, mask=mask)
        a = _widen_fp8(a, a_ptr.dtype.element_ty)
        b = _widen_fp8(b, b_ptr.dtype.element_ty)
        out = a & b if IS_BOOL else a * b
        tl.store(out_ptr + out_offsets, out, mask=mask)


@libentry()
@libtuner(
    configs=mul_nd_get_configs(),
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
    GRID_SIZE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    num_tile = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
    for tile_id in tl.range(
        tl.program_id(0), num_tile, GRID_SIZE, num_stages=NUM_STAGES
    ):
        offsets = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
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
        a = _widen_fp8(a, a_ptr.dtype.element_ty)
        b = _widen_fp8(b, b_ptr.dtype.element_ty)
        out = a & b if IS_BOOL else a * b
        tl.store(out_ptr + out_offsets, out, mask=mask)


@libentry()
@libtuner(
    configs=mul_nd_get_configs(),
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
    GRID_SIZE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    num_tile = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
    for tile_id in tl.range(
        tl.program_id(0), num_tile, GRID_SIZE, num_stages=NUM_STAGES
    ):
        offsets = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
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

        # complex32's real/imag parts are fp16; all-fp16 multiply-add pushes a few elements beyond tolerance;
        # promote to fp32 for intermediates then cast back to the original dtype, matching the reference rounding.
        ar_f32 = ar.to(tl.float32)
        ai_f32 = ai.to(tl.float32)
        br_f32 = br.to(tl.float32)
        bi_f32 = bi.to(tl.float32)
        out_r = (ar_f32 * br_f32 - ai_f32 * bi_f32).to(ar.dtype)
        out_i = (ar_f32 * bi_f32 + ai_f32 * br_f32).to(ar.dtype)
        tl.store(out_r_ptr + out_r_offsets, out_r, mask=mask)
        tl.store(out_i_ptr + out_i_offsets, out_i, mask=mask)


@libentry()
@libtuner(
    configs=mul_nd_get_configs(),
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
    GRID_SIZE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    num_tile = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
    for tile_id in tl.range(
        tl.program_id(0), num_tile, GRID_SIZE, num_stages=NUM_STAGES
    ):
        offsets = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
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

        # complex32's real/imag parts are fp16; all-fp16 multiply-add pushes a few elements beyond tolerance;
        # promote to fp32 for intermediates then cast back to the original dtype, matching the reference rounding.
        ar_f32 = ar.to(tl.float32)
        ai_f32 = ai.to(tl.float32)
        br_f32 = br.to(tl.float32)
        bi_f32 = bi.to(tl.float32)
        out_r = (ar_f32 * br_f32 - ai_f32 * bi_f32).to(ar.dtype)
        out_i = (ar_f32 * bi_f32 + ai_f32 * br_f32).to(ar.dtype)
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
    # Same-dtype tensor pairs dominate real workloads; torch.result_type is a
    # comparatively expensive dispatch, so short-circuit the common case.
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        if a.dtype is b.dtype:
            return a.dtype
    return torch.result_type(a, b)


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


_DTYPE_NAME_CACHE = {}


def _dtype_name(dtype):
    name = _DTYPE_NAME_CACHE.get(dtype)
    if name is None:
        name = str(dtype).split(".")[-1]
        _DTYPE_NAME_CACHE[dtype] = name
    return name


def _broadcast_shape(a_t, b_t):
    a_shape = a_t.shape
    if a_shape == b_t.shape:
        return tuple(a_shape)
    return tuple(torch.broadcast_shapes(tuple(a_shape), tuple(b_t.shape)))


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


def _stage_inplace_output(output, *sources):
    """Return (launch_target, staged_output) for an aliased in-place output.

    Autotuning replays the kernel on the caller's buffers, so an output that
    aliases an input would be multiplied once per tuning trial. Routing the
    kernel into a private buffer keeps every trial idempotent; the caller's
    tensor is written back once after the launch.
    """
    out_storage = output.untyped_storage().data_ptr()
    for source in sources:
        if isinstance(source, torch.Tensor) and (
            source.untyped_storage().data_ptr() == out_storage
        ):
            scratch = torch.empty(
                tuple(output.shape), device=output.device, dtype=output.dtype
            )
            return scratch, output
    return output, None


def _finish_staged_output(staged, target):
    if staged is None:
        return target
    staged.copy_(target)
    return staged


def _can_use_2d_broadcast(out_shape):
    return len(out_shape) == 2


@triton.jit
def mul_contig_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    IS_BOOL: tl.constexpr,
    GRID_SIZE: tl.constexpr,
    NS: tl.constexpr,
    EVEN: tl.constexpr,
):
    num_tile = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
    for tile_id in tl.range(tl.program_id(0), num_tile, GRID_SIZE, num_stages=NS):
        offsets = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        if EVEN:
            # Triton has no fp8 register arithmetic; widen fp8 operands to float32.
            if (x_ptr.dtype.element_ty == tl.float8e4nv) | (
                x_ptr.dtype.element_ty == tl.float8e5
            ):
                xf = tl.load(x_ptr + offsets).to(tl.float32)
                yf = tl.load(y_ptr + offsets).to(tl.float32)
                tl.store(output_ptr + offsets, xf * yf)
            else:
                x = tl.load(x_ptr + offsets)
                y = tl.load(y_ptr + offsets)
                out = x & y if IS_BOOL else x * y
                tl.store(output_ptr + offsets, out)
        else:
            mask = offsets < n_elements
            if (x_ptr.dtype.element_ty == tl.float8e4nv) | (
                x_ptr.dtype.element_ty == tl.float8e5
            ):
                xf = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
                yf = tl.load(y_ptr + offsets, mask=mask).to(tl.float32)
                tl.store(output_ptr + offsets, xf * yf, mask=mask)
            else:
                x = tl.load(x_ptr + offsets, mask=mask)
                y = tl.load(y_ptr + offsets, mask=mask)
                out = x & y if IS_BOOL else x * y
                tl.store(output_ptr + offsets, out, mask=mask)


@triton.jit
def mul_scalar_contig_kernel(
    x_ptr,
    output_ptr,
    scalar,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    IS_BOOL: tl.constexpr,
    GRID_SIZE: tl.constexpr,
    NS: tl.constexpr,
    EVEN: tl.constexpr,
):
    num_tile = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
    for tile_id in tl.range(tl.program_id(0), num_tile, GRID_SIZE, num_stages=NS):
        offsets = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        if EVEN:
            x = tl.load(x_ptr + offsets)
            x = _widen_fp8(x, x_ptr.dtype.element_ty)
            if IS_BOOL:
                out = x & scalar
            elif (x_ptr.dtype.element_ty == tl.float16) | (
                x_ptr.dtype.element_ty == tl.bfloat16
            ):
                out = (x.to(tl.float32) * scalar).to(x.dtype)
            else:
                out = x * scalar
            tl.store(output_ptr + offsets, out)
        else:
            mask = offsets < n_elements
            x = tl.load(x_ptr + offsets, mask=mask)
            x = _widen_fp8(x, x_ptr.dtype.element_ty)
            if IS_BOOL:
                out = x & scalar
            elif (x_ptr.dtype.element_ty == tl.float16) | (
                x_ptr.dtype.element_ty == tl.bfloat16
            ):
                out = (x.to(tl.float32) * scalar).to(x.dtype)
            else:
                out = x * scalar
            tl.store(output_ptr + offsets, out, mask=mask)


def _pick_block(n_elements, element_size, scalar_path=False):
    """Deterministic block size for the contiguous-path kernels.

    A tile of ``BLOCK_SIZE`` elements must pull one tile from each input and
    push one tile to the output, so the 16-bit types (half the bytes per tile)
    need more elements per tile than 32-bit ones to keep the memory pipeline
    busy. The tensor-by-scalar kernel only has two memory streams instead of
    three, so it can afford a 2x larger tile at the same byte budget. Tiny
    inputs stay on the smallest block to avoid masked tail waste.
    """
    if n_elements <= 4096:
        return 1024
    if element_size <= 2:
        return 16384 if scalar_path else 8192
    return 32768


_HUGE_STREAM_ELEMENTS = 1 << 25

# Wide-stream bands re-probed 2026-11-17 (GCU400, same-process round-robin
# do_bench w1000/r100 vs native anchor): the 2-byte tensor-tensor stream and
# both scalar wide bands win with bigger tiles + shallower pipelining than the
# mid-stream tiers below.
_TT_WIDE_2B_N = 1 << 28  # gs48 B131072/nw2/st2: 2^30 f16 2.214 vs 2.271 ms
_SCALAR_WIDE_N = 1 << 22  # f16 B131072/nw4/st2, f32 B65536/nw4/st2


def _pick_tensor_tensor_launch(n_elements, element_size):
    """(BLOCK_SIZE, num_warps, num_stages) for the tensor-by-tensor kernel.

    Probe sweep on GCU400 (do_bench warmup=1000ms rep=100ms median, 3-round
    round-robin vs native anchor): the wide 2-byte stream (>=2^28 elements)
    runs 2.5% faster with a 131072-wide tile at nw2/st2 (2.214 vs 2.271 ms at
    2^30 f16) than the 65536/nw2/st4 mid-stream config; the 131072 tile is
    768KB per program so those launches run 24-way, which the sweep shows is
    still the fastest shape at that size. All other tiers keep their probe
    history: nw4 collapses on huge streams (1G fp16 BLOCK 32768: nw4 3161us
    vs nw1 2181us, +45%) while nw1 gives back ~1.5% on mid streams, so mid
    streams (<32M elements) run nw2 and huge streams run nw1. Mid-stream
    2-byte types now use BLOCK 16384: a 2026-11 re-probe at 2^24 elements
    beats BLOCK 65536 in all three dtypes (fp16 1.006x vs 0.996x, bf16
    1.005x vs 0.996x, num_stages 2/4 indistinguishable), because the 16K
    tile spreads the 16M stream over 1024 tiles instead of 256. 4-byte
    types keep BLOCK 32768. 8-byte types keep the 384KB on-chip tile budget
    of the validated 4-byte config. Tiny inputs stay on BLOCK 1024 at the
    launch floor (~3.3us).
    """
    if element_size == 2 and n_elements >= _TT_WIDE_2B_N:
        return 131072, 2, 2
    if n_elements <= 4096:
        return 1024, 4, 4
    if element_size >= 8:
        block = 16384
    elif element_size <= 2:
        block = 16384
    else:
        block = 32768
    if n_elements >= _HUGE_STREAM_ELEMENTS:
        return block, 1, 4
    return block, 2, 4


def _pick_scalar_launch(n_elements, element_size):
    """(BLOCK_SIZE, num_warps, num_stages) for the tensor-by-scalar kernel.

    Re-probed 2026-11-17 (same-process round-robin vs native anchor): the
    two-stream profile saturates with wider tiles than the old
    ``_pick_block`` ladder -- 2-byte streams >=2^22 elements run
    B131072/nw4/st2 (2^30 f16 1.374 vs 1.659 ms, -17%; 2^24 f16 27.3 vs
    29.8us, -8%) and 4-byte streams run B65536/nw4/st2 (2^30 f32 2.775 vs
    2.949 ms, -6%). 1/8-byte and smaller streams keep the historical
    ``_pick_block`` picks (a 16384-wide tile collapses on huge streams: the
    old config lost 13% to native at 2^30 f16).
    """
    if n_elements >= _SCALAR_WIDE_N:
        if element_size == 2:
            return 131072, 4, 2
        if element_size == 4:
            return 65536, 4, 2
    return _pick_block(n_elements, element_size, scalar_path=True), 4, 4


def _grid_for(n_elements):
    """Fixed reference block for the grid size so the kernel GRID_SIZE
    argument always matches grid dim 0, independent of which BLOCK_SIZE the
    libtuner picks.
    """
    tiles = (n_elements + 1023) // 1024
    return _GRID_SIZE if tiles > _GRID_SIZE else tiles


def _launch_contiguous_tensor_tensor(a_t, b_t, output, dtype):
    n_elements = output.numel()
    if n_elements == 0:
        return output
    target, staged = _stage_inplace_output(output, a_t, b_t)
    grid = (_grid_for(n_elements),)
    with torch_device_fn.device(output.device):
        mul_kernel[grid](
            a_t,
            b_t,
            target,
            n_elements,
            dtype=_dtype_name(dtype),
            IS_BOOL=_is_bool_dtype(dtype),
            GRID_SIZE=grid[0],
            NUM_STAGES=4,
        )
    return _finish_staged_output(staged, target)


def _fast_contiguous_mul(a, b, out):
    """Same-shape, same-dtype, contiguous fast path.

    Skips result-type inference, broadcast inference and tensor coercion, which
    together cost several times the kernel launch itself on small inputs.
    Returns ``None`` when the expensive generic path must handle the call.
    """
    if a.device.type != _DEVICE_NAME or b.device != a.device:
        return None
    dtype = a.dtype
    if b.dtype is not dtype or a.shape != b.shape or dtype.is_complex:
        return None
    if not (a.is_contiguous() and b.is_contiguous()):
        return None
    if out is None:
        output = torch.empty(a.shape, device=a.device, dtype=dtype)
    else:
        if (
            out.shape != a.shape
            or out.dtype is not dtype
            or out.device != a.device
            or not out.is_contiguous()
        ):
            return None
        output = out
    n_elements = output.numel()
    if n_elements == 0:
        return output
    block_size, num_warps, num_stages = _pick_tensor_tensor_launch(
        n_elements, a.element_size()
    )
    tiles = (n_elements + block_size - 1) // block_size
    grid = (_GRID_SIZE if tiles > _GRID_SIZE else tiles,)
    launch_kwargs = {"num_warps": num_warps}
    if num_stages == 4:
        launch_kwargs["num_stages"] = 4
    with torch_device_fn.device(output.device):
        mul_contig_kernel[grid](
            a,
            b,
            output,
            n_elements,
            BLOCK_SIZE=block_size,
            IS_BOOL=dtype is torch.bool,
            GRID_SIZE=grid[0],
            NS=num_stages,
            EVEN=n_elements % block_size == 0,
            **launch_kwargs,
        )
    return output


def _launch_scalar(tensor, scalar, output, dtype):
    n_elements = output.numel()
    if n_elements == 0:
        return output
    target, staged = _stage_inplace_output(output, tensor)
    grid = (_grid_for(n_elements),)
    with torch_device_fn.device(output.device):
        mul_scalar_kernel[grid](
            tensor,
            target,
            scalar,
            n_elements,
            dtype=_dtype_name(dtype),
            IS_BOOL=_is_bool_dtype(dtype),
            GRID_SIZE=grid[0],
            NUM_STAGES=4,
        )
    return _finish_staged_output(staged, target)


def _fast_scalar_mul(tensor, scalar, out):
    """Contiguous tensor-by-number fast path with no result-type promotion.

    Returns ``None`` when the generic path must take over.
    """
    if not isinstance(scalar, Number) or isinstance(scalar, complex):
        return None
    if tensor.device.type != _DEVICE_NAME or not tensor.is_contiguous():
        return None
    dtype = _result_dtype(tensor, scalar)
    if dtype is not tensor.dtype:
        return None
    if out is None:
        output = torch.empty(tensor.shape, device=tensor.device, dtype=dtype)
    else:
        if (
            out.shape != tensor.shape
            or out.dtype is not dtype
            or out.device != tensor.device
            or not out.is_contiguous()
        ):
            return None
        output = out
    n_elements = output.numel()
    if n_elements == 0:
        return output
    block_size, num_warps, num_stages = _pick_scalar_launch(
        n_elements, tensor.element_size()
    )
    grid = (_grid_for(n_elements),)
    launch_kwargs = {"num_warps": num_warps}
    if num_stages == 4:
        launch_kwargs["num_stages"] = 4
    with torch_device_fn.device(output.device):
        mul_scalar_contig_kernel[grid](
            tensor,
            output,
            scalar,
            n_elements,
            BLOCK_SIZE=block_size,
            IS_BOOL=dtype is torch.bool,
            GRID_SIZE=grid[0],
            NS=num_stages,
            EVEN=n_elements % block_size == 0,
            **launch_kwargs,
        )
    return output


@libentry()
@triton.jit
def mul_broadcast_2d_tile_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    n_rows,
    n_cols,
    a_s0: tl.constexpr,
    a_s1: tl.constexpr,
    b_s0: tl.constexpr,
    b_s1: tl.constexpr,
    A_ROW_CONST: tl.constexpr,
    A_ROW_SCALAR: tl.constexpr,
    B_ROW_CONST: tl.constexpr,
    B_ROW_SCALAR: tl.constexpr,
    dtype: tl.constexpr,
    IS_BOOL: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    GRID_ROWS: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    """Broadcast multiply using a 2-D "row scalar x in-row vector" tiling.

    Compared with the generic broadcast kernel:
    - the row comes from the row loop on program_id(1), removing per-element // and % n_cols;
    - the broadcast axis (stride 0) is either loaded once outside the loop or degrades to a
      scalar load plus broadcast, so it is no longer gathered element-wise;
    - the output is written row-contiguously with coalesced column access.
    """
    pid_c = tl.program_id(0)
    pid_r = tl.program_id(1)
    cols = pid_c * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col_mask = cols < n_cols
    if A_ROW_CONST:
        a_row_vec = tl.load(a_ptr + cols * a_s1, mask=col_mask)
    if B_ROW_CONST:
        b_row_vec = tl.load(b_ptr + cols * b_s1, mask=col_mask)
    for row in tl.range(pid_r, n_rows, GRID_ROWS, num_stages=NUM_STAGES):
        if A_ROW_CONST:
            a = a_row_vec
        elif A_ROW_SCALAR:
            a = tl.load(a_ptr + row * a_s0)
        else:
            a = tl.load(a_ptr + row * a_s0 + cols * a_s1, mask=col_mask)
        if B_ROW_CONST:
            b = b_row_vec
        elif B_ROW_SCALAR:
            b = tl.load(b_ptr + row * b_s0)
        else:
            b = tl.load(b_ptr + row * b_s0 + cols * b_s1, mask=col_mask)
        a = _widen_fp8(a, a_ptr.dtype.element_ty)
        b = _widen_fp8(b, b_ptr.dtype.element_ty)
        out = a & b if IS_BOOL else a * b
        tl.store(out_ptr + row * n_cols + cols, out, mask=col_mask)


def _can_use_2d_tile(out_shape, out_stride):
    """2-D tiling requires: exactly 2-D, contiguous output rows, and a not-too-narrow column width."""
    if len(out_shape) != 2:
        return False
    n_rows, n_cols = out_shape
    if n_rows <= 0 or n_cols < _TILE_MIN_COLS:
        return False
    return tuple(out_stride) == (n_cols, 1)


def _launch_2d_tile(a_t, b_t, output, out_shape, a_stride, b_stride, out_stride, dtype):
    n_rows, n_cols = out_shape
    block_size = min(_TILE_MAX_BLOCK, max(32, triton.next_power_of_2(n_cols)))
    grid_cols = triton.cdiv(n_cols, block_size)
    # Split along rows only until the "total program count is enough to fill the device"; remaining rows are consumed by
    # the row loop
    grid_rows = max(1, min(n_rows, -(-_TILE_TARGET_CTAS // grid_cols)))
    with torch_device_fn.device(output.device):
        mul_broadcast_2d_tile_kernel[(grid_cols, grid_rows)](
            a_t,
            b_t,
            output,
            n_rows,
            n_cols,
            a_s0=a_stride[0],
            a_s1=a_stride[1],
            b_s0=b_stride[0],
            b_s1=b_stride[1],
            A_ROW_CONST=a_stride[0] == 0,
            A_ROW_SCALAR=a_stride[1] == 0,
            B_ROW_CONST=b_stride[0] == 0,
            B_ROW_SCALAR=b_stride[1] == 0,
            dtype=_dtype_name(dtype),
            IS_BOOL=_is_bool_dtype(dtype),
            BLOCK_SIZE=block_size,
            GRID_ROWS=grid_rows,
            NUM_STAGES=4,
        )
    return output


def _launch_2d_broadcast(
    a_t, b_t, output, out_shape, a_stride, b_stride, out_stride, dtype
):
    n_elements = output.numel()
    if n_elements == 0:
        return output
    target, staged = _stage_inplace_output(output, a_t, b_t)
    if staged is not None:
        out_stride = tuple(target.stride())
    # Fixed reference block for the grid size so the kernel GRID_SIZE
    # argument (same expression below) always matches grid dim 0,
    # independent of which BLOCK_SIZE the libtuner picks.
    grid = lambda meta: (min(_GRID_SIZE, triton.cdiv(n_elements, 1024)), 1, 1)
    with torch_device_fn.device(output.device):
        mul_broadcast_2d_kernel[grid](
            a_t,
            b_t,
            target,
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
            GRID_SIZE=min(_GRID_SIZE, triton.cdiv(n_elements, 1024)),
            NUM_STAGES=4,
        )
    return _finish_staged_output(staged, target)


def _launch_generic(a_t, b_t, output, out_shape, a_stride, b_stride, out_stride, dtype):
    n_elements = output.numel()
    if n_elements == 0:
        return output
    target, staged = _stage_inplace_output(output, a_t, b_t)
    if staged is not None:
        out_stride = tuple(target.stride())
    shape = out_shape or (1,)
    ndim = len(shape)
    a_stride = a_stride or (0,)
    b_stride = b_stride or (0,)
    out_stride = out_stride or (0,)
    # Fixed reference block for the grid size so the kernel GRID_SIZE
    # argument (same expression below) always matches grid dim 0,
    # independent of which BLOCK_SIZE the libtuner picks.
    grid = lambda meta: (min(_GRID_SIZE, triton.cdiv(n_elements, 1024)), 1, 1)
    if _needs_runtime_meta_for_constexpr_tuple():
        meta = torch.tensor(
            shape + a_stride + b_stride + out_stride,
            device=output.device,
            dtype=torch.int64,
        )
        with torch_device_fn.device(output.device):
            mul_generic_nd_runtime_meta_kernel[grid](
                a_t,
                b_t,
                target,
                meta,
                n_elements,
                NDIM=ndim,
                dtype=_dtype_name(dtype),
                IS_BOOL=_is_bool_dtype(dtype),
                GRID_SIZE=min(_GRID_SIZE, triton.cdiv(n_elements, 1024)),
                NUM_STAGES=4,
            )
        return _finish_staged_output(staged, target)

    with torch_device_fn.device(output.device):
        mul_generic_nd_kernel[grid](
            a_t,
            b_t,
            target,
            n_elements,
            SHAPE=shape,
            A_STRIDE=a_stride,
            B_STRIDE=b_stride,
            OUT_STRIDE=out_stride,
            NDIM=ndim,
            dtype=_dtype_name(dtype),
            IS_BOOL=_is_bool_dtype(dtype),
            GRID_SIZE=min(_GRID_SIZE, triton.cdiv(n_elements, 1024)),
            NUM_STAGES=4,
        )
    return _finish_staged_output(staged, target)


def mul_broadcast_func(a, b, out=None):
    if not (_is_tensor_or_number(a) and _is_tensor_or_number(b)):
        raise TypeError("mul expects tensor or scalar inputs")

    # Fast paths first: they avoid result-type inference, broadcast inference
    # and tensor coercion. On small tensors those costs dominate the launch.
    if isinstance(a, torch.Tensor):
        if isinstance(b, torch.Tensor):
            result = _fast_contiguous_mul(a, b, out)
        else:
            result = _fast_scalar_mul(a, b, out)
        if result is not None:
            return result
    elif isinstance(b, torch.Tensor):
        result = _fast_scalar_mul(b, a, out)
        if result is not None:
            return result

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
    if _can_use_2d_tile(out_shape, out_stride):
        return _launch_2d_tile(
            a_t, b_t, output, out_shape, a_stride, b_stride, out_stride, dtype
        )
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
    target, staged = _stage_inplace_output(output, ar, ai, br, bi)
    out_view = torch.view_as_real(target)
    out_r = out_view[..., 0]
    out_i = out_view[..., 1]
    if staged is not None:
        out_r_stride = tuple(out_r.stride())
        out_i_stride = tuple(out_i.stride())
    shape = out_shape or (1,)
    ndim = len(shape)
    strides = [stride or (0,) for stride in strides]
    out_r_stride = out_r_stride or (0,)
    out_i_stride = out_i_stride or (0,)
    # Fixed reference block for the grid size so the kernel GRID_SIZE
    # argument (same expression below) always matches grid dim 0,
    # independent of which BLOCK_SIZE the libtuner picks.
    grid = lambda meta: (min(_GRID_SIZE, triton.cdiv(n_elements, 1024)), 1, 1)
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
        with torch_device_fn.device(output.device):
            mul_complex_generic_nd_runtime_meta_kernel[grid](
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
                GRID_SIZE=min(_GRID_SIZE, triton.cdiv(n_elements, 1024)),
                NUM_STAGES=4,
            )
        return _finish_staged_output(staged, target)

    with torch_device_fn.device(output.device):
        mul_complex_generic_nd_kernel[grid](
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
            GRID_SIZE=min(_GRID_SIZE, triton.cdiv(n_elements, 1024)),
            NUM_STAGES=4,
        )
    return _finish_staged_output(staged, target)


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


# ---------------------------------------------------------------------------
# Fused mul backward (gcu400 specialization)
#
# The gradient math is a Triton kernel: both tensor-input gradients are produced
# by one launch that either walks the broadcast output tile or reduces over the
# broadcast dimensions. The logic mirrors the common implementation so the
# arithmetic, the broadcast bookkeeping and the complex handling stay identical,
# but it lives here so gcu400 does not depend on the generic module.
# ---------------------------------------------------------------------------


@triton.jit
def _mul_backward_linear_offset(index, shape: tl.constexpr, strides: tl.constexpr):
    offset = 0
    for dim in tl.static_range(len(shape.value) - 1, -1, -1):
        coordinate = index % shape.value[dim]
        index //= shape.value[dim]
        offset += coordinate * strides.value[dim]
    return offset


@triton.jit
def _mul_backward_grad_one(
    pid,
    grad_output_ptr,
    other_ptr,
    grad_input_ptr,
    n_elements,
    reduction_elements,
    target_shape: tl.constexpr,
    target_divs: tl.constexpr,
    output_strides: tl.constexpr,
    fixed_divs: tl.constexpr,
    fixed_sizes: tl.constexpr,
    reduction_divs: tl.constexpr,
    reduction_sizes: tl.constexpr,
    other_strides: tl.constexpr,
    grad_strides: tl.constexpr,
    GRAD_COMPLEX: tl.constexpr,
    OTHER_COMPLEX: tl.constexpr,
    TARGET_COMPLEX: tl.constexpr,
    ACC_F32: tl.constexpr,
    BLOCK_REDUCE: tl.constexpr,
):
    if pid < n_elements:
        output_offset = 0
        for dim in tl.static_range(len(target_shape.value)):
            output_coordinate = (pid // target_divs.value[dim]) % target_shape.value[
                dim
            ]
            output_offset += output_coordinate * output_strides.value[dim]

        total_real = 0.0
        total_imag = 0.0
        start = 0
        while start < reduction_elements:
            reduction_index = start + tl.arange(0, BLOCK_REDUCE)
            mask = reduction_index < reduction_elements
            other_offset = tl.zeros((BLOCK_REDUCE,), dtype=tl.int64)
            grad_offset = tl.zeros((BLOCK_REDUCE,), dtype=tl.int64)

            for dim in tl.static_range(len(fixed_divs.value)):
                fixed_coordinate = (pid // fixed_divs.value[dim]) % fixed_sizes.value[
                    dim
                ]
                reduction_coordinate = (
                    reduction_index // reduction_divs.value[dim]
                ) % reduction_sizes.value[dim]
                common_coordinate = fixed_coordinate + reduction_coordinate
                other_offset += common_coordinate * other_strides.value[dim]
                grad_offset += common_coordinate * grad_strides.value[dim]

            grad_real = tl.load(grad_output_ptr + grad_offset, mask=mask, other=0.0)
            grad_imag = tl.zeros((BLOCK_REDUCE,), tl.float32)
            if GRAD_COMPLEX:
                grad_imag = tl.load(
                    grad_output_ptr + grad_offset + 1, mask=mask, other=0.0
                )
            other_real = tl.load(other_ptr + other_offset, mask=mask, other=0.0)
            other_imag = tl.zeros((BLOCK_REDUCE,), tl.float32)
            if OTHER_COMPLEX:
                other_imag = tl.load(other_ptr + other_offset + 1, mask=mask, other=0.0)

            if ACC_F32:
                # aten materialises grad * other in the input dtype before the
                # reduction, so every product is rounded once and the sum then
                # accumulates in fp32. Reproduce that order of operations:
                # multiply in the loaded dtype, widen each product, and let the
                # running total stay fp32. Multiplying in fp32 instead would
                # carry products the reference never sees and drift away from it
                # by several ulps on cancelling reductions.
                product_real = (grad_real * other_real).to(tl.float32)
                product_imag = tl.zeros((BLOCK_REDUCE,), tl.float32)
            else:
                # grad * conj(other), with the real projection for real inputs.
                product_real = grad_real * other_real + grad_imag * other_imag
                product_imag = grad_imag * other_real - grad_real * other_imag
            total_real += tl.sum(product_real, axis=0)
            total_imag += tl.sum(product_imag, axis=0)
            start += BLOCK_REDUCE

        tl.store(grad_input_ptr + output_offset, total_real)
        if TARGET_COMPLEX:
            tl.store(grad_input_ptr + output_offset + 1, total_imag)


@libentry()
@triton.jit
def _mul_backward_kernel(
    grad_output_ptr,
    input_ptr,
    other_ptr,
    grad_input_ptr,
    grad_other_ptr,
    n_input,
    n_other,
    reduction_input,
    reduction_other,
    grid_extent_x,
    common_shape: tl.constexpr,
    input_common_strides: tl.constexpr,
    other_common_strides: tl.constexpr,
    grad_common_strides: tl.constexpr,
    grad_input_common_strides: tl.constexpr,
    grad_other_common_strides: tl.constexpr,
    input_shape: tl.constexpr,
    input_divs: tl.constexpr,
    grad_input_strides: tl.constexpr,
    input_fixed_divs: tl.constexpr,
    input_fixed_sizes: tl.constexpr,
    input_reduction_divs: tl.constexpr,
    input_reduction_sizes: tl.constexpr,
    other_shape: tl.constexpr,
    other_divs: tl.constexpr,
    grad_other_strides: tl.constexpr,
    other_fixed_divs: tl.constexpr,
    other_fixed_sizes: tl.constexpr,
    other_reduction_divs: tl.constexpr,
    other_reduction_sizes: tl.constexpr,
    GRAD_COMPLEX: tl.constexpr,
    INPUT_COMPLEX: tl.constexpr,
    OTHER_COMPLEX: tl.constexpr,
    STORE_INPUT: tl.constexpr,
    STORE_OTHER: tl.constexpr,
    TILED: tl.constexpr,
    CONTIG: tl.constexpr,
    EVEN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_REDUCE: tl.constexpr,
    ACC_F32: tl.constexpr,
    GRID_SIZE: tl.constexpr,
    NS: tl.constexpr,
):
    # The launch uses a 2-D grid because a flat program count can exceed the
    # 65535 grid.x hardware limit on large tensors; grid_extent_x is the
    # x-dimension size, so this flattens the two dimensions back into one id.
    pid = tl.program_id(0) + tl.program_id(1) * grid_extent_x
    if TILED:
        num_tile = (n_input + BLOCK_SIZE - 1) // BLOCK_SIZE
        for tile_id in tl.range(tl.program_id(0), num_tile, GRID_SIZE, num_stages=NS):
            logical = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = logical < n_input
            if CONTIG:
                input_offset = logical
                other_offset = logical
                grad_offset = logical
                out_input_offset = logical
                out_other_offset = logical
            else:
                input_offset = _mul_backward_linear_offset(
                    logical, common_shape, input_common_strides
                )
                other_offset = _mul_backward_linear_offset(
                    logical, common_shape, other_common_strides
                )
                grad_offset = _mul_backward_linear_offset(
                    logical, common_shape, grad_common_strides
                )
                out_input_offset = _mul_backward_linear_offset(
                    logical, common_shape, grad_input_common_strides
                )
                out_other_offset = _mul_backward_linear_offset(
                    logical, common_shape, grad_other_common_strides
                )

            if EVEN:
                grad_real = tl.load(grad_output_ptr + grad_offset)
                grad_imag = tl.zeros((BLOCK_SIZE,), tl.float32)
                if GRAD_COMPLEX:
                    grad_imag = tl.load(grad_output_ptr + grad_offset + 1)
                input_real = tl.load(input_ptr + input_offset)
                input_imag = tl.zeros((BLOCK_SIZE,), tl.float32)
                if INPUT_COMPLEX:
                    input_imag = tl.load(input_ptr + input_offset + 1)
                other_real = tl.load(other_ptr + other_offset)
                other_imag = tl.zeros((BLOCK_SIZE,), tl.float32)
                if OTHER_COMPLEX:
                    other_imag = tl.load(other_ptr + other_offset + 1)

                if STORE_INPUT:
                    output_real = grad_real * other_real + grad_imag * other_imag
                    output_imag = grad_imag * other_real - grad_real * other_imag
                    tl.store(grad_input_ptr + out_input_offset, output_real)
                    if INPUT_COMPLEX:
                        tl.store(grad_input_ptr + out_input_offset + 1, output_imag)
                if STORE_OTHER:
                    output_real = grad_real * input_real + grad_imag * input_imag
                    output_imag = grad_imag * input_real - grad_real * input_imag
                    tl.store(grad_other_ptr + out_other_offset, output_real)
                    if OTHER_COMPLEX:
                        tl.store(grad_other_ptr + out_other_offset + 1, output_imag)
            else:
                mask = logical < n_input
                grad_real = tl.load(grad_output_ptr + grad_offset, mask=mask, other=0.0)
                grad_imag = tl.zeros((BLOCK_SIZE,), tl.float32)
                if GRAD_COMPLEX:
                    grad_imag = tl.load(
                        grad_output_ptr + grad_offset + 1, mask=mask, other=0.0
                    )
                input_real = tl.load(input_ptr + input_offset, mask=mask, other=0.0)
                input_imag = tl.zeros((BLOCK_SIZE,), tl.float32)
                if INPUT_COMPLEX:
                    input_imag = tl.load(
                        input_ptr + input_offset + 1, mask=mask, other=0.0
                    )
                other_real = tl.load(other_ptr + other_offset, mask=mask, other=0.0)
                other_imag = tl.zeros((BLOCK_SIZE,), tl.float32)
                if OTHER_COMPLEX:
                    other_imag = tl.load(
                        other_ptr + other_offset + 1, mask=mask, other=0.0
                    )

                if STORE_INPUT:
                    output_real = grad_real * other_real + grad_imag * other_imag
                    output_imag = grad_imag * other_real - grad_real * other_imag
                    tl.store(grad_input_ptr + out_input_offset, output_real, mask=mask)
                    if INPUT_COMPLEX:
                        tl.store(
                            grad_input_ptr + out_input_offset + 1,
                            output_imag,
                            mask=mask,
                        )
                if STORE_OTHER:
                    output_real = grad_real * input_real + grad_imag * input_imag
                    output_imag = grad_imag * input_real - grad_real * input_imag
                    tl.store(grad_other_ptr + out_other_offset, output_real, mask=mask)
                    if OTHER_COMPLEX:
                        tl.store(
                            grad_other_ptr + out_other_offset + 1,
                            output_imag,
                            mask=mask,
                        )
    else:
        if STORE_INPUT:
            _mul_backward_grad_one(
                pid,
                grad_output_ptr,
                other_ptr,
                grad_input_ptr,
                n_input,
                reduction_input,
                input_shape,
                input_divs,
                grad_input_strides,
                input_fixed_divs,
                input_fixed_sizes,
                input_reduction_divs,
                input_reduction_sizes,
                other_common_strides,
                grad_common_strides,
                GRAD_COMPLEX,
                OTHER_COMPLEX,
                INPUT_COMPLEX,
                ACC_F32,
                BLOCK_REDUCE,
            )
        if STORE_OTHER:
            _mul_backward_grad_one(
                pid,
                grad_output_ptr,
                input_ptr,
                grad_other_ptr,
                n_other,
                reduction_other,
                other_shape,
                other_divs,
                grad_other_strides,
                other_fixed_divs,
                other_fixed_sizes,
                other_reduction_divs,
                other_reduction_sizes,
                input_common_strides,
                grad_common_strides,
                GRAD_COMPLEX,
                INPUT_COMPLEX,
                OTHER_COMPLEX,
                ACC_F32,
                BLOCK_REDUCE,
            )


def _mul_backward_view(tensor):
    if tensor.is_complex():
        view = torch.view_as_real(tensor)  # allow-torch-compute
        return view, tuple(view.stride()[:-1]), True
    return tensor, tuple(tensor.stride()), False


def _mul_backward_shape_divisors(shape):
    divisors = []
    for dim in range(len(shape)):
        divisors.append(volume(shape[dim + 1 :]))
    return tuple(divisors)


def _mul_backward_target_metadata(tensor, common_shape, common_strides):
    """Describe one gradient target relative to the broadcast output space.

    Returns the target shape/divisors, the divisor and size of every
    non-broadcast ("fixed") dimension and of every reduced dimension, plus the
    number of elements summed into each target element.
    """
    pad = len(common_shape) - tensor.ndim
    mapping = (-1,) * pad + tuple(range(tensor.ndim))
    reduction_dims = tuple(
        dim
        for dim, (size, stride) in enumerate(zip(common_shape, common_strides))
        if size > 1 and stride == 0
    )
    reduction_lookup = {dim: index for index, dim in enumerate(reduction_dims)}
    reduction_shape = tuple(common_shape[dim] for dim in reduction_dims) or (1,)
    target_shape = tuple(tensor.shape)
    target_divs = _mul_backward_shape_divisors(target_shape)
    reduction_shape_divs = _mul_backward_shape_divisors(reduction_shape)
    fixed_divs = tuple(
        (
            target_divs[mapping[dim]]
            if dim not in reduction_lookup and mapping[dim] >= 0
            else 1
        )
        for dim in range(len(common_shape))
    )
    fixed_sizes = tuple(
        (
            tensor.shape[mapping[dim]]
            if dim not in reduction_lookup and mapping[dim] >= 0
            else 1
        )
        for dim in range(len(common_shape))
    )
    reduction_divs = tuple(
        reduction_shape_divs[reduction_lookup[dim]] if dim in reduction_lookup else 1
        for dim in range(len(common_shape))
    )
    reduction_sizes = tuple(
        common_shape[dim] if dim in reduction_lookup else 1
        for dim in range(len(common_shape))
    )
    return (
        target_shape,
        target_divs,
        fixed_divs,
        fixed_sizes,
        reduction_divs,
        reduction_sizes,
        volume(reduction_shape),
    )


def _mul_backward_pick_launch(n_elements, element_size):
    """Fixed-grid launch plan for the tiled backward kernel."""
    if n_elements <= 4096:
        return 1024, 4, 4
    if element_size <= 2:
        return 32768, 1, 4
    return 16384, 1, 4


# Compiled launcher cache keyed by dtype/device/layout/pointer alignment;
# incoming tensors are supplied per call.
_MUL_BWD_CONTIG_LAUNCHERS = {}
_MUL_BWD_CONTIG_LAUNCHER_CAP = 256
_NULL_CONTEXT = nullcontext()


def _launch_backward_contig(grad_output, input, other):
    """Both-gradients launch for same-shape contiguous real tensors.

    Skips broadcast/stride bookkeeping: with equal contiguous shapes every
    linear offset is the element index itself, so the tiled kernel needs no
    per-dimension descriptor. Returns the two gradient tensors.
    """
    grad_input = torch.empty_like(input)
    grad_other = torch.empty_like(other)
    n_elements = input.numel()
    if n_elements == 0:
        return grad_input, grad_other
    block_size, num_warps, num_stages = _mul_backward_pick_launch(
        n_elements, input.element_size()
    )
    grid_extent_x = min(triton.cdiv(n_elements, block_size), _GRID_SIZE)
    shape = tuple(input.shape)
    strides = tuple(input.stride())
    device_index = input.device.index
    same_device = device_index == torch_device_fn.current_device()
    scope = _NULL_CONTEXT if same_device else torch_device_fn.device(input.device)
    key = (
        input.dtype,
        device_index,
        n_elements,
        grid_extent_x,
        block_size,
        num_warps,
        num_stages,
        shape,
        strides,
        grad_output.data_ptr() % 16 == 0,
        input.data_ptr() % 16 == 0,
        other.data_ptr() % 16 == 0,
        grad_input.data_ptr() % 16 == 0,
        grad_other.data_ptr() % 16 == 0,
    )
    launcher = _MUL_BWD_CONTIG_LAUNCHERS.get(key)
    if launcher is not None:
        with scope:
            launcher(
                grad_output,
                input,
                other,
                grad_input,
                grad_other,
                n_elements,
                grid_extent_x,
            )
        return grad_input, grad_other
    even = n_elements % block_size == 0
    with scope:
        compiled, _ = _mul_backward_kernel[(grid_extent_x,)](
            grad_output,
            input,
            other,
            grad_input,
            grad_other,
            n_elements,
            n_elements,
            1,
            1,
            grid_extent_x,
            common_shape=shape,
            input_common_strides=strides,
            other_common_strides=strides,
            grad_common_strides=strides,
            grad_input_common_strides=strides,
            grad_other_common_strides=strides,
            input_shape=shape,
            input_divs=(),
            grad_input_strides=strides,
            input_fixed_divs=(),
            input_fixed_sizes=(),
            input_reduction_divs=(),
            input_reduction_sizes=(),
            other_shape=shape,
            other_divs=(),
            grad_other_strides=strides,
            other_fixed_divs=(),
            other_fixed_sizes=(),
            other_reduction_divs=(),
            other_reduction_sizes=(),
            GRAD_COMPLEX=False,
            INPUT_COMPLEX=False,
            OTHER_COMPLEX=False,
            STORE_INPUT=True,
            STORE_OTHER=True,
            TILED=True,
            CONTIG=True,
            EVEN=even,
            BLOCK_SIZE=block_size,
            BLOCK_REDUCE=256,
            ACC_F32=False,
            GRID_SIZE=grid_extent_x,
            NS=num_stages,
            num_warps=num_warps,
        )
    runner = compiled[(grid_extent_x, 1, 1)]

    def launcher(
        grad_output,
        input,
        other,
        grad_input,
        grad_other,
        n_elements,
        grid_extent_x,
    ):
        runner(
            grad_output,
            input,
            other,
            grad_input,
            grad_other,
            n_elements,
            n_elements,
            1,
            1,
            grid_extent_x,
            shape,
            strides,
            strides,
            strides,
            strides,
            strides,
            shape,
            (),
            strides,
            (),
            (),
            (),
            (),
            shape,
            (),
            strides,
            (),
            (),
            (),
            (),
            False,
            False,
            False,
            True,
            True,
            True,
            True,
            even,
            block_size,
            256,
            False,
            grid_extent_x,
            num_stages,
        )

    if len(_MUL_BWD_CONTIG_LAUNCHERS) >= _MUL_BWD_CONTIG_LAUNCHER_CAP:
        _MUL_BWD_CONTIG_LAUNCHERS.pop(next(iter(_MUL_BWD_CONTIG_LAUNCHERS)))
    _MUL_BWD_CONTIG_LAUNCHERS[key] = launcher
    return grad_input, grad_other


def mul_backward(
    grad_output,
    input,
    other,
    grad_input_mask=(True, True),
):
    """Compute both tensor-input gradients with one fused Triton launch."""
    logger.debug("GEMS_ENFLAME_GCU400 MUL_BACKWARD")
    if not (input.device == other.device == grad_output.device):
        raise RuntimeError("mul_backward tensors must share one device")
    if len(grad_input_mask) != 2:
        raise ValueError("grad_input_mask must contain two booleans")
    needs_input, needs_other = grad_input_mask
    if not needs_input and not needs_other:
        return None, None

    if (
        needs_input
        and needs_other
        and input.shape == other.shape == grad_output.shape
        and input.dtype == other.dtype == grad_output.dtype
        and input.is_contiguous()
        and other.is_contiguous()
        and grad_output.is_contiguous()
        and not input.is_complex()
    ):
        return _launch_backward_contig(grad_output, input, other)

    common_shape = _broadcast_shape(input, other)
    if tuple(grad_output.shape) != common_shape:
        raise RuntimeError(
            f"grad_output shape {tuple(grad_output.shape)} does not match {common_shape}"
        )

    grad_input = torch.empty_like(input, memory_format=torch.preserve_format)
    grad_other = torch.empty_like(other, memory_format=torch.preserve_format)
    if input.numel() == 0 or other.numel() == 0:
        return (
            grad_input if needs_input else None,
            grad_other if needs_other else None,
        )

    input_view, input_strides, input_complex = _mul_backward_view(input)
    other_view, other_strides, other_complex = _mul_backward_view(other)
    grad_view, grad_strides, grad_complex = _mul_backward_view(grad_output)
    grad_input_view, grad_input_strides, _ = _mul_backward_view(grad_input)
    grad_other_view, grad_other_strides, _ = _mul_backward_view(grad_other)
    input_common_strides = _broadcasted_stride(
        tuple(input.shape), input_strides, common_shape
    )
    other_common_strides = _broadcasted_stride(
        tuple(other.shape), other_strides, common_shape
    )
    input_meta = _mul_backward_target_metadata(
        input, common_shape, input_common_strides
    )
    other_meta = _mul_backward_target_metadata(
        other, common_shape, other_common_strides
    )

    kernel_shape = common_shape or (1,)
    kernel_input_strides = input_common_strides or (0,)
    kernel_other_strides = other_common_strides or (0,)
    kernel_grad_strides = grad_strides or (0,)
    kernel_grad_input_strides = grad_input_strides or (0,)
    kernel_grad_other_strides = grad_other_strides or (0,)
    # The tiled path needs both inputs to already have the output shape; every
    # other layout goes through the per-target reduce path.
    tiled = tuple(input.shape) == common_shape and tuple(other.shape) == common_shape
    contig = (
        tiled
        and not grad_complex
        and not input_complex
        and not other_complex
        and grad_view.is_contiguous()
        and input_view.is_contiguous()
        and other_view.is_contiguous()
        and grad_input_view.is_contiguous()
        and grad_other_view.is_contiguous()
    )
    block_reduce = 256
    # Only the reduce path accumulates. Low-precision targets keep the product
    # in the input dtype (aten rounds it there before summing) and accumulate
    # in fp32, which is what the reference does for fp16/bfloat16 reductions.
    acc_f32 = grad_view.dtype in (torch.float16, torch.bfloat16)
    max_elements = max(input.numel(), other.numel())
    if tiled:
        block_size, num_warps, num_stages = _mul_backward_pick_launch(
            input.numel(), input.element_size()
        )
        grid_extent_x = min(triton.cdiv(input.numel(), block_size), _GRID_SIZE)
        grid = (grid_extent_x,)
        launch_extra = {"num_warps": num_warps}
    else:
        block_size = 256
        # The device caps grid.x at 65535, so fold any larger program count
        # into the y dimension; the kernel flattens both back into one id.
        grid_extent_x = min(max_elements, 65535)
        grid = (grid_extent_x, triton.cdiv(max_elements, grid_extent_x))
        num_stages = 1
        launch_extra = {}
    with torch_device_fn.device(input.device):
        _mul_backward_kernel[grid](
            grad_view,
            input_view,
            other_view,
            grad_input_view,
            grad_other_view,
            input.numel(),
            other.numel(),
            input_meta[6],
            other_meta[6],
            grid_extent_x,
            common_shape=kernel_shape,
            input_common_strides=kernel_input_strides,
            other_common_strides=kernel_other_strides,
            grad_common_strides=kernel_grad_strides,
            grad_input_common_strides=kernel_grad_input_strides,
            grad_other_common_strides=kernel_grad_other_strides,
            input_shape=input_meta[0],
            input_divs=input_meta[1],
            grad_input_strides=grad_input_strides,
            input_fixed_divs=input_meta[2],
            input_fixed_sizes=input_meta[3],
            input_reduction_divs=input_meta[4],
            input_reduction_sizes=input_meta[5],
            other_shape=other_meta[0],
            other_divs=other_meta[1],
            grad_other_strides=grad_other_strides,
            other_fixed_divs=other_meta[2],
            other_fixed_sizes=other_meta[3],
            other_reduction_divs=other_meta[4],
            other_reduction_sizes=other_meta[5],
            GRAD_COMPLEX=grad_complex,
            INPUT_COMPLEX=input_complex,
            OTHER_COMPLEX=other_complex,
            STORE_INPUT=needs_input,
            STORE_OTHER=needs_other,
            TILED=tiled,
            CONTIG=contig,
            EVEN=False,
            BLOCK_SIZE=block_size,
            BLOCK_REDUCE=block_reduce,
            ACC_F32=acc_f32,
            GRID_SIZE=grid_extent_x,
            NS=num_stages,
            **launch_extra,
        )
    return (
        grad_input if needs_input else None,
        grad_other if needs_other else None,
    )


class MulFunction(torch.autograd.Function):
    """Autograd bridge so ``torch.autograd.grad`` reaches the fused kernel."""

    @staticmethod
    def forward(ctx, input, other):
        ctx.save_for_backward(input, other)
        return _mul_forward(input, other)

    @staticmethod
    def backward(ctx, grad_output):
        input, other = ctx.saved_tensors
        return mul_backward(
            grad_output,
            input,
            other,
            ctx.needs_input_grad,
        )


def mul(A, B, *, out=None):
    logger.debug("GEMS_ENFLAME_GCU400 MUL")
    # Autograd-tracked calls go through MulFunction so the backward pass runs
    # the fused Triton kernel above instead of the generic decomposition.
    if (
        out is None
        and torch.is_grad_enabled()
        and isinstance(A, torch.Tensor)
        and isinstance(B, torch.Tensor)
        and (A.requires_grad or B.requires_grad)
    ):
        return MulFunction.apply(A, B)
    return _mul_forward(A, B, out=out)


def _mul_forward(A, B, *, out=None):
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
    logger.debug("GEMS_ENFLAME_GCU400 MUL_")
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
