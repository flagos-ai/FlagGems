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

import functools
import logging
import math
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

from flag_gems.ops.prod import linear_offset
from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils import get_device_properties, libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.reduction_helpers import (
    accumulation_dtype,
    contiguous_cast,
    copy_to,
    normalize_dims,
    prepare_out,
    reduction_dtype,
)

# Capture the original NPU kernel before registering cumsum. BiSheng's
# hfusion.cumsum cannot lower FP64, including the out and in-place variants.
_NPU_CUMSUM = None
if (
    device.name == "npu"
    and hasattr(torch.library, "get_kernel")
    and torch._C._dispatch_has_kernel_for_dispatch_key(
        "aten::cumsum", device.dispatch_key
    )
):
    _NPU_CUMSUM = torch.library.get_kernel(
        torch.ops.aten.cumsum.default, device.dispatch_key
    )
    _NPU_KEYSET = torch._C.DispatchKeySet(
        getattr(torch._C.DispatchKey, device.dispatch_key)
    )

# GCU300 is the only Enflame target without native INT64 copy support.
_GCU300 = device.name == "gcu" and not device.support_int64
_NVIDIA_SCAN = device.vendor_name == "nvidia"
_DIRECT_SCAN_LAYOUTS = device.name == "musa" or _NVIDIA_SCAN
device = device.name
logger = logging.getLogger(__name__)
_ROW_SCAN_TILE_LIMIT = 16384


@functools.lru_cache
def get_num_sms(idx: int) -> int:
    return get_device_properties(idx).multi_processor_count


@libentry()
@triton.jit(do_not_specialize=["n_elements", "part_num"])
def scan_part_sum_kernel(
    inp,
    out,
    partial_sum,
    n_elements,
    part_num,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements

    inp_ptrs = inp + offset
    inp_vals = tl.load(inp_ptrs, mask=mask, other=0)
    inp_dtype: tl.constexpr = inp.dtype.element_ty
    if inp_dtype.is_bf16() or inp_dtype.is_fp16():
        acc_dtype: tl.constexpr = tl.float32
    elif inp_dtype.is_int():
        acc_dtype: tl.constexpr = tl.int64
    else:
        acc_dtype: tl.constexpr = inp_dtype
    inp_vals = inp_vals.to(acc_dtype)
    result = tl.cumsum(inp_vals, axis=0)

    part_sum_via_sum = tl.sum(inp_vals)

    out_ptrs = out + offset
    tl.store(out_ptrs, result, mask=mask)

    if partial_sum is not None:
        partial_sum_ptrs = partial_sum + pid
        tl.store(partial_sum_ptrs, part_sum_via_sum)


@libentry()
@triton.jit(do_not_specialize=["n_elements", "part_num"])
def add_base_sum_kernel(
    out,
    partial_sum,
    n_elements,
    part_num,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements

    out_ptrs = out + offset
    out_vals = tl.load(out_ptrs, mask=mask)

    if pid > 0:
        partial_sum_ptrs = partial_sum + pid - 1
        last_part_sum_via_sum = tl.load(partial_sum_ptrs)

        final_vals = out_vals + last_part_sum_via_sum
        tl.store(out_ptrs, final_vals.to(out_vals.dtype), mask=mask)


@libentry()
@triton.jit(do_not_specialize=["part_num"])
def scan_part_sum_abc_kernel(
    inp,
    out,
    partial_sum,
    B,
    C,
    part_num,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    pid_a = pid // (part_num * C)
    pid_b = (pid // C) % part_num
    pid_c = pid % C

    a_idx = pid_a
    b_idx = pid_b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    c_idx = pid_c

    offset = a_idx * B * C + b_idx * C + c_idx
    base_part_offset = a_idx * part_num * C + c_idx
    part_offset = base_part_offset + pid_b * C

    mask = b_idx < B
    inp_ptrs = inp + offset
    inp_vals = tl.load(inp_ptrs, mask=mask, other=0)
    inp_dtype: tl.constexpr = inp.dtype.element_ty
    if inp_dtype.is_bf16() or inp_dtype.is_fp16():
        acc_dtype: tl.constexpr = tl.float32
    elif inp_dtype.is_int():
        acc_dtype: tl.constexpr = tl.int64
    else:
        acc_dtype: tl.constexpr = inp_dtype
    inp_vals = inp_vals.to(acc_dtype)
    result = tl.cumsum(inp_vals, axis=0)

    part_sum_via_sum = tl.sum(inp_vals)

    out_ptrs = out + offset
    tl.store(out_ptrs, result, mask=mask)

    if partial_sum is not None:
        partial_sum_ptrs = partial_sum + part_offset
        tl.store(partial_sum_ptrs, part_sum_via_sum)


@libentry()
@triton.jit(do_not_specialize=["part_num"])
def add_base_sum_abc_kernel(
    out,
    partial_sum,
    B,
    C,
    part_num,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    pid_a = pid // (part_num * C)
    pid_b = (pid // C) % part_num
    pid_c = pid % C

    a_idx = pid_a
    b_idx = pid_b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    c_idx = pid_c

    base_offset = a_idx * B * C + c_idx
    offset = base_offset + b_idx * C
    base_part_offset = a_idx * part_num * C + c_idx
    last_part_offset = base_part_offset + (pid_b - 1) * C

    mask = b_idx < B
    out_ptrs = out + offset
    out_vals = tl.load(out_ptrs, mask=mask)

    if pid_b > 0:
        partial_sum_ptrs = partial_sum + last_part_offset
        last_part_sum_via_sum = tl.load(partial_sum_ptrs)

        final_vals = out_vals + last_part_sum_via_sum
        tl.store(out_ptrs, final_vals.to(out_vals.dtype), mask=mask)


def scan_then_fan_col(inp, out, n_ele, dtype):
    # TODO(all): tune on target board
    BLOCK_SIZE = 1024
    if n_ele <= 1024 * 4:
        BLOCK_SIZE = triton.next_power_of_2(n_ele)
    part_num = math.ceil(n_ele / BLOCK_SIZE)
    partial_sum = (
        torch.empty(part_num, dtype=dtype, device=inp.device) if part_num > 1 else None
    )

    grid = (part_num,)
    with torch_device_fn.device(inp.device):
        scan_part_sum_kernel[grid](inp, out, partial_sum, n_ele, part_num, BLOCK_SIZE)

    if part_num >= 2:
        scan_then_fan_col(partial_sum, partial_sum, part_num, dtype)
        with torch_device_fn.device(inp.device):
            add_base_sum_kernel[grid](out, partial_sum, n_ele, part_num, BLOCK_SIZE)


def scan_then_fan(inp, out, A, B, C, dtype):
    # TODO(all): tune on target board
    BLOCK_SIZE = 1024
    if B <= 1024 * 4:
        BLOCK_SIZE = triton.next_power_of_2(B)
    part_num = math.ceil(B / BLOCK_SIZE)
    partial_sum = (
        torch.empty(A, part_num, C, dtype=dtype, device=inp.device)
        if part_num > 1
        else None
    )

    grid = (A * part_num * C,)
    with torch_device_fn.device(inp.device):
        scan_part_sum_abc_kernel[grid](
            inp, out, partial_sum, B, C, part_num, BLOCK_SIZE
        )

    if part_num >= 2:
        scan_then_fan(partial_sum, partial_sum, A, part_num, C, dtype)
        with torch_device_fn.device(inp.device):
            add_base_sum_abc_kernel[grid](out, partial_sum, B, C, part_num, BLOCK_SIZE)


@triton.jit
def _gcu_scan_add_words(lo_a, hi_a, lo_b, hi_b):
    # Exact two's-complement addition modulo 2**64. GCU300 does not
    # lower vector i64 addition; the unsigned carry stays in 32-bit ALU.
    lo = (lo_a + lo_b).to(tl.uint32)
    hi = (hi_a + hi_b + (lo < lo_a).to(tl.uint32)).to(tl.uint32)
    return lo, hi


@triton.jit
def _gcu_integer_scan_words(inp, out, ROWS, N, K, BLOCK: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    pid = tl.program_id(0).to(tl.int64)
    step = tl.num_programs(0)
    for row in range(pid, ROWS, step):
        base = (row // K) * N * K + row % K
        carry_lo = tl.full((), 0, tl.uint32)
        carry_hi = tl.full((), 0, tl.uint32)
        for start in range(0, N, BLOCK):
            active = start + lane < N
            # Keep the scalar row/tile base 64-bit. The host bounds the
            # lane offsets (including word reinterpretation) to int32.
            safe_lane = tl.minimum(lane, N - 1 - start).to(tl.int32)
            # K can be the Python constant 1 after specialization.
            offset = safe_lane * tl.cast(K, tl.int32)
            tile_base = base + tl.cast(start, tl.int64) * K
            if inp.dtype.element_ty == tl.int64:
                # The GCU integer storage ABI uses little-endian words.
                ip = inp.to(tl.pointer_type(tl.uint32)) + 2 * tile_base
                lo = tl.load(ip + 2 * offset, active, 0)
                hi = tl.load(ip + 2 * offset + 1, active, 0)
            else:
                value = tl.load(inp + tile_base + offset, active, 0)
                lo = value.to(tl.uint32)
                hi = tl.where(value < 0, 0xFFFFFFFF, 0).to(tl.uint32)
            lo = tl.where(active, lo, 0).to(tl.uint32)
            hi = tl.where(active, hi, 0).to(tl.uint32)
            lo, hi = tl.associative_scan((lo, hi), 0, _gcu_scan_add_words)
            lo, hi = _gcu_scan_add_words(carry_lo, carry_hi, lo, hi)
            if out.dtype.element_ty == tl.int64:
                # Pack bitwise, not by vector int64 addition. One ordinary
                # full-width store owns each result, never two halfword writes.
                packed = lo.to(tl.uint64) | (hi.to(tl.uint64) << 32)
                tl.store(
                    out + tile_base + offset,
                    packed.to(tl.int64, bitcast=True),
                    active,
                )
            else:
                # A narrower integer result is exactly the low modular word.
                tl.store(out + tile_base + offset, lo.to(out.dtype.element_ty), active)
            # Masked tail lanes contribute zero, so the final lane carries
            # the full tile's prefix. Extract it without a wide integer sum.
            carry_lo = tl.sum(tl.where(lane == BLOCK - 1, lo, 0), 0).to(tl.uint32)
            carry_hi = tl.sum(tl.where(lane == BLOCK - 1, hi, 0), 0).to(tl.uint32)


@triton.jit
def _gcu_integer_scan_scalar(inp, out, ROWS, N, K):
    # Very large strides cannot be represented by a vector i32 lane offset.
    # GCU scalar i64 arithmetic is supported; retain exact legal addressing.
    pid = tl.program_id(0).to(tl.int64)
    step = tl.num_programs(0)
    for row in range(pid, ROWS, step):
        base = (row // K) * N * K + row % K
        total = tl.full((), 0, tl.int64)
        for i in range(0, N):
            offset = base + i.to(tl.int64) * K
            total += tl.load(inp + offset).to(tl.int64)
            tl.store(out + offset, total)


def _gcu_scan_wide_integer(inp, out, M, N, K):
    # The cap also covers two-word input addresses. Each program owns
    # complete independent logical scan rows, including cross-tile carry.
    block = 256
    rows = M * K
    grid = (min(rows, 65535),)
    if K > ((1 << 31) - 1) // (2 * block):
        _gcu_integer_scan_scalar[grid](inp, out, rows, N, K, num_warps=1)
    else:
        _gcu_integer_scan_words[grid](inp, out, rows, N, K, BLOCK=block, num_warps=4)


@triton.jit
def _gcu300_cumsum_copy_int64_out(
    src, dst, NUMEL, SHAPE: tl.constexpr, STRIDE: tl.constexpr
):
    pid = tl.program_id(0).to(tl.int64)
    step = tl.num_programs(0)
    # Scalar loads and stores retain the full 64-bit payload and the actual
    # logical destination address. GCU300's vector strided i64 stores can
    # instead lower to a dense write, corrupting the backing tensor.
    for index in range(pid, NUMEL, step):
        offset = linear_offset(index, SHAPE, STRIDE)
        value = tl.load(src + index)
        tl.store(dst + offset, value)


def _gcu300_cumsum_can_copy_int64_out(out, work):
    if (
        out.dtype != torch.int64
        or work.dtype != out.dtype
        or work.device != out.device
        or work.shape != out.shape
        or not work.is_contiguous()
        or work.is_neg()
        or out.is_neg()
        or out.is_contiguous()
        or out.numel() == 0
    ):
        return False
    # Only write a proven non-overlapping strided destination. Size-one
    # dimensions do not affect the proof. Ambiguous/overlapping views retain
    # the existing copy policy instead of introducing concurrent writes.
    span = 1
    for stride, size in sorted(
        (stride, size) for size, stride in zip(out.shape, out.stride()) if size > 1
    ):
        if stride < span:
            return False
        span += (size - 1) * stride
    return True


def _gcu300_cumsum_copy_out(out, work):
    numel = out.numel()
    with torch_device_fn.device(out.device):
        _gcu300_cumsum_copy_int64_out[(min(numel, 65535),)](
            work, out, numel, tuple(out.shape), out.stride(), num_warps=1
        )
    return out


@libentry(cache_binding=_NVIDIA_SCAN)
@triton.jit(
    do_not_specialize=[
        "in_axis_stride",
        "in_outer_stride",
        "out_axis_stride",
        "out_outer_stride",
    ]
)
def _scan_strided_2d(
    inp,
    out,
    N: tl.constexpr,
    in_axis_stride,
    in_outer_stride,
    out_axis_stride,
    out_outer_stride,
    BLOCK_SIZE: tl.constexpr,
    WIDE: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    offset = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    valid = offset < N
    # Clamp inactive lane addresses even for a view on the final storage row.
    safe_offset = tl.minimum(offset, N - 1)
    inp_dtype: tl.constexpr = inp.dtype.element_ty
    if inp_dtype.is_bf16() or inp_dtype.is_fp16():
        acc_dtype: tl.constexpr = tl.float32
    elif inp_dtype.is_int():
        acc_dtype: tl.constexpr = tl.int64
    else:
        acc_dtype: tl.constexpr = inp_dtype
    values = tl.load(
        inp + row * in_outer_stride + safe_offset * in_axis_stride,
        mask=valid,
        other=0,
    ).to(acc_dtype)
    if WIDE:
        wide_prefix = tl.cumsum(values.to(tl.float64), axis=0)
        prefix = wide_prefix.to(tl.float32)
        if inp.dtype.element_ty.is_fp16() or inp.dtype.element_ty.is_bf16():
            # Round inexact FP64 -> FP32 intermediates to odd so narrowing
            # to a half cannot split a tie created by double rounding.
            rounded = prefix.to(tl.float64)
            bits = prefix.to(tl.uint32, bitcast=True)
            above = tl.abs(rounded) > tl.abs(wide_prefix)
            odd = (bits - above.to(tl.uint32)) | 1
            prefix = tl.where(
                (rounded < wide_prefix) | (rounded > wide_prefix),
                odd.to(tl.float32, bitcast=True),
                prefix,
            )
    else:
        prefix = tl.cumsum(values, axis=0)
    tl.store(
        out + row * out_outer_stride + safe_offset * out_axis_stride,
        prefix,
        mask=valid,
    )


@libentry()
@triton.jit
def _scan_column_major(
    inp, out, N: tl.constexpr, C: tl.constexpr, BLOCK_SIZE: tl.constexpr
):
    # Physically contiguous columns with a row-major result. Keep the original
    # specialized address contract instead of the general dynamic-stride math.
    column = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK_SIZE)
    valid = lane < N
    if BLOCK_SIZE != N:
        lane = tl.minimum(lane, N - 1)
    inp_dtype: tl.constexpr = inp.dtype.element_ty
    if inp_dtype.is_bf16() or inp_dtype.is_fp16():
        acc_dtype: tl.constexpr = tl.float32
    elif inp_dtype.is_int():
        acc_dtype: tl.constexpr = tl.int64
    else:
        acc_dtype: tl.constexpr = inp_dtype
    values = tl.load(inp + column * N + lane, mask=valid, other=0.0).to(acc_dtype)
    prefix = tl.cumsum(values, axis=0)
    tl.store(out + lane * C + column, prefix, mask=valid)


# Direct strided stores are useful for small physical transposes. Above the
# measured 32 MiB footprint and with at least 128 B between adjacent stores,
# use a contiguous row scan followed by the shared tiled layout conversion.
_COLUMN_SCATTER_MAX_BYTES = 32 * 1024 * 1024
_COLUMN_SCATTER_STRIDE_BYTES = 128


def cumsum_wrapper(inp, dim=1, dtype=None, out=None):
    if not isinstance(dim, int):
        raise TypeError("scan dim must be an integer")
    # In functional row scans, native input storage is sufficient when the
    # requested result is unchanged floating point or a signed integer widened
    # to int64. The row kernels already accumulate half/bfloat16 in FP32 and
    # signed integers in int64. Do not materialize a wider input first.
    if _DIRECT_SCAN_LAYOUTS and out is None and inp.ndim and not inp.is_neg():
        in_dtype = inp.dtype
        same_float = in_dtype in (torch.float16, torch.bfloat16, torch.float32) and (
            dtype is None or dtype == in_dtype
        )
        int_widen = in_dtype in (torch.int16, torch.int32) and (
            dtype is None or dtype == torch.int64
        )
        if same_float or int_widen:
            shape = inp.shape
            numel = inp.numel()
            result_dtype = torch.int64 if int_widen else in_dtype
            compute_dtype = accumulation_dtype(result_dtype)
            if numel and dim in (-1, inp.ndim - 1) and inp.is_contiguous():
                n = shape[-1]
                input_device = inp.device
                if _NVIDIA_SCAN:
                    result = torch.empty_like(
                        inp, dtype=result_dtype, memory_format=torch.contiguous_format
                    )
                else:
                    result = torch.empty(shape, dtype=result_dtype, device=input_device)
                if _NVIDIA_SCAN and numel // n > (1 << 31) - 1:
                    # Grid x is signed 32-bit. Split only between whole rows.
                    max_rows = (1 << 31) - 1
                    with torch_device_fn.device(input_device):
                        for src_rows, dst_rows in zip(
                            inp.view(-1, n).split(max_rows),
                            result.view(-1, n).split(max_rows),
                        ):
                            reduce_then_scan_row(
                                src_rows, dst_rows, src_rows.shape[0], n, compute_dtype
                            )
                    return result
                if torch_device_fn.current_device() == input_device.index:
                    reduce_then_scan_row(inp, result, numel // n, n, compute_dtype)
                    return result
                with torch_device_fn.device(input_device):
                    reduce_then_scan_row(inp, result, numel // n, n, compute_dtype)
                    return result
            if numel and inp.ndim == 2 and -2 <= dim < 2:
                axis = dim % 2
                n, rows = shape[axis], shape[1 - axis]
                strides = inp.stride()
                # Last-axis positive-stride views obey the existing single-row
                # tile limit. Column-major input uses the existing smaller
                # transposed scan limit. Each program owns independent
                # output prefixes and never writes into the input storage.
                row_view = (
                    axis == 1
                    and 0 < strides[0]
                    and 0 < strides[1]
                    and n <= (4096 if _NVIDIA_SCAN else _ROW_SCAN_TILE_LIMIT)
                )
                column_major = (
                    axis == 0
                    and same_float
                    and strides == (1, shape[0])
                    and n > 1
                    and rows > 1
                )
                column_view = column_major and n <= 4096
                wide_scatter = (
                    column_major
                    and numel * inp.element_size() > _COLUMN_SCATTER_MAX_BYTES
                    and rows * inp.element_size() >= _COLUMN_SCATTER_STRIDE_BYTES
                    # The registered transpose provider is tiled 32x32.
                    # Bound even padded tile offsets to its int32 ABI.
                    and numel + 31 * (rows + n) <= (1 << 31) - 1
                )
                if (
                    not _NVIDIA_SCAN
                    and column_major
                    and (n > 4096 or wide_scatter)
                    and rows <= (1 << 31) - 1
                ):
                    # A physical column occupies a contiguous row in the
                    # transposed view, including a nonzero storage offset.
                    # Reuse the bounded row scan and its wide block carries;
                    # only the final layout conversion is materialized.
                    transposed = inp.transpose(0, 1)
                    transposed_result = torch.empty(
                        transposed.shape, dtype=result_dtype, device=inp.device
                    )
                    with torch_device_fn.device(inp.device):
                        reduce_then_scan_row(
                            transposed, transposed_result, rows, n, compute_dtype
                        )
                        if wide_scatter:
                            from flag_gems import transpose_copy

                            return transpose_copy(transposed_result, 0, 1)
                        result = torch.empty(
                            shape, dtype=result_dtype, device=inp.device
                        )
                        return copy_to(result, transposed_result.transpose(0, 1))
                if not _NVIDIA_SCAN and column_view and numel <= (1 << 31) - 1:
                    result = torch.empty(shape, dtype=result_dtype, device=inp.device)
                    tile = triton.next_power_of_2(n)
                    with torch_device_fn.device(inp.device):
                        _scan_column_major[(rows,)](
                            inp,
                            result,
                            n,
                            rows,
                            tile,
                            num_warps=8 if tile > 2048 else 4,
                        )
                    return result
                if rows <= (1 << 31) - 1 and (row_view or column_view):
                    # A dense column scan can store a contiguous row instead
                    # of scattering across the full tensor, then transpose once.
                    if wide_scatter:
                        result = torch.empty(
                            (rows, n), dtype=result_dtype, device=inp.device
                        )
                    elif _NVIDIA_SCAN:
                        result = torch.empty_like(
                            inp,
                            dtype=result_dtype,
                            memory_format=torch.contiguous_format,
                        )
                    else:
                        result = torch.empty(
                            shape, dtype=result_dtype, device=inp.device
                        )
                    dst_axis = 1 if wide_scatter else axis
                    tile = triton.next_power_of_2(n)
                    guard = (
                        nullcontext()
                        if _NVIDIA_SCAN
                        and torch_device_fn.current_device() == inp.device.index
                        else torch_device_fn.device(inp.device)
                    )
                    with guard:
                        # Direct loads can change CUDA scan order. Accumulate
                        # floating inputs in FP64 before rounding the output.
                        _scan_strided_2d[(rows,)](
                            inp,
                            result,
                            n,
                            strides[axis],
                            strides[1 - axis],
                            result.stride(dst_axis),
                            result.stride(1 - dst_axis),
                            tile,
                            WIDE=_NVIDIA_SCAN and same_float,
                            num_warps=8 if tile > 2048 else 4,
                        )
                        if wide_scatter:
                            from flag_gems import transpose_copy

                            return transpose_copy(result, 0, 1)
                    return result
    dims = normalize_dims(inp, dim)
    original_shape = inp.shape
    if dtype is None and out is not None:
        dtype = out.dtype
    dtype = reduction_dtype(inp, dtype)
    if dtype == torch.bool and inp.ndim > 0 and inp.numel() > 0:
        raise RuntimeError("cumsum is not implemented for nonempty bool outputs")
    if out is not None and (out.dtype != dtype or out.device != inp.device):
        raise RuntimeError("cumsum out must match the requested dtype and input device")
    if _NPU_CUMSUM is not None and dtype == torch.float64 and inp.device.type == "npu":
        result = _NPU_CUMSUM.call_boxed(
            _NPU_KEYSET, inp, dims[0] if dims else 0, dtype=dtype
        )
        if result.dtype != dtype:
            raise RuntimeError(
                "Ascend cumsum did not preserve the requested FP64 dtype"
            )
        if out is None:
            return result
        return copy_to(prepare_out(out, original_shape, dtype, inp.device), result)
    if device == "musa" and out is None:
        # Every existing integer scan widens its loaded values to int64
        # before accumulation, so this conversion is exact without a copy.
        loaded_widening = (
            inp.dtype == torch.int32 and dtype == torch.int64 and inp.is_contiguous()
        )
    else:
        loaded_widening = False
    # GCU's direct packed i16/i8-to-i64 extension is not linkable on
    # GCU300. Materialize a lossless i32 input and let the existing scan
    # kernels widen i32 to i64 before accumulation. For explicitly narrow
    # outputs first apply the requested ATen conversion, then widen it.
    gcu_narrow = device == "gcu" and dtype in (
        torch.bool,
        torch.int8,
        torch.uint8,
        torch.int16,
    )
    if gcu_narrow:
        # Signed/unsigned integer narrowing is modular. Split i64-to-narrow
        # through i32 as well, but never do that for a boolean conversion.
        if inp.dtype == torch.int64 and dtype != torch.bool:
            inp = contiguous_cast(inp, torch.int32)
        inp = contiguous_cast(contiguous_cast(inp, dtype), torch.int32)
        loaded_widening = True
    elif (
        device == "gcu"
        and dtype == torch.int64
        and inp.dtype
        in (
            torch.bool,
            torch.int8,
            torch.uint8,
            torch.int16,
            torch.int32,
        )
    ):
        inp = contiguous_cast(inp, torch.int32)
        loaded_widening = True
    if not loaded_widening:
        inp = contiguous_cast(inp, dtype)
    if inp.ndim == 0:
        inp = inp.reshape(1)
        dim = 0
    else:
        dim = dims[0]
    M = math.prod(inp.shape[:dim])
    N = inp.shape[dim]
    K = math.prod(inp.shape[dim + 1 :])
    compute_dtype = torch.int64 if gcu_narrow else accumulation_dtype(dtype)
    # Column scan materializes block-local prefixes before adding the carry.
    # Keep these prefixes wide until they are final; half intermediates may
    # overflow even when adding the preceding block yields a finite result.
    work_dtype = compute_dtype if K > 1 and N > 4096 else dtype
    if gcu_narrow:
        # All signed/unsigned narrow integer sums are modular in their output
        # dtype. Keeping prefixes at least i32 until the final narrowing
        # avoids the inverse unsupported packed i64-to-narrow conversion.
        # (Nonempty non-scalar bool results were rejected above.)
        work_dtype = torch.int32
    direct = (
        out is not None
        and out.is_contiguous()
        and out.dtype == work_dtype
        and (
            # One program reads the complete row before writing its prefix.
            (out is inp and K == 1 and N <= _ROW_SCAN_TILE_LIMIT)
            or not torch._C._is_alias_of(inp, out)
        )
    )
    if direct:
        work = prepare_out(out, original_shape, dtype, inp.device)
    else:
        work = torch.empty(original_shape, dtype=work_dtype, device=inp.device)
    if inp.numel():
        with torch_device_fn.device(inp.device):
            if (
                device == "gcu"
                and dtype
                in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
                and (K > 1 or N > _ROW_SCAN_TILE_LIMIT)
            ):
                _gcu_scan_wide_integer(inp, work, M, N, K)
            elif K == 1:
                reduce_then_scan_row(inp, work, M, N, compute_dtype)
            else:
                scan_then_fan(inp, work, M, N, K, compute_dtype)
    if out is not None:
        if work is not out:
            prepare_out(out, original_shape, dtype, inp.device)
            if _GCU300 and _gcu300_cumsum_can_copy_int64_out(out, work):
                _gcu300_cumsum_copy_out(out, work)
            else:
                copy_to(out, work)
        return out
    if work.dtype != dtype:
        return copy_to(
            torch.empty(original_shape, dtype=dtype, device=inp.device), work
        )
    return work


def reduce_then_scan_row(x, out, M, N, compute_dtype):
    if N <= _ROW_SCAN_TILE_LIMIT:
        TILE_SIZE = triton.next_power_of_2(N)
        num_warps = 8 if TILE_SIZE > 2048 else 4
        reduce_then_scan_root_scan_kernel_row[(M, 1, 1)](
            x, out, N, TILE_SIZE, num_warps=num_warps
        )
        return out

    TILE_SIZE = min(4096, triton.next_power_of_2(N))
    num_warps = 8 if TILE_SIZE > 2048 else 4
    num_tiles = triton.cdiv(N, TILE_SIZE)
    max_ctas = get_num_sms(x.device.index) * 4
    num_ctas = min(num_tiles, max_ctas)
    ROOT_SCAN_TILE_SIZE = triton.next_power_of_2(num_ctas)
    tiles_per_cta = triton.cdiv(num_tiles, num_ctas)
    block_sums = torch.empty(
        (
            M,
            num_ctas,
        ),
        dtype=compute_dtype,
        device=x.device,
    )
    block_inclusive_prefix = torch.empty(
        (
            M,
            num_ctas,
        ),
        dtype=compute_dtype,
        device=x.device,
    )

    # 3-kernel implementation
    reduce_then_scan_block_sum_kernel_row[(M, num_ctas, 1)](
        x, block_sums, N, tiles_per_cta, TILE_SIZE, num_warps=num_warps
    )
    reduce_then_scan_root_scan_kernel_row[(M, 1, 1)](
        block_sums,
        block_inclusive_prefix,
        num_ctas,
        ROOT_SCAN_TILE_SIZE,
        num_warps=num_warps,
    )
    reduce_then_scan_block_scan_kernel_row[(M, num_ctas, 1)](
        x,
        block_inclusive_prefix,
        out,
        N,
        num_ctas,
        tiles_per_cta,
        TILE_SIZE,
        num_warps=num_warps,
    )
    return out


@triton.jit
def reduce_then_scan_block_sum_kernel_row(
    in_ptr,
    block_sum_ptr,
    N,
    tiles_per_cta,
    TILE_SIZE: tl.constexpr,
):
    """The same kernel as the block sum in parallel reduce"""
    pid_n = tl.program_id(1).to(tl.int64)
    pid_m = tl.program_id(0).to(tl.int64)
    num_programs_n = tl.num_programs(1)
    block_offset = pid_n * (tiles_per_cta * TILE_SIZE)
    block_end = min(block_offset + tiles_per_cta * TILE_SIZE, N)

    inp_dtype: tl.constexpr = in_ptr.type.element_ty
    if inp_dtype.is_bf16() or inp_dtype.is_fp16():
        acc_dtype: tl.constexpr = tl.float32
    elif inp_dtype.is_int():
        acc_dtype: tl.constexpr = tl.int64
    else:
        acc_dtype: tl.constexpr = inp_dtype
    acc = tl.zeros((TILE_SIZE,), dtype=acc_dtype)
    for start in range(block_offset, block_end, TILE_SIZE):
        offsets = start + tl.arange(0, TILE_SIZE)
        x = tl.load(in_ptr + pid_m * N + offsets, mask=offsets < N, other=0).to(
            acc_dtype
        )
        acc += x
    block_sum = tl.sum(acc, 0)
    tl.store(
        block_sum_ptr + pid_m * num_programs_n + pid_n, block_sum, cache_modifier=".cg"
    )


@triton.jit
def reduce_then_scan_root_scan_kernel_row(in_ptr, out_ptr, N, TILE_SIZE: tl.constexpr):
    """Almost The same kernel as the persistent scan kernel"""
    pid = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, TILE_SIZE)
    mask = offsets < N
    inp_dtype: tl.constexpr = in_ptr.type.element_ty
    if inp_dtype.is_bf16() or inp_dtype.is_fp16():
        acc_dtype: tl.constexpr = tl.float32
    elif inp_dtype.is_int():
        acc_dtype: tl.constexpr = tl.int64
    else:
        acc_dtype: tl.constexpr = inp_dtype
    x = tl.load(in_ptr + pid * N + offsets, mask=mask, other=0).to(acc_dtype)
    out = tl.cumsum(x, 0)
    tl.store(out_ptr + pid * N + offsets, out, mask=mask)


@triton.jit
def reduce_then_scan_block_scan_kernel_row(
    in_ptr,
    previous_sum_ptr,
    out_ptr,
    N,
    num_tiles_n,
    tiles_per_cta,
    TILE_SIZE: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    block_offset = pid_n * (tiles_per_cta * TILE_SIZE)
    block_end = min(block_offset + tiles_per_cta * TILE_SIZE, N)
    inp_dtype: tl.constexpr = in_ptr.type.element_ty
    if inp_dtype.is_bf16() or inp_dtype.is_fp16():
        acc_dtype: tl.constexpr = tl.float32
    elif inp_dtype.is_int():
        acc_dtype: tl.constexpr = tl.int64
    else:
        acc_dtype: tl.constexpr = inp_dtype

    prefix = tl.load(
        previous_sum_ptr + pid_m * num_tiles_n + pid_n - 1, mask=pid_n > 0, other=0
    ).to(acc_dtype)
    for start in range(block_offset, block_end, TILE_SIZE):
        offsets = start + tl.arange(0, TILE_SIZE)
        mask = offsets < N
        x = tl.load(in_ptr + pid_m * N + offsets, mask=mask, other=0).to(acc_dtype)
        tile_scan = prefix + tl.cumsum(x, 0)
        prefix += tl.sum(x, 0)
        tl.store(
            out_ptr + pid_m * N + offsets, tile_scan, mask=mask, cache_modifier=".cg"
        )


def cumsum(inp, dim=1, *, dtype=None):
    logger.debug("GEMS CUMSUM")
    # Route differentiable inputs through the autograd bridge so the Triton
    # reverse-scan kernel is reachable from ``flag_gems.cumsum``; ATen has no
    # ``aten::cumsum_backward`` schema. When the dispatcher calls this under the
    # Autograd key (``torch.cumsum``), grad mode is already disabled, so ATen's
    # own ``CumsumBackward0`` keeps owning that path.
    if (
        torch.is_grad_enabled()
        and isinstance(inp, torch.Tensor)
        and inp.requires_grad
        and inp.is_floating_point()
    ):
        from flag_gems.ops.cumsum_backward import CumsumFunction

        return CumsumFunction.apply(inp, dim, dtype)
    return cumsum_wrapper(inp, dim, dtype)


def cumsum_out(inp, dim=1, *, dtype=None, out):
    logger.debug("GEMS CUMSUM_OUT")
    return cumsum_wrapper(inp, dim, dtype, out)


@libentry()
@triton.jit(do_not_specialize=["K"])
def normed_cumsum_kernel(inp, out, K, BLOCK: tl.constexpr):
    row_start = ext.program_id(0) * K
    row_off = tl.arange(0, BLOCK)
    x = tl.load(inp + row_start + row_off, mask=row_off < K, other=0)
    if x.dtype.is_fp16():
        x = x.to(tl.float32)
    y_sum = tl.sum(x, 0)
    y = tl.cumsum(x, 0)
    y = y / y_sum
    tl.store(out + row_start + row_off, y, mask=row_off < K)


@libentry()
@triton.jit(
    do_not_specialize=[
        "r",
        "t",
        "R",
        "K",
        "r_stride",
        "out_r_stride",
    ]
)
def block_cumsum_kernel(
    inp,
    out,
    sums,
    r,
    t,
    R,
    K,
    r_stride,
    k_stride,
    out_r_stride,
    out_k_stride,
    OUTPUT_SUMS: tl.constexpr,
    NORMALIZE: tl.constexpr,
    HAS_OUT_LAYOUT: tl.constexpr,
    TILE: tl.constexpr,
):
    # One CTA processes a (r, t*tile) chunk
    # rows = [ grid.y, grid.y + r )
    # cols = [ grid.x * t * tile, (grid.x + 1) * t * tile )
    gridx = ext.program_id(0).to(tl.int64)
    gridy = ext.program_id(1).to(tl.int64)
    n_chunks = ext.num_programs(0)

    for row in range(gridy * r, min((gridy + 1) * r, R)):
        curr_cumsum = tl.zeros((1,), tl.float32)
        row_offset = row * r_stride
        cols = gridx * t * TILE + tl.arange(0, TILE)
        for ti in range(0, t):
            cols_offset = cols * k_stride
            x = tl.load(inp + row_offset + cols_offset, mask=cols < K, other=0)
            if x.dtype.is_fp16() | x.dtype.is_bf16():
                x = x.to(tl.float32)
            tile_sum = tl.sum(x, 0)[None]
            tile_cumsum = tl.cumsum(x, 0) + curr_cumsum
            curr_cumsum += tile_sum
            if HAS_OUT_LAYOUT:
                cols_offset = cols * out_k_stride
                row_offset = row * out_r_stride
            tl.store(out + row_offset + cols_offset, tile_cumsum, mask=cols < K)
            if OUTPUT_SUMS:
                tl.store(sums + row * n_chunks + gridx[None], curr_cumsum)
            cols += TILE
        if NORMALIZE:
            cols = gridx * t * TILE + tl.arange(0, TILE)
            for _ in range(0, t):
                cols_offset = cols * k_stride
                if HAS_OUT_LAYOUT:
                    cols_offset = cols * out_k_stride
                    row_offset = row * out_r_stride
                x = tl.load(out + row_offset + cols_offset, mask=cols < K, other=0)
                if x.dtype.is_fp16() | x.dtype.is_bf16():
                    x = x.to(tl.float32)
                x = x / curr_cumsum
                tl.store(out + row_offset + cols_offset, x, mask=cols < K)
                cols += TILE


@libentry()
@triton.jit(
    do_not_specialize=[
        "r",
        "t",
        "R",
        "K",
        "r_stride",
        "out_r_stride",
    ]
)
def block_update_kernel(
    inp,
    base,
    rscale_ptr,
    out,
    r,
    t,
    R,
    K,
    r_stride,
    k_stride,
    out_r_stride,
    out_k_stride,
    rscale_stride,
    HAS_OUT_LAYOUT: tl.constexpr,
    TILE: tl.constexpr,
):
    # One CTA processes a (r, t*tile) chunk
    # rows = [ grid.y, grid.y + r )
    # cols = [ grid.x * t * tile, (grid.x + 1) * t * tile )
    gridx = ext.program_id(0).to(tl.int64)
    gridy = ext.program_id(1).to(tl.int64)
    n_gridx = ext.num_programs(1)

    base += gridy * n_gridx + gridx
    rscale_ptr += gridy * rscale_stride

    for row in range(gridy, min(gridy + r, R)):
        d = tl.load(base)
        rscale = tl.load(rscale_ptr)
        base += gridx
        rscale_ptr += rscale_stride
        row_offset = row * r_stride
        cols = gridx * t * TILE + tl.arange(0, TILE)
        for _ in range(0, t):
            cols_offset = cols * k_stride
            x = tl.load(inp + row_offset + cols_offset, mask=cols < K, other=0)
            x += d
            x /= rscale
            if HAS_OUT_LAYOUT:
                cols_offset = cols * out_k_stride
                row_offset = row * out_r_stride
            tl.store(out + row_offset + cols_offset, x, mask=cols < K)
            cols += TILE


GRID_Y_LIMIT = 65535


def normed_cumsum(inp, dim=-1):
    logger.debug("GEMS NORMED_CUMSUM")
    assert inp.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    dim = dim % inp.ndim
    N = inp.numel()
    K = inp.size(dim)
    # inp = inp.contiguous()
    # First and last dims are easier to handle, but transpose the middle dim to the last
    ranked_dims = sorted(range(inp.ndim), key=lambda i: inp.stride(i), reverse=True)
    is_mid_dim = dim not in (ranked_dims[0], ranked_dims[-1])
    if is_mid_dim:
        inp = inp.transpose(dim, -1).contiguous()
        dim = -1
    out = torch.empty_like(inp)
    with torch_device_fn.device(inp.device.index):
        # Pass one, scan a (batch, n_tiles * TILE) sized block within each cta
        num_sms = get_device_properties(device).multi_processor_count
        TILE = 2048
        # Each row is split into n_chunks of chunks where each chunk is compised of
        # n_tiles of tiles. Different chunks are assigned to different ctas.
        n_rows = N // K
        n_chunks = min(triton.cdiv(num_sms, n_rows), triton.cdiv(K, TILE))
        n_tiles = triton.cdiv(triton.cdiv(K, TILE), n_chunks)
        k_stride = inp.stride(dim)
        r_stride = inp.size(dim) if k_stride == 1 else 1
        if n_rows > GRID_Y_LIMIT:
            batch = triton.cdiv(n_rows, GRID_Y_LIMIT)
            n_batch = triton.cdiv(n_rows, batch)
        else:
            batch = 1
            n_batch = n_rows

        grid = (n_chunks, n_batch)
        if n_chunks == 1:
            block_cumsum_kernel[grid](
                inp,
                out,
                0,
                batch,
                n_tiles,
                n_rows,
                K,
                r_stride,
                k_stride,
                r_stride,
                k_stride,
                OUTPUT_SUMS=False,
                NORMALIZE=True,
                HAS_OUT_LAYOUT=False,
                TILE=TILE,
            )
            return out

        if inp.dtype != torch.float64:
            acc_dtype = torch.float32
        sums = torch.empty((n_rows, n_chunks), dtype=acc_dtype, device=device)
        cumsums = torch.empty_like(sums)
        block_cumsum_kernel[grid](
            inp,
            out,
            sums,
            batch,
            n_tiles,
            n_rows,
            K,
            r_stride,
            k_stride,
            r_stride,
            k_stride,
            OUTPUT_SUMS=True,
            NORMALIZE=False,
            HAS_OUT_LAYOUT=False,
            TILE=TILE,
        )
        # Pass two, scan partial cumsums
        block_cumsum_kernel[(1, n_batch)](
            sums,
            cumsums,
            0,
            batch,
            1,
            n_rows,
            n_chunks,
            n_chunks,
            1,
            n_chunks,
            1,
            OUTPUT_SUMS=False,
            NORMALIZE=False,
            HAS_OUT_LAYOUT=True,
            TILE=TILE,
        )
        # print(sums)
        rscale = cumsums[..., -1]
        block_update_kernel[grid](
            out,
            cumsums - sums,
            rscale,
            out,
            batch,
            n_tiles,
            n_rows,
            K,
            r_stride,
            k_stride,
            r_stride,
            k_stride,
            n_chunks,
            HAS_OUT_LAYOUT=False,
            TILE=TILE,
        )
        return out
