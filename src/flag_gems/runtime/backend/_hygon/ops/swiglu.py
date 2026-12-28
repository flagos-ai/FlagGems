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

"""SwiGLU forward operator on Hygon DCU (`v0`, `v1`, `v2`).

`GET_FLAGGEMS_VERSION` is read on every call:
  - `v0`: plain Triton implementation after five optimization rounds (32-bit
    addressing, hardware `v_rcp_f32` reciprocal with FP32 1-step Newton-Raphson
    refinement, AxisInfo-preserving narrow-2D / intra-row-slice / flat kernels,
    size-adaptive 512..4096 tiling with 8-warp 128-bit `dwordx4` loads/stores,
    and zero-copy row-strided view passthrough). Does not initialize TLE.
  - `v1` (default): HCU TLE implementation using `tle.gpu.set_layout` and
    cached `tle.gpu.BlockEncoding` descriptors to pin explicit per-lane vector
    layouts in registers without shared-memory staging overhead.
  - `v2`: alias of `v1` until a compiler-optimized variant is available.

Measured on Hygon DCU (BW / gfx936, 80 CUs, `burst2048` median over the 6
official `benchmark/core_shapes.yaml` workloads, empty kernel floor 1.66 us):
  - `v0` averages 4.06x faster than Hygon `vllm-plugin-das` /
    `lightop.activation.silu_and_mul_opt` (1.00x-10.91x) and 6.73x faster than
    the PyTorch reference (4.16x-10.43x), with 88.9% mean roofline attainment
    (up to 96.6% bandwidth utilization / 1306 GB/s on 15000x2048).
  - `v1` averages 4.08x faster than `lightop.activation.silu_and_mul_opt`
    (0.99x-10.94x) and 6.74x faster than the PyTorch reference (4.13x-10.46x),
    with 88.8% mean roofline attainment (1.000x vs `v0` on official shapes,
    zero shapes below 0.85x).

Default version is `v1` because `v1` matches or slightly beats `v0` across the
official workloads under steady-state kernel timing; users on stock Triton
without FlagTree HCU TLE can select `GET_FLAGGEMS_VERSION=v0`. Deterministic
compile-time heuristics are used instead of runtime autotuning to avoid
per-shape warmup replay overhead on latency-bound decode shapes (~1.7 us).
"""

import logging
import os
from typing import Any, Optional

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_REQUIRED_TLE_PRIMITIVES = ("gpu.set_layout",)
_MAX_MUBUF_BYTES = (1 << 31) - 1
_tle = None
_LAYOUT_CACHE: dict[tuple[int, int], Any] = {}


def _init_hcu_tle() -> None:
    """Load the HCU TLE language module once; raise NotImplementedError if missing."""
    global _tle
    if _tle is None:
        try:
            import triton.experimental.tle as extension
            from triton.experimental.tle import language
        except ImportError as exc:
            raise NotImplementedError("swiglu v1 needs HCU TLE") from exc
        try:
            primitives = extension.get_supported_primitives("hcu")
        except TypeError:
            primitives = extension.get_supported_primitives()
        for name in _REQUIRED_TLE_PRIMITIVES:
            if name not in primitives:
                raise NotImplementedError(f"swiglu v1 needs HCU TLE {name}")
        _tle = language


def _get_1d_layout(spt: int, warps: int):
    key = (spt, warps)
    lay = _LAYOUT_CACHE.get(key)
    if lay is None:
        lay = _tle.gpu.BlockEncoding([spt], [64], [warps], [0])
        _LAYOUT_CACHE[key] = lay
    return lay


@triton.jit
def _exp_f32_accurate(x):
    # Cody-Waite range reduction with a 2-part ln(2) split and IEEE-754 exponent
    # scaling. Avoids `tl.extra.hip.libdevice.exp` / `@llvm.exp.f32`, which
    # FlagTree's HCU clang-18 `-enable-hcu-approx-func-fp-math=true` lowers to
    # low-precision `v_exp_f32(x * log2e)` (~3e-6 rel error near x = 88).
    x_clamped = tl.minimum(tl.maximum(x, -87.0), 88.72283172607422)
    k = tl.floor(x_clamped * 1.4426950408889634 + 0.5)
    r = tl.fma(-k, 0.693145751953125, x_clamped)
    r = tl.fma(-k, 1.4286068203094172e-6, r)
    p = tl.fma(r, 1.388888888888889e-3, 8.333333333333333e-3)
    p = tl.fma(r, p, 4.1666666666666664e-2)
    p = tl.fma(r, p, 1.6666666666666666e-1)
    p = tl.fma(r, p, 0.5)
    p = tl.fma(r, p, 1.0)
    p = tl.fma(r, p, 1.0)
    ki = k.to(tl.int32)
    k1 = ki >> 1
    k2 = ki - k1
    s1 = ((k1 + 127) << 23).to(tl.float32, bitcast=True)
    s2 = ((k2 + 127) << 23).to(tl.float32, bitcast=True)
    out = (p * s1) * s2
    out = tl.where(x > 88.72283172607422, float("inf"), out)
    out = tl.where(x < -87.0, 0.0, out)
    return tl.where(x != x, x, out)


@triton.jit
def _silu_f32(x1, REFINE_FP32: tl.constexpr):
    # Scale numerator and denominator by exact power-of-two 0.125 (2^-3) so
    # finite denom_s = 0.125 * (1 + exp(-x1)) <= 4.25e37 and 1 / denom_s >= 2.35e-38
    # stays strictly normal (avoiding gfx936 v_rcp_f32 subnormal flush-to-zero
    # on x1 in [-88.7228, -87.3365]). Use `_exp_f32_accurate` for FP32 so large
    # negative inputs like (-88, 1e38) meet rtol=1.3e-6 under both clang-18 and
    # clang-22.
    if REFINE_FP32:
        exp_neg = _exp_f32_accurate(-x1)
    else:
        exp_neg = tl.exp(-x1)
    denom_s = tl.fma(exp_neg, 0.125, 0.125)
    rcp_s = tl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1", "=v,v", [denom_s], dtype=tl.float32, is_pure=True, pack=1
    )
    if REFINE_FP32:
        err = tl.fma(-denom_s, rcp_s, 1.0)
        rcp_s = tl.where(denom_s == float("inf"), 0.0, tl.fma(rcp_s, err, rcp_s))
    return (x1 * 0.125) * rcp_s


# ---------------------------------------------------------------------------
# V0 plain Triton kernels
# ---------------------------------------------------------------------------


@triton.jit
def _swiglu_narrow_2d_kernel(
    in_ptr,
    out_ptr,
    rows,
    row_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    MASK_M: tl.constexpr,
    REFINE_FP32: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_h = tl.arange(0, BLOCK_H)
    in_ptrs = in_ptr + offs_m[:, None].to(tl.int64) * row_stride + offs_h[None, :]
    out_ptrs = out_ptr + offs_m[:, None].to(tl.int64) * BLOCK_H + offs_h[None, :]
    if MASK_M:
        mask = offs_m[:, None] < rows
        x1_raw = tl.load(in_ptrs, mask=mask, other=0.0)
        x2_raw = tl.load(in_ptrs + BLOCK_H, mask=mask, other=0.0)
    else:
        x1_raw = tl.load(in_ptrs)
        x2_raw = tl.load(in_ptrs + BLOCK_H)
    x1 = x1_raw.to(tl.float32)
    x2 = x2_raw.to(tl.float32)
    silu = _silu_f32(x1, REFINE_FP32)
    out = (silu * x2).to(out_ptr.dtype.element_ty)
    if MASK_M:
        tl.store(out_ptrs, out, mask=mask)
    else:
        tl.store(out_ptrs, out)


@triton.jit
def _swiglu_row_slice_kernel(
    in_ptr,
    out_ptr,
    half_cols,
    row_stride,
    BLOCK_H: tl.constexpr,
    TILES_H: tl.constexpr,
    REFINE_FP32: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // TILES_H
    col = (pid % TILES_H) * BLOCK_H + tl.arange(0, BLOCK_H)
    in_row = in_ptr + row.to(tl.int64) * row_stride
    out_offs = pid.to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    x1_raw = tl.load(in_row + col)
    x2_raw = tl.load(in_row + half_cols + col)
    x1 = x1_raw.to(tl.float32)
    x2 = x2_raw.to(tl.float32)
    silu = _silu_f32(x1, REFINE_FP32)
    out = (silu * x2).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + out_offs, out)


@triton.jit
def _swiglu_flat_kernel(
    in_ptr,
    out_ptr,
    n_elements,
    half_cols,
    row_stride,
    BLOCK_SIZE: tl.constexpr,
    REFINE_FP32: tl.constexpr,
    INDEX_64: tl.constexpr,
):
    idx_ty: tl.constexpr = tl.int64 if INDEX_64 else tl.int32
    pid = tl.program_id(0).to(idx_ty)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(idx_ty)
    mask = offs < n_elements
    row = offs // half_cols
    col = offs - row * half_cols
    in_base = row.to(tl.int64) * row_stride + col.to(tl.int64)
    x1_raw = tl.load(in_ptr + in_base, mask=mask, other=0.0)
    x2_raw = tl.load(in_ptr + in_base + half_cols, mask=mask, other=0.0)
    x1 = x1_raw.to(tl.float32)
    x2 = x2_raw.to(tl.float32)
    silu = _silu_f32(x1, REFINE_FP32)
    out = (silu * x2).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs.to(tl.int64), out, mask=mask)


# ---------------------------------------------------------------------------
# V1 HCU TLE kernels (`tle.gpu.set_layout` + explicit `BlockEncoding`)
# ---------------------------------------------------------------------------


@triton.jit
def _swiglu_tle_narrow_2d_kernel(
    in_ptr,
    out_ptr,
    rows,
    row_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    MASK_M: tl.constexpr,
    REFINE_FP32: tl.constexpr,
    LAYOUT: tl.constexpr,
):
    pid_m = tl.program_id(0)
    idx = _tle.gpu.set_layout(tl.arange(0, BLOCK_M * BLOCK_H), LAYOUT)
    offs_m = pid_m * BLOCK_M + (idx // BLOCK_H)
    offs_h = idx % BLOCK_H
    in_ptrs = in_ptr + offs_m.to(tl.int64) * row_stride + offs_h
    out_ptrs = out_ptr + offs_m.to(tl.int64) * BLOCK_H + offs_h
    if MASK_M:
        mask = offs_m < rows
        x1_raw = _tle.gpu.set_layout(tl.load(in_ptrs, mask=mask, other=0.0), LAYOUT)
        x2_raw = _tle.gpu.set_layout(
            tl.load(in_ptrs + BLOCK_H, mask=mask, other=0.0), LAYOUT
        )
    else:
        x1_raw = _tle.gpu.set_layout(tl.load(in_ptrs), LAYOUT)
        x2_raw = _tle.gpu.set_layout(tl.load(in_ptrs + BLOCK_H), LAYOUT)
    x1 = x1_raw.to(tl.float32)
    x2 = x2_raw.to(tl.float32)
    silu = _silu_f32(x1, REFINE_FP32)
    out = _tle.gpu.set_layout((silu * x2).to(out_ptr.dtype.element_ty), LAYOUT)
    if MASK_M:
        tl.store(out_ptrs, out, mask=mask)
    else:
        tl.store(out_ptrs, out)


@triton.jit
def _swiglu_tle_row_slice_kernel(
    in_ptr,
    out_ptr,
    half_cols,
    row_stride,
    BLOCK_H: tl.constexpr,
    TILES_H: tl.constexpr,
    REFINE_FP32: tl.constexpr,
    LAYOUT: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // TILES_H
    lane = _tle.gpu.set_layout(tl.arange(0, BLOCK_H), LAYOUT)
    col = (pid % TILES_H) * BLOCK_H + lane
    in_row = in_ptr + row.to(tl.int64) * row_stride
    out_offs = pid.to(tl.int64) * BLOCK_H + lane
    x1_raw = _tle.gpu.set_layout(tl.load(in_row + col), LAYOUT)
    x2_raw = _tle.gpu.set_layout(tl.load(in_row + half_cols + col), LAYOUT)
    x1 = x1_raw.to(tl.float32)
    x2 = x2_raw.to(tl.float32)
    silu = _silu_f32(x1, REFINE_FP32)
    out = _tle.gpu.set_layout((silu * x2).to(out_ptr.dtype.element_ty), LAYOUT)
    tl.store(out_ptr + out_offs, out)


@triton.jit
def _swiglu_tle_flat_kernel(
    in_ptr,
    out_ptr,
    n_elements,
    half_cols,
    row_stride,
    BLOCK_SIZE: tl.constexpr,
    REFINE_FP32: tl.constexpr,
    INDEX_64: tl.constexpr,
    LAYOUT: tl.constexpr,
):
    idx_ty: tl.constexpr = tl.int64 if INDEX_64 else tl.int32
    pid = tl.program_id(0).to(idx_ty)
    lane = _tle.gpu.set_layout(tl.arange(0, BLOCK_SIZE), LAYOUT).to(idx_ty)
    offs = pid * BLOCK_SIZE + lane
    mask = offs < n_elements
    row = offs // half_cols
    col = offs - row * half_cols
    in_base = row.to(tl.int64) * row_stride + col.to(tl.int64)
    x1_raw = _tle.gpu.set_layout(
        tl.load(in_ptr + in_base, mask=mask, other=0.0), LAYOUT
    )
    x2_raw = _tle.gpu.set_layout(
        tl.load(in_ptr + in_base + half_cols, mask=mask, other=0.0), LAYOUT
    )
    x1 = x1_raw.to(tl.float32)
    x2 = x2_raw.to(tl.float32)
    silu = _silu_f32(x1, REFINE_FP32)
    out = _tle.gpu.set_layout((silu * x2).to(out_ptr.dtype.element_ty), LAYOUT)
    tl.store(out_ptr + offs.to(tl.int64), out, mask=mask)


def _prepare_row_strided(x: torch.Tensor, ndim: int, cols: int):
    if x.is_contiguous():
        rows = x.shape[0] if ndim == 2 else (1 if ndim == 1 else x.numel() // cols)
        return x, rows, cols

    elem_bytes = x.element_size()
    aligned_offset = (x.storage_offset() & 7) == 0

    if ndim == 2:
        rows = x.shape[0]
        s0, s1 = x.stride()
        if s1 == 1 and aligned_offset:
            if rows == 1 and cols * elem_bytes <= _MAX_MUBUF_BYTES:
                return x, 1, cols
            if (
                0 <= s0 < (1 << 31)
                and (s0 & 7) == 0
                and ((rows - 1) * s0 + cols) * elem_bytes <= _MAX_MUBUF_BYTES
            ):
                return x, rows, s0
        return x.contiguous(), rows, cols

    if ndim == 1:
        if (
            x.stride(0) == 1
            and aligned_offset
            and cols * elem_bytes <= _MAX_MUBUF_BYTES
        ):
            return x, 1, cols
        return x.contiguous(), 1, cols

    shape = x.shape
    strides = x.stride()
    rows = x.numel() // cols
    if strides[-1] == 1 and aligned_offset:
        if rows == 1 and cols * elem_bytes <= _MAX_MUBUF_BYTES:
            return x, 1, cols
        s_row = strides[-2]
        if (
            0 <= s_row < (1 << 31)
            and (s_row & 7) == 0
            and ((rows - 1) * s_row + cols) * elem_bytes <= _MAX_MUBUF_BYTES
        ):
            expected = s_row * shape[-2]
            ok = True
            for axis in range(ndim - 3, -1, -1):
                dim = shape[axis]
                if dim > 1:
                    if strides[axis] != expected:
                        ok = False
                        break
                    expected *= dim
            if ok:
                return x, rows, s_row
    return x.contiguous(), rows, cols


def swiglu(input_tensor: torch.Tensor, quantizer: Optional[Any] = None) -> torch.Tensor:
    logger.debug("GEMS_HYGON SWIGLU")
    version = os.environ.get("GET_FLAGGEMS_VERSION", "v1")
    if version not in ("v0", "v1", "v2"):
        raise ValueError(f"GET_FLAGGEMS_VERSION must be v0, v1 or v2, got {version!r}")
    if not isinstance(input_tensor, torch.Tensor):
        raise ValueError("input_tensor must be a torch.Tensor")
    if quantizer is not None:
        raise NotImplementedError("quantizer is not supported in Hygon swiglu")
    ndim = input_tensor.ndim
    if ndim < 1:
        raise ValueError("input_tensor must be at least 1D")
    if not input_tensor.is_cuda:
        if input_tensor.device.type == "cpu":
            raise ValueError("SwiGLU requires an accelerator tensor, got a CPU tensor")
        raise NotImplementedError(
            f"Hygon swiglu requires a CUDA/HCU device tensor, got {input_tensor.device}"
        )
    dtype = input_tensor.dtype
    if dtype not in _SUPPORTED_DTYPES:
        raise NotImplementedError(
            f"only fp16, bf16 and fp32 are supported, got {dtype}"
        )

    use_tle = version != "v0"
    if use_tle:
        _init_hcu_tle()

    if ndim == 2:
        rows_0, cols = input_tensor.shape
        if cols & 1:
            raise ValueError(f"The last dimension must be an even number, got {cols}")
        half_cols = cols >> 1
        out_shape = (rows_0, half_cols)
        if rows_0 == 0 or half_cols == 0:
            with torch_device_fn.device(input_tensor.device):
                return torch.empty(out_shape, device=input_tensor.device, dtype=dtype)
    else:
        shape = input_tensor.shape
        cols = shape[-1]
        if cols & 1:
            raise ValueError(f"The last dimension must be an even number, got {cols}")
        half_cols = cols >> 1
        out_shape = (*shape[:-1], half_cols)
        if half_cols == 0 or input_tensor.numel() == 0:
            with torch_device_fn.device(input_tensor.device):
                return torch.empty(out_shape, device=input_tensor.device, dtype=dtype)

    refine = dtype == torch.float32

    with torch_device_fn.device(input_tensor.device):
        x_in, rows, row_stride = _prepare_row_strided(input_tensor, ndim, cols)
        n_elements = rows * half_cols
        out = torch.empty(out_shape, device=input_tensor.device, dtype=dtype)

        index_64 = n_elements >= (1 << 31) or row_stride >= (1 << 31)

        if (
            not index_64
            and (half_cols & (half_cols - 1)) == 0
            and 16 <= half_cols <= 256
        ):
            if n_elements <= 65536 and half_cols <= 128:
                total, warps = 512, 2
            elif n_elements >= 262144:
                total, warps = 4096, 8
            elif n_elements >= 131072:
                total, warps = 2048, 4
            else:
                total, warps = 1024, 4
            block_m = total // half_cols
            if block_m < 4:
                block_m = 4
            grid = ((rows + block_m - 1) // block_m,)
            mask_m = (rows % block_m) != 0
            if use_tle:
                lay = _get_1d_layout((block_m * half_cols) // (warps * 64), warps)
                _swiglu_tle_narrow_2d_kernel[grid](
                    x_in,
                    out,
                    rows,
                    row_stride,
                    BLOCK_M=block_m,
                    BLOCK_H=half_cols,
                    MASK_M=mask_m,
                    REFINE_FP32=refine,
                    LAYOUT=lay,
                    num_warps=warps,
                )
            else:
                _swiglu_narrow_2d_kernel[grid](
                    x_in,
                    out,
                    rows,
                    row_stride,
                    BLOCK_M=block_m,
                    BLOCK_H=half_cols,
                    MASK_M=mask_m,
                    REFINE_FP32=refine,
                    num_warps=warps,
                )
            return out

        if (
            not index_64
            and n_elements <= 65536
            and half_cols >= 512
            and (half_cols & 511) == 0
        ):
            tiles_h = half_cols >> 9
            grid = (rows * tiles_h,)
            if use_tle:
                _swiglu_tle_row_slice_kernel[grid](
                    x_in,
                    out,
                    half_cols,
                    row_stride,
                    BLOCK_H=512,
                    TILES_H=tiles_h,
                    REFINE_FP32=refine,
                    LAYOUT=_get_1d_layout(2, 4),
                    num_warps=4,
                )
            else:
                _swiglu_row_slice_kernel[grid](
                    x_in,
                    out,
                    half_cols,
                    row_stride,
                    BLOCK_H=512,
                    TILES_H=tiles_h,
                    REFINE_FP32=refine,
                    num_warps=4,
                )
            return out

        if (
            not index_64
            and half_cols >= 1024
            and (half_cols & 1023) == 0
            and (half_cols > 1024 or n_elements >= 4194304)
        ):
            tiles_h = half_cols >> 10
            grid = (rows * tiles_h,)
            if use_tle:
                _swiglu_tle_row_slice_kernel[grid](
                    x_in,
                    out,
                    half_cols,
                    row_stride,
                    BLOCK_H=1024,
                    TILES_H=tiles_h,
                    REFINE_FP32=refine,
                    LAYOUT=_get_1d_layout(4, 4),
                    num_warps=4,
                )
            else:
                _swiglu_row_slice_kernel[grid](
                    x_in,
                    out,
                    half_cols,
                    row_stride,
                    BLOCK_H=1024,
                    TILES_H=tiles_h,
                    REFINE_FP32=refine,
                    num_warps=4,
                )
            return out

        if not index_64 and n_elements <= 65536:
            block_size, spt = 512, 2
        elif not index_64 and n_elements <= 262144 and (half_cols & 15) == 0:
            block_size, spt = 2048, 8
        else:
            block_size, spt = 1024, 4

        grid = ((n_elements + block_size - 1) // block_size,)
        if use_tle:
            _swiglu_tle_flat_kernel[grid](
                x_in,
                out,
                n_elements,
                half_cols,
                row_stride,
                BLOCK_SIZE=block_size,
                REFINE_FP32=refine,
                INDEX_64=index_64,
                LAYOUT=_get_1d_layout(spt, 4),
                num_warps=4,
            )
        else:
            _swiglu_flat_kernel[grid](
                x_in,
                out,
                n_elements,
                half_cols,
                row_stride,
                BLOCK_SIZE=block_size,
                REFINE_FP32=refine,
                INDEX_64=index_64,
                num_warps=4,
            )
        return out


__all__ = ["swiglu"]
