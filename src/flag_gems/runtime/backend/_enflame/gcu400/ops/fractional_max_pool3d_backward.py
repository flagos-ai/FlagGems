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

"""GCU400-specific ``fractional_max_pool3d_backward``.

Operator semantics: scatter ``grad_output`` back to input positions by ``indices``; the same input position
may be hit by several outputs, so the reference implementation accumulates. This file provides three

semantically equivalent execution paths:
* 2D tile + scalar atomic accumulation (original shape, kept as a safe fallback);
* 1D flat + scalar atomic accumulation (enlarge the per-CTA element count to compress scheduling overhead);
  * zero-atomic path: first build an inverse map with a probe kernel to decide "whether each target address has only one
  writer"; when there are no duplicates, write directly with plain ``tl.store``; on duplicates or out-of-bounds indices

fall back to the atomic path, guaranteeing any legal indices match the reference.
grad_input's accumulation dtype, tile shape and launch parameters are all driven by the TUNING PARAMS below,
making shape / dtype tiering easy while avoiding autotune's multiple cold compilations on GCU.
"""

import logging
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# --- TUNING PARAMS START ---
# KERNEL_MODE: 0=tile/atomic, 1=tile/atomic, 2=flat/atomic, 3=flat/atomic,
#              4=flat/store, 5=tile/store, 7=flat-fixed-grid/store
KERNEL_MODE = 7
USE_FP32_ACC = 0
BLOCK_H = 8
BLOCK_W = 16
FLAT_BLOCK = 1024
NUM_WARPS = 4
NUM_STAGES = 1
FIXED_GRID = 64
SMALL_OUT_ELEMENTS = 262144
CONTIGUOUS_INPUTS = 1
USE_DEVICE_CONTEXT = 0
STORE_MIN_OUT_ELEMENTS = 65536
CHECK_BLOCK = 2048
CHECK_GRID_SIZE = 24
USE_SHAPE_TIER = 1
TIER_THRESHOLD = 65536
TIER_SMALL_MODE = 1
# --- TUNING PARAMS END ---

STORE_MODES = (4, 5, 7)


@libentry()
@triton.jit
def _fmp3d_bwd_tile_kernel(
    grad_output_ptr,
    indices_ptr,
    grad_input_ptr,
    in_spatial,
    out_d,
    out_h,
    out_w,
    out_spatial,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    IS_FP32_ACC: tl.constexpr,
    USE_ATOMIC: tl.constexpr,
):
    """Scatter gradients back to input positions with a 2D (nc plane, d*h*w blocks) grid."""
    pid_plane = tl.program_id(0)
    pid_dhw = tl.program_id(1)

    num_h_blocks = tl.cdiv(out_h, BLOCK_H)
    num_w_blocks = tl.cdiv(out_w, BLOCK_W)
    num_hw_blocks = num_h_blocks * num_w_blocks
    d_idx = pid_dhw // num_hw_blocks
    hw_remainder = pid_dhw % num_hw_blocks
    h_block_idx = hw_remainder // num_w_blocks
    w_block_idx = hw_remainder % num_w_blocks

    h_out_offsets = h_block_idx * BLOCK_H + tl.arange(0, BLOCK_H)
    w_out_offsets = w_block_idx * BLOCK_W + tl.arange(0, BLOCK_W)
    out_mask = (h_out_offsets < out_h)[:, None] & (w_out_offsets < out_w)[None, :]
    out_offsets = (
        pid_plane * out_spatial
        + d_idx * out_h * out_w
        + h_out_offsets[:, None] * out_w
        + w_out_offsets[None, :]
    )

    grad_vals = tl.load(grad_output_ptr + out_offsets, mask=out_mask, other=0.0)
    idx_vals = tl.load(indices_ptr + out_offsets, mask=out_mask, other=-1)
    valid_mask = out_mask & (idx_vals >= 0) & (idx_vals < in_spatial)
    target_offsets = pid_plane * in_spatial + idx_vals

    if IS_FP32_ACC:
        acc = grad_vals.to(tl.float32)
    else:
        acc = grad_vals
    acc = acc.to(grad_input_ptr.dtype.element_ty)
    if USE_ATOMIC:
        tl.atomic_add(grad_input_ptr + target_offsets, acc, mask=valid_mask)
    else:
        tl.store(grad_input_ptr + target_offsets, acc, mask=valid_mask)


@libentry()
@triton.jit
def _fmp3d_bwd_flat_kernel(
    grad_output_ptr,
    indices_ptr,
    grad_input_ptr,
    in_spatial,
    out_spatial,
    BLOCK: tl.constexpr,
    IS_FP32_ACC: tl.constexpr,
    USE_ATOMIC: tl.constexpr,
):
    """Flatten with a 2D (nc plane, output spatial blocks) grid, avoiding 2D tile integer decomposition."""
    pid_plane = tl.program_id(0)
    pid_block = tl.program_id(1)

    spatial_offsets = pid_block * BLOCK + tl.arange(0, BLOCK)
    out_mask = spatial_offsets < out_spatial
    out_offsets = pid_plane * out_spatial + spatial_offsets

    grad_vals = tl.load(grad_output_ptr + out_offsets, mask=out_mask, other=0.0)
    idx_vals = tl.load(indices_ptr + out_offsets, mask=out_mask, other=-1)
    valid_mask = out_mask & (idx_vals >= 0) & (idx_vals < in_spatial)
    target_offsets = pid_plane * in_spatial + idx_vals

    if IS_FP32_ACC:
        acc = grad_vals.to(tl.float32)
    else:
        acc = grad_vals
    acc = acc.to(grad_input_ptr.dtype.element_ty)
    if USE_ATOMIC:
        tl.atomic_add(grad_input_ptr + target_offsets, acc, mask=valid_mask)
    else:
        tl.store(grad_input_ptr + target_offsets, acc, mask=valid_mask)


@libentry()
@triton.jit
def _fmp3d_bwd_flat_fixed_kernel(
    grad_output_ptr,
    indices_ptr,
    grad_input_ptr,
    in_spatial,
    out_spatial,
    total_tiles,
    BLOCK: tl.constexpr,
    GRID_SIZE: tl.constexpr,
    IS_FP32_ACC: tl.constexpr,
    USE_ATOMIC: tl.constexpr,
):
    """Fixed grid + in-kernel striding: program count is decoupled from problem size and matches the SIP topology."""
    pid = tl.program_id(0)
    blocks_per_plane = tl.cdiv(out_spatial, BLOCK)
    for tile_id in tl.range(pid, total_tiles, GRID_SIZE):
        plane = tile_id // blocks_per_plane
        block_in_plane = tile_id % blocks_per_plane
        spatial_offsets = block_in_plane * BLOCK + tl.arange(0, BLOCK)
        out_mask = spatial_offsets < out_spatial
        out_offsets = plane * out_spatial + spatial_offsets

        grad_vals = tl.load(grad_output_ptr + out_offsets, mask=out_mask, other=0.0)
        idx_vals = tl.load(indices_ptr + out_offsets, mask=out_mask, other=-1)
        valid_mask = out_mask & (idx_vals >= 0) & (idx_vals < in_spatial)
        target_offsets = plane * in_spatial + idx_vals

        if IS_FP32_ACC:
            acc = grad_vals.to(tl.float32)
        else:
            acc = grad_vals
        acc = acc.to(grad_input_ptr.dtype.element_ty)
        if USE_ATOMIC:
            tl.atomic_add(grad_input_ptr + target_offsets, acc, mask=valid_mask)
        else:
            tl.store(grad_input_ptr + target_offsets, acc, mask=valid_mask)


@libentry()
@triton.jit
def _fmp3d_bwd_probe_kernel(
    indices_ptr,
    inv_ptr,
    flags_ptr,
    in_spatial,
    out_spatial,
    total_out,
    BLOCK: tl.constexpr,
    GRID_SIZE: tl.constexpr,
):
    """Build an inverse map: inv[target address] = largest output index writing that address + 1.

    atomic_max is required here instead of a plain store: several programs may
    write the same target address concurrently, and a plain store's final value is undefined (neither
    guaranteeing any lane wrote nor that read-back matches the write), which would make duplicate detection
    occasionally miss and let the zero-atomic store path overwrite gradients that should have been accumulated.
    atomic_max is deterministic: in a duplicate group only the largest-index output reads back itself; the rest
    read a different value and are flagged as duplicates, so the atomic path is used; flags[0] records out-of-bounds
    indices.
    """
    pid = tl.program_id(0)
    num_blocks = tl.cdiv(total_out, BLOCK)
    for block_id in tl.range(pid, num_blocks, GRID_SIZE):
        out_offsets = block_id * BLOCK + tl.arange(0, BLOCK)
        out_mask = out_offsets < total_out
        idx_vals = tl.load(indices_ptr + out_offsets, mask=out_mask, other=-1)
        plane = out_offsets // out_spatial
        target_offsets = plane * in_spatial + idx_vals
        valid_mask = out_mask & (idx_vals >= 0) & (idx_vals < in_spatial)
        tl.atomic_max(
            inv_ptr + target_offsets, (out_offsets + 1).to(tl.int32), mask=valid_mask
        )
        has_invalid = tl.sum((out_mask & ~valid_mask).to(tl.int32), axis=0) > 0
        tl.store(flags_ptr, 1, mask=has_invalid)


@libentry()
@triton.jit
def _fmp3d_bwd_dup_kernel(
    indices_ptr,
    inv_ptr,
    flags_ptr,
    in_spatial,
    out_spatial,
    total_out,
    BLOCK: tl.constexpr,
    GRID_SIZE: tl.constexpr,
):
    """Check duplicates: if an output's owner is not itself, the same target address has multiple writers."""
    pid = tl.program_id(0)
    num_blocks = tl.cdiv(total_out, BLOCK)
    for block_id in tl.range(pid, num_blocks, GRID_SIZE):
        out_offsets = block_id * BLOCK + tl.arange(0, BLOCK)
        out_mask = out_offsets < total_out
        idx_vals = tl.load(indices_ptr + out_offsets, mask=out_mask, other=-1)
        plane = out_offsets // out_spatial
        target_offsets = plane * in_spatial + idx_vals
        valid_mask = out_mask & (idx_vals >= 0) & (idx_vals < in_spatial)
        # inv stores "largest output index + 1"; 0 means no output wrote that target address;
        # both cases forbid the zero-atomic store path, so atomic accumulation must handle them.
        owner = tl.load(inv_ptr + target_offsets, mask=valid_mask, other=0)
        has_dup = (
            tl.sum(
                (valid_mask & (owner != (out_offsets + 1).to(tl.int32))).to(tl.int32),
                axis=0,
            )
            > 0
        )
        tl.store(flags_ptr + 1, 1, mask=has_dup)


def _can_use_store_path(
    indices, in_spatial, out_spatial, total_out, device, kernel_mode
):
    """Decide whether zero-atomic store is allowed; return False on duplicates / overflow for the atomic fallback."""
    if kernel_mode not in STORE_MODES:
        return False
    if total_out < STORE_MIN_OUT_ELEMENTS:
        return False

    flags = torch.zeros(2, dtype=torch.int32, device=device)
    # Must be zero-initialized: 0 means "that target address was not written", and unwritten addresses are treated as
    # duplicates.
    inv_map = torch.zeros(
        (in_spatial * (total_out // out_spatial),), dtype=torch.int32, device=device
    )
    num_blocks = triton.cdiv(total_out, CHECK_BLOCK)
    grid = (min(num_blocks, CHECK_GRID_SIZE),)
    _fmp3d_bwd_probe_kernel[grid](
        indices,
        inv_map,
        flags,
        in_spatial,
        out_spatial,
        total_out,
        BLOCK=CHECK_BLOCK,
        GRID_SIZE=grid[0],
        num_warps=NUM_WARPS,
    )
    _fmp3d_bwd_dup_kernel[grid](
        indices,
        inv_map,
        flags,
        in_spatial,
        out_spatial,
        total_out,
        BLOCK=CHECK_BLOCK,
        GRID_SIZE=grid[0],
        num_warps=NUM_WARPS,
    )
    invalid_index, duplicate_index = flags.tolist()
    return invalid_index == 0 and duplicate_index == 0


def fractional_max_pool3d_backward(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    kernel_size,
    output_size,
    indices: torch.Tensor,
):
    logger.debug("GEMS_ENFLAME_GCU400 FRACTIONAL_MAX_POOL3D_BACKWARD")
    if isinstance(output_size, int):
        out_d = out_h = out_w = output_size
    else:
        out_d, out_h, out_w = output_size

    in_n, in_c, in_d, in_h, in_w = input.shape
    in_spatial = in_d * in_h * in_w
    out_spatial = out_d * out_h * out_w
    num_planes = in_n * in_c
    total_out = num_planes * out_spatial

    if CONTIGUOUS_INPUTS:
        grad_output = grad_output.contiguous()
        indices = indices.contiguous()

    # Tier by output size: large shapes use zero-atomic store, small shapes use the large-tile atomic path,
    # so probe synchronization and a fixed grid cannot amortize their cost on small shapes.
    effective_mode = KERNEL_MODE
    if USE_SHAPE_TIER and total_out < TIER_THRESHOLD:
        effective_mode = TIER_SMALL_MODE

    use_store_path = _can_use_store_path(
        indices,
        in_spatial,
        out_spatial,
        total_out,
        grad_output.device,
        effective_mode,
    )
    use_fp32_acc = USE_FP32_ACC == 1 and not use_store_path
    acc_dtype = torch.float32 if use_fp32_acc else grad_output.dtype
    grad_input = torch.zeros_like(input, dtype=acc_dtype)
    if grad_input.numel() == 0:
        return grad_input.to(grad_output.dtype)

    # Under zero-atomic store each target address has one writer; otherwise keep scalar atomic accumulation semantics
    use_atomic = not use_store_path
    is_fp32_acc = acc_dtype == torch.float32

    block_h, block_w = BLOCK_H, BLOCK_W

    device_context = (
        torch_device_fn.device(grad_output.device)
        if USE_DEVICE_CONTEXT
        else nullcontext()
    )
    with device_context:
        if effective_mode in (0, 1, 5):
            grid = (
                num_planes,
                out_d * triton.cdiv(out_h, block_h) * triton.cdiv(out_w, block_w),
            )
            _fmp3d_bwd_tile_kernel[grid](
                grad_output,
                indices,
                grad_input,
                in_spatial,
                out_d,
                out_h,
                out_w,
                out_spatial,
                block_h,
                block_w,
                is_fp32_acc,
                use_atomic,
                num_warps=NUM_WARPS,
                num_stages=NUM_STAGES,
            )
        elif effective_mode in (2, 3, 4, 6):
            grid = (num_planes, triton.cdiv(out_spatial, FLAT_BLOCK))
            _fmp3d_bwd_flat_kernel[grid](
                grad_output,
                indices,
                grad_input,
                in_spatial,
                out_spatial,
                FLAT_BLOCK,
                is_fp32_acc,
                use_atomic,
                num_warps=NUM_WARPS,
                num_stages=NUM_STAGES,
            )
        else:
            blocks_per_plane = triton.cdiv(out_spatial, FLAT_BLOCK)
            total_tiles = num_planes * blocks_per_plane
            grid = (min(total_tiles, FIXED_GRID),)
            _fmp3d_bwd_flat_fixed_kernel[grid](
                grad_output,
                indices,
                grad_input,
                in_spatial,
                out_spatial,
                total_tiles,
                FLAT_BLOCK,
                grid[0],
                is_fp32_acc,
                use_atomic,
                num_warps=NUM_WARPS,
                num_stages=NUM_STAGES,
            )

    if acc_dtype != grad_output.dtype:
        return grad_input.to(grad_output.dtype)
    return grad_input
