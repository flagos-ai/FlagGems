# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging
from collections import OrderedDict
from contextlib import nullcontext
from functools import lru_cache
from threading import Lock

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from flag_gems.ops.bmm_w8a8 import bmm_w8a8 as generic_int8_bmm_w8a8
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.triton_version_utils import has_triton_tle

# Cooperative warp-specialized kernels require FlagTree TLE GPU primitives (Triton 3.6+).
tle = None
HAS_TLE_COOP = False
if has_triton_tle(3, 6, 0):
    try:
        import triton.experimental.tle.language as tle
        from triton.experimental.tle.language.gpu import (  # noqa: F401
            alloc,
            alloc_barriers,
            barrier_arrive,
            barrier_wait,
            copy,
            warp_specialize,
            wgmma,
            wgmma_wait,
        )

        HAS_TLE_COOP = True
    except ImportError:
        tle = None


logger = logging.getLogger(__name__)
FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
OUT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
LAUNCH_CACHE_CAPACITY = 256
TMA_ALIGNMENT_BYTES = 16
launch_cache = OrderedDict()
cache_lock = Lock()


def launch_cached(kernel, grid, args, key, stages: int) -> None:
    """Reuse compiled Triton/TLE kernels by shape, stride, dtype, and alignment."""
    with cache_lock:
        compiled = launch_cache.get(key)
    if compiled is None:
        compiled = kernel[grid](*args, num_warps=4, num_stages=stages)
        with cache_lock:
            launch_cache[key] = compiled
            if len(launch_cache) > LAUNCH_CACHE_CAPACITY:
                launch_cache.popitem(last=False)
    else:
        compiled[grid](*args)


@triton.jit
def channel_fp8_bmm_kernel(
    activation_ptr,
    weight_ptr,
    row_scale_ptr,
    col_scale_ptr,
    output_ptr,
    partial_ptr,
    arrivals_ptr,
    rows_total: tl.constexpr,
    cols_total: tl.constexpr,
    k_total: tl.constexpr,
    stride_ab,
    stride_am,
    stride_ak: tl.constexpr,
    stride_bb,
    stride_bk: tl.constexpr,
    stride_bn,
    stride_sab,
    stride_sam,
    stride_sbb,
    stride_sbn,
    stride_cb,
    stride_cm,
    stride_cn: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    use_tma: tl.constexpr,
    use_tma_store: tl.constexpr,
    splits: tl.constexpr,
    swap_operands: tl.constexpr,
    flat_2d: tl.constexpr,
):
    batch_idx = tl.program_id(1).to(tl.int64)
    pid = tl.program_id(0)
    tiles_m = tl.cdiv(rows_total, block_m)
    tiles_n = tl.cdiv(cols_total, block_n)
    if block_m <= 64:
        tile_m, tile_n = pid % tiles_m, pid // tiles_m
    else:
        first_m = pid // (8 * tiles_n) * 8
        group = tl.minimum(tiles_m - first_m, 8)
        tile_m = first_m + pid % (8 * tiles_n) % group
        tile_n = pid % (8 * tiles_n) // group
    rows = tile_m * block_m + tl.arange(0, block_m)
    cols = tile_n * block_n + tl.arange(0, block_n)
    k_offsets = tl.arange(0, block_k)
    acc = tl.full(
        (block_n, block_m) if swap_operands else (block_m, block_n), 0, tl.float32
    )
    if use_tma:
        if splits == 1:
            k_start, k_end = 0, tl.cdiv(k_total, block_k)
        else:
            split_idx = tl.program_id(2)
            per_split = tl.cdiv(tl.cdiv(k_total, block_k), splits)
            k_start = split_idx * per_split
            k_end = tl.minimum((split_idx + 1) * per_split, tl.cdiv(k_total, block_k))
        for k_tile in tl.range(k_start, k_end):
            if flat_2d:
                act_tile = activation_ptr.load([tile_m * block_m, k_tile * block_k])
                wt_tile = weight_ptr.load([tile_n * block_n, k_tile * block_k])
            else:
                act_tile = activation_ptr.load(
                    [tl.program_id(1), tile_m * block_m, k_tile * block_k]
                ).reshape(block_m, block_k)
                wt_tile = weight_ptr.load(
                    [tl.program_id(1), tile_n * block_n, k_tile * block_k]
                ).reshape(block_n, block_k)
            imprecise_limit: tl.constexpr = 128 if rows_total <= 128 else block_k
            if swap_operands:
                acc = tl.dot(
                    wt_tile,
                    tl.trans(act_tile),
                    acc=acc,
                    max_num_imprecise_acc=imprecise_limit,
                )
            else:
                acc = tl.dot(
                    act_tile,
                    tl.trans(wt_tile),
                    acc=acc,
                    max_num_imprecise_acc=imprecise_limit,
                )
        if swap_operands:
            acc = tl.trans(acc)
    else:
        act_ptrs = (
            activation_ptr
            + batch_idx * stride_ab
            + rows[:, None].to(tl.int64) * stride_am
            + k_offsets[None, :] * stride_ak
        )
        wt_ptrs = (
            weight_ptr
            + batch_idx * stride_bb
            + k_offsets[:, None] * stride_bk
            + cols[None, :].to(tl.int64) * stride_bn
        )
        for k_tile in range(tl.cdiv(k_total, block_k)):
            valid_k = k_tile * block_k + k_offsets < k_total
            act_tile = tl.load(
                act_ptrs, (rows[:, None] < rows_total) & valid_k[None, :], 0.0
            )
            wt_tile = tl.load(
                wt_ptrs, valid_k[:, None] & (cols[None, :] < cols_total), 0.0
            )
            acc = tl.dot(act_tile, wt_tile, acc=acc, max_num_imprecise_acc=32)
            act_ptrs += block_k * stride_ak
            wt_ptrs += block_k * stride_bk
    if splits > 1:
        # Each split writes its own FP32 slot; the last arriving CTA reduces in K order.
        tile_id = batch_idx * tl.num_programs(0) + pid
        slot_offsets = (
            tl.arange(0, block_m)[:, None] * block_n + tl.arange(0, block_n)[None, :]
        )
        slots = partial_ptr + tile_id * splits * block_m * block_n + slot_offsets
        tl.store(
            slots + tl.program_id(2) * block_m * block_n, acc, cache_modifier=".cg"
        )
        tl.debug_barrier()
        arrived = tl.atomic_add(arrivals_ptr + tile_id, 1, sem="acq_rel", scope="gpu")
        if arrived != splits - 1:
            return
        acc = tl.load(slots, cache_modifier=".cg")
        for slot in tl.static_range(1, splits):
            acc += tl.load(slots + slot * block_m * block_n, cache_modifier=".cg")
        tl.store(arrivals_ptr + tile_id, 0, cache_modifier=".cg")
    row_scale = tl.load(
        row_scale_ptr + batch_idx * stride_sab + rows.to(tl.int64) * stride_sam,
        rows < rows_total,
        0,
    )
    col_scale = tl.load(
        col_scale_ptr + batch_idx * stride_sbb + cols.to(tl.int64) * stride_sbn,
        cols < cols_total,
        0,
    )
    scaled = acc * row_scale[:, None] * col_scale[None, :]
    if use_tma_store and flat_2d:
        output_ptr.store(
            [tile_m * block_m, tile_n * block_n], scaled.to(output_ptr.dtype)
        )
    elif use_tma_store:
        output_ptr.store(
            [tl.program_id(1), tile_m * block_m, tile_n * block_n],
            scaled.to(output_ptr.dtype).reshape((1, block_m, block_n)),
        )
    else:
        out_ptrs = (
            output_ptr
            + batch_idx * stride_cb
            + rows[:, None].to(tl.int64) * stride_cm
            + cols[None, :].to(tl.int64) * stride_cn
        )
        tl.store(
            out_ptrs,
            scaled,
            (rows[:, None] < rows_total) & (cols[None, :] < cols_total),
        )


def alloc_split_buffers(
    device: torch.device, tiles: int, elements: int
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty(elements, dtype=torch.float32, device=device),
        torch.zeros(tiles, dtype=torch.int32, device=device),
    )


@lru_cache(maxsize=8)
def cached_stream_split_buffers(
    device: torch.device, stream: int, tiles: int, elements: int
) -> tuple[torch.Tensor, torch.Tensor]:
    # Eager calls on one stream serialize; CUDA Graph captures allocate private scratch.
    return alloc_split_buffers(device, tiles, elements)


def can_use_cooperative_path(
    activation: torch.Tensor,
    weight: torch.Tensor,
    row_scale: torch.Tensor,
    col_scale: torch.Tensor,
    output: torch.Tensor,
    a_strides: tuple[int, int, int],
    b_strides: tuple[int, int, int],
    c_strides: tuple[int, int, int],
) -> bool:
    batch, rows, reduction = activation.shape
    cols = weight.shape[2]
    batch_aligned = batch == 1 or (
        a_strides[0] > 0
        and a_strides[0] % TMA_ALIGNMENT_BYTES == 0
        and b_strides[0] > 0
        and b_strides[0] % TMA_ALIGNMENT_BYTES == 0
        and c_strides[0] > 0
        and c_strides[0] * output.element_size() % TMA_ALIGNMENT_BYTES == 0
    )
    return (
        build_cooperative_launch is not None
        and a_strides[2] == 1
        and b_strides[1] == 1
        and a_strides[1] > 0
        and a_strides[1] % TMA_ALIGNMENT_BYTES == 0
        and b_strides[2] > 0
        and b_strides[2] % TMA_ALIGNMENT_BYTES == 0
        and activation.data_ptr() % TMA_ALIGNMENT_BYTES == 0
        and weight.data_ptr() % TMA_ALIGNMENT_BYTES == 0
        and batch_aligned
        and rows >= 1024
        and cols >= 1024
        and reduction >= 512
        and (
            reduction % 256 == 0
            or (reduction >= 768 and reduction % 128 == 0 and rows % 64 <= 16)
        )
        and activation.dtype == torch.float8_e4m3fn
        and weight.dtype == torch.float8_e4m3fn
        and output.dtype == torch.bfloat16
        and c_strides[2] == 1
        and c_strides[1] > 0
        and c_strides[1] * output.element_size() % TMA_ALIGNMENT_BYTES == 0
        and output.data_ptr() % TMA_ALIGNMENT_BYTES == 0
        and row_scale.stride(1) == 1
        and col_scale.stride(2) == 1
    )


def bmm_w8a8(
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
    *,
    block_size: tuple[int, int, int] = (128, 128, 128),
    config=None,
) -> torch.Tensor:
    """Channel-wise batched W8A8 matmul: optimized FP8 on Hopper, generic fallback for INT8."""
    a_is_fp8 = activation.dtype in FP8_DTYPES
    b_is_fp8 = weight.dtype in FP8_DTYPES
    if not a_is_fp8 and not b_is_fp8:
        return generic_int8_bmm_w8a8(
            activation,
            weight,
            activation_scale,
            weight_scale,
            out_dtype=out_dtype,
            out=out,
            block_size=block_size,
            config=config,
        )
    if a_is_fp8 != b_is_fp8:
        raise TypeError("Both operands must be FP8")

    logger.debug("GEMS_NVIDIA_HOPPER BMM_W8A8 HOPPER BMM_W8A8 FP8")
    A, B = activation, weight
    if A.ndim != 3 or B.ndim != 3:
        raise ValueError("Expected batched 3D FP8 matrices")
    batch, rows, reduction = A.shape
    cols = B.shape[2]
    if out_dtype not in OUT_DTYPES:
        raise TypeError("Expected FP16, BF16, or FP32 output dtype")
    if B.shape[:2] != (batch, reduction):
        raise ValueError("Input batch and reduction dimensions must match")
    if activation_scale.shape == (batch, rows):
        A_scale = activation_scale[:, :, None]
    elif activation_scale.shape == (batch, rows, 1):
        A_scale = activation_scale
    else:
        raise ValueError("Expected channel A scales of shape (B, M) or (B, M, 1)")
    if weight_scale.shape == (batch, cols):
        B_scale = weight_scale[:, None, :]
    elif weight_scale.shape == (batch, 1, cols):
        B_scale = weight_scale
    else:
        raise ValueError("Expected channel B scales of shape (B, N) or (B, 1, N)")
    if A_scale.dtype != torch.float32 or B_scale.dtype != torch.float32:
        raise TypeError("Channel scales must be FP32")
    if any(tensor.device != A.device for tensor in (B, A_scale, B_scale)):
        raise ValueError("Inputs and scales must be on the same device")
    if out is None:
        out = torch.empty((batch, rows, cols), device=A.device, dtype=out_dtype)
    elif (
        out.shape != (batch, rows, cols)
        or out.dtype != out_dtype
        or out.device != A.device
    ):
        raise ValueError(
            "Output shape, dtype, and device must match the requested result"
        )
    if out.numel() == 0:
        return out
    if reduction == 0:
        return out.zero_()

    a_strides = A.stride()
    b_strides = B.stride()
    c_strides = out.stride()
    device_index = A.device.index
    device_ctx = (
        nullcontext()
        if torch.cuda.current_device() == device_index
        else torch_device_fn.device(A.device)
    )
    if can_use_cooperative_path(
        A, B, A_scale, B_scale, out, a_strides, b_strides, c_strides
    ):
        with device_ctx:
            spec = build_cooperative_launch(
                A,
                B,
                A_scale,
                B_scale,
                out,
                batch,
                rows,
                cols,
                reduction,
                a_strides,
                b_strides,
                c_strides,
            )
            if spec is not None:
                kernel, grid, args, key = spec
                launch_cached(kernel, grid, args, key, 1)
                return out

    inner_tma_ok = (
        a_strides[2] == 1
        and b_strides[1] == 1
        and a_strides[1] > 0
        and a_strides[1] % TMA_ALIGNMENT_BYTES == 0
        and b_strides[2] > 0
        and b_strides[2] % TMA_ALIGNMENT_BYTES == 0
        and A.data_ptr() % TMA_ALIGNMENT_BYTES == 0
        and B.data_ptr() % TMA_ALIGNMENT_BYTES == 0
    )
    batch_tma_ok = (
        a_strides[0] > 0
        and a_strides[0] % TMA_ALIGNMENT_BYTES == 0
        and b_strides[0] > 0
        and b_strides[0] % TMA_ALIGNMENT_BYTES == 0
    )
    flat_2d = batch == 1 and inner_tma_ok
    use_tma = inner_tma_ok and (flat_2d or batch_tma_ok)
    swap_operands = use_tma and rows <= 32 and cols >= 64
    short_k = use_tma and rows >= 256 and cols >= 1024 and reduction <= 256
    if short_k:
        block_m, block_n, block_k, stages = 64, 128, 128, 3
    elif swap_operands:
        block_m, block_n, block_k, stages = 16, 64, 256, 4
    elif rows <= 128:
        block_m, block_n, block_k, stages = (
            64,
            16,
            256 if use_tma else 128,
            4 if use_tma else 3,
        )
    elif rows <= 256:
        block_m, block_n, block_k, stages = (
            64,
            32,
            256 if use_tma else 128,
            5 if use_tma else 3,
        )
    elif rows <= 512:
        block_m, block_n, block_k, stages = (
            64,
            64,
            256 if use_tma else 128,
            5 if use_tma else 3,
        )
    elif rows <= 2048:
        block_m, block_n, block_k, stages = 64, 128, 128, 3
    else:
        block_m, block_n, block_k, stages = 128, 128, 128, 3

    tiles = triton.cdiv(rows, block_m) * triton.cdiv(cols, block_n)
    if use_tma and reduction >= 1024 and rows <= 128 and batch * tiles <= 128:
        splits = 4 if swap_operands else 2
    else:
        splits = 1

    if flat_2d:
        a_arg = TensorDescriptor(
            A, (rows, reduction), a_strides[1:], (block_m, block_k)
        )
        b_arg = TensorDescriptor(
            B, (cols, reduction), (b_strides[2], 1), (block_n, block_k)
        )
    elif use_tma:
        a_arg = TensorDescriptor(A, A.shape, a_strides, [1, block_m, block_k])
        b_arg = TensorDescriptor(
            B,
            [batch, cols, reduction],
            [b_strides[0], b_strides[2], 1],
            [1, block_n, block_k],
        )
    else:
        a_arg, b_arg = A, B

    out_batch_tma_ok = flat_2d or (
        c_strides[0] > 0
        and c_strides[0] * out.element_size() % TMA_ALIGNMENT_BYTES == 0
    )
    use_tma_store = (
        use_tma
        and (rows >= 1024 or short_k)
        and c_strides[2] == 1
        and out.data_ptr() % TMA_ALIGNMENT_BYTES == 0
        and c_strides[1] > 0
        and c_strides[1] * out.element_size() % TMA_ALIGNMENT_BYTES == 0
        and out_batch_tma_ok
        and out.dtype in (torch.bfloat16, torch.float16)
    )
    if use_tma_store and flat_2d:
        c_arg = TensorDescriptor(out, (rows, cols), c_strides[1:], (block_m, block_n))
    elif use_tma_store:
        c_arg = TensorDescriptor(out, out.shape, c_strides, [1, block_m, block_n])
    else:
        c_arg = out

    grid = (tiles, batch, splits)
    with device_ctx:
        if splits > 1:
            total_tiles = batch * tiles
            elements = total_tiles * block_m * block_n * splits
            if torch.cuda.is_current_stream_capturing():
                partial, arrivals = alloc_split_buffers(A.device, total_tiles, elements)
            else:
                partial, arrivals = cached_stream_split_buffers(
                    A.device,
                    torch._C._cuda_getCurrentRawStream(device_index),
                    total_tiles,
                    elements,
                )
        else:
            partial, arrivals = A, A
        strides = (
            *a_strides,
            *b_strides,
            A_scale.stride(0),
            A_scale.stride(1),
            B_scale.stride(0),
            B_scale.stride(2),
            *c_strides,
        )
        tile_cfg = (
            block_m,
            block_n,
            block_k,
            use_tma,
            use_tma_store,
            splits,
            swap_operands,
            flat_2d,
        )
        aligned = tuple(
            tensor.data_ptr() % TMA_ALIGNMENT_BYTES == 0
            for tensor in (A, B, A_scale, B_scale, out)
        )
        key = (
            channel_fp8_bmm_kernel,
            device_index,
            batch,
            rows,
            cols,
            reduction,
            strides,
            A.dtype,
            B.dtype,
            out.dtype,
            aligned,
            tile_cfg,
            stages,
        )
        launch_args = (
            a_arg,
            b_arg,
            A_scale,
            B_scale,
            c_arg,
            partial,
            arrivals,
            rows,
            cols,
            reduction,
            *strides,
            *tile_cfg,
        )
        launch_cached(channel_fp8_bmm_kernel, grid, launch_args, key, stages)
    return out


if HAS_TLE_COOP:
    WIDE_TILE_TMA_FACTOR = 0.90
    PIGGY_MAX_TAIL_ROWS = 16
    PIGGY_UNDERFILL_NUMERATOR = 3
    PIGGY_UNDERFILL_DENOMINATOR = 4

    def cdiv_int(num: int, den: int) -> int:
        return (num + den - 1) // den

    @lru_cache(maxsize=16)
    def device_sm_count(device_index: int) -> int:
        return torch.cuda.get_device_properties(device_index).multi_processor_count

    @triton.jit
    def view_2d(buf, flat_2d: tl.constexpr):
        return buf if flat_2d else buf.slot(0)

    @triton.jit
    def smem_2d(sm, slot, flat_2d: tl.constexpr):
        entry = sm.slot(slot)
        return entry if flat_2d else entry.slot(0)

    @triton.jit
    def tma_load_tile(
        desc,
        dst,
        row_off,
        k_off,
        barrier,
        rows_blk: tl.constexpr,
        bk: tl.constexpr,
        flat_2d: tl.constexpr,
    ):
        if flat_2d:
            tle.gpu.copy(desc, dst, [rows_blk, bk], [row_off, k_off], barrier=barrier)
        else:
            tle.gpu.copy(
                desc,
                dst,
                [1, rows_blk, bk],
                [tl.program_id(1), row_off, k_off],
                barrier=barrier,
            )

    @triton.jit
    def store_c_tile(
        c_d,
        r_off,
        c_off,
        tile_bf16,
        bm_out: tl.constexpr,
        bn_out: tl.constexpr,
        flat_2d: tl.constexpr,
    ):
        if flat_2d:
            c_d.store([r_off, c_off], tile_bf16)
        else:
            c_d.store(
                [tl.program_id(1), r_off, c_off],
                tile_bf16.reshape(1, bm_out, bn_out),
            )

    @triton.jit
    def load_pair_128x256(
        a_d,
        b_d,
        a_buf,
        b_buf,
        full_slot,
        r_off,
        c_off,
        k_off,
        a_first: tl.constexpr,
        flat_2d: tl.constexpr,
    ):
        if a_first:
            tma_load_tile(a_d, a_buf, r_off, k_off, full_slot, 128, 256, flat_2d)
            tma_load_tile(b_d, b_buf, c_off, k_off, full_slot, 128, 256, flat_2d)
        else:
            tma_load_tile(b_d, b_buf, c_off, k_off, full_slot, 128, 256, flat_2d)
            tma_load_tile(a_d, a_buf, r_off, k_off, full_slot, 128, 256, flat_2d)

    @triton.jit
    def step_128x256(
        a_buf,
        b_buf,
        acc,
        full_slot,
        empty_slot,
        phase,
        flat_2d: tl.constexpr,
        wg: tl.constexpr,
    ):
        tle.gpu.barrier_wait(full_slot, phaseIdx=phase)
        partial = tle.gpu.wgmma(
            view_2d(a_buf, flat_2d).subslice(wg * 64, 64, 0),
            view_2d(b_buf, flat_2d),
            trans_b=True,
            max_num_imprecise_acc=256,
        )
        partial = tle.gpu.wgmma_wait(0, partial)
        # Release the SMEM stage before FP32 promotion so TMA overlaps FADD.
        tle.gpu.barrier_arrive(empty_slot, phaseIdx=phase)
        return acc + partial

    @triton.jit
    def load_coop_128x128(
        a_d,
        b_d,
        a0,
        a1,
        a2,
        b0,
        b1,
        b2,
        empty,
        full,
        m: tl.constexpr,
        n: tl.constexpr,
        k: tl.constexpr,
        programs: tl.constexpr,
        persistent: tl.constexpr,
        a_first: tl.constexpr,
        flat_2d: tl.constexpr,
    ):
        nt: tl.constexpr = (n + 127) // 128
        kt: tl.constexpr = k // 256
        rem: tl.constexpr = (kt // 3) * 3
        if persistent:
            total: tl.constexpr = ((m + 127) // 128) * nt
            p0, p1, p2 = 0, 0, 0
            for pid in range(tl.program_id(0), total, programs):
                r, c = (pid // nt) * 128, (pid % nt) * 128
                for base in range(0, rem, 3):
                    tle.gpu.barrier_wait(empty[0], phaseIdx=p0)
                    load_pair_128x256(
                        a_d, b_d, a0, b0, full[0], r, c, base * 256, a_first, flat_2d
                    )
                    p0 += 1
                    tle.gpu.barrier_wait(empty[1], phaseIdx=p1)
                    load_pair_128x256(
                        a_d,
                        b_d,
                        a1,
                        b1,
                        full[1],
                        r,
                        c,
                        (base + 1) * 256,
                        a_first,
                        flat_2d,
                    )
                    p1 += 1
                    tle.gpu.barrier_wait(empty[2], phaseIdx=p2)
                    load_pair_128x256(
                        a_d,
                        b_d,
                        a2,
                        b2,
                        full[2],
                        r,
                        c,
                        (base + 2) * 256,
                        a_first,
                        flat_2d,
                    )
                    p2 += 1
                if kt % 3 >= 1:
                    tle.gpu.barrier_wait(empty[0], phaseIdx=p0)
                    load_pair_128x256(
                        a_d, b_d, a0, b0, full[0], r, c, rem * 256, a_first, flat_2d
                    )
                    p0 += 1
                if kt % 3 >= 2:
                    tle.gpu.barrier_wait(empty[1], phaseIdx=p1)
                    load_pair_128x256(
                        a_d,
                        b_d,
                        a1,
                        b1,
                        full[1],
                        r,
                        c,
                        (rem + 1) * 256,
                        a_first,
                        flat_2d,
                    )
                    p1 += 1
        else:
            pid = tl.program_id(0)
            r, c = (pid // nt) * 128, (pid % nt) * 128
            load_pair_128x256(a_d, b_d, a0, b0, full[0], r, c, 0, a_first, flat_2d)
            if kt >= 2:
                load_pair_128x256(
                    a_d, b_d, a1, b1, full[1], r, c, 256, a_first, flat_2d
                )
            if kt >= 3:
                load_pair_128x256(
                    a_d, b_d, a2, b2, full[2], r, c, 512, a_first, flat_2d
                )
                ph = 1
                for base in range(3, rem, 3):
                    tle.gpu.barrier_wait(empty[0], phaseIdx=ph)
                    load_pair_128x256(
                        a_d, b_d, a0, b0, full[0], r, c, base * 256, a_first, flat_2d
                    )
                    tle.gpu.barrier_wait(empty[1], phaseIdx=ph)
                    load_pair_128x256(
                        a_d,
                        b_d,
                        a1,
                        b1,
                        full[1],
                        r,
                        c,
                        (base + 1) * 256,
                        a_first,
                        flat_2d,
                    )
                    tle.gpu.barrier_wait(empty[2], phaseIdx=ph)
                    load_pair_128x256(
                        a_d,
                        b_d,
                        a2,
                        b2,
                        full[2],
                        r,
                        c,
                        (base + 2) * 256,
                        a_first,
                        flat_2d,
                    )
                    ph += 1
                if kt % 3 >= 1:
                    tle.gpu.barrier_wait(empty[0], phaseIdx=ph)
                    load_pair_128x256(
                        a_d, b_d, a0, b0, full[0], r, c, rem * 256, a_first, flat_2d
                    )
                if kt % 3 >= 2:
                    tle.gpu.barrier_wait(empty[1], phaseIdx=ph)
                    load_pair_128x256(
                        a_d,
                        b_d,
                        a1,
                        b1,
                        full[1],
                        r,
                        c,
                        (rem + 1) * 256,
                        a_first,
                        flat_2d,
                    )

    @triton.jit
    def compute_coop_128x128(
        c_d,
        sa_p,
        sb_p,
        s_sab,
        s_sbb,
        a0,
        a1,
        a2,
        b0,
        b1,
        b2,
        empty,
        full,
        m: tl.constexpr,
        n: tl.constexpr,
        k: tl.constexpr,
        programs: tl.constexpr,
        flat_2d: tl.constexpr,
        wg: tl.constexpr,
    ):
        b_off = tl.program_id(1).to(tl.int64)
        sa_base = sa_p if flat_2d else sa_p + b_off * s_sab
        sb_base = sb_p if flat_2d else sb_p + b_off * s_sbb
        nt: tl.constexpr = (n + 127) // 128
        total: tl.constexpr = ((m + 127) // 128) * nt
        kt: tl.constexpr = k // 256
        p0, p1, p2 = 0, 0, 0
        for pid in range(tl.program_id(0), total, programs):
            tm, tn = pid // nt, pid % nt
            rows = tm * 128 + wg * 64 + tl.arange(0, 64)
            cols = tn * 128 + tl.arange(0, 128)
            # Preload channel scales before the K loop to hide cold-L2 DRAM latency.
            sa = tl.load(sa_base + rows, mask=rows < m, other=0.0)
            sb = tl.load(sb_base + cols, mask=cols < n, other=0.0)
            acc = tl.zeros((64, 128), dtype=tl.float32)
            for _ in range(kt // 3):
                acc = step_128x256(a0, b0, acc, full[0], empty[0], p0, flat_2d, wg)
                p0 += 1
                acc = step_128x256(a1, b1, acc, full[1], empty[1], p1, flat_2d, wg)
                p1 += 1
                acc = step_128x256(a2, b2, acc, full[2], empty[2], p2, flat_2d, wg)
                p2 += 1
            if kt % 3 >= 1:
                acc = step_128x256(a0, b0, acc, full[0], empty[0], p0, flat_2d, wg)
                p0 += 1
            if kt % 3 >= 2:
                acc = step_128x256(a1, b1, acc, full[1], empty[1], p1, flat_2d, wg)
                p1 += 1
            scaled = (acc * sa[:, None] * sb[None, :]).to(tl.bfloat16)
            store_c_tile(c_d, tm * 128 + wg * 64, tn * 128, scaled, 64, 128, flat_2d)

    @triton.jit
    def coop_128x128_fp8_gemm(
        a_d,
        b_d,
        c_d,
        sa_p,
        sb_p,
        s_sab,
        s_sbb,
        m: tl.constexpr,
        n: tl.constexpr,
        k: tl.constexpr,
        programs: tl.constexpr,
        persistent: tl.constexpr,
        a_first: tl.constexpr,
        flat_2d: tl.constexpr,
    ):
        # Three separate 128x256 stages fit 192 KB SMEM while halving barrier_arrive traffic
        # and bypassing tle.gpu.alloc's power-of-two leading-dimension requirement.
        ab_shape: tl.constexpr = [128, 256] if flat_2d else [1, 128, 256]
        a0 = tle.gpu.alloc(ab_shape, tl.float8e4nv)
        a1 = tle.gpu.alloc(ab_shape, tl.float8e4nv)
        a2 = tle.gpu.alloc(ab_shape, tl.float8e4nv)
        b0 = tle.gpu.alloc(ab_shape, tl.float8e4nv)
        b1 = tle.gpu.alloc(ab_shape, tl.float8e4nv)
        b2 = tle.gpu.alloc(ab_shape, tl.float8e4nv)
        # Allocate 4 barrier slots (power of two); A and B share one full barrier per stage.
        full = tle.gpu.alloc_barriers(4, arrive_count=2, expect_bytes=128 * 256)
        empty = tle.gpu.alloc_barriers(4, arrive_count=2, init=tle.gpu.READY)
        tle.gpu.warp_specialize(
            [
                (
                    compute_coop_128x128,
                    (
                        c_d,
                        sa_p,
                        sb_p,
                        s_sab,
                        s_sbb,
                        a0,
                        a1,
                        a2,
                        b0,
                        b1,
                        b2,
                        empty,
                        full,
                        m,
                        n,
                        k,
                        programs,
                        flat_2d,
                        0,
                    ),
                ),
                (
                    compute_coop_128x128,
                    (
                        c_d,
                        sa_p,
                        sb_p,
                        s_sab,
                        s_sbb,
                        a0,
                        a1,
                        a2,
                        b0,
                        b1,
                        b2,
                        empty,
                        full,
                        m,
                        n,
                        k,
                        programs,
                        flat_2d,
                        1,
                    ),
                ),
                (
                    load_coop_128x128,
                    (
                        a_d,
                        b_d,
                        a0,
                        a1,
                        a2,
                        b0,
                        b1,
                        b2,
                        empty,
                        full,
                        m,
                        n,
                        k,
                        programs,
                        persistent,
                        a_first,
                        flat_2d,
                    ),
                ),
            ],
            [4, 1],
            [200, 32],
        )

    @triton.jit
    def load_coop_wide(
        a_d,
        b_d,
        a_sm,
        b_sm,
        empty,
        full_a,
        full_b,
        m: tl.constexpr,
        n: tl.constexpr,
        k: tl.constexpr,
        bm: tl.constexpr,
        bn: tl.constexpr,
        stages: tl.constexpr,
        programs: tl.constexpr,
        flat_2d: tl.constexpr,
    ):
        nt: tl.constexpr = (n + bn - 1) // bn
        total: tl.constexpr = ((m + bm - 1) // bm) * nt
        kt: tl.constexpr = k // 128
        seq = 0
        for pid in range(tl.program_id(0), total, programs):
            r, c = (pid // nt) * bm, (pid % nt) * bn
            for kb in range(kt):
                slot = seq % stages
                phase = seq // stages
                tle.gpu.barrier_wait(empty[slot], phaseIdx=phase)
                tma_load_tile(
                    b_d, b_sm.slot(slot), c, kb * 128, full_b[slot], bn, 128, flat_2d
                )
                tma_load_tile(
                    a_d, a_sm.slot(slot), r, kb * 128, full_a[slot], bm, 128, flat_2d
                )
                seq += 1

    @triton.jit
    def compute_coop_wide(
        c_d,
        sa_p,
        sb_p,
        s_sab,
        s_sbb,
        a_sm,
        b_sm,
        empty,
        full_a,
        full_b,
        m: tl.constexpr,
        n: tl.constexpr,
        k: tl.constexpr,
        stages: tl.constexpr,
        programs: tl.constexpr,
        wide_m: tl.constexpr,
        flat_2d: tl.constexpr,
        wg: tl.constexpr,
    ):
        # Share one 64x128 partial across two 64x128 FP32 accumulators (0 register spills).
        b_off = tl.program_id(1).to(tl.int64)
        sa_base = sa_p if flat_2d else sa_p + b_off * s_sab
        sb_base = sb_p if flat_2d else sb_p + b_off * s_sbb
        bm: tl.constexpr = 256 if wide_m else 128
        bn: tl.constexpr = 128 if wide_m else 256
        nt: tl.constexpr = (n + bn - 1) // bn
        total: tl.constexpr = ((m + bm - 1) // bm) * nt
        seq = 0
        for pid in range(tl.program_id(0), total, programs):
            tm, tn = pid // nt, pid % nt
            acc0 = tl.zeros((64, 128), dtype=tl.float32)
            acc1 = tl.zeros((64, 128), dtype=tl.float32)
            for _ in range(k // 256):
                s0, ph0 = seq % stages, seq // stages
                s1, ph1 = (seq + 1) % stages, (seq + 1) // stages
                tle.gpu.barrier_wait(full_b[s0], phaseIdx=ph0)
                tle.gpu.barrier_wait(full_a[s0], phaseIdx=ph0)
                a0_t = smem_2d(a_sm, s0, flat_2d)
                b0_t = smem_2d(b_sm, s0, flat_2d)
                if wide_m:
                    p0 = tle.gpu.wgmma(
                        a0_t.subslice(wg * 128, 64, 0),
                        b0_t,
                        trans_b=True,
                        max_num_imprecise_acc=256,
                    )
                else:
                    p0 = tle.gpu.wgmma(
                        a0_t.subslice(wg * 64, 64, 0),
                        b0_t.subslice(0, 128, 0),
                        trans_b=True,
                        max_num_imprecise_acc=256,
                    )
                tle.gpu.barrier_wait(full_b[s1], phaseIdx=ph1)
                tle.gpu.barrier_wait(full_a[s1], phaseIdx=ph1)
                a1_t = smem_2d(a_sm, s1, flat_2d)
                b1_t = smem_2d(b_sm, s1, flat_2d)
                if wide_m:
                    p0 = tle.gpu.wgmma(
                        a1_t.subslice(wg * 128, 64, 0),
                        b1_t,
                        acc=p0,
                        trans_b=True,
                        max_num_imprecise_acc=256,
                    )
                else:
                    p0 = tle.gpu.wgmma(
                        a1_t.subslice(wg * 64, 64, 0),
                        b1_t.subslice(0, 128, 0),
                        acc=p0,
                        trans_b=True,
                        max_num_imprecise_acc=256,
                    )
                p0 = tle.gpu.wgmma_wait(0, p0)
                acc0 += p0
                if wide_m:
                    p1 = tle.gpu.wgmma(
                        a0_t.subslice(wg * 128 + 64, 64, 0),
                        b0_t,
                        trans_b=True,
                        max_num_imprecise_acc=256,
                    )
                    p1 = tle.gpu.wgmma(
                        a1_t.subslice(wg * 128 + 64, 64, 0),
                        b1_t,
                        acc=p1,
                        trans_b=True,
                        max_num_imprecise_acc=256,
                    )
                else:
                    p1 = tle.gpu.wgmma(
                        a0_t.subslice(wg * 64, 64, 0),
                        b0_t.subslice(128, 128, 0),
                        trans_b=True,
                        max_num_imprecise_acc=256,
                    )
                    p1 = tle.gpu.wgmma(
                        a1_t.subslice(wg * 64, 64, 0),
                        b1_t.subslice(128, 128, 0),
                        acc=p1,
                        trans_b=True,
                        max_num_imprecise_acc=256,
                    )
                p1 = tle.gpu.wgmma_wait(1, p1)
                tle.gpu.barrier_arrive(empty[s0], phaseIdx=ph0)
                p1 = tle.gpu.wgmma_wait(0, p1)
                tle.gpu.barrier_arrive(empty[s1], phaseIdx=ph1)
                acc1 += p1
                seq += 2
            if wide_m:
                cols = tn * 128 + tl.arange(0, 128)
                sb = tl.load(sb_base + cols, mask=cols < n, other=0.0)[None, :]
                r0 = tm * 256 + wg * 128 + tl.arange(0, 64)
                sa0 = tl.load(sa_base + r0, mask=r0 < m, other=0.0)[:, None]
                store_c_tile(
                    c_d,
                    tm * 256 + wg * 128,
                    tn * 128,
                    (acc0 * sa0 * sb).to(tl.bfloat16),
                    64,
                    128,
                    flat_2d,
                )
                r1 = r0 + 64
                sa1 = tl.load(sa_base + r1, mask=r1 < m, other=0.0)[:, None]
                store_c_tile(
                    c_d,
                    tm * 256 + wg * 128 + 64,
                    tn * 128,
                    (acc1 * sa1 * sb).to(tl.bfloat16),
                    64,
                    128,
                    flat_2d,
                )
            else:
                rows = tm * 128 + wg * 64 + tl.arange(0, 64)
                sa = tl.load(sa_base + rows, mask=rows < m, other=0.0)[:, None]
                c0 = tn * 256 + tl.arange(0, 128)
                sb0 = tl.load(sb_base + c0, mask=c0 < n, other=0.0)[None, :]
                store_c_tile(
                    c_d,
                    tm * 128 + wg * 64,
                    tn * 256,
                    (acc0 * sa * sb0).to(tl.bfloat16),
                    64,
                    128,
                    flat_2d,
                )
                c1 = c0 + 128
                sb1 = tl.load(sb_base + c1, mask=c1 < n, other=0.0)[None, :]
                store_c_tile(
                    c_d,
                    tm * 128 + wg * 64,
                    tn * 256 + 128,
                    (acc1 * sa * sb1).to(tl.bfloat16),
                    64,
                    128,
                    flat_2d,
                )

    @triton.jit
    def coop_wide_fp8_gemm(
        a_d,
        b_d,
        c_d,
        sa_p,
        sb_p,
        s_sab,
        s_sbb,
        m: tl.constexpr,
        n: tl.constexpr,
        k: tl.constexpr,
        stages: tl.constexpr,
        programs: tl.constexpr,
        wide_m: tl.constexpr,
        flat_2d: tl.constexpr,
    ):
        bm: tl.constexpr = 256 if wide_m else 128
        bn: tl.constexpr = 128 if wide_m else 256
        a_shape: tl.constexpr = [stages, bm, 128] if flat_2d else [stages, 1, bm, 128]
        b_shape: tl.constexpr = [stages, bn, 128] if flat_2d else [stages, 1, bn, 128]
        a_sm = tle.gpu.alloc(a_shape, tl.float8e4nv)
        b_sm = tle.gpu.alloc(b_shape, tl.float8e4nv)
        full_a = tle.gpu.alloc_barriers(stages, arrive_count=1, expect_bytes=bm * 128)
        full_b = tle.gpu.alloc_barriers(stages, arrive_count=1, expect_bytes=bn * 128)
        empty = tle.gpu.alloc_barriers(stages, arrive_count=2, init=tle.gpu.READY)
        tle.gpu.warp_specialize(
            [
                (
                    compute_coop_wide,
                    (
                        c_d,
                        sa_p,
                        sb_p,
                        s_sab,
                        s_sbb,
                        a_sm,
                        b_sm,
                        empty,
                        full_a,
                        full_b,
                        m,
                        n,
                        k,
                        stages,
                        programs,
                        wide_m,
                        flat_2d,
                        0,
                    ),
                ),
                (
                    compute_coop_wide,
                    (
                        c_d,
                        sa_p,
                        sb_p,
                        s_sab,
                        s_sbb,
                        a_sm,
                        b_sm,
                        empty,
                        full_a,
                        full_b,
                        m,
                        n,
                        k,
                        stages,
                        programs,
                        wide_m,
                        flat_2d,
                        1,
                    ),
                ),
                (
                    load_coop_wide,
                    (
                        a_d,
                        b_d,
                        a_sm,
                        b_sm,
                        empty,
                        full_a,
                        full_b,
                        m,
                        n,
                        k,
                        bm,
                        bn,
                        stages,
                        programs,
                        flat_2d,
                    ),
                ),
            ],
            [4, 1],
            [232, 40],
        )

    @triton.jit
    def load_piggy_64x128(
        a_d,
        at_d,
        b_d,
        a_sm,
        at_sm,
        b_sm,
        empty,
        full_a,
        full_at,
        full_b,
        m: tl.constexpr,
        k: tl.constexpr,
        bk: tl.constexpr,
        stages: tl.constexpr,
        has_tail: tl.constexpr,
        flat_2d: tl.constexpr,
    ):
        pid = tl.program_id(0)
        mt: tl.constexpr = m // 64
        tm, tn = pid % mt, pid // mt
        is_last = tm == mt - 1
        tail_r: tl.constexpr = mt * 64
        for kb in range(k // bk):
            slot = kb % stages
            phase = kb // stages
            tle.gpu.barrier_wait(empty[slot], phaseIdx=phase)
            tma_load_tile(
                b_d, b_sm.slot(slot), tn * 128, kb * bk, full_b[slot], 128, bk, flat_2d
            )
            tma_load_tile(
                a_d, a_sm.slot(slot), tm * 64, kb * bk, full_a[slot], 64, bk, flat_2d
            )
            if has_tail:
                if is_last:
                    tma_load_tile(
                        at_d,
                        at_sm.slot(slot),
                        tail_r,
                        kb * bk,
                        full_at[slot],
                        16,
                        bk,
                        flat_2d,
                    )

    @triton.jit
    def compute_piggy_body(
        c_d,
        sa,
        sb,
        a_sm,
        b_sm,
        empty,
        full_a,
        full_b,
        tm,
        tn,
        k: tl.constexpr,
        bk: tl.constexpr,
        stages: tl.constexpr,
        unroll_w: tl.constexpr,
        flat_2d: tl.constexpr,
        wg: tl.constexpr,
    ):
        acc_b = tl.zeros((64, 64), dtype=tl.float32)
        kt: tl.constexpr = k // bk
        for grp in range(kt // unroll_w):
            base = grp * unroll_w
            s0, ph0 = base % stages, base // stages
            tle.gpu.barrier_wait(full_b[s0], phaseIdx=ph0)
            tle.gpu.barrier_wait(full_a[s0], phaseIdx=ph0)
            prev = tle.gpu.wgmma(
                smem_2d(a_sm, s0, flat_2d),
                smem_2d(b_sm, s0, flat_2d).subslice(wg * 64, 64, 0),
                trans_b=True,
                max_num_imprecise_acc=bk,
            )
            for j in tl.static_range(1, unroll_w):
                idx = base + j
                sl, ph = idx % stages, idx // stages
                psl, pph = (idx - 1) % stages, (idx - 1) // stages
                tle.gpu.barrier_wait(full_b[sl], phaseIdx=ph)
                tle.gpu.barrier_wait(full_a[sl], phaseIdx=ph)
                cur = tle.gpu.wgmma(
                    smem_2d(a_sm, sl, flat_2d),
                    smem_2d(b_sm, sl, flat_2d).subslice(wg * 64, 64, 0),
                    trans_b=True,
                    max_num_imprecise_acc=bk,
                )
                prev = tle.gpu.wgmma_wait(1, prev)
                tle.gpu.barrier_arrive(empty[psl], phaseIdx=pph)
                acc_b += prev
                prev = cur
            last = base + unroll_w - 1
            prev = tle.gpu.wgmma_wait(0, prev)
            tle.gpu.barrier_arrive(empty[last % stages], phaseIdx=last // stages)
            acc_b += prev
        store_c_tile(
            c_d,
            tm * 64,
            tn * 128 + wg * 64,
            (acc_b * sa[:, None] * sb[None, :]).to(tl.bfloat16),
            64,
            64,
            flat_2d,
        )

    @triton.jit
    def compute_piggy_64x128(
        c_d,
        c_p,
        sa_p,
        sb_p,
        s_cb,
        s_sab,
        s_sbb,
        a_sm,
        at_sm,
        b_sm,
        empty,
        full_a,
        full_at,
        full_b,
        m: tl.constexpr,
        n: tl.constexpr,
        k: tl.constexpr,
        out_sm: tl.constexpr,
        bk: tl.constexpr,
        stages: tl.constexpr,
        unroll_w: tl.constexpr,
        has_tail: tl.constexpr,
        flat_2d: tl.constexpr,
        wg: tl.constexpr,
    ):
        b_off = tl.program_id(1).to(tl.int64)
        sa_base = sa_p if flat_2d else sa_p + b_off * s_sab
        sb_base = sb_p if flat_2d else sb_p + b_off * s_sbb
        pid = tl.program_id(0)
        mt: tl.constexpr = m // 64
        tm, tn = pid % mt, pid // mt
        rows = tm * 64 + tl.arange(0, 64)
        cols = tn * 128 + wg * 64 + tl.arange(0, 64)
        sa = tl.load(sa_base + rows, mask=rows < m, other=0.0)
        sb = tl.load(sb_base + cols, mask=cols < n, other=0.0)
        if has_tail:
            if tm == mt - 1:
                # Fold up to 16 trailing rows into the final M-tile CTAs to reuse b_sm in one wave.
                tail_r: tl.constexpr = mt * 64
                t_rows = tail_r + tl.arange(0, 16)
                t_cols = tn * 128 + wg * 64 + tl.arange(0, 64)
                t_sa = tl.load(sa_base + t_rows, mask=t_rows < m, other=0.0)[None, :]
                t_sb = tl.load(sb_base + t_cols, mask=t_cols < n, other=0.0)[:, None]
                acc_m = tl.zeros((64, 64), dtype=tl.float32)
                acc_t = tl.zeros((64, 16), dtype=tl.float32)
                for kb in range(k // bk):
                    slot, phase = kb % stages, kb // stages
                    tle.gpu.barrier_wait(full_b[slot], phaseIdx=phase)
                    tle.gpu.barrier_wait(full_a[slot], phaseIdx=phase)
                    tle.gpu.barrier_wait(full_at[slot], phaseIdx=phase)
                    b_half = smem_2d(b_sm, slot, flat_2d).subslice(wg * 64, 64, 0)
                    p_m = tle.gpu.wgmma(
                        smem_2d(a_sm, slot, flat_2d),
                        b_half,
                        trans_b=True,
                        max_num_imprecise_acc=bk,
                    )
                    p_t = tle.gpu.wgmma(
                        b_half,
                        smem_2d(at_sm, slot, flat_2d),
                        trans_b=True,
                        max_num_imprecise_acc=bk,
                    )
                    p_m = tle.gpu.wgmma_wait(1, p_m)
                    acc_m += p_m
                    p_t = tle.gpu.wgmma_wait(0, p_t)
                    tle.gpu.barrier_arrive(empty[slot], phaseIdx=phase)
                    acc_t += p_t
                store_c_tile(
                    c_d,
                    tm * 64,
                    tn * 128 + wg * 64,
                    (acc_m * sa[:, None] * sb[None, :]).to(tl.bfloat16),
                    64,
                    64,
                    flat_2d,
                )
                c_base = c_p if flat_2d else c_p + b_off * s_cb
                t_off = t_rows[None, :].to(tl.int64) * out_sm + t_cols[:, None].to(
                    tl.int64
                )
                tl.store(
                    c_base + t_off,
                    (acc_t * t_sa * t_sb).to(tl.bfloat16),
                    mask=(t_rows[None, :] < m) & (t_cols[:, None] < n),
                )
            else:
                compute_piggy_body(
                    c_d,
                    sa,
                    sb,
                    a_sm,
                    b_sm,
                    empty,
                    full_a,
                    full_b,
                    tm,
                    tn,
                    k,
                    bk,
                    stages,
                    unroll_w,
                    flat_2d,
                    wg,
                )
        else:
            compute_piggy_body(
                c_d,
                sa,
                sb,
                a_sm,
                b_sm,
                empty,
                full_a,
                full_b,
                tm,
                tn,
                k,
                bk,
                stages,
                unroll_w,
                flat_2d,
                wg,
            )

    @triton.jit
    def piggy_64x128_fp8_gemm(
        a_d,
        at_d,
        b_d,
        c_d,
        c_p,
        sa_p,
        sb_p,
        s_cb,
        s_sab,
        s_sbb,
        m: tl.constexpr,
        n: tl.constexpr,
        k: tl.constexpr,
        out_sm: tl.constexpr,
        bk: tl.constexpr,
        stages: tl.constexpr,
        unroll_w: tl.constexpr,
        has_tail: tl.constexpr,
        flat_2d: tl.constexpr,
    ):
        tail_stages: tl.constexpr = stages if has_tail else 1
        a_shape: tl.constexpr = [stages, 64, bk] if flat_2d else [stages, 1, 64, bk]
        at_shape: tl.constexpr = (
            [tail_stages, 16, bk] if flat_2d else [tail_stages, 1, 16, bk]
        )
        b_shape: tl.constexpr = [stages, 128, bk] if flat_2d else [stages, 1, 128, bk]
        a_sm = tle.gpu.alloc(a_shape, tl.float8e4nv)
        at_sm = tle.gpu.alloc(at_shape, tl.float8e4nv)
        b_sm = tle.gpu.alloc(b_shape, tl.float8e4nv)
        full_a = tle.gpu.alloc_barriers(stages, arrive_count=1, expect_bytes=64 * bk)
        full_at = tle.gpu.alloc_barriers(
            tail_stages, arrive_count=1, expect_bytes=16 * bk
        )
        full_b = tle.gpu.alloc_barriers(stages, arrive_count=1, expect_bytes=128 * bk)
        empty = tle.gpu.alloc_barriers(stages, arrive_count=2, init=tle.gpu.READY)
        tle.gpu.warp_specialize(
            [
                (
                    compute_piggy_64x128,
                    (
                        c_d,
                        c_p,
                        sa_p,
                        sb_p,
                        s_cb,
                        s_sab,
                        s_sbb,
                        a_sm,
                        at_sm,
                        b_sm,
                        empty,
                        full_a,
                        full_at,
                        full_b,
                        m,
                        n,
                        k,
                        out_sm,
                        bk,
                        stages,
                        unroll_w,
                        has_tail,
                        flat_2d,
                        0,
                    ),
                ),
                (
                    compute_piggy_64x128,
                    (
                        c_d,
                        c_p,
                        sa_p,
                        sb_p,
                        s_cb,
                        s_sab,
                        s_sbb,
                        a_sm,
                        at_sm,
                        b_sm,
                        empty,
                        full_a,
                        full_at,
                        full_b,
                        m,
                        n,
                        k,
                        out_sm,
                        bk,
                        stages,
                        unroll_w,
                        has_tail,
                        flat_2d,
                        1,
                    ),
                ),
                (
                    load_piggy_64x128,
                    (
                        a_d,
                        at_d,
                        b_d,
                        a_sm,
                        at_sm,
                        b_sm,
                        empty,
                        full_a,
                        full_at,
                        full_b,
                        m,
                        k,
                        bk,
                        stages,
                        has_tail,
                        flat_2d,
                    ),
                ),
            ],
            [4, 1],
            [192, 32],
        )

    @lru_cache(maxsize=256)
    def select_cooperative_spec(
        device_index: int, rows: int, cols: int, reduction: int
    ) -> tuple[str, int, int]:
        """Pick a cooperative tile geometry by minimizing effective wave area."""
        sm_count = device_sm_count(device_index)
        tiles_128 = cdiv_int(rows, 128) * cdiv_int(cols, 128)
        body_tiles = (rows // 64) * (cols // 128)
        if (
            rows >= 64
            and rows % 64 <= PIGGY_MAX_TAIL_ROWS
            and cols % 128 == 0
            and reduction >= 768
            and reduction % 128 == 0
            and tiles_128 * PIGGY_UNDERFILL_DENOMINATOR
            < sm_count * PIGGY_UNDERFILL_NUMERATOR
            and tiles_128 < body_tiles <= sm_count
        ):
            return "piggy", body_tiles, 4
        t_128x256 = cdiv_int(rows, 128) * cdiv_int(cols, 256)
        t_256x128 = cdiv_int(rows, 256) * cdiv_int(cols, 128)
        prefer_wide_m = 0 if cols > 1024 else 1
        # Wide tiles carry 0.75x the TMA traffic per FLOP compared to 128x128.
        c_128 = (cdiv_int(tiles_128, sm_count) * 128 * 128, tiles_128, 0)
        c_128x256 = (
            cdiv_int(t_128x256, sm_count) * 128 * 256 * WIDE_TILE_TMA_FACTOR,
            t_128x256,
            1 - prefer_wide_m,
        )
        c_256x128 = (
            cdiv_int(t_256x128, sm_count) * 256 * 128 * WIDE_TILE_TMA_FACTOR,
            t_256x128,
            prefer_wide_m,
        )
        best = min(
            (c_128, "128x128", min(tiles_128, sm_count), 3),
            (c_128x256, "128x256", min(t_128x256, sm_count), 4),
            (c_256x128, "256x128", min(t_256x128, sm_count), 4),
        )
        return best[1], best[2], best[3]

    def build_cooperative_launch(
        activation: torch.Tensor,
        weight: torch.Tensor,
        row_scale: torch.Tensor,
        col_scale: torch.Tensor,
        output: torch.Tensor,
        batch: int,
        rows: int,
        cols: int,
        reduction: int,
        a_strides: tuple[int, int, int],
        b_strides: tuple[int, int, int],
        c_strides: tuple[int, int, int],
    ):
        dev = activation.device.index
        variant, programs, stages = select_cooperative_spec(dev, rows, cols, reduction)
        if variant != "piggy" and reduction % 256 != 0:
            return None
        flat_2d = batch == 1
        s_sab = 0 if flat_2d else row_scale.stride(0)
        s_sbb = 0 if flat_2d else col_scale.stride(0)
        s_cb = 0 if flat_2d else c_strides[0]
        a_shape = (rows, reduction) if flat_2d else (batch, rows, reduction)
        b_shape = (cols, reduction) if flat_2d else (batch, cols, reduction)
        c_shape = (rows, cols) if flat_2d else (batch, rows, cols)
        a_st = (a_strides[1], 1) if flat_2d else (a_strides[0], a_strides[1], 1)
        b_st = (b_strides[2], 1) if flat_2d else (b_strides[0], b_strides[2], 1)
        c_st = (c_strides[1], 1) if flat_2d else (c_strides[0], c_strides[1], 1)
        align = (
            row_scale.data_ptr() % 16,
            col_scale.data_ptr() % 16,
            s_sab % 16,
            s_sbb % 16,
        )
        base_key = (dev, flat_2d, rows, cols, reduction, a_st, b_st, c_st, align)
        grid = (programs, batch, 1)
        if variant == "piggy":
            has_tail = rows % 64 != 0
            bk = 256 if reduction >= 1024 and reduction % 256 == 0 else 128
            unroll_w = 4 if bk == 256 and (reduction // bk) % 4 == 0 else 1
            a_blk = (64, bk) if flat_2d else (1, 64, bk)
            at_blk = (16, bk) if flat_2d else (1, 16, bk)
            b_blk = (128, bk) if flat_2d else (1, 128, bk)
            c_blk = (64, 64) if flat_2d else (1, 64, 64)
            a_d = TensorDescriptor(activation, a_shape, a_st, a_blk)
            at_d = TensorDescriptor(activation, a_shape, a_st, at_blk)
            b_d = TensorDescriptor(weight, b_shape, b_st, b_blk)
            c_d = TensorDescriptor(output, c_shape, c_st, c_blk)
            args = (
                a_d,
                at_d,
                b_d,
                c_d,
                output,
                row_scale,
                col_scale,
                s_cb,
                s_sab,
                s_sbb,
                rows,
                cols,
                reduction,
                c_strides[1],
                bk,
                stages,
                unroll_w,
                has_tail,
                flat_2d,
            )
            key = (piggy_64x128_fp8_gemm, *base_key, bk, s_cb % 16)
            return piggy_64x128_fp8_gemm, grid, args, key
        elif variant == "128x128":
            persistent = cdiv_int(rows, 128) * cdiv_int(cols, 128) > programs
            a_first = rows >= cols
            ab_blk = (128, 256) if flat_2d else (1, 128, 256)
            c_blk = (64, 128) if flat_2d else (1, 64, 128)
            a_d = TensorDescriptor(activation, a_shape, a_st, ab_blk)
            b_d = TensorDescriptor(weight, b_shape, b_st, ab_blk)
            c_d = TensorDescriptor(output, c_shape, c_st, c_blk)
            args = (
                a_d,
                b_d,
                c_d,
                row_scale,
                col_scale,
                s_sab,
                s_sbb,
                rows,
                cols,
                reduction,
                programs,
                persistent,
                a_first,
                flat_2d,
            )
            return (
                coop_128x128_fp8_gemm,
                grid,
                args,
                (coop_128x128_fp8_gemm, *base_key, persistent, a_first),
            )
        else:
            wide_m = variant == "256x128"
            bm, bn = (256, 128) if wide_m else (128, 256)
            a_blk = (bm, 128) if flat_2d else (1, bm, 128)
            b_blk = (bn, 128) if flat_2d else (1, bn, 128)
            c_blk = (64, 128) if flat_2d else (1, 64, 128)
            a_d = TensorDescriptor(activation, a_shape, a_st, a_blk)
            b_d = TensorDescriptor(weight, b_shape, b_st, b_blk)
            c_d = TensorDescriptor(output, c_shape, c_st, c_blk)
            args = (
                a_d,
                b_d,
                c_d,
                row_scale,
                col_scale,
                s_sab,
                s_sbb,
                rows,
                cols,
                reduction,
                stages,
                programs,
                wide_m,
                flat_2d,
            )
            return (
                coop_wide_fp8_gemm,
                grid,
                args,
                (coop_wide_fp8_gemm, *base_key, wide_m),
            )

else:
    build_cooperative_launch = None
