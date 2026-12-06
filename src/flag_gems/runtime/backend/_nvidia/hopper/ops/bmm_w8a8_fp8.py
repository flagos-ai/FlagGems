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

from flag_gems.ops.bmm_w8a8_fp8 import bmm_w8a8_fp8 as block_scaled_bmm
from flag_gems.runtime import torch_device_fn

# Gluon requires Triton 3.6+ (flagtree 0.7+); older builds stay on the Triton path.
try:
    from .channel_fp8_gemm import build_cooperative_launch
except ImportError:
    build_cooperative_launch = None


logger = logging.getLogger(__name__)
FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
OUT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
LAUNCH_CACHE_CAPACITY = 256
TMA_ALIGNMENT_BYTES = 16
launch_cache = OrderedDict()
cache_lock = Lock()


def launch_cached(kernel, grid, args, key, stages: int) -> None:
    """Reuse compiled Triton/Gluon kernels by shape, stride, dtype, and alignment."""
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


def bmm_w8a8_fp8(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    block_size: tuple[int, int, int] = (128, 128, 128),
    out_dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Channel-wise FP8 BMM for block_size=(1, 1, K); delegates other block sizes."""
    logger.debug("GEMS NVIDIA HOPPER BMM_W8A8_FP8")
    if A.ndim != 3 or B.ndim != 3:
        raise ValueError("Expected batched 3D FP8 matrices")
    batch, rows, reduction = A.shape
    if tuple(block_size) != (1, 1, reduction):
        return block_scaled_bmm(A, B, A_scale, B_scale, block_size, out_dtype, out)

    cols = B.shape[2]
    if A.dtype not in FP8_DTYPES or B.dtype not in FP8_DTYPES:
        raise TypeError("Both operands must be FP8")
    if out_dtype not in OUT_DTYPES:
        raise TypeError("Expected FP16, BF16, or FP32 output dtype")
    if B.shape[:2] != (batch, reduction):
        raise ValueError("Input batch and reduction dimensions must match")
    if A_scale.shape != (batch, rows, 1) or B_scale.shape != (batch, 1, cols):
        raise ValueError("Expected channel scales of shape (B, M, 1) and (B, 1, N)")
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
