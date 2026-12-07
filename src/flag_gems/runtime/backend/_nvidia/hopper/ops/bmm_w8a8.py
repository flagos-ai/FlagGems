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

# Gluon requires Triton 3.6+ (flagtree 0.7+); older builds stay on the Triton path.
try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language.nvidia.hopper import (
        fence_async_shared,
        mbarrier,
        tma,
        warpgroup_mma,
        warpgroup_mma_init,
        warpgroup_mma_wait,
    )
    from triton.experimental.gluon.nvidia.hopper import (
        TensorDescriptor as GluonTensorDescriptor,
    )

    HAS_GLUON = True
except ImportError:
    HAS_GLUON = False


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

    logger.debug("GEMS NVIDIA HOPPER BMM_W8A8 FP8")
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


if HAS_GLUON:
    WIDE_TILE_TMA_FACTOR = 0.90
    PIGGY_MAX_TAIL_ROWS = 16
    PIGGY_UNDERFILL_NUMERATOR = 3
    PIGGY_UNDERFILL_DENOMINATOR = 4

    def cdiv_int(num: int, den: int) -> int:
        return (num + den - 1) // den

    @lru_cache(maxsize=16)
    def device_sm_count(device_index: int) -> int:
        return torch.cuda.get_device_properties(device_index).multi_processor_count

    @lru_cache(maxsize=32)
    def cached_mma_shared_layout(
        block: tuple[int, ...], is_bf16: bool
    ) -> gl.NVMMASharedLayout:
        return gl.NVMMASharedLayout.get_default_for(
            block, gl.bfloat16 if is_bf16 else gl.float8e4nv
        )

    def make_tma_desc(
        tensor: torch.Tensor,
        shape: tuple[int, ...],
        strides: tuple[int, ...],
        block: tuple[int, ...],
        is_bf16: bool = False,
    ) -> GluonTensorDescriptor:
        return GluonTensorDescriptor(
            tensor, shape, strides, block, cached_mma_shared_layout(block, is_bf16)
        )

    @gluon.jit
    def smem_2d(sm, slot, flat_2d: gl.constexpr):
        desc = sm.index(slot)
        return desc if flat_2d else desc.reshape((sm.shape[2], sm.shape[3]))

    @gluon.jit
    def issue_tma_ab(
        a_d,
        b_d,
        a_sm,
        b_sm,
        bar,
        r_off,
        c_off,
        k_off,
        slot,
        nbytes: gl.constexpr,
        flat_2d: gl.constexpr,
    ):
        mbarrier.expect(bar, nbytes)
        if flat_2d:
            tma.async_copy_global_to_shared(b_d, [c_off, k_off], bar, b_sm.index(slot))
            tma.async_copy_global_to_shared(a_d, [r_off, k_off], bar, a_sm.index(slot))
        else:
            b_id = gl.program_id(1)
            tma.async_copy_global_to_shared(
                b_d, [b_id, c_off, k_off], bar, b_sm.index(slot)
            )
            tma.async_copy_global_to_shared(
                a_d, [b_id, r_off, k_off], bar, a_sm.index(slot)
            )

    @gluon.jit
    def issue_piggy_tma(
        a_d,
        at_d,
        b_d,
        a_sm,
        at_sm,
        b_sm,
        bar,
        r_off,
        tail_r: gl.constexpr,
        c_off,
        k_off,
        slot,
        is_last,
        flat_2d: gl.constexpr,
    ):
        if is_last:
            issue_tma_ab(
                a_d,
                b_d,
                a_sm,
                b_sm,
                bar,
                r_off,
                c_off,
                k_off,
                slot,
                (64 + 16 + 128) * 128,
                flat_2d,
            )
            if flat_2d:
                tma.async_copy_global_to_shared(
                    at_d, [tail_r, k_off], bar, at_sm.index(slot)
                )
            else:
                tma.async_copy_global_to_shared(
                    at_d, [gl.program_id(1), tail_r, k_off], bar, at_sm.index(slot)
                )
        else:
            issue_tma_ab(
                a_d,
                b_d,
                a_sm,
                b_sm,
                bar,
                r_off,
                c_off,
                k_off,
                slot,
                (64 + 128) * 128,
                flat_2d,
            )

    @gluon.jit
    def tma_store_c(
        c_d,
        c_slot,
        r_off,
        c_off,
        tile_bf16,
        wait_before: gl.constexpr,
        flat_2d: gl.constexpr,
    ):
        if wait_before:
            tma.store_wait(0)
        if flat_2d:
            c_slot.store(tile_bf16)
            fence_async_shared()
            tma.async_copy_shared_to_global(c_d, [r_off, c_off], c_slot)
        else:
            c_slot.reshape((c_slot.shape[1], c_slot.shape[2])).store(tile_bf16)
            fence_async_shared()
            # Explicit partition barrier avoids Triton 3.6 dropping bar.sync after memdesc reshape.
            gl.thread_barrier()
            tma.async_copy_shared_to_global(
                c_d, [gl.program_id(1), r_off, c_off], c_slot
            )

    @gluon.jit
    def load_coop_tile(
        a_d,
        b_d,
        a_sm,
        b_sm,
        empty,
        full,
        m: gl.constexpr,
        n: gl.constexpr,
        k: gl.constexpr,
        bm: gl.constexpr,
        bn: gl.constexpr,
        stages: gl.constexpr,
        programs: gl.constexpr,
        persistent: gl.constexpr,
        flat_2d: gl.constexpr,
    ):
        nt: gl.constexpr = (n + bn - 1) // bn
        kt: gl.constexpr = k // 128
        nbytes: gl.constexpr = (bm + bn) * 128
        if persistent:
            total: gl.constexpr = ((m + bm - 1) // bm) * nt
            seq = 0
            for pid in range(gl.program_id(0), total, programs):
                tm, tn = pid // nt, pid % nt
                for kb in range(kt):
                    slot = seq % stages
                    phase = (seq // stages) % 2
                    mbarrier.wait(empty.index(slot), phase ^ 1, pred=seq >= stages)
                    issue_tma_ab(
                        a_d,
                        b_d,
                        a_sm,
                        b_sm,
                        full.index(slot),
                        tm * bm,
                        tn * bn,
                        kb * 128,
                        slot,
                        nbytes,
                        flat_2d,
                    )
                    seq += 1
        else:
            pid = gl.program_id(0)
            tm, tn = pid // nt, pid % nt
            for kb in gl.static_range(stages):
                issue_tma_ab(
                    a_d,
                    b_d,
                    a_sm,
                    b_sm,
                    full.index(kb),
                    tm * bm,
                    tn * bn,
                    kb * 128,
                    kb,
                    nbytes,
                    flat_2d,
                )
            for kb in range(stages, kt):
                slot = kb % stages
                phase = (kb // stages) % 2
                mbarrier.wait(empty.index(slot), phase ^ 1)
                issue_tma_ab(
                    a_d,
                    b_d,
                    a_sm,
                    b_sm,
                    full.index(slot),
                    tm * bm,
                    tn * bn,
                    kb * 128,
                    slot,
                    nbytes,
                    flat_2d,
                )

    @gluon.jit
    def compute_coop_128x128(
        c_d,
        sa_p,
        sb_p,
        s_sab,
        s_sbb,
        a_sm,
        b_sm,
        c_sm,
        empty,
        full,
        m: gl.constexpr,
        n: gl.constexpr,
        k: gl.constexpr,
        stages: gl.constexpr,
        programs: gl.constexpr,
        k_group: gl.constexpr,
        flat_2d: gl.constexpr,
        wg: gl.constexpr,
    ):
        mma_l: gl.constexpr = gl.NVMMADistributedLayout(
            version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 128, 32]
        )
        b_off = gl.program_id(1).to(gl.int64)
        sa_base = sa_p if flat_2d else sa_p + b_off * s_sab
        sb_base = sb_p if flat_2d else sb_p + b_off * s_sbb
        nt: gl.constexpr = (n + 127) // 128
        total: gl.constexpr = ((m + 127) // 128) * nt
        seq = 0
        for pid in range(gl.program_id(0), total, programs):
            tm, tn = pid // nt, pid % nt
            rows = (
                tm * 128 + wg * 64 + gl.arange(0, 64, layout=gl.SliceLayout(1, mma_l))
            )
            cols = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, mma_l))
            # Preload channel scales before the K loop to hide cold-L2 DRAM latency.
            sa = gl.load(sa_base + rows, rows < m, 0.0)
            sb = gl.load(sb_base + cols, cols < n, 0.0)
            acc = gl.full((64, 128), 0, gl.float32, layout=mma_l)
            for _ in range(k // (128 * k_group)):
                partial = warpgroup_mma_init(
                    gl.full((64, 128), 0, gl.float32, layout=mma_l)
                )
                for j in gl.static_range(k_group):
                    slot = (seq + j) % stages
                    phase = ((seq + j) // stages) % 2
                    mbarrier.wait(full.index(slot), phase)
                    partial = warpgroup_mma(
                        smem_2d(a_sm, slot, flat_2d).slice(wg * 64, 64, 0),
                        smem_2d(b_sm, slot, flat_2d).permute((1, 0)),
                        partial,
                        use_acc=j != 0,
                        is_async=True,
                    )
                    if j > 0:
                        partial = warpgroup_mma_wait(1, deps=(partial,))
                        mbarrier.arrive(empty.index((seq + j - 1) % stages))
                partial = warpgroup_mma_wait(0, deps=(partial,))
                # Release the SMEM stage before FP32 promotion so TMA overlaps FADD.
                mbarrier.arrive(empty.index((seq + k_group - 1) % stages))
                acc += partial
                seq += k_group
            scaled = (acc * sa[:, None] * sb[None, :]).to(gl.bfloat16)
            tma_store_c(
                c_d, c_sm.index(wg), tm * 128 + wg * 64, tn * 128, scaled, True, flat_2d
            )
        tma.store_wait(0)

    @gluon.jit
    def coop_128x128_fp8_gemm(
        a_d,
        b_d,
        c_d,
        sa_p,
        sb_p,
        s_sab,
        s_sbb,
        m: gl.constexpr,
        n: gl.constexpr,
        k: gl.constexpr,
        stages: gl.constexpr,
        programs: gl.constexpr,
        k_group: gl.constexpr,
        persistent: gl.constexpr,
        flat_2d: gl.constexpr,
    ):
        ab_shape: gl.constexpr = (
            [stages, 128, 128] if flat_2d else [stages, 1, 128, 128]
        )
        c_shape: gl.constexpr = [2, 64, 128] if flat_2d else [2, 1, 64, 128]
        a_sm = gl.allocate_shared_memory(a_d.dtype, ab_shape, a_d.layout)
        b_sm = gl.allocate_shared_memory(b_d.dtype, ab_shape, b_d.layout)
        c_sm = gl.allocate_shared_memory(gl.bfloat16, c_shape, c_d.layout)
        full = gl.allocate_shared_memory(
            gl.int64, [stages, 1], mbarrier.MBarrierLayout()
        )
        empty = gl.allocate_shared_memory(
            gl.int64, [stages, 1], mbarrier.MBarrierLayout()
        )
        for i in gl.static_range(stages):
            mbarrier.init(full.index(i), count=1)
            mbarrier.init(empty.index(i), count=2)
        # 200 regs/consumer avoids spilling at 1 CTA/SM (SMEM already fills the SM).
        gl.warp_specialize(
            [
                (
                    compute_coop_128x128,
                    (
                        c_d,
                        sa_p,
                        sb_p,
                        s_sab,
                        s_sbb,
                        a_sm,
                        b_sm,
                        c_sm,
                        empty,
                        full,
                        m,
                        n,
                        k,
                        stages,
                        programs,
                        k_group,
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
                        a_sm,
                        b_sm,
                        c_sm,
                        empty,
                        full,
                        m,
                        n,
                        k,
                        stages,
                        programs,
                        k_group,
                        flat_2d,
                        1,
                    ),
                ),
                (
                    load_coop_tile,
                    (
                        a_d,
                        b_d,
                        a_sm,
                        b_sm,
                        empty,
                        full,
                        m,
                        n,
                        k,
                        128,
                        128,
                        stages,
                        programs,
                        persistent,
                        flat_2d,
                    ),
                ),
            ],
            [4, 1],
            [200, 32],
        )
        for i in gl.static_range(stages):
            mbarrier.invalidate(full.index(i))
            mbarrier.invalidate(empty.index(i))

    @gluon.jit
    def compute_coop_wide(
        c_d,
        sa_p,
        sb_p,
        s_sab,
        s_sbb,
        a_sm,
        b_sm,
        c_sm,
        empty,
        full,
        m: gl.constexpr,
        n: gl.constexpr,
        k: gl.constexpr,
        stages: gl.constexpr,
        programs: gl.constexpr,
        k_group: gl.constexpr,
        wide_m: gl.constexpr,
        flat_2d: gl.constexpr,
        wg: gl.constexpr,
    ):
        # Share one 64x128 partial across two 64x128 FP32 accumulators (0 register spills).
        mma_l: gl.constexpr = gl.NVMMADistributedLayout(
            version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 128, 32]
        )
        b_off = gl.program_id(1).to(gl.int64)
        sa_base = sa_p if flat_2d else sa_p + b_off * s_sab
        sb_base = sb_p if flat_2d else sb_p + b_off * s_sbb
        bm: gl.constexpr = 256 if wide_m else 128
        bn: gl.constexpr = 128 if wide_m else 256
        nt: gl.constexpr = (n + bn - 1) // bn
        total: gl.constexpr = ((m + bm - 1) // bm) * nt
        seq = 0
        for pid in range(gl.program_id(0), total, programs):
            tm, tn = pid // nt, pid % nt
            acc0 = gl.full((64, 128), 0, gl.float32, layout=mma_l)
            acc1 = gl.full((64, 128), 0, gl.float32, layout=mma_l)
            for _ in range(k // (128 * k_group)):
                p0 = warpgroup_mma_init(gl.full((64, 128), 0, gl.float32, layout=mma_l))
                for j in gl.static_range(k_group):
                    slot = (seq + j) % stages
                    phase = ((seq + j) // stages) % 2
                    mbarrier.wait(full.index(slot), phase)
                    a_t = smem_2d(a_sm, slot, flat_2d)
                    b_t = smem_2d(b_sm, slot, flat_2d)
                    if wide_m:
                        a_op = a_t.slice(wg * 128, 64, 0)
                        b_op = b_t.permute((1, 0))
                    else:
                        a_op = a_t.slice(wg * 64, 64, 0)
                        b_op = b_t.slice(0, 128, 0).permute((1, 0))
                    p0 = warpgroup_mma(a_op, b_op, p0, use_acc=j != 0, is_async=True)
                p0 = warpgroup_mma_wait(0, deps=(p0,))
                acc0 += p0
                p1 = warpgroup_mma_init(gl.full((64, 128), 0, gl.float32, layout=mma_l))
                for j in gl.static_range(k_group):
                    slot = (seq + j) % stages
                    a_t = smem_2d(a_sm, slot, flat_2d)
                    b_t = smem_2d(b_sm, slot, flat_2d)
                    if wide_m:
                        a_op = a_t.slice(wg * 128 + 64, 64, 0)
                        b_op = b_t.permute((1, 0))
                    else:
                        a_op = a_t.slice(wg * 64, 64, 0)
                        b_op = b_t.slice(128, 128, 0).permute((1, 0))
                    p1 = warpgroup_mma(a_op, b_op, p1, use_acc=j != 0, is_async=True)
                    if j > 0:
                        p1 = warpgroup_mma_wait(1, deps=(p1,))
                        mbarrier.arrive(empty.index((seq + j - 1) % stages))
                p1 = warpgroup_mma_wait(0, deps=(p1,))
                mbarrier.arrive(empty.index((seq + k_group - 1) % stages))
                acc1 += p1
                seq += k_group
            c_slot = c_sm.index(wg)
            if wide_m:
                cols = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, mma_l))
                sb = gl.load(sb_base + cols, cols < n, 0.0)[None, :]
                r0 = (
                    tm * 256
                    + wg * 128
                    + gl.arange(0, 64, layout=gl.SliceLayout(1, mma_l))
                )
                sa0 = gl.load(sa_base + r0, r0 < m, 0.0)[:, None]
                tma_store_c(
                    c_d,
                    c_slot,
                    tm * 256 + wg * 128,
                    tn * 128,
                    (acc0 * sa0 * sb).to(gl.bfloat16),
                    True,
                    flat_2d,
                )
                r1 = r0 + 64
                sa1 = gl.load(sa_base + r1, r1 < m, 0.0)[:, None]
                tma_store_c(
                    c_d,
                    c_slot,
                    tm * 256 + wg * 128 + 64,
                    tn * 128,
                    (acc1 * sa1 * sb).to(gl.bfloat16),
                    True,
                    flat_2d,
                )
            else:
                rows = (
                    tm * 128
                    + wg * 64
                    + gl.arange(0, 64, layout=gl.SliceLayout(1, mma_l))
                )
                sa = gl.load(sa_base + rows, rows < m, 0.0)[:, None]
                c0 = tn * 256 + gl.arange(0, 128, layout=gl.SliceLayout(0, mma_l))
                sb0 = gl.load(sb_base + c0, c0 < n, 0.0)[None, :]
                tma_store_c(
                    c_d,
                    c_slot,
                    tm * 128 + wg * 64,
                    tn * 256,
                    (acc0 * sa * sb0).to(gl.bfloat16),
                    True,
                    flat_2d,
                )
                c1 = c0 + 128
                sb1 = gl.load(sb_base + c1, c1 < n, 0.0)[None, :]
                tma_store_c(
                    c_d,
                    c_slot,
                    tm * 128 + wg * 64,
                    tn * 256 + 128,
                    (acc1 * sa * sb1).to(gl.bfloat16),
                    True,
                    flat_2d,
                )
        tma.store_wait(0)

    @gluon.jit
    def coop_wide_fp8_gemm(
        a_d,
        b_d,
        c_d,
        sa_p,
        sb_p,
        s_sab,
        s_sbb,
        m: gl.constexpr,
        n: gl.constexpr,
        k: gl.constexpr,
        stages: gl.constexpr,
        programs: gl.constexpr,
        k_group: gl.constexpr,
        wide_m: gl.constexpr,
        flat_2d: gl.constexpr,
    ):
        bm: gl.constexpr = 256 if wide_m else 128
        bn: gl.constexpr = 128 if wide_m else 256
        a_shape: gl.constexpr = [stages, bm, 128] if flat_2d else [stages, 1, bm, 128]
        b_shape: gl.constexpr = [stages, bn, 128] if flat_2d else [stages, 1, bn, 128]
        c_shape: gl.constexpr = [2, 64, 128] if flat_2d else [2, 1, 64, 128]
        a_sm = gl.allocate_shared_memory(a_d.dtype, a_shape, a_d.layout)
        b_sm = gl.allocate_shared_memory(b_d.dtype, b_shape, b_d.layout)
        c_sm = gl.allocate_shared_memory(gl.bfloat16, c_shape, c_d.layout)
        full = gl.allocate_shared_memory(
            gl.int64, [stages, 1], mbarrier.MBarrierLayout()
        )
        empty = gl.allocate_shared_memory(
            gl.int64, [stages, 1], mbarrier.MBarrierLayout()
        )
        for i in gl.static_range(stages):
            mbarrier.init(full.index(i), count=1)
            mbarrier.init(empty.index(i), count=2)
        gl.warp_specialize(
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
                        c_sm,
                        empty,
                        full,
                        m,
                        n,
                        k,
                        stages,
                        programs,
                        k_group,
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
                        c_sm,
                        empty,
                        full,
                        m,
                        n,
                        k,
                        stages,
                        programs,
                        k_group,
                        wide_m,
                        flat_2d,
                        1,
                    ),
                ),
                (
                    load_coop_tile,
                    (
                        a_d,
                        b_d,
                        a_sm,
                        b_sm,
                        empty,
                        full,
                        m,
                        n,
                        k,
                        bm,
                        bn,
                        stages,
                        programs,
                        True,
                        flat_2d,
                    ),
                ),
            ],
            [4, 1],
            [232, 40],
        )
        for i in gl.static_range(stages):
            mbarrier.invalidate(full.index(i))
            mbarrier.invalidate(empty.index(i))

    @gluon.jit
    def load_piggy_64x128(
        a_d,
        at_d,
        b_d,
        a_sm,
        at_sm,
        b_sm,
        empty,
        full,
        m: gl.constexpr,
        k: gl.constexpr,
        stages: gl.constexpr,
        has_tail: gl.constexpr,
        flat_2d: gl.constexpr,
    ):
        pid = gl.program_id(0)
        mt: gl.constexpr = m // 64
        tm, tn = pid % mt, pid // mt
        kt: gl.constexpr = k // 128
        is_last = has_tail and (tm == mt - 1)
        tail_r: gl.constexpr = mt * 64
        for kb in gl.static_range(stages):
            issue_piggy_tma(
                a_d,
                at_d,
                b_d,
                a_sm,
                at_sm,
                b_sm,
                full.index(kb),
                tm * 64,
                tail_r,
                tn * 128,
                kb * 128,
                kb,
                is_last,
                flat_2d,
            )
        for kb in range(stages, kt):
            slot = kb % stages
            phase = (kb // stages) % 2
            mbarrier.wait(empty.index(slot), phase ^ 1)
            issue_piggy_tma(
                a_d,
                at_d,
                b_d,
                a_sm,
                at_sm,
                b_sm,
                full.index(slot),
                tm * 64,
                tail_r,
                tn * 128,
                kb * 128,
                slot,
                is_last,
                flat_2d,
            )

    @gluon.jit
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
        c_sm,
        empty,
        full,
        m: gl.constexpr,
        n: gl.constexpr,
        k: gl.constexpr,
        out_sm: gl.constexpr,
        stages: gl.constexpr,
        has_tail: gl.constexpr,
        flat_2d: gl.constexpr,
        wg: gl.constexpr,
    ):
        body_l: gl.constexpr = gl.NVMMADistributedLayout(
            version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 32]
        )
        tail_l: gl.constexpr = gl.NVMMADistributedLayout(
            version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 16, 32]
        )
        b_off = gl.program_id(1).to(gl.int64)
        sa_base = sa_p if flat_2d else sa_p + b_off * s_sab
        sb_base = sb_p if flat_2d else sb_p + b_off * s_sbb
        pid = gl.program_id(0)
        mt: gl.constexpr = m // 64
        tm, tn = pid % mt, pid // mt
        rows = tm * 64 + gl.arange(0, 64, layout=gl.SliceLayout(1, body_l))
        cols = tn * 128 + wg * 64 + gl.arange(0, 64, layout=gl.SliceLayout(0, body_l))
        sa = gl.load(sa_base + rows, rows < m, 0.0)
        sb = gl.load(sb_base + cols, cols < n, 0.0)
        is_last = has_tail and (tm == mt - 1)
        if is_last:
            # Fold up to 16 trailing rows into the final M-tile CTAs to reuse b_sm in one wave.
            tail_r: gl.constexpr = mt * 64
            t_rows = tail_r + gl.arange(0, 16, layout=gl.SliceLayout(0, tail_l))
            t_cols = (
                tn * 128 + wg * 64 + gl.arange(0, 64, layout=gl.SliceLayout(1, tail_l))
            )
            t_sa = gl.load(sa_base + t_rows, t_rows < m, 0.0)[None, :]
            t_sb = gl.load(sb_base + t_cols, t_cols < n, 0.0)[:, None]
            acc_m = gl.full((64, 64), 0, gl.float32, layout=body_l)
            acc_t = gl.full((64, 16), 0, gl.float32, layout=tail_l)
            for kb in range(k // 128):
                slot = kb % stages
                phase = (kb // stages) % 2
                mbarrier.wait(full.index(slot), phase)
                b_half = smem_2d(b_sm, slot, flat_2d).slice(wg * 64, 64, 0)
                p_m = warpgroup_mma(
                    smem_2d(a_sm, slot, flat_2d),
                    b_half.permute((1, 0)),
                    warpgroup_mma_init(gl.full((64, 64), 0, gl.float32, layout=body_l)),
                    use_acc=False,
                    is_async=True,
                )
                p_t = warpgroup_mma(
                    b_half,
                    smem_2d(at_sm, slot, flat_2d).permute((1, 0)),
                    warpgroup_mma_init(gl.full((64, 16), 0, gl.float32, layout=tail_l)),
                    use_acc=False,
                    is_async=True,
                )
                p_m = warpgroup_mma_wait(1, deps=(p_m,))
                acc_m += p_m
                p_t = warpgroup_mma_wait(0, deps=(p_t,))
                mbarrier.arrive(empty.index(slot))
                acc_t += p_t
            tma_store_c(
                c_d,
                c_sm.index(wg),
                tm * 64,
                tn * 128 + wg * 64,
                (acc_m * sa[:, None] * sb[None, :]).to(gl.bfloat16),
                False,
                flat_2d,
            )
            c_base = c_p if flat_2d else c_p + b_off * s_cb
            t_off = t_rows[None, :].to(gl.int64) * out_sm + t_cols[:, None].to(gl.int64)
            gl.store(
                c_base + t_off,
                (acc_t * t_sa * t_sb).to(gl.bfloat16),
                (t_rows[None, :] < m) & (t_cols[:, None] < n),
            )
        else:
            acc_b = gl.full((64, 64), 0, gl.float32, layout=body_l)
            for kb in range(k // 128):
                slot = kb % stages
                phase = (kb // stages) % 2
                mbarrier.wait(full.index(slot), phase)
                p_b = warpgroup_mma(
                    smem_2d(a_sm, slot, flat_2d),
                    smem_2d(b_sm, slot, flat_2d).slice(wg * 64, 64, 0).permute((1, 0)),
                    warpgroup_mma_init(gl.full((64, 64), 0, gl.float32, layout=body_l)),
                    use_acc=False,
                    is_async=True,
                )
                p_b = warpgroup_mma_wait(0, deps=(p_b,))
                mbarrier.arrive(empty.index(slot))
                acc_b += p_b
            tma_store_c(
                c_d,
                c_sm.index(wg),
                tm * 64,
                tn * 128 + wg * 64,
                (acc_b * sa[:, None] * sb[None, :]).to(gl.bfloat16),
                False,
                flat_2d,
            )
        tma.store_wait(0)

    @gluon.jit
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
        m: gl.constexpr,
        n: gl.constexpr,
        k: gl.constexpr,
        out_sm: gl.constexpr,
        stages: gl.constexpr,
        has_tail: gl.constexpr,
        flat_2d: gl.constexpr,
    ):
        tail_stages: gl.constexpr = stages if has_tail else 1
        a_shape: gl.constexpr = [stages, 64, 128] if flat_2d else [stages, 1, 64, 128]
        at_shape: gl.constexpr = (
            [tail_stages, 16, 128] if flat_2d else [tail_stages, 1, 16, 128]
        )
        b_shape: gl.constexpr = [stages, 128, 128] if flat_2d else [stages, 1, 128, 128]
        c_shape: gl.constexpr = [2, 64, 64] if flat_2d else [2, 1, 64, 64]
        a_sm = gl.allocate_shared_memory(a_d.dtype, a_shape, a_d.layout)
        at_sm = gl.allocate_shared_memory(at_d.dtype, at_shape, at_d.layout)
        b_sm = gl.allocate_shared_memory(b_d.dtype, b_shape, b_d.layout)
        c_sm = gl.allocate_shared_memory(gl.bfloat16, c_shape, c_d.layout)
        full = gl.allocate_shared_memory(
            gl.int64, [stages, 1], mbarrier.MBarrierLayout()
        )
        empty = gl.allocate_shared_memory(
            gl.int64, [stages, 1], mbarrier.MBarrierLayout()
        )
        for i in gl.static_range(stages):
            mbarrier.init(full.index(i), count=1)
            mbarrier.init(empty.index(i), count=2)
        gl.warp_specialize(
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
                        c_sm,
                        empty,
                        full,
                        m,
                        n,
                        k,
                        out_sm,
                        stages,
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
                        c_sm,
                        empty,
                        full,
                        m,
                        n,
                        k,
                        out_sm,
                        stages,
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
                        full,
                        m,
                        k,
                        stages,
                        has_tail,
                        flat_2d,
                    ),
                ),
            ],
            [4, 1],
            [192, 32],
        )
        for i in gl.static_range(stages):
            mbarrier.invalidate(full.index(i))
            mbarrier.invalidate(empty.index(i))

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
            return "piggy", body_tiles, 6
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
            (c_128, "128x128", min(tiles_128, sm_count), 6 if reduction >= 768 else 4),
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
            a_blk = (64, 128) if flat_2d else (1, 64, 128)
            at_blk = (16, 128) if flat_2d else (1, 16, 128)
            b_blk = (128, 128) if flat_2d else (1, 128, 128)
            c_blk = (64, 64) if flat_2d else (1, 64, 64)
            a_d = make_tma_desc(activation, a_shape, a_st, a_blk)
            at_d = make_tma_desc(activation, a_shape, a_st, at_blk)
            b_d = make_tma_desc(weight, b_shape, b_st, b_blk)
            c_d = make_tma_desc(output, c_shape, c_st, c_blk, True)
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
                stages,
                has_tail,
                flat_2d,
            )
            key = (piggy_64x128_fp8_gemm, *base_key, s_cb % 16)
            return piggy_64x128_fp8_gemm, grid, args, key
        elif variant == "128x128":
            persistent = cdiv_int(rows, 128) * cdiv_int(cols, 128) > programs
            ab_blk = (128, 128) if flat_2d else (1, 128, 128)
            c_blk = (64, 128) if flat_2d else (1, 64, 128)
            a_d = make_tma_desc(activation, a_shape, a_st, ab_blk)
            b_d = make_tma_desc(weight, b_shape, b_st, ab_blk)
            c_d = make_tma_desc(output, c_shape, c_st, c_blk, True)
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
                2,
                persistent,
                flat_2d,
            )
            return (
                coop_128x128_fp8_gemm,
                grid,
                args,
                (coop_128x128_fp8_gemm, *base_key, stages, persistent),
            )
        else:
            wide_m = variant == "256x128"
            bm, bn = (256, 128) if wide_m else (128, 256)
            a_blk = (bm, 128) if flat_2d else (1, bm, 128)
            b_blk = (bn, 128) if flat_2d else (1, bn, 128)
            c_blk = (64, 128) if flat_2d else (1, 64, 128)
            a_d = make_tma_desc(activation, a_shape, a_st, a_blk)
            b_d = make_tma_desc(weight, b_shape, b_st, b_blk)
            c_d = make_tma_desc(output, c_shape, c_st, c_blk, True)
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
                2,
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
