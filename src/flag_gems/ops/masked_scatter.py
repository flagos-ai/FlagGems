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
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

from flag_gems.ops.resolve_neg import resolve_neg
from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.reduction_helpers import contiguous_cast, copy_to

logger = logging.getLogger(__name__)
_HOST_SOURCE_CHECK = device.vendor_name == "kunlunxin"
_NVIDIA = device.vendor_name == "nvidia"


@libentry(cache_binding=_NVIDIA)
@triton.jit(debug=True, do_not_specialize=["n", "source_n"])
def _small_masked_scatter(out, mask, source, n, source_n, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK).to(tl.int64)
    active = i < n
    selected = tl.load(mask + i, active, 0) != 0
    counts = tl.cumsum(selected.to(tl.int32), 0)
    total = tl.sum(selected.to(tl.int32), 0)
    enough = total <= source_n
    tl.device_assert(enough, "masked_scatter source has too few elements")
    write = active & selected & enough
    value = tl.load(source + counts - 1, write, 0)
    tl.store(out + i, value, write)


@libentry(cache_binding=_NVIDIA)
@triton.jit(do_not_specialize=["n"])
def _masked_scatter_tile_counts(
    mask, counts, n, BLOCK: tl.constexpr, BOUNDED: tl.constexpr = False
):
    tile = tl.program_id(0).to(tl.int64)
    i = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    if BOUNDED:
        # TritonXPU can read adjacent memory for a false load mask. Only
        # address live elements, then explicitly zero inactive tail lanes.
        selected = (i < n) & (tl.load(mask + tl.minimum(i, n - 1)) != 0)
    else:
        selected = tl.load(mask + i, i < n, 0) != 0
    tl.store(counts + tile, tl.sum(selected.to(tl.int32), 0))


@libentry(cache_binding=_NVIDIA)
@triton.jit(debug=True, do_not_specialize=["n", "source_n", "tiles"])
def _masked_scatter(
    out,
    mask,
    source,
    prefix,
    n,
    source_n,
    tiles,
    BLOCK: tl.constexpr,
    CHECK_SOURCE: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    i = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = i < n
    selected = tl.load(mask + i, active, 0) != 0
    before = tl.load(prefix + tl.maximum(tile - 1, 0), tile > 0, 0)
    source_index = before.to(tl.int64) + tl.cumsum(selected.to(tl.int32), 0) - 1
    enough = True
    if CHECK_SOURCE:
        total = tl.load(prefix + tiles - 1)
        enough = total <= source_n
        tl.device_assert(enough, "masked_scatter source has too few elements")
    write = active & selected & enough & (source_index >= 0) & (source_index < source_n)
    value = tl.load(source + source_index, write, 0)
    tl.store(out + i, value, write)


@libentry(cache_binding=_NVIDIA)
@triton.jit(debug=False, do_not_specialize=["n", "source_n"])
def _masked_scatter_dense_out(
    inp,
    out,
    mask,
    source,
    prefix,
    n,
    source_n,
    BLOCK: tl.constexpr,
    HAS_PREFIX: tl.constexpr,
    BOUNDED: tl.constexpr = False,
):
    tile = tl.program_id(0).to(tl.int64)
    i = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = i < n
    if BOUNDED:
        pos = tl.minimum(i, n - 1)
        selected = active & (tl.load(mask + pos) != 0)
    else:
        selected = tl.load(mask + i, active, 0) != 0
    if HAS_PREFIX:
        if BOUNDED:
            # The first tile must see zero even when prefix[0] is nonzero.
            carry = tl.load(prefix + tl.maximum(tile - 1, 0))
            before = carry * (tile > 0).to(carry.dtype)
        else:
            before = tl.load(prefix + tl.maximum(tile - 1, 0), tile > 0, 0)
    else:
        before = 0
    source_index = tl.cast(before, tl.int64) + tl.cumsum(selected.to(tl.int32), 0) - 1
    write = active & selected & (source_index >= 0) & (source_index < source_n)
    if BOUNDED:
        value = tl.load(source + tl.where(write, source_index, 0))
        unchanged = tl.load(inp + pos)
    else:
        value = tl.load(source + source_index, write, 0)
        unchanged = tl.load(inp + i, active & ~write, 0)
    tl.store(out + i, tl.where(write, value, unchanged), active)


def _tile_prefix(counts):
    # Both compaction and masked writes consume an inclusive scan of tile
    # populations. A single CUDA program can scan these fresh counts in
    # place. The project scan widens integer accumulators before summing.
    n = counts.numel()
    if n == 1:
        return counts
    if _NVIDIA and n <= 16384:
        from flag_gems.ops.cumsum import scan_part_sum_kernel

        block = triton.next_power_of_2(n)
        scan_part_sum_kernel[(1,)](
            counts, counts, None, n, 1, block, num_warps=8 if block > 2048 else 4
        )
        return counts
    from flag_gems.ops.cumsum import cumsum

    return cumsum(counts, dim=0, dtype=counts.dtype)


def _masked_scatter_dense(inp, out, mask, source):
    n = out.numel()
    with torch_device_fn.device(out.device):
        check = _HOST_SOURCE_CHECK and source.numel() < n
        if n <= 4096 and not check:
            _masked_scatter_dense_out[(1,)](
                inp,
                out,
                mask,
                source,
                mask,
                n,
                source.numel(),
                BLOCK=triton.next_power_of_2(n),
                HAS_PREFIX=False,
                BOUNDED=_HOST_SOURCE_CHECK,
            )
        else:
            # The fused dense kernel also reads the input and writes every lane.
            # Limit its live vectors relative to the sparse update kernel.
            block = 2048 if _HOST_SOURCE_CHECK else (1024 if _NVIDIA else 512)
            tiles = triton.cdiv(n, block)
            count_dtype = torch.int32 if n < 2**31 else torch.int64
            counts = torch.empty(tiles, dtype=count_dtype, device=out.device)
            _masked_scatter_tile_counts[(tiles,)](
                mask, counts, n, BLOCK=block, BOUNDED=_HOST_SOURCE_CHECK
            )
            if _HOST_SOURCE_CHECK:
                import flag_gems

                # Use the XPU scan for the carry between groups. Validate
                # tight sources before writing any element of the destination.
                prefix = flag_gems.cumsum(counts, dim=0, dtype=count_dtype)
                if check and prefix[-1].item() > source.numel():
                    raise RuntimeError("masked_scatter source has too few elements")
                if not source.numel():
                    return out
            else:
                prefix = _tile_prefix(counts)
            _masked_scatter_dense_out[(tiles,)](
                inp,
                out,
                mask,
                source,
                prefix,
                n,
                source.numel(),
                BLOCK=block,
                HAS_PREFIX=True,
                BOUNDED=_HOST_SOURCE_CHECK,
            )
    return out


@libentry(cache_binding=_NVIDIA)
@triton.jit(do_not_specialize=["runs"])
def _row_mask_prefix(flags_ptr, prefix_ptr, runs, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK).to(tl.int64)
    selected = tl.load(flags_ptr + i, mask=i < runs, other=0) != 0
    prefix = tl.cumsum(selected.to(prefix_ptr.dtype.element_ty), axis=0)
    tl.store(prefix_ptr + i, prefix, mask=i < runs)


@libentry(cache_binding=_NVIDIA)
@triton.jit(debug=False, do_not_specialize=["runs"])
def _row_masked_scatter_kernel(
    inp_ptr,
    out_ptr,
    prefix_ptr,
    src_ptr,
    runs,
    run_len,
    INPLACE: tl.constexpr,
    BLOCK_COL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cur = tl.load(prefix_ptr + row).to(tl.int64)
    prev = tl.load(prefix_ptr + row - 1, mask=row > 0, other=0).to(tl.int64)
    take = cur > prev
    if INPLACE and not take:
        return
    col_tiles = tl.cdiv(run_len, BLOCK_COL)
    grid_y = tl.num_programs(1)
    tile = tl.program_id(1).to(tl.int64)
    out_row = out_ptr + row * run_len
    if take:
        src_row = src_ptr + prev * run_len
        while tile < col_tiles:
            c_off = tile * BLOCK_COL + tl.arange(0, BLOCK_COL).to(tl.int64)
            c_mask = c_off < run_len
            vals = tl.load(src_row + c_off, mask=c_mask, eviction_policy="evict_first")
            tl.store(out_row + c_off, vals, mask=c_mask, eviction_policy="evict_first")
            tile += grid_y
    else:
        inp_row = inp_ptr + row * run_len
        while tile < col_tiles:
            c_off = tile * BLOCK_COL + tl.arange(0, BLOCK_COL).to(tl.int64)
            c_mask = c_off < run_len
            vals = tl.load(inp_row + c_off, mask=c_mask, eviction_policy="evict_first")
            tl.store(out_row + c_off, vals, mask=c_mask, eviction_policy="evict_first")
            tile += grid_y


@libentry(cache_binding=_NVIDIA)
@triton.jit(debug=True, do_not_specialize=["runs", "source_n"])
def _row_masked_scatter_checked_kernel(
    inp_ptr,
    out_ptr,
    prefix_ptr,
    src_ptr,
    runs,
    run_len,
    source_n,
    INPLACE: tl.constexpr,
    BLOCK_COL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    total = tl.load(prefix_ptr + runs - 1).to(tl.int64)
    enough = total * run_len <= source_n
    tl.device_assert(enough, "masked_scatter source has too few elements")
    cur = tl.load(prefix_ptr + row).to(tl.int64)
    prev = tl.load(prefix_ptr + row - 1, mask=row > 0, other=0).to(tl.int64)
    take = cur > prev
    if INPLACE and (not take or not enough):
        return
    col_tiles = tl.cdiv(run_len, BLOCK_COL)
    grid_y = tl.num_programs(1)
    tile = tl.program_id(1).to(tl.int64)
    out_row = out_ptr + row * run_len
    if take:
        src_row = src_ptr + prev * run_len
        while tile < col_tiles:
            c_off = tile * BLOCK_COL + tl.arange(0, BLOCK_COL).to(tl.int64)
            src_off = prev * run_len + c_off
            valid = (c_off < run_len) & enough
            vals = tl.load(
                src_row + c_off,
                mask=valid & (src_off < source_n),
                other=0,
                eviction_policy="evict_first",
            )
            tl.store(out_row + c_off, vals, mask=valid, eviction_policy="evict_first")
            tile += grid_y
    else:
        inp_row = inp_ptr + row * run_len
        while tile < col_tiles:
            c_off = tile * BLOCK_COL + tl.arange(0, BLOCK_COL).to(tl.int64)
            valid = (c_off < run_len) & enough
            vals = tl.load(
                inp_row + c_off, mask=valid, other=0, eviction_policy="evict_first"
            )
            tl.store(out_row + c_off, vals, mask=valid, eviction_policy="evict_first")
            tile += grid_y


def _trailing_broadcast_runs(shape, mask_shape):
    aligned = (1,) * (len(shape) - len(mask_shape)) + tuple(mask_shape)
    lead = max((i + 1 for i, extent in enumerate(aligned) if extent != 1), default=0)
    return lead, math.prod(shape[lead:])


def _masked_scatter_rows(inp, out, mask, source, shape, lead, run_len, inplace):
    runs = math.prod(shape[:lead])
    aligned = (1,) * (len(shape) - mask.dim()) + tuple(mask.shape)
    if aligned[:lead] == shape[:lead] and mask.is_contiguous():
        flags = mask.reshape(runs)
    else:
        flags = mask.reshape(aligned)[
            (slice(None),) * lead + (0,) * (len(shape) - lead)
        ]
        flags = contiguous_cast(flags.expand(shape[:lead]).reshape(runs))
    source = contiguous_cast(source)
    prefix_dtype = torch.int32 if runs < 2**31 else torch.int64
    block_col = min(1024, max(16, triton.next_power_of_2(run_len)))
    num_warps = 2 if block_col <= 128 else 4
    grid = (runs, min(triton.cdiv(run_len, block_col), 65535))
    with torch_device_fn.device(out.device):
        if runs <= 16384:
            prefix = torch.empty(runs, dtype=prefix_dtype, device=out.device)
            block_scan = max(16, triton.next_power_of_2(runs))
            _row_mask_prefix[(1,)](
                flags,
                prefix,
                runs,
                BLOCK=block_scan,
                num_warps=8 if block_scan > 2048 else 4,
            )
        else:
            from flag_gems.ops.cumsum import cumsum

            prefix = cumsum(flags.to(prefix_dtype), dim=0, dtype=prefix_dtype)
        if source.numel() >= out.numel():
            _row_masked_scatter_kernel[grid](
                inp,
                out,
                prefix,
                source,
                runs,
                run_len,
                INPLACE=inplace,
                BLOCK_COL=block_col,
                num_warps=num_warps,
            )
        else:
            _row_masked_scatter_checked_kernel[grid](
                inp,
                out,
                prefix,
                source,
                runs,
                run_len,
                source.numel(),
                INPLACE=inplace,
                BLOCK_COL=block_col,
                num_warps=num_warps,
            )
    return out


def _validate(inp, mask, source):
    if mask.dtype != torch.bool:
        raise RuntimeError("masked_scatter mask must have bool dtype")
    if inp.dtype != source.dtype:
        raise RuntimeError("masked_scatter source and input dtypes must match")
    target = inp.device
    if target != mask.device or target != source.device:
        raise RuntimeError("masked_scatter operands must be on the same device")
    shape = inp.shape
    mask_shape = mask.shape
    if shape == mask_shape:
        return shape
    return torch.broadcast_shapes(shape, mask_shape)


def _run(out, mask, source, try_eager):
    n = out.numel()
    if n == 0:
        return out
    if (
        not _HOST_SOURCE_CHECK
        and (try_eager is None or _NVIDIA)
        and not out.is_complex()
    ):
        lead, run_len = _trailing_broadcast_runs(out.shape, mask.shape)
        if run_len >= 16:
            return _masked_scatter_rows(
                out, out, mask, source, out.shape, lead, run_len, inplace=True
            )
    if mask.shape != out.shape:
        mask = mask.expand(out.shape)
    mask = contiguous_cast(mask)
    source = contiguous_cast(source)
    if _HOST_SOURCE_CHECK:
        return _masked_scatter_dense(out, out, mask, source)
    target = out.device
    guard = (
        nullcontext()
        if n <= 4096
        and device.vendor_name == "nvidia"
        and torch_device_fn.current_device() == target.index
        else torch_device_fn.device(target)
    )
    with guard:
        if try_eager is not None:
            result = try_eager(out, out, mask, source, False)
            if result is not None:
                return result
        if n <= 4096:
            _small_masked_scatter[(1,)](
                out, mask, source, n, source.numel(), BLOCK=triton.next_power_of_2(n)
            )
        else:
            # Scan only tile counts, not one 64-bit value per input element.
            block = 1024
            tiles = triton.cdiv(n, block)
            count_dtype = torch.int32 if n < 2**31 else torch.int64
            counts = torch.empty(tiles, dtype=count_dtype, device=out.device)
            _masked_scatter_tile_counts[(tiles,)](mask, counts, n, BLOCK=block)
            prefix = _tile_prefix(counts)
            check_source = source.numel() < n
            _masked_scatter[(tiles,)](
                out,
                mask,
                source,
                prefix,
                n,
                source.numel(),
                tiles,
                BLOCK=block,
                CHECK_SOURCE=check_source,
            )
    return out


def _masked_scatter_impl(inp, mask, source, try_eager):
    shape = _validate(inp, mask, source)
    # Direct calls bypass the dispatcher's Negative key. Triton reads storage.
    if inp.is_neg():
        inp = resolve_neg(inp)
    if source.is_neg():
        source = resolve_neg(source)
    out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
    if (
        out.numel() > 0
        and not _HOST_SOURCE_CHECK
        and (try_eager is None or _NVIDIA)
        and not inp.is_complex()
    ):
        lead, run_len = _trailing_broadcast_runs(shape, mask.shape)
        if run_len >= 16:
            if inp.shape == shape and inp.is_contiguous():
                return _masked_scatter_rows(
                    inp, out, mask, source, shape, lead, run_len, inplace=False
                )
            copy_to(out, inp.expand(shape))
            return _masked_scatter_rows(
                out, out, mask, source, shape, lead, run_len, inplace=True
            )
    # By shape alone this source can cover an all-true mask. Fuse the copy
    # into the out-of-place write. Keep broadcasts and tight sources checked.
    if (
        out.numel() > 0
        and inp.shape == mask.shape == out.shape
        and inp.is_contiguous()
        and mask.is_contiguous()
        and source.is_contiguous()
    ):
        if source.numel() >= out.numel():
            return _masked_scatter_dense(inp, out, mask, source)
        if try_eager is not None:
            with torch_device_fn.device(out.device):
                result = try_eager(inp, out, mask, source, True)
                if result is not None:
                    return result
    copy_to(out, inp.expand(shape))
    return _run(out, mask, source, try_eager)


def _masked_scatter_inplace_impl(inp, mask, source, try_eager):
    shape = _validate(inp, mask, source)
    if shape != inp.shape:
        raise RuntimeError("masked_scatter_ cannot expand its destination")
    result = inp
    if inp.is_neg():
        # Update physical storage with the opposite source sign. Leave
        # unselected lanes untouched and return the original logical alias.
        inp = torch._neg_view(inp)
        source = torch._neg_view(source)
    if source.is_neg():
        source = resolve_neg(source)
    if inp.is_contiguous():
        _run(inp, mask, source, try_eager)
        return result
    if torch._debug_has_internal_overlap(inp) == 1:
        raise RuntimeError("masked_scatter_ destination has internal overlap")
    work = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
    copy_to(work, inp)
    _run(work, mask, source, try_eager)
    copy_to(inp, work)
    return result


def masked_scatter(inp, mask, source):
    logger.debug("GEMS MASKED_SCATTER")
    return _masked_scatter_impl(inp, mask, source, None)


def masked_scatter_(inp, mask, source):
    logger.debug("GEMS MASKED_SCATTER_")
    return _masked_scatter_inplace_impl(inp, mask, source, None)
