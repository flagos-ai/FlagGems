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
_MUSA = device.vendor_name == "mthreads"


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


@libentry()
@triton.jit(debug=False, do_not_specialize=["n", "source_n"])
def _musa_masked_scatter_small_eager(
    inp,
    out,
    mask,
    source,
    count_out,
    n,
    source_n,
    BLOCK: tl.constexpr,
    CHECK_SOURCE: tl.constexpr,
    DENSE_OUTPUT: tl.constexpr,
):
    i = tl.arange(0, BLOCK).to(tl.int64)
    active = i < n
    selected = active & (tl.load(mask + i, active, 0) != 0)
    counts = tl.cumsum(selected.to(tl.int32), 0)
    enough = True
    if CHECK_SOURCE:
        total = tl.sum(selected.to(tl.int32), 0)
        enough = total <= source_n
        tl.store(count_out, total)
    source_index = counts.to(tl.int64) - 1
    write = selected & enough & (source_index >= 0) & (source_index < source_n)
    # Every legal selected lane has an in-range source coordinate. On an
    # insufficient source there are no writes, even to a functional result.
    value = tl.load(source + tl.where(write, source_index, 0), write, 0)
    if DENSE_OUTPUT:
        unchanged = tl.load(inp + i, active & enough & ~write, 0)
        tl.store(out + i, tl.where(write, value, unchanged), active & enough)
    else:
        tl.store(out + i, value, write)


def _musa_masked_scatter_eager_allowed():
    # The scalar host check synchronizes this eager call, so it is forbidden
    # during graph capture. If capture state is unavailable keep the existing
    # checked device path rather than assuming eager execution.
    is_capturing = getattr(torch_device_fn, "is_current_stream_capturing", None)
    return is_capturing is not None and is_capturing() is False


def _musa_masked_scatter_eager(inp, out, mask, source, dense_output):
    n, source_n = out.numel(), source.numel()
    check = source_n < n
    if n <= 4096:
        block = triton.next_power_of_2(n)
        count = torch.empty((), dtype=torch.int32, device=out.device) if check else mask
        num_warps = 16 if block >= 4096 else (8 if block >= 2048 else 4)
        _musa_masked_scatter_small_eager[(1,)](
            inp,
            out,
            mask,
            source,
            count,
            n,
            source_n,
            BLOCK=block,
            CHECK_SOURCE=check,
            DENSE_OUTPUT=dense_output,
            num_warps=num_warps,
        )
        if check and count.item() > source_n:
            raise RuntimeError("masked_scatter source has too few elements")
        return out

    block = 512 if dense_output else 1024
    tiles = triton.cdiv(n, block)
    count_dtype = torch.int32 if n < 2**31 else torch.int64
    counts = torch.empty(tiles, dtype=count_dtype, device=out.device)
    _masked_scatter_tile_counts[(tiles,)](mask, counts, n, BLOCK=block)
    prefix = _tile_prefix(counts)
    if check and prefix[-1].item() > source_n:
        raise RuntimeError("masked_scatter source has too few elements")
    # For a small source the complete prefix has already been checked. For
    # a full-capacity source, the count is bounded by n for all masks.
    if dense_output:
        _masked_scatter_dense_out[(tiles,)](
            inp,
            out,
            mask,
            source,
            prefix,
            n,
            source_n,
            BLOCK=block,
            HAS_PREFIX=True,
        )
    else:
        _masked_scatter[(tiles,)](
            out,
            mask,
            source,
            prefix,
            n,
            source_n,
            tiles,
            BLOCK=block,
            CHECK_SOURCE=False,
            debug=False,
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


def _run(out, mask, source):
    n = out.numel()
    if n == 0:
        return out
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
        if (
            _MUSA
            and not torch._C._is_alias_of(out, mask)
            and not torch._C._is_alias_of(out, source)
            and _musa_masked_scatter_eager_allowed()
        ):
            return _musa_masked_scatter_eager(out, out, mask, source, False)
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


def masked_scatter(inp, mask, source):
    logger.debug("GEMS MASKED_SCATTER")
    shape = _validate(inp, mask, source)
    # Direct calls bypass the dispatcher's Negative key. Triton reads storage.
    if inp.is_neg():
        inp = resolve_neg(inp)
    if source.is_neg():
        source = resolve_neg(source)
    out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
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
        if _MUSA:
            with torch_device_fn.device(out.device):
                if _musa_masked_scatter_eager_allowed():
                    return _musa_masked_scatter_eager(inp, out, mask, source, True)
    copy_to(out, inp.expand(shape))
    return _run(out, mask, source)


def masked_scatter_(inp, mask, source):
    logger.debug("GEMS MASKED_SCATTER_")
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
        _run(inp, mask, source)
        return result
    if torch._debug_has_internal_overlap(inp) == 1:
        raise RuntimeError("masked_scatter_ destination has internal overlap")
    work = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
    copy_to(work, inp)
    _run(work, mask, source)
    copy_to(inp, work)
    return result
