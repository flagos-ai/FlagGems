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

import torch
import triton
import triton.language as tl

from flag_gems.ops.resolve_neg import resolve_neg
from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.indexing_kernels import copy_strided

logger = logging.getLogger(__name__)

# XPU lacks device assertions. On Ascend, masked-off negative addresses
# can still fault. Use bounded reads and validate tight sources before writes.
_BOUNDED = device.vendor_name in ("kunlunxin", "ascend")


@libentry()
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


@libentry()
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


@libentry()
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


@libentry()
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


def _masked_scatter_dense(inp, out, mask, source):
    n = out.numel()
    with torch_device_fn.device(out.device):
        check = _BOUNDED and source.numel() < n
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
                BOUNDED=_BOUNDED,
            )
        else:
            # The fused dense kernel also reads the input and writes every lane.
            # Limit its live vectors relative to the sparse update kernel.
            block = 2048 if device.vendor_name == "kunlunxin" else 512
            tiles = triton.cdiv(n, block)
            count_dtype = torch.int32 if n < 2**31 else torch.int64
            counts = torch.empty(tiles, dtype=count_dtype, device=out.device)
            _masked_scatter_tile_counts[(tiles,)](
                mask, counts, n, BLOCK=block, BOUNDED=_BOUNDED
            )
            if _BOUNDED:
                import flag_gems

                # Use the backend scan for the carry between groups. Validate
                # tight sources before writing any element of the destination.
                prefix = flag_gems.cumsum(counts, dim=0, dtype=count_dtype)
                if check and prefix[-1].item() > source.numel():
                    raise RuntimeError("masked_scatter source has too few elements")
                if not source.numel():
                    return out
            else:
                from flag_gems.ops.cumsum import cumsum

                prefix = cumsum(counts, dim=0, dtype=count_dtype)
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
                BOUNDED=_BOUNDED,
            )
    return out


def _dense_flat(tensor):
    if tensor.is_contiguous():
        return tensor.view(-1)
    flat = torch.empty(tensor.numel(), dtype=tensor.dtype, device=tensor.device)
    copy_strided(tensor, flat.view(tensor.shape))
    return flat


def _validate(inp, mask, source):
    if mask.dtype != torch.bool:
        raise RuntimeError("masked_scatter mask must have bool dtype")
    if inp.dtype != source.dtype:
        raise RuntimeError("masked_scatter source and input dtypes must match")
    if inp.device != mask.device or inp.device != source.device:
        raise RuntimeError("masked_scatter operands must be on the same device")
    return tuple(torch.broadcast_shapes(inp.shape, mask.shape))


def _run(out, mask, source):
    from flag_gems.ops.cumsum import cumsum

    n = out.numel()
    if n == 0:
        return out
    mask = _dense_flat(mask.expand(out.shape))
    source = _dense_flat(source)
    if _BOUNDED:
        return _masked_scatter_dense(out, out, mask, source)
    with torch_device_fn.device(out.device):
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
            prefix = cumsum(counts, dim=0, dtype=count_dtype)
            _masked_scatter[(tiles,)](
                out,
                mask,
                source,
                prefix,
                n,
                source.numel(),
                tiles,
                BLOCK=block,
                CHECK_SOURCE=source.numel() < n,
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
        and source.numel() >= out.numel()
    ):
        return _masked_scatter_dense(inp, out, mask, source)
    copy_strided(inp.expand(shape), out)
    return _run(out, mask, source)


def masked_scatter_(inp, mask, source):
    logger.debug("GEMS MASKED_SCATTER_")
    shape = _validate(inp, mask, source)
    if shape != tuple(inp.shape):
        raise RuntimeError("masked_scatter_ cannot expand its destination")
    if torch._debug_has_internal_overlap(inp) == 1:
        raise RuntimeError("masked_scatter_ destination has internal overlap")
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
    work = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
    copy_strided(inp, work)
    _run(work, mask, source)
    copy_strided(work, inp)
    return result
