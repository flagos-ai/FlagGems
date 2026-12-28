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
import importlib.util
import logging
import math
import operator

import torch
import triton
import triton.language as tl

from flag_gems.ops.resolve_neg import resolve_neg
from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer, write_atomic
from flag_gems.utils.reduction_helpers import contiguous_cast

logger = logging.getLogger(__name__)


@libentry(cache_binding=True)
@triton.jit(debug=True, do_not_specialize=["count", "total"])
def _validate_repeats(repeats, prefix, count, total, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    active = i < count
    value = tl.load(repeats + i, active, 0)
    tl.device_assert((~active) | (value >= 0), "repeats must be non-negative")
    end = tl.load(prefix + i, active, 0)
    tl.device_assert(end >= 0, "repeat_interleave prefix overflow")
    actual = tl.load(prefix + count - 1)
    tl.device_assert(
        actual == total, "repeat_interleave output_size does not match repeats"
    )


@libentry(cache_binding=True)
@triton.jit(debug=True, do_not_specialize=["count", "total"])
def _validate_repeats_gcu300(repeats, prefix, count, total):
    # GCU300 cannot allocate the registers for the fused vector i64 scan
    # and three vector assertions. Use its existing exact wide scan and
    # this scalar owner for every logical prefix, including a sign wrap
    # that would not be observable in the final total alone.
    first = tl.program_id(0).to(tl.int64)
    step = tl.num_programs(0).to(tl.int64)
    for i in range(first, count, step):
        value = tl.load(repeats + i)
        end = tl.load(prefix + i)
        tl.device_assert(value >= 0, "repeats must be non-negative")
        tl.device_assert(end >= 0, "repeat_interleave prefix overflow")
        if i == count - 1:
            tl.device_assert(
                end == total, "repeat_interleave output_size does not match repeats"
            )


@libentry(cache_binding=True)
@triton.jit(debug=True, do_not_specialize=["count", "stride", "total"])
def _short_prefix_kernel(repeats, prefix, count, stride, total, BLOCK: tl.constexpr):
    # One complete scan. Inactive suffix values cannot change any live prefix.
    i = tl.arange(0, BLOCK)
    active = i < count
    offsets = tl.where(active, i, 0).to(tl.int64) * stride
    value = tl.load(repeats + offsets, active, 0).to(tl.int64)
    tl.device_assert(value >= 0, "repeats must be non-negative")
    end = tl.cumsum(value, axis=0)
    tl.device_assert(end >= 0, "repeat_interleave prefix overflow")
    tl.device_assert(
        (total < 0) | (i != count - 1) | (end == total),
        "repeat_interleave output_size does not match repeats",
    )
    tl.store(prefix + i, end, active)


@functools.lru_cache(maxsize=128)
def _repeat_kernel(rank, dim, kind):
    code = IndentedBuffer()
    code.writeline("import triton")
    code.writeline("import triton.language as tl")
    code.writeline("from flag_gems.utils import libentry")
    params = (
        ["n", "count", "factor"]
        + [f"s{d}" for d in range(rank)]
        + [f"st{d}" for d in range(rank)]
    )
    code.writeline("@libentry(cache_binding=True)")
    code.writeline(f"@triton.jit(do_not_specialize={params!r})")
    signature = (
        ["inp", "prefix", "out"]
        + [f"{p}: tl.int64" for p in params]
        + ["BLOCK: tl.constexpr"]
    )
    code.writeline(f"def kernel({', '.join(signature)}):")
    with code.indent():
        code.writeline("start = tl.program_id(0).to(tl.int64) * BLOCK")
        code.writeline("step = tl.num_programs(0).to(tl.int64) * BLOCK")
        code.writeline("for offset in range(start, n, step):")
        with code.indent():
            code.writeline("i = offset + tl.arange(0, BLOCK).to(tl.int64)")
            code.writeline("active = i < n")
            code.writeline("rem = i")
            for d in reversed(range(rank)):
                code.writeline(f"c{d} = rem % s{d}")
                code.writeline(f"rem = rem // s{d}")
            if kind == "uniform":
                code.writeline(f"selected = c{dim} // factor")
            else:
                code.writeline("low = tl.full((BLOCK,), 0, tl.int64)")
                code.writeline("high = tl.full((BLOCK,), count, tl.int64)")
                code.writeline(
                    "while tl.sum(((low < high) & active).to(tl.int32), 0) > 0:"
                )
                with code.indent():
                    code.writeline("mid = (low + high) // 2")
                    code.writeline("search = active & (low < high)")
                    code.writeline(
                        "end = tl.load(prefix + mid, search & (mid < count), 0)"
                    )
                    code.writeline(f"advance = end <= c{dim}")
                    code.writeline("low = tl.where(search & advance, mid + 1, low)")
                    code.writeline("high = tl.where(search & (~advance), mid, high)")
                code.writeline("selected = low")
            # A separate validation launch is asynchronous. Never rely on its
            # assertion to make a later source load in-bounds.
            code.writeline("valid = active & (selected >= 0) & (selected < count)")
            if kind == "indices":
                code.writeline("value = selected")
            else:
                parts = [
                    f"{'selected' if d == dim else 'c' + str(d)} * st{d}"
                    for d in range(rank)
                ]
                code.writeline(f"source_offset = {' + '.join(parts)}")
                code.writeline("value = tl.load(inp + source_offset, valid, 0)")
            code.writeline("tl.store(out + i, value, active)")
    key = f"{rank}_{dim}_{kind}"
    path = code_cache_dir() / f"repeat_interleave_v2_{key}.py"
    write_atomic(path, code.getvalue())
    spec = importlib.util.spec_from_file_location(f"repeat_interleave_v2_{key}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.kernel


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["size", "factor"])
def _uniform_flat_kernel(
    inp,
    out,
    size,
    factor,
    SMALL: tl.constexpr,
    COMPLETE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if COMPLETE:
        # A full tile has no tail. The host bounds size and the grid, so
        # the largest offset is size - 1 and fits signed int32.
        for block in range(tl.program_id(0), size // BLOCK, tl.num_programs(0)):
            i = block * BLOCK + tl.arange(0, BLOCK)
            if SMALL:
                row = i // SMALL
            else:
                row = i // factor
            tl.store(out + i, tl.load(inp + row))
        return
    # Grid-stride arithmetic is wide even when the final addresses fit int32.
    step = tl.num_programs(0).to(tl.int64) * BLOCK
    first = tl.program_id(0).to(tl.int64) * BLOCK
    for start in range(first, size, step):
        i = start + tl.arange(0, BLOCK)
        active = i < size
        pos = tl.where(active, i, 0).to(tl.int32)
        if SMALL:
            row = pos // SMALL
        else:
            row = pos // factor
        tl.store(out + i, tl.load(inp + row, active, 0), active)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["count", "total", "width", "tiles", "work"])
def _repeat_width_kernel(
    inp, prefix, out, count, total, width, tiles, work, BLOCK: tl.constexpr
):
    # All channels of a contiguous slice share one source index.
    first = tl.program_id(0).to(tl.int64)
    step = tl.num_programs(0).to(tl.int64)
    while first < work:
        tid = first.to(tl.int32)
        first += step
        out_row = tid // tiles
        index = out_row % total
        low = tl.full((), 0, tl.int32)
        high = count
        while low < high:
            mid = low + (high - low) // 2
            advance = tl.load(prefix + mid) <= index
            low = tl.where(advance, mid + 1, low)
            high = tl.where(advance, high, mid)
        col = (tid % tiles) * BLOCK + tl.arange(0, BLOCK)
        active = col < width
        valid = active & (low < count)
        col = tl.where(active, col, 0)
        # The validation kernel can fail asynchronously. Keep each load
        # bounded independently, including a supplied total above the sum.
        source_row = (out_row // total) * count + tl.minimum(low, count - 1)
        x = tl.load(inp + source_row * width + col, valid, 0)
        tl.store(out + out_row * width + col, x, active)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["size"])
def _short_indices_kernel(prefix, out, size, BLOCK: tl.constexpr):
    # One program owns the interval between two consecutive inclusive sums.
    # Bound both ends independently of the earlier asynchronous validation.
    row = tl.program_id(0)
    left = tl.load(prefix + tl.maximum(row - 1, 0), row > 0, 0)
    right = tl.load(prefix + row)
    start = tl.maximum(left, 0)
    stop = tl.minimum(right, size)
    for offset in range(start, stop, BLOCK):
        pos = offset + tl.arange(0, BLOCK)
        valid = pos < stop
        tl.store(out + tl.minimum(pos, stop - 1), row, valid)


def _launch(inp, prefix, out, dim, count, factor=1, kind="tensor"):
    if kind == "indices" and 0 < count <= 256 and 0 < out.numel() <= count * 128:
        with torch_device_fn.device(out.device):
            _short_indices_kernel[(count,)](
                prefix, out, out.numel(), BLOCK=64, num_warps=1
            )
        return out
    if (
        out.numel()
        and kind != "indices"
        and inp.is_contiguous()
        and max(inp.numel(), out.numel()) <= 2**31 - 1
    ):
        width = math.prod(inp.shape[dim + 1 :])
        if kind == "uniform" and width == 1:
            with torch_device_fn.device(out.device):
                _uniform_flat_kernel[(min(triton.cdiv(out.numel(), 1024), 65535),)](
                    inp,
                    out,
                    out.numel(),
                    factor,
                    SMALL=factor if factor <= 8 else 0,
                    COMPLETE=out.numel() % 1024 == 0,
                    BLOCK=1024,
                )
            return out
        if kind == "tensor" and count > 0 and width >= 256:
            # Use one power-of-two vector per tile and keep the last tile masked.
            block = min(1024, triton.next_power_of_2(width))
            tiles = triton.cdiv(width, block)
            work = (out.numel() // width) * tiles
            with torch_device_fn.device(out.device):
                _repeat_width_kernel[(min(work, 65535),)](
                    inp,
                    prefix,
                    out,
                    count,
                    out.shape[dim],
                    width,
                    tiles,
                    work,
                    BLOCK=block,
                )
            return out
    if out.numel():
        kernel = _repeat_kernel(out.ndim, dim, kind)
        with torch_device_fn.device(out.device):
            kernel[(min(triton.cdiv(out.numel(), 256), 65535),)](
                inp,
                prefix,
                out,
                out.numel(),
                count,
                factor,
                *out.shape,
                *(inp.stride() if kind != "indices" else [1]),
                BLOCK=256,
            )
    return out


_MAX_SIZE = (1 << 63) - 1


def _check_output(inp, dim, total):
    total = operator.index(total)
    if total < 0:
        raise RuntimeError("repeat_interleave output_size must be non-negative")
    # Check the axis independently, even when another extent is zero.
    if total > _MAX_SIZE:
        raise RuntimeError("repeat_interleave output dimension overflow")
    if dim is None:
        numel = total
    else:
        shape = list(inp.shape)
        shape[dim] = total
        numel = math.prod(shape)
    if numel > _MAX_SIZE or numel * inp.element_size() > _MAX_SIZE:
        raise RuntimeError("repeat_interleave output storage size overflow")


def _resolve_repeat_neg(inp):
    if not inp.is_neg():
        return inp
    if device.name == "npu" and not inp.is_contiguous() and not inp.is_complex():
        # Materialize the physical values in logical order before negation.
        # Older Ascend stacks can flatten a transposed neg view in storage order.
        inp = contiguous_cast(inp._neg_view())._neg_view()
    return resolve_neg(inp)


def _uniform_input(inp, repeats, dim):
    repeats = operator.index(repeats)
    if repeats < 0:
        raise RuntimeError("repeats must be non-negative")
    extent = inp.numel() if dim is None else inp.shape[dim]
    _check_output(inp, dim, extent * repeats)
    return _resolve_repeat_neg(inp), repeats


def _input_dim(inp, dim, *, preserve_views=False):
    if inp.ndim == 0 and dim is not None:
        raise IndexError("repeat_interleave dimension out of range for a scalar")
    # Triton reads physical storage, including when a lazy negative view is dense.
    if not preserve_views:
        inp = _resolve_repeat_neg(inp)
    if dim is None:
        if preserve_views:
            # Defer flattening until the gather has unpacked logical lanes.
            return inp, None
        inp = contiguous_cast(inp).view(-1)
        dim = 0
    if not -inp.ndim <= dim < inp.ndim:
        raise IndexError("repeat_interleave dimension out of range")
    return inp, dim % inp.ndim


def _checked_counts(repeats, output_size):
    if repeats.dtype not in (torch.int32, torch.int64):
        raise RuntimeError("repeats must have int32 or int64 dtype")
    if output_size is not None and output_size < 0:
        raise RuntimeError("repeat_interleave output_size must be non-negative")
    if repeats.numel() > _MAX_SIZE // 8:
        raise RuntimeError("repeat_interleave prefix storage size overflow")
    return resolve_neg(repeats) if repeats.is_neg() else repeats


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["count"])
def _ascend_prefix_status(repeats, prefix, meta, count, BLOCK: tl.constexpr):
    # One status word per grid owner, plus the exact final total. A checked
    # host readback precedes allocation/row writes on this release provider.
    pid = tl.program_id(0).to(tl.int64)
    step = tl.num_programs(0).to(tl.int64)
    lane = tl.arange(0, BLOCK).to(tl.int64)
    bad_count = tl.full((BLOCK,), 0, tl.int32)
    bad_prefix = tl.full((BLOCK,), 0, tl.int32)
    for start in range(pid * BLOCK, count, step * BLOCK):
        linear = start + lane
        active = linear < count
        offset = tl.where(active, linear, 0)
        value = tl.load(repeats + offset, active, other=0)
        end = tl.load(prefix + offset, active, other=0)
        bad_count = tl.maximum(bad_count, (active & (value < 0)).to(tl.int32))
        bad_prefix = tl.maximum(bad_prefix, (active & (end < 0)).to(tl.int32))
    status = tl.max(bad_count, axis=0) + 2 * tl.max(bad_prefix, axis=0)
    tl.store(meta + pid, status.to(tl.int64))
    if pid == 0:
        total = tl.load(prefix + count - 1)
        tl.store(meta + step, total)


def _ascend_checked_prefix(repeats, output_size):
    from flag_gems.ops.cumsum import cumsum

    # v5.5 has the generic copy/gather provider, not the master-only TLE
    # self-tensor provider with packed int32 metadata. Retain wide prefixes
    # and the same checked-before-copy contract without device assertions.
    if repeats.numel() == 0:
        if output_size not in (None, 0):
            raise RuntimeError("repeat_interleave output_size does not match repeats")
        return repeats, 0
    dense = contiguous_cast(repeats, dtype=torch.int64)
    prefix = cumsum(dense, dim=0, dtype=torch.int64)
    block = 256
    grid = min(triton.cdiv(dense.numel(), block), 256)
    meta = torch.empty(grid + 1, dtype=torch.int64, device=repeats.device)
    with torch_device_fn.device(repeats.device):
        _ascend_prefix_status[(grid,)](dense, prefix, meta, dense.numel(), BLOCK=block)
    values = meta.cpu().tolist()
    if any(status & 1 for status in values[:-1]):
        raise RuntimeError("repeats must be non-negative")
    if any(status & 2 for status in values[:-1]):
        raise RuntimeError("repeat_interleave prefix overflow")
    total = values[-1]
    if output_size is not None and total != output_size:
        raise RuntimeError("repeat_interleave output_size does not match repeats")
    return prefix, total


def _prefix(repeats, output_size):
    from flag_gems.ops.cumsum import cumsum

    repeats = _checked_counts(repeats, output_size)
    if device.name == "npu":
        return _ascend_checked_prefix(repeats, output_size)
    kunlun = device.vendor_name == "kunlunxin"
    gcu300 = device.name == "gcu" and not device.support_int64
    if not (kunlun or gcu300) and 0 < repeats.numel() <= 256:
        prefix = torch.empty(repeats.numel(), device=repeats.device, dtype=torch.int64)
        total = -1 if output_size is None else output_size
        with torch_device_fn.device(repeats.device):
            _short_prefix_kernel[(1,)](
                repeats, prefix, repeats.numel(), repeats.stride(0), total, BLOCK=256
            )
        if output_size is None:
            total = int(prefix[-1].item())
            if total < 0:
                raise RuntimeError("repeat_interleave output_size must be non-negative")
        return prefix, total
    dense = contiguous_cast(repeats)
    if dense.numel() == 0:
        if output_size not in (None, 0):
            raise RuntimeError(
                "repeat_interleave output_size does not match empty repeats"
            )
        return dense, 0
    if kunlun:
        # XPU cannot reliably lower device_assert. Use its scalar assertion
        # implementation, and compare totals as Python integers (never FP32).
        import flag_gems
        from flag_gems.ops.ge import ge_scalar

        # Use the XPU scan. A masked carry load in the generic multi-tile
        # row scan can read a nonzero carry for the first tile on XPU.
        prefix = flag_gems.cumsum(dense, dim=0, dtype=torch.int64)

        flag_gems._assert_async(
            flag_gems.all(ge_scalar(dense, 0)), "repeats must be non-negative"
        )
        flag_gems._assert_async(
            flag_gems.all(ge_scalar(prefix, 0)), "repeat_interleave prefix overflow"
        )
        actual = int(prefix[-1].item())
        if output_size is not None and actual != output_size:
            raise RuntimeError("repeat_interleave output_size does not match repeats")
        return prefix, actual
    prefix = cumsum(dense, dim=0, dtype=torch.int64)
    # Dynamic output shape requires a readback only when the caller omitted it.
    total = int(prefix[-1].item()) if output_size is None else output_size
    if total < 0:
        raise RuntimeError("repeat_interleave output_size must be non-negative")
    with torch_device_fn.device(repeats.device):
        if gcu300:
            _validate_repeats_gcu300[(min(dense.numel(), 65535),)](
                dense, prefix, dense.numel(), total, num_warps=1
            )
        else:
            _validate_repeats[(triton.cdiv(dense.numel(), 256),)](
                dense, prefix, dense.numel(), total, BLOCK=256
            )
    return prefix, total


def repeat_interleave_self_int(inp, repeats, dim=None, *, output_size=None):
    logger.debug("GEMS REPEAT_INTERLEAVE_SELF_INT")
    inp, repeats = _uniform_input(inp, repeats, dim)
    inp, dim = _input_dim(inp, dim)
    shape = list(inp.shape)
    shape[dim] *= repeats
    if output_size is not None and output_size != shape[dim]:
        raise RuntimeError("repeat_interleave output_size does not match repeats")
    out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
    return _launch(inp, inp, out, dim, inp.shape[dim], repeats, "uniform")


def _indices_input(repeats, output_size, prefix_fn=None):
    if repeats.ndim != 1:
        raise RuntimeError("repeat_interleave expects a one-dimensional repeats tensor")
    if output_size is not None:
        _check_output(repeats, None, output_size)
    prefix, total = (prefix_fn or _prefix)(repeats, output_size)
    if output_size is None:
        _check_output(repeats, None, total)
    return prefix, total


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["count", "stride"])
def _scan_and_expand(repeats, prefix, out, count, stride, BLOCK: tl.constexpr):
    # Dynamic output length already requires a host read. For small vectors
    # emit short spans during that same scan, retaining the full prefix for
    # the ordinary path when the total exceeds the bounded scratch space.
    row = tl.arange(0, BLOCK)
    active = row < count
    addr = tl.where(active, row, 0).to(tl.int64) * stride
    value = tl.load(repeats + addr, active, 0).to(tl.int64)
    end = tl.cumsum(value, 0)
    # The first signed overflow of a nonnegative scan has a negative end.
    invalid = tl.min(value, 0) < 0
    overflow = tl.min(end, 0) < 0
    status = tl.where(invalid, -1, tl.where(overflow, -2, end))
    tl.store(prefix + row, status, active)
    if (tl.min(status, 0) >= 0) & (tl.max(end, 0) <= count * 32):
        # Proven small above, including the largest run and every start.
        length = value.to(tl.int32)
        start = end.to(tl.int32) - length
        for step in range(0, tl.max(length, 0), 8):
            col = step + tl.arange(0, 8)
            mask = col[None, :] < length[:, None]
            pos = start[:, None] + col[None, :]
            tl.store(out + tl.where(mask, pos, 0), row[:, None], mask)


def _small_plan(repeats):
    repeats = _checked_counts(repeats, None)
    count = repeats.numel()
    prefix = torch.empty(count, device=repeats.device, dtype=torch.int64)
    # At most 64 KiB for 256 int64 runs. Shrink only fresh output metadata.
    out = torch.empty(count * 32, device=repeats.device, dtype=repeats.dtype)
    with torch_device_fn.device(repeats.device):
        _scan_and_expand[(1,)](
            repeats, prefix, out, count, repeats.stride(0), BLOCK=256
        )
    total = int(prefix[-1].item())
    if total == -1:
        raise RuntimeError("repeats must be non-negative")
    if total == -2:
        raise RuntimeError("repeat_interleave prefix overflow")
    return prefix, out, total


def _small_indices(repeats):
    prefix, out, total = _small_plan(repeats)
    count = repeats.numel()
    _check_output(repeats, None, total)
    if total <= out.numel():
        return out.resize_(total)
    out = torch.empty(total, device=repeats.device, dtype=repeats.dtype)
    return _launch(repeats, prefix, out, 0, count, kind="indices")


def repeat_interleave_tensor(repeats, *, output_size=None):
    logger.debug("GEMS REPEAT_INTERLEAVE_TENSOR")
    if (
        output_size is None
        and device.vendor_name == "nvidia"
        and repeats.ndim == 1
        and 0 < repeats.numel() <= 256
    ):
        return _small_indices(repeats)
    prefix, total = _indices_input(repeats, output_size)
    out = torch.empty((total,), dtype=repeats.dtype, device=repeats.device)
    return _launch(repeats, prefix, out, 0, repeats.numel(), kind="indices")


def _tensor_input(
    inp, repeats, dim, output_size, prefix_fn=None, *, preserve_views=False
):
    if output_size is not None:
        _check_output(inp, dim, output_size)
    inp, dim = _input_dim(inp, dim, preserve_views=preserve_views)
    if repeats.ndim > 1:
        raise RuntimeError("repeats must be a scalar or vector")
    if repeats.device != inp.device:
        if repeats.device.type != "cpu":
            raise RuntimeError("repeats must be on CPU or the input device")
        repeats = repeats.to(device=inp.device)
    count = inp.numel() if dim is None else inp.shape[dim]
    if repeats.numel() == 1:
        repeats = repeats.reshape(1).expand(count)
    elif repeats.numel() != count:
        raise RuntimeError("repeats length must match the input dimension")
    prefix, total = (prefix_fn or _prefix)(repeats, output_size)
    if output_size is None:
        _check_output(inp, dim, total)
    if dim is None:
        return inp, dim, prefix, [total]
    shape = list(inp.shape)
    shape[dim] = total
    return inp, dim, prefix, shape


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["width"])
def _repeat_mapped_rows(
    inp, indices, out, width, FULL: tl.constexpr, BLOCK: tl.constexpr
):
    # The map was written by the short prefix scan. Each tile now needs
    # only one contiguous input row, without a dependent prefix search.
    row = tl.program_id(1)
    src = tl.load(indices + row).to(tl.int32)
    tile = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    if FULL:
        # The grid covers complete rows. Form offsets in whole tiles so the
        # compiler can vectorize each pointer at its own known alignment.
        tiles = tl.num_programs(0)
        read = (src * tiles + tile) * BLOCK + lane
        write = (row * tiles + tile) * BLOCK + lane
        tl.store(out + write, tl.load(inp + read))
        return
    col = tile * BLOCK + lane
    live = col < width
    col = tl.where(live, col, 0)
    value = tl.load(inp + src * width + col, live, 0)
    tl.store(out + row * width + col, value, live)


def _repeat_first_axis(inp, repeats):
    prefix, indices, total = _small_plan(repeats)
    _check_output(inp, 0, total)
    out = torch.empty((total, *inp.shape[1:]), dtype=inp.dtype, device=inp.device)
    if not total:
        return out
    count = repeats.numel()
    if total > indices.numel() or out.numel() > 2**31 - 1:
        return _launch(inp, prefix, out, 0, count)
    width = inp.numel() // count
    block = min(1024, triton.next_power_of_2(width))
    with torch_device_fn.device(inp.device):
        _repeat_mapped_rows[(triton.cdiv(width, block), total)](
            inp, indices, out, width, FULL=width % block == 0, BLOCK=block
        )
    return out


def _needs_gather(inp):
    return inp.is_complex() or (torch.is_grad_enabled() and inp.requires_grad)


def _gather_values(inp):
    if not inp.is_complex():
        return _resolve_repeat_neg(inp)
    import flag_gems

    if device.name == "npu":
        # Read physical lanes before applying the two independent signs.
        # On older NPU stacks .real can return a copy without the imaginary
        # storage, so reconstructing imag from its storage offset is unsafe.
        raw = inp.conj() if inp.is_conj() else inp
        if raw.is_neg():
            raw = raw._neg_view()
        lanes = contiguous_cast(torch.view_as_real(raw))
        if not (inp.is_neg() or inp.is_conj()):
            return lanes
        real = contiguous_cast(lanes.select(-1, 0))
        imag = contiguous_cast(lanes.select(-1, 1))
        if inp.is_neg():
            real = resolve_neg(real._neg_view())
        if inp.is_neg() != inp.is_conj():
            imag = resolve_neg(imag._neg_view())
        return flag_gems.stack((real, imag), dim=-1)

    if not (inp.is_conj() or inp.is_neg()):
        return torch.view_as_real(inp)

    # The imaginary component follows the real one in interleaved storage.
    # Its sign also includes conjugation. Avoid inp.imag redispatching to
    # _conj while the full set of registered operators is active.
    real = inp.real
    imag = real.as_strided(real.shape, real.stride(), real.storage_offset() + 1)
    if inp.is_conj():
        imag = imag._neg_view()
    return flag_gems.stack((resolve_neg(real), resolve_neg(imag)), dim=-1)


class _RepeatInterleaveGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, dim, indices):
        import flag_gems

        ctx.save_for_backward(indices)
        ctx.original_shape = inp.shape
        ctx.input_shape = (inp.numel(),) if dim is None else inp.shape
        ctx.dim = 0 if dim is None else dim
        if not inp.numel() or not indices.numel():
            shape = list(ctx.input_shape)
            shape[ctx.dim] = indices.numel()
            return inp.new_empty(shape)

        with torch_device_fn.device(inp.device):
            values = _gather_values(inp)
            if dim is None:
                values = (
                    values.reshape(-1, 2) if inp.is_complex() else values.reshape(-1)
                )
            out = flag_gems.index_select(values, ctx.dim, indices)
        return torch.view_as_complex(out) if inp.is_complex() else out

    @staticmethod
    def backward(ctx, grad):
        (indices,) = ctx.saved_tensors
        result = _RepeatInterleaveGatherBackward.apply(
            grad, ctx.input_shape, ctx.dim, indices
        )
        return result.reshape(ctx.original_shape), None, None


class _RepeatInterleaveGatherBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad, shape, dim, indices):
        import flag_gems

        ctx.save_for_backward(indices)
        ctx.dim = dim
        if not grad.numel():
            return grad.new_zeros(shape)
        sizes = (*shape, 2) if grad.is_complex() else shape
        with torch_device_fn.device(grad.device):
            out = flag_gems.index_select_backward(
                _gather_values(grad).contiguous(), sizes, dim, indices
            )
        return torch.view_as_complex(out) if grad.is_complex() else out

    @staticmethod
    def backward(ctx, grad_inp):
        (indices,) = ctx.saved_tensors
        return (
            _RepeatInterleaveGather.apply(grad_inp, ctx.dim, indices),
            None,
            None,
            None,
        )


def _repeat_gather(inp, repeats, dim, output_size, prefix_fn=None, indices_fn=None):
    # Keep the original view connected to autograd. The custom gather
    # resolves lazy bits inside forward and saves only the checked row map.
    inp, dim, prefix, shape = _tensor_input(
        inp, repeats, dim, output_size, prefix_fn, preserve_views=True
    )
    total = shape[0 if dim is None else dim]
    if total > _MAX_SIZE // 8:
        raise RuntimeError("repeat_interleave index storage size overflow")
    if indices_fn is not None:
        indices = indices_fn(prefix, total, torch.int64)
    else:
        indices = torch.empty(total, dtype=torch.int64, device=inp.device)
        _launch(prefix, prefix, indices, 0, prefix.numel(), kind="indices")
    return _RepeatInterleaveGather.apply(inp, dim, indices)


def repeat_interleave_self_tensor(inp, repeats, dim=None, *, output_size=None):
    logger.debug("GEMS REPEAT_INTERLEAVE_SELF_TENSOR")
    # On Ascend, separate the prefix search from the indirect input load.
    # BiSheng can abort when both are fused in the generic copy kernel.
    if device.name == "npu" or _needs_gather(inp):
        return _repeat_gather(inp, repeats, dim, output_size)
    if (
        output_size is None
        and device.vendor_name == "nvidia"
        and inp.ndim > 1
        and dim in (0, -inp.ndim)
        and repeats.ndim == 1
        and repeats.device == inp.device
        and 0 < repeats.numel() == inp.shape[0] <= 256
        and inp.is_contiguous()
        and inp.shape[0] * 256 <= inp.numel() <= 2**31 - 1
    ):
        return _repeat_first_axis(resolve_neg(inp) if inp.is_neg() else inp, repeats)
    inp, dim, prefix, shape = _tensor_input(inp, repeats, dim, output_size)
    out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
    return _launch(inp, prefix, out, dim, inp.shape[dim])
