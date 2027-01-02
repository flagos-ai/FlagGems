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
import operator

import torch
import triton
import triton.language as tl

from flag_gems.ops.aminmax import (
    _maximum_with_nan,
    _minimum_with_nan,
    _runtime_offset,
    aminmax_backward,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.codegen_config_utils import get_codegen_config
from flag_gems.utils.limits import get_dtype_max, get_dtype_min

logger = logging.getLogger(__name__)


@triton.jit
def _widen(values):
    if values.dtype == tl.bfloat16:
        return values.to(tl.float32)
    elif values.dtype.is_int() and values.dtype.int_bitwidth < 32:
        return values.to(tl.int32)
    else:
        return values


@triton.jit
def _load_pair(
    src, hi_src, valid, MERGE: tl.constexpr, NEG: tl.constexpr, FP64: tl.constexpr
):
    dtype: tl.constexpr = src.dtype.element_ty
    lo = tl.load(src, valid, other=0)
    if MERGE:
        hi = tl.load(hi_src, valid, other=0)
        lo, hi = _widen(lo), _widen(hi)
        upper = tl.full((), get_dtype_max(dtype), lo.dtype)
        lower = tl.full((), get_dtype_min(dtype), hi.dtype)
    elif FP64:
        # The vector backend cannot broadcast a float64 neutral value. Order
        # IEEE bits as signed keys and reserve the extreme keys for NaN.
        if NEG:
            lo = lo ^ (-0x8000000000000000)
        upper: tl.constexpr = 0x7FFFFFFFFFFFFFFF
        lower: tl.constexpr = -0x8000000000000000
        nan = (lo & upper) > 0x7FF0000000000000
        ordered = lo ^ ((lo >> 63) & upper)
        lo = tl.where(nan, lower, ordered)
        hi = tl.where(nan, upper, ordered)
    else:
        if NEG:
            lo = -lo
        lo = _widen(lo)
        hi = lo
        upper = tl.full((), get_dtype_max(dtype), lo.dtype)
        lower = tl.full((), get_dtype_min(dtype), lo.dtype)
    return tl.where(valid, lo, upper), tl.where(valid, hi, lower)


@triton.jit
def _reduce_tile(
    X,
    XHi,
    Meta,
    base,
    out_valid,
    begin,
    reduced,
    inner,
    reduce_rank,
    kept_rank,
    step,
    BR: tl.constexpr,
    DENSE: tl.constexpr,
    GATHER_SPAN: tl.constexpr,
    ROW_MAJOR: tl.constexpr,
    STRIDED: tl.constexpr,
    MERGE: tl.constexpr,
    NEG: tl.constexpr,
    FP64: tl.constexpr,
):
    lanes = tl.arange(0, BR)
    # When the entire tile fits, slide the last read back into the input.
    # Duplicate reads are harmless for extrema (including NaNs), never for
    # the tie counts in backward. Output tiles remain disjoint.
    if DENSE:
        begin = tl.minimum(begin, reduced - BR)
    r = begin + lanes
    if DENSE:
        if ROW_MAJOR:
            index = base[:, None] + r[None, :]
        else:
            index = base[None, :] + (r * inner)[:, None]
        value = tl.load(X + index)
        if NEG:
            value = -value
        value = _widen(value)
        return value, value
    elif GATHER_SPAN:
        # Load a contiguous span, then select the sampled lanes in UB.
        dtype: tl.constexpr = X.dtype.element_ty
        span = tl.arange(0, GATHER_SPAN)
        last = tl.minimum(reduced - 1 - begin, BR - 1)
        values = tl.load(
            X + base + begin * step + span,
            span <= last * step,
            other=0,
        )
        data = tl.gather(values, lanes * step, 0)
        if NEG:
            data = -data
        data = _widen(data)
        upper = tl.full((), get_dtype_max(dtype), data.dtype)
        lower = tl.full((), get_dtype_min(dtype), data.dtype)
        return (
            tl.where(r < reduced, data, upper)[None, :],
            tl.where(r < reduced, data, lower)[None, :],
        )
    else:
        if STRIDED:
            offset = _runtime_offset(r, Meta + 2 * kept_rank, reduce_rank, 2, 1)
        elif ROW_MAJOR:
            offset = r
        else:
            offset = r * inner
        r_valid = r < reduced
        if ROW_MAJOR:
            index = base[:, None] + offset[None, :]
            valid = out_valid[:, None] & r_valid[None, :]
        else:
            index = base[None, :] + offset[:, None]
            valid = out_valid[None, :] & r_valid[:, None]
        return _load_pair(X + index, XHi + index, valid, MERGE, NEG, FP64)


@triton.jit(
    do_not_specialize=[
        "X",
        "XHi",
        "Min",
        "Max",
        "Meta",
        "outer",
        "reduced",
        "inner",
        "tiles_per_part",
        "output_tiles",
        "tasks",
        "tiles_in_row",
        "kept_rank",
        "reduce_rank",
        "pitch",
        "step",
    ]
)
def _aminmax_reduce(
    X,
    XHi,
    Min,
    Max,
    Meta,
    outer,
    reduced,
    inner,
    tiles_per_part,
    output_tiles,
    tasks,
    tiles_in_row,
    kept_rank,
    reduce_rank,
    pitch,
    step,
    DENSE: tl.constexpr,
    SINGLE: tl.constexpr,
    GATHER_SPAN: tl.constexpr,
    BM: tl.constexpr,
    BR: tl.constexpr,
    ROW_MAJOR: tl.constexpr,
    STRIDED: tl.constexpr,
    MERGE: tl.constexpr,
    OFFSET64: tl.constexpr,
    NEG: tl.constexpr,
    FP64: tl.constexpr,
    DECODE: tl.constexpr,
):
    if DENSE and ROW_MAJOR and BM > 1 and SINGLE:
        reduced = tl.multiple_of(reduced, BR)
    if DENSE and not ROW_MAJOR:
        inner = tl.multiple_of(inner, BM)
    lanes = tl.arange(0, BM)
    for task in range(tl.program_id(0), tasks, tl.num_programs(0)):
        part = task // output_tiles
        tile = task % output_tiles
        if OFFSET64:
            tile = tile.to(tl.int64)
        if ROW_MAJOR:
            out = tile * BM + lanes
            out_valid = out < outer
            if GATHER_SPAN:
                base = tile * pitch
            elif STRIDED:
                base = _runtime_offset(out, Meta, kept_rank, 2, 1)
            elif DENSE and BM > 1 and not SINGLE:
                # Sliding reads are in bounds for both rows. In an odd
                # final pair, the second lane reads the last valid row
                # again, and its store remains masked.
                base = tl.minimum(out, outer - 1) * reduced
            else:
                base = out * reduced
        else:
            group = tile // tiles_in_row
            col = (tile % tiles_in_row) * BM + lanes
            base = group * reduced * inner + col
            out = group * inner + col
            out_valid = col < inner
        first = part * tiles_per_part
        if OFFSET64:
            first = first.to(tl.int64)
        stop = tl.minimum(first + tiles_per_part, tl.cdiv(reduced, BR))
        lo, hi = _reduce_tile(
            X,
            XHi,
            Meta,
            base,
            out_valid,
            first * BR,
            reduced,
            inner,
            reduce_rank,
            kept_rank,
            step,
            BR,
            DENSE,
            GATHER_SPAN,
            ROW_MAJOR,
            STRIDED,
            MERGE,
            NEG,
            FP64,
        )
        if not SINGLE:
            for r_tile in range(first + 1, stop):
                a, b = _reduce_tile(
                    X,
                    XHi,
                    Meta,
                    base,
                    out_valid,
                    r_tile * BR,
                    reduced,
                    inner,
                    reduce_rank,
                    kept_rank,
                    step,
                    BR,
                    DENSE,
                    GATHER_SPAN,
                    ROW_MAJOR,
                    STRIDED,
                    MERGE,
                    NEG,
                    FP64,
                )
                lo = _minimum_with_nan(lo, a)
                hi = _maximum_with_nan(hi, b)
        axis: tl.constexpr = 1 if ROW_MAJOR else 0
        lo = tl.reduce(lo, axis, _minimum_with_nan)
        hi = tl.reduce(hi, axis, _maximum_with_nan)
        if DECODE:
            lo = lo ^ ((lo >> 63) & 0x7FFFFFFFFFFFFFFF)
            hi = hi ^ ((hi >> 63) & 0x7FFFFFFFFFFFFFFF)
        out += part * outer * inner
        tl.store(Min + out, lo, out_valid)
        tl.store(Max + out, hi, out_valid)


@triton.jit(do_not_specialize=["Src", "Dst", "Meta", "n", "rank"])
def _copy_output(
    Src, Dst, Meta, n, rank, NEG: tl.constexpr, FP64: tl.constexpr, BLOCK: tl.constexpr
):
    for tile in range(tl.program_id(0), tl.cdiv(n, BLOCK), tl.num_programs(0)):
        index = tile.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        dst = _runtime_offset(index, Meta, rank, 2, 1)
        value = tl.load(Src + index, index < n, other=0)
        if NEG:
            if FP64:
                value = value ^ (-0x8000000000000000)
            else:
                value = -value
        tl.store(Dst + dst, value, index < n)


def _metadata(tensor, axes):
    entries = [
        value for axis in axes for value in (tensor.size(axis), tensor.stride(axis))
    ]
    return torch.tensor(entries, dtype=torch.int64, device=tensor.device)


def _storage_view(tensor):
    # Same-itemsize views keep storage offsets and strides. Passing typed
    # pointers at launch avoids a device pointer bitcast on Ascend.
    if tensor.dtype == torch.float64:
        raw = tensor._neg_view() if tensor.is_neg() else tensor
        return raw.view(torch.int64)
    return tensor


def _axes(dim, rank):
    if dim is None:
        return tuple(range(rank))
    dims = (dim,) if isinstance(dim, int) else tuple(dim)
    axes = []
    limit = max(rank, 1)
    for axis in dims:
        axis = operator.index(axis)
        if not -limit <= axis < limit:
            raise IndexError(f"Dimension out of range (got {axis} for rank {rank})")
        axis %= limit
        if axis in axes:
            raise RuntimeError(f"dim {axis} appears multiple times")
        axes.append(axis)
    return tuple(sorted(axes)) if rank else ()


def _layout(inp, axes):
    shape = inp.shape
    if inp.is_contiguous():
        if len(axes) == inp.ndim:
            return 1, inp.numel(), 1, False
        if not axes:
            return inp.numel(), 1, 1, False
        first, last = axes[0], axes[-1]
        if last - first + 1 == len(axes):
            return (
                math.prod(shape[:first]),
                math.prod(shape[first : last + 1]),
                math.prod(shape[last + 1 :]),
                False,
            )
    reduced = math.prod(shape[axis] for axis in axes)
    return inp.numel() // reduced, reduced, 1, True


def _forward(inp, dim, keepdim, out=None):
    axes = _axes(dim, inp.ndim)
    if inp.is_complex() or inp.is_quantized:
        raise RuntimeError(f"aminmax is not implemented for {inp.dtype}")
    empty_axes = [axis for axis in axes if inp.shape[axis] == 0]
    if empty_axes:
        if dim is not None:
            raise IndexError(
                f"aminmax: Expected reduction dim {empty_axes[0]} to have non-zero size."
            )
        raise RuntimeError(
            "aminmax(): cannot compute aminmax over an empty dimension "
            "as the operation has no identity."
        )
    shape = tuple(
        1 if axis in axes else size
        for axis, size in enumerate(inp.shape)
        if keepdim or axis not in axes
    )
    if out is None:
        lo = torch.empty(shape, dtype=inp.dtype, device=inp.device)
        hi = torch.empty(shape, dtype=inp.dtype, device=inp.device)
    else:
        lo, hi = out
        for target in out:
            if target.shape != shape:
                target.resize_(shape)
    if lo.numel() == 0:
        return lo, hi

    outer, reduced, inner, strided = _layout(inp, axes)
    cores = get_codegen_config().max_grid_size[0]
    row_major = inner == 1
    # Two masked accumulators share UB with the masked input tile and indices.
    capacity = 2048 if inp.element_size() > 4 else 4096
    src = _storage_view(inp)
    meta = src
    kept_rank = reduce_rank = 0
    # For samples at most one DMA block apart, load a contiguous window.
    # Bound its footprint in UB and fit the sample tile inside that window.
    gather = (
        strided
        and inp.ndim == 2
        and len(axes) == 1
        and 0 < inp.stride(axes[0]) * inp.element_size() <= 32
        and inp.dtype in (torch.float16, torch.bfloat16, torch.float32)
    )
    pitch = inp.stride(1 - axes[0]) if gather else 0
    step = inp.stride(axes[0]) if gather else 0
    gather_span = 0
    if row_major:
        br = min(triton.next_power_of_2(reduced), 512 if strided else capacity)
        bm = min(triton.next_power_of_2(triton.cdiv(outer, cores)), 32, capacity // br)
        if gather:
            # Reserve half the tile budget for the input window. The stride
            # remains a runtime value, including in the last partial tile.
            gather_span = capacity // 2
            br = min(br, gather_span // triton.next_power_of_2(step))
            bm = 1
        elif strided:
            kept = tuple(axis for axis in range(inp.ndim) if axis not in axes)
            meta = _metadata(inp, kept + axes)
            kept_rank = len(kept)
            reduce_rank = len(axes)
        tiles_in_row = 1
    else:
        width = triton.next_power_of_2(max(8, triton.cdiv(outer * inner, cores)))
        bm = min(256, triton.next_power_of_2(inner), width)
        # Column tiles also need room for the compiler's strided access
        # staging and automatic multibuffering.
        br = min(triton.next_power_of_2(reduced), min(capacity, 2048) // bm)
        tiles_in_row = triton.cdiv(inner, bm)
        tiles = outer * tiles_in_row
    # A single-pass row needs no live accumulator across tiles. Use
    # that space for more rows if there is more work than one wave.
    # A flat reduction can instead widen its dense read.
    narrow = not strided and inp.element_size() <= 4
    if narrow and row_major:
        if outer == 1 and reduced >= 2 * capacity:
            br = 2 * capacity
        elif outer > bm * cores and reduced <= br:
            bm *= 2
    # A full column panel can slide the final reduction tile back, just
    # like a single dense row. No output lane may cross the inner boundary.
    dense = (
        narrow
        and reduced >= br
        and (not row_major or bm == 1 or reduced % br == 0)
        and (outer if row_major else inner) % bm == 0
    )
    if dense and row_major and outer > cores and reduced > br:
        # Two rows per tile fit when both extrema share a dense load.
        # More than half a wave of tiles keeps each row on one core.
        bm = 2
    if dense and not row_major and reduced >= 2 * br:
        br *= 2
    if row_major:
        tiles = triton.cdiv(outer, bm)
    reduce_tiles = triton.cdiv(reduced, br)
    # Split only across available parallel lanes. Rounding up here
    # would send a few partials into another wave and add a merge.
    split_capacity = max(1, cores // tiles)
    tiles_per_part = triton.cdiv(reduce_tiles, split_capacity)
    if dense and reduce_tiles <= 2:
        tiles_per_part = reduce_tiles
    parts = triton.cdiv(reduce_tiles, tiles_per_part)
    tasks = parts * tiles
    use_i64 = inp.numel() >= 2**31 - 2 * capacity or (
        gather and (outer - 1) * pitch + reduced * step >= 2**31 - gather_span
    )
    fp64 = inp.dtype == torch.float64
    if parts == 1:
        part_lo, part_hi = _storage_view(lo), _storage_view(hi)
    else:
        part_lo = torch.empty((parts, lo.numel()), dtype=src.dtype, device=inp.device)
        part_hi = torch.empty_like(part_lo)

    with torch_device_fn.device(inp.device):
        _aminmax_reduce[(min(cores, tasks),)](
            src,
            src,
            part_lo,
            part_hi,
            meta,
            outer,
            reduced,
            inner,
            tiles_per_part,
            tiles,
            tasks,
            tiles_in_row,
            kept_rank,
            reduce_rank,
            pitch,
            step,
            dense,
            tiles_per_part == 1,
            gather_span,
            bm,
            br,
            row_major,
            strided,
            False,
            use_i64,
            inp.is_neg(),
            fp64,
            fp64 and parts == 1,
        )
        if parts > 1:
            # Partial extrema are [part, output]. Reuse the column reduction
            # with separate input buffers and decode float64 only at writeout.
            # Size the merge by its share of the device wave. This
            # stays fixed as the active reduction length changes.
            bp = triton.next_power_of_2(split_capacity)
            width = min(128, triton.next_power_of_2(lo.numel()), 1024 // bp)
            tiles = triton.cdiv(lo.numel(), width)
            _aminmax_reduce[(min(cores, tiles),)](
                part_lo,
                part_hi,
                _storage_view(lo),
                _storage_view(hi),
                part_lo,
                1,
                parts,
                lo.numel(),
                1,
                tiles,
                tiles,
                tiles,
                0,
                0,
                0,
                0,
                False,
                True,
                0,
                width,
                bp,
                False,
                False,
                True,
                use_i64,
                False,
                fp64,
                fp64,
            )
    return lo, hi


class _AminmaxFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, dim, keepdim):
        lo, hi = _forward(inp, dim, keepdim)
        ctx.save_for_backward(inp, lo, hi)
        ctx.dim = _axes(dim, inp.ndim) if inp.ndim else None
        ctx.keepdim = keepdim
        return lo, hi

    @staticmethod
    def backward(ctx, grad_lo, grad_hi):
        inp, lo, hi = ctx.saved_tensors
        if inp.numel() == 0:
            return torch.empty_like(inp), None, None
        return (
            aminmax_backward(grad_lo, grad_hi, inp, lo, hi, ctx.dim, ctx.keepdim),
            None,
            None,
        )


def aminmax(inp, dim=None, keepdim=False, *, out=None):
    """Return the minimum and maximum over a dimension or the entire tensor."""
    logger.debug("GEMS_ASCEND AMINMAX")
    grad_enabled = torch.is_grad_enabled()
    if out is None:
        if grad_enabled and inp.requires_grad:
            return _AminmaxFunction.apply(inp, dim, keepdim)
        return _forward(inp, dim, keepdim)

    min_out, max_out = out
    if grad_enabled and (
        inp.requires_grad or min_out.requires_grad or max_out.requires_grad
    ):
        raise RuntimeError("aminmax(): out= does not support automatic differentiation")
    if any(target.dtype != inp.dtype or target.device != inp.device for target in out):
        raise RuntimeError(
            "aminmax(): out tensors must match the input dtype and device"
        )

    # ATen's negative-bit fallback supports one mutable view in the
    # first return slot only. Reject unsupported outputs before writing.
    if max_out.is_neg():
        raise RuntimeError(
            "aminmax(): unsupported negative view for the maximum output"
        )
    for target in out:
        if torch._debug_has_internal_overlap(target) == 1:
            raise RuntimeError("aminmax(): out tensor has overlapping elements")
        if target.is_inference() and not torch._C.is_inference_mode_enabled():
            raise RuntimeError(
                "cannot update an inference tensor outside inference mode"
            )

    alias = torch._C._is_alias_of
    direct = (
        min_out.is_contiguous()
        and max_out.is_contiguous()
        and not min_out.is_neg()
        and not (alias(inp, min_out) or alias(inp, max_out) or alias(min_out, max_out))
    )
    old_shapes = [target.shape for target in out]
    results = _forward(inp, dim, keepdim, out if direct else None)
    if not direct:
        with torch_device_fn.device(inp.device):
            for target, result in zip(out, results):
                if target.shape != result.shape:
                    target.resize_(result.shape)
            for target, result in zip(out, results):
                if not result.numel():
                    continue
                block = 256
                grid = min(
                    get_codegen_config().max_grid_size[0],
                    triton.cdiv(result.numel(), block),
                )
                _copy_output[(grid,)](
                    _storage_view(result),
                    _storage_view(target),
                    _metadata(target, range(target.ndim)),
                    result.numel(),
                    target.ndim,
                    target.is_neg(),
                    target.dtype == torch.float64,
                    block,
                )
    # Raw stores bypass ADInplaceOrView. The dispatcher accounts for
    # both outputs of aten::_aminmax.out, but direct calls must do so here.
    # A resize already bumps the counter once. A shared TensorImpl is
    # resized only once, and the second write still counts on Ascend.
    if not torch._C._dispatch_tls_is_dispatch_key_excluded(
        torch._C.DispatchKey.ADInplaceOrView
    ):
        if old_shapes[0] == min_out.shape:
            torch.autograd.graph.increment_version(min_out)
        if min_out is max_out or old_shapes[1] == max_out.shape:
            torch.autograd.graph.increment_version(max_out)
    return min_out, max_out


def _aminmax(inp):
    """Use the bounded reduction for the legacy whole-tensor overload too."""
    logger.debug("GEMS_ASCEND _AMINMAX")
    return _forward(inp, None, False)


def _aminmax_out(inp, *, out0, out1):
    logger.debug("GEMS_ASCEND _AMINMAX_OUT")
    return aminmax(inp, out=(out0, out1))
