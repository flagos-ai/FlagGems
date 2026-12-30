# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

import importlib
import logging
from typing import Callable, Mapping

import numpy as np
import torch
import triton
import triton.language as tl

from flag_gems.ops.index_put import (
    _check_index_put_write_operands,
    _index_put_common_forward,
    _index_put_inplace_checked,
    _index_put_prepared,
    _prepare,
    broadcast_indices,
    get_max_rank_shape,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer, write_atomic
from flag_gems.utils.indexing_kernels import _check_kunlun_indices

logger = logging.getLogger(__name__)


def _prod(values):
    out = 1
    for v in values:
        out *= v
    return out


def _fast_broadcast_shape(indices):
    """Broadcast index shapes without dispatching torch.broadcast_shapes."""
    first = tuple(indices[0].shape)
    if len(indices) == 1:
        return first
    shapes = [tuple(t.shape) for t in indices]
    if all(shape == first for shape in shapes):
        return first
    nd = max(len(shape) for shape in shapes)
    res = [1] * nd
    for shape in shapes:
        pad = nd - len(shape)
        for d in range(nd):
            v = shape[d - pad] if d >= pad else 1
            cur = res[d]
            if cur == 1:
                res[d] = v
            elif v != 1 and v != cur:
                return None
    return tuple(res)


def _broadcast_strides(src_shape, src_strides, target_shape):
    """Effective element strides after broadcasting src to target_shape.

    Returns None when the shapes are not broadcast-compatible (the common
    path then raises the existing error).  Expanded/unit dims use stride 0.
    """
    target_rank = len(target_shape)
    src_rank = len(src_shape)
    if src_rank > target_rank:
        return None
    pad = target_rank - src_rank
    out = []
    for d in range(target_rank):
        td = target_shape[d]
        if d < pad:
            out.append(0)
            continue
        sd = src_shape[d - pad]
        if sd == td:
            out.append(0 if td == 1 else int(src_strides[d - pad]))
        elif sd == 1:
            out.append(0)
        else:
            return None
    return tuple(out)


def _max_linear_offset(shape, strides):
    total = 0
    for dim, stride in zip(shape, strides):
        if dim > 0 and stride > 0:
            total += (dim - 1) * stride
    return total


class _BoundsKernels:
    """Fused out-of-bounds validation for contiguous int32/int64 indices.

    One kernel checks every index tensor and writes one count per program;
    the host performs a single small readback and raises the established
    RuntimeError message when any count is nonzero.
    """

    def __init__(self):
        self.overloads: Mapping[tuple, Callable] = {}

    def get(self, count, wide):
        key = (count, bool(wide))
        fn = self.overloads.get(key)
        if fn is not None:
            return fn
        code = IndentedBuffer()
        _gen_imports(code)
        name = f"_kx_index_put_bounds_v2_{count}_{int(bool(wide))}"
        dynamic = []
        code.writeline("@triton.jit")
        code.writeline(f"def {name}(")
        with code.indent():
            args = ["flag_ptr,"]
            for i in range(count):
                args += [f"idx{i}_ptr,", f"n{i},", f"s{i},"]
                dynamic += [f"n{i}", f"s{i}"]
            args += [
                "BLOCK: tl.constexpr,",
                "WIDE: tl.constexpr,",
                "NEG: tl.constexpr,",
            ]
            code.writelines(args)
        code.writeline("):")
        with code.indent():
            code.writeline("pid = tl.program_id(0)")
            code.writeline("off = pid * BLOCK + tl.arange(0, BLOCK)")
            code.writeline("bad = tl.arange(0, BLOCK) * 0")
            for i in range(count):
                code.writeline(f"m{i} = off < n{i}")
                code.writeline(f"safe{i} = tl.where(m{i}, off, 0)")
                code.writeline(f"raw{i} = tl.load(idx{i}_ptr + safe{i})")
                code.writeline("if WIDE:")
                with code.indent():
                    code.writeline(f"vv{i} = raw{i}.to(tl.int64)")
                    code.writeline(f"ss{i} = s{i} + tl.full((), 0, tl.int64)")
                code.writeline("else:")
                with code.indent():
                    code.writeline(f"vv{i} = raw{i}")
                    code.writeline(f"ss{i} = s{i}")
                code.writeline("if NEG:")
                with code.indent():
                    code.writeline(f"lo{i} = -ss{i}")
                code.writeline("else:")
                with code.indent():
                    code.writeline(f"lo{i} = ss{i} * 0")
                code.writeline(
                    f"bad = bad | (m{i} & ((vv{i} < lo{i}) | (vv{i} >= ss{i}))).to(tl.int32)"
                )
            code.writeline("tl.store(flag_ptr + pid, tl.sum(bad, axis=0))")
        file_path = (
            code_cache_dir() / f"kx_index_put_bounds_v2_{count}_{int(bool(wide))}.py"
        )
        write_atomic(file_path, code.getvalue())
        spec = importlib.util.spec_from_file_location(
            f"_kx_ipi_bounds_v2_{count}_{int(bool(wide))}", str(file_path)
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        fn = getattr(module, name)
        self.overloads[key] = fn
        return fn


_bounds_kernels = _BoundsKernels()
_BOUNDS_BLOCK = 8192


def _bounds_launch(base, axes, indices, negative):
    """Launch bounds validation without waiting; return counts or None."""
    if not indices:
        return None
    device = None
    filtered_indices = []
    filtered_sizes = []
    all_ok = True
    wide = False
    max_n = 0
    for axis, index in zip(axes, indices):
        if not isinstance(index, torch.Tensor):
            all_ok = False
            break
        if index.dtype not in (torch.int32, torch.int64):
            all_ok = False
            break
        if index.ndim == 0:
            all_ok = False
            break
        if not index.is_contiguous():
            all_ok = False
            break
        if device is None:
            device = index.device
        elif index.device != device:
            all_ok = False
            break
        if device.type == "cpu":
            all_ok = False
            break
        if index.dtype == torch.int64:
            wide = True
        size = int(base.shape[axis])
        if size > 0x7FFFFFFF:
            wide = True
        n = index.numel()
        if n > 0x7FFFFFFF:
            all_ok = False
            break
        if n == 0:
            continue
        filtered_indices.append(index)
        filtered_sizes.append(size)
        if n > max_n:
            max_n = n
    if not all_ok or len(filtered_indices) > 4:
        _check_kunlun_indices(base, axes, indices, negative)
        return None
    if not filtered_indices:
        return None
    count = len(filtered_indices)
    if max_n <= 64:
        block = 64
    elif max_n <= 256:
        block = 256
    elif max_n <= 2048:
        block = 2048
    else:
        block = _BOUNDS_BLOCK
    grid = triton.cdiv(max_n, block)
    counts = torch.empty((grid,), dtype=torch.int32, device=device)
    kernel = _bounds_kernels.get(count, wide)
    args = [counts]
    for index, size in zip(filtered_indices, filtered_sizes):
        args += [index, int(index.numel()), int(size)]
    with torch_device_fn.device(device):
        kernel[(grid,)](*args, BLOCK=block, WIDE=wide, NEG=bool(negative))
    return counts


def _bounds_result(counts):
    if counts is None:
        return
    if counts.numel() == 1:
        bad = int(counts.item())
    else:
        bad = any(counts.tolist())
    if bad:
        raise RuntimeError("index out of bounds")


@libentry()
@triton.jit
def _index_put_extra_rows_kernel(
    inp,
    indices,
    values,
    n_indices: tl.constexpr,
    n_rows: tl.constexpr,
    row_width: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    column = pid * BLOCK + tl.arange(0, BLOCK)
    for update in range(n_indices):
        target_row = tl.load(indices + update).to(tl.int64)
        target_row = tl.where(target_row < 0, target_row + n_rows, target_row)
        if (target_row >= 0) & (target_row < n_rows):
            dst = inp + target_row * row_width
            src = values + update * row_width
            if row_width < 64:
                value = tl.load(src + column, mask=column < row_width)
                tl.store(dst + column, value, mask=column < row_width)
            else:
                tl.store(dst + column, tl.load(src + column))
            # A partial wide tile can overwrite the next row on P800.
            # Cover the remainder in the last program with an in-bounds tile.
            if row_width >= 64 and row_width % BLOCK != 0:
                if pid == row_width // BLOCK - 1:
                    tail = row_width - BLOCK + tl.arange(0, BLOCK)
                    tl.store(dst + tail, tl.load(src + tail))


@libentry()
@triton.jit
def _index_put_ordered_rows_kernel(
    inp,
    indices,
    values,
    n_indices: tl.constexpr,
    n_rows: tl.constexpr,
    row_width: tl.constexpr,
    BLOCK: tl.constexpr,
):
    column = tl.arange(0, BLOCK).to(tl.int64)
    for update in range(n_indices):
        target_row = tl.load(indices + update).to(tl.int64)
        target_row = tl.where(target_row < 0, target_row + n_rows, target_row)
        offsets = target_row * row_width + column
        value_offsets = update * row_width + column
        value = tl.load(values + value_offsets, mask=column < row_width)
        tl.store(inp + offsets, value, mask=column < row_width)


_ORDERED_ROW_MAX_UPDATES = 64
_ORDERED_ROW_MAX_WIDTH = 1024


def _can_use_last_write_rows(inp, indices, values, accumulate):
    if accumulate or len(indices) != 1:
        return False
    index = indices[0]
    if (
        index is None
        or index.dtype not in (torch.int32, torch.int64)
        or index.ndim != 1
        or index.device != inp.device
        or values.device != inp.device
        or values.dtype != inp.dtype
    ):
        return False
    if (
        not inp.is_contiguous()
        or not index.is_contiguous()
        or not values.is_contiguous()
    ):
        return False
    # A rank-one tensor is also an ordered row sequence (row width one).
    if inp.ndim < 1 or values.ndim != inp.ndim:
        return False
    if values.shape[0] != index.numel() or tuple(values.shape[1:]) != tuple(
        inp.shape[1:]
    ):
        return False
    return (
        inp.shape[0] > 0
        and 0 < index.numel() <= _ORDERED_ROW_MAX_UPDATES
        and 0 < inp.numel() // inp.shape[0] <= _ORDERED_ROW_MAX_WIDTH
    )


def _ordered_nonleading_axis(inp, indices, values, accumulate):
    # A narrow non-leading axis overwrite can reuse the established ordered
    # row writer if both the index and the full staged input fit its bounds.
    # The staging volume is bounded by the same row count/width limits.
    if (
        accumulate
        or inp.ndim < 2
        or inp.numel() == 0
        or not inp.is_contiguous()
        or inp.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not isinstance(values, torch.Tensor)
        or values.dtype != inp.dtype
        or len(indices) > inp.ndim
    ):
        return None
    axis = -1
    index = None
    found = 0
    for i, item in enumerate(indices):
        if item is not None:
            found += 1
            if found > 1:
                return None
            axis = i
            index = item
    if found != 1:
        return None
    if (
        axis == 0
        or not isinstance(index, torch.Tensor)
        or index.dtype not in (torch.int32, torch.int64)
        or index.ndim != 1
        or not 0 < index.numel() <= _ORDERED_ROW_MAX_UPDATES
        or not 0 < inp.size(axis) <= _ORDERED_ROW_MAX_UPDATES
        or not 0 < inp.numel() // inp.size(axis) <= _ORDERED_ROW_MAX_WIDTH
    ):
        return None
    return axis


def _ordered_nonleading_rows(inp, indices, values, axis):
    from flag_gems import copy_

    # The entry checked the original operands before creating staging storage.
    _, axes, tensors, prepared = _prepare(inp, indices, values)
    assert axes == (axis,)
    rows = [tensors[0].contiguous()]
    moved = inp.movedim(axis, 0)
    work = torch.empty_like(moved, memory_format=torch.contiguous_format)
    copy_(work, moved)
    row_values = prepared.movedim(axis, 0)
    if not row_values.is_contiguous():
        dense = torch.empty_like(row_values, memory_format=torch.contiguous_format)
        copy_(dense, row_values)
        row_values = dense
    assert _can_use_last_write_rows(work, rows, row_values, False)
    _ordered_row_put(work, rows, row_values)
    return copy_(inp, work.movedim(0, axis))


# ---------------------------------------------------------------------------
# Boolean-mask fast path: contiguous read-blend-write, no nonzero(), no atomics
# ---------------------------------------------------------------------------


@libentry()
@triton.jit
def _mask_count_kernel(
    mask_ptr, counts_ptr, N, BLOCK: tl.constexpr, PARTIAL: tl.constexpr
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    if PARTIAL:
        m = tl.load(mask_ptr + off, off < N, 0) != 0
    else:
        m = tl.load(mask_ptr + off) != 0
    tl.store(counts_ptr + pid, tl.sum(tl.where(m, 1, 0)))


@libentry()
@triton.jit
def _mask_scan_kernel(counts_ptr, base_ptr, TILE: tl.constexpr):
    i = tl.arange(0, TILE)
    c = tl.load(counts_ptr + i)
    tl.store(base_ptr + i, tl.cumsum(c, axis=0) - c)


@libentry()
@triton.jit
def _mask_blend_kernel(
    inp_ptr,
    mask_ptr,
    values_ptr,
    base_ptr,
    N,
    IS_ACCUMULATE: tl.constexpr,
    SCALAR_VALUES: tl.constexpr,
    HOST_SCALAR: tl.constexpr,
    BLOCK: tl.constexpr,
    PARTIAL: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    if PARTIAL:
        active = off < N
        m = tl.load(mask_ptr + off, active, 0) != 0
        cur = tl.load(inp_ptr + off, active, 0)
    else:
        m = tl.load(mask_ptr + off) != 0
        cur = tl.load(inp_ptr + off)
    if HOST_SCALAR:
        v = tl.cast(values_ptr, cur.dtype)
    elif SCALAR_VALUES:
        v = tl.load(values_ptr)
    else:
        one = tl.where(m, 1, 0)
        rank = tl.cumsum(one, axis=0) - one + tl.load(base_ptr + pid)
        v = tl.load(values_ptr + tl.where(m, rank, 0))
    if IS_ACCUMULATE:
        out = tl.where(m, cur + v, cur)
    else:
        out = tl.where(m, v, cur)
    if PARTIAL:
        tl.store(inp_ptr + off, out, active)
    else:
        tl.store(inp_ptr + off, out)


def _bool_blend_block(numel):
    """A small mask fits in one tile, including a partial final vector."""
    if 0 < numel <= 4096 and numel % 64:
        return max(64, triton.next_power_of_2(numel))
    if numel == 0 or numel >= 2**31:
        return 0
    block = 8192
    while block >= 64:
        if numel % block == 0:
            return block
        block //= 2
    return 0


def _can_use_bool_blend(inp, indices, values, accumulate):
    if len(indices) != 1:
        return False
    mask = indices[0]
    if mask is None or mask.dtype != torch.bool:
        return False
    if tuple(mask.shape) != tuple(inp.shape):
        return False
    if not inp.is_contiguous() or not mask.is_contiguous():
        return False
    if (mask.device != inp.device or values.device != inp.device) and not (
        values.is_cpu
        and values.ndim == 0
        and values.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and (mask.is_cpu or mask.device == inp.device)
    ):
        return False
    if values.dtype != inp.dtype or not values.is_contiguous():
        return False
    if values.ndim > 1:
        return False
    # Only extend the overwrite path for small floating-point partial masks.
    if inp.numel() % 64 and (
        accumulate
        or values.ndim > 1
        or inp.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return False
    return _bool_blend_block(inp.numel()) != 0


def _bool_blend(inp, mask, values, accumulate):
    numel = inp.numel()
    block = _bool_blend_block(numel)
    nb = triton.cdiv(numel, block)
    partial = numel % block != 0
    tile = max(64, triton.next_power_of_2(nb + 1))
    scalar_values = values.numel() == 1
    host_scalar = values.is_cpu and values.ndim == 0
    if host_scalar:
        values = values.item()
        mask = mask.to(inp.device)

    with torch_device_fn.device(inp.device):
        if scalar_values:
            base = inp  # unused by the kernel, keep a valid pointer
        else:
            counts = torch.zeros((tile,), dtype=torch.int32, device=inp.device)
            base = torch.empty((tile,), dtype=torch.int32, device=inp.device)
            _mask_count_kernel[(nb,)](mask, counts, numel, BLOCK=block, PARTIAL=partial)
            _mask_scan_kernel[(1,)](counts, base, TILE=tile)
            selected = int(base[nb].item())
            if values.numel() != selected:
                return None
            if selected == 0:
                return inp
        _mask_blend_kernel[(nb,)](
            inp,
            mask,
            values.view(-1) if not scalar_values else values,
            base,
            numel,
            IS_ACCUMULATE=bool(accumulate),
            SCALAR_VALUES=scalar_values,
            HOST_SCALAR=host_scalar,
            BLOCK=block,
            PARTIAL=partial,
        )
    return inp


# ---------------------------------------------------------------------------
# Generated kernels: flat 1-D scatter (N == 1) and per-row contiguous (N > 1)
# ---------------------------------------------------------------------------


def _contiguous_strides(shape):
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)


def _gen_imports(code: IndentedBuffer) -> IndentedBuffer:
    code.writeline("import triton")
    code.writeline("import triton.language as tl")
    code.newline()
    code.writeline("from flag_gems.utils import libentry")
    code.newline()
    code.newline()
    return code


def _emit_decode(code, dst_prefix, src, shapes, single_is_identity):
    """Row-major decode of `src` into per-dimension coordinates."""
    q = len(shapes)
    if q == 1 and single_is_identity:
        code.writeline(f"{dst_prefix}0 = {src}")
        return
    code.writeline(f"_cur = {src}")
    for j in range(q - 1, -1, -1):
        code.writeline(f"{dst_prefix}{j} = _cur % {shapes[j]}")
        if j > 0:
            code.writeline(f"_cur = _cur // {shapes[j]}")


def _gen_flat_kernel(inp_rank, indices_len, index_rank, name, code):
    code.writeline("@triton.jit")
    code.writeline(f"def {name}(")
    with code.indent():
        args = ["input_ptr,"]
        args += [f"indices{i}_ptr," for i in range(indices_len)]
        args += ["values_ptr,"]
        args += [f"input_shape{i}: tl.constexpr," for i in range(inp_rank)]
        args += [f"index_shape{j}: tl.constexpr," for j in range(index_rank)]
        args += [f"input_stride{i}: tl.constexpr," for i in range(inp_rank)]
        for i in range(indices_len):
            args += [f"indices{i}_stride{j}: tl.constexpr," for j in range(index_rank)]
        args += [f"values_stride{j}: tl.constexpr," for j in range(index_rank)]
        args += [
            "BLOCK: tl.constexpr,",
            "WIDE: tl.constexpr,",
        ]
        code.writelines(args)
    code.writeline("):")
    with code.indent():
        code.writeline("if WIDE:")
        with code.indent():
            code.writeline(
                "off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)"
            )
        code.writeline("else:")
        with code.indent():
            code.writeline("off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)")
        _emit_decode(
            code, "idx", "off", [f"index_shape{j}" for j in range(index_rank)], False
        )
        for i in range(indices_len):
            terms = " + ".join(
                f"idx{j} * indices{i}_stride{j}" for j in range(index_rank)
            )
            code.writeline(f"raw{i} = tl.load(indices{i}_ptr + {terms})")
            code.writeline("if WIDE:")
            with code.indent():
                code.writeline(f"ci{i} = raw{i}.to(tl.int64)")
            code.writeline("else:")
            with code.indent():
                code.writeline(f"ci{i} = raw{i}.to(tl.int32)")
            code.writeline(
                f"ci{i} = tl.where(ci{i} < 0, ci{i} + input_shape{i}, ci{i})"
            )
        vterms = " + ".join(f"idx{j} * values_stride{j}" for j in range(index_rank))
        code.writeline(f"vraw = tl.load(values_ptr + {vterms})")
        dterms = " + ".join(f"ci{i} * input_stride{i}" for i in range(indices_len))
        code.writeline(f"dst = {dterms}")
        code.writeline("tl.store(input_ptr + dst, vraw)")
    code.newline()
    code.newline()
    return code


def _gen_row_linear_kernel(inp_rank, index_rank, name, code):
    code.writeline("@triton.jit")
    code.writeline(f"def {name}(")
    with code.indent():
        args = ["input_ptr,", "indices0_ptr,", "values_ptr,"]
        args += [f"input_shape{i}: tl.constexpr," for i in range(inp_rank)]
        args += [f"input_stride{i}: tl.constexpr," for i in range(inp_rank)]
        args += [f"index_shape{j}: tl.constexpr," for j in range(index_rank)]
        args += [f"indices0_stride{j}: tl.constexpr," for j in range(index_rank)]
        args += [f"values_stride{j}: tl.constexpr," for j in range(index_rank)]
        args += [
            "TILE: tl.constexpr,",
            "NT: tl.constexpr,",
            "WIDE: tl.constexpr,",
        ]
        code.writelines(args)
    code.writeline("):")
    with code.indent():
        code.writeline("row = tl.program_id(0)")
        code.writeline("if WIDE:")
        with code.indent():
            code.writeline("row = row.to(tl.int64)")
        _emit_decode(
            code, "idx", "row", [f"index_shape{j}" for j in range(index_rank)], True
        )
        terms = " + ".join(f"idx{j} * indices0_stride{j}" for j in range(index_rank))
        code.writeline(f"ci = tl.load(indices0_ptr + {terms})")
        code.writeline("if WIDE:")
        with code.indent():
            code.writeline("ci = ci.to(tl.int64)")
        code.writeline("else:")
        with code.indent():
            code.writeline("ci = ci.to(tl.int32)")
        code.writeline("ci = tl.where(ci < 0, ci + input_shape0, ci)")
        code.writeline("base = ci * input_stride0")
        vterms = " + ".join(f"idx{j} * values_stride{j}" for j in range(index_rank))
        code.writeline(f"vbase = {vterms}")
        code.writeline("values_base_ptr = values_ptr + vbase")
        code.writeline("lane = tl.arange(0, TILE)")
        code.writeline("if WIDE:")
        with code.indent():
            code.writeline("lane = lane.to(tl.int64)")
        code.writeline("else:")
        with code.indent():
            code.writeline("base = tl.multiple_of(ci * input_stride0, input_stride0)")
            code.writeline("lane = tl.max_contiguous(tl.multiple_of(lane, TILE), TILE)")
        code.writeline("for t in range(NT):")
        with code.indent():
            code.writeline("off = t * TILE + lane")
            code.writeline("if not WIDE:")
            with code.indent():
                code.writeline(
                    "off = tl.max_contiguous(tl.multiple_of(off, TILE), TILE)"
                )
            code.writeline("v = tl.load(values_base_ptr + off)")
            code.writeline("tl.store(input_ptr + base + off, v)")
    code.newline()
    code.newline()
    return code


def _gen_row_bcast_kernel(inp_rank, index_rank, name, code):
    code.writeline("@triton.jit")
    code.writeline(f"def {name}(")
    with code.indent():
        args = ["input_ptr,", "indices0_ptr,", "tile_ptr,"]
        args += [f"input_shape{i}: tl.constexpr," for i in range(inp_rank)]
        args += [f"input_stride{i}: tl.constexpr," for i in range(inp_rank)]
        args += [f"index_shape{j}: tl.constexpr," for j in range(index_rank)]
        args += [f"indices0_stride{j}: tl.constexpr," for j in range(index_rank)]
        args += [
            "TILE: tl.constexpr,",
            "NT: tl.constexpr,",
            "WIDE: tl.constexpr,",
        ]
        code.writelines(args)
    code.writeline("):")
    with code.indent():
        code.writeline("row = tl.program_id(0)")
        code.writeline("if WIDE:")
        with code.indent():
            code.writeline("row = row.to(tl.int64)")
        _emit_decode(
            code, "idx", "row", [f"index_shape{j}" for j in range(index_rank)], True
        )
        terms = " + ".join(f"idx{j} * indices0_stride{j}" for j in range(index_rank))
        code.writeline(f"ci = tl.load(indices0_ptr + {terms})")
        code.writeline("if WIDE:")
        with code.indent():
            code.writeline("ci = ci.to(tl.int64)")
        code.writeline("else:")
        with code.indent():
            code.writeline("ci = ci.to(tl.int32)")
        code.writeline("ci = tl.where(ci < 0, ci + input_shape0, ci)")
        code.writeline("lane = tl.arange(0, TILE)")
        code.writeline("if WIDE:")
        with code.indent():
            code.writeline("base = ci * input_stride0")
            code.writeline("lane = lane.to(tl.int64)")
        code.writeline("else:")
        with code.indent():
            code.writeline("base = tl.multiple_of(ci * input_stride0, input_stride0)")
        code.writeline("lane = tl.max_contiguous(tl.multiple_of(lane, TILE), TILE)")
        code.writeline("v = tl.load(tile_ptr + lane)")
        code.writeline("for t in range(NT):")
        with code.indent():
            code.writeline("off = t * TILE + lane")
            code.writeline("off = tl.max_contiguous(tl.multiple_of(off, TILE), TILE)")
            code.writeline("tl.store(input_ptr + base + off, v)")
    code.newline()
    code.newline()
    return code


def _gen_acc_prep_kernel(inp_rank, indices_len, index_rank, name, code):
    code.writeline("@triton.jit")
    code.writeline(f"def {name}(")
    with code.indent():
        args = ["off_ptr,", "voff_ptr,", "flag_ptr,"]
        args += [f"indices{i}_ptr," for i in range(indices_len)]
        args += [f"input_shape{i}: tl.constexpr," for i in range(inp_rank)]
        args += [f"input_stride{i}: tl.constexpr," for i in range(inp_rank)]
        args += [f"index_shape{j}: tl.constexpr," for j in range(index_rank)]
        for i in range(indices_len):
            args += [f"indices{i}_stride{j}: tl.constexpr," for j in range(index_rank)]
        args += [f"values_stride{j}: tl.constexpr," for j in range(index_rank)]
        args += ["BLOCK: tl.constexpr,", "WIDE: tl.constexpr,"]
        code.writelines(args)
    code.writeline("):")
    with code.indent():
        code.writeline("pid = tl.program_id(0)")
        code.writeline("if WIDE:")
        with code.indent():
            code.writeline(
                "off = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)"
            )
        code.writeline("else:")
        with code.indent():
            code.writeline("off = pid * BLOCK + tl.arange(0, BLOCK)")
        _emit_decode(
            code, "idx", "off", [f"index_shape{j}" for j in range(index_rank)], False
        )
        code.writeline("bad = tl.arange(0, BLOCK) * 0")
        for i in range(indices_len):
            terms = " + ".join(
                f"idx{j} * indices{i}_stride{j}" for j in range(index_rank)
            )
            code.writeline(f"raw{i} = tl.load(indices{i}_ptr + {terms})")
            code.writeline("if WIDE:")
            with code.indent():
                code.writeline(f"ci{i} = raw{i}.to(tl.int64)")
                code.writeline(f"shape{i} = ci{i} * 0 + input_shape{i}")
                code.writeline(
                    f"bad = bad | ((ci{i} < -shape{i}) | (ci{i} >= shape{i})).to(tl.int32)"
                )
                code.writeline(f"ci{i} = tl.where(ci{i} < 0, ci{i} + shape{i}, ci{i})")
            code.writeline("else:")
            with code.indent():
                code.writeline(f"shape{i} = raw{i} * 0 + input_shape{i}")
                code.writeline(
                    f"bad = bad | ((raw{i} < -shape{i}) | (raw{i} >= shape{i})).to(tl.int32)"
                )
                code.writeline(
                    f"ci{i} = tl.where(raw{i} < 0, raw{i} + shape{i}, raw{i}).to(tl.int32)"
                )
        dterms = " + ".join(f"ci{i} * input_stride{i}" for i in range(indices_len))
        code.writeline(f"dst = {dterms}")
        vterms = " + ".join(f"idx{j} * values_stride{j}" for j in range(index_rank))
        code.writeline(f"voff = {vterms}")
        code.writeline("tl.store(off_ptr + off, dst)")
        code.writeline("tl.store(voff_ptr + off, voff)")
        code.writeline("if WIDE:")
        with code.indent():
            code.writeline("tl.store(flag_ptr + pid, tl.sum(bad, axis=0).to(tl.int64))")
        code.writeline("else:")
        with code.indent():
            code.writeline("tl.store(flag_ptr + pid, tl.sum(bad, axis=0))")
    code.newline()
    code.newline()
    return code


def _gen_row_kernel(inp_rank, indices_len, index_rank, name, code):
    n_slice = inp_rank - indices_len
    code.writeline("@libentry()")
    code.writeline("@triton.jit")
    code.writeline(f"def {name}(")
    with code.indent():
        args = ["input_ptr,"]
        args += [f"indices{i}_ptr," for i in range(indices_len)]
        args += ["values_ptr,"]
        args += [f"input_shape{i}: tl.constexpr," for i in range(inp_rank)]
        args += [f"index_shape{j}: tl.constexpr," for j in range(index_rank)]
        args += [f"input_stride{i}: tl.constexpr," for i in range(inp_rank)]
        for i in range(indices_len):
            args += [f"indices{i}_stride{j}: tl.constexpr," for j in range(index_rank)]
        args += [
            f"values_stride{j}: tl.constexpr," for j in range(index_rank + n_slice)
        ]
        args += [
            "N: tl.constexpr,",
            "IS_ACCUMULATE: tl.constexpr,",
            "VCOL_LINEAR: tl.constexpr,",
            "BLOCK: tl.constexpr,",
        ]
        code.writelines(args)
    code.writeline("):")
    with code.indent():
        code.writeline("row = tl.program_id(0).to(tl.int64)")
        code.writeline("blk = tl.program_id(1).to(tl.int64)")
        _emit_decode(
            code, "idx", "row", [f"index_shape{j}" for j in range(index_rank)], True
        )
        for i in range(indices_len):
            terms = " + ".join(
                f"idx{j} * indices{i}_stride{j}" for j in range(index_rank)
            )
            code.writeline(f"ci{i} = tl.load(indices{i}_ptr + {terms}).to(tl.int64)")
            code.writeline(
                f"ci{i} = tl.where(ci{i} < 0, ci{i} + input_shape{i}, ci{i})"
            )
        bounds = " & ".join(
            f"(ci{i} >= 0) & (ci{i} < input_shape{i})" for i in range(indices_len)
        )
        code.writeline(f"ok = {bounds}")
        dterms = " + ".join(f"ci{i} * input_stride{i}" for i in range(indices_len))
        code.writeline(f"base = {dterms}")
        code.writeline("cols = blk * BLOCK + tl.arange(0, BLOCK).to(tl.int64)")
        vbase = " + ".join(f"idx{j} * values_stride{j}" for j in range(index_rank))
        code.writeline(f"vbase = {vbase}")
        code.writeline("if VCOL_LINEAR:")
        with code.indent():
            code.writeline("vcol = cols")
        code.writeline("else:")
        with code.indent():
            _emit_decode(
                code,
                "c",
                "cols",
                [f"input_shape{i}" for i in range(indices_len, inp_rank)],
                False,
            )
            vterms = " + ".join(
                f"c{j} * values_stride{index_rank + j}" for j in range(n_slice)
            )
            code.writeline(f"vcol = {vterms}")
        code.writeline("v = tl.load(values_ptr + vbase + vcol)")
        code.writeline("if ok:")
        with code.indent():
            code.writeline("if IS_ACCUMULATE:")
            with code.indent():
                code.writeline("tl.atomic_add(input_ptr + base + cols, v)")
            code.writeline("else:")
            with code.indent():
                code.writeline("tl.store(input_ptr + base + cols, v)")
    code.newline()
    code.newline()
    return code


class _GeneratedKernels:
    def __init__(self):
        self.overloads: Mapping[str, Callable] = {}

    def get(self, kind, inp_rank, indices_len, index_rank):
        key = f"{kind}_r{inp_rank}_l{indices_len}_q{index_rank}"
        fn = self.overloads.get(key)
        if fn is not None:
            return fn
        code = IndentedBuffer()
        _gen_imports(code)
        name = f"_kx_index_put_{key}"
        if kind == "flat":
            _gen_flat_kernel(inp_rank, indices_len, index_rank, name, code)
        elif kind == "row":
            _gen_row_kernel(inp_rank, indices_len, index_rank, name, code)
        elif kind == "row_lin":
            _gen_row_linear_kernel(inp_rank, index_rank, name, code)
        elif kind == "row_bcast":
            _gen_row_bcast_kernel(inp_rank, index_rank, name, code)
        elif kind == "acc_prep":
            _gen_acc_prep_kernel(inp_rank, indices_len, index_rank, name, code)
        else:
            raise ValueError(kind)
        file_path = code_cache_dir() / f"kx_index_put_impl_v4_{key}.py"
        write_atomic(file_path, code.getvalue())
        spec = importlib.util.spec_from_file_location(
            f"_kx_ipi_mod_{key}", str(file_path)
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        fn = getattr(module, name)
        self.overloads[key] = fn
        return fn


_generated = _GeneratedKernels()


_ACC_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _eligible_kind(inp, indices, values, accumulate):
    """Pure metadata gate.  Must not touch tensor data or dispatch any op."""
    if not indices or any(index is None for index in indices):
        return None, None
    if len(indices) > inp.ndim:
        return None, None
    for index in indices:
        if index.dtype not in (torch.int32, torch.int64):
            return None, None
        if index.device != inp.device:
            return None, None
    if values.device != inp.device or values.dtype != inp.dtype:
        return None, None
    index_shape = _fast_broadcast_shape(indices)
    if index_shape is None:
        try:
            index_shape = tuple(get_max_rank_shape(indices))
        except RuntimeError:
            # Preserve the common path's IndexError for non-broadcastable indices.
            return None, None
    if not index_shape or _prod(index_shape) == 0:
        return None, None
    if len(indices) == inp.ndim:
        if accumulate:
            if inp.dtype in _ACC_FLOAT_DTYPES:
                return "acc_flat", index_shape
            return None, None
        return "flat", index_shape
    if accumulate:
        return None, None
    if not inp.is_contiguous():
        return None, None
    if _row_block(_prod(inp.shape[len(indices) :])) == 0:
        return None, None
    return "row", index_shape


def _try_flat_fast(
    inp, tensor_indices, values, index_shape, index_strides, value_strides
):
    m = _prod(index_shape)
    block = min(8192, max(4, triton.next_power_of_2(m)))
    wide = _max_linear_offset(inp.shape, inp.stride()) >= 0x80000000
    if any(int(dim) > 0x7FFFFFFF for dim in inp.shape):
        wide = True
    if _max_linear_offset(index_shape, value_strides) >= 0x80000000:
        wide = True
    for index, strides in zip(tensor_indices, index_strides):
        if _max_linear_offset(index_shape, strides) >= 0x80000000:
            wide = True
            break
    kernel = _generated.get("flat", inp.ndim, len(tensor_indices), len(index_shape))
    args = [inp, *tensor_indices, values]
    args += list(inp.shape)
    args += list(index_shape)
    args += list(inp.stride())
    for strides in index_strides:
        args += list(strides)
    args += list(value_strides)
    with torch_device_fn.device(inp.device):
        kernel[(triton.cdiv(m, block),)](*args, BLOCK=block, WIDE=wide)
    return inp


@triton.jit
def _tile_fill_kernel(tile_ptr, values_ptr, W: tl.constexpr):
    r = tl.program_id(0)
    c = tl.arange(0, W)
    v = tl.load(values_ptr + c)
    tl.store(tile_ptr + r * W + c, v)


def _try_row_fast(inp, index, values, index_shape, index_strides, value_strides):
    if len(index_shape) == 0:
        return None
    m = _prod(index_shape)
    if m <= 0 or m > 2048:
        return None
    slice_shape = tuple(inp.shape[1:])
    slice_numel = _prod(slice_shape)
    block = _row_block(slice_numel)
    if block == 0:
        return None
    index_rank = len(index_shape)
    wide = _max_linear_offset(inp.shape, inp.stride()) >= 0x80000000
    if any(int(dim) > 0x7FFFFFFF for dim in inp.shape):
        wide = True
    if _max_linear_offset(index_shape, index_strides) >= 0x80000000:
        wide = True
    if _max_linear_offset(index_shape + slice_shape, value_strides) >= 0x80000000:
        wide = True
    value_index_strides = tuple(value_strides[:index_rank])
    value_slice_strides = tuple(value_strides[index_rank:])
    with torch_device_fn.device(inp.device):
        if value_slice_strides == _contiguous_strides(slice_shape):
            kernel = _generated.get("row_lin", inp.ndim, 1, index_rank)
            args = [inp, index, values]
            args += list(inp.shape)
            args += list(inp.stride())
            args += list(index_shape)
            args += list(index_strides)
            args += list(value_index_strides)
            kernel[(m,)](
                *args,
                TILE=block,
                NT=slice_numel // block,
                WIDE=wide,
            )
            return inp
        # Broadcast values over every slice axis except a contiguous last
        # dimension: materialize the slice tile once, then stream it.
        if (
            len(slice_shape) >= 1
            and all(st == 0 for st in value_index_strides)
            and value_slice_strides[-1] == 1
            and all(st == 0 for st in value_slice_strides[:-1])
            and values.ndim >= 1
            and values.shape[-1] == slice_shape[-1]
            and values.stride(-1) == 1
        ):
            w = slice_shape[-1]
            if w <= 0 or w > 8192 or (w & (w - 1)) != 0 or block % w != 0:
                return None
            tile = torch.empty((block,), dtype=inp.dtype, device=inp.device)
            _tile_fill_kernel[(block // w,)](tile, values, W=w)
            nt = slice_numel // block
            kernel = _generated.get("row_bcast", inp.ndim, 1, index_rank)
            args = [inp, index, tile]
            args += list(inp.shape)
            args += list(inp.stride())
            args += list(index_shape)
            args += list(index_strides)
            kernel[(m,)](
                *args,
                TILE=block,
                NT=nt,
                WIDE=wide,
            )
            return inp
    return None


@triton.jit
def _acc_flat_unique_kernel(
    dst_ptr,
    values_ptr,
    off_entry_ptr,
    voff_entry_ptr,
    keep_ptr,
    dummy_ptr,
    n,
    BLOCK: tl.constexpr,
    FP16: tl.constexpr,
    BF16: tl.constexpr,
    HAS_KEEP: tl.constexpr,
):
    pid = tl.program_id(0)
    lane = pid * BLOCK + tl.arange(0, BLOCK)
    if HAS_KEEP:
        kl = tl.minimum(lane, n - 1)
        active = (lane < n) & (tl.load(keep_ptr + kl) != 0)
    else:
        active = lane < n
    o = tl.load(off_entry_ptr + lane)
    vo = tl.load(voff_entry_ptr + lane)
    if BF16:
        vb = values_ptr.to(tl.pointer_type(tl.uint16))
        db = dst_ptr.to(tl.pointer_type(tl.uint16))
        dm = dummy_ptr.to(tl.pointer_type(tl.uint16))
        ptr = tl.where(active, db + o, dm + lane)
        x = (tl.load(vb + vo).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        cur = (tl.load(ptr).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        new = cur + x
        bits = new.to(tl.uint32, bitcast=True)
        rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
        b16 = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0x7FC0, rounded).to(tl.uint16)
        tl.store(ptr, b16)
    else:
        ptr = tl.where(active, dst_ptr + o, dummy_ptr + lane)
        x = tl.load(values_ptr + vo).to(tl.float32)
        cur = tl.load(ptr).to(tl.float32)
        new = cur + x
        if FP16:
            tl.store(ptr, new.to(tl.float16))
        else:
            tl.store(ptr, new)


@triton.jit
def _acc_flat_dup_groups_kernel(
    dst_ptr,
    values_ptr,
    off_ptr,
    cnt_ptr,
    vo_ptr,
    dummy_ptr,
    G,
    BLOCK: tl.constexpr,
    WIDTH: tl.constexpr,
    FP16: tl.constexpr,
    BF16: tl.constexpr,
):
    pid = tl.program_id(0)
    lane = pid * BLOCK + tl.arange(0, BLOCK)
    active = lane < G
    safe = tl.where(active, lane, 0)
    off = tl.load(off_ptr + safe)
    cnt = tl.load(cnt_ptr + safe)
    acc = tl.zeros((BLOCK,), tl.float32)
    for j in tl.static_range(WIDTH):
        vo = tl.load(vo_ptr + (safe * WIDTH + j))
        if BF16:
            vb = values_ptr.to(tl.pointer_type(tl.uint16))
            v = (tl.load(vb + vo).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        else:
            v = tl.load(values_ptr + vo).to(tl.float32)
        acc += tl.where(j < cnt, v, 0.0)
    ptr = tl.where(active, dst_ptr + off, dummy_ptr + lane)
    if BF16:
        db = dst_ptr.to(tl.pointer_type(tl.uint16))
        dm = dummy_ptr.to(tl.pointer_type(tl.uint16))
        ptrb = tl.where(active, db + off, dm + lane)
        cur = (tl.load(ptrb).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        new = cur + acc
        bits = new.to(tl.uint32, bitcast=True)
        rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
        b16 = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0x7FC0, rounded).to(tl.uint16)
        tl.store(ptrb, b16)
    else:
        cur = tl.load(ptr).to(tl.float32)
        new = cur + acc
        if FP16:
            tl.store(ptr, new.to(tl.float16))
        else:
            tl.store(ptr, new)


def _classify_acc_offsets(offs, voffs, m):
    """Return (has_dup, keep, starts, goff, dupv) from normalized offsets."""
    if m <= 64:
        ol = offs.tolist()
        vl = voffs.tolist()
        groups = {}
        for pos, o in enumerate(ol):
            g = groups.get(o)
            if g is None:
                groups[o] = [pos]
            else:
                g.append(pos)
        if len(groups) == m:
            return False, None, None, None, None
        keep = np.ones(m, dtype=np.uint8)
        starts = [0]
        goff_l = []
        dupv_l = []
        for o, positions in groups.items():
            if len(positions) == 1:
                continue
            for pos in positions:
                keep[pos] = 0
            goff_l.append(o)
            dupv_l.extend(vl[pos] for pos in positions)
            starts.append(len(dupv_l))
        return (
            True,
            keep,
            np.asarray(starts, dtype=np.int64),
            np.asarray(goff_l, dtype=np.int64),
            np.asarray(dupv_l, dtype=np.int64),
        )
    if m <= 4096:
        uniq, inv, counts = np.unique(offs, return_inverse=True, return_counts=True)
        if int(counts.max()) <= 1:
            return False, None, None, None, None
        keep = (counts[inv] == 1).astype(np.uint8)
        dup_pos = np.flatnonzero(keep == 0)
        order = np.argsort(inv[dup_pos], kind="stable")
        ordered_pos = dup_pos[order]
        group_ids = inv[ordered_pos]
        new = np.ones(group_ids.size, dtype=bool)
        new[1:] = group_ids[1:] != group_ids[:-1]
        starts_idx = np.flatnonzero(new)
        goff = uniq[group_ids[starts_idx]]
        starts = np.concatenate(
            [starts_idx, np.array([group_ids.size], dtype=np.int64)]
        )
        dupv = voffs[ordered_pos]
        return True, keep, starts, goff, dupv
    # As for the smaller groups above, order the host-side offset metadata
    # stably so that equal offsets preserve the input accumulation order.
    order = np.argsort(offs, kind="stable")
    sk = offs[order]
    dup_adj = sk[1:] == sk[:-1]
    if not dup_adj.any():
        return False, None, None, None, None
    dup_mask = np.zeros(m, dtype=bool)
    dup_mask[1:] |= dup_adj
    dup_mask[:-1] |= dup_adj
    keep = np.ones(m, dtype=np.uint8)
    dup_pos = order[dup_mask]
    keep[dup_pos] = 0
    dup_key = sk[dup_mask]
    dup_voff = voffs[dup_pos]
    new = np.ones(dup_key.size, dtype=bool)
    new[1:] = dup_key[1:] != dup_key[:-1]
    starts_idx = np.flatnonzero(new)
    goff = dup_key[starts_idx]
    starts = np.concatenate([starts_idx, np.array([dup_key.size], dtype=np.int64)])
    return True, keep, starts, goff, dup_voff


def _try_acc_flat(inp, tensor_indices, values, index_shape):
    m = _prod(index_shape)
    if m <= 0 or m > (1 << 24):
        return None
    if len(tensor_indices) != inp.ndim:
        return None
    vstrides = _broadcast_strides(values.shape, values.stride(), index_shape)
    if vstrides is None:
        return None
    idx_strides = []
    for t in tensor_indices:
        st = _broadcast_strides(t.shape, t.stride(), index_shape)
        if st is None:
            return None
        idx_strides.append(st)
    wide = _max_linear_offset(inp.shape, inp.stride()) >= 0x80000000
    if _max_linear_offset(index_shape, vstrides) >= 0x80000000:
        wide = True
    for st in idx_strides:
        if _max_linear_offset(index_shape, st) >= 0x80000000:
            wide = True
    for i in range(len(tensor_indices)):
        if int(inp.shape[i]) > 0x7FFFFFFF:
            wide = True
    if m <= 512:
        block = max(4, triton.next_power_of_2(m))
    else:
        block = 512
    grid = triton.cdiv(m, block)
    mpad = grid * block
    flag_base = 2 * mpad
    buf_dtype = torch.int64 if wide else torch.int32
    buf = torch.empty((flag_base + grid,), dtype=buf_dtype, device=inp.device)
    off_buf = buf[:mpad]
    voff_buf = buf[mpad : 2 * mpad]
    flag_buf = buf[flag_base:]
    kernel = _generated.get("acc_prep", inp.ndim, len(tensor_indices), len(index_shape))
    args = [off_buf, voff_buf, flag_buf]
    args += list(tensor_indices)
    args += list(inp.shape)
    args += list(inp.stride())
    args += list(index_shape)
    for st in idx_strides:
        args += list(st)
    args += list(vstrides)
    with torch_device_fn.device(inp.device):
        kernel[(grid,)](*args, BLOCK=block, WIDE=wide)
    raw = buf.cpu().numpy()
    if grid == 1:
        if raw[flag_base] != 0:
            raise RuntimeError("index out of bounds")
    elif np.any(raw[flag_base : flag_base + grid]):
        raise RuntimeError("index out of bounds")
    offs = raw[:m]
    voffs = raw[mpad : mpad + m]
    has_dup, keep, starts, goff, dupv = _classify_acc_offsets(offs, voffs, m)
    np_meta = np.int64 if wide else np.int32
    dev = inp.device
    bf16 = inp.dtype == torch.bfloat16
    fp16 = inp.dtype == torch.float16
    if has_dup:
        counts = starts[1:] - starts[:-1]
        max_cnt = int(counts.max()) if counts.size else 1
        if max_cnt > 16:
            return None
        g_block = min(1024, max(4, triton.next_power_of_2(counts.size)))
        g_grid = triton.cdiv(counts.size, g_block)
        g_pad = g_grid * g_block
        keep_pad = np.zeros(mpad, dtype=np_meta)
        keep_pad[:m] = keep
        off_arr = np.zeros(g_pad, dtype=np_meta)
        cnt_arr = np.zeros(g_pad, dtype=np_meta)
        vo_arr = np.zeros((g_pad, max_cnt), dtype=np_meta)
        for gi in range(int(counts.size)):
            s0 = int(starts[gi])
            e0 = int(starts[gi + 1])
            cnt_arr[gi] = e0 - s0
            off_arr[gi] = goff[gi]
            vo_arr[gi, : e0 - s0] = dupv[s0:e0]
        combined = np.concatenate([keep_pad, off_arr, cnt_arr, vo_arr.reshape(-1)])
        extra = torch.from_numpy(np.ascontiguousarray(combined)).to(dev)
        keep_dev = extra[:mpad]
        off_dev = extra[mpad : mpad + g_pad]
        cnt_dev = extra[mpad + g_pad : mpad + 2 * g_pad]
        vo_dev = extra[mpad + 2 * g_pad :]
        dummy = torch.empty((max(mpad, g_pad, 4),), dtype=inp.dtype, device=dev)
        with torch_device_fn.device(inp.device):
            _acc_flat_unique_kernel[(grid,)](
                inp,
                values,
                off_buf,
                voff_buf,
                keep_dev,
                dummy,
                m,
                BLOCK=block,
                FP16=fp16,
                BF16=bf16,
                HAS_KEEP=True,
            )
    else:
        dummy = torch.empty((max(mpad, 4),), dtype=inp.dtype, device=dev)
        keep_dev = dummy
        with torch_device_fn.device(inp.device):
            _acc_flat_unique_kernel[(grid,)](
                inp,
                values,
                off_buf,
                voff_buf,
                keep_dev,
                dummy,
                m,
                BLOCK=block,
                FP16=fp16,
                BF16=bf16,
                HAS_KEEP=False,
            )
    if has_dup:
        n_groups = int(starts.size) - 1
        with torch_device_fn.device(inp.device):
            _acc_flat_dup_groups_kernel[(g_grid,)](
                inp,
                values,
                off_dev,
                cnt_dev,
                vo_dev,
                dummy,
                n_groups,
                BLOCK=g_block,
                WIDTH=max_cnt,
                FP16=fp16,
                BF16=bf16,
            )
    return inp


def _row_block(n):
    if n < 64:
        return 0
    block = 8192
    while block >= 64:
        if n % block == 0:
            return block
        block //= 2
    return 0


def _try_row(inp, tensor_indices, values, accumulate, index_shape):
    indices_len = len(tensor_indices)
    index_rank = len(index_shape)
    slice_shape = tuple(inp.shape[indices_len:])
    n = _prod(slice_shape)
    block = _row_block(n)
    m = _prod(index_shape)
    vcol_linear = tuple(values.stride()[index_rank:]) == _contiguous_strides(
        slice_shape
    )
    kernel = _generated.get("row", inp.ndim, indices_len, index_rank)
    args = [inp, *tensor_indices, values]
    args += list(inp.shape)
    args += list(index_shape)
    args += list(inp.stride())
    for index in tensor_indices:
        args += list(index.stride())
    args += list(values.stride())
    with torch_device_fn.device(inp.device):
        kernel[(m, n // block)](
            *args,
            N=n,
            IS_ACCUMULATE=bool(accumulate),
            VCOL_LINEAR=vcol_linear,
            BLOCK=block,
        )
    return inp


def _ordered_row_put(inp, indices, values):
    _check_kunlun_indices(inp, (0,), indices, True)
    row_width = inp.numel() // inp.shape[0]
    block = min(1024, triton.next_power_of_2(row_width))
    with torch_device_fn.device(inp.device):
        _index_put_ordered_rows_kernel[(1,)](
            inp,
            indices[0],
            values,
            indices[0].numel(),
            inp.shape[0],
            row_width=row_width,
            BLOCK=block,
        )
    return inp


def _can_use_prefix_mask_rows(inp, indices, values, accumulate):
    return (
        not accumulate
        and len(indices) == 1
        and isinstance(indices[0], torch.Tensor)
        and indices[0].dtype == torch.bool
        and indices[0].ndim == 1
        and inp.ndim >= 2
        and inp.is_contiguous()
        and isinstance(values, torch.Tensor)
        and values.ndim == inp.ndim
        and values.is_contiguous()
        and tuple(values.shape[1:]) == tuple(inp.shape[1:])
    )


def _can_use_extra_rows(inp, indices, values, accumulate):
    # P800 consumes the first slice only for an exact row replacement.
    if accumulate or len(indices) != 1 or inp.ndim < 2 or not inp.numel():
        return False
    index = indices[0]
    return (
        isinstance(index, torch.Tensor)
        and index.ndim == 1
        and index.dtype in (torch.int32, torch.int64)
        and 0 < index.numel() <= _ORDERED_ROW_MAX_UPDATES
        and values.ndim == inp.ndim + 1
        and values.shape[0] > 0
        and values.shape[1:] == index.shape + inp.shape[1:]
        and all(
            t.is_contiguous() and t.device == inp.device for t in (inp, index, values)
        )
    )


def _index_put_impl_(inp, indices, values, accumulate=False, unsafe=False):
    logger.debug("GEMS_KUNLUNXIN _INDEX_PUT_IMPL_")
    indices = list(indices)
    _check_index_put_write_operands(inp, indices, values, accumulate)
    # As in the common implementation, unsafe does not disable bounds checks.
    return _index_put_vendor_forward(inp, indices, values, accumulate, inplace=True)


def _index_put_vendor_forward(inp, indices, values, accumulate, *, inplace=False):
    common = _index_put_inplace_checked if inplace else _index_put_common_forward
    # The raw XPU kernels do not implement lazy sign bits. Their generated
    # index offsets also assume a nonempty list of index dimensions.
    if (
        not isinstance(values, torch.Tensor)
        or inp.is_neg()
        or values.is_neg()
        or values.dtype != inp.dtype
    ):
        return common(inp, indices, values, accumulate)
    for index in indices:
        if index is not None and (
            not isinstance(index, torch.Tensor) or index.ndim == 0 or index.is_neg()
        ):
            return common(inp, indices, values, accumulate)
    if values.device != inp.device:
        if inplace and _can_use_bool_blend(inp, indices, values, accumulate):
            return _bool_blend(inp, indices[0], values, accumulate)
        return common(inp, indices, values, accumulate)
    if inplace and _can_use_extra_rows(inp, indices, values, accumulate):
        _check_kunlun_indices(inp, (0,), indices, True)
        width = inp.numel() // inp.shape[0]
        block = max(64, min(1024, triton.next_power_of_2(width + 1) // 2))
        with torch_device_fn.device(inp.device):
            _index_put_extra_rows_kernel[(max(1, width // block),)](
                inp,
                indices[0],
                values,
                indices[0].numel(),
                inp.shape[0],
                row_width=width,
                BLOCK=block,
            )
        return inp
    if accumulate:
        if not indices or any(index is None for index in indices):
            return common(inp, indices, values, accumulate)
        acc_kind, acc_shape = _eligible_kind(inp, indices, values, accumulate)
        if acc_kind == "acc_flat":
            target = inp if inplace else inp.clone()
            out = _try_acc_flat(target, indices, values, acc_shape)
            if out is not None:
                return out
            return _index_put_inplace_checked(target, indices, values, accumulate)
    else:
        kind, index_shape = _eligible_kind(inp, indices, values, accumulate)
        if kind is not None:
            if not inplace:
                inp = inp.clone()
            if _can_use_last_write_rows(inp, indices, values, accumulate):
                return _ordered_row_put(inp, indices, values)
            if kind == "flat":
                flag = _bounds_launch(inp, tuple(range(len(indices))), indices, True)
                target_shape = tuple(index_shape) + tuple(inp.shape[len(indices) :])
                value_strides = _broadcast_strides(
                    values.shape, values.stride(), target_shape
                )
                index_strides = []
                valid = value_strides is not None
                if valid:
                    for index in indices:
                        st = _broadcast_strides(
                            index.shape, index.stride(), index_shape
                        )
                        if st is None:
                            valid = False
                            break
                        index_strides.append(st)
                _bounds_result(flag)
                if valid:
                    return _try_flat_fast(
                        inp,
                        indices,
                        values,
                        index_shape,
                        index_strides,
                        value_strides,
                    )
                return _index_put_inplace_checked(inp, indices, values, accumulate)
            # kind == "row"
            flag = _bounds_launch(inp, tuple(range(len(indices))), indices, True)
            target_shape = tuple(index_shape) + tuple(inp.shape[len(indices) :])
            value_strides = _broadcast_strides(
                values.shape, values.stride(), target_shape
            )
            index_strides = None
            if len(indices) == 1 and value_strides is not None:
                index_strides = _broadcast_strides(
                    indices[0].shape, indices[0].stride(), index_shape
                )
            _bounds_result(flag)
            if (
                len(indices) == 1
                and value_strides is not None
                and index_strides is not None
            ):
                out = _try_row_fast(
                    inp,
                    indices[0],
                    values,
                    index_shape,
                    index_strides,
                    value_strides,
                )
                if out is not None:
                    return out
            norm = list(indices)
            broadcast_indices(norm, list(index_shape))
            target_shape = list(index_shape) + list(inp.shape[len(norm) :])
            val = values
            if tuple(val.shape) != tuple(target_shape):
                val = torch.broadcast_to(val, target_shape)
            return _try_row(inp, norm, val, accumulate, index_shape)
    axis = _ordered_nonleading_axis(inp, indices, values, accumulate)
    if axis is not None:
        return _ordered_nonleading_rows(
            inp if inplace else inp.clone(), indices, values, axis
        )
    if not indices or any(index is None for index in indices):
        return common(inp, indices, values, accumulate)
    if not inplace:
        inp = inp.clone()
    if _can_use_last_write_rows(inp, indices, values, accumulate):
        return _ordered_row_put(inp, indices, values)

    if _can_use_bool_blend(inp, indices, values, accumulate):
        out = _bool_blend(inp, indices[0], values, accumulate)
        if out is not None:
            return out

    if _can_use_prefix_mask_rows(inp, indices, values, accumulate):
        view, axes, tensors, prepared = _prepare(inp, indices, values, accumulate)
        rows = [tensors[0].contiguous()]
        if _can_use_last_write_rows(inp, rows, prepared, accumulate):
            return _ordered_row_put(inp, rows, prepared)
        return _index_put_prepared(inp, view, axes, tensors, prepared, accumulate)

    return _index_put_inplace_checked(inp, indices, values, accumulate)
