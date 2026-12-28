# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

import importlib
import logging
from typing import Callable, Mapping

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
    indexed = [(axis, index) for axis, index in enumerate(indices) if index is not None]
    if len(indexed) != 1:
        return None
    axis, index = indexed[0]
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
        args += [f"values_stride{j}: tl.constexpr," for j in range(index_rank)]
        args += [
            "M: tl.constexpr,",
            "IS_ACCUMULATE: tl.constexpr,",
            "BLOCK: tl.constexpr,",
        ]
        code.writelines(args)
    code.writeline("):")
    with code.indent():
        code.writeline(
            "off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)"
        )
        code.writeline("m0 = off < M")
        code.writeline("safe = tl.where(m0, off, 0)")
        _emit_decode(
            code, "idx", "safe", [f"index_shape{j}" for j in range(index_rank)], True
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
        code.writeline(f"bok = {bounds}")
        vterms = " + ".join(f"idx{j} * values_stride{j}" for j in range(index_rank))
        code.writeline(f"vraw = tl.load(values_ptr + {vterms})")
        dterms = " + ".join(f"ci{i} * input_stride{i}" for i in range(indices_len))
        code.writeline(f"dst = tl.where(bok, {dterms}, 0)")
        # Masked stores are not honoured on this backend, so every lane must carry
        # an in-range address and an idempotent payload: lanes with off >= M
        # replicate lane 0 exactly (safe = where(m0, off, 0)), therefore the store
        # writes the very same value lane 0 writes.  `m0` is kept only to document
        # that invariant; it is intentionally not used as a store mask.
        code.writeline("_ = m0")
        code.writeline("tl.store(input_ptr + dst, vraw, mask=bok)")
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
        else:
            _gen_row_kernel(inp_rank, indices_len, index_rank, name, code)
        file_path = code_cache_dir() / f"kx_index_put_impl_v2_{key}.py"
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

_FLAT_MIN_M = 4096


def _prod(values):
    out = 1
    for v in values:
        out *= v
    return out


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
    try:
        index_shape = tuple(get_max_rank_shape(indices))
    except RuntimeError:
        # Preserve the common path's IndexError for non-broadcastable indices.
        return None, None
    if not index_shape or _prod(index_shape) == 0:
        return None, None
    if len(indices) == inp.ndim:
        # Discrete unmasked `tl.atomic_add` is unreliable on this backend (probe:
        # every one of 8192 unique targets off by ~1e2), so accumulate stays on the
        # generic path, which is at the atomic bandwidth wall anyway.
        if accumulate or _prod(index_shape) < _FLAT_MIN_M:
            return None, None
        return "flat", index_shape
    if accumulate:
        return None, None
    if not inp.is_contiguous():
        return None, None
    if _row_block(_prod(inp.shape[len(indices) :])) == 0:
        return None, None
    return "row", index_shape


def _try_flat(inp, tensor_indices, values, index_shape):
    m = _prod(index_shape)
    block = min(8192, max(64, triton.next_power_of_2(m)))
    kernel = _generated.get("flat", inp.ndim, len(tensor_indices), len(index_shape))
    args = [inp, *tensor_indices, values]
    args += list(inp.shape)
    args += list(index_shape)
    args += list(inp.stride())
    for index in tensor_indices:
        args += list(index.stride())
    args += list(values.stride())
    with torch_device_fn.device(inp.device):
        kernel[(triton.cdiv(m, block),)](*args, M=m, IS_ACCUMULATE=False, BLOCK=block)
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
        and inp.ndim >= 2
        and inp.is_contiguous()
        and len(indices) == 1
        and isinstance(indices[0], torch.Tensor)
        and indices[0].dtype == torch.bool
        and indices[0].ndim == 1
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
        or any(
            index is not None
            and (
                not isinstance(index, torch.Tensor) or index.ndim == 0 or index.is_neg()
            )
            for index in indices
        )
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
        # A one-dimensional prefix mask selects whole rows. Normalize exactly
        # once, then let the established ordered-row writer handle narrow
        # selections instead of the flattened indirect scatter.
        view, axes, tensors, prepared = _prepare(inp, indices, values, accumulate)
        rows = [tensors[0].contiguous()]
        if _can_use_last_write_rows(inp, rows, prepared, accumulate):
            return _ordered_row_put(inp, rows, prepared)
        # Preserve the generic route for large/broadcast/empty selections,
        # reusing the already normalized coordinates instead of recomputing.
        return _index_put_prepared(inp, view, axes, tensors, prepared, accumulate)

    kind, index_shape = _eligible_kind(inp, indices, values, accumulate)
    if kind is not None:
        _check_kunlun_indices(inp, tuple(range(len(indices))), indices, True)
        norm = list(indices)
        broadcast_indices(norm, list(index_shape))
        target_shape = list(index_shape) + list(inp.shape[len(norm) :])
        val = values
        if tuple(val.shape) != tuple(target_shape):
            val = torch.broadcast_to(val, target_shape)
        if kind == "flat":
            return _try_flat(inp, norm, val, index_shape)
        return _try_row(inp, norm, val, accumulate, index_shape)

    return _index_put_inplace_checked(inp, indices, values, accumulate)
