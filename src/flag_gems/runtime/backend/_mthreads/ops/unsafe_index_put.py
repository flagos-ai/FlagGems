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

"""MUSA specialization of ``_unsafe_index_put``.

Two common cases dominate real workloads and are handled without the generic
``nonzero`` + full-tensor fp32 upcast paths:

* boolean masks whose shape equals the input: every updated position is unique,
  so a cumsum-scatter kernel writes the result directly (no nonzero, no host
  synchronization, no atomics).
* low-precision ``accumulate=True`` with fully indexed inputs: duplicates are
  accumulated in fp32 either pairwise (small update counts), in a tiny open
  addressed hash table, or by the generic fallback.
"""

import importlib
import logging
from typing import Callable, Tuple

import torch
import triton
import triton.language as tl

from flag_gems.ops.unsafe_index_put import _prepare_index_put_args
from flag_gems.ops.unsafe_index_put import (
    _unsafe_index_put_forward_impl as _generic_forward,
)
from flag_gems.ops.unsafe_index_put import _vjp, prepare_index
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer, write_atomic
from flag_gems.utils.index_autograd import index_autograd

logger = logging.getLogger(__name__)

_INT32_LIMIT = 1 << 31
_BOOL_SINGLE_MAX = 1024
_BOOL_BLOCK = 2048
_HASH_BLOCK = 32
_HASH_ZERO_BLOCK = 1024
_HASH_APPLY_BLOCK = 256
_PAIR_MAX_M = 2048
_HASH_MAX_TABLE_BYTES = 256 * 1024 * 1024


@libentry()
@triton.jit
def _bool_put_single(
    mask_ptr,
    values_ptr,
    input_ptr,
    output_ptr,
    N,
    VALUE_STRIDE,
    VALUE_NUMEL,
    ACCUMULATE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    off = tl.arange(0, BLOCK)
    valid = off < N
    raw = tl.load(mask_ptr + off, mask=valid, other=0)
    selected = (raw != 0) & valid
    selected_i = selected.to(tl.int32)
    rank = tl.cumsum(selected_i, axis=0) - selected_i
    value_mask = selected & (rank < VALUE_NUMEL)
    value = tl.load(
        values_ptr + rank.to(tl.int64) * VALUE_STRIDE, mask=value_mask, other=0
    )
    inp = tl.load(input_ptr + off, mask=valid, other=0)
    if ACCUMULATE:
        updated = (inp.to(tl.float32) + value.to(tl.float32)).to(
            output_ptr.dtype.element_ty
        )
    else:
        updated = value
    result = tl.where(selected, updated, inp)
    tl.store(output_ptr + off, result, mask=valid)


@libentry()
@triton.jit
def _bool_put_count(
    mask_ptr,
    counts_ptr,
    N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    valid = off < N
    raw = tl.load(mask_ptr + off, mask=valid, other=0)
    count = tl.sum(((raw != 0) & valid).to(tl.int32), axis=0)
    tl.store(counts_ptr + pid, count)


@libentry()
@triton.jit
def _bool_put_scatter(
    mask_ptr,
    values_ptr,
    input_ptr,
    output_ptr,
    counts_ptr,
    N,
    G,
    VALUE_STRIDE,
    VALUE_NUMEL,
    ACCUMULATE: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    valid = off < N
    raw = tl.load(mask_ptr + off, mask=valid, other=0)
    selected = (raw != 0) & valid
    gidx = tl.arange(0, BLOCK_G)
    gmask = gidx < G
    counts = tl.load(counts_ptr + gidx, mask=gmask, other=0)
    base = tl.sum(tl.where(gidx < pid, counts, 0), axis=0)
    selected_i = selected.to(tl.int32)
    rank = base + tl.cumsum(selected_i, axis=0) - selected_i
    value_mask = selected & (rank < VALUE_NUMEL)
    value = tl.load(
        values_ptr + rank.to(tl.int64) * VALUE_STRIDE, mask=value_mask, other=0
    )
    inp = tl.load(input_ptr + off, mask=valid, other=0)
    if ACCUMULATE:
        updated = (inp.to(tl.float32) + value.to(tl.float32)).to(
            output_ptr.dtype.element_ty
        )
    else:
        updated = value
    result = tl.where(selected, updated, inp)
    tl.store(output_ptr + off, result, mask=valid)


@libentry()
@triton.jit
def _hash_zero(keys_ptr, sums_ptr, T, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < T
    tl.store(keys_ptr + off, tl.zeros([BLOCK], dtype=tl.int32), mask=mask)
    tl.store(sums_ptr + off, tl.zeros([BLOCK], dtype=tl.float32), mask=mask)


@libentry()
@triton.jit
def _hash_accum(
    targets_ptr,
    values_ptr,
    keys_ptr,
    sums_ptr,
    M,
    S: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    lane = tl.arange(0, BLOCK)
    in_range = off < M
    key = tl.load(targets_ptr + off, mask=in_range, other=-1)
    valid = in_range & (key >= 0)
    key1 = key + 1
    slot = tl.where(valid, (key * 0x45D9F3B) & (S - 1), S + lane)
    active = valid
    zero = tl.zeros([BLOCK], dtype=tl.int32)
    while tl.sum(active.to(tl.int32)) > 0:
        stored = tl.where(active, key1, 0)
        prev = tl.atomic_cas(keys_ptr + slot, zero, stored)
        inserted = active & ((prev == 0) | (prev == key1))
        collide = active & ~inserted
        slot = tl.where(collide, (slot + 1) & (S - 1), slot)
        active = collide
    value = tl.where(
        valid,
        tl.load(values_ptr + off, mask=valid, other=0.0).to(tl.float32),
        0.0,
    )
    tl.atomic_add(sums_ptr + slot, value)


@libentry()
@triton.jit
def _hash_apply(
    output_ptr,
    keys_ptr,
    sums_ptr,
    S,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < S
    key1 = tl.load(keys_ptr + off, mask=mask, other=0)
    valid = mask & (key1 != 0)
    key = (key1 - 1).to(tl.int64)
    old = tl.load(output_ptr + key, mask=valid, other=0.0).to(tl.float32)
    add = tl.load(sums_ptr + off, mask=valid, other=0.0)
    new = (old + add).to(output_ptr.dtype.element_ty)
    tl.store(output_ptr + key, new, mask=valid)


def _emit_offset_body(
    code: IndentedBuffer,
    inp_rank: int,
    indices_len: int,
    index_rank: int,
    off_var: str,
    mask_var: str,
    prefix: str,
):
    """Emit index decomposition and offset computation for one update batch."""
    code.writeline(f"{prefix}cur_idx = {off_var}")
    if index_rank == 1:
        code.writeline(f"{prefix}indices_idx0 = {prefix}cur_idx")
    else:
        for i in range(index_rank - 1, -1, -1):
            code.writeline(
                f"{prefix}indices_idx{i} = {prefix}cur_idx % indices0_shape{i}"
            )
            code.writeline(f"{prefix}cur_idx = {prefix}cur_idx // indices0_shape{i}")
    for i in range(indices_len):
        comp = [
            f"{prefix}indices_idx{j} * indices{i}_stride{j}" for j in range(index_rank)
        ]
        code.writeline(
            f"{prefix}cur_index{i} = tl.load(indices{i}_ptr + {' + '.join(comp)}, "
            f"mask={mask_var}, other=0)"
        )
    index_terms = [
        f"({prefix}cur_index{i} >= 0) & ({prefix}cur_index{i} < input_shape{i})"
        for i in range(indices_len)
    ]
    code.writeline(f"{prefix}valid = {mask_var} & {' & '.join(index_terms)}")
    comp = [f"{prefix}cur_index{i} * input_stride{i}" for i in range(indices_len)]
    comp += [f"input_idx{i} * input_stride{i}" for i in range(indices_len, inp_rank)]
    code.writeline(f"{prefix}input_offset = {' + '.join(comp)}")
    vcomp = [f"{prefix}indices_idx{i} * values_stride{i}" for i in range(index_rank)]
    vcomp += [
        f"input_idx{indices_len + i} * values_stride{index_rank + i}"
        for i in range(inp_rank - indices_len)
    ]
    code.writeline(f"{prefix}values_offset = {' + '.join(vcomp)}")


def _kernel_header(
    code: IndentedBuffer,
    kernel_name: str,
    inp_rank: int,
    indices_len: int,
    index_rank: int,
    extra_args,
    extra_constexpr,
):
    code.writeline("@libentry()")
    code.writeline("@triton.jit")
    code.writeline(f"def {kernel_name}(")
    with code.indent():
        args = list(extra_args)
        args += [f"indices{i}_ptr," for i in range(indices_len)]
        args += ["values_ptr,"]
        args += [f"input_shape{i}," for i in range(inp_rank)]
        for i in range(indices_len):
            args += [f"indices{i}_shape{j}," for j in range(index_rank)]
        args += [f"input_stride{i}," for i in range(inp_rank)]
        for i in range(indices_len):
            args += [f"indices{i}_stride{j}," for j in range(index_rank)]
        args += [
            f"values_stride{i}," for i in range(index_rank + inp_rank - indices_len)
        ]
        args += ["M,"]
        args += extra_constexpr
        code.writelines(args)
    code.writeline("):")


def _wrapper_args(inp_rank: int, indices_len: int, index_rank: int):
    args = ["input,"] if False else []
    args += [f"indices[{i}]," for i in range(indices_len)]
    args += ["values,"]
    args += [f"input_shape[{i}]," for i in range(inp_rank)]
    for i in range(indices_len):
        args += [f"indices{i}_shape[{j}]," for j in range(index_rank)]
    args += [f"input_stride[{i}]," for i in range(inp_rank)]
    for i in range(indices_len):
        args += [f"indices{i}_stride[{j}]," for j in range(index_rank)]
    args += [f"values_stride[{i}]," for i in range(index_rank + inp_rank - indices_len)]
    args += ["M,"]
    return args


def _emit_wrapper_meta(
    code: IndentedBuffer,
    inp_rank: int,
    indices_len: int,
    index_rank: int,
):
    code.writeline("input_shape = input.shape")
    code.writeline("input_stride = input.stride()")
    for i in range(indices_len):
        code.writeline(f"indices{i}_shape = indices[{i}].shape")
        code.writeline(f"indices{i}_stride = indices[{i}].stride()")
    code.writeline("values_shape = values.shape")
    code.writeline("values_stride = values.stride()")
    code.writeline("M = indices[0].numel()")


def _generate_prep_code(
    inp_rank: int,
    indices_len: int,
    index_rank: int,
    wrapper_name: str,
    kernel_name: str,
):
    code = IndentedBuffer()
    code.writeline("import triton")
    code.writeline("import triton.language as tl")
    code.writeline("from flag_gems.utils import libentry")
    code.newline()
    _kernel_header(
        code,
        kernel_name,
        inp_rank,
        indices_len,
        index_rank,
        ["targets_ptr,", "vals_ptr,"],
        ["BLOCK_M: tl.constexpr,"],
    )
    with code.indent():
        code.writeline("pid = tl.program_id(0)")
        code.writeline("offset0 = pid * BLOCK_M + tl.arange(0, BLOCK_M)")
        code.writeline("mask_m = offset0 < M")
        _emit_offset_body(
            code, inp_rank, indices_len, index_rank, "offset0", "mask_m", ""
        )
        code.writeline(
            "cur_value = tl.load(values_ptr + values_offset, mask=valid, other=0.0)"
        )
        code.writeline(
            "tl.store(targets_ptr + offset0, "
            "tl.where(valid, input_offset, -1).to(tl.int32), mask=mask_m)"
        )
        code.writeline(
            "tl.store(vals_ptr + offset0, cur_value.to(tl.float32), mask=mask_m)"
        )
    code.newline()
    code.writeline(
        f"def {wrapper_name}(input, indices, values, targets, vals, block_m):"
    )
    with code.indent():
        _emit_wrapper_meta(code, inp_rank, indices_len, index_rank)
        code.writeline("grid = lambda meta: (triton.cdiv(M, meta['BLOCK_M']),)")
        code.writeline(f"{kernel_name}[grid](")
        with code.indent():
            args = ["targets,", "vals,"]
            args += _wrapper_args(inp_rank, indices_len, index_rank)
            args += ["block_m,"]
            code.writelines(args)
        code.writeline(")")
    return code


def _generate_pair_code(
    inp_rank: int,
    indices_len: int,
    index_rank: int,
    wrapper_name: str,
    kernel_name: str,
):
    code = IndentedBuffer()
    code.writeline("import triton")
    code.writeline("import triton.language as tl")
    code.writeline("from flag_gems.utils import libentry")
    code.newline()
    _kernel_header(
        code,
        kernel_name,
        inp_rank,
        indices_len,
        index_rank,
        ["input_ptr,"],
        ["TILE_I: tl.constexpr,", "M_CEIL: tl.constexpr,"],
    )
    with code.indent():
        code.writeline("pid = tl.program_id(0)")
        code.writeline("i_off = pid * TILE_I + tl.arange(0, TILE_I)")
        code.writeline("im = i_off < M")
        _emit_offset_body(code, inp_rank, indices_len, index_rank, "i_off", "im", "a_")
        code.writeline("j = tl.arange(0, M_CEIL)")
        code.writeline("jm = j < M")
        _emit_offset_body(code, inp_rank, indices_len, index_rank, "j", "jm", "b_")
        code.writeline(
            "b_cur_value = tl.load("
            "values_ptr + b_values_offset, mask=b_valid, other=0.0).to(tl.float32)"
        )
        code.writeline(
            "eq = (a_input_offset[:, None] == b_input_offset[None, :]) "
            "& a_valid[:, None] & b_valid[None, :]"
        )
        code.writeline("sums = tl.sum(tl.where(eq, b_cur_value[None, :], 0.0), axis=1)")
        code.writeline("first = tl.min(tl.where(eq, j[None, :], M_CEIL), axis=1)")
        code.writeline("write = im & a_valid & (i_off == first)")
        code.writeline(
            "old = tl.load(input_ptr + a_input_offset, mask=write, "
            "other=0.0).to(tl.float32)"
        )
        code.writeline("new = (old + sums).to(input_ptr.dtype.element_ty)")
        code.writeline("tl.store(input_ptr + a_input_offset, new, mask=write)")
    code.newline()
    code.writeline(f"def {wrapper_name}(input, indices, values, tile_i):")
    with code.indent():
        _emit_wrapper_meta(code, inp_rank, indices_len, index_rank)
        code.writeline("m_ceil = max(16, triton.next_power_of_2(M))")
        code.writeline("grid = (triton.cdiv(M, tile_i),)")
        code.writeline(f"{kernel_name}[grid](")
        with code.indent():
            args = ["input,"]
            args += _wrapper_args(inp_rank, indices_len, index_rank)
            args += ["tile_i,", "m_ceil,"]
            code.writelines(args)
        code.writeline(")")
    return code


class _GeneratedKernels:

    def __init__(self):
        self._cache: dict[Tuple[str, Tuple[int, int, int]], Callable] = {}

    def _load(self, kind: str, inp_rank, indices_len, index_rank, builder):
        key = (kind, (inp_rank, indices_len, index_rank))
        fn = self._cache.get(key)
        if fn is not None:
            return fn
        wrapper_name = f"_{kind}_wrapper"
        kernel_name = f"_{kind}_jit"
        code = builder(inp_rank, indices_len, index_rank, wrapper_name, kernel_name)
        file_name = (
            f"mthreads_unsafe_index_put_{kind}_r{inp_rank}_"
            f"i{indices_len}_k{index_rank}.py"
        )
        file_path = code_cache_dir() / file_name
        write_atomic(file_path, code.getvalue())
        spec = importlib.util.spec_from_file_location(
            f"_mthreads_unsafe_index_put_{kind}_r{inp_rank}_i{indices_len}_k{index_rank}",
            file_path,
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        fn = getattr(module, wrapper_name)
        self._cache[key] = fn
        return fn

    def prep(self, inp_rank, indices_len, index_rank):
        return self._load(
            "accum_prep", inp_rank, indices_len, index_rank, _generate_prep_code
        )

    def pair(self, inp_rank, indices_len, index_rank):
        return self._load(
            "accum_pair", inp_rank, indices_len, index_rank, _generate_pair_code
        )


_generated = _GeneratedKernels()


def _try_bool_mask_put(inp, indices, values, accumulate):
    if len(indices) != 1:
        return None
    mask = indices[0]
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
        return None
    if mask.device != inp.device or values.device != inp.device:
        return None
    if mask.shape != inp.shape or inp.ndim == 0:
        return None
    if not inp.is_contiguous() or not mask.is_contiguous():
        return None
    if values.dtype != inp.dtype or values.ndim > 1:
        return None
    value_stride = 0 if values.ndim == 0 else values.stride(0)
    value_numel = values.numel()
    n = inp.numel()
    out = torch.empty_like(inp)
    if n == 0:
        return out
    mask_u8 = mask.view(torch.uint8)
    with torch_device_fn.device(inp.device):
        if n <= _BOOL_SINGLE_MAX:
            block = max(16, triton.next_power_of_2(n))
            _bool_put_single[(1,)](
                mask_u8,
                values,
                inp,
                out,
                n,
                value_stride,
                value_numel,
                accumulate,
                BLOCK=block,
            )
        else:
            block = _BOOL_BLOCK
            g = triton.cdiv(n, block)
            block_g = triton.next_power_of_2(g)
            counts = torch.empty(g, dtype=torch.int32, device=inp.device)
            _bool_put_count[(g,)](mask_u8, counts, n, BLOCK=block)
            _bool_put_scatter[(g,)](
                mask_u8,
                values,
                inp,
                out,
                counts,
                n,
                g,
                value_stride,
                value_numel,
                accumulate,
                BLOCK=block,
                BLOCK_G=block_g,
            )
    return out


def _run_pairwise(out_view, tensors, values, inp_rank, indices_len, index_rank, m):
    if m <= 16:
        tile_i = 8
    elif m <= 64:
        tile_i = 2
    else:
        tile_i = 1
    with torch_device_fn.device(out_view.device):
        _generated.pair(inp_rank, indices_len, index_rank)(
            out_view, tensors, values, tile_i
        )


def _run_hash(out_view, tensors, values, inp_rank, indices_len, index_rank, m):
    s = triton.next_power_of_2(max(4 * m, 4))
    table_len = s + _HASH_BLOCK
    targets = torch.empty(m, dtype=torch.int32, device=out_view.device)
    fp32_values = torch.empty(m, dtype=torch.float32, device=out_view.device)
    keys = torch.empty(table_len, dtype=torch.int32, device=out_view.device)
    sums = torch.empty(table_len, dtype=torch.float32, device=out_view.device)
    with torch_device_fn.device(out_view.device):
        _generated.prep(inp_rank, indices_len, index_rank)(
            out_view, tensors, values, targets, fp32_values, 256
        )
        _hash_zero[(triton.cdiv(table_len, _HASH_ZERO_BLOCK),)](
            keys, sums, table_len, BLOCK=_HASH_ZERO_BLOCK
        )
        _hash_accum[(triton.cdiv(m, _HASH_BLOCK),)](
            targets, fp32_values, keys, sums, m, S=s, BLOCK=_HASH_BLOCK
        )
        _hash_apply[(triton.cdiv(s, _HASH_APPLY_BLOCK),)](
            out_view, keys, sums, s, BLOCK=_HASH_APPLY_BLOCK
        )


def _try_accum_fast(inp, indices, values, accumulate):
    if not accumulate:
        return None
    low_precision = inp.dtype in (torch.float16, torch.bfloat16)
    inp_view, tensors, vals_view = _prepare_index_put_args(
        inp, indices, values, accumulate
    )
    inp_rank = inp_view.ndim
    indices_len = len(tensors)
    if indices_len == 0 or inp_rank != indices_len:
        return None
    index_rank = tensors[0].ndim
    if index_rank == 0:
        return None
    m = tensors[0].numel()
    if m <= 0 or m >= _INT32_LIMIT or inp.numel() >= _INT32_LIMIT:
        return None
    if vals_view.numel() != m:
        return None

    out = inp.clone()
    out_view, out_tensors, out_values = _prepare_index_put_args(
        out, indices, values, accumulate
    )
    if m <= _PAIR_MAX_M:
        _run_pairwise(
            out_view, out_tensors, out_values, inp_rank, indices_len, index_rank, m
        )
        return out
    if not low_precision:
        return None
    table_bytes = triton.next_power_of_2(max(4 * m, 8)) * 8
    if table_bytes > _HASH_MAX_TABLE_BYTES:
        return None
    _run_hash(out_view, out_tensors, out_values, inp_rank, indices_len, index_rank, m)
    return out


def _forward_impl(inp, indices, values, accumulate=False):
    if isinstance(indices, (list, tuple)):
        result = _try_bool_mask_put(inp, indices, values, accumulate)
        if result is not None:
            return result
        result = _try_accum_fast(inp, indices, values, accumulate)
        if result is not None:
            return result
    return _generic_forward(inp, indices, values, accumulate)


def _invoke(inputs, p):
    return _forward_impl(inputs[0], p["indices"], inputs[1], p["accumulate"])


def unsafe_index_put(inp, indices, values, accumulate=False):
    logger.debug("GEMS_MTHREADS UNSAFE_INDEX_PUT")
    return index_autograd(
        [inp, values],
        {
            "indices": indices,
            "accumulate": accumulate,
            "values_shape": tuple(values.shape),
        },
        _invoke,
        prepare_index,
        _vjp,
        save_inputs=False,
    )


unsafe_index_put.attaches_autograd = True


def unsafe_index_put_backward(grad_output, self, indices, values, accumulate=False):
    from flag_gems.ops.unsafe_index_put import _index_put_grads

    return _index_put_grads(grad_output, self, indices, values.shape, accumulate)


__all__ = ["unsafe_index_put", "unsafe_index_put_backward"]
