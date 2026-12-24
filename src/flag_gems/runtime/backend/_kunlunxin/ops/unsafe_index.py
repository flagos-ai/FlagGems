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

"""Kunlunxin override of ``unsafe_index``.

The generic implementation emits a 2-D (BLOCK_SIZE0, BLOCK_SIZE1) gather
kernel and relies on a *data-dependent* store mask
(``(cur_index >= 0) & (cur_index < input_shape)``) plus ``tl.where`` for
negative-index wrapping. On the XPU backend both constructs are unreliable:

* a store mask derived from a loaded value is miscompiled: ``tl.where`` is
  lowered to real control flow and the store ends up guarded only by the
  ``index < 0`` branch, so every valid non-negative index is silently
  dropped (the output stays uninitialized);
* this backend materializes load/store addresses before the mask applies
  (see ``_unsafe_masked_index_put_accumulate.py``), so correctness and
  address safety must not depend on masked stores at all.

This override keeps the generic host-side logic (validation, 0-d scalar
indices, broadcasting, ATen subspace placement) and replaces the kernel:

* negative indices are wrapped with pure integer arithmetic
  ``(index + size) % size`` - no select, no branch;
* the wrapped index is clamped into ``[0, size - 1]`` before it is used as
  an address;
* addressing is flat 1-D over the (contiguous) output, so no 2-D tile
  arange broadcasting is involved;
* only lane-position masks (``offs < out_numel``) guard the load/store -
  these are static and therefore reliable on this backend.

``_unsafe_index`` semantics are undefined for out-of-range indices, so the
clamp only defines behaviour where ATen itself is free-form.
"""

import importlib
import logging
import os
from typing import Any, Callable, Mapping, Tuple

import torch

from flag_gems.ops.unsafe_index import (
    _broadcast_index_tensors,
    _check_indices,
    _eliminate_scalar_indices,
)
from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer, write_atomic

logger = logging.getLogger(__name__)

_BLOCK = 1024


def generate_imports(code: IndentedBuffer) -> IndentedBuffer:
    code.writeline("import triton")
    code.writeline("import triton.language as tl")
    code.newline()
    code.writeline("from flag_gems.utils import triton_lang_extension as ext")
    code.newline()
    code.newline()
    return code


def _emit_flat_gather_kernel(
    inp_rank, idx_dims, index_rank, bcast_pos, kernel_name: str, code: IndentedBuffer
):
    """Emit the flat 1-D gather kernel.

    Every program owns BLOCK consecutive elements of the contiguous output.
    Each lane decomposes its flat output offset into one coordinate per
    output dim, uses the broadcast-subspace coordinates to read every index
    tensor, and gathers through the input's full strides.
    """
    indices_len = len(idx_dims)
    slice_dims = [d for d in range(inp_rank) if d not in idx_dims]
    out_rank = index_rank + len(slice_dims)
    bcast_out = list(range(bcast_pos, bcast_pos + index_rank))
    rest = [p for p in range(out_rank) if p not in bcast_out]
    slice_out = dict(zip(slice_dims, rest))

    code.writeline("@triton.jit")
    code.writeline(f"def {kernel_name}(")
    with code.indent():
        args = ["input_ptr,", "out_ptr,"]
        args += [f"indices{i}_ptr," for i in range(indices_len)]
        args += [f"input_shape{d}," for d in idx_dims]
        args += [f"input_stride{i}," for i in range(inp_rank)]
        for i in range(indices_len):
            args += [f"indices{i}_stride{j}," for j in range(index_rank)]
        args += [f"out_shape{i}," for i in range(out_rank)]
        args += ["out_numel,", "BLOCK: tl.constexpr,"]
        code.writelines(args)
    code.writeline("):")

    with code.indent():
        code.writeline("pid = ext.program_id(axis=0)")
        code.writeline("offs = pid * BLOCK + tl.arange(0, BLOCK)")
        # Lane-position mask only: derived from grid geometry and out_numel,
        # never from loaded data (data-dependent masks are unreliable here).
        code.writeline("mask = offs < out_numel")
        code.newline()
        # Decompose the flat offset into output coordinates, row-major.
        code.writeline("cur = offs")
        for k in range(out_rank - 1, -1, -1):
            code.writeline(f"coord{k} = cur % out_shape{k}")
            if k > 0:
                code.writeline(f"cur = cur // out_shape{k}")
        code.newline()
        for i in range(indices_len):
            dim = idx_dims[i]
            comp = [
                f"coord{bcast_pos + r} * indices{i}_stride{r}"
                for r in range(index_rank)
            ]
            code.writeline(
                f"cur_index{i} = tl.load(indices{i}_ptr + {' + '.join(comp)}, "
                f"mask=mask, other=0)"
            )
            # Pure-arithmetic negative wrap: no tl.where (it lowers to a
            # branch that swallows the store on this backend).
            code.writeline(f"cur_index{i} = cur_index{i}.to(tl.int64)")
            code.writeline(
                f"cur_index{i} = (cur_index{i} + input_shape{dim}) "
                f"% input_shape{dim}"
            )
            # Clamp before the address reaches gm2lm; masking an illegal
            # address does not keep it off the bus on this backend.
            code.writeline(
                f"cur_index{i} = tl.minimum(tl.maximum(cur_index{i}, 0), "
                f"input_shape{dim} - 1)"
            )
        code.newline()
        comp = [f"cur_index{i} * input_stride{idx_dims[i]}" for i in range(indices_len)]
        comp += [f"coord{slice_out[d]} * input_stride{d}" for d in slice_dims]
        code.writeline(f"input_offset = {' + '.join(comp)}")
        code.newline()
        code.writeline(
            "cur_value = tl.load(input_ptr + input_offset, mask=mask, other=0)"
        )
        code.writeline("tl.store(out_ptr + offs, cur_value, mask=mask)")

    code.newline()
    code.newline()
    return code


def _emit_flat_gather_wrapper(
    inp_rank, idx_dims, index_rank, bcast_pos, wrapper_name, kernel_name, code
):
    indices_len = len(idx_dims)
    slice_dims = [d for d in range(inp_rank) if d not in idx_dims]
    out_rank = index_rank + len(slice_dims)

    code.writeline(f"def {wrapper_name}(input, indices, out):")
    with code.indent():
        code.writeline("input_stride = input.stride()")
        for i in range(indices_len):
            code.writeline(f"indices{i}_stride = indices[{i}].stride()")
        code.writeline("out_shape = out.shape")
        code.writeline("out_numel = out.numel()")
        code.writeline(f"BLOCK = {_BLOCK}")
        code.writeline("grid = (triton.cdiv(out_numel, BLOCK),)")
        code.writeline(f"{kernel_name}[grid](")
        with code.indent():
            args = ["input,", "out,"]
            args += [f"indices[{i}]," for i in range(indices_len)]
            args += [f"input.shape[{d}]," for d in idx_dims]
            args += [f"input_stride[{i}]," for i in range(inp_rank)]
            for i in range(indices_len):
                args += [f"indices{i}_stride[{j}]," for j in range(index_rank)]
            args += [f"out_shape[{i}]," for i in range(out_rank)]
            args += ["out_numel,", "BLOCK=BLOCK,"]
            code.writelines(args)
        code.writeline(")")
        code.writeline("return input")
    code.newline()
    code.newline()
    return code


def generate_code(
    inputs: Tuple[Any],
    wrapper_name: str,
    kernel_name: str,
    code: IndentedBuffer,
):
    inp, tensor_indices, idx_dims, bcast_pos = inputs
    inp_rank = inp.ndim
    indices_len = len(idx_dims)
    if indices_len == 0:
        raise ValueError("At least one non-None index tensor is required")
    index_rank = tensor_indices[0].ndim
    code = generate_imports(code)
    _emit_flat_gather_kernel(
        inp_rank, idx_dims, index_rank, bcast_pos, kernel_name, code
    )
    _emit_flat_gather_wrapper(
        inp_rank, idx_dims, index_rank, bcast_pos, wrapper_name, kernel_name, code
    )
    return code


class FlatUnsafeIndexFunction:
    def __init__(self):
        self.pid = os.getpid()
        self.overloads: Mapping[str, Callable] = {}

    def __call__(self, inp, tensor_indices, out, idx_dims, bcast_pos):
        key = self.arg_key(inp, tensor_indices, idx_dims, bcast_pos)
        if key in self.overloads:
            overload = self.overloads[key]
        else:
            code = IndentedBuffer()
            code = generate_code(
                (inp, tensor_indices, idx_dims, bcast_pos),
                "_unsafe_index_flat_wrapper",
                "_unsafe_index_flat_kernel",
                code,
            )

            file_name = f"unsafe_index_flat_{key}.py"
            file_path = code_cache_dir() / file_name
            write_atomic(file_path, code.getvalue())

            spec = importlib.util.spec_from_file_location(
                f"_gen_module_unsafe_index_flat_{key}",
                file_path,
            )

            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            overload = getattr(m, "_unsafe_index_flat_wrapper")
            self.overloads[key] = overload

        return overload(inp, tensor_indices, out)

    def arg_key(self, inp, tensor_indices, idx_dims, bcast_pos):
        dims = "-".join(str(d) for d in idx_dims)
        index_rank = tensor_indices[0].ndim
        return f"r{inp.ndim}_d{dims}_ir{index_rank}_bp{bcast_pos}"


_unsafe_index_func = FlatUnsafeIndexFunction()


def unsafe_index(inp, indices):
    """``aten._unsafe_index`` with the flat, branch-free XPU gather kernel.

    Host side mirrors the generic implementation: validate index dtypes,
    resolve 0-d (scalar) indices, broadcast, compute ATen's subspace
    placement, allocate the output, launch.
    """
    logger.debug("GEMS_KUNLUNXIN UNSAFE_INDEX")
    if not indices:
        raise ValueError("at least one index must be provided")
    indices = _check_indices(inp, list(indices))
    if len(indices) > inp.ndim:
        raise IndexError(
            f"too many indices for tensor of dimension {inp.ndim} (got {len(indices)})"
        )

    # Subspace placement is decided over the *original* advanced indices:
    # ATen counts scalar (0-d) tensors as advanced indices, so a scalar
    # separated from the other index tensors by a None dim already forces
    # the broadcast subspace to the front of the output.
    advanced_dims = [i for i, idx in enumerate(indices) if idx is not None]
    subspace_split = bool(advanced_dims) and advanced_dims != list(
        range(advanced_dims[0], advanced_dims[0] + len(advanced_dims))
    )

    inp, indices = _eliminate_scalar_indices(inp, indices)
    if not indices:
        return inp  # every index was a scalar (0-d) tensor

    # Pad missing trailing dims with None (full slices).
    indices = indices + [None] * (inp.ndim - len(indices))

    kernel_indices = [idx for idx in indices if idx is not None]
    if not kernel_indices:
        # All-None indices: plain basic indexing, just a contiguous copy.
        return inp.contiguous()
    if len(kernel_indices) > 1:
        kernel_indices = _broadcast_index_tensors(kernel_indices)

    idx_dims = tuple(i for i, idx in enumerate(indices) if idx is not None)
    slice_dims = [i for i, idx in enumerate(indices) if idx is None]

    # Output layout per ATen's rule: when the advanced indices are separated
    # by None dims the broadcast subspace goes to the front; otherwise it sits
    # where the (contiguous) advanced block starts, counting surviving dims.
    bcast_pos = 0 if subspace_split else idx_dims[0]
    index_rank = kernel_indices[0].ndim
    out_rank = index_rank + len(slice_dims)
    bcast_out = list(range(bcast_pos, bcast_pos + index_rank))
    rest = [p for p in range(out_rank) if p not in bcast_out]
    out_shape = [0] * out_rank
    for r, p in enumerate(bcast_out):
        out_shape[p] = kernel_indices[0].shape[r]
    for d, p in zip(slice_dims, rest):
        out_shape[p] = inp.shape[d]

    out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
    # Skip the kernel launch for an empty output: an empty index would give a
    # grid of (0, ...) programs and fault the device; the empty output already
    # has the correct shape.
    if out.numel() != 0:
        _unsafe_index_func(inp, kernel_indices, out, idx_dims, bcast_pos)
    return out
