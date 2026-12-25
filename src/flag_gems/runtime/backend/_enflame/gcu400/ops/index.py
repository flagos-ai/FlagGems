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

import importlib
import logging
import os
import types  # noqa: F401
from typing import Any, Callable, Mapping, Tuple

import torch

from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer, write_atomic

from .index_put_impl_backward_ import (
    _LAUNCH_NW1,
    _LAUNCH_NW4,
    _cdiv,
    _gather_block_c,
    _gather_block_i,
    _gather_i32_addr,
    _gather_kernel,
    _gather_num_warps,
    _launch_cached,
)

logger = logging.getLogger(__name__)

GCU_MAX_GRID_Y = 255
# Row-copy fast path tile budget: keep the DSM tile at/below 128KB so wide
# element types (fp64) do not blow the DSM limit (32768 fp32 elems verified).
GCU_ROWCOPY_BLOCK_BYTES = 128 * 1024
# General 2D-tile gather kernel: maximum BLOCK_SIZE1 (row width). Rows of
# >=512 lanes in the 2D broadcast-mask gather lower through the
# tops_cvt_v0_si8_to_v1_si8__4 intrinsic whose ICALL relocation is rejected
# by ld.lld (P03 family), so any tile with BLOCK_SIZE1 >= 512 fails to link.
# Measured safe region (fp32 + int64, leading/non-leading index, B0 8..64):
# BLOCK_SIZE1 <= 256 always links; BLOCK_SIZE1 >= 512 fails on every probed
# case family (with an erratic non-monotonic pass at 1024 for one shape).
GCU_INDEX_MAX_BLOCK_N = 256


def generate_imports(code: IndentedBuffer) -> IndentedBuffer:
    code.writeline("import triton")
    code.writeline("import triton.language as tl")
    code.newline()
    code.writeline("from flag_gems.utils import libentry")
    code.writeline("from flag_gems.utils.shape_utils import volume")
    code.writeline("from flag_gems.utils import triton_lang_extension as tle")
    code.newline()
    code.newline()
    return code


def generate_index_kernel(
    inp_rank, indices_len, index_rank, kernel_name: str, code: IndentedBuffer
):
    code.writeline("@libentry()")
    code.writeline("@triton.jit")
    code.writeline(f"def {kernel_name}(")
    with code.indent():
        args = ["input_ptr,"]
        args += [f"indices{i}_ptr," for i in range(indices_len)]
        args += ["out_ptr,"]
        args += [f"input_shape{i}," for i in range(inp_rank)]
        for i in range(indices_len):
            args += [f"indices{i}_shape{j}," for j in range(index_rank)]
        args += [f"input_stride{i}," for i in range(inp_rank)]
        for i in range(indices_len):
            args += [f"indices{i}_stride{j}," for j in range(index_rank)]
        args += [f"out_stride{i}," for i in range(index_rank + inp_rank - indices_len)]
        args += [
            "M,",
            "N,",
            "BLOCK_SIZE0: tl.constexpr,",
            "BLOCK_SIZE1: tl.constexpr,",
            "INT64_OFFSET: tl.constexpr,",
            "GRID_Y_MAX: tl.constexpr = 255,",
        ]
        code.writelines(args)
    code.writeline("):")

    with code.indent():
        code.writeline("pid0 = tl.program_id(axis=0)")
        code.writeline("pid1 = tl.program_id(axis=1)")
        # Fold the N-direction grid into the M direction: keep grid.y within the
        # hardware limit (GRID_Y_MAX) by iterating y_rounds along pid0.
        code.writeline("y_blocks_total = (N + BLOCK_SIZE1 - 1) // BLOCK_SIZE1")
        code.writeline("y_rounds = (y_blocks_total + GRID_Y_MAX - 1) // GRID_Y_MAX")
        code.writeline("row_block = pid0 // y_rounds")
        code.writeline("y_round = pid0 - row_block * y_rounds")
        code.writeline("pid1 = pid1 + y_round * GRID_Y_MAX")
        code.writeline(
            "offset0 = row_block * BLOCK_SIZE0 + tl.arange(0, BLOCK_SIZE0)[:, None]"
        )
        if inp_rank == indices_len:
            code.writeline("offset1 = pid1 * 1 + tl.arange(0, 1)[None, :]")
        else:
            code.writeline(
                "offset1 = pid1 * BLOCK_SIZE1 + tl.arange(0, BLOCK_SIZE1)[None, :]"
            )
        code.newline()
        code.writeline("cur_idx = offset0")
        for i in range(index_rank - 1, -1, -1):
            code.writeline(f"indices_idx{i} = cur_idx % indices0_shape{i}")
            code.writeline(f"cur_idx = cur_idx // indices0_shape{i}")
        code.newline()
        code.writeline("cur_idx = offset1")
        for i in range(inp_rank - 1, indices_len - 1, -1):
            code.writeline(f"input_idx{i} = cur_idx % input_shape{i}")
            code.writeline(f"cur_idx = cur_idx // input_shape{i}")
        code.newline()
        code.writeline("mask0 = offset0 < M")
        for i in range(indices_len):
            if index_rank == 0:
                # A 0-d index tensor holds exactly one element, so every lane
                # loads element 0: no stride term and no per-lane mask (the
                # value is a scalar and broadcasts against offset0).
                code.writeline(f"cur_index{i} = tl.load(indices{i}_ptr)")
            else:
                comp = [
                    f"indices_idx{j} * indices{i}_stride{j}" for j in range(index_rank)
                ]
                code.writeline(
                    f"cur_index{i} = tl.load("
                    f"indices{i}_ptr + {' + '.join(comp)}, mask=mask0, other=0)"
                )
        code.newline()
        # ATen semantics: a negative index counts from the end of its dimension
        # (x[-1] is the last element). Normalize before the validity mask, or a
        # negative index would simply be dropped and `out` -- allocated with
        # torch.empty -- would keep uninitialized data (seen as garbage logprob
        # values in the MTP path).
        for i in range(indices_len):
            code.writeline(
                f"cur_index{i} = tl.where(cur_index{i} < 0, "
                f"cur_index{i} + input_shape{i}, cur_index{i})"
            )
        code.newline()
        # The offset product overflows int32 once a tensor spans more than
        # INT32_MAX elements (issue #4153); widen the loaded index before the
        # multiply in that case only.
        code.writeline("if INT64_OFFSET:")
        with code.indent():
            for i in range(indices_len):
                code.writeline(f"cur_index{i} = cur_index{i}.to(tl.int64)")
        code.newline()
        index_mask = [
            f"(cur_index{i} >= 0) & (cur_index{i} < input_shape{i})"
            for i in range(indices_len)
        ]
        code.writeline(f"index_mask = {' & '.join(index_mask)}")
        code.writeline("mask1 = offset1 < N")
        code.writeline("mask = index_mask & mask0 & mask1")
        code.newline()
        # GCU hardware validates addresses at instruction issue time, before the
        # mask is applied. Clamp each gathered index to the valid range so that
        # out-of-bounds/negative user indices cannot form invalid addresses
        # (they are still masked out via index_mask). cur_index has shape
        # (BLOCK_SIZE0, 1), so this is one op per M row, not per element.
        for i in range(indices_len):
            code.writeline(
                f"safe_index{i} = tl.where(cur_index{i} >= 0, "
                f"tl.minimum(cur_index{i}, input_shape{i} - 1), 0)"
            )
        comp = [f"safe_index{i} * input_stride{i}" for i in range(indices_len)]
        comp += [
            f"input_idx{i} * input_stride{i}" for i in range(indices_len, inp_rank)
        ]
        code.writeline(f"input_offset = {' + '.join(comp)}")
        comp = [f"indices_idx{i} * out_stride{i}" for i in range(index_rank)]
        comp += [
            f"input_idx{indices_len + i} * out_stride{index_rank + i}"
            for i in range(inp_rank - indices_len)
        ]
        code.writeline(f"out_offset = {' + '.join(comp)}")
        code.newline()
        code.writeline("cur_value = tl.load(input_ptr + input_offset, mask=mask)")
        code.writeline("tl.store(out_ptr + out_offset, cur_value, mask=mask)")

    code.newline()
    code.newline()
    return code


def generate_index_rowcopy_kernel(
    inp_rank, indices_len, index_rank, kernel_name: str, code: IndentedBuffer
):
    """Fast path for "leading advanced index + wide contiguous tail" gathers.

    GCU measured behavior: a 2D (BLOCK_SIZE0, BLOCK_SIZE1) DSM tile whose rows
    start at loaded (per-row dynamic) bases is ~10-30x slower than an affine
    contiguous span, because DSM bulk transfers only kick in when each row is a
    contiguous run at a *scalar* base. When the indexed dims are leading and the
    remaining (tail) dims are memory-contiguous in both input and output, the
    gather reduces to M row-copies of N contiguous elements: launch one CTA per
    (row, tail-chunk), load the per-dimension indices as *scalars*, clamp them
    for address safety, and issue a single wide DSM copy per CTA.
    """
    code.writeline("@libentry()")
    code.writeline("@triton.jit")
    code.writeline(f"def {kernel_name}(")
    with code.indent():
        args = ["input_ptr,"]
        args += [f"indices{i}_ptr," for i in range(indices_len)]
        args += ["out_ptr,"]
        args += [f"input_shape{i}," for i in range(indices_len)]
        args += ["M,", "N,"]
        args += [f"input_stride{i}," for i in range(indices_len)]
        args += [f"indices0_shape{j}," for j in range(index_rank)]
        for i in range(indices_len):
            args += [f"indices{i}_stride{j}," for j in range(index_rank)]
        args += [
            "BLOCK_SIZE1: tl.constexpr,",
            "INT64_OFFSET: tl.constexpr,",
            "GRID_Y_MAX: tl.constexpr = 255,",
        ]
        code.writelines(args)
    code.writeline("):")

    with code.indent():
        code.writeline("pid0 = tl.program_id(axis=0)")
        code.writeline("pid1 = tl.program_id(axis=1)")
        # Fold the N-direction chunk grid into the M direction (same pattern as
        # the general kernel): keep grid.y within GRID_Y_MAX by iterating
        # y_rounds along pid0.
        code.writeline("y_blocks_total = (N + BLOCK_SIZE1 - 1) // BLOCK_SIZE1")
        code.writeline("y_rounds = (y_blocks_total + GRID_Y_MAX - 1) // GRID_Y_MAX")
        code.writeline("row = pid0 // y_rounds")
        code.writeline("y_round = pid0 - row * y_rounds")
        code.writeline("pid1 = pid1 + y_round * GRID_Y_MAX")
        # row is the flat index over the (broadcast) index block; decompose it
        # back to block coordinates so every index tensor (even strided ones
        # produced by broadcast_tensors) is addressed with its own strides.
        code.writeline("cur = row")
        for j in range(index_rank - 1, -1, -1):
            code.writeline(f"coord{j} = cur % indices0_shape{j}")
            code.writeline(f"cur = cur // indices0_shape{j}")
        code.newline()
        # One scalar index value per gather row. Clamping keeps the addresses
        # valid: GCU validates addresses before the store mask is applied, so
        # an out-of-range user index must not form an invalid pointer.
        code.writeline("row_base = input_ptr")
        for i in range(indices_len):
            if index_rank == 0:
                # 0-d index tensor: the single element is the whole index.
                src = f"indices{i}_ptr"
            else:
                comp = [f"coord{j} * indices{i}_stride{j}" for j in range(index_rank)]
                src = f"indices{i}_ptr + {' + '.join(comp)}"
            code.writeline(f"idxval{i} = tl.load({src})")
            # ATen semantics: negative indices count from the end of the dim.
            code.writeline(
                f"idxval{i} = tl.where(idxval{i} < 0, "
                f"idxval{i} + input_shape{i}, idxval{i})"
            )
            # Clamping keeps the addresses valid for out-of-range values; GCU
            # validates addresses before the store mask is applied.
            code.writeline(
                f"idxval{i} = tl.where(idxval{i} >= 0, "
                f"tl.minimum(idxval{i}, input_shape{i} - 1), 0)"
            )
            code.writeline("if INT64_OFFSET:")
            with code.indent():
                code.writeline(f"idxval{i} = idxval{i}.to(tl.int64)")
            code.writeline(f"row_base = row_base + idxval{i} * input_stride{i}")
        code.writeline("out_base = out_ptr + row * N")
        code.writeline("n = pid1 * BLOCK_SIZE1 + tl.arange(0, BLOCK_SIZE1)[None, :]")
        code.writeline("mask1 = n < N")
        code.writeline("cur_value = tl.load(row_base + n, mask=mask1)")
        code.writeline("tl.store(out_base + n, cur_value, mask=mask1)")

    code.newline()
    code.newline()
    return code


def generate_index_wrapper(
    inp_rank,
    indices_len,
    index_rank,
    wrapper_name: str,
    kernel_name: str,
    code: IndentedBuffer,
):
    code.writeline(f"def {wrapper_name}(input, indices, out):")
    with code.indent():
        code.writeline("input_shape = input.shape")
        code.writeline("input_stride = input.stride()")
        for i in range(indices_len):
            code.writeline(f"indices{i}_shape = indices[{i}].shape")
            code.writeline(f"indices{i}_stride = indices[{i}].stride()")
        code.writeline("out_shape = out.shape")
        code.writeline("out_stride = out.stride()")
        code.writeline("M = indices[0].numel()")
        code.writeline(f"N = volume(input_shape[{indices_len}: ])")
        code.newline()
        # Widen the index arithmetic only when an element range can exceed
        # int32; the common case keeps the cheaper int32 address math. The
        # storage size is a conservative bound on every offset the kernel can
        # form (all offsets start at the tensor's data_ptr), and costs one C
        # call per tensor instead of a per-dimension stride walk.
        terms = ["input", "out"] + [f"indices[{i}]" for i in range(indices_len)]
        cond = " or ".join(
            f"{t}.untyped_storage().nbytes() > {2**31 - 1}" for t in terms
        )
        code.writeline(f"_int64_offset = {cond}")
        # Row-copy fast path: applies when the indexed dims are leading and the
        # tail (dims indices_len..) is a contiguous span in both input and the
        # freshly allocated output, i.e. the gather is M row-copies of N
        # contiguous elements. Measured 10-30x faster than the general 2D tile
        # gather on GCU (see generate_index_rowcopy_kernel docstring).
        code.writeline(f"_rc_ok = {indices_len} < {inp_rank}")
        code.writeline("_v = 1")
        code.writeline(f"for _d in range({inp_rank} - 1, {indices_len} - 1, -1):")
        with code.indent():
            code.writeline("_rc_ok = _rc_ok and input_stride[_d] == _v")
            code.writeline("_v = _v * input_shape[_d]")
        code.writeline("_rc_vol = 1")
        code.writeline("for _s in out_shape:")
        with code.indent():
            code.writeline("_rc_vol = _rc_vol * _s")
        code.writeline(
            "_rc_ok = _rc_ok and (_rc_vol == M * N) and (N >= 64) and (M >= 1)"
        )
        code.writeline("if _rc_ok:")
        with code.indent():
            code.writeline(
                f"_RC_B1 = min(triton.next_power_of_2(max(N, 1)), "
                f"32768, {128 * 1024} // max(input.element_size(), 1))"
            )
            code.writeline("_yblk = triton.cdiv(N, _RC_B1)")
            code.writeline("_yr = triton.cdiv(_yblk, 255)")
            code.writeline("if M * _yr <= 65535:")
            with code.indent():
                code.writeline("_rc_grid = (M * _yr, min(255, _yblk))")
                code.writeline("_index_rowcopy_jit_function[_rc_grid](")
                with code.indent():
                    args = ["input,"]
                    args += [f"indices[{i}]," for i in range(indices_len)]
                    args += ["out,"]
                    args += [f"input_shape[{i}]," for i in range(indices_len)]
                    args += ["M,", "N,"]
                    args += [f"input_stride[{i}]," for i in range(indices_len)]
                    args += [f"indices0_shape[{j}]," for j in range(index_rank)]
                    for i in range(indices_len):
                        args += [f"indices{i}_stride[{j}]," for j in range(index_rank)]
                    args += ["BLOCK_SIZE1=_RC_B1,"]
                    args += ["INT64_OFFSET=_int64_offset,"]
                    args += ["num_warps=8,"]
                    code.writelines(args)
                code.writeline(")")
                code.writeline("return input")
        code.newline()
        # GCU400 measured (GATHER kernel; differs from index_put's scatter):
        # - BLOCK_SIZE1 hugs the sliced width N, capped at
        #   GCU_INDEX_MAX_BLOCK_N (256): wider rows (>=512 lanes) lower the
        #   gather mask through the ld.lld-broken si8 cvt intrinsic (P03
        #   family) and fail to link. Wide-slice cases blow the DSM budget
        #   with larger tiles anyway.
        # - BLOCK_SIZE0 targets ~128 CTAs along M (measured sweet spot: 1D
        #   full-gather keeps improving up to grid.x~128; tiny M stays at a
        #   floor of 8 lanes per CTA), then is clamped by the DSM tile budget
        #   (b0*b1 <= ~16K elements measured safe).
        # - BLOCK_SIZE0 is only enlarged beyond the above when the M grid
        #   (incl. y_rounds folding) approaches the hardware limit 65535, to
        #   avoid launch failure on huge gather volumes.
        code.writeline(
            "_BLOCK_SIZE1 = min(triton.next_power_of_2(max(N, 1)), "
            f"{GCU_INDEX_MAX_BLOCK_N})"
        )
        code.writeline("_y_rounds = triton.cdiv(triton.cdiv(N, _BLOCK_SIZE1), 255)")
        code.writeline(
            "_BLOCK_SIZE0 = max(8, min(triton.next_power_of_2("
            "triton.cdiv(M, 128)), 512))"
        )
        code.writeline(
            "_BLOCK_SIZE0 = min(_BLOCK_SIZE0, " "16384 // max(_BLOCK_SIZE1, 1))"
        )
        code.writeline(
            "_BLOCK_SIZE0 = max(_BLOCK_SIZE0, triton.next_power_of_2("
            "triton.cdiv(M * max(_y_rounds, 1), 60000)))"
        )
        if index_rank == 0:
            # A 0-d index selects one element, so there is exactly one gather
            # row; BLOCK_SIZE0 must stay 1 to match the (1, BLOCK_SIZE1) shape
            # of the broadcast offsets and masks.
            code.writeline("_BLOCK_SIZE0 = 1")
        code.newline()
        code.writeline("grid = lambda meta: (")
        with code.indent():
            code.writeline(
                "triton.cdiv(M, meta['BLOCK_SIZE0']) "
                "* triton.cdiv(triton.cdiv(N, meta['BLOCK_SIZE1']), meta['GRID_Y_MAX']), "
            )
            code.writeline(
                "min(meta['GRID_Y_MAX'], triton.cdiv(N, meta['BLOCK_SIZE1'])), "
            )
        code.writeline(")")
        code.newline()
        code.writeline(f"{kernel_name}[grid](")
        with code.indent():
            args = ["input,"]
            args += [f"indices[{i}]," for i in range(indices_len)]
            args += ["out,"]
            args += [f"input_shape[{i}]," for i in range(inp_rank)]
            for i in range(indices_len):
                args += [f"indices{i}_shape[{j}]," for j in range(index_rank)]
            args += [f"input_stride[{i}]," for i in range(inp_rank)]
            for i in range(indices_len):
                args += [f"indices{i}_stride[{j}]," for j in range(index_rank)]
            args += [
                f"out_stride[{i}]," for i in range(index_rank + inp_rank - indices_len)
            ]
            args += ["M,", "N,"]
            args += ["BLOCK_SIZE0=_BLOCK_SIZE0,", "BLOCK_SIZE1=_BLOCK_SIZE1,"]
            args += ["INT64_OFFSET=_int64_offset,"]
            args += ["num_warps=4,"]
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
    inp_rank = inputs[0].ndim
    tensor_indices = [idx for idx in inputs[1] if idx is not None]
    indices_len = len(tensor_indices)
    if indices_len == 0:
        raise ValueError("At least one non-None index tensor is required")
    index_rank = tensor_indices[0].ndim
    code = generate_imports(code)
    code.newline()
    generate_index_kernel(inp_rank, indices_len, index_rank, kernel_name, code)
    generate_index_rowcopy_kernel(
        inp_rank,
        indices_len,
        index_rank,
        "_index_rowcopy_jit_function",
        code,
    )
    generate_index_wrapper(
        inp_rank, indices_len, index_rank, wrapper_name, kernel_name, code
    )
    return code


class IndexFunction:
    def __init__(self):
        self.pid = os.getpid()
        self.overloads: Mapping[str, Callable] = {}

    def __call__(self, *args, **kwargs):
        inp, tensor_indices, out = args
        full_args = (inp, tensor_indices)

        key = self.arg_key(*full_args)
        if key in self.overloads:
            overload = self.overloads[key]
        else:
            code = IndentedBuffer()
            code = generate_code(
                full_args,
                "_index_wrapper",
                "_index_jit_function",
                code,
            )

            file_name = f"index_gcu400_{key}.py"
            file_path = code_cache_dir() / file_name
            write_atomic(file_path, code.getvalue())

            spec = importlib.util.spec_from_file_location(
                f"_gen_module_gcu400_rank_{key}",
                file_path,
            )

            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            overload = getattr(m, "_index_wrapper")
            self.overloads[key] = overload

        return overload(*args)

    def arg_key(self, *args, **kwargs):
        inp, tensor_indices = args[0], args[1]
        inp_rank = inp.ndim
        indices_len = len(tensor_indices)
        if indices_len == 0:
            index_rank = 0
        else:
            index_rank = tensor_indices[0].ndim
        return f"inp_rank_{inp_rank}_indices_len_{indices_len}_index_rank_{index_rank}"


_index_func = IndexFunction()


def _index_forward(inp, indices):
    original_indices = list(indices)
    indices = list(indices)

    if not indices:
        raise ValueError("at least one index must be provided")

    indices = [
        (
            index.to(inp.device)
            if index is not None and index.device != inp.device
            else index
        )
        for index in indices
    ]

    processed_indices = []
    for i, index_t in enumerate(indices):
        if index_t is not None:
            if index_t.dtype in [torch.int8, torch.bool]:
                nonzero = index_t.nonzero()
                k = len(processed_indices)
                if k + index_t.ndim > inp.ndim:
                    raise IndexError(
                        f"too many indices for tensor of dimension {inp.ndim}"
                    )
                for j in range(index_t.ndim):
                    if index_t.shape[j] != inp.shape[k + j]:
                        raise IndexError(
                            f"The shape of the mask {index_t.shape} at index {i} "
                            f"does not match the shape of the indexed tensor {inp.shape} at index {k + j}"
                        )
                for j in range(index_t.ndim):
                    processed_indices.append(nonzero.select(1, j))
            elif index_t.dtype in [torch.long, torch.int, torch.int32, torch.int64]:
                processed_indices.append(index_t)
            else:
                raise TypeError(
                    "tensors used as indices must be long, int, byte or bool tensors"
                )
        else:
            processed_indices.append(None)

    indices = processed_indices

    if len(indices) > inp.ndim:
        raise IndexError(
            f"too many indices for tensor of dimension {inp.ndim} (got {len(indices)})"
        )

    has_any_tensor = any(idx is not None for idx in indices)
    starts_with_none = indices[0] is None if indices else False

    tensor_indices = [idx for idx in indices if idx is not None]
    if tensor_indices:
        if len(tensor_indices) > 1:
            tensor_indices = list(torch.broadcast_tensors(*tensor_indices))
        tensor_idx = 0
        for i in range(len(indices)):
            if indices[i] is not None:
                indices[i] = tensor_indices[tensor_idx]
                tensor_idx += 1

    while len(indices) < inp.ndim:
        indices.append(None)

    state = 0
    has_contiguous_subspace = False
    for idx_item in indices:
        if state == 0:
            if idx_item is not None:
                state = 1
        elif state == 1:
            if idx_item is None:
                state = 2
        else:
            if idx_item is not None:
                break
    else:
        has_contiguous_subspace = True

    need_post_process = False
    first_tensor_dim = None
    if not has_contiguous_subspace or (starts_with_none and has_any_tensor):
        dims = []
        transposed_indices = []
        for i, idx_item in enumerate(indices):
            if idx_item is not None:
                dims.append(i)
                transposed_indices.append(idx_item)
        for i, idx_item in enumerate(indices):
            if idx_item is None:
                dims.append(i)
                transposed_indices.append(idx_item)
        inp = inp.permute(dims)
        indices = transposed_indices

        if starts_with_none and has_any_tensor and has_contiguous_subspace:
            need_post_process = True
            for i, idx in enumerate(original_indices):
                if idx is not None:
                    first_tensor_dim = i
                    break

    before_shape = []
    after_shape = []
    replacement_shape = []

    for dim, idx_item in enumerate(indices):
        if idx_item is None:
            if replacement_shape:
                after_shape.append(inp.shape[dim])
            else:
                before_shape.append(inp.shape[dim])
        else:
            if not replacement_shape:
                replacement_shape = list(idx_item.shape)

    out_shape = before_shape + replacement_shape + after_shape

    out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)

    if inp.numel() == 0:
        return out.contiguous()

    tensor_indices = [idx for idx in indices if idx is not None]
    if not tensor_indices:
        return inp.view(*out_shape).contiguous()

    _index_func(inp, tensor_indices, out)

    if need_post_process:
        index_rank = tensor_indices[0].ndim
        pre_dims = list(range(index_rank, index_rank + first_tensor_dim))
        broadcast_dims = list(range(index_rank))
        post_dims = list(range(index_rank + first_tensor_dim, out.ndim))
        new_order = pre_dims + broadcast_dims + post_dims
        out = out.permute(new_order)
        result = torch.empty(out.shape, dtype=out.dtype, device=out.device)
        result.copy_(out)
        out = result

    return out.contiguous()


def index_backward(grad_output, indices, input_size):
    logger.debug("GEMS_ENFLAME_GCU400 INDEX_BACKWARD")
    from .index_put import index_put_

    compute_dtype = (
        torch.float32
        if grad_output.dtype in (torch.float16, torch.bfloat16)
        else grad_output.dtype
    )
    inp = torch.zeros(input_size, dtype=compute_dtype, device=grad_output.device)
    out = index_put_(inp, list(indices), grad_output.to(compute_dtype), accumulate=True)
    return out.to(grad_output.dtype)


class IndexOpFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, indices):
        ctx.indices = list(indices)
        ctx.input_size = tuple(inp.shape)
        return _index_forward(inp, indices)

    @staticmethod
    def backward(ctx, grad_output):
        return (
            index_backward(grad_output, ctx.indices, ctx.input_size),
            None,
        )


def _fast_index_1d(inp, idx):
    if inp.ndim < 1 or inp.is_complex():
        return None
    if idx.dtype not in (torch.int64, torch.int32) or idx.ndim != 1:
        return None
    if inp.device != idx.device:
        return None
    if not (inp.is_contiguous() and idx.is_contiguous()):
        return None
    if (inp.data_ptr() & 15) or (idx.data_ptr() & 15):
        return None
    M = idx.numel()
    out = torch.empty((M,) + tuple(inp.shape[1:]), dtype=inp.dtype, device=inp.device)
    numel = inp.numel()
    if M == 0 or numel == 0:
        return out
    sub = inp.shape[0]
    inner = numel // sub
    if inner == 0:
        return out
    stride0 = inp.stride(0)
    block_c = _gather_block_c(inner)
    block_i = _gather_block_i(M, block_c)
    grid = (
        _cdiv(M, block_i),
        min(_cdiv(inner, block_c), 255),
    )
    _launch_cached(
        _gather_kernel,
        grid,
        (
            inp,
            out,
            out,
            idx,
            idx,
            idx,
            idx,
            M,
            inner,
            stride0,
            0,
            0,
            0,
            sub,
            1,
            1,
            1,
        ),
        ("N_IDX", "ZERO_SELF", "I32_ADDR", "BLOCK_I", "BLOCK_C"),
        (
            1,
            False,
            _gather_i32_addr((sub - 1) * stride0 + inner, M * inner),
            block_i,
            block_c,
        ),
        _LAUNCH_NW1 if _gather_num_warps(block_i, block_c) == 1 else _LAUNCH_NW4,
        key=(
            inp.dtype,
            idx.dtype,
            M,
            inner,
            stride0,
            sub,
            block_c,
            block_i,
        ),
    )
    return out


def index(inp, indices):
    logger.debug("GEMS_ENFLAME_GCU400 INDEX")
    grad_needed = (
        torch.is_grad_enabled() and isinstance(inp, torch.Tensor) and inp.requires_grad
    )
    if not grad_needed:
        if isinstance(indices, (list, tuple)) and len(indices) == 1:
            fast_out = _fast_index_1d(inp, indices[0])
            if fast_out is not None:
                return fast_out
        return _index_forward(inp, indices)
    return IndexOpFunction.apply(inp, list(indices))


# ============================================================================
# aten::index native bridge (torch_gcu topsatenIndex broadcast defect)
# ============================================================================
#
# torch_gcu's native ``aten::index`` (topsatenIndex) hard-aborts the whole
# process (CHECK terminate, not an exception) when the tensor indices need
# broadcasting: the internal index expansion runs ``op_aten_repeat`` with a
# dtype-mismatched output and dies in ``op_aten_repeat_base.h`` /
# ``gcu_utils.cpp`` (TOPSATEN_STATUS_BAD_PARAM -> "Check failed: 0").  Any
# caller of ``torch.ops.aten.index`` on GCU tensors -- in particular the
# reference arm of the accuracy tests -- is killed before the FlagGems
# candidate even runs.  Probes (fp32/int64, leading/non-leading, bool masks,
# empty, k=0): every non-broadcast pattern works natively; only
# shape-differing multi-index calls abort; handing the SAME native kernel
# pre-broadcast same-shape index views computes correctly.
#
# This bridge therefore registers ``index.Tensor`` on the device dispatch key
# (allow_override, cholesky/values_copy conventions): it pre-broadcasts the
# indices with ``torch.broadcast_tensors`` -- a metadata-only view expansion,
# semantically identical per aten::index broadcast rules -- and delegates to
# the native kernel captured at import time via ``torch.library.get_kernel``
# (``call_boxed`` bypasses the dispatcher, so it can never re-enter this
# shim).  Non-broadcast calls are delegated unchanged, so the reference arm
# keeps its native GCU semantics and never routes through FlagGems code.
#
# The captured handle and the Library live on a ``torch``-attached state
# because this module is imported under several names at once (gcu400.ops...,
# _enflame.gcu400..., flag_gems.runtime.backend...); a plain module global
# would be duplicated per alias and re-capture after registration would
# capture this shim itself, recursing forever.

_INDEX_BRIDGE_FLAG = "_flag_gems_gcu400_index_native_bridge"


def _index_needs_prebroadcast(indices):
    tensor_indices = [t for t in indices if t is not None]
    if len(tensor_indices) < 2:
        return False
    first = tensor_indices[0].shape
    return any(t.shape != first for t in tensor_indices[1:])
