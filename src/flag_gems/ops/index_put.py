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
import math
import os
from typing import Any, Callable, List, Mapping, Tuple

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops.cat import cat
from flag_gems.ops.cumsum import cumsum
from flag_gems.ops.index_fill import index_fill
from flag_gems.ops.index_select import index_select
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer, write_atomic

logger = logging.getLogger(__name__)


def get_max_rank_shape(indices: List[torch.Tensor]) -> List[int]:
    # Filter out None values (basic indexing markers)
    tensor_indices = [idx for idx in indices if idx is not None]
    if len(tensor_indices) == 0:
        return []
    max_rank = max([len(index.shape) for index in tensor_indices])
    shape = [0 for _ in range(max_rank)]
    for i in range(max_rank):
        max_num = 0
        for index in tensor_indices:
            axis = len(index.shape) - 1 - i
            if axis >= 0:
                max_num = max(max_num, index.shape[axis])
        shape[max_rank - 1 - i] = max_num
    return shape


def broadcast_indices(indices, target_shape):
    for i, index in enumerate(indices):
        if index is not None and tuple(index.shape) != tuple(target_shape):
            indices[i] = torch.broadcast_to(index, target_shape)


def generate_imports(code: IndentedBuffer) -> IndentedBuffer:
    code.writeline("import triton")
    code.writeline("import triton.language as tl")
    code.newline()
    code.writeline("from flag_gems.utils import libentry")
    code.writeline("from flag_gems import runtime")
    code.writeline("from flag_gems.utils.shape_utils import volume")
    code.writeline("from flag_gems.utils import triton_lang_extension as ext")

    code.newline()
    code.newline()
    return code


def _use_xpu_1d_index_put():
    from flag_gems import runtime

    return runtime.device.vendor_name == "kunlunxin"


def _generate_index_put_kernel_xpu(
    inp_rank, indices_len, index_rank, kernel_name, code
):
    """1-D kernel variant for the Kunlunxin XPU backend.

    The 2-D (BLOCK_SIZE0, BLOCK_SIZE1) masked loads/stores used by the generic
    template are miscompiled on XPU (mixed-mask loads return garbage and 2-D
    masked stores drop lanes).  Emit 1-D lanes instead: a flat rank matches the
    index tensor one program tile per BLOCK_SIZE0 update entries, while a row
    update processes one index entry across a 1-D slice tile.  Accumulate uses
    a separate kernel that serializes updates per slice tile, because float
    atomics drop updates when programs contend on the same address.
    """
    flat = inp_rank == indices_len
    non_specialize = ["M", "N"]
    non_specialize += [f"input_shape{i}" for i in range(inp_rank)]
    non_specialize += [
        f"indices{i}_shape{j}" for i in range(indices_len) for j in range(index_rank)
    ]

    def emit_header(name):
        code.writeline("@libentry()")
        code.writeline(f"@triton.jit(do_not_specialize={non_specialize})")
        code.writeline(f"def {name}(")
        with code.indent():
            args = ["input_ptr,"]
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
            args += [
                "M,",
                "N,",
                "IS_ACCUMULATE: tl.constexpr,",
                "BLOCK_SIZE0: tl.constexpr = 2,",
                "BLOCK_SIZE1: tl.constexpr = 2048,",
            ]
            code.writelines(args)
        code.writeline("):")

    def emit_index_decode(source):
        code.writeline(f"cur_idx = {source}")
        for j in range(index_rank - 1, -1, -1):
            code.writeline(f"indices_idx{j} = cur_idx % indices0_shape{j}")
            code.writeline(f"cur_idx = cur_idx // indices0_shape{j}")

    def emit_index_loads():
        for i in range(indices_len):
            comp = " + ".join(
                f"indices_idx{j} * indices{i}_stride{j}" for j in range(index_rank)
            )
            code.writeline(
                f"cur_index{i} = tl.load(indices{i}_ptr + {comp}).to(tl.int64)"
            )
            code.writeline(
                f"cur_index{i} = tl.where(cur_index{i} < 0, "
                f"cur_index{i} + input_shape{i}, cur_index{i})"
            )
        index_mask = " & ".join(
            f"(cur_index{i} >= 0) & (cur_index{i} < input_shape{i})"
            for i in range(indices_len)
        )
        code.writeline(f"index_mask = {index_mask}")

    def emit_slice_decode():
        code.writeline("cur_idx1 = offset1")
        for i in range(inp_rank - 1, indices_len - 1, -1):
            code.writeline(f"input_idx{i} = cur_idx1 % input_shape{i}")
            code.writeline(f"cur_idx1 = cur_idx1 // input_shape{i}")

    def emit_values_and_store(is_accumulate):
        comp = [f"indices_idx{i} * values_stride{i}" for i in range(index_rank)]
        comp += [
            f"input_idx{indices_len + i} * values_stride{index_rank + i}"
            for i in range(inp_rank - indices_len)
        ]
        code.writeline(f"values_offset = {' + '.join(comp)}")
        code.writeline("cur_value = tl.load(values_ptr + values_offset)")
        comp = [f"cur_index{i} * input_stride{i}" for i in range(indices_len)]
        comp += [
            f"input_idx{i} * input_stride{i}" for i in range(indices_len, inp_rank)
        ]
        code.writeline(f"input_offset = {' + '.join(comp)}")
        if is_accumulate:
            code.writeline(
                "tl.atomic_add(input_ptr + input_offset, cur_value, mask=mask)"
            )
        else:
            code.writeline("tl.store(input_ptr + input_offset, cur_value, mask=mask)")

    # Non-accumulate kernel.
    emit_header(kernel_name)
    with code.indent():
        if flat:
            code.writeline("lane = tl.arange(0, BLOCK_SIZE0).to(tl.int64)")
            code.writeline("num_tiles = tl.cdiv(M, BLOCK_SIZE0)")
            code.writeline(
                "for tile in range(ext.program_id(axis=0), num_tiles, "
                "ext.num_programs(axis=0)):"
            )
            with code.indent():
                code.writeline("offset0 = tile.to(tl.int64) * BLOCK_SIZE0 + lane")
                code.writeline("mask0 = offset0 < M")
                code.writeline("safe_idx = tl.where(mask0, offset0, 0)")
                emit_index_decode("safe_idx")
                emit_index_loads()
                code.writeline("mask = index_mask & mask0")
                emit_values_and_store(False)
        else:
            code.writeline("lane = tl.arange(0, BLOCK_SIZE1).to(tl.int64)")
            code.writeline("num_n_tiles = tl.cdiv(N, BLOCK_SIZE1)")
            code.writeline("num_tiles = M * num_n_tiles")
            code.writeline(
                "for tile in range(ext.program_id(axis=0), num_tiles, "
                "ext.num_programs(axis=0)):"
            )
            with code.indent():
                code.writeline("offset0 = (tile // num_n_tiles).to(tl.int64)")
                code.writeline("pid1 = tile % num_n_tiles")
                code.writeline("offset1 = pid1.to(tl.int64) * BLOCK_SIZE1 + lane")
                code.writeline("mask1 = offset1 < N")
                emit_index_decode("offset0")
                emit_index_loads()
                emit_slice_decode()
                code.writeline("mask = index_mask & mask1")
                emit_values_and_store(False)
    code.newline()
    code.newline()

    # Accumulate kernel.
    acc_name = f"{kernel_name}_acc"
    emit_header(acc_name)
    with code.indent():
        if flat:
            code.writeline("lane = tl.arange(0, BLOCK_SIZE0).to(tl.int64)")
            code.writeline("num_tiles = tl.cdiv(M, BLOCK_SIZE0)")
            code.writeline(
                "for tile in range(ext.program_id(axis=0), num_tiles, "
                "ext.num_programs(axis=0)):"
            )
            with code.indent():
                code.writeline("offset0 = tile.to(tl.int64) * BLOCK_SIZE0 + lane")
                code.writeline("mask0 = offset0 < M")
                code.writeline("safe_idx = tl.where(mask0, offset0, 0)")
                emit_index_decode("safe_idx")
                emit_index_loads()
                # Keep the atomic predicate as a single comparison; masks
                # combined with ``&`` are mis-lowered for atomic_add on XPU.
                # Invalid lanes add zero to element 0 instead.
                comp = [f"indices_idx{i} * values_stride{i}" for i in range(index_rank)]
                code.writeline(f"values_offset = {' + '.join(comp)}")
                code.writeline(
                    "cur_value = tl.load(values_ptr + values_offset).to("
                    "input_ptr.dtype.element_ty)"
                )
                code.writeline(
                    "cur_value = cur_value * index_mask.to("
                    "input_ptr.dtype.element_ty)"
                )
                comp = [f"cur_index{i} * input_stride{i}" for i in range(indices_len)]
                code.writeline(f"input_offset = {' + '.join(comp)}")
                code.writeline("input_offset = input_offset * index_mask.to(tl.int64)")
                code.writeline(
                    "tl.atomic_add(input_ptr + input_offset, cur_value, mask=mask0)"
                )
        else:
            code.writeline("lane = tl.arange(0, BLOCK_SIZE1).to(tl.int64)")
            code.writeline("num_n_tiles = tl.cdiv(N, BLOCK_SIZE1)")
            code.writeline("pid = ext.program_id(axis=0)")
            code.writeline("num_progs = ext.num_programs(axis=0)")
            code.writeline(
                "n_owned = tl.cdiv(tl.maximum(num_n_tiles - pid, 0), num_progs)"
            )
            code.writeline("for step in range(0, n_owned * M):")
            with code.indent():
                code.writeline("ntile = pid + (step // M).to(tl.int64) * num_progs")
                code.writeline("k = step % M")
                code.writeline("offset1 = ntile.to(tl.int64) * BLOCK_SIZE1 + lane")
                code.writeline("mask1 = offset1 < N")
                emit_slice_decode()
                code.writeline("offset0 = k.to(tl.int64)")
                emit_index_decode("offset0")
                emit_index_loads()
                comp = [f"indices_idx{i} * values_stride{i}" for i in range(index_rank)]
                comp += [
                    f"input_idx{indices_len + i} * values_stride{index_rank + i}"
                    for i in range(inp_rank - indices_len)
                ]
                code.writeline(f"values_offset = {' + '.join(comp)}")
                code.writeline(
                    "cur_value = tl.load(values_ptr + values_offset).to("
                    "input_ptr.dtype.element_ty)"
                )
                code.writeline(
                    "cur_value = cur_value * index_mask.to("
                    "input_ptr.dtype.element_ty)"
                )
                comp = [f"cur_index{i} * input_stride{i}" for i in range(indices_len)]
                comp += [
                    f"input_idx{i} * input_stride{i}"
                    for i in range(indices_len, inp_rank)
                ]
                code.writeline(f"input_offset = {' + '.join(comp)}")
                code.writeline("input_offset = input_offset * index_mask.to(tl.int64)")
                code.writeline(
                    "tl.atomic_add(input_ptr + input_offset, cur_value, mask=mask1)"
                )
    code.newline()
    code.newline()
    return code


def generate_index_put_kernel(
    inp_rank, indices_len, index_rank, kernel_name: str, code: IndentedBuffer
):
    if _use_xpu_1d_index_put():
        return _generate_index_put_kernel_xpu(
            inp_rank, indices_len, index_rank, kernel_name, code
        )
    code.writeline("@libentry()")
    # Keep every size-like argument a runtime value. triton specializes an
    # integer argument whose value is 1 into a compile-time constant, and these
    # sizes are used both in masks and in the div/mod chains that decompose the
    # offsets. When the index tensor holds a single element, `indices0_shape0`
    # (and M) therefore collapse to 1, `mask0 = offset0 < M` becomes a constant
    # mask, and the masked load's implicit constant `other` tensor makes
    # triton-ascend's TritonToLinalgIncubated pass abort on its way to linalg
    # (`llvm::cast<mlir::Attribute>` assertion on an OpFoldResult). None of these
    # arguments feed a block size or a pointer stride, so dropping their value
    # specialization costs nothing; the divisibility hints used for the strides
    # are separate and are kept.
    non_specialize = ["M", "N"]
    non_specialize += [f"input_shape{i}" for i in range(inp_rank)]
    non_specialize += [
        f"indices{i}_shape{j}" for i in range(indices_len) for j in range(index_rank)
    ]
    code.writeline(f"@triton.jit(do_not_specialize={non_specialize})")
    code.writeline(f"def {kernel_name}(")
    with code.indent():
        args = ["input_ptr,"]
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
        args += [
            "M,",
            "N,",
            "IS_ACCUMULATE: tl.constexpr,",
            "BLOCK_SIZE0: tl.constexpr = 2,",
            "BLOCK_SIZE1: tl.constexpr = 2048,",
        ]
        code.writelines(args)
    code.writeline("):")

    with code.indent():
        # Flatten the 2-D tile space into one grid axis. Several backends cap
        # grid.x at 65535; each program walks the remaining tiles in strides.
        code.writeline("num_n_tiles = tl.cdiv(N, BLOCK_SIZE1)")
        code.writeline("num_tiles = tl.cdiv(M, BLOCK_SIZE0) * num_n_tiles")
        code.writeline(
            "for tile in range(ext.program_id(axis=0), num_tiles, ext.num_programs(axis=0)):"
        )
        with code.indent():
            code.writeline("pid0 = tile // num_n_tiles")
            code.writeline("pid1 = tile % num_n_tiles")
            # Address arithmetic must stay in int64. With int32 indices,
            # `index * input_stride` can exceed 2**31 on large strided tensors and
            # wrap before it reaches the store, silently redirecting the write to a
            # wrapped address. Casting only the final pointer offset is too late,
            # so the program offsets are widened before the coordinates derived
            # from them. See Issue #6411.
            code.writeline(
                "offset0 = pid0.to(tl.int64) * BLOCK_SIZE0 + "
                "tl.arange(0, BLOCK_SIZE0).to(tl.int64)[:, None]"
            )
            if inp_rank == indices_len:
                code.writeline(
                    "offset1 = pid1.to(tl.int64) * 1 + "
                    "tl.arange(0, 1).to(tl.int64)[None, :]"
                )
            else:
                code.writeline(
                    "offset1 = pid1.to(tl.int64) * BLOCK_SIZE1 + "
                    "tl.arange(0, BLOCK_SIZE1).to(tl.int64)[None, :]"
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
                comp = [
                    f"indices_idx{j} * indices{i}_stride{j}" for j in range(index_rank)
                ]
                # The index tensor may be int32; widen the loaded index before it is
                # multiplied by input_stride so the product cannot wrap.
                code.writeline(
                    f"cur_index{i} = tl.load("
                    f"indices{i}_ptr + {' + '.join(comp)}, mask=mask0, other=0"
                    ").to(tl.int64)"
                )
                # PyTorch treats a negative index as an offset from the end of
                # the dimension. Wrap it before the bounds mask below instead
                # of dropping the write. The masked tail (mask0 == False) loads
                # other=0, which is not negative, so it is left untouched.
                # See Issue #7205.
                code.writeline(
                    f"cur_index{i} = tl.where(cur_index{i} < 0, "
                    f"cur_index{i} + input_shape{i}, cur_index{i})"
                )
            code.newline()
            index_mask = [
                f"(cur_index{i} >= 0) & (cur_index{i} < input_shape{i})"
                for i in range(indices_len)
            ]
            code.writeline(f"index_mask = {' & '.join(index_mask)}")
            code.writeline("mask1 = offset1 < N")
            code.writeline("mask = index_mask & mask0 & mask1")
            code.newline()
            comp = [f"cur_index{i} * input_stride{i}" for i in range(indices_len)]
            comp += [
                f"input_idx{i} * input_stride{i}" for i in range(indices_len, inp_rank)
            ]
            code.writeline(f"input_offset = {' + '.join(comp)}")
            comp = [f"indices_idx{i} * values_stride{i}" for i in range(index_rank)]
            comp += [
                f"input_idx{indices_len + i} * values_stride{index_rank + i}"
                for i in range(inp_rank - indices_len)
            ]
            code.writeline(f"values_offset = {' + '.join(comp)}")
            code.newline()
            code.writeline("cur_value = tl.load(values_ptr + values_offset, mask=mask)")
            code.writeline("if IS_ACCUMULATE:")
            with code.indent():
                code.writeline(
                    "tl.atomic_add(input_ptr + input_offset, cur_value, mask=mask)"
                )
            code.writeline("else:")
            with code.indent():
                code.writeline(
                    "tl.store(input_ptr + input_offset, cur_value, mask=mask)"
                )

    code.newline()
    code.newline()
    return code


def _generate_index_put_wrapper_xpu(
    inp_rank,
    indices_len,
    index_rank,
    wrapper_name: str,
    kernel_name: str,
    code: IndentedBuffer,
):
    flat = inp_rank == indices_len

    def emit_call(target):
        code.writeline(f"{target}[grid](")
        with code.indent():
            args = ["input,"]
            args += [f"indices[{i}]," for i in range(indices_len)]
            args += ["values,"]
            args += [f"input_shape[{i}]," for i in range(inp_rank)]
            for i in range(indices_len):
                args += [f"indices{i}_shape[{j}]," for j in range(index_rank)]
            args += [f"input_stride[{i}]," for i in range(inp_rank)]
            for i in range(indices_len):
                args += [f"indices{i}_stride[{j}]," for j in range(index_rank)]
            args += [
                f"values_stride[{i}],"
                for i in range(index_rank + inp_rank - indices_len)
            ]
            args += [
                "M,",
                "N,",
                "accumulate==True,",
                "BLOCK_SIZE0=block_size0,",
                "BLOCK_SIZE1=block_size1,",
            ]
            code.writelines(args)
        code.writeline(")")

    code.writeline(f"def {wrapper_name}(input, indices, values, accumulate):")
    with code.indent():
        code.writeline("input_shape = input.shape")
        code.writeline("input_stride = input.stride()")
        for i in range(indices_len):
            code.writeline(f"indices{i}_shape = indices[{i}].shape")
            code.writeline(f"indices{i}_stride = indices[{i}].stride()")
        code.writeline("values_shape = values.shape")
        code.writeline("values_stride = values.stride()")
        code.writeline("M = indices[0].numel()")
        code.writeline(f"N = volume(input_shape[{indices_len}: ])")
        code.writeline("block_size0 = min(256, max(1, triton.next_power_of_2(M)))")
        code.writeline("block_size1 = min(1024, max(1, triton.next_power_of_2(N)))")
        code.newline()
        if flat:
            code.writeline("grid = lambda meta: (")
            with code.indent():
                code.writeline("(1,)")
                code.writeline("if accumulate")
                code.writeline(
                    "else (min(triton.cdiv(M, meta['BLOCK_SIZE0']), 65535),)"
                )
            code.writeline(")")
        else:
            code.writeline("grid = lambda meta: (")
            with code.indent():
                code.writeline("(min(triton.cdiv(N, meta['BLOCK_SIZE1']), 65535),)")
                code.writeline("if accumulate")
                code.writeline(
                    "else (min(M * triton.cdiv(N, meta['BLOCK_SIZE1']), 65535),)"
                )
            code.writeline(")")
        code.newline()
        code.writeline("if accumulate:")
        with code.indent():
            emit_call(f"{kernel_name}_acc")
        code.writeline("else:")
        with code.indent():
            emit_call(kernel_name)
        code.writeline("return input")
    code.newline()
    code.newline()
    return code


def generate_index_put_wrapper(
    inp_rank,
    indices_len,
    index_rank,
    wrapper_name: str,
    kernel_name: str,
    code: IndentedBuffer,
):
    if _use_xpu_1d_index_put():
        return _generate_index_put_wrapper_xpu(
            inp_rank, indices_len, index_rank, wrapper_name, kernel_name, code
        )
    code.writeline(f"def {wrapper_name}(input, indices, values, accumulate):")
    with code.indent():
        code.writeline("input_shape = input.shape")
        code.writeline("input_stride = input.stride()")
        for i in range(indices_len):
            code.writeline(f"indices{i}_shape = indices[{i}].shape")
            code.writeline(f"indices{i}_stride = indices[{i}].stride()")
        code.writeline("values_shape = values.shape")
        code.writeline("values_stride = values.stride()")
        code.writeline("M = indices[0].numel()")
        code.writeline(f"N = volume(input_shape[{indices_len}: ])")
        code.newline()
        code.writeline("grid = lambda meta: (")
        with code.indent():
            code.writeline(
                "min(triton.cdiv(M, meta['BLOCK_SIZE0']) * "
                "triton.cdiv(N, meta['BLOCK_SIZE1']), 65535),"
            )
        code.writeline(")")
        code.newline()
        code.writeline(f"{kernel_name}[grid](")
        with code.indent():
            args = ["input,"]
            args += [f"indices[{i}]," for i in range(indices_len)]
            args += ["values,"]
            args += [f"input_shape[{i}]," for i in range(inp_rank)]
            for i in range(indices_len):
                args += [f"indices{i}_shape[{j}]," for j in range(index_rank)]
            args += [f"input_stride[{i}]," for i in range(inp_rank)]
            for i in range(indices_len):
                args += [f"indices{i}_stride[{j}]," for j in range(index_rank)]
            args += [
                f"values_stride[{i}],"
                for i in range(index_rank + inp_rank - indices_len)
            ]
            args += ["M,", "N,", "accumulate==True,"]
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
    # Filter out None values to get actual tensor indices
    tensor_indices = [idx for idx in inputs[1] if idx is not None]
    indices_len = len(tensor_indices)
    if indices_len == 0:
        raise ValueError("At least one non-None index tensor is required")
    index_rank = tensor_indices[0].ndim
    code = generate_imports(code)
    generate_index_put_kernel(inp_rank, indices_len, index_rank, kernel_name, code)
    generate_index_put_wrapper(
        inp_rank, indices_len, index_rank, wrapper_name, kernel_name, code
    )
    return code


class IndexPutFunction:
    def __init__(self):
        self.pid = os.getpid()
        self.overloads: Mapping[str, Callable] = {}

    def __call__(self, *args, **kwargs):
        inp, tensor_indices, values, accumulate = args
        full_args = (inp, tensor_indices, values)

        key = self.arg_key(*full_args)
        if key in self.overloads:
            overload = self.overloads[key]
        else:
            code = IndentedBuffer()
            code = generate_code(
                full_args,
                "_index_put_wrapper",
                "_index_put_jit_function",
                code,
            )
            file_name = f"index_put_{key}.py"
            file_path = code_cache_dir() / file_name
            write_atomic(file_path, code.getvalue())

            spec = importlib.util.spec_from_file_location(
                f"_gen_module_rank_{key}",
                file_path,
            )

            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            overload = getattr(m, "_index_put_wrapper")
            self.overloads[key] = overload

        return overload(*args)

    def arg_key(self, *args, **kwargs):
        inp, tensor_indices, _ = args[0], args[1], args[2]
        inp_rank = inp.ndim
        indices_len = len(tensor_indices)
        if indices_len == 0:
            index_rank = 0
        else:
            index_rank = tensor_indices[0].ndim
        key = f"inp_rank_{inp_rank}_indices_len_{indices_len}_index_rank_{index_rank}"
        if _use_xpu_1d_index_put():
            key += "_xpu1d"
        return key


_index_put_func = IndexPutFunction()


@triton.jit
def _index_put_mask_count(Mask, Counts, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    pos = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    take = tl.load(Mask + pos, pos < N, False)
    tl.store(Counts + pid, tl.sum(take.to(tl.int32), 0))


@triton.jit
def _index_put_masked(
    X,
    Mask,
    Value,
    Counts,
    Out,
    N,
    K,
    ACCUMULATE: tl.constexpr,
    SCALAR: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    pos = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = pos < N
    take = tl.load(Mask + pos, valid, False)
    x = tl.load(X + pos, valid, 0)
    if SCALAR:
        v = tl.load(Value)
    else:
        local = tl.cumsum(take.to(tl.int32), 0)
        if SINGLE_TILE:
            tl.store(Counts, tl.sum(take.to(tl.int32), 0))
            prior = 0
        else:
            prior = tl.load(Counts + pid - 1, pid > 0, 0)
        index = prior + local - 1
        v = tl.load(Value + index, take & (index < K), 0)
    if ACCUMULATE:
        v = x + v
    tl.store(Out + pos, tl.where(take, v, x), valid)


def _index_put_full_mask(inp, mask, values, accumulate):
    n = inp.numel()
    k = values.numel()
    scalar = k == 1
    out = torch.empty_like(inp)
    if not n:
        if k > 1:
            raise RuntimeError(
                "shape mismatch: value tensor cannot be broadcast to an empty selection"
            )
        return out
    single_tile = n <= 4096
    block = triton.next_power_of_2(n) if single_tile else 1024
    tiles = triton.cdiv(n, block)
    counts = values
    with torch_device_fn.device(inp.device):
        if not scalar:
            counts = torch.empty(tiles, dtype=torch.int32, device=inp.device)
            if not single_tile:
                _index_put_mask_count[(tiles,)](mask, counts, n, block)
                counts = cumsum(
                    counts, 0, dtype=torch.int64 if n >= 2**31 else torch.int32
                )
        _index_put_masked[(tiles,)](
            inp,
            mask,
            values,
            counts,
            out,
            n,
            k,
            accumulate,
            scalar,
            single_tile,
            block,
            num_warps=4,
        )
        if not scalar and k != counts[-1].item():
            raise RuntimeError(
                "shape mismatch: value tensor does not match the number of selected elements"
            )
    return out


def index_put(inp, indices, values, accumulate=False):
    logger.debug("GEMS INDEX_PUT")

    if (
        torch.is_grad_enabled()
        and isinstance(inp, torch.Tensor)
        and (
            inp.requires_grad
            or (isinstance(values, torch.Tensor) and values.requires_grad)
        )
    ):
        # This Torch build has no standalone ``aten::_index_put_impl_backward_``
        # schema, so a differentiable forward is routed through the FlagGems
        # autograd bridge to reach the Triton backward kernel.
        from flag_gems.ops.index_put_impl_backward_ import IndexPutImplBackwardFunction

        out = inp.clone()
        return IndexPutImplBackwardFunction.apply(
            out, list(indices), values, accumulate
        )

    if (
        runtime.device.vendor_name == "nvidia"
        and len(indices) == 1
        and isinstance(indices[0], torch.Tensor)
        and indices[0].dtype == torch.bool
        and indices[0].ndim > 0
        and indices[0].shape == inp.shape
        and indices[0].is_contiguous()
        and inp.is_contiguous()
        and values.ndim <= 1
        and values.is_contiguous()
        and values.dtype == inp.dtype
        and values.device == indices[0].device == inp.device
        and not inp.is_complex()
        and (not accumulate or inp.dtype != torch.bool)
        and not (inp.is_neg() or values.is_neg())
    ):
        return _index_put_full_mask(inp, indices[0], values, accumulate)
    out = inp.clone()
    if _try_index_put_cuda_dense(out, indices, values, accumulate):
        return out
    return index_put_(out, indices, values, accumulate)


def index_put_backward(grad_output, indices, inp_size, accumulate=False):
    """Backward of ``index_put`` with respect to ``inp`` and ``values``.

    With accumulation the ``inp`` gradient is the output gradient unchanged
    and the ``values`` gradient gathers it at the indices; without
    accumulation the ``inp`` gradient zeroes the assigned positions first.
    """
    logger.debug("GEMS INDEX_PUT_BACKWARD")
    if accumulate:
        grad_inp = grad_output
    else:
        grad_inp = index_fill(grad_output, 0, cat(list(indices), dim=0), 0)
    grad_values = index_select(grad_output, 0, cat(list(indices), dim=0))
    return grad_inp, grad_values


@triton.jit
def _index_put_dense(
    X,
    Index,
    V,
    COUNT,
    WIDTH: tl.constexpr,
    SHAPE: tl.constexpr,
    INDEX_SHAPE: tl.constexpr,
    INDEX_STRIDES: tl.constexpr,
    VALUE_SHAPE: tl.constexpr,
    VALUE_STRIDES: tl.constexpr,
    ACCUMULATE: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDE: tl.constexpr,
):
    pid = tl.program_id(0)
    if WIDE:
        pid = pid.to(tl.int64)
    pos = pid * BLOCK + tl.arange(0, BLOCK)
    i = pos // WIDTH
    index_coordinates = ()
    for axis in tl.static_range(len(INDEX_SHAPE) - 1, -1, -1):
        index_coordinates = (i % INDEX_SHAPE[axis],) + index_coordinates
        i //= INDEX_SHAPE[axis]
    valid = pos < COUNT
    dst = tl.full((BLOCK,), 0, pos.dtype)
    for axis in tl.static_range(len(Index)):
        idx_offset = tl.full((BLOCK,), 0, tl.int64)
        for j in tl.static_range(len(INDEX_SHAPE)):
            idx_offset += index_coordinates[j] * INDEX_STRIDES[axis][j]
        idx = tl.load(Index[axis] + idx_offset, pos < COUNT, 0)
        idx = tl.where(idx < 0, idx + SHAPE[axis], idx)
        valid &= (idx >= 0) & (idx < SHAPE[axis])
        tl.device_assert(
            (pos >= COUNT) | ((idx >= 0) & (idx < SHAPE[axis])), "index out of bounds"
        )
        dst = dst * SHAPE[axis] + idx.to(pos.dtype)
    value_offset = tl.full((BLOCK,), 0, tl.int64)
    remaining = pos
    for axis in tl.static_range(len(VALUE_SHAPE) - 1, -1, -1):
        value_offset += (remaining % VALUE_SHAPE[axis]) * VALUE_STRIDES[axis]
        remaining //= VALUE_SHAPE[axis]
    value = tl.load(V + value_offset, valid, 0)
    out = X + dst * WIDTH + pos % WIDTH
    if ACCUMULATE:
        tl.atomic_add(out, value, valid, sem="relaxed")
    else:
        tl.store(out, value, valid)


def _try_index_put_cuda_dense(inp, indices, values, accumulate):
    if (
        runtime.device.vendor_name == "nvidia"
        and 0 < len(indices) <= inp.ndim
        and inp.is_contiguous()
        and not inp.is_neg()
        and not values.is_neg()
        and values.device == inp.device
        and values.dtype == inp.dtype
        and inp.dtype
        in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
            torch.int32,
            torch.int64,
        )
        and (
            not accumulate
            or inp.dtype in (torch.float32, torch.float64, torch.int32, torch.int64)
        )
        and all(
            isinstance(i, torch.Tensor)
            and not i.is_neg()
            and i.dtype in (torch.int64, torch.int32)
            and i.device == inp.device
            for i in indices
        )
    ):
        index_shape = torch.broadcast_shapes(*(i.shape for i in indices))
        indices = tuple(i.broadcast_to(index_shape) for i in indices)
        target = (*index_shape, *inp.shape[len(indices) :])
        values = values.broadcast_to(target)
        if inp.numel() and values.numel():
            width = math.prod(inp.shape[len(indices) :])
            count = values.numel()
            block = 128 if count < 4096 else 512
            with torch_device_fn.device(inp.device):
                _index_put_dense[(triton.cdiv(count, block),)](
                    inp,
                    tuple(indices),
                    values,
                    count,
                    width,
                    tuple(inp.shape[: len(indices)]),
                    index_shape,
                    tuple(i.stride() for i in indices),
                    target,
                    values.stride(),
                    accumulate,
                    block,
                    max(inp.numel(), count) >= 2**31,
                    num_warps=4,
                )
            return True
    return False


def index_put_(inp, indices, values, accumulate=False):
    logger.debug("GEMS INDEX_PUT_")

    indices = list(indices)

    if not indices:
        raise ValueError("At least one index tensor is required")

    indices = [
        (
            index.to(inp.device)
            if index is not None and index.device != inp.device
            else index
        )
        for index in indices
    ]
    # step 1: index preprocessing
    processed_indices = []
    for idx in indices:
        if idx is None:
            processed_indices.append(None)
        elif idx.dtype in (torch.bool, torch.int8):
            # Expand bool masks into explicit integer indices
            processed_indices.extend(idx.nonzero(as_tuple=True))
        elif torch.is_tensor(idx):
            processed_indices.append(idx)
        else:
            raise TypeError(
                "tensors used as indices must be long, int, byte or bool tensors"
            )

    indices = processed_indices
    # Pad missing None indices to match input dimension
    if len(indices) < inp.ndim:
        indices.extend([None] * (inp.ndim - len(indices)))

    if len(indices) > inp.ndim:
        raise IndexError("too many indices for tensor of dimension {}".format(inp.ndim))

    # Step 2: Broadcast tensor indices
    tensor_pos = [i for i, x in enumerate(indices) if x is not None]
    if not tensor_pos:
        raise ValueError("At least one non-None index tensor is required")

    tensor_indices = [indices[i] for i in tensor_pos]
    if len(tensor_indices) > 1:
        broadcasted = torch.broadcast_tensors(*tensor_indices)
        for i, pos in enumerate(tensor_pos):
            indices[pos] = broadcasted[i]

    # Step 3: Transpose
    is_contiguous = (tensor_pos[-1] - tensor_pos[0] + 1) == len(tensor_pos)
    starts_with_none = indices[0] is None
    need_transpose = not is_contiguous or starts_with_none

    if need_transpose:
        perm_order = tensor_pos + [i for i, x in enumerate(indices) if x is None]
        inp_view = inp.permute(perm_order)
        final_indices = [indices[i] for i in tensor_pos] + [None] * (
            len(indices) - len(tensor_pos)
        )
    else:
        inp_view = inp
        final_indices = indices

    # Step 4: Handle Values shape and broadcasting
    tensors = [x for x in final_indices if x is not None]
    broadcast_shape = list(tensors[0].shape)
    slice_shape = [inp_view.shape[i] for i, x in enumerate(final_indices) if x is None]

    target_shape = broadcast_shape + slice_shape
    values = values.to(inp.device)
    if need_transpose and is_contiguous:
        num_before = tensor_pos[0]

        # 1. Broadcast to PyTorch natural shape
        before_dims = slice_shape[:num_before]
        after_dims = slice_shape[num_before:]
        natural_shape = before_dims + broadcast_shape + after_dims
        values = values.broadcast_to(natural_shape)

        # 2. Permute to Kernel expectation
        B, T = len(before_dims), len(broadcast_shape)
        val_perm = (
            list(range(B, B + T)) + list(range(0, B)) + list(range(B + T, values.ndim))
        )
        values = values.permute(val_perm)
    else:
        # direct broadcast
        values = values.broadcast_to(target_shape)

    # Empty selection: there is nothing to write. Some backends reject a
    # zero-sized launch (Ascend requires coreDim != 0), so return before the
    # kernel is built. The broadcast above already validated the value shape.
    # See Issue #7205.
    if inp_view.numel() == 0 or tensors[0].numel() == 0:
        return inp

    if accumulate and inp_view.dtype in (torch.float16, torch.bfloat16):
        # In-place atomics on a half-precision destination round on every
        # addition, and the atomic order is unspecified, so duplicate indices
        # both drift from the reference and make the result run-dependent.
        # Accumulate in fp32 and cast back once; the cast copy is itself a
        # FlagGems kernel, and atomic_add casts the loaded values to the
        # destination dtype (fp32 here). See Issue #7205.
        from flag_gems.ops.copy import copy_ as _copy_

        work = torch.empty(inp_view.shape, dtype=torch.float32, device=inp_view.device)
        _copy_(work, inp_view)
        _index_put_func(work, tensors, values, accumulate)
        _copy_(inp_view, work)
    else:
        _index_put_func(inp_view, tensors, values, accumulate)

    return inp


def _index_put_impl_(inp, indices, values, accumulate=False, unsafe=False):
    logger.debug("GEMS _INDEX_PUT_IMPL_")

    # The `unsafe` parameter is a hint to PyTorch for bounds checking.
    # Our implementation always performs bounds checking, so we ignore this parameter.
    # Delegate to `index_put_` so None (full-slice) markers, non-contiguous index
    # positions, bool masks, and value broadcasting/permutation follow PyTorch semantics.
    return index_put_(inp, indices, values, accumulate=accumulate)
