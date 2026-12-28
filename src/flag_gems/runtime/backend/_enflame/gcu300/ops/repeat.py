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
from typing import Callable, List, Mapping, Sequence

import torch

from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer, write_atomic

logger = logging.getLogger(__name__)


# --------------------------- repeat wrapper genration -----------------------------------
def parameter_for_wrapper() -> str:
    """Generate parameter declaration with type annotation for wrapper function.
    Example: in0: torch.Tensor, val0: float, out0: torch.Tensor
    """
    parameters: List[str] = []

    parameters.append("in0")
    parameters.append("sizes")
    return ", ".join(parameters)


def parameter_for_wrapper_out() -> str:
    """Generate parameter declaration with type annotation for wrapper function.
    Example: in0: torch.Tensor, val0: float, out0: torch.Tensor
    """
    parameters: List[str] = []

    parameters.append("in0")
    parameters.append("out0")

    return ", ".join(parameters)


def parameter_ref_for_wrapper() -> str:
    """Generate parameter reference for wrapper function.
    Example: in0, val0, out0, out0_offset
    """
    parameters: List[str] = []

    parameters.append("in0")
    parameters.append("out0")

    return ", ".join(parameters)


def output_ref_for_wrapper() -> str:
    return "out0"


def generate_imports(code: IndentedBuffer) -> IndentedBuffer:
    code.writeline("import math")
    code.writeline("import torch")
    code.writeline("import triton")
    code.writeline("from triton import language as tl")
    code.newline()
    code.writeline("from flag_gems.runtime import torch_device_fn")
    code.writeline("from flag_gems.utils.shape_utils import volume")
    code.writeline("from flag_gems.utils.libentry import libentry")
    code.writeline("from flag_gems.utils.type_utils import type_promotion")
    code.writeline("from flag_gems.utils import triton_lang_extension as ext")
    code.newline()
    code.newline()
    return code


def gcu_generate_imports(code: IndentedBuffer) -> IndentedBuffer:
    code.writeline("import math")
    code.writeline("import torch")
    code.writeline("import triton")
    code.writeline("from triton import language as tl")
    code.newline()
    code.writeline("from flag_gems.runtime import torch_device_fn")
    code.writeline("from flag_gems.utils.shape_utils import volume")
    code.writeline("from flag_gems.utils.libentry import libentry")
    code.writeline("from flag_gems.utils.type_utils import type_promotion")
    code.writeline("from flag_gems.utils import triton_lang_extension as ext")
    code.writeline("from flag_gems.utils.shape_utils import (")
    code.writeline("    heuristics_for_tile_size,")
    code.writeline(")")
    code.newline()
    code.newline()
    return code


def generate_functional_repeat_wrapper(
    wrapper_name: str,
    destination_passing_func_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    # wrapper signature
    parameters: str = parameter_for_wrapper()
    wrapper_signature: str = f"def {wrapper_name}({parameters}):"
    code.writeline(wrapper_signature)

    with code.indent():
        code.writeline("in0_rank = in0.dim()")
        code.writeline("sizes_rank = len(sizes)")
        code.writeline("in0_shape = list(in0.shape)")
        code.writeline("sizes_shape = list(sizes)")
        code.newline()
        code.writeline(
            "assert(sizes_rank >= in0_rank), \
                'Number of dimensions of repeat dims can not be smaller than number of dimensions of tensor'"
        )
        code.writeline("if (sizes_rank > in0_rank): ")
        with code.indent():
            code.writeline("diff = sizes_rank - in0_rank")
            code.writeline("ones = [1 for _ in range(diff)]")
            code.writeline("in0_shape = ones + in0_shape")
        code.newline()
        code.writeline("is_empty = False")
        code.writeline("out_shape = []")
        code.writeline("for i in range(len(in0_shape)): ")
        with code.indent():
            code.writeline(
                "assert(sizes_shape[i] >= 0), 'the number of repetitions per dimension out of range (expected to >= 0) \
                but got {}'.format(sizes_shape[i])"
            )
            code.writeline("if sizes_shape[i] == 0: ")
            with code.indent():
                code.writeline("is_empty = True")
            code.writeline("out_shape.append(in0_shape[i] * sizes_shape[i])")
        code.newline()
        code.writeline(
            "out0 = torch.empty(out_shape, device=in0.device, dtype=in0.dtype)"
        )

        code.writeline("in0 = in0.reshape(in0_shape)")
        code.writeline("if not is_empty: ")
        with code.indent():
            # call destination_passing_func
            output_names: str = output_ref_for_wrapper()
            call_str = (
                f"{output_names} = {destination_passing_func_name}"
                f"({parameter_ref_for_wrapper()})"
            )
            code.writeline(call_str)

        return_str = "return out0"
        code.writeline(return_str)
        code.newline()
        code.newline()

    return code


def gcu_generate_functional_repeat_wrapper(
    wrapper_name: str,
    destination_passing_func_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    # wrapper signature
    parameters: str = parameter_for_wrapper()
    wrapper_signature: str = f"def {wrapper_name}({parameters}):"
    code.writeline(wrapper_signature)

    with code.indent():
        code.writeline("in0_rank = in0.dim()")
        code.writeline("sizes_rank = len(sizes)")
        code.writeline("in0_shape = list(in0.shape)")
        code.writeline("sizes_shape = list(sizes)")
        code.newline()
        code.writeline(
            "assert(sizes_rank >= in0_rank), \
                'Number of dimensions of repeat dims can not be smaller than number of dimensions of tensor'"
        )
        code.writeline("if (sizes_rank > in0_rank): ")
        with code.indent():
            code.writeline("diff = sizes_rank - in0_rank")
            code.writeline("ones = [1 for _ in range(diff)]")
            code.writeline("in0_shape = ones + in0_shape")
        code.newline()
        code.writeline("is_empty = False")
        code.writeline("out_shape = []")
        code.writeline("reshape_out_shape = []")
        code.writeline("for i in range(len(in0_shape)): ")
        with code.indent():
            code.writeline(
                "assert(sizes_shape[i] >= 0), 'the number of repetitions per dimension out of range (expected to >= 0) \
                but got {}'.format(sizes_shape[i])"
            )
            code.writeline("if sizes_shape[i] == 0: ")
            with code.indent():
                code.writeline("is_empty = True")
            code.writeline("out_shape.append(in0_shape[i] * sizes_shape[i])")
            code.writeline("reshape_out_shape.append(in0_shape[i])")
        code.newline()
        code.writeline("insertIdx = -1")
        code.writeline("insertCount = 0")
        code.writeline("for i in range(len(sizes_shape)): ")
        with code.indent():
            code.writeline("if sizes_shape[i] > 1: ")
            with code.indent():
                code.writeline("insertIdx = i + insertCount")
                code.writeline("in0_shape.insert(insertIdx, 1)")
                code.writeline("reshape_out_shape.insert(insertIdx, sizes_shape[i])")
                code.writeline("insertCount += 1")

        code.writeline("reshape_len = len(in0_shape)")
        code.writeline("if reshape_len > 4: ")
        with code.indent():
            code.writeline(
                "assert(insertCount == 1 and insertIdx >=0), 'broadcast dim count is error'"
            )
            code.writeline("limit = 1024 * 1024 * 16")
            code.writeline("in0_merge_shape = []")
            code.writeline("out_merge_shape = []")
            code.writeline("cur_shape = 1")
            code.writeline("for i in range(insertIdx): ")
            with code.indent():
                code.writeline("if cur_shape * in0_shape[i] > limit:")
                with code.indent():
                    code.writeline("in0_merge_shape.append(cur_shape)")
                    code.writeline("out_merge_shape.append(cur_shape)")
                    code.writeline("cur_shape = in0_shape[i]")
                code.writeline("else:")
                with code.indent():
                    code.writeline("cur_shape *= in0_shape[i]")
            code.writeline("if insertIdx > 0:")
            with code.indent():
                code.writeline("in0_merge_shape.append(cur_shape)")
                code.writeline("out_merge_shape.append(cur_shape)")
            code.writeline("in0_merge_shape.append(in0_shape[insertIdx])")
            code.writeline("out_merge_shape.append(reshape_out_shape[insertIdx])")

            code.writeline("cur_shape = 1")
            code.writeline("for i in range(insertIdx + 1, reshape_len, 1): ")
            with code.indent():
                code.writeline("if cur_shape * in0_shape[i] > limit:")
                with code.indent():
                    code.writeline("in0_merge_shape.append(cur_shape)")
                    code.writeline("out_merge_shape.append(cur_shape)")
                    code.writeline("cur_shape = in0_shape[i]")
                code.writeline("else:")
                with code.indent():
                    code.writeline("cur_shape *= in0_shape[i]")
            code.writeline("if insertIdx < reshape_len - 1:")
            with code.indent():
                code.writeline("in0_merge_shape.append(cur_shape)")
                code.writeline("out_merge_shape.append(cur_shape)")
            code.writeline("in0_shape = in0_merge_shape")
            code.writeline("reshape_out_shape = out_merge_shape")
            code.writeline("assert(len(in0_shape) <= 4), 'merged shape is error'")

        code.writeline("in0 = in0.reshape(in0_shape)")
        code.writeline(
            "out0 = torch.empty(out_shape, device=in0.device, dtype=in0.dtype)"
        )
        code.writeline("if not is_empty: ")
        with code.indent():
            code.writeline("out0 = out0.reshape(reshape_out_shape)")
            # call destination_passing_func
            output_names: str = output_ref_for_wrapper()
            call_str = (
                f"{output_names} = {destination_passing_func_name}"
                f"({parameter_ref_for_wrapper()})"
            )
            code.writeline(call_str)
            code.writeline("out0 = out0.reshape(out_shape)")
        return_str = "return out0"
        code.writeline(return_str)
        code.newline()
        code.newline()
    return code


def generate_destination_passing_repeat_wrapper(
    rank: int,
    wrapper_name: str,
    kernel_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    # wrapper signature
    parameters: str = parameter_for_wrapper_out()

    wrapper_signature: str = f"def {wrapper_name}({parameters}):"
    code.writeline(wrapper_signature)

    with code.indent():
        # docstring
        if rank > 0:
            code.writeline("shape = out0.shape")
            code.writeline("num_tasks = volume(shape)")

        if rank > 0:
            code.writeline("tile_size = min(512, triton.next_power_of_2(num_tasks))")
            code.writeline("num_warps = 4")
            code.writeline("num_ctas = min(65535, triton.cdiv(num_tasks, tile_size))")
            code.writeline(
                "tiles_per_cta = triton.cdiv(num_tasks, tile_size * num_ctas)"
            )
        else:
            code.writeline("num_warps = 1")
            code.writeline("num_ctas = 1")
        code.writeline("grid = (num_ctas, 1, 1)")
        code.newline()

        # input strides for each input tensor w.r.t. the task index space
        if rank > 0:
            code.writeline("# strides of each tensor argument w.r.t the task space")
            code.writeline("in0_strides = in0.stride()")
            code.writeline("in0_shape = in0.shape")
            code.writeline("out0_strides = out0.stride()")
        code.newline()

        # grid
        code.writeline("# kernel launch")

        # launch kernel
        code.writeline("with torch_device_fn.device(in0.device.index):")
        with code.indent():
            kernel_launch: str = f"{kernel_name}[grid]("
            code.writeline(kernel_launch)

            with code.indent():
                code.writeline("in0, out0, ")

            if rank > 0:
                s = ", ".join(f"in0_strides[{j}]" for j in range(rank))
                code.writeline(f"{s}, # stride for in0")

                s = ", ".join(f"out0_strides[{j}]" for j in range(rank))
                code.writeline(f"{s}, # stride for out0")

                shape_args: str = ", ".join(f"shape[{i}]" for i in range(rank))
                code.writeline(f"{shape_args}, # task indexing space")
                in_shape_args: str = ", ".join(f"in0_shape[{i}]" for i in range(rank))
                code.writeline(
                    f"{in_shape_args}, # task indexing space used when input and ouput tensor has different shape"
                )
                code.writeline("num_tasks, # num tasks")
                code.writeline("tiles_per_cta=tiles_per_cta, # tiles_per_cta")
                code.writeline("tile_size=tile_size,")
                code.writeline("one_tile_per_cta=tiles_per_cta==1,")
            code.writeline("num_warps=num_warps,")
        code.writeline(")")

        # return
        code.writeline("return out0")
        code.newline()
        code.newline()
    return code


def gcu_generate_destination_passing_repeat_wrapper(
    rank: int,
    wrapper_name: str,
    kernel_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    # wrapper signature
    parameters: str = parameter_for_wrapper_out()

    wrapper_signature: str = f"def {wrapper_name}({parameters}):"
    code.writeline(wrapper_signature)

    with code.indent():
        # docstring
        if rank > 0:
            code.writeline("shape = out0.shape")
            code.writeline("num_tasks = volume(shape)")
            max_tile_size = 32768
            max_grid_size = 24

        if rank > 0:
            code.writeline(
                f"tile_sizes = heuristics_for_tile_size({max_tile_size}, *shape)"
            )
            code.writeline("tile_size = math.prod(tile_sizes)")
            code.writeline(
                "num_tiles = math.prod(triton.cdiv(size, tile_size) for size, tile_size in zip(shape, tile_sizes))"
            )
            code.writeline("num_warps = 1")
            code.writeline(f"num_ctas = min({max_grid_size}, num_tiles)")
            code.writeline("tiles_per_cta = triton.cdiv(num_tiles, num_ctas)")
        else:
            code.writeline("num_warps = 1")
            code.writeline("num_ctas = 1")
        code.writeline("grid = (num_ctas, 1, 1)")
        code.newline()

        # input strides for each input tensor w.r.t. the task index space
        if rank > 0:
            code.writeline("# strides of each tensor argument w.r.t the task space")
            code.writeline("in_strides = in0.stride()")
            code.writeline("in0_shape = in0.shape")
            code.writeline("out0_strides = out0.stride()")
        code.newline()

        # grid
        code.writeline("# kernel launch")

        # launch kernel
        code.writeline("with torch_device_fn.device(in0.device.index):")
        with code.indent():
            kernel_launch: str = f"{kernel_name}[grid]("
            code.writeline(kernel_launch)

            with code.indent():
                code.writeline("in0, out0, ")

            if rank > 0:
                s = ", ".join(
                    f"in_strides[{j}] if in0_shape[{j}] > 1 else 0" for j in range(rank)
                )
                code.writeline(f"{s}, # stride for in0")

                s = ", ".join(f"out0_strides[{j}]" for j in range(rank))
                code.writeline(f"{s}, # stride for out0")

                shape_args: str = ", ".join(f"shape[{i}]" for i in range(rank))
                code.writeline(f"{shape_args}, # task indexing space")
                code.writeline("num_tasks, # num tasks")
                code.writeline("tiles_per_cta=tiles_per_cta, # tiles_per_cta")
                for i in range(rank):
                    code.writeline(f"tile_size{i}=tile_sizes[{i}],")
                code.writeline("one_tile_per_cta=tiles_per_cta==1,")
            code.writeline("num_warps=num_warps,")
        code.writeline(")")

        # return
        code.writeline("return out0")
        code.newline()
        code.newline()
    return code


def generate_repeat_kernel(
    rank: int,
    kernel_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    # make the inlined function visible in the context
    code.newline()

    # the decorators
    code.writeline("@libentry()")
    code.writeline("@triton.jit")

    # signature
    code.writeline(f"def {kernel_name}(")
    with code.indent():
        # signature: inputs ptrs & non tensor inputs
        code.writeline("in0_ptr: tl.tensor, # of tl.pointer_type")

        # signature: output ptrs
        code.writeline("out0_ptr: tl.tensor, # of tl.pointer_type")

        # signature: strides, for each tensor arguments
        # only add this arguments when rank > 0
        if rank > 0:
            # strides for inputs
            stride_args = ", ".join(f"in0_stride{j}: tl.constexpr" for j in range(rank))
            code.writeline(f"{stride_args}, # strides for in0")

            # strides for outputs
            stride_args = ", ".join(
                f"out0_stride{j}: tl.constexpr" for j in range(rank)
            )
            code.writeline(f"{stride_args}, # strides for out0")

            # task space, used to reconstruct multi index
            task_space_args = ", ".join(f"s{i}: int" for i in range(rank))
            code.writeline(f"{task_space_args}, # task_space")

            task_space_args2 = ", ".join(f"in_s{i}: int" for i in range(rank))
            code.writeline(
                f"{task_space_args2}, # task_space2 used when input and output tensor has different shape"
            )

            # number of tasks, used to compute mask
            code.writeline("num_tasks: int,")

        # tile size & tiles_per_cta, gsl style
        if rank > 0:
            code.writeline("tiles_per_cta,")

            code.writeline("tile_size: tl.constexpr,")

            code.writeline("one_tile_per_cta: tl.constexpr,")
    code.writeline("):")

    with code.indent():
        # get pid
        code.writeline("# task id & masking")
        pid_stmt = "pid = tl.program_id(0)"
        code.writeline(pid_stmt)

        code.writeline("num_ctas = tl.num_programs(0)")

        # get tid (a.k.a task id)
        tid_stmt = "init_tid = pid * tile_size + tl.arange(0, tile_size)"
        code.writeline(tid_stmt)

        # one-tile-per-cta, monolithic kernel style
        code.writeline("if one_tile_per_cta: # monolitic kernel style")
        with code.indent():
            tid_stmt = "tid = init_tid"
            code.writeline(tid_stmt)

            # only apply masking when rank > 0
            # since we only load a value instead of a block of values when the rank is 0
            mask_stmt: str = "mask = tid < num_tasks"
            code.writeline(mask_stmt)
            code.newline()

            # reconstruct multi index
            code.writeline("# multi index recontruction")
            for i in reversed(range(rank)):
                if i > 0:
                    code.writeline(f"i{i} = tid % s{i}")
                    code.writeline(f"tid //= s{i}")
                else:
                    code.writeline(f"i{i} = tid")
            code.newline()

            # loads
            code.writeline("# loads")
            ptrs_expr: str = " + ".join(
                f"(i{j} % in_s{j}) * in{i}_stride{j}" for j in range(rank)
            )
            ptrs_expr: str = f"in0_ptr + {ptrs_expr}"
            load_stmt: str = f"in0 = tl.load({ptrs_expr}, mask=mask)"
            code.writeline(load_stmt)
            code.newline()

            # compute
            code.writeline("# compute")
            code.writeline("out0 = in0")
            code.newline()

            # stores
            code.writeline("# stores")
            ptrs_expr: str = " + ".join(f"i{j} * out0_stride{j}" for j in range(rank))
            ptrs_expr: str = f"out0_ptr + {ptrs_expr}"
            store_stmt: str = f"tl.store({ptrs_expr}, out0, mask=mask)"
            code.writeline(store_stmt)

        # https://developer.nvidia.com/blog/cuda-pro-tip-write-flexible-kernels-grid-stride-loops/
        code.writeline("else: # grid-stride-loop style kernel")
        with code.indent():
            code.writeline("for j in range(0, tiles_per_cta):")
            with code.indent():
                tid_stmt = "tid = init_tid + j * tile_size * num_ctas"
                code.writeline(tid_stmt)

                # only apply masking when rank > 0
                # since we only load a value instead of a block of values when the rank is 0
                mask_stmt: str = "mask = tid < num_tasks"
                code.writeline(mask_stmt)
                code.newline()

                # reconstruct multi index
                code.writeline("# multi index recontruction")
                for i in reversed(range(rank)):
                    if i > 0:
                        code.writeline(f"i{i} = tid % s{i}")
                        code.writeline(f"tid //= s{i}")
                    else:
                        code.writeline(f"i{i} = tid")
                code.newline()

                # loads
                code.writeline("# loads")
                ptrs_expr: str = " + ".join(
                    f"(i{j} % in_s{j}) * in{i}_stride{j}" for j in range(rank)
                )
                ptrs_expr: str = f"in0_ptr + {ptrs_expr}"
                load_stmt: str = f"in0 = tl.load({ptrs_expr}, mask=mask)"
                code.writeline(load_stmt)
                code.newline()

                # compute
                code.writeline("# compute")
                code.writeline("out0 = in0")
                code.newline()

                # stores
                code.writeline("# stores")
                ptrs_expr: str = " + ".join(
                    f"i{j} * out0_stride{j}" for j in range(rank)
                )
                ptrs_expr: str = f"out0_ptr + {ptrs_expr}"
                store_stmt: str = f"tl.store({ptrs_expr}, out0, mask=mask)"
                code.writeline(store_stmt)
                code.newline()
    return code


def _tuple_content(strings: Sequence[str]) -> str:
    # comma separated list
    if len(strings) == 0:
        return ""
    if len(strings) == 1:
        return f"{strings[0]},"
    else:
        return ", ".join(strings)


def gcu_generate_repeat_kernel(
    rank: int,
    kernel_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    # make the inlined function visible in the context
    code.newline()

    # the decorators
    code.writeline("@libentry()")
    code.writeline("@triton.jit")

    # signature
    code.writeline(f"def {kernel_name}(")
    with code.indent():
        # signature: inputs ptrs & non tensor inputs
        code.writeline("in0_ptr: tl.tensor, # of tl.pointer_type")

        # signature: output ptrs
        code.writeline("out0_ptr: tl.tensor, # of tl.pointer_type")

        # signature: strides, for each tensor arguments
        # only add this arguments when rank > 0
        if rank > 0:
            # strides for inputs
            stride_args = ", ".join(f"in_stride{j}: tl.constexpr" for j in range(rank))
            code.writeline(f"{stride_args}, # strides for in0")

            # strides for outputs
            stride_args = ", ".join(
                f"out0_stride{j}: tl.constexpr" for j in range(rank)
            )
            code.writeline(f"{stride_args}, # strides for out0")

            # task space, used to reconstruct multi index
            task_space_args = ", ".join(f"s{i}: int" for i in range(rank))
            code.writeline(f"{task_space_args}, # task_space")

            # number of tasks, used to compute mask
            code.writeline("num_tasks: int,")

        # tile size & tiles_per_cta, gsl style
        if rank > 0:
            code.writeline("tiles_per_cta,")
            tile_size_args = ", ".join(
                f"tile_size{i}: tl.constexpr" for i in range(rank)
            )
            code.writeline(f"{tile_size_args}, ")
            # code.writeline("tile_size: tl.constexpr,")

            code.writeline("one_tile_per_cta: tl.constexpr,")
    code.writeline("):")

    with code.indent():
        # get pid
        code.writeline("# task id & masking")
        pid_stmt = "pid = tl.program_id(0)"
        code.writeline(pid_stmt)

        for i in range(rank):
            if i < rank:
                code.writeline(f"num_tiles{i} = tl.cdiv(s{i}, tile_size{i})")
        code.writeline("num_ctas = tl.num_programs(0)")

        # get tid (a.k.a task id)
        # tid_stmt = "init_tid = pid * tile_size + tl.arange(0, tile_size)"
        # code.writeline(tid_stmt)

        # one-tile-per-cta, monolithic kernel style
        code.writeline("if one_tile_per_cta: # monolitic kernel style")
        with code.indent():
            # tid_stmt = "tid = init_tid"
            tid_stmt = "tile_id = pid"
            code.writeline(tid_stmt)

            for i in reversed(range(rank)):
                if i > 0:
                    code.writeline(f"tile_id{i} = tile_id % num_tiles{i}")
                    code.writeline(f"tile_id //= num_tiles{i}")
                else:
                    code.writeline(f"tile_id{i} = tile_id")
            code.newline()

            code.writeline("# tile offsets")
            for i in range(rank):
                # Or else: AssertionError: Block pointers only support 32 bit
                # `offsets/block_shape`, add a `.to(tl.int32)` or use regular indexing
                # for 64 bit support
                code.writeline(f"offset{i} = (tile_id{i} * tile_size{i}).to(tl.int32)")

            shape = _tuple_content(tuple(f"s{i}" for i in range(rank)))
            offsets = _tuple_content(tuple(f"offset{i}" for i in range(rank)))
            tile_sizes = _tuple_content(tuple(f"tile_size{i}" for i in range(rank)))
            order = _tuple_content(tuple(f"{i}" for i in range(rank)))
            # loads
            code.writeline("# loads")
            in_strides = _tuple_content(tuple(f"in_stride{i}" for i in range(rank)))
            code.writeline(
                f"in0_bptr = tl.make_block_ptr("
                f"in0_ptr, ({shape}), ({in_strides}), ({offsets}), ({tile_sizes}), order=({order}))"
            )
            code.writeline(
                f"in0 = tl.load(in0_bptr, boundary_check=({order})).to(in0_ptr.type.element_ty) "
                "# workaround the bug on bool, we should use the original pointer's dtype(instead of block pointer's)"
            )
            code.newline()
            # compute
            code.writeline("# compute")
            code.writeline("out0 = in0")
            code.newline()

            code.writeline(
                "# stores, note that store to block pointer does not "
                "automatically cast the value to the pointer's dtype"
            )

            out_strides = _tuple_content(tuple(f"out0_stride{i}" for i in range(rank)))
            code.writeline(
                f"out0_bptr = tl.make_block_ptr("
                f"out0_ptr, ({shape}), ({out_strides}), ({offsets}), ({tile_sizes}), order=({order}))"
            )
            code.writeline(
                f"tl.store(out0_bptr, out0.to(out0_bptr.type.element_ty), boundary_check=({order}))"
            )

        # https://developer.nvidia.com/blog/cuda-pro-tip-write-flexible-kernels-grid-stride-loops/
        code.writeline("else: # grid-stride-loop style kernel")
        with code.indent():
            code.writeline("for j in range(0, tiles_per_cta):")
            with code.indent():
                code.writeline("tile_id = pid + j * num_ctas")
                for i in reversed(range(rank)):
                    if i > 0:
                        code.writeline(f"tile_id{i} = tile_id % num_tiles{i}")
                        code.writeline(f"tile_id //= num_tiles{i}")
                    else:
                        code.writeline(f"tile_id{i} = tile_id")
                code.newline()

                code.writeline("# tile offsets")
                for i in range(rank):
                    code.writeline(
                        f"offset{i} = (tile_id{i} * tile_size{i}).to(tl.int32)"
                    )

                shape = _tuple_content(tuple(f"s{i}" for i in range(rank)))
                offsets = _tuple_content(tuple(f"offset{i}" for i in range(rank)))
                tile_sizes = _tuple_content(tuple(f"tile_size{i}" for i in range(rank)))
                order = _tuple_content(tuple(f"{i}" for i in range(rank)))

                code.writeline("# loads")
                in_strides = _tuple_content(tuple(f"in_stride{i}" for i in range(rank)))
                code.writeline(
                    f"in0_bptr = tl.make_block_ptr("
                    f"in0_ptr, ({shape}), ({in_strides}), ({offsets}), ({tile_sizes}), order=({order}))"
                )
                code.writeline(
                    f"in0 = tl.load(in0_bptr, boundary_check=({order})).to("
                    f"in0_ptr.type.element_ty) "
                    "# workaround the bug on bool, we should use the "
                    "original pointer's dtype(instead of block pointer's)"
                )
                code.newline()
                # compute
                code.writeline("# compute")
                code.writeline("out0 = in0")
                code.newline()

                code.writeline(
                    "# stores, note that store to block pointer does not "
                    "automatically cast the value to the pointer's dtype"
                )

                out_strides = _tuple_content(
                    tuple(f"out0_stride{j}" for j in range(rank))
                )
                code.writeline(
                    f"out0_bptr = tl.make_block_ptr("
                    f"out0_ptr, ({shape}), ({out_strides}), ({offsets}), "
                    f"({tile_sizes}), order=({order}))"
                )
                code.writeline(
                    f"tl.store(out0_bptr, out0.to(out0_bptr.type.element_ty), boundary_check=({order}))"
                )
    return code


def generate_code(
    rank: int,
    wrapper_name: str,
    destination_passing_func_name: str,
    kernel_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    # the only runtime determined factor is the rank of the task space
    code = generate_imports(code)
    code = generate_functional_repeat_wrapper(
        wrapper_name, destination_passing_func_name, code
    )
    code = generate_destination_passing_repeat_wrapper(
        rank, destination_passing_func_name, kernel_name, code
    )
    code = generate_repeat_kernel(rank, kernel_name, code)
    return code


def gcu_generate_code(
    rank: int,
    wrapper_name: str,
    destination_passing_func_name: str,
    kernel_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    # the only runtime determined factor is the rank of the task space
    code = gcu_generate_imports(code)
    code = gcu_generate_functional_repeat_wrapper(
        wrapper_name, destination_passing_func_name, code
    )
    code = gcu_generate_destination_passing_repeat_wrapper(
        rank, destination_passing_func_name, kernel_name, code
    )
    code = gcu_generate_repeat_kernel(rank, kernel_name, code)
    return code


class RepeatFunction:
    def __init__(self):
        self.pid = os.getpid()
        # instantiated & cached overloads
        self.overloads: Mapping[str, Callable] = {}

    def __call__(self, x, sizes):
        # note: kwargs should not be used in JITFunction directly
        ndim = self.arg_key(x, sizes)
        key = str(ndim)
        gcu_generate = False
        key_gcu = "gcu_" + str(ndim)
        broadcast_dim = 0
        broadcast_idx = -1
        for i in range(ndim):
            if len(sizes) > i and sizes[i] > 1:
                broadcast_dim += 1
                broadcast_idx = i
                key_gcu += "_" + str(i)
        gcu_ndim = ndim + broadcast_dim
        if gcu_ndim < 5:
            gcu_generate = True
            key = key_gcu
        elif broadcast_dim == 1:
            limit = 1024 * 1024 * 16
            in_shape = list(x.shape)
            if x.ndim < ndim:
                in_diff = ndim - x.ndim
                for i in range(in_diff):
                    in_shape.insert(0, 1)
            merge_shape = 1
            merged_dim_size = 1
            for i in range(0, broadcast_idx, 1):
                merge_shape *= in_shape[i]
                if merge_shape > limit:
                    merge_shape = in_shape[i]
                    merged_dim_size += 1
            if broadcast_idx > 0:
                merged_dim_size += 1
            merge_shape = 1
            for i in range(broadcast_idx, ndim, 1):
                merge_shape *= in_shape[i]
                if merge_shape > limit:
                    merge_shape = in_shape[i]
                    merged_dim_size += 1
            merged_dim_size += 1
            if merged_dim_size < 4:
                gcu_generate = True
                key = key_gcu
                gcu_ndim = merged_dim_size

        if key in self.overloads:
            overload = self.overloads[key]
        else:
            # generate file & import it
            code = IndentedBuffer()
            if gcu_generate:
                code = gcu_generate_code(
                    gcu_ndim,
                    "_wrapper",
                    "_wrapper_out",
                    "_repeat_flaggems_jit_function",
                    code,
                )
            else:
                code = generate_code(
                    ndim,
                    "_wrapper",
                    "_wrapper_out",
                    "_repeat_flaggems_jit_function",
                    code,
                )

            file_name = f"repeat_rank_{key}.py"
            file_path = code_cache_dir() / file_name
            write_atomic(file_path, code.getvalue())

            # load
            spec = importlib.util.spec_from_file_location(
                f"_gen_module_rank_{key}",
                file_path,
            )

            m = importlib.util.module_from_spec(spec)
            # do not expose it to sys.modules
            # sys.modules["_add_module"] = m
            spec.loader.exec_module(m)
            overload = getattr(m, "_wrapper")
            self.overloads[key] = overload
        return overload(x, sizes)

    def arg_key(self, x, sizes):
        max_rank = max(x.ndim, len(sizes))
        return max_rank


_repeat_func = RepeatFunction()


def repeat(inp: torch.Tensor, sizes) -> torch.Tensor:
    logger.debug("GEMS_ENFLAME_GCU300 REPEAT")
    if inp.ndim == 0 and len(sizes) == 0:
        from flag_gems.ops.repeat import repeat as common_repeat

        return common_repeat(inp, sizes)
    if torch.is_grad_enabled() and inp.requires_grad:
        from flag_gems.ops.repeat import RepeatAutogradFunction

        # The autograd forward calls this backend again under no_grad.
        return RepeatAutogradFunction.apply(inp, sizes, repeat)

    out = _repeat_func(inp, sizes)
    return out
