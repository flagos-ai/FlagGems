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

import copy
import hashlib
import importlib
import math
import os
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Callable, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import triton
from triton.runtime.jit import JITFunction

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer, write_atomic
from flag_gems.utils.codegen_config_utils import CodeGenConfig, get_codegen_config
from flag_gems.utils.device_info import get_device_capability
from flag_gems.utils.shape_utils import (
    MemOverlap,
    all_c_contiguous,
    all_the_same_shape,
    all_the_same_stride,
    broadcast_shapes,
    broadcasted_stride,
    check_tensor_attributes,
    has_internal_overlapping,
    heuristics_for_num_warps,
)
from flag_gems.utils.tensor_wrapper import StridedBuffer
from flag_gems.utils.type_utils import ELEMENTWISE_TYPE_PROMOTION_KIND, type_promotion


# ------------------ Operation Description ---------------------------
def _type_name(type) -> str:
    "Render typename as string, work for both (bool, int, float, str) and torch.dtype object"
    if type in (bool, int, float, str):
        return type.__name__
    if isinstance(type, torch.dtype):
        return str(type)
    return str(type)


def _check_typed_list(container, type):
    for item in container:
        assert isinstance(item, type)


def _check_sized_list(container, size):
    assert len(container) == size


def _tuple_content(strings: Sequence[str]) -> str:
    # comma separated list
    if len(strings) == 0:
        return ""
    if len(strings) == 1:
        return f"{strings[0]},"
    else:
        return ", ".join(strings)


def _cs(strings: Iterable[str]) -> str:
    return ", ".join(strings)


def _balanced_grid_partition(num_tiles: int, max_grid_size: int) -> Tuple[int, int]:
    if num_tiles <= 0:
        raise ValueError("num_tiles must be positive")
    if max_grid_size <= 0:
        raise ValueError("max_grid_size must be positive")
    initial_ctas = min(max_grid_size, num_tiles)
    tiles_per_cta = (num_tiles + initial_ctas - 1) // initial_ctas
    num_ctas = (num_tiles + tiles_per_cta - 1) // tiles_per_cta
    return num_ctas, tiles_per_cta


def _pw_fast_tile_size(max_tile_size: int, shape: Sequence[int]) -> Tuple[int, ...]:
    """Pure-Python equivalent of heuristics_for_tile_size avoiding @triton.jit next_power_of_2."""
    ndim = len(shape)
    if ndim == 1:
        s0 = shape[0]
        t0 = 1 if s0 <= 1 else (1 << (s0 - 1).bit_length())
        return (max_tile_size if t0 > max_tile_size else t0,)
    if ndim == 2:
        s1 = shape[1]
        t1 = 1 if s1 <= 1 else (1 << (s1 - 1).bit_length())
        if t1 > max_tile_size:
            t1 = max_tile_size
        rem = max_tile_size // t1
        if rem <= 1:
            return (1, t1)
        s0 = shape[0]
        t0 = 1 if s0 <= 1 else (1 << (s0 - 1).bit_length())
        return (rem if t0 > rem else t0, t1)
    if ndim == 3:
        s2 = shape[2]
        t2 = 1 if s2 <= 1 else (1 << (s2 - 1).bit_length())
        if t2 > max_tile_size:
            t2 = max_tile_size
        rem = max_tile_size // t2
        if rem <= 1:
            return (1, 1, t2)
        s1 = shape[1]
        t1 = 1 if s1 <= 1 else (1 << (s1 - 1).bit_length())
        if t1 > rem:
            t1 = rem
        rem //= t1
        if rem <= 1:
            return (1, t1, t2)
        s0 = shape[0]
        t0 = 1 if s0 <= 1 else (1 << (s0 - 1).bit_length())
        return (rem if t0 > rem else t0, t1, t2)
    tile_sizes = [0] * ndim
    for i in range(ndim - 1, -1, -1):
        s = shape[i]
        t = 1 if s <= 1 else (1 << (s - 1).bit_length())
        if t > max_tile_size:
            t = max_tile_size
        tile_sizes[i] = t
        max_tile_size //= t
        if max_tile_size < 1:
            max_tile_size = 1
    return tuple(tile_sizes)


def _pw_fast_stride_order(strides: Sequence[int]) -> Tuple[int, ...]:
    """Pure-Python equivalent of stride_order specialized for rank 1/2/3 without lambda/sorted."""
    n = len(strides)
    if n == 1:
        return (0,)
    if n == 2:
        a0 = strides[0]
        if a0 < 0:
            a0 = -a0
        a1 = strides[1]
        if a1 < 0:
            a1 = -a1
        return (0, 1) if a0 <= a1 else (1, 0)
    if n == 3:
        a0 = strides[0]
        if a0 < 0:
            a0 = -a0
        a1 = strides[1]
        if a1 < 0:
            a1 = -a1
        a2 = strides[2]
        if a2 < 0:
            a2 = -a2
        if a0 <= a1:
            if a1 <= a2:
                return (0, 1, 2)
            return (0, 2, 1) if a0 <= a2 else (2, 0, 1)
        if a0 <= a2:
            return (1, 0, 2)
        return (1, 2, 0) if a1 <= a2 else (2, 1, 0)
    return tuple(sorted(range(n), key=lambda i: abs(strides[i])))


def _broadcast_vec(i, ndim):
    axes = [":" if j == i else "None" for j in range(ndim)]
    return f"[{_cs(axes)}]"


def _tensor_inputs_all_complex(schema: "FunctionSchema") -> bool:
    saw_typed_tensor = False
    for i in range(schema.num_inputs()):
        if not schema.is_tensor(i):
            continue
        input_dtype = schema.input_type(i)
        if input_dtype is None:
            return False
        saw_typed_tensor = True
        if input_dtype not in (torch.complex64, torch.complex128):
            return False
    return saw_typed_tensor


class FunctionSchema:
    _num_inputs: int
    _is_tensor: List[bool]
    _dtypes: List[Optional[type]]

    _num_input_tensors: int
    _num_non_tensor_inputs: int

    _num_outputs: int
    _promotion_methods: List[Tuple[int, ...]]

    def __init__(
        self,
        *,
        num_inputs: Optional[int] = None,
        is_tensor: Optional[List[bool]] = None,
        dtypes: Optional[List[Optional[type]]] = None,
        num_outputs: Optional[int] = None,
        promotion_methods=None,
    ):
        if is_tensor is not None:
            _check_typed_list(is_tensor, bool)
        if dtypes is not None:
            _check_typed_list(dtypes, (type, type(None)))

        if promotion_methods is None:
            raise ValueError(
                "No type promotion method provided! You must provide type promotion method for each output!"
            )
        else:
            self._promotion_methods = self.canonicalize_promotion_methods(
                promotion_methods
            )
        if num_inputs is not None:
            self._num_inputs = num_inputs
            if is_tensor is not None:
                _check_sized_list(is_tensor, num_inputs)
                self._is_tensor = is_tensor
            else:
                self._is_tensor = [True] * num_inputs

            if dtypes is not None:
                _check_sized_list(dtypes, num_inputs)
                self._dtypes = dtypes
            else:
                self._dtypes = [None] * num_inputs
        elif is_tensor is not None:
            self._num_inputs = len(is_tensor)
            self._is_tensor = is_tensor
            if dtypes is not None:
                _check_sized_list(dtypes, self._num_inputs)
                self._dtypes = dtypes
            else:
                self._dtypes = [None] * self._num_inputs
        elif dtypes is not None:
            self._num_inputs = len(dtypes)
            self._dtypes = dtypes
            if is_tensor is not None:
                _check_sized_list(is_tensor, self._num_inputs)
                self._is_tensor = is_tensor
            else:
                self._is_tensor = [item is None for item in dtypes]
        else:
            raise ValueError(
                "Cannot create FunctionSchema when none of (num_inputs, is_tensor, dtypes) is specified."
            )

        if num_outputs is not None:
            self._num_outputs = num_outputs
            _check_sized_list(promotion_methods, num_outputs)
        else:
            self._num_outputs = len(promotion_methods)

        assert self._num_inputs >= 1
        assert self._num_outputs >= 1

        self._num_input_tensors = sum(self._is_tensor)
        self._num_non_tensor_inputs = self._num_inputs - self._num_input_tensors
        self._input_id = self._compute_input_id()

    @staticmethod
    def canonicalize_promotion_methods(promotion_methods):
        canonicalized = []
        for item in promotion_methods:
            *arg_indices, method = item
            canonicalized.append(
                (*arg_indices, ELEMENTWISE_TYPE_PROMOTION_KIND[method])
            )
        return canonicalized

    def num_inputs(self):
        # num of arguments, outputs not included
        return self._num_inputs

    def num_outputs(self):
        return self._num_outputs

    def is_tensor(self, arg_id: int) -> bool:
        return self._is_tensor[arg_id]

    def input_type(self, arg_id) -> Optional[type]:
        return self._dtypes[arg_id]

    def output_type(self, i):
        return self._promotion_methods[i]

    def num_input_tensors(self) -> int:
        return self._num_input_tensors

    def num_output_tensors(self) -> int:
        return self._num_outputs

    def num_non_tensor_args(self) -> int:
        return self._num_non_tensor_inputs

    def signature(self, outputs_in_arg: bool = False) -> str:
        input_types = []
        for is_tensor, dtype in zip(self._is_tensor, self._dtypes):
            if is_tensor:
                input_types.append("StridedBuffer")
            else:
                if dtype is None:
                    input_types.append("scalar")
                else:
                    input_types.append(_type_name(dtype))

        output_types = []

        if outputs_in_arg:
            for i in range(self.num_outputs()):
                output_types.append(f"StridedBuffer(a{1}!)")
            input_types.extend(output_types)
        else:
            for _ in range(self.num_outputs()):
                output_types.append("StridedBuffer")
        sig = f"Pointwise: {', '.join(input_types)} -> {', '.join(output_types)}"
        return sig

    def _compute_input_id(self):
        input_tensor_index = 0
        non_tensor_index = 0
        mapping: List[int] = []
        for i in range(self.num_inputs()):
            if self.is_tensor(i):
                mapping.append(input_tensor_index)
                input_tensor_index += 1
            else:
                mapping.append(non_tensor_index)
                non_tensor_index += 1
        return mapping

    def input_index(self, idx):
        return self._input_id[idx]

    def __str__(self) -> str:
        return self.signature(outputs_in_arg=False)


class _PreparedKwargs(dict):
    """Carry Trident-only launch specialization metadata."""

    specialize_contiguous_strides: bool = False
    original_outputs: Optional[List[torch.Tensor]] = None


class KernelGenerator:
    def __init__(
        self,
        function_schema: FunctionSchema,
        scalar_fn: triton.JITFunction,
        rank: int,
        name: str,
        config: CodeGenConfig,
        specialize_contiguous_strides: bool = False,
    ):
        self.fx = function_schema
        self.fn = scalar_fn
        self.ndim = rank
        self.name = name
        self.config = config
        self.specialize_contiguous_strides = specialize_contiguous_strides
        self._use_trident_explicit_layout = (
            self.config.enable_trident_jit
            and not self.specialize_contiguous_strides
            and self.ndim > 0
        )

        self.fn_name = scalar_fn.__name__
        self.fn_module = scalar_fn.__module__

    def gen_import_function(self, code: IndentedBuffer):
        code.writeline("@triton.jit")
        code.writemultiline(self.fn.src)
        code.newline()

    def gen_decorators(self, code):
        if not self.config.enable_trident_jit:
            code.writeline("@libentry()")
        num_non_tensor_args = self.fx.num_non_tensor_args()
        if num_non_tensor_args > 0:
            # we do not specialize non tensor args since they are passed into the inlined function
            # which means that their values may not deserve specialization
            non_specialize_arg_names = [f"val{i}" for i in range(num_non_tensor_args)]
            code.writeline(f"@triton.jit(do_not_specialize={non_specialize_arg_names})")
        else:
            code.writeline("@triton.jit")

    def input_name(self, i):
        is_tensor = self.fx.is_tensor(i)
        name = "in" if is_tensor else "val"
        index = self.fx.input_index(i)
        return f"{name}{index}"

    def output_name(self, i):
        return f"out{i}"

    def gen_signature(self, code, with_block_pointer=False):
        code.writeline(f"def {self.name}(")
        with code.indent():
            input_tensor_index = 0
            non_tensor_index = 0
            output_tensor_index = 0

            schema = self.fx
            # signature: inputs ptrs & non tensor inputs
            for i in range(schema.num_inputs()):
                if schema.is_tensor(i):
                    code.writeline(
                        f"in{input_tensor_index}_ptr: tl.tensor, # of tl.pointer_type"
                    )
                    input_tensor_index += 1
                else:
                    if schema.input_type(i) is not None:
                        code.writeline(
                            f"val{non_tensor_index}: {_type_name(schema.input_type(i))},"
                        )
                    else:
                        code.writeline(f"val{non_tensor_index},")
                    non_tensor_index += 1

            # signature: output ptrs
            for i in range(schema.num_outputs()):
                code.writeline(
                    f"out{output_tensor_index}_ptr: tl.tensor, # of tl.pointer_type"
                )
                output_tensor_index += 1

            # Explicit element offsets for general ND Trident kernels so
            # StridedBuffer views (including negative-stride flip) pass their
            # real base torch.Tensor and an integer offset instead of a custom
            # Python wrapper object.
            if self._use_trident_explicit_layout:
                offset_args = _cs(
                    [f"in{i}_offset: int" for i in range(schema.num_input_tensors())]
                    + [
                        f"out{i}_offset: int"
                        for i in range(schema.num_output_tensors())
                    ]
                )
                code.writeline(f"{offset_args}, # element offsets")

            # signature: strides, for each tensor arguments
            ndim = self.ndim
            if ndim > 0:
                # Only captured wrappers need runtime strides for symbolic shapes.
                stride_type = (
                    "int"
                    if self.config.enable_trident_jit
                    and not self.specialize_contiguous_strides
                    else "tl.constexpr"
                )
                # strides for inputs
                for i in range(schema.num_input_tensors()):
                    stride_args = _cs(
                        f"in{i}_stride{j}: {stride_type}" for j in range(ndim)
                    )
                    code.writeline(f"{stride_args}, # strides for in{i}")
                    if with_block_pointer:
                        stride_order_args = _cs(
                            f"in{i}_stride_order{j}: tl.constexpr" for j in range(ndim)
                        )
                        code.writeline(f"{stride_order_args}, # stride order for in{i}")

                # strides for outputs
                for i in range(schema.num_output_tensors()):
                    stride_args = _cs(
                        f"out{i}_stride{j}: {stride_type}" for j in range(ndim)
                    )
                    code.writeline(f"{stride_args}, # strides for out{i}")
                    if with_block_pointer:
                        stride_order_args = _cs(
                            f"out{i}_stride_order{j}: tl.constexpr" for j in range(ndim)
                        )
                        code.writeline(
                            f"{stride_order_args}, # stride order for out{i}"
                        )

                # task space, used to reconstruct multi index
                task_space_args = _cs(f"s{i}" for i in range(ndim))
                code.writeline(f"{task_space_args}, # task_space")

                # number of tasks, used to compute mask
                code.writeline("num_tasks,")

            # tile size & tiles_per_cta, gsl style
            if ndim > 0:
                code.writeline("tiles_per_cta: int,")
                tile_sizes = _cs(f"tile_size{i}: tl.constexpr" for i in range(ndim))
                code.writeline(f"{tile_sizes},")
                code.writeline("one_tile_per_cta: tl.constexpr,")
        code.writeline("):")

    def gen_signature_1d_tile(self, code):
        code.writeline(f"def {self.name}(")
        with code.indent():
            input_tensor_index = 0
            non_tensor_index = 0
            output_tensor_index = 0

            schema = self.fx
            # signature: inputs ptrs & non tensor inputs
            for i in range(schema.num_inputs()):
                if schema.is_tensor(i):
                    code.writeline(
                        f"in{input_tensor_index}_ptr: tl.tensor, # of tl.pointer_type"
                    )
                    input_tensor_index += 1
                else:
                    if schema.input_type(i) is not None:
                        code.writeline(
                            f"val{non_tensor_index}: {_type_name(schema.input_type(i))},"
                        )
                    else:
                        code.writeline(f"val{non_tensor_index},")
                    non_tensor_index += 1

            # signature: output ptrs
            for i in range(schema.num_outputs()):
                code.writeline(
                    f"out{output_tensor_index}_ptr: tl.tensor, # of tl.pointer_type"
                )
                output_tensor_index += 1

            # signature: strides, for each tensor arguments
            ndim = self.ndim
            if ndim > 0:
                stride_type = (
                    "int"
                    if self.config.enable_trident_jit
                    and not self.specialize_contiguous_strides
                    else "tl.constexpr"
                )
                # strides for inputs
                for i in range(schema.num_input_tensors()):
                    stride_args = _cs(
                        f"in{i}_stride{j}: {stride_type}" for j in range(ndim)
                    )
                    code.writeline(f"{stride_args}, # strides for in{i}")

                # strides for outputs
                for i in range(schema.num_output_tensors()):
                    stride_args = _cs(
                        f"out{i}_stride{j}: {stride_type}" for j in range(ndim)
                    )
                    code.writeline(f"{stride_args}, # strides for out{i}")

                # task space, used to reconstruct multi index
                task_space_args = _cs(f"s{i}" for i in range(ndim))
                code.writeline(f"{task_space_args}, # task_space")

                # number of tasks, used to compute mask
                code.writeline("num_tasks,")

            # tile size & tiles_per_cta, gsl style
            if ndim > 0:
                code.writeline("tiles_per_cta: int,")
                code.writeline("tile_size: tl.constexpr,")
                code.writeline("one_tile_per_cta: tl.constexpr,")
        code.writeline("):")

    def gen_num_tiles(self, code):
        # tile-grid size
        ndim = self.ndim
        for i in range(ndim):
            if i < ndim:
                code.writeline(f"num_tiles{i} = tl.cdiv(s{i}, tile_size{i})")

    def gen_body_for_0d(self, code):
        schema = self.fx
        inputs_to_scalar_fn = [self.input_name(i) for i in range(schema.num_inputs())]
        outputs_to_scalar_fn = [
            self.output_name(i) for i in range(schema.num_output_tensors())
        ]
        inputs_to_scalar_fn = _cs(inputs_to_scalar_fn)
        outputs_to_scalar_fn = _cs(outputs_to_scalar_fn)

        code.writeline("# loads")
        for i in range(schema.num_input_tensors()):
            code.writeline(
                f"in{i} = tl.load(in{i}_ptr).to(in{i}_ptr.type.element_ty) "
                "# workaround the bug on bool, we should use the pointer's dtype)"
            )
        code.newline()

        code.writeline("# compute")
        code.writeline(
            f"{outputs_to_scalar_fn} = {self.fn_name}({inputs_to_scalar_fn})"
        )
        code.newline()

        code.writeline("# stores")
        for i in range(schema.num_output_tensors()):
            code.writeline(
                f"tl.store(out{i}_ptr, out{i}.to(out{i}_ptr.type.element_ty))"
            )
        code.newline()
        return code

    # nd tile 1d grid kernel with block pointer
    def gen_body_one_tile_per_cta_with_bptr(self, code):
        ndim = self.ndim
        schema = self.fx

        # block pointer for each operand
        shape = _tuple_content(tuple(f"s{i}" for i in range(ndim)))
        offsets = _tuple_content(tuple(f"offset{i}" for i in range(ndim)))
        tile_sizes = _tuple_content(tuple(f"tile_size{i}" for i in range(ndim)))

        # reconstruct pid multi index
        code.writeline(
            "# pid multi index recontruction: we use c ordering, right axes changes fastest"
        )
        for i in reversed(range(ndim)):
            if i > 0:
                code.writeline(f"tile_id{i} = tile_id % num_tiles{i}")
                code.writeline(f"tile_id //= num_tiles{i}")
            else:
                code.writeline(f"tile_id{i} = tile_id")
        code.newline()

        # cta_offsets
        code.writeline("# tile offsets")
        for i in range(ndim):
            # Or else: AssertionError: Block pointers only support 32 bit
            # `offsets/block_shape`, add a `.to(tl.int32)` or use regular indexing
            # for 64 bit support
            code.writeline(f"offset{i} = (tile_id{i} * tile_size{i}).to(tl.int32)")

        # loads
        code.writeline("# loads")
        for i in range(schema.num_input_tensors()):
            strides = _tuple_content(tuple(f"in{i}_stride{j}" for j in range(ndim)))
            import flag_gems

            if flag_gems.vendor_name == "spacemit":
                order = _tuple_content(tuple(f"{ndim - j - 1}" for j in range(ndim)))
            else:
                order = _tuple_content(
                    tuple(f"in{i}_stride_order{j}" for j in range(ndim))
                )
            code.writeline(
                f"in{i}_bptr = tl.make_block_ptr("
                f"in{i}_ptr, ({shape}), ({strides}), ({offsets}), ({tile_sizes}), order=({order}))"
            )
            code.writeline(
                f"in{i} = tl.load(in{i}_bptr, boundary_check=({order})).to(in{i}_ptr.type.element_ty) "
                "# workaround the bug on bool, we should use the original pointer's dtype(instead of block pointer's)"
            )
        code.newline()

        # compute
        # TODO: sepearate this part
        inputs_to_scalar_fn = [self.input_name(i) for i in range(schema.num_inputs())]
        outputs_to_scalar_fn = [
            self.output_name(i) for i in range(schema.num_output_tensors())
        ]
        inputs_to_scalar_fn = _cs(inputs_to_scalar_fn)
        outputs_to_scalar_fn = _cs(outputs_to_scalar_fn)

        code.writeline("# compute")
        code.writeline(
            f"{outputs_to_scalar_fn} = {self.fn_name}({inputs_to_scalar_fn})"
        )
        code.newline()

        # stores
        code.writeline(
            "# stores, note that store to block pointer does not automatically cast the value to the pointer's dtype"
        )
        for i in range(schema.num_output_tensors()):
            strides = _tuple_content(tuple(f"out{i}_stride{j}" for j in range(ndim)))
            order = _tuple_content(
                tuple(f"out{i}_stride_order{j}" for j in range(ndim))
            )
            code.writeline(
                f"out{i}_bptr = tl.make_block_ptr("
                f"out{i}_ptr, ({shape}), ({strides}), ({offsets}), ({tile_sizes}), order=({order}))"
            )
            code.writeline(
                f"tl.store(out{i}_bptr, out{i}.to(out{i}_bptr.type.element_ty), boundary_check=({order}))"
            )

    def gen_body_gsl_with_bptr(self, code):
        code.writeline("num_ctas = tl.num_programs(0).to(tl.int64)")
        code.writeline("for j in range(0, tiles_per_cta):")
        with code.indent():
            code.writeline("tile_id = pid + j * num_ctas")
            self.gen_body_one_tile_per_cta_with_bptr(code)

    def gen_body_one_tile_per_cta_without_bptr(self, code):
        ndim = self.ndim
        schema = self.fx

        # reconstruct pid multi index
        code.writeline(
            "# pid multi index recontruction: we use c ordering, right axes changes fastest"
        )
        for i in reversed(range(ndim)):
            if i > 0:
                code.writeline(f"tile_id{i} = tile_id % num_tiles{i}")
                code.writeline(f"tile_id //= num_tiles{i}")
            else:
                code.writeline(f"tile_id{i} = tile_id")
        code.newline()

        # offsets
        for i in range(ndim):
            code.writeline(
                f"offsets{i} = tile_id{i} * tile_size{i} + tl.arange(0, tile_size{i})"
            )

        # masks
        for i in range(ndim):
            code.writeline(f"mask{i} = offsets{i} < s{i}")
        masks = tuple(f"mask{i}{_broadcast_vec(i, ndim)}" for i in range(ndim))
        mask_combine = " & ".join(masks)
        code.writeline(f"mask = {mask_combine}")

        # loads
        code.writeline("# loads")
        for i in range(schema.num_input_tensors()):
            offsets = tuple(
                f"offsets{j}{_broadcast_vec(j, ndim)} * in{i}_stride{j}"
                for j in range(ndim)
            )
            offset_combine = " + ".join(offsets)
            code.writeline(
                f"in{i} = tl.load(in{i}_ptr + {offset_combine}, mask=mask).to(in{i}_ptr.type.element_ty)"
            )

        code.newline()

        # compute
        # TODO: sepearate this part
        inputs_to_scalar_fn = [self.input_name(i) for i in range(schema.num_inputs())]
        outputs_to_scalar_fn = [
            self.output_name(i) for i in range(schema.num_output_tensors())
        ]
        inputs_to_scalar_fn = _cs(inputs_to_scalar_fn)
        outputs_to_scalar_fn = _cs(outputs_to_scalar_fn)

        code.writeline("# compute")
        code.writeline(
            f"{outputs_to_scalar_fn} = {self.fn_name}({inputs_to_scalar_fn})"
        )
        code.newline()

        # stores
        for i in range(schema.num_output_tensors()):
            offsets = tuple(
                f"offsets{j}{_broadcast_vec(j, ndim)} * out{i}_stride{j}"
                for j in range(ndim)
            )
            offset_combine = " + ".join(offsets)
            code.writeline(
                f"in{i} = tl.store(out{i}_ptr + {offset_combine}, out{i}, mask=mask)"
            )

    def gen_body_gsl_without_bptr(self, code):
        code.writeline("num_ctas = tl.num_programs(0).to(tl.int64)")
        code.writeline("for j in range(0, tiles_per_cta):")
        with code.indent():
            code.writeline("tile_id = pid + j * num_ctas")
            self.gen_body_one_tile_per_cta_without_bptr(code)

    def codegen_nd_tile_with_bptr(self, code):
        """Generate kernel nd tile & 1d grid with gsl support with block pointer."""
        self.gen_import_function(code)
        self.gen_decorators(code)
        self.gen_signature(code, with_block_pointer=True)

        # function body for rank-0
        if self.ndim == 0:
            with code.indent():
                self.gen_body_for_0d(code)
            return code

        with code.indent():
            if self._use_trident_explicit_layout:
                for i in range(self.fx.num_input_tensors()):
                    code.writeline(f"in{i}_ptr = in{i}_ptr + in{i}_offset")
                for i in range(self.fx.num_output_tensors()):
                    code.writeline(f"out{i}_ptr = out{i}_ptr + out{i}_offset")
            code.writeline("pid = tl.program_id(0).to(tl.int64)")
            self.gen_num_tiles(code)
            # monolitic kernel: one_tile_per_cta, it may requires a very large grid to compute
            code.writeline("if one_tile_per_cta: # monolitic kernel style")
            with code.indent():
                code.writeline("tile_id = pid")
                self.gen_body_one_tile_per_cta_with_bptr(code)
            # https://developer.nvidia.com/blog/cuda-pro-tip-write-flexible-kernels-grid-stride-loops/
            code.writeline("else: # grid-stride-loop style kernel")
            with code.indent():
                self.gen_body_gsl_with_bptr(code)
        code.newline()
        return code

    def codegen_nd_tile_without_bptr(self, code):
        self.gen_import_function(code)
        self.gen_decorators(code)
        self.gen_signature(code, with_block_pointer=False)

        # function body for rank-0
        if self.ndim == 0:
            with code.indent():
                self.gen_body_for_0d(code)
            return code

        with code.indent():
            if self._use_trident_explicit_layout:
                for i in range(self.fx.num_input_tensors()):
                    code.writeline(f"in{i}_ptr = in{i}_ptr + in{i}_offset")
                for i in range(self.fx.num_output_tensors()):
                    code.writeline(f"out{i}_ptr = out{i}_ptr + out{i}_offset")
            code.writeline("pid = tl.program_id(0).to(tl.int64)")
            self.gen_num_tiles(code)
            # monolitic kernel: one_tile_per_cta, it may requires a very large grid to compute
            code.writeline("if one_tile_per_cta: # monolitic kernel style")
            with code.indent():
                code.writeline("tile_id = pid")
                self.gen_body_one_tile_per_cta_without_bptr(code)
            # https://developer.nvidia.com/blog/cuda-pro-tip-write-flexible-kernels-grid-stride-loops/
            code.writeline("else: # grid-stride-loop style kernel")
            with code.indent():
                self.gen_body_gsl_without_bptr(code)
        code.newline()
        return code

    def codegen_nd_tile(self, code):
        use_block_pointer = self.config.prefer_block_pointer
        if use_block_pointer:
            self.codegen_nd_tile_with_bptr(code)
        else:
            self.codegen_nd_tile_without_bptr(code)
        return code

    def gen_body_one_tile_per_cta_1d_tile(self, code):
        ndim = self.ndim
        schema = self.fx

        # tile id
        code.writeline("tid = tile_id * tile_size + tl.arange(0, tile_size)")
        code.writeline("mask = tid < num_tasks")

        # multi index reconstruction
        for i in reversed(range(ndim)):
            if i > 0:
                code.writeline(f"i{i} = tid % s{i}")
                code.writeline(f"tid //= s{i}")
            else:
                code.writeline(f"i{i} = tid")
        code.newline()

        # loads
        code.writeline("# loads")
        for i in range(schema.num_input_tensors()):
            offsets = tuple(f"i{j} * in{i}_stride{j}" for j in range(ndim))
            offset_combine = " + ".join(offsets)
            code.writeline(
                f"in{i} = tl.load(in{i}_ptr + {offset_combine}, mask=mask).to(in{i}_ptr.type.element_ty)"
            )

        code.newline()

        # compute
        # TODO: sepearate this part
        inputs_to_scalar_fn = [self.input_name(i) for i in range(schema.num_inputs())]
        outputs_to_scalar_fn = [
            self.output_name(i) for i in range(schema.num_output_tensors())
        ]
        inputs_to_scalar_fn = _cs(inputs_to_scalar_fn)
        outputs_to_scalar_fn = _cs(outputs_to_scalar_fn)

        code.writeline("# compute")
        code.writeline(
            f"{outputs_to_scalar_fn} = {self.fn_name}({inputs_to_scalar_fn})"
        )
        code.newline()

        # stores
        for i in range(schema.num_output_tensors()):
            offsets = tuple(f"i{j} * out{i}_stride{j}" for j in range(ndim))
            offset_combine = " + ".join(offsets)
            code.writeline(
                f"in{i} = tl.store(out{i}_ptr + {offset_combine}, out{i}, mask=mask)"
            )

    def gen_body_gsl_1d_tile(self, code):
        code.writeline("num_ctas = tl.num_programs(0).to(tl.int64)")
        code.writeline("for j in range(0, tiles_per_cta):")
        with code.indent():
            code.writeline("tile_id = pid + j * num_ctas")
            self.gen_body_one_tile_per_cta_1d_tile(code)

    def codegen_1d_tile(self, code):
        """Generate kernel 1d tile & 1d grid with gsl support."""
        self.gen_import_function(code)
        self.gen_decorators(code)
        self.gen_signature_1d_tile(code)

        # function body for rank-0
        if self.ndim == 0:
            with code.indent():
                self.gen_body_for_0d(code)
            return code

        with code.indent():
            code.writeline("pid = tl.program_id(0).to(tl.int64)")
            # code.writeline("num_ctas = te.num_programs(0)")
            # monolitic kernel: one_tile_per_cta, it may requires a very large grid to compute
            code.writeline("if one_tile_per_cta: # monolitic kernel style")
            with code.indent():
                code.writeline("tile_id = pid")
                self.gen_body_one_tile_per_cta_1d_tile(code)
            # https://developer.nvidia.com/blog/cuda-pro-tip-write-flexible-kernels-grid-stride-loops/
            code.writeline("else: # grid-stride-loop style kernel")
            with code.indent():
                self.gen_body_gsl_1d_tile(code)
        code.newline()
        return code


class WrapperGenerator:
    def __init__(
        self,
        function_schema: FunctionSchema,
        jit_fn_name: str,
        ndim: int,
        name: str,
        config: CodeGenConfig,
        specialize_contiguous_strides: bool = False,
    ):
        self.fx = function_schema
        self.jit_fn_name = jit_fn_name
        self.ndim = ndim
        self.name = name
        self.config = config
        self.specialize_contiguous_strides = specialize_contiguous_strides
        self._use_trident_explicit_layout = (
            self.config.enable_trident_jit
            and not self.specialize_contiguous_strides
            and self.ndim > 0
        )

    def input_name(self, i):
        is_tensor = self.fx.is_tensor(i)
        name = "in" if is_tensor else "val"
        index = self.fx.input_index(i)
        return f"{name}{index}"

    def output_name(self, i):
        return f"out{i}"

    def gen_trident_decorator(self, code: IndentedBuffer):
        decorator = "@trident.jit"
        if not self.config.trident_dynamic:
            decorator += "(dynamic=False)"
        code.writeline(decorator)

    def gen_signature(
        self,
        code: IndentedBuffer,
        *,
        name: Optional[str] = None,
        include_launch_metadata: bool = False,
    ):
        # TODO: check if triton handles constexprs transitively
        schema = self.fx
        params: List[str] = []
        for i in range(schema.num_inputs()):
            if schema.is_tensor(i):
                tensor_type = (
                    "torch.Tensor"
                    if include_launch_metadata
                    else "Union[torch.Tensor, StridedBuffer]"
                )
                params.append(f"{self.input_name(i)}: {tensor_type}")
            else:
                arg_type = schema.input_type(i)
                if arg_type is not None:
                    params.append(f"{self.input_name(i)}: {_type_name(arg_type)}")
                else:
                    params.append(f"{self.input_name(i)}")
        # NOTE: [the wrapper's signature and rules for passing parameters ]
        # input params: must be passed by position, since the names are renamed to
        # in0, in1, val0, val1, ..., So passing these parameters by keyword is wierd
        # So we enforce that these parameters must be passed by position.
        # maybe we can fix it later
        # output parameters: must be passed by keyword, since the scalar function
        # do not have output parameters(think of it as some scalar function, output
        # parameter does not make sense in this case.) They are added to allow destination
        # passing style API. Output parameter is convenient in cases where we want
        # to use some pre-defiend outputs(especially when they are some views of other
        # tensors). We emphasize that these parameters are added in-addition, we enforce
        # that they be passed by keyword. After all, out0, out1, ... does not mismatch
        # names form the scalar function, since it does not have output parameters.
        # NOTE: we intentionally omit the "/" positional-only separator here to
        # ensure Dynamo (used by Trident) can correctly capture scalar args into
        # kernel_side_table. Without it, positional-only args like val0 are not
        # exported and cause "missing runtime argument" errors during import.
        # For the internal Trident launch helper (include_launch_metadata=True),
        # keep all arguments positional-or-keyword (no "*") so Trident's
        # arity-specialized _fast_call path is enabled.
        if not include_launch_metadata:
            params.append("*")  # output params must be passed by keyword

        out_tensor_type = (
            "torch.Tensor"
            if include_launch_metadata
            else "Union[torch.Tensor, StridedBuffer]"
        )
        for i in range(schema.num_output_tensors()):
            params.append(f"{self.output_name(i)}: {out_tensor_type}")
        if include_launch_metadata:
            if self._use_trident_explicit_layout:
                for kind, count in (
                    ("in", schema.num_input_tensors()),
                    ("out", schema.num_output_tensors()),
                ):
                    for i in range(count):
                        params.append(f"{kind}{i}_offset: int")
                        params.extend(
                            f"{kind}{i}_stride{j}: int" for j in range(self.ndim)
                        )
                params.extend(f"shape{j}: int" for j in range(self.ndim))
            if self.config.prefer_block_pointer:
                for kind, count in (
                    ("in", schema.num_input_tensors()),
                    ("out", schema.num_output_tensors()),
                ):
                    for i in range(count):
                        params.extend(
                            f"{kind}{i}_stride_order{j}: int" for j in range(self.ndim)
                        )
            params.extend(f"tile_size{j}: int" for j in range(self.ndim))
        code.writeline(f"def {name or self.name}({_cs(params)}): ")

    def gen_launch_metadata_wrapper(self, code: IndentedBuffer, inner_name: str):
        """Prepare concrete launch metadata outside the captured graph and
        decompose any StridedBuffer into pure torch.Tensor + explicit layout ints."""
        self.gen_signature(code)
        with code.indent():
            schema = self.fx
            self.gen_docstring(code)
            self.gen_same_shape_check(code)
            self.gen_shape(code)
            code.writeline("if out0.numel() == 0:")
            with code.indent():
                self.gen_return(code)
            self.gen_tile_sizes(code)
            if self._use_trident_explicit_layout:
                for kind, count in (
                    ("in", schema.num_input_tensors()),
                    ("out", schema.num_output_tensors()),
                ):
                    for i in range(count):
                        var = f"{kind}{i}"
                        code.writeline(f"if type({var}) is torch.Tensor:")
                        with code.indent():
                            code.writeline(f"{var}_strides = {var}.stride()")
                            code.writeline(f"{var}_offset = 0")
                            code.writeline(f"{var}_base = {var}")
                        code.writeline(f"elif type({var}) is StridedBuffer:")
                        with code.indent():
                            code.writeline(f"{var}_strides = {var}._strides")
                            code.writeline(f"{var}_offset = {var}.offset")
                            code.writeline(f"{var}_base = {var}._base")
                        code.writeline("else:")
                        with code.indent():
                            code.writeline(f"{var}_strides = {var}.stride()")
                            code.writeline(
                                f"{var}_offset = {var}.offset "
                                f"if isinstance({var}, StridedBuffer) else 0"
                            )
                            code.writeline(
                                f"{var}_base = {var}.unwrap() "
                                f"if isinstance({var}, StridedBuffer) else {var}"
                            )
                        if self.config.prefer_block_pointer:
                            code.writeline(
                                f"{var}_stride_order = _pw_fast_stride_order({var}_strides)"
                            )

            call_args = [
                f"{self.input_name(i)}_base"
                if (self._use_trident_explicit_layout and schema.is_tensor(i))
                else self.input_name(i)
                for i in range(schema.num_inputs())
            ]
            for i in range(schema.num_output_tensors()):
                call_args.append(
                    f"out{i}_base" if self._use_trident_explicit_layout else f"out{i}"
                )
            if self._use_trident_explicit_layout:
                for kind, count in (
                    ("in", schema.num_input_tensors()),
                    ("out", schema.num_output_tensors()),
                ):
                    for i in range(count):
                        call_args.append(f"{kind}{i}_offset")
                        for j in range(self.ndim):
                            call_args.append(f"{kind}{i}_strides[{j}]")
                for j in range(self.ndim):
                    call_args.append(f"shape[{j}]")
            if self.config.prefer_block_pointer:
                for kind, count in (
                    ("in", schema.num_input_tensors()),
                    ("out", schema.num_output_tensors()),
                ):
                    for i in range(count):
                        for j in range(self.ndim):
                            call_args.append(
                                "0"
                                if self.specialize_contiguous_strides
                                else f"{kind}{i}_stride_order[{j}]"
                            )
            for j in range(self.ndim):
                call_args.append(f"tile_sizes[{j}]")
            code.writeline(f"{inner_name}({_cs(call_args)})")
            self.gen_return(code)
        code.newline()

    def gen_docstring(self, code: IndentedBuffer):
        schema = self.fx
        doc = f'"""Generated wrapper function with {schema.signature(outputs_in_arg=True)}"""'
        code.writeline(doc)

    def gen_same_shape_check(self, code: IndentedBuffer):
        schema: FunctionSchema = self.fx
        params = [f"in{i}.shape" for i in range(schema.num_input_tensors())] + [
            f"out{i}.shape" for i in range(schema.num_output_tensors())
        ]
        check: str = " == ".join(params)
        code.writeline(f"assert {check}, 'operand shapes mismatch'")

    def _fill_scalar_fixed_tiles(self):
        # Hopper+ fill_scalar tuning. Other vendors report unrelated "major"
        # numbers from get_device_capability (e.g. ROCm gfx1201 -> 12).
        import flag_gems

        major, _ = get_device_capability()
        return (
            self.name.find("fill_scalar") != -1
            and flag_gems.vendor_name == "nvidia"
            and major >= 9
        )

    def gen_shape(self, code: IndentedBuffer):
        shape = (
            "(out0.numel(),)" if self.specialize_contiguous_strides else "out0.shape"
        )
        code.writeline(f"shape = {shape}")

    def gen_tile_sizes(self, code: IndentedBuffer):
        """Select compile-time tile sizes from the concrete outer shape."""
        max_tile_size = self.config.max_tile_size
        if _tensor_inputs_all_complex(self.fx):
            max_tile_size = max_tile_size // 2
        if self._fill_scalar_fixed_tiles():
            code.writeline(f"tile_sizes = tuple([1] * {self.ndim - 1} + [64])")
        else:
            code.writeline(
                f"tile_sizes = _pw_fast_tile_size({max_tile_size}, shape)"
            )

    def gen_task_partition(self, code: IndentedBuffer):
        code.writeline("# task partitioning")
        ndim = self.ndim
        if ndim == 0:
            code.writeline("num_warps = 1")
            code.writeline("num_ctas = 1")
        else:
            self.gen_shape(code)
            code.writeline("num_tasks = out0.numel()")
            code.writeline("if num_tasks == 0:")
            with code.indent():
                self.gen_return(code)
            fill_fixed = self._fill_scalar_fixed_tiles()
            self.gen_tile_sizes(code)
            code.writeline("tile_size = math.prod(tile_sizes)")
            code.writeline(
                "num_tiles = math.prod([triton.cdiv(size, tile_size) for size, tile_size in zip(shape, tile_sizes)])"
            )

            max_grid_size0 = self.config.max_grid_size[0]
            if self.config.balance_grid:
                code.writeline(
                    f"num_ctas, tiles_per_cta = _balanced_grid_partition(num_tiles, {max_grid_size0})"
                )
            else:
                if fill_fixed:
                    code.writeline("num_ctas = num_tiles")
                else:
                    code.writeline(f"num_ctas = min({max_grid_size0}, num_tiles)")

                code.writeline("tiles_per_cta = triton.cdiv(num_tiles, num_ctas)")
            code.writeline("num_warps = heuristics_for_num_warps(tile_size)")
            code.writeline("one_tile_per_cta = tiles_per_cta==1")
        code.writeline("grid = (num_ctas, 1, 1)")

    def gen_dynamic_task_partition(self, code: IndentedBuffer):
        """Derive exact launch sizes inside Trident from symbolic tensor shapes."""
        code.writeline("# dynamic task partitioning")
        if self._use_trident_explicit_layout:
            shape_elems = _cs(f"shape{i}" for i in range(self.ndim))
            code.writeline(f"shape = ({shape_elems},)")
            code.writeline("num_tasks = math.prod(shape)")
        else:
            self.gen_shape(code)
            code.writeline("num_tasks = out0.numel()")
        code.writeline("if num_tasks == 0:")
        with code.indent():
            self.gen_return(code)
        tile_sizes = _cs(f"tile_size{i}" for i in range(self.ndim))
        code.writeline(f"tile_sizes = ({tile_sizes},)")
        code.writeline("tile_size = math.prod(tile_sizes)")
        code.writeline(
            "num_tiles = math.prod([triton.cdiv(size, tile_size) "
            "for size, tile_size in zip(shape, tile_sizes)])"
        )
        max_grid_size0 = self.config.max_grid_size[0]
        if self.config.balance_grid:
            code.writeline(
                f"num_ctas, tiles_per_cta = _balanced_grid_partition(num_tiles, {max_grid_size0})"
            )
        else:
            if self._fill_scalar_fixed_tiles():
                code.writeline("num_ctas = num_tiles")
            else:
                code.writeline(f"num_ctas = min({max_grid_size0}, num_tiles)")
            code.writeline("tiles_per_cta = triton.cdiv(num_tiles, num_ctas)")
        code.writeline("num_warps = heuristics_for_num_warps(tile_size)")
        code.writeline("one_tile_per_cta = tiles_per_cta == 1")
        code.writeline("grid = (num_ctas, 1, 1)")

    def gen_task_partition_1d(self, code: IndentedBuffer):
        code.writeline("# task partitioning")
        ndim = self.ndim
        if ndim == 0:
            code.writeline("num_warps = 1")
            code.writeline("num_ctas = 1")
        else:
            self.gen_shape(code)
            code.writeline("num_tasks = out0.numel()")
            code.writeline("if num_tasks == 0:")
            with code.indent():
                self.gen_return(code)
            max_tile_size = self.config.max_tile_size
            if _tensor_inputs_all_complex(self.fx):
                max_tile_size = max_tile_size // 2
            fill_fixed = self._fill_scalar_fixed_tiles()
            if fill_fixed:
                code.writeline("tile_sizes = tuple([1024])")
            else:
                code.writeline(
                    f"tile_sizes = heuristics_for_tile_size({max_tile_size}, num_tasks)"
                )

            code.writeline("tile_size = tile_sizes[0]")
            code.writeline("num_tiles = triton.cdiv(num_tasks, tile_size)")

            max_grid_size0 = self.config.max_grid_size[0]
            if self.config.balance_grid:
                code.writeline(
                    f"num_ctas, tiles_per_cta = _balanced_grid_partition(num_tiles, {max_grid_size0})"
                )
            else:
                if fill_fixed:
                    code.writeline("num_ctas = num_tiles")
                else:
                    code.writeline(f"num_ctas = min({max_grid_size0}, num_tiles)")

                code.writeline("tiles_per_cta = triton.cdiv(num_tiles, num_ctas)")
            code.writeline("num_warps = heuristics_for_num_warps(tile_size)")
            code.writeline("one_tile_per_cta = tiles_per_cta==1")
        code.writeline("grid = (num_ctas, 1, 1)")

    def gen_kernel_launch(
        self,
        code: IndentedBuffer,
        *,
        precomputed_launch_metadata: bool = False,
    ):
        schema = self.fx
        ndim = self.ndim

        with_block_pointer = self.config.prefer_block_pointer
        explicit_layout = precomputed_launch_metadata and self._use_trident_explicit_layout

        code.writeline("# kernel launch")
        if not explicit_layout:
            for i in range(schema.num_input_tensors()):
                code.writeline(f"in{i}_strides = in{i}.stride()")
                if not with_block_pointer or precomputed_launch_metadata:
                    continue
                if ndim >= 2:
                    code.writeline(
                        f"in{i}_stride_order = _pw_fast_stride_order(in{i}_strides)"
                    )
                else:
                    code.writeline(f"in{i}_stride_order = (0,)")
            for i in range(schema.num_output_tensors()):
                code.writeline(f"out{i}_strides = out{i}.stride()")
                if not with_block_pointer or precomputed_launch_metadata:
                    continue
                if ndim >= 2:
                    code.writeline(
                        f"out{i}_stride_order = _pw_fast_stride_order(out{i}_strides)"
                    )
                else:
                    code.writeline(f"out{i}_stride_order = (0,)")

        code.writeline("with torch_device_fn.device(in0.device.index):")
        with code.indent():
            code.writeline(f"{self.jit_fn_name}[grid](")
            with code.indent():
                params = []
                # NOTE: WRAP
                for i in range(schema.num_inputs()):
                    if schema.is_tensor(i):
                        params.append(f"{self.input_name(i)}")
                    else:
                        params.append(self.input_name(i))
                for i in range(schema.num_output_tensors()):
                    params.append(f"{self.output_name(i)}")

                code.writeline(f"{_cs(params)},")

                if explicit_layout:
                    offset_args = _cs(
                        [f"in{i}_offset" for i in range(schema.num_input_tensors())]
                        + [
                            f"out{i}_offset"
                            for i in range(schema.num_output_tensors())
                        ]
                    )
                    code.writeline(f"{offset_args}, # element offsets")

                if ndim > 0:
                    for i in range(schema.num_input_tensors()):
                        s = ", ".join(
                            (
                                "1"
                                if self.specialize_contiguous_strides
                                else (
                                    f"in{i}_stride{j}"
                                    if explicit_layout
                                    else f"in{i}_strides[{j}]"
                                )
                            )
                            for j in range(ndim)
                        )
                        code.writeline(f"{s}, # stride for in{i}")
                        if not with_block_pointer:
                            continue
                        order = ", ".join(
                            (
                                f"in{i}_stride_order{j}"
                                if precomputed_launch_metadata
                                else f"in{i}_stride_order[{j}]"
                            )
                            for j in range(ndim)
                        )
                        code.writeline(f"{order}, # stride order for in{i}")

                    for i in range(schema.num_output_tensors()):
                        s = ", ".join(
                            (
                                "1"
                                if self.specialize_contiguous_strides
                                else (
                                    f"out{i}_stride{j}"
                                    if explicit_layout
                                    else f"out{i}_strides[{j}]"
                                )
                            )
                            for j in range(ndim)
                        )
                        code.writeline(f"{s}, # stride for out{i}")
                        if not with_block_pointer:
                            continue
                        order = ", ".join(
                            (
                                f"out{i}_stride_order{j}"
                                if precomputed_launch_metadata
                                else f"out{i}_stride_order[{j}]"
                            )
                            for j in range(ndim)
                        )
                        code.writeline(f"{order}, # stride orderfor out{i}")

                    shape_args: str = ", ".join(f"shape[{i}]" for i in range(ndim))
                    code.writeline(f"{shape_args}, # task indexing space")
                    code.writeline("num_tasks, # num tasks")
                    code.writeline("tiles_per_cta=tiles_per_cta, # tiles_per_cta")
                    for i in range(ndim):
                        value = (
                            f"tile_size{i}"
                            if precomputed_launch_metadata
                            else f"tile_sizes[{i}]"
                        )
                        code.writeline(f"tile_size{i}={value},")
                    code.writeline("one_tile_per_cta=one_tile_per_cta,")
                code.writeline("num_warps=num_warps,")
            code.writeline(")")

    def gen_kernel_launch_1d(
        self,
        code: IndentedBuffer,
    ):
        schema = self.fx
        ndim = self.ndim

        code.writeline("# kernel launch")
        for i in range(schema.num_input_tensors()):
            code.writeline(f"in{i}_strides = in{i}.stride()")
        for i in range(schema.num_output_tensors()):
            code.writeline(f"out{i}_strides = out{i}.stride()")

        code.writeline("with torch_device_fn.device(in0.device.index):")
        with code.indent():
            code.writeline(f"{self.jit_fn_name}[grid](")
            with code.indent():
                params = []
                # NOTE: WRAP
                for i in range(schema.num_inputs()):
                    if schema.is_tensor(i):
                        params.append(f"{self.input_name(i)}")
                    else:
                        params.append(self.input_name(i))
                for i in range(schema.num_output_tensors()):
                    params.append(f"{self.output_name(i)}")

                code.writeline(f"{_cs(params)},")

                if ndim > 0:
                    for i in range(schema.num_input_tensors()):
                        s = ", ".join(
                            (
                                "1"
                                if self.specialize_contiguous_strides
                                else f"in{i}_strides[{j}]"
                            )
                            for j in range(ndim)
                        )
                        code.writeline(f"{s}, # stride for in{i}")
                    for i in range(schema.num_output_tensors()):
                        s = ", ".join(
                            (
                                "1"
                                if self.specialize_contiguous_strides
                                else f"out{i}_strides[{j}]"
                            )
                            for j in range(ndim)
                        )
                        code.writeline(f"{s}, # stride for out{i}")

                    shape_args: str = ", ".join(f"shape[{i}]" for i in range(ndim))
                    code.writeline(f"{shape_args}, # task indexing space")
                    code.writeline("num_tasks, # num tasks")
                    code.writeline("tiles_per_cta=tiles_per_cta, # tiles_per_cta")
                    code.writeline("tile_size=tile_size,")
                    code.writeline("one_tile_per_cta=one_tile_per_cta,")
                code.writeline("num_warps=num_warps,")
            code.writeline(")")

    def gen_return(self, code: IndentedBuffer):
        return_exprs = _cs(f"out{i}" for i in range(self.fx.num_output_tensors()))
        code.writeline(f"return {return_exprs}")

    def codegen_nd_tile(self, code):
        split_stride_order = self._use_trident_explicit_layout or (
            self.config.enable_trident_jit
            and self.specialize_contiguous_strides
            and self.ndim >= 1
        )
        if split_stride_order:
            inner_name = f"{self.name}_launch"
            self.gen_launch_metadata_wrapper(code, inner_name)
            self.gen_trident_decorator(code)
            self.gen_signature(code, name=inner_name, include_launch_metadata=True)
        else:
            if self.config.enable_trident_jit:
                self.gen_trident_decorator(code)
            self.gen_signature(code)

        with code.indent():
            if split_stride_order:
                self.gen_docstring(code)
                if not self._use_trident_explicit_layout:
                    self.gen_same_shape_check(code)
                self.gen_dynamic_task_partition(code)
            else:
                self.gen_docstring(code)
                self.gen_same_shape_check(code)
                self.gen_task_partition(code)
            self.gen_kernel_launch(code, precomputed_launch_metadata=split_stride_order)
            self.gen_return(code)
        code.newline()
        return code

    def codegen_1d_tile(self, code):
        if self.config.enable_trident_jit:
            self.gen_trident_decorator(code)
        self.gen_signature(code)

        with code.indent():
            self.gen_docstring(code)
            self.gen_same_shape_check(code)
            self.gen_task_partition_1d(code)
            self.gen_kernel_launch_1d(code)
            self.gen_return(code)
        code.newline()
        return code


class ModuleGenerator:
    def __init__(
        self,
        function_schema: FunctionSchema,
        scalar_fn: triton.JITFunction,
        ndim: int,
        jit_fn_name: str,
        wrapper_name: str,
        config: CodeGenConfig,
        specialize_contiguous_strides: bool = False,
    ):
        self.config = config
        self.scalar_fn = scalar_fn
        self.wrapper_gen = WrapperGenerator(
            function_schema,
            jit_fn_name,
            ndim,
            wrapper_name,
            config,
            specialize_contiguous_strides,
        )
        self.kernel_gen = KernelGenerator(
            function_schema,
            scalar_fn,
            ndim,
            jit_fn_name,
            config,
            specialize_contiguous_strides,
        )

    @staticmethod
    def _collect_jit_deps(scalar_fn):
        """Collect extra imports and local @triton.jit helper sources.

        Parses the source module where scalar_fn is defined using AST.
        Returns a tuple of:
          - extra_imports: dict of module_path -> set of names
          - local_sources: list of source strings for local @triton.jit
            functions (those NOT decorated with @pointwise_dynamic)
        """
        import ast
        import inspect

        py_fn = getattr(scalar_fn, "fn", scalar_fn)
        module_name = getattr(py_fn, "__module__", None)
        if not module_name:
            return {}, []
        try:
            mod = importlib.import_module(module_name)
            source_file = inspect.getfile(mod)
        except (ImportError, TypeError, OSError):
            return {}, []
        try:
            with open(source_file) as f:
                module_source = f.read()
            source_lines = module_source.splitlines(keepends=True)
            tree = ast.parse(module_source)
        except (OSError, SyntaxError):
            return {}, []

        # Collect non-standard import-from lines
        ALREADY_IMPORTED = {
            "math",
            "typing",
            "torch",
            "triton",
            "triton.language",
            "flag_gems.utils.shape_utils",
            "flag_gems.utils.tensor_wrapper",
            "flag_gems.utils.libentry",
            "flag_gems.utils",
            "flag_gems.runtime",
            "flag_gems.utils.pointwise_dynamic",
        }
        extra_imports = {}
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                target_module = node.module
                if node.level > 0:
                    pkg_parts = module_name.split(".")
                    if len(pkg_parts) > node.level:
                        target_module = ".".join(
                            pkg_parts[: -node.level] + [node.module]
                        )
                    else:
                        continue
                if target_module in ALREADY_IMPORTED:
                    continue
                names = {alias.name for alias in node.names}
                extra_imports.setdefault(target_module, set()).update(names)

        # Collect local @triton.jit functions (without @pointwise_dynamic)
        def _has_decorator(func_node, name):
            for dec in func_node.decorator_list:
                src = "".join(source_lines[dec.lineno - 1 : dec.end_lineno])
                if name in src:
                    return True
            return False

        def _extract_source(func_node):
            start = func_node.lineno - 1
            if func_node.decorator_list:
                start = func_node.decorator_list[0].lineno - 1
            end = func_node.end_lineno
            return "".join(source_lines[start:end])

        local_sources = []
        for node in ast.iter_child_nodes(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            if not _has_decorator(node, "triton.jit") and not _has_decorator(
                node, "jit"
            ):
                continue
            if _has_decorator(node, "pointwise_dynamic"):
                continue
            local_sources.append(_extract_source(node))

        return extra_imports, local_sources

    def generate_imports(self, code: IndentedBuffer) -> IndentedBuffer:
        code.writeline("import math")
        code.writeline("from typing import Union")
        code.writeline("import torch")
        code.writeline("import triton")
        code.writeline("from triton import language as tl")
        code.newline()
        code.writeline("from flag_gems.utils.shape_utils import (")
        code.writeline("    heuristics_for_tile_size,")
        code.writeline("    heuristics_for_num_warps,")
        code.writeline("    stride_order,")
        code.writeline(")")
        code.writeline("from flag_gems.utils.tensor_wrapper import StridedBuffer")
        code.writeline("from flag_gems.utils.libentry import libentry")
        code.writeline("from flag_gems.runtime import torch_device_fn")
        code.writeline(
            "from flag_gems.utils.pointwise_dynamic import ("
            "_pw_fast_tile_size, _pw_fast_stride_order)"
        )
        if self.config.balance_grid:
            code.writeline(
                "from flag_gems.utils.pointwise_dynamic import _balanced_grid_partition"
            )

        if self.config.enable_trident_jit:
            code.writeline("import trident")
            code.newline()

        # Generate extra imports and local JIT deps of the scalar function
        jit_dep_imports, local_jit_sources = self._collect_jit_deps(self.scalar_fn)
        for module_path, names in sorted(jit_dep_imports.items()):
            sorted_names = ", ".join(sorted(names))
            code.writeline(f"from {module_path} import {sorted_names}")

        code.newline()
        code.newline()

        # Emit local @triton.jit helper functions
        for source in local_jit_sources:
            for line in source.splitlines():
                code.writeline(line)
            code.newline()

        return code

    def codegen(self, code: IndentedBuffer):
        code = self.generate_imports(code)
        if self.config.prefer_1d_tile:
            code = self.wrapper_gen.codegen_1d_tile(code)
            code = self.kernel_gen.codegen_1d_tile(code)
        else:
            code = self.wrapper_gen.codegen_nd_tile(code)
            code = self.kernel_gen.codegen_nd_tile(code)
        return code


@dataclass
class KernelInfo:
    """Information about a generated kernel for C++ integration."""

    file_path: str
    kernel_name: str
    wrapper_name: str
    ndim: int


@dataclass(frozen=True)
class PointwiseKernelMaterialization:
    """Immutable handle to one generated pointwise kernel family.

    ``PointwiseDynamicFunction.instantiate`` historically returned only the
    generated Python launcher.  PT2 integration also needs the generated
    tensor-level kernel, but reconstructing it from ``wrapper.__globals__``
    would make compiler integration depend on a code-generation detail.  This
    record is the supported bridge: materialization remains Python control
    plane work, while the saved ``jit_function`` can be passed to
    ``torch.library.wrap_triton`` after the Dynamo boundary.

    The record snapshots every code-generation/launch-policy field that can
    affect the generated ABI.  It deliberately contains no Tensor, data
    pointer, output allocation, shape value, or launch grid.
    """

    cache_key: str
    ndim: int
    wrapper: Callable
    entry: Any
    jit_function: JITFunction
    kernel_info: KernelInfo
    runtime_chain: Tuple[str, ...]
    max_tile_size: int
    max_grid_size: Tuple[int, int, int]
    max_num_warps_per_cta: int
    prefer_block_pointer: bool
    prefer_1d_tile: bool


class ComplexMode(Enum):
    NONE = auto()
    ELEMENTWISE = auto()  # add/sub: view_as_real → same kernel → view_as_complex
    CROSS = auto()  # mul/div: split ar/ai/br/bi → cross_kernel


@dataclass
class ComplexStrategy:
    mode: ComplexMode = ComplexMode.NONE
    cross_kernel: object = None
    tensorize_scalars: bool = False
    fallback_target: object = None


_REAL_TO_COMPLEX = {
    torch.float16: torch.complex32,
    torch.bfloat16: torch.complex32,
    torch.float32: torch.complex64,
    torch.float64: torch.complex128,
}


class PointwiseDynamicFunction:
    """Utility to generate function for general pointwise operation. It generate wrapper & JITFunction
    which are specialized according to the rank of the task space(the broadcasted shape of all input tensors).
    The generated code are written out to the cache directory (defaults to ~/.flaggems).
    """

    def __init__(
        self,
        op_desc: FunctionSchema,
        scalar_fn: JITFunction,
        config=None,
        enable_trident: bool = False,
    ):
        self.fx = op_desc

        assert isinstance(scalar_fn, JITFunction)
        self._scalar_fn = scalar_fn
        self._scalar_fn_cache_key = scalar_fn.cache_key
        self.pid = os.getpid()

        self.config: CodeGenConfig = copy.copy(config or get_codegen_config())
        if enable_trident:
            self.config.enable_trident_jit = True

        # instantiated & cached overloads
        self.overloads: Mapping[str, Callable] = {}
        # cached kernel info for C++ integration
        self._kernel_info_cache: Mapping[str, KernelInfo] = {}
        # compiler-facing generated kernel handles.  These are populated by
        # the same instantiate() call as ``overloads``; PT2 never codegens a
        # second mathematical kernel.
        self._materialization_cache: Mapping[str, PointwiseKernelMaterialization] = {}

        # complex dispatch support
        self.complex_strategy = ComplexStrategy()
        self._operand_indices = self._infer_operand_indices()

        # Graph capture output buffer pool.
        # During a warmup run (non-capture), allocated outputs are recorded here
        # keyed by (shape, dtype, device_str).  During a subsequent graph capture
        # the same buffers are reused so that no dynamic allocation is needed.
        self._capture_output_pool: dict = {}

        # Precomputed schema metadata and caches for the integrated Trident
        # contiguous fast path (allocation + tile selection + launch in Trident).
        self._num_inputs: int = op_desc.num_inputs()
        self._num_outputs: int = op_desc.num_output_tensors()
        self._tensor_input_indices: Tuple[int, ...] = tuple(
            i for i in range(self._num_inputs) if op_desc.is_tensor(i)
        )
        self._scalar_input_indices: Tuple[int, ...] = tuple(
            i for i in range(self._num_inputs) if not op_desc.is_tensor(i)
        )
        self._expected_scalar_dtypes: Tuple[Tuple[int, type], ...] = tuple(
            (i, op_desc._dtypes[i])
            for i in self._scalar_input_indices
            if op_desc._dtypes is not None and op_desc._dtypes[i] is not None
        )
        self._is_unary_single_tensor: bool = (
            self._num_inputs == 1 and len(self._tensor_input_indices) == 1
        )
        self._is_binary_two_tensors: bool = (
            self._num_inputs == 2 and len(self._tensor_input_indices) == 2
        )
        self._is_binary_tensor_plus_scalar: bool = (
            self._num_inputs == 3
            and self._tensor_input_indices == (0, 1)
            and not self._expected_scalar_dtypes
        )
        self._int32_max: int = torch.iinfo(torch.int32).max
        self._max_tile_size: int = self.config.max_tile_size
        self._half_max_tile: int = self._max_tile_size >> 1
        self._max_one_tile_tasks: int = (
            self._max_tile_size * self.config.max_grid_size[0]
        )
        self._promo_cache: dict = {}
        self._trident_contiguous_alloc_overloads: dict = {}
        self._trident_contiguous_out_overloads: dict = {}
        self._trident_nd_alloc_overloads: dict = {}
        self._unary_alloc_cache: dict = {}
        self._binary_alloc_cache: dict = {}
        self._unary_out_cache: dict = {}
        self._unary_nd_cache: dict = {}
        self._binary_nd_cache: dict = {}
        self._skip_trident_alloc_fast_path: bool = (
            not self._tensor_input_indices
            or self._scalar_fn.__name__.find("fill_scalar") != -1
        )

    # -------------------- operand index inference --------------------

    def _infer_operand_indices(self):
        """Infer operand indices from schema._promotion_methods, done once at init."""
        indices = set()
        for pm in self.fx._promotion_methods:
            for idx in pm[:-1]:
                indices.add(idx)
        return frozenset(indices)

    # -------------------- register_complex --------------------

    def register_complex(
        self, mode, cross_kernel=None, tensorize_scalars=False, fallback_target=None
    ):
        """Register complex number support for this kernel.

        Args:
            mode: ComplexMode.ELEMENTWISE (add/sub) or ComplexMode.CROSS (mul/div).
            cross_kernel: A PointwiseDynamicFunction for cross-term ops (mul/div).
            tensorize_scalars: If True, scalar operands are converted to tensors
                before delegating to fallback_target.
            fallback_target: A PointwiseDynamicFunction (tensor-tensor version)
                to delegate to after tensorizing scalar operands.
        """
        self.complex_strategy = ComplexStrategy(
            mode=mode,
            cross_kernel=cross_kernel,
            tensorize_scalars=tensorize_scalars,
            fallback_target=fallback_target,
        )
        return self

    # -------------------- call entry --------------------

    def __call__(self, *args, **kwargs):
        if not self.config.enable_trident_jit and self._should_use_complex_path(args):
            return self._call_complex_dispatch(*args, **kwargs)
        return self._call_real_impl(*args, **kwargs)

    def _compute_trident_tile_params(self, numel: int) -> Tuple[int, bool]:
        max_tile_size = self.config.max_tile_size
        if numel > self._half_max_tile:
            tile_size = max_tile_size
        elif numel <= 1:
            tile_size = 1
        else:
            tile_size = 1 << (numel - 1).bit_length()
        one_tile = (
            not self.config.balance_grid
            and numel <= tile_size * self.config.max_grid_size[0]
        )
        return tile_size, one_tile

    def _emit_trident_contiguous_launch_body(
        self,
        code: IndentedBuffer,
        jit_fn_name: str,
        in_params: List[str],
        out_args: List[str],
        return_expr: str,
        tile_size: int,
        one_tile: bool,
    ):
        schema = self.fx
        num_warps = heuristics_for_num_warps(tile_size)
        max_grid_size0 = self.config.max_grid_size[0]
        code.writeline("num_tasks = in0.numel()")
        if one_tile:
            code.writeline(f"num_ctas = triton.cdiv(num_tasks, {tile_size})")
            tiles_per_cta_expr = "1"
            one_tile_expr = "True"
        elif self.config.balance_grid:
            code.writeline(f"num_tiles = triton.cdiv(num_tasks, {tile_size})")
            code.writeline(
                f"num_ctas, tiles_per_cta = _balanced_grid_partition(num_tiles, {max_grid_size0})"
            )
            code.writeline("one_tile_per_cta = tiles_per_cta == 1")
            tiles_per_cta_expr = "tiles_per_cta"
            one_tile_expr = "one_tile_per_cta"
        else:
            code.writeline(f"num_tiles = triton.cdiv(num_tasks, {tile_size})")
            code.writeline(f"num_ctas = {max_grid_size0}")
            code.writeline(f"tiles_per_cta = triton.cdiv(num_tiles, {max_grid_size0})")
            tiles_per_cta_expr = "tiles_per_cta"
            one_tile_expr = "False"
        code.writeline("grid = (num_ctas, 1, 1)")

        all_args = list(in_params) + list(out_args)
        total_tensors = schema.num_input_tensors() + schema.num_output_tensors()
        ones = ", ".join(["1"] * total_tensors)
        code.writeline("with torch_device_fn.device(in0.device.index):")
        with code.indent():
            code.writeline(f"{jit_fn_name}[grid](")
            with code.indent():
                code.writeline(f"{_cs(all_args)},")
                code.writeline(f"{ones},")
                code.writeline("num_tasks,")
                code.writeline("num_tasks,")
                code.writeline(f"tiles_per_cta={tiles_per_cta_expr},")
                code.writeline(f"tile_size0={tile_size},")
                code.writeline(f"one_tile_per_cta={one_tile_expr},")
                code.writeline(f"num_warps={num_warps},")
            code.writeline(")")
        code.writeline(f"return {return_expr}")

    def _instantiate_trident_contiguous_alloc(
        self,
        in_dtypes: Tuple[torch.dtype, ...],
        out_dtypes: Tuple[torch.dtype, ...],
        scalar_types: Tuple[type, ...],
        tile_size: int,
        one_tile: bool,
        ndim: int,
    ):
        """Generate a single @trident.jit contiguous entry owning allocation,
        task partitioning, and launch for a fixed (dtypes, tile_size, ndim)."""
        cache_key = (in_dtypes, out_dtypes, scalar_types, tile_size, one_tile, ndim)
        cached = self._trident_contiguous_alloc_overloads.get(cache_key)
        if cached is not None:
            return cached

        mat = self.materialize(1, specialize_contiguous_strides=True)
        jit_fn_name = mat.kernel_info.kernel_name
        schema = self.fx
        in_tag = "_".join(str(d).removeprefix("torch.") for d in in_dtypes)
        out_tag = "_".join(str(d).removeprefix("torch.") for d in out_dtypes)
        scalar_tag = (
            "_" + "_".join(t.__name__ for t in scalar_types) if scalar_types else ""
        )
        tile_tag = f"_t{tile_size}_{'1t' if one_tile else 'mt'}_d{ndim}"
        wrapper_name = (
            f"{self._scalar_fn.__name__}_trident_contiguous_alloc_"
            f"{in_tag}_to_{out_tag}{scalar_tag}{tile_tag}"
        )
        file_name = (
            f"pointwise_dynamic_{self._scalar_fn_cache_key}_{wrapper_name}"
            f"{'_balanced' if self.config.balance_grid else ''}"
            f"{'_static' if not self.config.trident_dynamic else ''}"
            ".py"
        )
        file_path = str(code_cache_dir() / file_name)

        code = IndentedBuffer()
        code.writeline("import torch")
        code.writeline("import triton")
        code.writeline("import trident")
        code.writeline("from flag_gems.runtime import torch_device_fn")
        if self.config.balance_grid:
            code.writeline(
                "from flag_gems.utils.pointwise_dynamic import _balanced_grid_partition"
            )
        code.newline()

        decorator = (
            "@trident.jit"
            if self.config.trident_dynamic
            else "@trident.jit(dynamic=False)"
        )
        code.writeline(decorator)
        in_params = [
            f"{'in' if schema.is_tensor(i) else 'val'}{schema.input_index(i)}"
            for i in range(schema.num_inputs())
        ]
        code.writeline(f"def {wrapper_name}({_cs(in_params)}):")
        with code.indent():
            for out_i, dt in enumerate(out_dtypes):
                dt_expr = f"torch.{str(dt).removeprefix('torch.')}"
                code.writeline(f"out{out_i} = torch.empty_like(in0, dtype={dt_expr})")
            out_names = [f"out{i}" for i in range(schema.num_output_tensors())]
            return_expr = _cs(out_names)
            self._emit_trident_contiguous_launch_body(
                code,
                jit_fn_name,
                in_params,
                out_names,
                return_expr,
                tile_size,
                one_tile,
            )

        write_atomic(file_path, code.getvalue())
        spec = importlib.util.spec_from_file_location(
            f"_gen_trident_alloc_{self._scalar_fn_cache_key}_{in_tag}_{out_tag}{scalar_tag}{tile_tag}",
            file_path,
        )
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        m.__dict__[jit_fn_name] = mat.entry
        overload = getattr(m, wrapper_name)
        self._trident_contiguous_alloc_overloads[cache_key] = overload
        return overload

    def _instantiate_trident_contiguous_out(
        self,
        in_dtypes: Tuple[torch.dtype, ...],
        out_dtype: torch.dtype,
        scalar_types: Tuple[type, ...],
        alias_index: Optional[int],
        tile_size: int,
        one_tile: bool,
        ndim: int,
    ):
        """Generate a single @trident.jit contiguous entry for pre-allocated
        single-output / in-place calls.

        Separating aliased in-place (out0 is in{alias_index}) from distinct
        out0 avoids Dynamo tensor-identity guards between in_i and out0."""
        cache_key = (
            in_dtypes,
            out_dtype,
            scalar_types,
            alias_index,
            tile_size,
            one_tile,
            ndim,
        )
        cached = self._trident_contiguous_out_overloads.get(cache_key)
        if cached is not None:
            return cached

        mat = self.materialize(1, specialize_contiguous_strides=True)
        jit_fn_name = mat.kernel_info.kernel_name
        schema = self.fx
        in_tag = "_".join(str(d).removeprefix("torch.") for d in in_dtypes)
        out_tag = str(out_dtype).removeprefix("torch.")
        scalar_tag = (
            "_" + "_".join(t.__name__ for t in scalar_types) if scalar_types else ""
        )
        alias_tag = f"_inplace{alias_index}" if alias_index is not None else "_out"
        tile_tag = f"_t{tile_size}_{'1t' if one_tile else 'mt'}_d{ndim}"
        wrapper_name = (
            f"{self._scalar_fn.__name__}_trident_contiguous{alias_tag}_"
            f"{in_tag}_to_{out_tag}{scalar_tag}{tile_tag}"
        )
        file_name = (
            f"pointwise_dynamic_{self._scalar_fn_cache_key}_{wrapper_name}"
            f"{'_balanced' if self.config.balance_grid else ''}"
            f"{'_static' if not self.config.trident_dynamic else ''}"
            ".py"
        )
        file_path = str(code_cache_dir() / file_name)

        code = IndentedBuffer()
        code.writeline("import torch")
        code.writeline("import triton")
        code.writeline("import trident")
        code.writeline("from flag_gems.runtime import torch_device_fn")
        if self.config.balance_grid:
            code.writeline(
                "from flag_gems.utils.pointwise_dynamic import _balanced_grid_partition"
            )
        code.newline()

        decorator = (
            "@trident.jit"
            if self.config.trident_dynamic
            else "@trident.jit(dynamic=False)"
        )
        code.writeline(decorator)
        in_params = [
            f"{'in' if schema.is_tensor(i) else 'val'}{schema.input_index(i)}"
            for i in range(schema.num_inputs())
        ]
        if alias_index is not None:
            sig_params = in_params
            out_args = [f"in{alias_index}"]
        else:
            sig_params = in_params + ["out0"]
            out_args = ["out0"]
        code.writeline(f"def {wrapper_name}({_cs(sig_params)}):")
        with code.indent():
            self._emit_trident_contiguous_launch_body(
                code,
                jit_fn_name,
                in_params,
                out_args,
                out_args[0],
                tile_size,
                one_tile,
            )

        write_atomic(file_path, code.getvalue())
        spec = importlib.util.spec_from_file_location(
            f"_gen_trident{alias_tag}_{self._scalar_fn_cache_key}_{in_tag}_{out_tag}{scalar_tag}{tile_tag}",
            file_path,
        )
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        m.__dict__[jit_fn_name] = mat.entry
        overload = getattr(m, wrapper_name)
        self._trident_contiguous_out_overloads[cache_key] = overload
        return overload

    def _validate_trident_contiguous_inputs(self, args):
        """Return (t0, promo_key, scalar_types) if args qualify for the
        integrated contiguous Trident fast path, otherwise None."""
        if (
            self._skip_trident_alloc_fast_path
            or self.config.prefer_1d_tile
            or len(args) != self._num_inputs
        ):
            return None

        if self._is_unary_single_tensor:
            t0 = args[0]
            if (
                type(t0) is not torch.Tensor
                or not t0.is_contiguous()
                or t0.ndim == 0
                or t0.is_complex()
                or t0.device.type == "cpu"
            ):
                return None
            numel = t0.numel()
            if numel == 0 or numel > self._int32_max:
                return None
            return t0, t0.dtype, ()

        if self._is_binary_two_tensors:
            t0, t1 = args
            if (
                type(t0) is not torch.Tensor
                or type(t1) is not torch.Tensor
                or not t0.is_contiguous()
                or not t1.is_contiguous()
                or t0.shape != t1.shape
                or t0.device != t1.device
                or t0.ndim == 0
                or t0.is_complex()
                or t1.is_complex()
                or t0.device.type == "cpu"
            ):
                return None
            numel = t0.numel()
            if numel == 0 or numel > self._int32_max:
                return None
            return t0, (t0.dtype, t1.dtype), ()

        t_indices = self._tensor_input_indices
        t0 = args[t_indices[0]]
        if (
            type(t0) is not torch.Tensor
            or not t0.is_contiguous()
            or t0.ndim == 0
            or t0.is_complex()
            or t0.device.type == "cpu"
        ):
            return None
        numel = t0.numel()
        if numel == 0 or numel > self._int32_max:
            return None
        shape0 = t0.shape
        device0 = t0.device
        for i in t_indices[1:]:
            ti = args[i]
            if (
                type(ti) is not torch.Tensor
                or not ti.is_contiguous()
                or ti.shape != shape0
                or ti.device != device0
                or ti.is_complex()
            ):
                return None
        scalar_types_list = []
        for i in self._scalar_input_indices:
            v = args[i]
            tv = type(v)
            if isinstance(v, (torch.Tensor, complex)):
                return None
            if tv is int and not (-9223372036854775808 <= v <= 9223372036854775807):
                return None
            scalar_types_list.append(tv)
        for i, expected_dt in self._expected_scalar_dtypes:
            if not isinstance(args[i], expected_dt):
                return None
        scalar_types = tuple(scalar_types_list)
        promo_key = tuple(
            args[i].dtype if self.fx.is_tensor(i) else type(args[i])
            for i in range(self._num_inputs)
        )
        return t0, promo_key, scalar_types

    def _try_trident_contiguous_fast_path(self, args):
        """Fast path when enable_trident_jit is active and no out= is passed:
        moves output allocation, tile selection, and zero-elem check into Trident."""
        if self._capture_output_pool and self._is_capturing():
            return None
        validated = self._validate_trident_contiguous_inputs(args)
        if validated is None:
            return None
        t0, promo_key, scalar_types = validated

        out_dtypes = self._promo_cache.get(promo_key)
        if out_dtypes is None:
            computed = []
            for i in range(self._num_outputs):
                *arg_indices, method = self.fx._promotion_methods[i]
                _, dtype = type_promotion(
                    *(args[j] for j in arg_indices), type_promotion=method
                )
                computed.append(dtype)
            out_dtypes = tuple(computed)
            self._promo_cache[promo_key] = out_dtypes

        in_dtypes = tuple(args[i].dtype for i in self._tensor_input_indices)
        tile_size, one_tile = self._compute_trident_tile_params(t0.numel())
        ndim = t0.ndim
        cache_key = (in_dtypes, out_dtypes, scalar_types, tile_size, one_tile, ndim)
        fast_fn = self._trident_contiguous_alloc_overloads.get(cache_key)
        if fast_fn is None:
            fast_fn = self._instantiate_trident_contiguous_alloc(
                in_dtypes, out_dtypes, scalar_types, tile_size, one_tile, ndim
            )
        return fast_fn(*args)

    def _try_trident_contiguous_out_fast_path(self, args, out0):
        """Fast path for single-output contiguous out0=/in-place calls:
        preserves original out0 object identity and skips allocation."""
        if (
            self._num_outputs != 1
            or type(out0) is not torch.Tensor
            or not out0.is_contiguous()
            or out0.is_complex()
        ):
            return None
        validated = self._validate_trident_contiguous_inputs(args)
        if validated is None:
            return None
        t0, _, scalar_types = validated
        if out0.shape != t0.shape or out0.device != t0.device:
            return None

        alias_index: Optional[int] = None
        for t_pos, arg_idx in enumerate(self._tensor_input_indices):
            if out0 is args[arg_idx]:
                if alias_index is not None:
                    return None
                alias_index = t_pos

        in_dtypes = tuple(args[i].dtype for i in self._tensor_input_indices)
        tile_size, one_tile = self._compute_trident_tile_params(t0.numel())
        ndim = t0.ndim
        cache_key = (
            in_dtypes,
            out0.dtype,
            scalar_types,
            alias_index,
            tile_size,
            one_tile,
            ndim,
        )
        fast_fn = self._trident_contiguous_out_overloads.get(cache_key)
        if fast_fn is None:
            fast_fn = self._instantiate_trident_contiguous_out(
                in_dtypes,
                out0.dtype,
                scalar_types,
                alias_index,
                tile_size,
                one_tile,
                ndim,
            )
        if alias_index is not None:
            fast_fn(*args)
        else:
            fast_fn(*args, out0)
        return out0

    def _instantiate_trident_nd_alloc(
        self,
        in_dtypes: Tuple[torch.dtype, ...],
        out_dtypes: Tuple[torch.dtype, ...],
        scalar_types: Tuple[type, ...],
        in_ndims: Tuple[int, ...],
        in_dim_maps: Tuple[Tuple[int, ...], ...],
        size_sources: Tuple[Tuple[int, int], ...],
        alloc_mode: Tuple[str, Optional[int]],
        in_stride_orders: Tuple[Tuple[int, ...], ...],
        out_stride_order: Tuple[int, ...],
        tile_sizes: Tuple[int, ...],
        one_tile: bool,
        prefer_block_pointer: bool,
    ):
        """Generate a single @trident.jit ND entry owning output allocation,
        dynamic shape/stride extraction, task partitioning, and launch for
        non-contiguous and broadcast native torch.Tensor inputs."""
        cache_key = (
            in_dtypes,
            out_dtypes,
            scalar_types,
            in_ndims,
            in_dim_maps,
            size_sources,
            alloc_mode,
            in_stride_orders,
            out_stride_order,
            tile_sizes,
            one_tile,
            prefer_block_pointer,
        )
        cached = self._trident_nd_alloc_overloads.get(cache_key)
        if cached is not None:
            return cached

        ndim = len(tile_sizes)
        mat = self.materialize(ndim)
        jit_fn_name = mat.kernel_info.kernel_name
        schema = self.fx
        sig_hash = hashlib.sha1(repr(cache_key).encode()).hexdigest()[:12]
        wrapper_name = (
            f"{self._scalar_fn.__name__}_trident_nd{ndim}_alloc_{sig_hash}"
        )
        file_name = (
            f"pointwise_dynamic_{self._scalar_fn_cache_key}_{wrapper_name}"
            f"{'_bptr' if prefer_block_pointer else '_nobptr'}"
            f"{'_balanced' if self.config.balance_grid else ''}"
            f"{'_static' if not self.config.trident_dynamic else ''}"
            ".py"
        )
        file_path = str(code_cache_dir() / file_name)

        code = IndentedBuffer()
        code.writeline("import torch")
        code.writeline("import triton")
        code.writeline("import trident")
        code.writeline("from flag_gems.runtime import torch_device_fn")
        if self.config.balance_grid:
            code.writeline(
                "from flag_gems.utils.pointwise_dynamic import _balanced_grid_partition"
            )
        code.newline()

        decorator = (
            "@trident.jit"
            if self.config.trident_dynamic
            else "@trident.jit(dynamic=False)"
        )
        code.writeline(decorator)
        in_params = [
            f"{'in' if schema.is_tensor(i) else 'val'}{schema.input_index(i)}"
            for i in range(schema.num_inputs())
        ]
        code.writeline(f"def {wrapper_name}({_cs(in_params)}):")
        with code.indent():
            for j, (src_t, src_d) in enumerate(size_sources):
                code.writeline(f"s{j} = in{src_t}.size({src_d})")

            shape_expr = f"({_tuple_content([f's{j}' for j in range(ndim)])})"
            alloc_kind, like_t = alloc_mode
            for out_i, dt in enumerate(out_dtypes):
                dt_expr = f"torch.{str(dt).removeprefix('torch.')}"
                if alloc_kind == "like":
                    code.writeline(
                        f"out{out_i} = torch.empty_like(in{like_t}, dtype={dt_expr})"
                    )
                else:
                    code.writeline(
                        f"out{out_i} = torch.empty({shape_expr}, dtype={dt_expr}, device=in0.device)"
                    )

            num_tasks_expr = " * ".join(f"s{j}" for j in range(ndim))
            num_tiles_expr = " * ".join(
                f"triton.cdiv(s{j}, {tile_sizes[j]})" for j in range(ndim)
            )
            tile_size_prod = math.prod(tile_sizes)
            num_warps = heuristics_for_num_warps(tile_size_prod)
            max_grid_size0 = self.config.max_grid_size[0]
            code.writeline(f"num_tasks = {num_tasks_expr}")
            code.writeline(f"num_tiles = {num_tiles_expr}")
            if one_tile:
                code.writeline("num_ctas = num_tiles")
                tiles_per_cta_expr = "1"
                one_tile_expr = "True"
            elif self.config.balance_grid:
                code.writeline(
                    f"num_ctas, tiles_per_cta = _balanced_grid_partition(num_tiles, {max_grid_size0})"
                )
                code.writeline("one_tile_per_cta = tiles_per_cta == 1")
                tiles_per_cta_expr = "tiles_per_cta"
                one_tile_expr = "one_tile_per_cta"
            else:
                code.writeline(f"num_ctas = {max_grid_size0}")
                code.writeline(
                    f"tiles_per_cta = triton.cdiv(num_tiles, {max_grid_size0})"
                )
                tiles_per_cta_expr = "tiles_per_cta"
                one_tile_expr = "False"
            code.writeline("grid = (num_ctas, 1, 1)")

            out_names = [f"out{i}" for i in range(schema.num_output_tensors())]
            all_args = list(in_params) + out_names
            total_tensors = schema.num_input_tensors() + schema.num_output_tensors()
            zeros = ", ".join(["0"] * total_tensors)

            code.writeline("with torch_device_fn.device(in0.device.index):")
            with code.indent():
                code.writeline(f"{jit_fn_name}[grid](")
                with code.indent():
                    code.writeline(f"{_cs(all_args)},")
                    code.writeline(f"{zeros},")
                    for t_pos in range(schema.num_input_tensors()):
                        dim_map = in_dim_maps[t_pos]
                        stride_exprs = ", ".join(
                            "0" if m < 0 else f"in{t_pos}.stride({m})" for m in dim_map
                        )
                        code.writeline(f"{stride_exprs},")
                        if prefer_block_pointer:
                            order_exprs = ", ".join(
                                str(o) for o in in_stride_orders[t_pos]
                            )
                            code.writeline(f"{order_exprs},")
                    for o_pos in range(schema.num_output_tensors()):
                        stride_exprs = ", ".join(
                            f"out{o_pos}.stride({j})" for j in range(ndim)
                        )
                        code.writeline(f"{stride_exprs},")
                        if prefer_block_pointer:
                            order_exprs = ", ".join(str(o) for o in out_stride_order)
                            code.writeline(f"{order_exprs},")
                    shape_args = ", ".join(f"s{j}" for j in range(ndim))
                    code.writeline(f"{shape_args},")
                    code.writeline("num_tasks,")
                    code.writeline(f"tiles_per_cta={tiles_per_cta_expr},")
                    for j in range(ndim):
                        code.writeline(f"tile_size{j}={tile_sizes[j]},")
                    code.writeline(f"one_tile_per_cta={one_tile_expr},")
                    code.writeline(f"num_warps={num_warps},")
                code.writeline(")")
            code.writeline(f"return {_cs(out_names)}")

        write_atomic(file_path, code.getvalue())
        spec = importlib.util.spec_from_file_location(
            f"_gen_trident_nd{ndim}_{self._scalar_fn_cache_key}_{sig_hash}",
            file_path,
        )
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        m.__dict__[jit_fn_name] = mat.entry
        overload = getattr(m, wrapper_name)
        self._trident_nd_alloc_overloads[cache_key] = overload
        return overload

    def _try_trident_nd_fast_path(self, args):
        """Fast path for non-contiguous and broadcast native torch.Tensor calls
        when enable_trident_jit is active and no out= is passed."""
        if (
            self._skip_trident_alloc_fast_path
            or self.config.prefer_1d_tile
            or len(args) != self._num_inputs
            or (self._capture_output_pool and self._is_capturing())
        ):
            return None

        t_indices = self._tensor_input_indices
        n_tensors = len(t_indices)
        t0 = args[t_indices[0]]
        if (
            type(t0) is not torch.Tensor
            or t0.is_complex()
            or t0.device.type == "cpu"
        ):
            return None
        device0 = t0.device

        # Validate remaining tensor inputs & collect shapes/dtypes
        if n_tensors == 1:
            ndim = t0.ndim
            if ndim == 0 or ndim > 4:
                return None
            task_shape = t0.shape
            task_numel = t0.numel()
            if task_numel == 0 or task_numel > self._int32_max:
                return None
            in_ndims = (ndim,)
            in_dim_maps = (tuple(range(ndim)),)
            size_sources = tuple((0, j) for j in range(ndim))
            in_dtypes = (t0.dtype,)
            t_list = (t0,)
            like_t = 0
        else:
            t_list_mut = [t0]
            in_dtypes_mut = [t0.dtype]
            in_ndims_mut = [t0.ndim]
            max_ndim = t0.ndim
            for idx in t_indices[1:]:
                ti = args[idx]
                if (
                    type(ti) is not torch.Tensor
                    or ti.device != device0
                    or ti.is_complex()
                ):
                    return None
                t_list_mut.append(ti)
                in_dtypes_mut.append(ti.dtype)
                d = ti.ndim
                in_ndims_mut.append(d)
                if d > max_ndim:
                    max_ndim = d
            ndim = max_ndim
            if ndim == 0 or ndim > 4:
                return None

            # Compute right-aligned broadcast task_shape & dim_maps
            task_shape_list = [1] * ndim
            size_sources_list = [None] * ndim
            for t_pos, ti in enumerate(t_list_mut):
                ti_shape = ti.shape
                offset = ndim - in_ndims_mut[t_pos]
                for src_d, sz in enumerate(ti_shape):
                    j = offset + src_d
                    cur = task_shape_list[j]
                    if cur == 1:
                        task_shape_list[j] = sz
                        size_sources_list[j] = (t_pos, src_d)
                    elif sz != 1 and sz != cur:
                        return None
            task_shape = tuple(task_shape_list)
            task_numel = 1
            for sz in task_shape:
                task_numel *= sz
            if task_numel == 0 or task_numel > self._int32_max:
                return None

            like_t = None
            for t_pos, ti in enumerate(t_list_mut):
                if ti.shape == task_shape:
                    like_t = t_pos
                    break
            if like_t is not None:
                size_sources = tuple((like_t, j) for j in range(ndim))
            else:
                size_sources = tuple(size_sources_list)

            in_dim_maps_mut = []
            for t_pos, ti in enumerate(t_list_mut):
                ti_shape = ti.shape
                ti_ndim = in_ndims_mut[t_pos]
                offset = ndim - ti_ndim
                dm = []
                for j in range(ndim):
                    src_d = j - offset
                    if src_d < 0 or (ti_shape[src_d] == 1 and task_shape[j] > 1):
                        dm.append(-1)
                    else:
                        dm.append(src_d)
                in_dim_maps_mut.append(tuple(dm))
            in_dim_maps = tuple(in_dim_maps_mut)
            in_ndims = tuple(in_ndims_mut)
            in_dtypes = tuple(in_dtypes_mut)
            t_list = tuple(t_list_mut)

        # Validate scalar inputs
        if self._scalar_input_indices:
            scalar_types_list = []
            for i in self._scalar_input_indices:
                v = args[i]
                tv = type(v)
                if isinstance(v, (torch.Tensor, complex)):
                    return None
                if tv is int and not (
                    -9223372036854775808 <= v <= 9223372036854775807
                ):
                    return None
                scalar_types_list.append(tv)
            for i, expected_dt in self._expected_scalar_dtypes:
                if not isinstance(args[i], expected_dt):
                    return None
            scalar_types = tuple(scalar_types_list)
            promo_key = tuple(
                args[i].dtype if self.fx.is_tensor(i) else type(args[i])
                for i in range(self._num_inputs)
            )
        else:
            scalar_types = ()
            promo_key = in_dtypes[0] if n_tensors == 1 else in_dtypes

        out_dtypes = self._promo_cache.get(promo_key)
        if out_dtypes is None:
            computed = []
            for i in range(self._num_outputs):
                *arg_indices, method = self.fx._promotion_methods[i]
                _, dtype = type_promotion(
                    *(args[j] for j in arg_indices), type_promotion=method
                )
                computed.append(dtype)
            out_dtypes = tuple(computed)
            self._promo_cache[promo_key] = out_dtypes
        if any(dt.is_complex for dt in out_dtypes):
            return None

        tile_sizes = _pw_fast_tile_size(self._max_tile_size, task_shape)
        num_tiles = 1
        for j in range(ndim):
            s = task_shape[j]
            t = tile_sizes[j]
            num_tiles *= (s + t - 1) // t
        one_tile = (not self.config.balance_grid) and (
            num_tiles <= self.config.max_grid_size[0]
        )

        # Determine output allocation mode and guaranteed stride order
        c_order = tuple(range(ndim - 1, -1, -1))
        if like_t is not None:
            lt = t_list[like_t]
            if lt.is_contiguous():
                alloc_mode = ("like", like_t)
                out_order = c_order
            else:
                lt_strides = lt.stride()
                if (
                    all(s > 0 for s in lt_strides)
                    and all(sz > 1 for sz in task_shape)
                    and len(set(lt_strides)) == ndim
                ):
                    alloc_mode = ("like", like_t)
                    out_order = _pw_fast_stride_order(lt_strides)
                else:
                    alloc_mode = ("empty", None)
                    out_order = c_order
        else:
            alloc_mode = ("empty", None)
            out_order = c_order

        prefer_block_pointer = self.config.prefer_block_pointer
        if prefer_block_pointer:
            in_orders_mut = []
            for t_pos, ti in enumerate(t_list):
                dm = in_dim_maps[t_pos]
                ti_strides = ti.stride()
                eff_strides = tuple(0 if m < 0 else ti_strides[m] for m in dm)
                in_orders_mut.append(_pw_fast_stride_order(eff_strides))
            in_stride_orders = tuple(in_orders_mut)
            out_stride_order = out_order
        else:
            in_stride_orders = ()
            out_stride_order = ()

        cache_key = (
            in_dtypes,
            out_dtypes,
            scalar_types,
            in_ndims,
            in_dim_maps,
            size_sources,
            alloc_mode,
            in_stride_orders,
            out_stride_order,
            tile_sizes,
            one_tile,
            prefer_block_pointer,
        )
        fast_fn = self._trident_nd_alloc_overloads.get(cache_key)
        if fast_fn is None:
            fast_fn = self._instantiate_trident_nd_alloc(
                in_dtypes,
                out_dtypes,
                scalar_types,
                in_ndims,
                in_dim_maps,
                size_sources,
                alloc_mode,
                in_stride_orders,
                out_stride_order,
                tile_sizes,
                one_tile,
                prefer_block_pointer,
            )
        return fast_fn, fast_fn(*args)

    def _call_real_impl(self, *args, **kwargs):
        """Single entry point for real kernel invocation."""
        if self.config.enable_trident_jit:
            if not kwargs:
                # Ultra-fast inline unary contiguous path: single dict lookup.
                if (
                    self._is_unary_single_tensor
                    and not self._skip_trident_alloc_fast_path
                    and not self.config.prefer_1d_tile
                    and not self._capture_output_pool
                    and len(args) == 1
                ):
                    t0 = args[0]
                    if (
                        type(t0) is torch.Tensor
                        and t0.is_contiguous()
                        and t0.ndim > 0
                        and not t0.is_complex()
                        and t0.device.type != "cpu"
                    ):
                        numel = t0.numel()
                        if (
                            0 < numel <= self._max_one_tile_tasks
                            and not self.config.balance_grid
                        ):
                            tile_size = (
                                self._max_tile_size
                                if numel > self._half_max_tile
                                else (
                                    1
                                    if numel <= 1
                                    else (1 << (numel - 1).bit_length())
                                )
                            )
                            ukey = (t0.dtype, t0.ndim, tile_size)
                            fast_fn = self._unary_alloc_cache.get(ukey)
                            if fast_fn is not None:
                                return fast_fn(t0)
                            fast_out = self._try_trident_contiguous_fast_path(args)
                            if fast_out is not None:
                                out_dtypes = self._promo_cache.get(t0.dtype)
                                if out_dtypes is not None:
                                    fn = self._trident_contiguous_alloc_overloads.get(
                                        (
                                            (t0.dtype,),
                                            out_dtypes,
                                            (),
                                            tile_size,
                                            True,
                                            t0.ndim,
                                        )
                                    )
                                    if fn is not None:
                                        self._unary_alloc_cache[ukey] = fn
                                return fast_out
                        elif 0 < numel <= self._int32_max:
                            fast_out = self._try_trident_contiguous_fast_path(args)
                            if fast_out is not None:
                                return fast_out
                    elif type(t0) is torch.Tensor and t0.device.type != "cpu":
                        und_key = (
                            t0.dtype,
                            t0.shape,
                            t0.stride(),
                            self.config.prefer_block_pointer,
                        )
                        fast_fn = self._unary_nd_cache.get(und_key)
                        if fast_fn is not None:
                            return fast_fn(t0)
                        nd_res = self._try_trident_nd_fast_path(args)
                        if nd_res is not None:
                            fn, fast_out = nd_res
                            if len(self._unary_nd_cache) >= 512:
                                self._unary_nd_cache.clear()
                            self._unary_nd_cache[und_key] = fn
                            return fast_out
                elif (
                    (self._is_binary_two_tensors or self._is_binary_tensor_plus_scalar)
                    and not self._skip_trident_alloc_fast_path
                    and not self.config.prefer_1d_tile
                    and not self._capture_output_pool
                    and not self.config.balance_grid
                    and len(args) == self._num_inputs
                ):
                    t0 = args[0]
                    t1 = args[1]
                    if (
                        type(t0) is torch.Tensor
                        and type(t1) is torch.Tensor
                        and t0.is_contiguous()
                        and t1.is_contiguous()
                        and t0.shape == t1.shape
                        and t0.device == t1.device
                        and t0.ndim > 0
                        and not t0.is_complex()
                        and not t1.is_complex()
                        and t0.device.type != "cpu"
                    ):
                        numel = t0.numel()
                        if 0 < numel <= self._max_one_tile_tasks:
                            s_ok = True
                            s_type = None
                            if self._is_binary_tensor_plus_scalar:
                                s = args[2]
                                s_type = type(s)
                                if s_type is int:
                                    s_ok = (
                                        -9223372036854775808
                                        <= s
                                        <= 9223372036854775807
                                    )
                                elif s_type is not float and s_type is not bool:
                                    s_ok = False
                            if s_ok:
                                tile_size = (
                                    self._max_tile_size
                                    if numel > self._half_max_tile
                                    else (
                                        1
                                        if numel <= 1
                                        else (1 << (numel - 1).bit_length())
                                    )
                                )
                                bkey = (t0.dtype, t1.dtype, s_type, t0.ndim, tile_size)
                                fast_fn = self._binary_alloc_cache.get(bkey)
                                if fast_fn is not None:
                                    return fast_fn(*args)
                                fast_out = self._try_trident_contiguous_fast_path(args)
                                if fast_out is not None:
                                    promo_key = (
                                        (t0.dtype, t1.dtype)
                                        if s_type is None
                                        else (t0.dtype, t1.dtype, s_type)
                                    )
                                    out_dtypes = self._promo_cache.get(promo_key)
                                    if out_dtypes is not None:
                                        scalar_types = (
                                            () if s_type is None else (s_type,)
                                        )
                                        fn = self._trident_contiguous_alloc_overloads.get(
                                            (
                                                (t0.dtype, t1.dtype),
                                                out_dtypes,
                                                scalar_types,
                                                tile_size,
                                                True,
                                                t0.ndim,
                                            )
                                        )
                                        if fn is not None:
                                            self._binary_alloc_cache[bkey] = fn
                                    return fast_out
                        elif 0 < numel <= self._int32_max:
                            fast_out = self._try_trident_contiguous_fast_path(args)
                            if fast_out is not None:
                                return fast_out
                    elif (
                        type(t0) is torch.Tensor
                        and type(t1) is torch.Tensor
                        and t0.device == t1.device
                        and t0.device.type != "cpu"
                    ):
                        s_ok = True
                        s_type = None
                        if self._is_binary_tensor_plus_scalar:
                            s = args[2]
                            s_type = type(s)
                            if s_type is int:
                                s_ok = (
                                    -9223372036854775808 <= s <= 9223372036854775807
                                )
                            elif s_type is not float and s_type is not bool:
                                s_ok = False
                        if s_ok:
                            bnd_key = (
                                t0.dtype,
                                t1.dtype,
                                s_type,
                                t0.shape,
                                t0.stride(),
                                t1.shape,
                                t1.stride(),
                                self.config.prefer_block_pointer,
                            )
                            fast_fn = self._binary_nd_cache.get(bnd_key)
                            if fast_fn is not None:
                                return fast_fn(*args)
                            nd_res = self._try_trident_nd_fast_path(args)
                            if nd_res is not None:
                                fn, fast_out = nd_res
                                if len(self._binary_nd_cache) >= 512:
                                    self._binary_nd_cache.clear()
                                self._binary_nd_cache[bnd_key] = fn
                                return fast_out
                else:
                    fast_out = self._try_trident_contiguous_fast_path(args)
                    if fast_out is not None:
                        return fast_out
                    nd_res = self._try_trident_nd_fast_path(args)
                    if nd_res is not None:
                        return nd_res[1]
            elif len(kwargs) == 1:
                out0 = kwargs.get("out0")
                if out0 is not None:
                    if (
                        self._is_unary_single_tensor
                        and self._num_outputs == 1
                        and not self._skip_trident_alloc_fast_path
                        and not self.config.prefer_1d_tile
                        and not self.config.balance_grid
                        and len(args) == 1
                    ):
                        t0 = args[0]
                        if (
                            type(t0) is torch.Tensor
                            and type(out0) is torch.Tensor
                            and t0.is_contiguous()
                            and out0.is_contiguous()
                            and out0.shape == t0.shape
                            and out0.device == t0.device
                            and t0.ndim > 0
                            and not t0.is_complex()
                            and not out0.is_complex()
                            and t0.device.type != "cpu"
                        ):
                            numel = t0.numel()
                            if 0 < numel <= self._max_one_tile_tasks:
                                tile_size = (
                                    self._max_tile_size
                                    if numel > self._half_max_tile
                                    else (
                                        1
                                        if numel <= 1
                                        else (1 << (numel - 1).bit_length())
                                    )
                                )
                                alias_idx = 0 if out0 is t0 else None
                                okey = (
                                    t0.dtype,
                                    out0.dtype,
                                    alias_idx,
                                    t0.ndim,
                                    tile_size,
                                )
                                fast_fn = self._unary_out_cache.get(okey)
                                if fast_fn is not None:
                                    if alias_idx is not None:
                                        fast_fn(t0)
                                    else:
                                        fast_fn(t0, out0)
                                    return out0
                                fast_out = self._try_trident_contiguous_out_fast_path(
                                    args, out0
                                )
                                if fast_out is not None:
                                    fn = self._trident_contiguous_out_overloads.get(
                                        (
                                            (t0.dtype,),
                                            out0.dtype,
                                            (),
                                            alias_idx,
                                            tile_size,
                                            True,
                                            t0.ndim,
                                        )
                                    )
                                    if fn is not None:
                                        self._unary_out_cache[okey] = fn
                                    return fast_out
                            elif 0 < numel <= self._int32_max:
                                fast_out = self._try_trident_contiguous_out_fast_path(
                                    args, out0
                                )
                                if fast_out is not None:
                                    return fast_out
                    else:
                        fast_out = self._try_trident_contiguous_out_fast_path(
                            args, out0
                        )
                        if fast_out is not None:
                            return fast_out
        ndim, args, kwargs = self.prepare_args(*args, **kwargs)
        specialize_contiguous_strides = getattr(
            kwargs, "specialize_contiguous_strides", False
        )
        original_outputs = getattr(kwargs, "original_outputs", None)
        overload = self.instantiate(
            ndim,
            specialize_contiguous_strides=specialize_contiguous_strides,
        )
        out = overload(*args, **kwargs)
        if original_outputs is not None:
            out = (
                original_outputs[0]
                if self.fx.num_output_tensors() == 1
                else tuple(original_outputs)
            )
        # Record allocated outputs so that a subsequent graph-capture run can
        # reuse the same buffers instead of calling empty_like / empty.
        if not self.config.enable_trident_jit and not self._is_capturing():
            results = out if isinstance(out, (tuple, list)) else (out,)
            for t in results:
                if isinstance(t, torch.Tensor):
                    self._record_output_buffer(t)
        return self._unwrap(out)

    # -------------------- graph capture helpers --------------------

    @staticmethod
    def _is_capturing() -> bool:
        """Return True when the current stream is inside CUDA/MUSA graph capture."""
        try:
            # Use backend-agnostic torch_device_fn (torch.cuda / torch.musa / ...)
            return torch_device_fn.is_current_stream_capturing()
        except (RuntimeError, AttributeError):
            return False

    def _alloc_output(
        self,
        shape,
        dtype: torch.dtype,
        device: torch.device,
        *,
        like_tensor=None,
    ) -> torch.Tensor:
        """Allocate an output tensor, reusing a cached buffer during graph capture.

        Normal mode: behaves exactly like ``torch.empty_like`` / ``torch.empty``.
        Capture mode: looks up ``_capture_output_pool`` for a previously recorded
        buffer with the same (shape, dtype, device) key.  If none is found the
        call falls back to a regular allocation which will raise on backends that
        forbid it (providing a clear error message).

        After every *non-capture* invocation the caller should pass the newly
        allocated tensor to :meth:`_record_output_buffer` so that the next
        capture run can reuse it.
        """
        buf_key = (tuple(shape), dtype, str(device))

        if self._is_capturing():
            pool = self._capture_output_pool.get(buf_key)
            if pool:
                return pool[0]  # reuse the warmup-phase buffer
            # No cached buffer – fall through to normal alloc which will
            # either succeed (CUDA) or raise a clear error (MUSA / others).

        if like_tensor is not None:
            return torch.empty_like(like_tensor, dtype=dtype)
        return torch.empty(shape, dtype=dtype, device=device)

    def _record_output_buffer(self, tensor: torch.Tensor) -> None:
        """Cache *tensor* so that a later graph-capture run can reuse it."""
        if self._is_capturing():
            return  # do not overwrite pool during capture
        buf_key = (tuple(tensor.shape), tensor.dtype, str(tensor.device))
        # Keep only the latest buffer per key to bound memory usage.
        self._capture_output_pool[buf_key] = [tensor]

    # -------------------- complex helpers --------------------

    @staticmethod
    def _is_complex_arg(a):
        return (isinstance(a, torch.Tensor) and a.is_complex()) or isinstance(
            a, complex
        )

    def _should_use_complex_path(self, args):
        if self.complex_strategy.mode == ComplexMode.NONE:
            return False
        return any(
            self._is_complex_arg(args[i])
            for i in self._operand_indices
            if i < len(args)
        )

    def _split_args(self, args):
        """Split args into operands and others by original position index."""
        operands = {}
        others = {}
        for i, a in enumerate(args):
            if i in self._operand_indices:
                operands[i] = a
            else:
                others[i] = a
        return operands, others

    def _merge_args(self, operands, others):
        """Rebuild args tuple from operands and others by original position index."""
        total = len(operands) + len(others)
        merged = [None] * total
        for i, v in operands.items():
            merged[i] = v
        for i, v in others.items():
            merged[i] = v
        return tuple(merged)

    def _classify_complex_inputs(self, operands):
        """Classify operands as 'all_complex', 'mixed', or 'real'."""
        complex_count = sum(1 for v in operands.values() if self._is_complex_arg(v))
        if complex_count == len(operands):
            return "all_complex"
        elif complex_count > 0:
            return "mixed"
        return "real"

    def _infer_device(self, operands):
        for v in operands.values():
            if isinstance(v, torch.Tensor):
                return v.device
        return None

    def _infer_complex_dtype(self, operands):
        return torch.result_type(*operands.values())

    def _tensorize_scalar_operands(self, operands, dtype, device):
        """Convert scalar operands to tensors."""
        result = {}
        for i, v in operands.items():
            if not isinstance(v, torch.Tensor):
                if isinstance(v, complex):
                    result[i] = torch.tensor(v, dtype=dtype, device=device)
                elif isinstance(v, float):
                    result[i] = torch.tensor(v, dtype=torch.float32, device=device)
                elif isinstance(v, (int, bool)):
                    result[i] = torch.tensor(v, dtype=torch.int64, device=device)
                else:
                    result[i] = v
            else:
                result[i] = v
        return result

    def _to_complex_tensor(self, a, target_dtype, device):
        """Convert a scalar or real tensor to a complex tensor."""
        if isinstance(a, torch.Tensor):
            if a.is_complex():
                return a
            if a.is_floating_point():
                cdtype = _REAL_TO_COMPLEX.get(a.dtype, torch.complex64)
            else:
                a = a.to(torch.float32)
                cdtype = torch.complex64
            return torch.complex(a, torch.zeros_like(a)).to(cdtype)
        elif isinstance(a, complex):
            return torch.tensor(a, dtype=target_dtype, device=device)
        elif isinstance(a, (int, float)):
            return torch.tensor(complex(a, 0), dtype=target_dtype, device=device)
        return a

    # -------------------- complex dispatch --------------------

    def _call_complex_dispatch(self, *args, **kwargs):
        """Unified complex dispatch entry point."""
        strategy = self.complex_strategy
        operands, others = self._split_args(args)

        device = self._infer_device(operands)
        result_dtype = self._infer_complex_dtype(operands)

        # tensorize scalar operands and delegate to fallback_target
        if strategy.tensorize_scalars and strategy.fallback_target is not None:
            operands = self._tensorize_scalar_operands(operands, result_dtype, device)
            new_args = self._merge_args(operands, others)
            return strategy.fallback_target(*new_args, **kwargs)

        # convert all operands to complex tensors
        for i in list(operands.keys()):
            operands[i] = self._to_complex_tensor(operands[i], result_dtype, device)

        # broadcast complex tensor operands
        complex_tensors = [operands[i] for i in sorted(operands.keys())]
        complex_tensors = torch.broadcast_tensors(*complex_tensors)
        for idx, key in enumerate(sorted(operands.keys())):
            operands[key] = complex_tensors[idx]

        classification = self._classify_complex_inputs(operands)

        if strategy.mode == ComplexMode.CROSS and classification == "all_complex":
            return self._call_complex_cross(operands, result_dtype)
        elif classification in ("all_complex", "mixed"):
            return self._call_complex_elementwise(
                operands, others, result_dtype, kwargs
            )
        else:
            new_args = self._merge_args(operands, others)
            return self._call_real_impl(*new_args, **kwargs)

    def _call_complex_elementwise(self, operands, others, result_dtype, kwargs):
        """Elementwise: view_as_real -> call real kernel -> view_as_complex."""
        real_tensors = {i: torch.view_as_real(t) for i, t in operands.items()}

        # promote to common real dtype
        dtypes = [t.dtype for t in real_tensors.values()]
        common_dtype = dtypes[0]
        for d in dtypes[1:]:
            common_dtype = torch.promote_types(common_dtype, d)
        real_tensors = {i: t.to(common_dtype) for i, t in real_tensors.items()}

        new_args = self._merge_args(real_tensors, others)
        out_real = self._call_real_impl(*new_args, **kwargs)
        return torch.view_as_complex(out_real.contiguous()).to(result_dtype)

    def _call_complex_cross(self, operands, result_dtype):
        """Cross-term: split ar/ai/br/bi -> call cross_kernel -> stack -> view_as_complex."""
        sorted_keys = sorted(operands.keys())
        A, B = operands[sorted_keys[0]], operands[sorted_keys[1]]
        Ar = torch.view_as_real(A)
        Br = torch.view_as_real(B)
        ar, ai = Ar[..., 0], Ar[..., 1]
        br, bi = Br[..., 0], Br[..., 1]

        common_dtype = torch.promote_types(ar.dtype, br.dtype)
        ar, ai = ar.to(common_dtype), ai.to(common_dtype)
        br, bi = br.to(common_dtype), bi.to(common_dtype)

        real, imag = self.complex_strategy.cross_kernel(ar, ai, br, bi)

        out = torch.stack((real, imag), dim=-1)
        return torch.view_as_complex(out.contiguous()).to(result_dtype)

    @staticmethod
    def use_fast_path(tensors):
        return all_the_same_shape(tensors) and (
            all_c_contiguous(tensors)
            or (
                all_the_same_stride(tensors)
                and torch.ops.aten.is_non_overlapping_and_dense(tensors[0])
            )
        )

    def prepare_args(self, *args, _skip_tensor_check=False, **kwargs):
        # output allocation(when needed)
        # task simplification & task-rank infernece & input-output reinterpretation
        schema = self.fx
        outputs_that_need_allocation: List[int] = []
        out_tensors = []
        for i in range(schema.num_output_tensors()):
            k = f"out{i}"
            if k in kwargs and kwargs[k] is not None:
                out_tensors.append(kwargs[k])
            else:
                outputs_that_need_allocation.append(i)

        # Clean kwargs: only keep valid outN keys, discard mismatched keys
        # and None values that leaked through caller wrappers.
        valid_out_keys = {f"out{i}" for i in range(schema.num_output_tensors())}
        kwargs = {k: v for k, v in kwargs.items() if k in valid_out_keys}
        # input arguments must be passed by position
        if not _skip_tensor_check and schema._is_tensor is not None:
            if not check_tensor_attributes(args, (schema._is_tensor)):
                raise ValueError(
                    "Input arguments must be passed by position, and the corresponding dtype must be specified."
                )
        in_tensors = [item for i, item in enumerate(args) if schema.is_tensor(i)]

        # output dtype promotions (reuse _promo_cache for standard tensor/scalar calls)
        if len(outputs_that_need_allocation) == self._num_outputs and all(
            (type(a) is torch.Tensor)
            if schema.is_tensor(idx)
            else (type(a) in (int, float, bool))
            for idx, a in enumerate(args)
        ):
            if self._is_unary_single_tensor:
                promo_key = args[0].dtype
            elif self._is_binary_two_tensors:
                promo_key = (args[0].dtype, args[1].dtype)
            else:
                promo_key = tuple(
                    args[idx].dtype if schema.is_tensor(idx) else type(args[idx])
                    for idx in range(len(args))
                )
            cached_dtypes = self._promo_cache.get(promo_key)
            if cached_dtypes is not None:
                outputs_dtypes_for_allocation = list(cached_dtypes)
            else:
                outputs_dtypes_for_allocation = []
                for i in outputs_that_need_allocation:
                    *arg_indices, method = schema._promotion_methods[i]
                    promote_args = (args[j] for j in arg_indices)
                    _, dtype = type_promotion(*promote_args, type_promotion=method)
                    outputs_dtypes_for_allocation.append(dtype)
                self._promo_cache[promo_key] = tuple(outputs_dtypes_for_allocation)
        else:
            outputs_dtypes_for_allocation = []
            for i in outputs_that_need_allocation:
                *arg_indices, method = schema._promotion_methods[i]
                promote_args = (args[j] for j in arg_indices)
                _, dtype = type_promotion(*promote_args, type_promotion=method)
                outputs_dtypes_for_allocation.append(dtype)

        tensors = out_tensors + in_tensors
        specialize_contiguous_strides = False
        INT32_MAX = torch.iinfo(torch.int32).max
        if tensors[0].numel() > INT32_MAX:
            self.config.prefer_block_pointer = False
        if self.config.enable_trident_jit:
            # Trident path: use raw tensors (no StridedBuffer) so Dynamo can trace.
            # Materialize broadcasting as Tensor views: expand() keeps the inputs
            # zero-copy while encoding broadcast dimensions with stride 0.
            shapes = [item.shape for item in in_tensors]
            task_shape = broadcast_shapes(shapes)
            ndim = len(task_shape)

            if out_tensors:
                for index, item in enumerate(out_tensors):
                    if tuple(item.shape) != tuple(task_shape):
                        raise RuntimeError(
                            f"out tensor at index {index} shape is invalid, should be {task_shape} but is {item.shape}!"
                        )
                    if has_internal_overlapping(item) == MemOverlap.Yes:
                        raise RuntimeError(
                            "Pointwise Input arguments should not have internal overlapping."
                        )

            for item in tensors:
                if item.shape == task_shape:
                    allocated_outputs = [
                        torch.empty_like(item, dtype=dtype)
                        for dtype in outputs_dtypes_for_allocation
                    ]
                    break
            else:  # nobreak
                device = tensors[0].device
                allocated_outputs = [
                    torch.empty(task_shape, dtype=dtype, device=device)
                    for dtype in outputs_dtypes_for_allocation
                ]

            for seq_id, output_id in enumerate(outputs_that_need_allocation):
                kwargs[f"out{output_id}"] = allocated_outputs[seq_id]

            args = tuple(
                (
                    item.expand(task_shape)
                    if schema.is_tensor(i) and item.shape != task_shape
                    else item
                )
                for i, item in enumerate(args)
            )

            if self.use_fast_path(tensors) and all_c_contiguous(tensors):
                ndim = 1
                specialize_contiguous_strides = True

        elif self.use_fast_path(tensors):  # dimension collapse & use physical ordering
            allocated_outputs = [
                self._alloc_output(
                    tensors[0].shape,
                    dtype,
                    tensors[0].device,
                    like_tensor=tensors[0],
                )
                for dtype in outputs_dtypes_for_allocation
            ]
            task_shape = (tensors[0].numel(),)
            strides = (1,)
            ndim = 1
            args = tuple(
                (
                    StridedBuffer(item, task_shape, strides)
                    if schema.is_tensor(i)
                    else item
                )
                for i, item in enumerate(args)
            )
            kwargs = {
                k: StridedBuffer(item, task_shape, strides)
                for k, item in kwargs.items()
            }
            for seq_id, output_id in enumerate(outputs_that_need_allocation):
                kwargs[f"out{output_id}"] = StridedBuffer(
                    allocated_outputs[seq_id], task_shape, strides
                )
        else:
            # a simple strategy: all the undefined tensors will follow the first
            # tensor that is not broadcated, no attempts to simplify task, no reordering,
            # no dimenion collapsing
            shapes = tuple(item.shape for item in in_tensors)

            task_shape = broadcast_shapes(shapes)

            if out_tensors:
                for index, item in enumerate(out_tensors):
                    if list(item.shape) != list(task_shape):
                        raise RuntimeError(
                            f"out tensor at index {index} shape is invalid, should be {task_shape} but is {item.shape}!"
                        )
                    # output arguments must not have internal overlapping for pointwise operation
                    if has_internal_overlapping(item) == MemOverlap.Yes:
                        raise RuntimeError(
                            "Pointwise Input arguments should not have internal overlapping."
                        )

            ndim = len(task_shape)
            for item in tensors:
                if item.shape == task_shape:
                    allocated_outputs = [
                        self._alloc_output(
                            item.shape,
                            dtype,
                            item.device,
                            like_tensor=item,
                        )
                        for dtype in outputs_dtypes_for_allocation
                    ]
                    break
            else:  # nobreak
                device = tensors[0].device
                allocated_outputs = [
                    self._alloc_output(
                        task_shape,
                        dtype,
                        device,
                    )
                    for dtype in outputs_dtypes_for_allocation
                ]
            args = tuple(
                (
                    StridedBuffer(
                        item,
                        task_shape,
                        broadcasted_stride(item.shape, item.stride(), task_shape),
                    )
                    if schema.is_tensor(i)
                    else item
                )
                for i, item in enumerate(args)
            )
            kwargs = {
                k: StridedBuffer(
                    item,
                    task_shape,
                    broadcasted_stride(item.shape, item.stride(), task_shape),
                )
                for k, item in kwargs.items()
            }
            for seq_id, output_id in enumerate(outputs_that_need_allocation):
                item = allocated_outputs[seq_id]
                kwargs[f"out{output_id}"] = StridedBuffer(
                    item,
                    task_shape,
                    broadcasted_stride(item.shape, item.stride(), task_shape),
                )
        if specialize_contiguous_strides:
            prepared_kwargs = _PreparedKwargs(kwargs)
            prepared_kwargs.specialize_contiguous_strides = True
            prepared_kwargs.original_outputs = [
                kwargs[f"out{output_id}"]
                for output_id in range(schema.num_output_tensors())
            ]
            kwargs = prepared_kwargs
        return (ndim, args, kwargs)

    def _unwrap(self, tensors):
        # unwrap StridedBuffer to get Tensor; in trident mode outputs are
        # already raw Tensors so return as-is.
        if self.fx.num_output_tensors() == 1:
            item = tensors
            return item.unwrap() if isinstance(item, StridedBuffer) else item
        return tuple(
            (item.unwrap() if isinstance(item, StridedBuffer) else item)
            for item in tensors
        )

    def _compute_kernel_names(
        self, ndim: int, specialize_contiguous_strides: bool = False
    ) -> Tuple[str, str, str]:
        """Compute kernel name, wrapper name, and file path for a given ndim.

        This is the single source of truth for naming, used by both instantiate()
        and get_kernel_info() to ensure consistency.

        Returns:
            Tuple of (kernel_name, wrapper_name, file_path)
        """
        scalar_fn_name = self._scalar_fn.__name__
        specialization = "_contiguous" if specialize_contiguous_strides else ""
        kernel_name = f"{scalar_fn_name}_kernel_rank_{ndim}{specialization}"
        wrapper_name = f"{scalar_fn_name}_wrapper_rank_{ndim}{specialization}"
        uses_block_pointer = (
            not specialize_contiguous_strides
            and not self.config.prefer_1d_tile
            and self.config.prefer_block_pointer
        )

        file_name = (
            f"pointwise_dynamic_{self._scalar_fn_cache_key}_{kernel_name}_"
            f"{'trident_' if self.config.enable_trident_jit else ''}"
            f"{'1d_tile_' if self.config.prefer_1d_tile else ''}"
            f"{'bptr' if uses_block_pointer else ''}"
            f"_t{self.config.max_tile_size}"
            f"{'_balanced' if self.config.balance_grid else ''}"
            ".py"
        )
        file_path = str(code_cache_dir() / file_name)

        return kernel_name, wrapper_name, file_path

    def instantiate(self, ndim, specialize_contiguous_strides: bool = False):
        # NOTE: manually instantiated overload does not have `prepare_args` as
        # preprocessing, so you have to manually allocate output and make sure that
        # the inputs & ouputs actually fits the manually instantiated overload
        key = f"{ndim}_{self.config.prefer_block_pointer}_{self.config.balance_grid}"
        if specialize_contiguous_strides:
            key += "_contiguous"
        if key in self.overloads:
            return self.overloads[key]

        code = IndentedBuffer()

        # Use helper to compute names (single source of truth)
        kernel_name, wrapper_name, file_path = self._compute_kernel_names(
            ndim, specialize_contiguous_strides
        )

        generation_config = copy.copy(self.config)
        if specialize_contiguous_strides:
            generation_config.prefer_block_pointer = False
        module_gen = ModuleGenerator(
            self.fx,
            self._scalar_fn,
            ndim,
            kernel_name,
            wrapper_name,
            generation_config,
            specialize_contiguous_strides,
        )
        module_gen.codegen(code)

        # NOTE: [why write the generated code to a file]
        # triton uses inpsect to get the source of the jitted function, which requires
        # that the source code can be found by inspect
        # We write it into a file, since inspect cannot find the source of functions dynamically
        # created via exec string. We can help inspect to find the source by hacking linecache
        # library, but we find generating a module simpler, since we can generating 2 functions
        # the kernel and the wrapper, and the wrapper calls the kernel.
        write_atomic(file_path, code.getvalue())

        # load
        spec = importlib.util.spec_from_file_location(
            f"_gen_module_{self._scalar_fn_cache_key}_rank_{ndim}",
            file_path,
        )
        m = importlib.util.module_from_spec(spec)
        # do not expose it to sys.modules
        # sys.modules["_add_module"] = m

        # NOTE: [why not import the scalar function]
        # we do not re-import the scalar function, although the generated kernel **calls** it
        # Since a function's __name__ may be changed, from the module where it is defined import its
        # __name__ is not same; Also the same may be rebind to something else, importing via name
        # cannot guarantee that scalar function is imported.
        # So we copy the scalar function and its __globals__ to the generated module to do this
        # https://stackoverflow.com/questions/11170949/how-to-make-a-copy-of-a-python-module-at-runtime
        spec.loader.exec_module(m)
        m.__dict__.update(self._scalar_fn.__globals__)
        m.__dict__[self._scalar_fn.__name__] = self._scalar_fn

        overload = getattr(m, wrapper_name)
        entry = getattr(m, kernel_name)
        self.overloads[key] = overload

        # Cache kernel info for C++ integration
        kernel_info = KernelInfo(
            file_path=file_path,
            kernel_name=kernel_name,
            wrapper_name=wrapper_name,
            ndim=ndim,
        )
        self._kernel_info_cache[key] = kernel_info

        # Native entries expose the innermost JITFunction through LibEntry;
        # Trident entries intentionally skip LibEntry and are JITFunctions.
        # Preserve the whole wrapper chain in ``entry`` for eager execution and
        # diagnostics; only the raw generated function crosses wrap_triton.
        jit_function = (
            entry
            if isinstance(entry, JITFunction)
            else getattr(entry, "jit_function", None)
        )
        if not isinstance(jit_function, JITFunction):
            raise RuntimeError(
                f"Generated pointwise entry {kernel_name!r} did not expose a "
                "Triton JITFunction"
            )
        runtime_chain = []
        runtime_fn = entry
        seen = set()
        while runtime_fn is not None and id(runtime_fn) not in seen:
            seen.add(id(runtime_fn))
            runtime_chain.append(type(runtime_fn).__name__)
            if isinstance(runtime_fn, JITFunction):
                break
            runtime_fn = getattr(runtime_fn, "fn", None)

        self._materialization_cache[key] = PointwiseKernelMaterialization(
            cache_key=key,
            ndim=ndim,
            wrapper=overload,
            entry=entry,
            jit_function=jit_function,
            kernel_info=kernel_info,
            runtime_chain=tuple(runtime_chain),
            max_tile_size=self.config.max_tile_size,
            max_grid_size=tuple(self.config.max_grid_size),
            max_num_warps_per_cta=self.config.max_num_warps_per_cta,
            prefer_block_pointer=self.config.prefer_block_pointer,
            prefer_1d_tile=self.config.prefer_1d_tile,
        )

        return overload

    def materialize(
        self, ndim: int, specialize_contiguous_strides: bool = False
    ) -> PointwiseKernelMaterialization:
        """Generate once and return the compiler-facing structural handle.

        This method is safe to call during backend registration or warmup.  It
        must not be called from a Dynamo-traced function because it writes and
        imports generated Python.  Runtime shape values are intentionally not
        accepted, so different token counts reuse the same materialization.
        """

        key = f"{ndim}_{self.config.prefer_block_pointer}_{self.config.balance_grid}"
        if specialize_contiguous_strides:
            key += "_contiguous"
        if key not in self._materialization_cache:
            self.instantiate(ndim, specialize_contiguous_strides)
        return self._materialization_cache[key]

    def get_kernel_info(
        self, ndim: int, specialize_contiguous_strides: bool = False
    ) -> KernelInfo:
        """Get kernel information for a given ndim.

        This method is useful for C++ integration to get the file path and
        kernel name without duplicating the naming logic.

        If the kernel hasn't been instantiated yet, this will instantiate it first.

        Args:
            ndim: The rank of the task space

        Returns:
            KernelInfo with file_path, kernel_name, wrapper_name, and ndim
        """
        key = f"{ndim}_{self.config.prefer_block_pointer}_{self.config.balance_grid}"
        if specialize_contiguous_strides:
            key += "_contiguous"

        # Ensure the kernel is instantiated
        if key not in self._kernel_info_cache:
            self.instantiate(ndim, specialize_contiguous_strides)

        return self._kernel_info_cache[key]


def pointwise_dynamic(
    f: Optional[JITFunction] = None,
    *,
    num_inputs: Optional[int] = None,
    is_tensor: Optional[List[bool]] = None,
    dtypes: Optional[List[Optional[type]]] = None,
    num_outputs: Optional[int] = None,
    promotion_methods: Optional[Tuple[int, ...]] = None,
    config: Optional[CodeGenConfig] = None,
    enable_trident: bool = False,
    dynamic: bool = True,
):
    def decorator(fn):
        nonlocal num_inputs
        if (num_inputs is None) and (is_tensor is None) and (dtypes is None):
            num_inputs = len(fn.arg_names)
        op_desc = FunctionSchema(
            num_inputs=num_inputs,
            is_tensor=is_tensor,
            dtypes=dtypes,
            num_outputs=num_outputs,
            promotion_methods=promotion_methods,
        )
        result = PointwiseDynamicFunction(op_desc, fn, config, enable_trident)
        result.config.trident_dynamic = dynamic
        return result

    if f is not None:
        return decorator(f)
    return decorator
