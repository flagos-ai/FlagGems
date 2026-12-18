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
from typing import Any, Callable, List, Mapping, Tuple

import torch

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
    code.writeline("from flag_gems.utils import libentry, libtuner")
    code.writeline("from flag_gems import runtime")
    code.writeline("from flag_gems.utils.shape_utils import volume")
    code.writeline("from flag_gems.utils import triton_lang_extension as ext")

    code.newline()
    code.newline()
    return code


def generate_index_put_kernel(
    inp_rank, indices_len, index_rank, kernel_name: str, code: IndentedBuffer
):
    code.writeline("@libentry()")
    code.writeline("@libtuner(")
    with code.indent():
        code.writeline('configs=runtime.get_tuned_config("index_put"),')
        code.writeline('key=["M", "N"],')
        code.writeline('restore_value=["input_ptr"],')
        code.writeline('strategy=["align32", "align32"],')
        code.writeline("warmup=5,")
        code.writeline("rep=10,")
    code.writeline(")")
    code.writeline("@triton.jit")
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
            "BLOCK_SIZE0: tl.constexpr,",
            "BLOCK_SIZE1: tl.constexpr,",
        ]
        code.writelines(args)
    code.writeline("):")

    with code.indent():
        # The grid is folded onto a single axis. MUSA caps grid.y/grid.z at
        # 65535, and grid.x can also exceed the launch limit for large M with a
        # small BLOCK_SIZE0, so each program walks the remaining (pid0, pid1)
        # tiles in strides instead of relying on a 2-D launch.
        code.writeline("num_n_tiles = tl.cdiv(N, BLOCK_SIZE1)")
        code.writeline("num_tiles = tl.cdiv(M, BLOCK_SIZE0) * num_n_tiles")
        code.writeline(
            "for tile in range(ext.program_id(axis=0), num_tiles, "
            "ext.num_programs(axis=0)):"
        )
        with code.indent():
            code.writeline("pid0 = tile // num_n_tiles")
            code.writeline("pid1 = tile % num_n_tiles")
            # Address arithmetic must stay in int64. With int32 indices,
            # `index * input_stride` can exceed 2**31 on large strided tensors
            # and wrap before it reaches the store, silently redirecting the
            # write to a wrapped address (an illegal memory access on MUSA).
            # Casting only the final pointer offset is too late, so widen the
            # program offsets and the loaded index values before any coordinate
            # math. The generic kernel carries the same fix (#6892 / #6411).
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
                # The index tensor may be int32; widen the loaded index before
                # it is multiplied by input_stride so the product cannot wrap.
                code.writeline(
                    f"cur_index{i} = tl.load("
                    f"indices{i}_ptr + {' + '.join(comp)}, mask=mask0, other=0"
                    ").to(tl.int64)"
                )
                # PyTorch treats a negative index as an offset from the end of
                # the dimension. Wrap it before the bounds mask below instead
                # of dropping the write; the masked tail (mask0 == False) loads
                # other=0, which is not negative, so it stays untouched.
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


def generate_index_put_wrapper(
    inp_rank,
    indices_len,
    index_rank,
    wrapper_name: str,
    kernel_name: str,
    code: IndentedBuffer,
):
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
            # Fold both tile axes onto grid.x and cap it at the launch limit;
            # the kernel strides over the remaining tiles. Several backends cap
            # a grid axis at 65535, and large M with a small BLOCK_SIZE0 alone
            # exceeds that.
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
        return f"inp_rank_{inp_rank}_indices_len_{indices_len}_index_rank_{index_rank}"


_index_put_func = IndexPutFunction()


def index_put(inp, indices, values, accumulate=False):
    logger.debug("GEMS_MTHREADS INDEX_PUT")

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
        # autograd bridge to reach the Triton backward kernel. Without it the
        # forward runs as a bare clone plus a Triton kernel, which leaves
        # ``inp`` and ``values`` outside the autograd graph and makes
        # ``torch.autograd.grad`` raise "not used in the graph". The generic
        # kernel carries the same bridge from #9399; this backend override
        # did not pick it up.
        from flag_gems.ops.index_put_impl_backward_ import IndexPutImplBackwardFunction

        return IndexPutImplBackwardFunction.apply(
            inp.clone(), list(indices), values, accumulate
        )

    indices = list(indices)
    if len(indices) == 1 and indices[0].dtype == torch.bool:
        mask = indices[0]

        if mask.device != inp.device:
            mask = mask.to(inp.device)

        indices = list(torch.where(mask))

        K = indices[0].numel()
        target_shape = (K,) + inp.shape[len(indices) :]

        if values.numel() == 1:
            values = torch.full(
                target_shape, values.item(), dtype=inp.dtype, device=inp.device
            )
        elif values.numel() == K:
            values = values.reshape((K,)).expand(target_shape)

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

    processed_indices = []
    for idx in indices:
        if idx is None:
            processed_indices.append(None)
        elif idx.dtype in (torch.bool, torch.int8):
            processed_indices.extend(idx.nonzero(as_tuple=True))
        elif torch.is_tensor(idx):
            processed_indices.append(idx)
        else:
            raise TypeError(
                "tensors used as indices must be long, int, byte or bool tensors"
            )

    indices = processed_indices

    if len(indices) < inp.ndim:
        indices.extend([None] * (inp.ndim - len(indices)))

    if len(indices) > inp.ndim:
        raise IndexError("too many indices for tensor of dimension {}".format(inp.ndim))

    tensor_pos = [i for i, x in enumerate(indices) if x is not None]
    if not tensor_pos:
        raise ValueError("At least one non-None index tensor is required")

    tensor_indices = [indices[i] for i in tensor_pos]
    if len(tensor_indices) > 1:
        broadcasted = torch.broadcast_tensors(*tensor_indices)
        for i, pos in enumerate(tensor_pos):
            indices[pos] = broadcasted[i]

    is_contiguous = (tensor_pos[-1] - tensor_pos[0] + 1) == len(tensor_pos)
    starts_with_none = indices[0] is None
    need_transpose = not is_contiguous or starts_with_none

    out = inp.clone()
    if need_transpose:
        perm_order = tensor_pos + [i for i, x in enumerate(indices) if x is None]
        inp_view = out.permute(perm_order)
        final_indices = [indices[i] for i in tensor_pos] + [None] * (
            len(indices) - len(tensor_pos)
        )
    else:
        inp_view = out
        final_indices = indices

    tensors = [x for x in final_indices if x is not None]
    broadcast_shape = list(tensors[0].shape)
    slice_shape = [inp_view.shape[i] for i, x in enumerate(final_indices) if x is None]

    target_shape = broadcast_shape + slice_shape
    values = values.to(inp.device)
    if need_transpose and is_contiguous:
        num_before = tensor_pos[0]

        before_dims = slice_shape[:num_before]
        after_dims = slice_shape[num_before:]
        natural_shape = before_dims + broadcast_shape + after_dims
        values = values.broadcast_to(natural_shape)

        B, T = len(before_dims), len(broadcast_shape)
        val_perm = (
            list(range(B, B + T)) + list(range(0, B)) + list(range(B + T, values.ndim))
        )
        values = values.permute(val_perm)
    else:
        values = values.broadcast_to(target_shape)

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

    return out


def index_put_(inp, indices, values, accumulate=False):
    logger.debug("GEMS_MTHREADS INDEX_PUT_")

    indices = list(indices)
    if len(indices) == 1 and indices[0].dtype == torch.bool:
        mask = indices[0]

        if mask.device != inp.device:
            mask = mask.to(inp.device)

        indices = list(torch.where(mask))

        K = indices[0].numel()
        target_shape = (K,) + inp.shape[len(indices) :]

        if values.numel() == 1:
            values = torch.full(
                target_shape, values.item(), dtype=inp.dtype, device=inp.device
            )
        elif values.numel() == K:
            values = values.reshape((K,)).expand(target_shape)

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

    processed_indices = []
    for idx in indices:
        if idx is None:
            processed_indices.append(None)
        elif idx.dtype in (torch.bool, torch.int8):
            processed_indices.extend(idx.nonzero(as_tuple=True))
        elif torch.is_tensor(idx):
            processed_indices.append(idx)
        else:
            raise TypeError(
                "tensors used as indices must be long, int, byte or bool tensors"
            )

    indices = processed_indices

    if len(indices) < inp.ndim:
        indices.extend([None] * (inp.ndim - len(indices)))

    if len(indices) > inp.ndim:
        raise IndexError("too many indices for tensor of dimension {}".format(inp.ndim))

    tensor_pos = [i for i, x in enumerate(indices) if x is not None]
    if not tensor_pos:
        raise ValueError("At least one non-None index tensor is required")

    tensor_indices = [indices[i] for i in tensor_pos]
    if len(tensor_indices) > 1:
        broadcasted = torch.broadcast_tensors(*tensor_indices)
        for i, pos in enumerate(tensor_pos):
            indices[pos] = broadcasted[i]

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

    tensors = [x for x in final_indices if x is not None]
    broadcast_shape = list(tensors[0].shape)
    slice_shape = [inp_view.shape[i] for i, x in enumerate(final_indices) if x is None]

    target_shape = broadcast_shape + slice_shape
    values = values.to(inp.device)
    if need_transpose and is_contiguous:
        num_before = tensor_pos[0]

        before_dims = slice_shape[:num_before]
        after_dims = slice_shape[num_before:]
        natural_shape = before_dims + broadcast_shape + after_dims
        values = values.broadcast_to(natural_shape)

        B, T = len(before_dims), len(broadcast_shape)
        val_perm = (
            list(range(B, B + T)) + list(range(0, B)) + list(range(B + T, values.ndim))
        )
        values = values.permute(val_perm)
    else:
        values = values.broadcast_to(target_shape)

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
    logger.debug("GEMS_MTHREADS INDEX_PUT_IMPL_")

    # The `unsafe` parameter is a hint to PyTorch for bounds checking.
    # Our implementation always performs bounds checking, so we ignore this parameter.
    # This is consistent with how PyTorch handles it internally.

    indices = list(indices)
    if len(indices) == 1 and indices[0].dtype == torch.bool:
        mask = indices[0]

        if mask.device != inp.device:
            mask = mask.to(inp.device)

        indices = list(torch.where(mask))

        K = indices[0].numel()
        target_shape = (K,) + inp.shape[len(indices) :]

        if values.numel() == 1:
            values = torch.full(
                target_shape, values.item(), dtype=inp.dtype, device=inp.device
            )
        elif values.numel() == K:
            values = values.reshape((K,)).expand(target_shape)

    indices = [
        (
            index.to(inp.device)
            if index is not None and index.device != inp.device
            else index
        )
        for index in indices
    ]

    processed_indices = []
    for idx in indices:
        if idx is None:
            processed_indices.append(None)
        elif idx.dtype in (torch.bool, torch.int8):
            processed_indices.extend(idx.nonzero(as_tuple=True))
        elif torch.is_tensor(idx):
            processed_indices.append(idx)
        else:
            raise TypeError(
                "tensors used as indices must be long, int, byte or bool tensors"
            )

    indices = processed_indices

    if len(indices) < inp.ndim:
        indices.extend([None] * (inp.ndim - len(indices)))

    if len(indices) > inp.ndim:
        raise IndexError("too many indices for tensor of dimension {}".format(inp.ndim))

    tensor_pos = [i for i, x in enumerate(indices) if x is not None]
    if not tensor_pos:
        raise ValueError("At least one non-None index tensor is required")

    tensor_indices = [indices[i] for i in tensor_pos]
    if len(tensor_indices) > 1:
        broadcasted = torch.broadcast_tensors(*tensor_indices)
        for i, pos in enumerate(tensor_pos):
            indices[pos] = broadcasted[i]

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

    tensors = [x for x in final_indices if x is not None]
    broadcast_shape = list(tensors[0].shape)
    slice_shape = [inp_view.shape[i] for i, x in enumerate(final_indices) if x is None]

    target_shape = broadcast_shape + slice_shape
    values = values.to(inp.device)
    if need_transpose and is_contiguous:
        num_before = tensor_pos[0]

        before_dims = slice_shape[:num_before]
        after_dims = slice_shape[num_before:]
        natural_shape = before_dims + broadcast_shape + after_dims
        values = values.broadcast_to(natural_shape)

        B, T = len(before_dims), len(broadcast_shape)
        val_perm = (
            list(range(B, B + T)) + list(range(0, B)) + list(range(B + T, values.ndim))
        )
        values = values.permute(val_perm)
    else:
        values = values.broadcast_to(target_shape)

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
